"""Mantis-RTM: A Python library for reaction-transport modeling

Copyright (C), 2026 - Ulrich G. Wortmann

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or (at
your option) any later version.

This program is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""
from __future__ import annotations

"""Monolithic Block Newton-Raphson Solver for MANTIS.

Solves the coupled non-steady-state reactive-transport system as a monolithic
nonlinear system using a banded LAPACK LU solver (``dgbsv``) fed by a
Numba-accelerated band packer.

Eliminates decoupled Picard/Gauss-Seidel cross-species lag oscillations by
solving all chemical species simultaneously with a fully coupled chemical Jacobian.
"""

import math
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .diff_lib import (
    ArrayProxy,
    build_species_resolved_flux_spec,
    compute_carbonate_speciation,
    compute_compaction_velocities,
    data_container,
    evaluate_acid_base_speciation,
    evaluate_boundary_speciation,
    evaluate_mixed_phase_fractions,
    get_time_units,
    is_mixed_species_dynamic,
    resolve_speciated_term_array,
    save_state,
)
from .live_plot_lib import parse_time_to_seconds, save_final_pdf, write_to_queue_async
from .solvers_numba import (
    blas_thread_limit,
    compute_species_residual_linf,
    compute_species_residual_wrms,
    compute_weighted_residual_norm_wrms,
    pack_block_tridiagonal_dgbsv_full,
    pack_block_tridiagonal_dgbsv_from_jacobian,
    recommended_blas_threads,
    solve_dgbsv_banded,
)


@dataclass
class AdaptiveDT:
    """Advanced PID-controlled adaptive time stepping.

    Uses standard H211B controller logic for smooth step size adaptation.
    """

    dt_min: float
    dt_max: float
    dt_initial: float
    dt_cfl_factor: float = 0.8
    growth_factor: float = 1.2
    cut_factor: float = 0.5
    pid: bool = True
    kP: float = 0.075
    kI: float = 0.175
    kD: float = 0.01

    enable_failure_ceiling: bool = False
    failure_ceiling_factor: float = 0.7
    failure_hold_steps: int = 10
    ceiling_growth_factor: float = 1.05
    aggressive_cut_factor: float = 0.25

    enable_mttf_governor: bool = False
    mttf_x1: float = 0.60
    mttf_x2: float = 0.35
    mttf_x3: float = 0.15
    mttf_y1: float = 0.02
    mttf_y2: float = 0.05
    mttf_y3: float = 0.10

    steps_since_failure: int = 0
    _base_growth_factor: float = 1.2

    _dt: float = 0.0
    _err_prev: float | None = None
    _dt_prev: float = 0.0
    _dt_ceiling: float | None = None
    _failed_dt: float | None = None
    _steps_at_ceiling: int = 0

    def __post_init__(self) -> None:
        self._dt = max(self.dt_min, min(self.dt_initial, self.dt_max))
        self._dt_prev = self._dt
        self._base_growth_factor = self.growth_factor
        if self.enable_failure_ceiling:
            self._dt_ceiling = self.dt_max
            self._failed_dt = self.dt_max
            self._steps_at_ceiling = 0

    @property
    def dt(self) -> float:
        """Return current time step."""
        return self._dt

    def register_failure(self, failed_dt: float, cut_factor: float | None = None) -> float:
        """Record step failure and set a temporary ceiling or adapt MTTF growth."""
        factor = self.cut_factor if cut_factor is None else cut_factor
        if self.enable_mttf_governor:
            excess = max(self.growth_factor - 1.0, 0.0)
            if self.steps_since_failure < 5:
                excess *= (1.0 - self.mttf_x1)
                factor = min(factor, 0.70)
            elif self.steps_since_failure < 10:
                excess *= (1.0 - self.mttf_x2)
                factor = min(factor, 0.75)
            elif self.steps_since_failure < 20:
                excess *= (1.0 - self.mttf_x3)
                factor = min(factor, 0.80)
            self.growth_factor = 1.0 + max(excess, 0.02)
            self.steps_since_failure = 0

        self._dt = max(failed_dt * factor, self.dt_min)
        if self.enable_failure_ceiling:
            self._failed_dt = failed_dt
            ceiling_factor = min(self.failure_ceiling_factor, factor * 1.5) if cut_factor is not None else self.failure_ceiling_factor
            self._dt_ceiling = max(self.dt_min, failed_dt * ceiling_factor)
            self._steps_at_ceiling = 0
        return self._dt

    def record_success(self) -> None:
        """Record a successful step and adapt dynamic growth factor if MTTF governor is active."""
        self.steps_since_failure += 1
        if self.enable_mttf_governor:
            excess = max(self.growth_factor - 1.0, 0.0)
            base_excess = max(self._base_growth_factor - 1.0, 0.01)
            if self.steps_since_failure >= 40:
                excess = min(base_excess, excess + self.mttf_y3 * base_excess)
            elif self.steps_since_failure >= 30:
                excess = min(base_excess, excess + self.mttf_y2 * base_excess)
            elif self.steps_since_failure >= 20:
                excess = min(base_excess, excess + self.mttf_y1 * base_excess)
            self.growth_factor = 1.0 + excess

    def cfl_limit(self, dx: float, vel: float, D: float) -> float:
        """Compute global CFL estimate for advection-diffusion."""
        adv_limit = math.inf if vel == 0 else dx / abs(vel)
        dif_limit = math.inf if D == 0 else dx * dx / (2 * D)
        return self.dt_cfl_factor * min(adv_limit, dif_limit)

    def get_effective_max(self, _log: Callable[[str], None] | None = None) -> float:
        """Return effective maximum dt considering the dynamic failure ceiling and hold period."""
        if self.enable_failure_ceiling and self._dt_ceiling is not None:
            if self._dt >= self._dt_ceiling * 0.98:
                self._steps_at_ceiling += 1

            if self._steps_at_ceiling >= self.failure_hold_steps:
                if self.ceiling_growth_factor > 1.0 and self._dt_ceiling < self.dt_max:
                    old_ceiling = self._dt_ceiling
                    self._dt_ceiling = min(
                        self._dt_ceiling * self.ceiling_growth_factor,
                        self.dt_max,
                    )
                    self._steps_at_ceiling = 0
                    if _log is not None:
                        _log(
                            f"  Ceiling hold of {self.failure_hold_steps} steps completed: raising dt ceiling from {get_time_units(old_ceiling):.2f~P} to {get_time_units(self._dt_ceiling):.2f~P}."
                        )
                return min(self._dt_ceiling, self.dt_max)
            else:
                return min(self._dt_ceiling, self.dt_max)
        return self.dt_max

    def update(
        self,
        error_metric: float,
        dt_cfl: float | None = None,
        step_success: bool = True,
        target_error: float = 1e-4,
        cut_factor: float | None = None,
    ) -> float:
        """Compute the next dt based on solver performance and change magnitude."""
        if not step_success:
            factor = self.cut_factor if cut_factor is None else cut_factor
            self._dt = max(self._dt * factor, self.dt_min)
            return self._dt

        effective_max = self.get_effective_max()

        if self.pid:
            if self._err_prev is None:
                self._err_prev = target_error

            err = max(error_metric, 1e-25)
            err_prev = max(self._err_prev, 1e-25)
            err_ref = target_error

            factor = (
                (err_prev / err) ** self.kP
                * (err_ref / err) ** self.kI
                * (err_ref / err_prev) ** self.kD
            )

            factor = max(self.cut_factor, min(self.growth_factor, factor))
            self._dt = max(self.dt_min, min(self._dt * factor, effective_max))
        else:
            if error_metric < target_error:
                self._dt = min(self._dt * self.growth_factor, effective_max)
            else:
                self._dt = max(self._dt * self.cut_factor, self.dt_min)

        if dt_cfl is not None:
            self._dt = min(self._dt, dt_cfl)

        self._err_prev = error_metric
        return self._dt


def build_native_1d_transport_stencil(
    z: np.ndarray,
    dx: np.ndarray,
    phi: Any,
    D_cell: np.ndarray,
    w: float | np.ndarray,
    bc_props: dict[str, Any],
    D_irr: np.ndarray | None = None,
    solid_scheme: str = "powerlaw",
    mp: Any | None = None,
    f_dis: Any | None = None,
    D_mol_cell: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Constructs the exact 1D tridiagonal finite-volume transport stencil in pure NumPy.

    Returns
    -------
        ab: shape (3, N) banded matrix (row 0: upper, row 1: diag, row 2: lower)
        b_transport: shape (N,) boundary flux vector

    """
    N = len(z)
    bc_type = bc_props.get("type", "Dirichlet")
    sp_phase = bc_props.get("phase", "liquid")
    basis = bc_props.get("basis")
    if basis in ("liquid", "porewater"):
        is_dissolved = True
    elif basis == "solid":
        is_dissolved = False
    else:
        is_dissolved = (sp_phase == "liquid")

    eff_phi_val = np.asarray(phi.value if hasattr(phi, "value") else phi)
    eff_phi = eff_phi_val if is_dissolved else (1.0 - eff_phi_val)
    if eff_phi.ndim == 0:
        eff_phi_arr = np.full(N, float(eff_phi), dtype=np.float64)
    else:
        eff_phi_arr = np.asarray(eff_phi, dtype=np.float64)
    eff_phi_face = (eff_phi_arr[:-1] + eff_phi_arr[1:]) / 2.0

    d_centers = z[1:] - z[:-1]
    D_cell_arr = np.asarray(D_cell)
    if D_cell_arr.ndim == 0:
        D_cell_arr = np.full(N, float(D_cell_arr), dtype=np.float64)
    # Face diffusion: distance-weighted harmonic mean
    D_face = 2.0 / (1.0 / np.maximum(D_cell_arr[:-1], 1e-30) + 1.0 / np.maximum(D_cell_arr[1:], 1e-30))
    diff_cond = (eff_phi_face * D_face) / d_centers

    # Face convection
    w_arr = np.asarray(w, dtype=np.float64)
    if w_arr.ndim == 0:
        w_arr = np.full(N, float(w_arr), dtype=np.float64)
    F_face = (eff_phi_arr[:-1] * w_arr[:-1] + eff_phi_arr[1:] * w_arr[1:]) / 2.0
    if solid_scheme == "upwind" and not is_dissolved:
        a_E = diff_cond + np.maximum(F_face, 0.0)
        a_W = diff_cond + np.maximum(-F_face, 0.0)
    else:
        Pe = F_face / np.maximum(diff_cond, 1e-30)
        A_pe = np.maximum(0.0, (1.0 - 0.1 * np.abs(Pe))**5)
        a_E = diff_cond * A_pe + np.maximum(F_face, 0.0)
        a_W = diff_cond * A_pe + np.maximum(-F_face, 0.0)

    ab = np.zeros((3, N), dtype=np.float64)
    b_transport = np.zeros(N, dtype=np.float64)

    # Upper diagonal: ab[0, 1:] -> coeff of C_{i+1} in equation i
    ab[0, 1:] = -a_W
    # Lower diagonal: ab[2, :-1] -> coeff of C_{i-1} in equation i
    ab[2, :-1] = -a_E

    # Main diagonal interior:
    ab[1, 0] = a_E[0]
    ab[1, 1:-1] = a_W[:-1] + a_E[1:]
    ab[1, -1] = a_W[-1]

    # Left boundary (z=0):
    top_val = float(bc_props.get("top", 0.0))
    d_top = z[0]
    phi_top = eff_phi_arr[0]
    d_cell_0 = max(float(D_cell_arr[0]), 1e-30)

    if bc_type in ("Dirichlet", "dissolved"):
        if is_dissolved:
            delta_val = float(
                bc_props.get(
                    "dbl",
                    bc_props.get(
                        "diffusive_boundary_layer",
                        getattr(mp, "diffusive_boundary_layer", getattr(mp, "dbl", 0.0))
                        if mp is not None
                        else 0.0,
                    ),
                )
            )
            if delta_val > 0.0:
                # Stagnant Diffusive Boundary Layer (DBL) of thickness delta_val (m)
                # In free water overlying sediment, tortuosity is 1.0 and bioturbation is absent.
                # Boudreau (1996) tortuosity factor: theta^2 = 1 - ln(phi^2)
                theta2 = max(1.0 - np.log(max(phi_top, 1e-4) ** 2), 1.0)
                if D_mol_cell is not None:
                    d_mol_arr = np.asarray(
                        getattr(D_mol_cell, "value", D_mol_cell), dtype=np.float64
                    )
                    d_mol_0 = max(
                        float(d_mol_arr[0]) if d_mol_arr.ndim > 0 else float(d_mol_arr),
                        1e-30,
                    )
                else:
                    d_mol_0 = d_cell_0
                d_free_0 = d_mol_0 * theta2
                # Combined series resistance across sediment half-cell and DBL:
                # 1 / D_top = r_sed + r_dbl = (d_top / (phi * D_sed)) + (delta / D_free)
                r_sed = d_top / (phi_top * d_cell_0)
                r_dbl = delta_val / d_free_0
                D_top = 1.0 / (r_sed + r_dbl)
            else:
                D_top = (phi_top * d_cell_0) / d_top
        else:
            D_top = (phi_top * d_cell_0) / d_top

        F_top = phi_top * w_arr[0]
        Pe_top = F_top / np.maximum(D_top, 1e-30)
        A_top = np.maximum(0.0, (1.0 - 0.1 * np.abs(Pe_top))**5)
        a_in_diag = D_top * A_top + np.maximum(-F_top, 0.0)
        a_in_rhs = D_top * A_top + np.maximum(F_top, 0.0)
        ab[1, 0] += a_in_diag
        b_transport[0] += a_in_rhs * top_val
    elif bc_type in ("Robin", "particulate"):
        b_transport[0] += top_val
    elif bc_type == "Neumann":
        # Gradient dC/dz = top_val. Diffusive inflow flux = -eff_phi * D * dC/dz
        b_transport[0] -= phi_top * d_cell_0 * top_val

    # Right boundary (z=L):
    bot_type = bc_props.get("bot_type", "Neumann")
    bot_val = float(bc_props.get("bot", 0.0))

    if bot_type == "Neumann":
        # Outflow advection carries mass out
        ab[1, -1] += eff_phi_arr[-1] * w_arr[-1]
        if bot_val != 0.0:
            b_transport[-1] -= eff_phi_arr[-1] * float(D_cell_arr[-1]) * bot_val
    elif bot_type == "Dirichlet":
        d_bot = (z[-1] - z[-2]) / 2.0
        phi_bot = eff_phi_arr[-1]
        d_cell_L = max(float(D_cell_arr[-1]), 1e-30)
        D_bot = (phi_bot * d_cell_L) / d_bot
        F_bot = phi_bot * w_arr[-1]
        Pe_bot = F_bot / np.maximum(D_bot, 1e-30)
        A_bot = np.maximum(0.0, (1.0 - 0.1 * np.abs(Pe_bot))**5)
        a_out_diag = D_bot * A_bot + np.maximum(F_bot, 0.0)
        a_out_rhs = D_bot * A_bot + np.maximum(-F_bot, 0.0)
        ab[1, -1] += a_out_diag
        b_transport[-1] += a_out_rhs * bot_val

    # Bio-irrigation (non-local exchange for dissolved and mixed species)
    if (is_dissolved or sp_phase == "mixed") and D_irr is not None:
        irr_arr = np.asarray(D_irr)
        if np.any(irr_arr > 0):
            phi_pw = np.asarray(phi.value if hasattr(phi, "value") else phi, dtype=np.float64)
            f_dis_arr = np.asarray(f_dis, dtype=np.float64) if (sp_phase == "mixed" and f_dis is not None) else 1.0
            irr_coeff = phi_pw * irr_arr * f_dis_arr * dx
            ab[1, :] += irr_coeff
            b_transport += phi_pw * irr_arr * dx * top_val

    return ab, b_transport


def _harmonic_face_mean(arr: np.ndarray) -> np.ndarray:
    """Compute distance-free harmonic face mean, returning 0 across zero-diffusivity faces."""
    both_pos = (arr[:-1] > 1e-30) & (arr[1:] > 1e-30)
    out = np.zeros(len(arr) - 1, dtype=np.float64)
    if np.any(both_pos):
        out[both_pos] = 2.0 / (1.0 / arr[:-1][both_pos] + 1.0 / arr[1:][both_pos])
    return out


def _phase_face_weights(
    eff_phi_arr: np.ndarray,
    D_arr: np.ndarray,
    w_arr: np.ndarray,
    d_centers: np.ndarray,
    scheme: str = "powerlaw",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Patankar power-law (or upwind) finite-volume face conductances (aE, aW)."""
    eff_phi_face = 0.5 * (eff_phi_arr[:-1] + eff_phi_arr[1:])
    G = (eff_phi_face * _harmonic_face_mean(D_arr)) / d_centers
    F = 0.5 * (eff_phi_arr[:-1] * w_arr[:-1] + eff_phi_arr[1:] * w_arr[1:])
    if scheme == "upwind":
        aE = G + np.maximum(F, 0.0)
        aW = G + np.maximum(-F, 0.0)
    else:
        Pe = F / np.maximum(G, 1e-30)
        A_pe = np.maximum(0.0, (1.0 - 0.1 * np.abs(Pe)) ** 5)
        aE = G * A_pe + np.maximum(F, 0.0)
        aW = G * A_pe + np.maximum(-F, 0.0)
    return aE, aW


def _phase_boundary_weights(
    phi_b: float,
    D_b: float,
    w_b: float,
    dz_b: float,
    delta_dbl: float = 0.0,
    is_outflow_right: bool = False,
    D_mol_b: float | None = None,
) -> tuple[float, float]:
    """Compute boundary face weights (diag_weight, rhs_weight) for a single mobile phase."""
    if delta_dbl > 0.0 and D_b > 1e-30:
        d_free_base = D_b if D_mol_b is None else max(float(D_mol_b), 1e-30)
        theta2 = max(1.0 - np.log(max(phi_b, 1e-4) ** 2), 1.0)
        D_cond = 1.0 / (dz_b / (phi_b * D_b) + delta_dbl / (d_free_base * theta2))
    else:
        D_cond = (phi_b * D_b) / dz_b
    F_b = phi_b * w_b
    Pe_b = F_b / max(D_cond, 1e-30)
    A_b = max(0.0, (1.0 - 0.1 * abs(Pe_b)) ** 5)
    if is_outflow_right:
        return D_cond * A_b + max(F_b, 0.0), D_cond * A_b + max(-F_b, 0.0)
    return D_cond * A_b + max(-F_b, 0.0), D_cond * A_b + max(F_b, 0.0)


def build_two_phase_mixed_stencil(
    z: np.ndarray,
    dx: np.ndarray,
    phi: Any,
    D_mol_raw: Any,
    D_bio: Any,
    w_pw: Any,
    w_solid: Any,
    f_dis: Any,
    bc_props: dict[str, Any],
    D_irr: np.ndarray | None = None,
    solid_scheme: str = "powerlaw",
    mp: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct conservative two-phase 1D finite-volume stencil for mixed species.

    Partitions fluxes physically by phase (dissolved fraction ``f_dis`` moves with
    porewater diffusion/advection; sorbed fraction ``1 - f_dis`` moves with solid
    bioturbation/burial) so spatially and temporally varying ``f_dis(z, t)`` preserves
    exact mass conservation and exact dissolved equilibrium invariance.
    """
    N = len(z)
    bc_type = bc_props.get("type", "Dirichlet")
    sp_phase = bc_props.get("phase", "mixed")
    basis = bc_props.get("basis")
    if basis in ("liquid", "porewater"):
        is_dissolved = True
    elif basis == "solid":
        is_dissolved = False
    else:
        is_dissolved = (sp_phase == "liquid")

    def _to_arr(val: Any) -> np.ndarray:
        a = np.asarray(val.value if hasattr(val, "value") else val, dtype=np.float64)
        return np.full(N, float(a), dtype=np.float64) if a.ndim == 0 else a

    eff_phi_val = _to_arr(phi)
    eff_phi_arr = eff_phi_val if is_dissolved else (1.0 - eff_phi_val)
    f_arr = np.clip(_to_arr(f_dis), 0.0, 1.0)
    f_sorb = 1.0 - f_arr

    D_mol_arr = np.maximum(_to_arr(D_mol_raw), 0.0)
    D_bio_arr = np.maximum(_to_arr(D_bio), 0.0)
    bt_solutes = bool(getattr(mp, "BT_solutes", True)) if mp is not None else True
    D_liq_arr = D_mol_arr + D_bio_arr if bt_solutes else D_mol_arr
    w_pw_arr = _to_arr(w_pw)
    w_sol_arr = _to_arr(w_solid)

    d_centers = z[1:] - z[:-1]
    aE_liq, aW_liq = _phase_face_weights(eff_phi_arr, D_liq_arr, w_pw_arr, d_centers, scheme="powerlaw")
    sorb_scheme = "upwind" if (solid_scheme == "upwind" and not is_dissolved) else "powerlaw"
    aE_sorb, aW_sorb = _phase_face_weights(eff_phi_arr, D_bio_arr, w_sol_arr, d_centers, scheme=sorb_scheme)

    # Combined conservative face coefficients acting on total cell concentrations
    a_E = aE_liq * f_arr[:-1] + aE_sorb * f_sorb[:-1]
    a_W = aW_liq * f_arr[1:] + aW_sorb * f_sorb[1:]

    ab = np.zeros((3, N), dtype=np.float64)
    b_transport = np.zeros(N, dtype=np.float64)
    ab[0, 1:] = -a_W
    ab[2, :-1] = -a_E
    ab[1, 0] = a_E[0]
    ab[1, 1:-1] = a_W[:-1] + a_E[1:]
    ab[1, -1] = a_W[-1]

    # Left boundary (z = 0)
    top_val = float(bc_props.get("top", 0.0))
    d_top = z[0]
    phi_top = eff_phi_arr[0]
    if bc_type in ("Dirichlet", "dissolved"):
        delta_val = (
            float(
                bc_props.get(
                    "dbl",
                    bc_props.get(
                        "diffusive_boundary_layer",
                        getattr(mp, "diffusive_boundary_layer", getattr(mp, "dbl", 0.0))
                        if mp is not None
                        else 0.0,
                    ),
                )
            )
            if is_dissolved
            else 0.0
        )
        d_in_l, r_in_l = _phase_boundary_weights(
            phi_top,
            float(D_liq_arr[0]),
            float(w_pw_arr[0]),
            d_top,
            delta_dbl=delta_val,
            D_mol_b=float(D_mol_arr[0]),
        )
        # Solid/sorbed particles cannot diffuse across the SWI into overlying bottom water via D_bio;
        # retain advective burial inflow (w_sol) while setting top solid diffusive conductance to 0.
        d_in_s, r_in_s = _phase_boundary_weights(
            phi_top, 0.0, float(w_sol_arr[0]), d_top
        )
        ab[1, 0] += d_in_l * f_arr[0] + d_in_s * f_sorb[0]
        b_transport[0] += (r_in_l * f_arr[0] + r_in_s * f_sorb[0]) * top_val
    elif bc_type in ("Robin", "particulate"):
        b_transport[0] += top_val
    elif bc_type == "Neumann":
        b_transport[0] -= phi_top * (f_arr[0] * D_liq_arr[0] + f_sorb[0] * D_bio_arr[0]) * top_val

    # Right boundary (z = L)
    bot_type = bc_props.get("bot_type", "Neumann")
    bot_val = float(bc_props.get("bot", 0.0))
    if bot_type == "Neumann":
        ab[1, -1] += eff_phi_arr[-1] * (f_arr[-1] * w_pw_arr[-1] + f_sorb[-1] * w_sol_arr[-1])
        if bot_val != 0.0:
            b_transport[-1] -= eff_phi_arr[-1] * (f_arr[-1] * D_liq_arr[-1] + f_sorb[-1] * D_bio_arr[-1]) * bot_val
    elif bot_type == "Dirichlet":
        d_bot = (z[-1] - z[-2]) / 2.0
        phi_bot = eff_phi_arr[-1]
        d_out_l, r_out_l = _phase_boundary_weights(
            phi_bot,
            float(D_liq_arr[-1]),
            float(w_pw_arr[-1]),
            d_bot,
            is_outflow_right=True,
            D_mol_b=float(D_mol_arr[-1]),
        )
        d_out_s, r_out_s = _phase_boundary_weights(
            phi_bot, float(D_bio_arr[-1]), float(w_sol_arr[-1]), d_bot, is_outflow_right=True
        )
        ab[1, -1] += d_out_l * f_arr[-1] + d_out_s * f_sorb[-1]
        b_transport[-1] += (r_out_l * f_arr[-1] + r_out_s * f_sorb[-1]) * bot_val

    # Bio-irrigation (porewater exchange)
    if D_irr is not None:
        irr_arr = np.asarray(D_irr, dtype=np.float64)
        if np.any(irr_arr > 0):
            phi_pw = _to_arr(phi)
            ab[1, :] += phi_pw * irr_arr * f_arr * dx
            b_transport += phi_pw * irr_arr * f_arr[0] * dx * top_val

    return ab, b_transport


class GovernorStats:
    """Accumulates solver and governor events and reports summary breakdown."""

    def __init__(self):
        self.total_sweeps = 0
        self.total_steps = 0
        self.single_sweep_sweeps = 0
        self.multi_sweep_sweeps = 0
        self.near_converged_sweeps = 0
        self.graceful_sweeps = 0
        self.porewater_capped_sweeps = 0
        self.isotope_capped_sweeps = 0
        self.rejected_sweeps = 0
        self.porewater_details: dict[str, int] = {}
        self.rejected_reasons: dict[str, int] = {}

    def record_step(
        self,
        sweeps: int,
        outcome: str,
        porewater_capped: bool = False,
        limiting_species: str | None = None,
        isotope_capped: bool = False,
    ) -> None:
        self.total_steps += 1
        self.total_sweeps += sweeps

        if porewater_capped:
            self.porewater_capped_sweeps += sweeps
            if limiting_species:
                self.porewater_details[limiting_species] = (
                    self.porewater_details.get(limiting_species, 0) + 1
                )
        elif isotope_capped:
            self.isotope_capped_sweeps += sweeps
        elif outcome == "single_sweep":
            self.single_sweep_sweeps += sweeps
        elif outcome == "graceful":
            self.graceful_sweeps += sweeps
        elif outcome == "near_converged":
            self.near_converged_sweeps += sweeps
        else:
            self.multi_sweep_sweeps += sweeps

    def record_rejection(self, sweeps: int, reason: str = "failed") -> None:
        self.total_sweeps += sweeps
        self.rejected_sweeps += sweeps
        short_reason = reason.split("\n")[0][:60]
        self.rejected_reasons[short_reason] = (
            self.rejected_reasons.get(short_reason, 0) + 1
        )

    def format_summary(self) -> str:
        tot = max(self.total_sweeps, 1)
        lines = [
            f"Governor & Sweep Summary (Total Sweeps: {self.total_sweeps}, Steps: {self.total_steps}):"
        ]
        if self.single_sweep_sweeps > 0 or self.total_sweeps == 0:
            lines.append(
                f"  {self.single_sweep_sweeps / tot * 100:5.1f}% ({self.single_sweep_sweeps:d} sweeps): accepted with a single sweep"
            )
        if self.multi_sweep_sweeps > 0:
            lines.append(
                f"  {self.multi_sweep_sweeps / tot * 100:5.1f}% ({self.multi_sweep_sweeps:d} sweeps): accepted with multi-sweeps"
            )
        if self.graceful_sweeps > 0 or self.near_converged_sweeps > 0:
            grace_tot = self.graceful_sweeps + self.near_converged_sweeps
            lines.append(
                f"  {grace_tot / tot * 100:5.1f}% ({grace_tot:d} sweeps): accepted near convergence / graceful tolerance"
            )
        if self.porewater_capped_sweeps > 0:
            lim_str = ""
            if self.porewater_details:
                top_sp = max(self.porewater_details.items(), key=lambda x: x[1])[0]
                lim_str = f" (limiting: {top_sp})"
            lines.append(
                f"  {self.porewater_capped_sweeps / tot * 100:5.1f}% ({self.porewater_capped_sweeps:d} sweeps): capped because porewater depleted too fast{lim_str}"
            )
        if self.isotope_capped_sweeps > 0:
            lines.append(
                f"  {self.isotope_capped_sweeps / tot * 100:5.1f}% ({self.isotope_capped_sweeps:d} sweeps): capped by isotope limiter"
            )
        if self.rejected_sweeps > 0:
            top_reason = ""
            if self.rejected_reasons:
                top_r = max(self.rejected_reasons.items(), key=lambda x: x[1])[0]
                top_reason = f" ({top_r})"
            lines.append(
                f"  {self.rejected_sweeps / tot * 100:5.1f}% ({self.rejected_sweeps:d} sweeps): rejected / Picard convergence failure{top_reason}"
            )
        return "\n".join(lines)


class MonolithicNewtonSystem:
    """Manages the 1D monolithic block-tridiagonal ADR system."""

    def __init__(
        self,
        species_struct: list[dict[str, Any]],
        mesh: Any,
        mp: Any,
        bc_map: dict[str, Any] | None = None,
        D_mol: Any | None = None,
        z: np.ndarray | None = None,
    ):
        self.species_struct = species_struct
        self.species_names = [s["name"] for s in species_struct]
        self.num_species = len(self.species_names)
        self.num_cells = getattr(mesh, "numberOfCells", len(mesh.cellVolumes))
        self.vol = np.asarray(mesh.cellVolumes)
        self.z = z if z is not None else np.asarray(mesh.cellCenters[0])

        N = self.num_cells
        S = self.num_species

        # Block tridiagonal static transport stencils:
        # A: subdiagonal (coupling to cell i-1), shape (N, S)
        # B_trans: diagonal transport part, shape (N, S)
        # C: superdiagonal (coupling to cell i+1), shape (N, S)
        # b_transport: transport RHS from BCs/irrigation, shape (N, S)
        # eff_phi_vol: effective porosity * cell volume, shape (N, S)
        self.A = np.zeros((N, S), dtype=np.float64)
        self.B_trans = np.zeros((N, S), dtype=np.float64)
        self.C = np.zeros((N, S), dtype=np.float64)
        self.b_transport = np.zeros((N, S), dtype=np.float64)
        self.eff_phi_vol = np.zeros((N, S), dtype=np.float64)

        phi_val = np.asarray(mp.phi.value if hasattr(mp.phi, "value") else mp.phi)
        solid_scheme = getattr(mp, "solid_convection_term", "powerlaw")
        self.phi_val = phi_val
        self.solid_scheme = solid_scheme
        self.mp = mp
        self._mixed_transport_cfg: dict[int, dict[str, Any]] = {}

        species_defs = getattr(mp, "species_defs", None) or getattr(mp, "species", {})
        if not isinstance(species_defs, dict):
            species_defs = {}
        speciation_defs = getattr(mp, "speciation", {})
        if not isinstance(speciation_defs, dict):
            speciation_defs = {}

        newton_atol_base = float(getattr(mp, "newton_atol", 1e-6))
        species_atol_map = getattr(mp, "species_atol", {})
        self.atol_vec = np.full(S, newton_atol_base, dtype=np.float64)

        for s_idx, s_obj in enumerate(species_struct):
            name = s_obj["name"]
            props = bc_map.get(name, {}) if bc_map is not None else {}

            if name in species_atol_map:
                self.atol_vec[s_idx] = float(species_atol_map[name])
            elif "atol" in s_obj:
                self.atol_vec[s_idx] = float(s_obj["atol"])
            else:
                var_val = np.asarray(s_obj["var"].value)
                max_c = np.max(np.abs(var_val)) if len(var_val) > 0 else 0.0
                if max_c > 1.0:
                    self.atol_vec[s_idx] = max(newton_atol_base, 1e-6 * max_c)

            sp_phase = props.get("phase", "liquid")
            basis = props.get("basis", None)
            if basis in ("liquid", "porewater"):
                is_diss = True
            elif basis == "solid":
                is_diss = False
            else:
                is_diss = (sp_phase == "liquid")
            eff_phi_val = phi_val if is_diss else (1.0 - phi_val)
            self.eff_phi_vol[:, s_idx] = eff_phi_val * self.vol

            D_irr_val = (
                getattr(D_mol, "D_irr", None)
                if ((is_diss or sp_phase == "mixed") and D_mol is not None)
                else None
            )

            # Effective diffusion coefficient & stencil construction
            D_eff = s_obj.get("D_total", None)
            w_val = getattr(mp, "w", 0.0)
            if D_eff is None and sp_phase == "mixed":
                D_mol_val = getattr(D_mol, name, 0.0) if D_mol is not None else 0.0
                D_bio_val = getattr(D_mol, "D_bio", 0.0) if D_mol is not None else 0.0
                f_dis = getattr(mp, f"{name}_dis_frac", getattr(mp, f"{name.lower()}_dis_frac", None))
                if f_dis is None:
                    f_dis = getattr(mp, "fe2_dis_frac", getattr(mp, f"{name}_dissolved", getattr(mp, "Fe2_diss", 1.0)))
                f_dis = np.asarray(f_dis, dtype=np.float64)

                d_diss_stored = getattr(D_mol, f"{name}_diss_frac", 1.0) if D_mol is not None else 1.0
                d_stored_arr = np.asarray(d_diss_stored, dtype=np.float64)
                if np.all(d_stored_arr == 1.0):
                    D_mol_raw = D_mol_val
                else:
                    D_mol_raw = np.asarray(D_mol_val, dtype=np.float64) / np.maximum(d_stored_arr, 1e-30)

                adv_val = float(getattr(mp, "advection", 0.0))
                w_pw, w_solid_comp = compute_compaction_velocities(w_val, adv_val, phi_val)
                w_solid: Any = w_solid_comp if not is_diss else w_val

                ab, b_t = build_two_phase_mixed_stencil(
                    z=self.z,
                    dx=self.vol,
                    phi=phi_val,
                    D_mol_raw=D_mol_raw,
                    D_bio=D_bio_val,
                    w_pw=w_pw,
                    w_solid=w_solid,
                    f_dis=f_dis,
                    bc_props=props,
                    D_irr=D_irr_val,
                    solid_scheme=solid_scheme,
                    mp=mp,
                )

                is_dyn = (
                    is_mixed_species_dynamic(name, species_defs, speciation_defs, mp)
                    if (species_defs and name in species_defs)
                    else False
                )
                self._mixed_transport_cfg[s_idx] = {
                    "name": name,
                    "D_mol_raw": D_mol_raw,
                    "D_bio": D_bio_val,
                    "w_pw": w_pw,
                    "w_solid": w_solid,
                    "bc_props": props,
                    "D_irr": D_irr_val,
                    "is_dynamic": is_dyn,
                }
            else:
                bt_solutes = bool(getattr(mp, "BT_solutes", True)) if mp is not None else True
                D_mol_val = getattr(D_mol, name, 0.0) if D_mol is not None else 0.0
                if D_eff is None:
                    D_bio_val = getattr(D_mol, "D_bio", 0.0) if D_mol is not None else 0.0
                    if is_diss:
                        D_eff = np.maximum(D_mol_val + (D_bio_val if bt_solutes else 0.0), 1e-20)
                    else:
                        D_eff = np.maximum(D_bio_val, 1e-20)
                adv_val = float(getattr(mp, "advection", 0.0))
                w_pw_comp, w_solid_comp = compute_compaction_velocities(w_val, adv_val, phi_val)
                w_val = w_pw_comp if is_diss else w_solid_comp

                ab, b_t = build_native_1d_transport_stencil(
                    z=self.z,
                    dx=self.vol,
                    phi=phi_val,
                    D_cell=D_eff,
                    w=w_val,
                    bc_props=props,
                    D_irr=D_irr_val,
                    solid_scheme=solid_scheme,
                    mp=mp,
                    f_dis=None,
                    D_mol_cell=(
                        D_mol_val
                        if (is_diss and D_mol is not None and hasattr(D_mol, name))
                        else None
                    ),
                )

            # ab has shape (3, N):
            # row 0: superdiagonal (ab[0, i+1] couples to cell i+1)
            # row 1: main diagonal (ab[1, i] couples to cell i)
            # row 2: subdiagonal (ab[2, i-1] couples to cell i-1)
            self.B_trans[:, s_idx] = ab[1, :]
            if N > 1:
                self.C[:-1, s_idx] = ab[0, 1:]
                self.A[1:, s_idx] = ab[2, :-1]
            self.b_transport[:, s_idx] = b_t

        self.dynamic_mixed_indices: list[int] = sorted(
            [idx for idx, cfg in self._mixed_transport_cfg.items() if cfg["is_dynamic"]],
            key=lambda idx: (
                "isotope_of" in species_defs.get(self.species_names[idx], {})
                if species_defs
                else False,
                idx,
            ),
        )
        self._dynamic_mixed_names: list[str] = [
            self.species_names[idx] for idx in self.dynamic_mixed_indices
        ]

        # Preallocated scratch buffers for LAPACK banded linear system solver
        self.ab_banded = np.zeros((3 * S + 1, N * S), dtype=np.float64, order="F")
        self.res = np.zeros((N, S), dtype=np.float64)
        self.delta_u = np.zeros((N, S), dtype=np.float64)
        self.u_curr = np.zeros((N, S), dtype=np.float64)
        self.u_old = np.zeros((N, S), dtype=np.float64)
        self.J_chem = np.zeros((N, S, S), dtype=np.float64)

        self.bc_map = bc_map if bc_map is not None else {}
        self.D_mol = D_mol
        self._init_species_resolved_diffusion(mp, species_defs, speciation_defs)

        self.scale_vec = np.ones(S, dtype=np.float64)
        for s_idx in range(S):
            b0 = self.b_transport[0, s_idx]
            B0 = self.B_trans[0, s_idx]
            bc_c = abs(b0 / B0) if B0 != 0 else 0.0
            self.scale_vec[s_idx] = max(bc_c, 1.0)

    def _compute_dissolved_diff_conductances(
        self,
        D_mol_arr: np.ndarray,
        D_bio_eff: np.ndarray,
        w_pw_arr: np.ndarray,
        bc_props: dict[str, Any],
        mp: Any,
    ) -> tuple[np.ndarray, float, float]:
        """Return diffusive face conductances ``(G_int, G_top, G_bot)`` matching Patankar stencils."""
        N = self.num_cells
        phi_arr = np.asarray(self.phi_val, dtype=np.float64)
        if phi_arr.ndim == 0:
            phi_arr = np.full(N, float(phi_arr), dtype=np.float64)

        d_mol = np.asarray(D_mol_arr, dtype=np.float64)
        if d_mol.ndim == 0:
            d_mol = np.full(N, float(d_mol), dtype=np.float64)

        D_eff = np.maximum(d_mol + D_bio_eff, 1e-20)
        G_int = np.zeros(max(N - 1, 0), dtype=np.float64)
        if N > 1:
            d_centers = self.z[1:] - self.z[:-1]
            aE, _ = _phase_face_weights(phi_arr, D_eff, w_pw_arr, d_centers, scheme="powerlaw")
            F_int = 0.5 * (phi_arr[:-1] * w_pw_arr[:-1] + phi_arr[1:] * w_pw_arr[1:])
            G_int = aE - np.maximum(F_int, 0.0)

        G_top = 0.0
        if bc_props.get("type", "Dirichlet") in ("Dirichlet", "dissolved"):
            phi_top = float(phi_arr[0])
            delta_val = float(
                bc_props.get(
                    "dbl",
                    bc_props.get(
                        "diffusive_boundary_layer",
                        getattr(mp, "diffusive_boundary_layer", getattr(mp, "dbl", 0.0))
                        if mp is not None
                        else 0.0,
                    ),
                )
            )
            d_in, _ = _phase_boundary_weights(
                phi_top,
                float(D_eff[0]),
                float(w_pw_arr[0]),
                float(self.z[0]),
                delta_dbl=delta_val,
                is_outflow_right=False,
                D_mol_b=float(d_mol[0]),
            )
            G_top = d_in - max(-phi_top * float(w_pw_arr[0]), 0.0)

        G_bot = 0.0
        if bc_props.get("bot_type", "Neumann") == "Dirichlet" and N > 1:
            phi_bot = float(phi_arr[-1])
            d_bot = float(self.z[-1] - self.z[-2]) / 2.0
            d_out, _ = _phase_boundary_weights(
                phi_bot,
                float(D_eff[-1]),
                float(w_pw_arr[-1]),
                d_bot,
                is_outflow_right=True,
            )
            G_bot = d_out - max(phi_bot * float(w_pw_arr[-1]), 0.0)

        return G_int, float(G_top), float(G_bot)

    def _init_species_resolved_diffusion(
        self,
        mp: Any,
        species_defs: dict[str, Any],
        speciation_defs: dict[str, Any],
    ) -> None:
        """Precompute differential diffusive conductances and boundary data for speciated pools."""
        self.has_species_resolved_diffusion = False
        self._spec_res_cfg = build_species_resolved_flux_spec(
            self.species_names, species_defs, speciation_defs, self.D_mol, mp
        )
        if self._spec_res_cfg is None:
            return

        N, S = self.num_cells, self.num_species
        self.has_species_resolved_diffusion = True
        self._spec_primary_indices: list[int] = self._spec_res_cfg["spec_primary_indices"]
        self._spec_components: list[dict[str, Any]] = []

        bt_solutes = bool(getattr(mp, "BT_solutes", True)) if mp is not None else True
        D_bio_raw = getattr(self.D_mol, "D_bio", 0.0) if self.D_mol is not None else 0.0
        D_bio_arr = np.asarray(D_bio_raw, dtype=np.float64)
        if D_bio_arr.ndim == 0:
            D_bio_arr = np.full(N, float(D_bio_arr), dtype=np.float64)
        D_bio_eff = D_bio_arr if bt_solutes else np.zeros(N, dtype=np.float64)

        w_raw = getattr(mp, "w", 0.0)
        adv_val = float(getattr(mp, "advection", 0.0))
        w_pw_comp, _ = compute_compaction_velocities(w_raw, adv_val, self.phi_val)
        w_pw_arr = np.asarray(w_pw_comp, dtype=np.float64)
        if w_pw_arr.ndim == 0:
            w_pw_arr = np.full(N, float(w_pw_arr), dtype=np.float64)

        any_top_dir = False
        any_bot_dir = False
        for comp_name, comp_cfg in self._spec_res_cfg["components"].items():
            bc_props = self.bc_map.get(comp_name, {})
            G_int_ref, G_top_ref, G_bot_ref = self._compute_dissolved_diff_conductances(
                comp_cfg["D_ref"], D_bio_eff, w_pw_arr, bc_props, mp
            )
            has_top = bc_props.get("type", "Dirichlet") in ("Dirichlet", "dissolved")
            has_bot = bc_props.get("bot_type", "Neumann") == "Dirichlet"
            any_top_dir = any_top_dir or has_top
            any_bot_dir = any_bot_dir or has_bot

            term_entries = []
            for term in comp_cfg["terms"]:
                G_int_sub, G_top_sub, G_bot_sub = self._compute_dissolved_diff_conductances(
                    term["D_mol"], D_bio_eff, w_pw_arr, bc_props, mp
                )
                dG_int = G_int_sub - G_int_ref
                dG_top = G_top_sub - G_top_ref if has_top else 0.0
                dG_bot = G_bot_sub - G_bot_ref if has_bot else 0.0
                if np.any(dG_int != 0.0) or dG_top != 0.0 or dG_bot != 0.0:
                    term_entries.append({
                        "sub_name": term["sub_name"],
                        "alpha": float(term["alpha"]),
                        "iso_sub_name": term.get("iso_sub_name"),
                        "dG_int": dG_int,
                        "dG_top": float(dG_top),
                        "dG_bot": float(dG_bot),
                    })

            if term_entries:
                self._spec_components.append({
                    "comp_name": comp_name,
                    "comp_idx": comp_cfg["comp_idx"],
                    "iso_parent": comp_cfg.get("iso_parent"),
                    "has_top_dir": has_top,
                    "has_bot_dir": has_bot,
                    "terms": term_entries,
                })

        if not self._spec_components:
            self.has_species_resolved_diffusion = False
            return

        # Precompute fixed boundary speciation where all speciated primaries are Dirichlet
        self._top_non_dir_primaries = [
            idx for idx in self._spec_primary_indices
            if self.bc_map.get(self.species_names[idx], {}).get("type", "Dirichlet") not in ("Dirichlet", "dissolved")
        ]
        self._bot_non_dir_primaries = [
            idx for idx in self._spec_primary_indices
            if self.bc_map.get(self.species_names[idx], {}).get("bot_type", "Neumann") != "Dirichlet"
        ]
        self._c_top_sub_const = (
            evaluate_boundary_speciation(self.bc_map, mp, side="top")
            if (any_top_dir and not self._top_non_dir_primaries)
            else None
        )
        self._c_bot_sub_const = (
            evaluate_boundary_speciation(self.bc_map, mp, side="bot")
            if (any_bot_dir and not self._bot_non_dir_primaries)
            else None
        )

        # Allocate dense block-tridiagonal Jacobian buffers (bandwidth 2*S - 1)
        bw = 2 * S - 1
        self.A_full = np.zeros((N, S, S), dtype=np.float64)
        self.B_full = np.zeros((N, S, S), dtype=np.float64)
        self.C_full = np.zeros((N, S, S), dtype=np.float64)
        self.ab_banded_full = np.zeros((3 * bw + 1, N * S), dtype=np.float64, order="F")

        self._unique_sub_keys: list[tuple[str, str | None, str, str | None]] = []
        seen_keys: set[tuple[str, str | None, str, str | None]] = set()
        for comp in self._spec_components:
            iso_p = comp["iso_parent"]
            c_name = comp["comp_name"]
            for term in comp["terms"]:
                key = (term["sub_name"], iso_p, c_name if iso_p else "", term["iso_sub_name"])
                if key not in seen_keys:
                    seen_keys.add(key)
                    self._unique_sub_keys.append(key)

    @staticmethod
    def _resolve_boundary_term_val(
        b_dict: dict[str, float],
        term: dict[str, Any],
        comp_name: str,
        iso_parent: str | None,
    ) -> float:
        """Resolve scalar boundary value for a bulk or isotope-companion sub-species."""
        sub_name = term["sub_name"]
        if iso_parent is None:
            return float(b_dict.get(sub_name, 0.0))
        iso_sub = term.get("iso_sub_name")
        if iso_sub and iso_sub in b_dict:
            return float(b_dict[iso_sub])
        c_sub = float(b_dict.get(sub_name, 0.0))
        c_par = float(b_dict.get(iso_parent, 0.0))
        c_iso = float(b_dict.get(comp_name, 0.0))
        return (c_sub / c_par) * c_iso if c_par > 1e-30 else 0.0

    def _get_boundary_speciation_dicts(
        self,
        u_eval: np.ndarray,
        mp_eval: Any,
    ) -> tuple[dict[str, float] | None, dict[str, float] | None]:
        """Return (top_dict, bot_dict) boundary sub-species dictionaries."""
        top_dict = self._c_top_sub_const
        if top_dict is None and any(c["has_top_dir"] for c in self._spec_components):
            fb_top = {self.species_names[i]: float(u_eval[0, i]) for i in self._top_non_dir_primaries}
            top_dict = evaluate_boundary_speciation(self.bc_map, mp_eval, side="top", fallback_state=fb_top)

        bot_dict = self._c_bot_sub_const
        if bot_dict is None and any(c["has_bot_dir"] for c in self._spec_components):
            fb_bot = {self.species_names[i]: float(u_eval[-1, i]) for i in self._bot_non_dir_primaries}
            bot_dict = evaluate_boundary_speciation(self.bc_map, mp_eval, side="bot", fallback_state=fb_bot)

        return top_dict, bot_dict

    def evaluate_species_resolved_residual(
        self,
        u_eval: np.ndarray,
        c_eval: Any,
        mp_eval: Any,
    ) -> np.ndarray:
        """Compute differential-diffusion residual vector ``dR`` of shape ``(N, S)``."""
        N, S = self.num_cells, self.num_species
        dR = np.zeros((N, S), dtype=np.float64)
        if not self.has_species_resolved_diffusion:
            return dR

        evaluate_acid_base_speciation(c_eval, mp_eval)
        top_dict, bot_dict = self._get_boundary_speciation_dicts(u_eval, mp_eval)

        for comp in self._spec_components:
            comp_idx = comp["comp_idx"]
            comp_name = comp["comp_name"]
            iso_parent = comp["iso_parent"]

            for term in comp["terms"]:
                c_sub = resolve_speciated_term_array(
                    c_eval,
                    term["sub_name"],
                    iso_parent_comp=iso_parent,
                    iso_comp_name=comp_name if iso_parent else None,
                    iso_sub_name=term.get("iso_sub_name"),
                )
                if c_sub is None:
                    continue
                alpha = term["alpha"]

                if N > 1:
                    dJ = alpha * term["dG_int"] * (c_sub[:-1] - c_sub[1:])
                    dR[:-1, comp_idx] += dJ
                    dR[1:, comp_idx] -= dJ

                if comp["has_top_dir"] and term["dG_top"] != 0.0 and top_dict is not None:
                    c_top = self._resolve_boundary_term_val(top_dict, term, comp_name, iso_parent)
                    dR[0, comp_idx] += alpha * term["dG_top"] * (c_sub[0] - c_top)

                if comp["has_bot_dir"] and term["dG_bot"] != 0.0 and bot_dict is not None:
                    c_bot = self._resolve_boundary_term_val(bot_dict, term, comp_name, iso_parent)
                    dR[-1, comp_idx] += alpha * term["dG_bot"] * (c_sub[-1] - c_bot)

        return dR

    def assemble_species_resolved_jacobian(
        self,
        u_curr: np.ndarray,
        c_eval: Any,
        mp_eval: Any,
        inv_dt: np.ndarray,
        J_chem: np.ndarray,
    ) -> None:
        """Assemble dense ``(N, S, S)`` block-tridiagonal Jacobian including cross-diffusion."""
        N, S = self.num_cells, self.num_species
        self.A_full.fill(0.0)
        self.B_full.fill(0.0)
        self.C_full.fill(0.0)

        # Base diagonal transport + chemical Jacobian
        self.B_full[:] = -self.vol[:, None, None] * J_chem
        diag_idx = np.arange(S)
        self.B_full[:, diag_idx, diag_idx] += inv_dt
        if N > 1:
            self.A_full[1:, diag_idx, diag_idx] = self.A[1:, :]
            self.C_full[:-1, diag_idx, diag_idx] = self.C[:-1, :]

        # Sync c_eval to unperturbed u_curr and evaluate base speciation
        for s_idx, s_name in enumerate(self.species_names):
            c_eval[s_name].value[:] = u_curr[:, s_idx]
        evaluate_acid_base_speciation(c_eval, mp_eval)

        base_sub: dict[tuple[str, str | None, str, str | None], np.ndarray] = {}
        for key in self._unique_sub_keys:
            sub_name, iso_p, c_name, iso_sub = key
            arr = resolve_speciated_term_array(
                c_eval,
                sub_name,
                iso_parent_comp=iso_p,
                iso_comp_name=c_name if iso_p else None,
                iso_sub_name=iso_sub,
            )
            if arr is not None:
                base_sub[key] = arr.copy()

        # Optional dynamic boundary sensitivity for non-Dirichlet primaries at bottom/top
        top_dict_base, bot_dict_base = self._get_boundary_speciation_dicts(u_curr, mp_eval)

        # Compute exact local sub-species sensitivities dC_sub / du_m over coupled primaries only
        eps_rel = 1e-7
        u_work = u_curr.copy()
        for m_idx in self._spec_primary_indices:
            m_name = self.species_names[m_idx]
            delta_m = eps_rel * np.maximum(np.abs(u_curr[:, m_idx]), 1e-6)
            u_work[:, m_idx] = u_curr[:, m_idx] + delta_m
            c_eval[m_name].value[:] = u_work[:, m_idx]
            evaluate_acid_base_speciation(c_eval, mp_eval)

            sens_map: dict[tuple[str, str | None, str, str | None], np.ndarray] = {}
            for key in self._unique_sub_keys:
                if key not in base_sub:
                    continue
                sub_name, iso_p, c_name, iso_sub = key
                arr_p = resolve_speciated_term_array(
                    c_eval,
                    sub_name,
                    iso_parent_comp=iso_p,
                    iso_comp_name=c_name if iso_p else None,
                    iso_sub_name=iso_sub,
                )
                if arr_p is not None:
                    sens_map[key] = (arr_p - base_sub[key]) / delta_m

            top_dict_p = None
            if m_idx in self._top_non_dir_primaries and top_dict_base is not None:
                fb_top_p = {self.species_names[i]: float(u_work[0, i]) for i in self._top_non_dir_primaries}
                top_dict_p = evaluate_boundary_speciation(self.bc_map, mp_eval, side="top", fallback_state=fb_top_p)

            bot_dict_p = None
            if m_idx in self._bot_non_dir_primaries and bot_dict_base is not None:
                fb_bot_p = {self.species_names[i]: float(u_work[-1, i]) for i in self._bot_non_dir_primaries}
                bot_dict_p = evaluate_boundary_speciation(self.bc_map, mp_eval, side="bot", fallback_state=fb_bot_p)

            for comp in self._spec_components:
                comp_idx = comp["comp_idx"]
                comp_name = comp["comp_name"]
                iso_parent = comp["iso_parent"]
                for term in comp["terms"]:
                    key = (term["sub_name"], iso_parent, comp_name if iso_parent else "", term["iso_sub_name"])
                    d_sub_dm = sens_map.get(key)
                    if d_sub_dm is None:
                        continue
                    alpha = term["alpha"]

                    if N > 1:
                        k_L = alpha * term["dG_int"] * d_sub_dm[:-1]
                        k_R = alpha * term["dG_int"] * d_sub_dm[1:]
                        self.B_full[:-1, comp_idx, m_idx] += k_L
                        self.C_full[:-1, comp_idx, m_idx] -= k_R
                        self.B_full[1:, comp_idx, m_idx] += k_R
                        self.A_full[1:, comp_idx, m_idx] -= k_L

                    if comp["has_top_dir"] and term["dG_top"] != 0.0:
                        self.B_full[0, comp_idx, m_idx] += alpha * term["dG_top"] * d_sub_dm[0]
                        if top_dict_p is not None and top_dict_base is not None:
                            c_top_0 = self._resolve_boundary_term_val(top_dict_base, term, comp_name, iso_parent)
                            c_top_p = self._resolve_boundary_term_val(top_dict_p, term, comp_name, iso_parent)
                            self.B_full[0, comp_idx, m_idx] -= alpha * term["dG_top"] * ((c_top_p - c_top_0) / delta_m[0])

                    if comp["has_bot_dir"] and term["dG_bot"] != 0.0:
                        self.B_full[-1, comp_idx, m_idx] += alpha * term["dG_bot"] * d_sub_dm[-1]
                        if bot_dict_p is not None and bot_dict_base is not None:
                            c_bot_0 = self._resolve_boundary_term_val(bot_dict_base, term, comp_name, iso_parent)
                            c_bot_p = self._resolve_boundary_term_val(bot_dict_p, term, comp_name, iso_parent)
                            self.B_full[-1, comp_idx, m_idx] -= alpha * term["dG_bot"] * ((c_bot_p - c_bot_0) / delta_m[-1])

            # Restore perturbed primary
            u_work[:, m_idx] = u_curr[:, m_idx]
            c_eval[m_name].value[:] = u_curr[:, m_idx]

        evaluate_acid_base_speciation(c_eval, mp_eval)

    def load_state(self) -> None:
        """Loads current concentration state into u_curr and u_old."""
        for s_idx, s_obj in enumerate(self.species_struct):
            var = s_obj["var"]
            self.u_curr[:, s_idx] = np.asarray(var.value)
            self.u_old[:, s_idx] = (
                np.asarray(var.old.value)
                if hasattr(var, "old")
                else np.asarray(var.value)
            )
            max_c = np.max(np.abs(self.u_curr[:, s_idx]))
            if max_c > 1.0:
                self.atol_vec[s_idx] = max(self.atol_vec[s_idx], 1e-6 * max_c)
            if max_c > self.scale_vec[s_idx]:
                self.scale_vec[s_idx] = max_c

    def sync_to_variables(self, u_target: np.ndarray) -> None:
        """Updates CellVariables in-place with u_target."""
        for s_idx, s_obj in enumerate(self.species_struct):
            s_obj["var"].setValue(u_target[:, s_idx])

    def update_dynamic_transport(self, c_eval: Any, mp_eval: Any) -> None:
        """Rebuild transport stencils in-place for mixed species with state-dependent f_dis."""
        if not self.dynamic_mixed_indices:
            return
        f_map = evaluate_mixed_phase_fractions(
            c_eval,
            mp_eval,
            species_names=self._dynamic_mixed_names,
            update_mp=True,
        )
        N = self.num_cells
        for s_idx in self.dynamic_mixed_indices:
            cfg = self._mixed_transport_cfg[s_idx]
            f_dis = f_map.get(cfg["name"], 1.0)
            ab, b_t = build_two_phase_mixed_stencil(
                z=self.z,
                dx=self.vol,
                phi=self.phi_val,
                D_mol_raw=cfg["D_mol_raw"],
                D_bio=cfg["D_bio"],
                w_pw=cfg["w_pw"],
                w_solid=cfg["w_solid"],
                f_dis=f_dis,
                bc_props=cfg["bc_props"],
                D_irr=cfg["D_irr"],
                solid_scheme=self.solid_scheme,
                mp=mp_eval,
            )
            self.B_trans[:, s_idx] = ab[1, :]
            if N > 1:
                self.C[:-1, s_idx] = ab[0, 1:]
                self.A[1:, s_idx] = ab[2, :-1]
            self.b_transport[:, s_idx] = b_t

    def evaluate_transport_operator(self, u: np.ndarray) -> np.ndarray:
        """Computes T * u for all species: A * u_{i-1} + B_trans * u_i + C * u_{i+1}."""
        N, S = u.shape
        Tu = self.B_trans * u
        if N > 1:
            Tu[1:, :] += self.A[1:, :] * u[:-1, :]
            Tu[:-1, :] += self.C[:-1, :] * u[1:, :]
        return Tu


def run_non_steady_state_solver_monolithic(
    mp: Any,
    c: Any,
    species_list_full: list[str],
    species_list_partial: list[str],
    k: Any,
    diagenetic_reactions: Any,
    equilibrium_reactions: Any,
    mesh: Any,
    D_mol: Any,
    bc_map: dict[str, Any],
    z: np.ndarray,
    plot_queue: Any | None = None,
) -> tuple[int, float]:
    """Solves the non-steady state ADR reactive transport system using a Monolithic
    Block Newton-Raphson backend with LAPACK banded LU (``dgbsv``).
    """
    log_file = (
        open("solver_debug.log", "w", buffering=1)
        if getattr(mp, "verbose", False)
        else None
    )

    def _log(msg: str) -> None:
        if log_file:
            log_file.write(f"[{time.strftime('%X')}] {msg}\n")
            log_file.flush()

    dt_controller = AdaptiveDT(
        dt_min=getattr(mp, "dt_min", 1.0),
        dt_max=getattr(mp, "dt_max", 31536000.0),
        dt_initial=getattr(mp, "dt_init", getattr(mp, "dt_min", 1.0)),
        growth_factor=float(getattr(mp, "dt_growth_factor", 1.25)),
        cut_factor=float(getattr(mp, "dt_cut_factor", 0.5)),
    )

    msg_info = (
        "Starting Monolithic Block Newton-Raphson Solver. "
        f"dt_init: {get_time_units(dt_controller.dt):.2f~P}"
    )
    _log(msg_info)
    print(msg_info)

    species_struct = [{"name": s, "var": getattr(c, s)} for s in species_list_partial]
    mono_system = MonolithicNewtonSystem(
        species_struct=species_struct,
        mesh=mesh,
        mp=mp,
        bc_map=bc_map,
        D_mol=D_mol,
        z=z,
    )

    N = mono_system.num_cells
    S = mono_system.num_species

    requested_blas_threads = getattr(mp, "blas_threads", None)
    effective_blas_threads = recommended_blas_threads(S, requested=requested_blas_threads)
    _log(
        "Monolithic solver: BLAS thread limit = "
        f"{effective_blas_threads if effective_blas_threads is not None else 'environment default'} (S={S})"
    )

    # Newton convergence settings
    max_newton_iters = int(getattr(mp, "max_newton_iters", 8))
    newton_tol = float(getattr(mp, "newton_tol", 1e-2))
    newton_norm = getattr(mp, "newton_norm", "wrms")
    target_optimal_iters = int(getattr(mp, "newton_target_optimal", 4))
    max_acceptable_iters = int(getattr(mp, "newton_max_acceptable", 6))

    # Fast NumPy proxy containers
    c_numpy = data_container(
        {s: ArrayProxy(val.value if hasattr(val, "value") else val) for s, val in c.items()}
    )
    mp_numpy = data_container(mp)
    phi_val = mp.phi.value if hasattr(mp.phi, "value") else mp.phi
    mp_numpy.phi = ArrayProxy(phi_val)
    mp_numpy.in_solver = True

    f_res_scratch = data_container()

    # Chemical Jacobian evaluation strategy (Analytical vs Vectorized Finite Difference)
    use_numerical_jacobian = getattr(mp, "use_numerical_jacobian", False)
    jacobian_fn = None if use_numerical_jacobian else getattr(mp, "jacobian_fn", None)
    if jacobian_fn is None and not use_numerical_jacobian:
        jacobian_fn = getattr(diagenetic_reactions, "compute_chemical_jacobian", None)
    if jacobian_fn is None and not use_numerical_jacobian:
        rxn_mod = getattr(diagenetic_reactions, "__module__", None)
        if rxn_mod and rxn_mod in sys.modules:
            jacobian_fn = getattr(sys.modules[rxn_mod], "compute_chemical_jacobian", None)

    if jacobian_fn is not None:
        _log("Monolithic solver: Analytical chemical Jacobian enabled.")
        print("Monolithic solver: Analytical chemical Jacobian enabled.")
    else:
        _log("Monolithic solver: Finite-difference chemical Jacobian enabled.")
        print("Monolithic solver: Finite-difference chemical Jacobian enabled.")

    def _eval_rates(u_eval: np.ndarray, dt_step: float) -> dict[str, np.ndarray]:
        """Evaluates bulk reaction rates for a given concentration state."""
        for s_idx, s_name in enumerate(mono_system.species_names):
            c_numpy[s_name].value[:] = u_eval[:, s_idx]
        if mono_system.dynamic_mixed_indices or mono_system.has_species_resolved_diffusion:
            evaluate_acid_base_speciation(c_numpy, mp_numpy)
        if mono_system.dynamic_mixed_indices:
            evaluate_mixed_phase_fractions(
                c_numpy,
                mp_numpy,
                species_names=mono_system._dynamic_mixed_names,
                update_mp=True,
            )
        mp_numpy.current_dt = dt_step
        _, rates_out = diagenetic_reactions(mp_numpy, c_numpy, k, f=f_res_scratch)
        return {s: np.array(val, copy=True) for s, val in rates_out.items()}

    governor_stats = GovernorStats()
    video_dt_sec = parse_time_to_seconds(getattr(mp, "video_dt", None))
    last_video_time = -math.inf
    next_milestone_pct = 10
    t_end = getattr(mp, "t_end", math.inf)
    max_steps = getattr(mp, "max_steps", None)

    step = 0
    total_time = 0.0
    status = "Maximum steps or end time reached"
    current_dt = dt_controller.dt
    wall_start_time = time.perf_counter()
    total_newton_iters = 0

    try:
        with blas_thread_limit(effective_blas_threads):
            while (max_steps is None or step < max_steps) and total_time < t_end:
                step += 1

                for s_obj in species_struct:
                    s_obj["var"].updateOld()

                mono_system.load_state()
                u_old = mono_system.u_old.copy()

                step_converged = False
                step_first_attempt = True

                while not step_converged:
                    try:
                        # Current iterate starting at previous time step solution
                        u_curr = u_old.copy() if step_first_attempt else mono_system.u_curr.copy()
                        prev_wrms_err = math.inf

                        for iter_idx in range(1, max_newton_iters + 1):
                            total_newton_iters += 1
                            governor_stats.total_sweeps += 1

                            # 1. Evaluate base reaction rates & update dynamic mixed-phase transport
                            rates_base = _eval_rates(u_curr, current_dt)
                            mono_system.update_dynamic_transport(c_numpy, mp_numpy)

                            # 2. Form residual vector R = (eff_phi_vol / dt)*(u - u_old) + T*u - b_trans - vol*rates
                            Tu = mono_system.evaluate_transport_operator(u_curr)
                            R = (mono_system.eff_phi_vol / current_dt) * (u_curr - u_old) + Tu - mono_system.b_transport
                            if mono_system.has_species_resolved_diffusion:
                                R += mono_system.evaluate_species_resolved_residual(u_curr, c_numpy, mp_numpy)
                            for s_idx, s_name in enumerate(mono_system.species_names):
                                r_bulk = rates_base.get(s_name, 0.0)
                                if hasattr(r_bulk, "value"):
                                    r_bulk = np.asarray(r_bulk.value)
                                R[:, s_idx] -= mono_system.vol * r_bulk

                            # 3. Form Chemical Jacobian J_chem[:, s, m] = dR_s / dC_m
                            if jacobian_fn is not None:
                                mono_system.J_chem[:] = jacobian_fn(
                                    c_numpy, mp_numpy, k, mono_system.species_names
                                )
                            else:
                                mono_system.J_chem.fill(0.0)
                                eps_rel = 1e-7
                                for m_idx, m_name in enumerate(mono_system.species_names):
                                    cm = u_curr[:, m_idx]
                                    delta_m = eps_rel * np.maximum(np.abs(cm), 1e-6)

                                    u_curr[:, m_idx] += delta_m
                                    rates_pert = _eval_rates(u_curr, current_dt)
                                    u_curr[:, m_idx] -= delta_m

                                    for s_idx, s_name in enumerate(mono_system.species_names):
                                        r_p = rates_pert.get(s_name, 0.0)
                                        r_b = rates_base.get(s_name, 0.0)
                                        if hasattr(r_p, "value"):
                                            r_p = np.asarray(r_p.value)
                                        if hasattr(r_b, "value"):
                                            r_b = np.asarray(r_b.value)
                                        mono_system.J_chem[:, s_idx, m_idx] = (r_p - r_b) / delta_m

                            # 4 & 5. Assemble and solve linear system for delta_u
                            inv_dt = mono_system.eff_phi_vol / current_dt + mono_system.B_trans
                            mono_system.res[:] = -R

                            if mono_system.has_species_resolved_diffusion:
                                mono_system.assemble_species_resolved_jacobian(
                                    u_curr, c_numpy, mp_numpy, inv_dt, mono_system.J_chem
                                )
                                pack_block_tridiagonal_dgbsv_full(
                                    mono_system.A_full,
                                    mono_system.B_full,
                                    mono_system.C_full,
                                    mono_system.ab_banded_full,
                                )
                                solve_dgbsv_banded(
                                    S,
                                    mono_system.ab_banded_full,
                                    mono_system.res,
                                    mono_system.delta_u,
                                    bw=2 * S - 1,
                                )
                            else:
                                pack_block_tridiagonal_dgbsv_from_jacobian(
                                    mono_system.A,
                                    inv_dt,
                                    mono_system.C,
                                    mono_system.vol,
                                    mono_system.J_chem,
                                    mono_system.ab_banded,
                                )
                                solve_dgbsv_banded(
                                    S,
                                    mono_system.ab_banded,
                                    mono_system.res,
                                    mono_system.delta_u,
                                )

                            # 6. Backtracking line search with non-negativity protection
                            is_wrms_ls = (getattr(mp, "newton_line_search_norm", "l2") == "wrms")
                            if is_wrms_ls:
                                res_norm_curr = compute_weighted_residual_norm_wrms(
                                    R, inv_dt, u_curr, mono_system.atol_vec, newton_tol
                                )
                            else:
                                res_norm_curr = np.sqrt(np.mean(R**2))

                            alpha = 1.0
                            u_best = u_curr.copy()
                            min_res_norm = res_norm_curr
                            best_alpha = 1.0

                            for line_step in range(4):
                                u_trial = u_curr + alpha * mono_system.delta_u
                                neg_mask = u_trial < 0.0
                                if np.any(neg_mask):
                                    u_trial[neg_mask] = np.where(u_curr[neg_mask] < 1e-6, 0.0, 0.1 * u_curr[neg_mask])

                                rates_trial = _eval_rates(u_trial, current_dt)
                                mono_system.update_dynamic_transport(c_numpy, mp_numpy)
                                Tu_trial = mono_system.evaluate_transport_operator(u_trial)
                                R_trial = (mono_system.eff_phi_vol / current_dt) * (u_trial - u_old) + Tu_trial - mono_system.b_transport
                                if mono_system.has_species_resolved_diffusion:
                                    R_trial += mono_system.evaluate_species_resolved_residual(u_trial, c_numpy, mp_numpy)
                                for s_idx, s_name in enumerate(mono_system.species_names):
                                    r_bulk = rates_trial.get(s_name, 0.0)
                                    if hasattr(r_bulk, "value"):
                                        r_bulk = np.asarray(r_bulk.value)
                                    R_trial[:, s_idx] -= mono_system.vol * r_bulk

                                if is_wrms_ls:
                                    res_norm_trial = compute_weighted_residual_norm_wrms(
                                        R_trial, inv_dt, u_trial, mono_system.atol_vec, newton_tol
                                    )
                                else:
                                    res_norm_trial = np.sqrt(np.mean(R_trial**2))

                                if res_norm_trial < min_res_norm or line_step == 3:
                                    min_res_norm = res_norm_trial
                                    u_best = u_trial
                                    best_alpha = alpha
                                    break
                                alpha *= 0.5
                                u_best = u_trial
                                best_alpha = alpha

                            # 7. Check convergence on actual projected step
                            raw_newton_err = 0.0
                            err_by_sp = {}
                            is_wrms = (newton_norm == "wrms")
                            for s_idx in range(S):
                                atol_s = mono_system.atol_vec[s_idx]
                                if is_wrms:
                                    err_s = compute_species_residual_wrms(
                                        u_best[:, s_idx],
                                        u_curr[:, s_idx],
                                        inner_tol=newton_tol,
                                        atol=atol_s,
                                    )
                                else:
                                    err_s = compute_species_residual_linf(
                                        u_best[:, s_idx],
                                        u_curr[:, s_idx],
                                        inner_tol=newton_tol,
                                        atol=atol_s,
                                    )
                                err_by_sp[mono_system.species_names[s_idx]] = float(err_s)
                                raw_newton_err = max(raw_newton_err, err_s)

                            u_curr[:] = u_best

                            if getattr(mp, "verbose", False):
                                max_du_per_species = {
                                    mono_system.species_names[s]: float(np.max(np.abs(mono_system.delta_u[:, s])))
                                    for s in range(S)
                                }
                                top_sp = sorted(max_du_per_species.items(), key=lambda x: x[1], reverse=True)[:3]
                                print(
                                    f"  [Iter {iter_idx}] max_R={np.max(np.abs(R)):.2e}, "
                                    f"res_norm={min_res_norm:.2e}, "
                                    f"max_du={np.max(np.abs(mono_system.delta_u)):.2e} ({top_sp}), "
                                    f"alpha={best_alpha:.3f}, err={raw_newton_err:.2e} ({newton_norm})",
                                    flush=True,
                                )

                            res_tol = float(getattr(mp, "newton_res_tol", 1e-12))
                            res_converged = (min_res_norm <= 1e-6) if is_wrms_ls else (min_res_norm <= res_tol)
                            if raw_newton_err <= 1.0 or res_converged:
                                step_converged = True
                                last_iters = iter_idx
                                break

                        if not step_converged:
                            raise RuntimeError(
                                f"Newton iteration failed to converge in {max_newton_iters} iterations (err={raw_newton_err:.2e}, details={err_by_sp})"
                            )

                    except Exception as ex:
                        # Step failed: cut dt and retry
                        step_first_attempt = False
                        if getattr(mp, "verbose", False):
                            print(f"  [RETRY step {step} at time={get_time_units(total_time):.2f~P}] {ex}", flush=True)
                        current_dt = max(current_dt * dt_controller.cut_factor, dt_controller.dt_min)
                        dt_controller._dt = current_dt
                        if current_dt <= dt_controller.dt_min + 1e-15:
                            from mantis.errors import SolverError

                            raise SolverError(
                                f"Monolithic solver failed at dt_min: {ex}",
                                context="Monolithic solver",
                            ) from ex
                        continue

                # Step accepted
                governor_stats.total_steps += 1
                mono_system.sync_to_variables(u_curr)
                if mono_system.dynamic_mixed_indices or mono_system.has_species_resolved_diffusion:
                    evaluate_acid_base_speciation(c, mp)
                if mono_system.dynamic_mixed_indices:
                    evaluate_mixed_phase_fractions(
                        c,
                        mp,
                        species_names=mono_system._dynamic_mixed_names,
                        update_mp=True,
                    )
                total_time += current_dt

                # Optional post-step instantaneous reactions
                if hasattr(mp, "instantenous_reactions") and mp.instantenous_reactions:
                    try:
                        equilibrium_reactions(mp, c, k, None, rates_base, current_dt)
                    except Exception:
                        pass

                # Adapt dt based on Newton iterations
                if last_iters <= target_optimal_iters:
                    dt_controller._dt = min(current_dt * dt_controller.growth_factor, dt_controller.dt_max)
                    governor_stats.multi_sweep_sweeps += 1
                elif last_iters <= max_acceptable_iters:
                    dt_controller._dt = min(current_dt * 1.05, dt_controller.dt_max)
                else:
                    dt_controller._dt = max(current_dt * 0.85, dt_controller.dt_min)
                    governor_stats.graceful_sweeps += 1
                current_dt = dt_controller._dt

                # Milestone reporting
                pct = int((total_time / t_end) * 100) if t_end < math.inf else 0
                if step % 25 == 0 or pct >= next_milestone_pct:
                    t_str = f"{get_time_units(total_time):.1f~P}"
                    dt_str = f"{get_time_units(current_dt):.2f~P}"
                    print(f"Step {step}, time={t_str} ({pct}%), dt={dt_str}, iters={last_iters}", flush=True)
                    if pct >= next_milestone_pct:
                        next_milestone_pct += 10

                # Grid-independent spatial L2 steady-state check
                dz_weights = (mono_system.vol / np.sum(mono_system.vol))[:, None]
                rms_change_per_sp = np.sqrt(np.sum(((u_curr - u_old)**2) * dz_weights, axis=0))
                rms_change = float(np.max(rms_change_per_sp))

                steady_tol = getattr(mp, "steady_state_tolerance", None)
                if steady_tol is None:
                    dt_tol = getattr(mp, "dt_tolerance", None)
                    if dt_tol is not None and dt_tol > 1e-11:
                        steady_tol = dt_tol

                if steady_tol is not None and rms_change < steady_tol and step > 5:
                    status = f"Steady State Met: rms_change {rms_change:.2e} < tolerance {steady_tol:.2e}"
                    print(f"\n[Solver] {status} at time={get_time_units(total_time):.2f~P} (step {step}).", flush=True)
                    break

                # Live plotting / Video frame dispatch
                if plot_queue is not None and video_dt_sec is not None:
                    if (total_time - last_video_time) >= video_dt_sec or step == 1 or total_time >= t_end:
                        last_video_time = total_time
                        title_str = f"Time: {get_time_units(total_time):.2f~P}"
                        write_to_queue_async(
                            plot_queue,
                            mp,
                            c,
                            getattr(mp, "k", k),
                            species_list_full,
                            z,
                            D_mol,
                            diagenetic_reactions,
                            equilibrium_reactions,
                            current_dt,
                            title_str,
                        )

    except KeyboardInterrupt:
        status = "Interrupted by user"
        print(f"\nSimulation interrupted by user at step {step}.")
    except Exception as e:
        status = f"Solver crashed: {e}"
        print(f"\nSimulation failed: {e}")
        traceback.print_exc()

    wall_total = time.perf_counter() - wall_start_time
    swp_per_sec = (total_newton_iters / wall_total) if wall_total > 0 else 0.0

    print(
        f"\nFinal Report: {status} in {step} steps ({total_newton_iters} total Newton iterations, "
        f"{swp_per_sec:.2f} it/s). Total Wall Time: {wall_total:.1f}s",
        flush=True,
    )

    if plot_queue is not None:
        title_str = f"Final Time: {get_time_units(total_time):.2f~P}"
        write_to_queue_async(
            plot_queue,
            mp,
            c,
            getattr(mp, "k", k),
            species_list_full,
            z,
            D_mol,
            diagenetic_reactions,
            equilibrium_reactions,
            current_dt,
            title_str,
        )

    # Save final results
    experiment = getattr(mp, "experiment", "model_output")
    state_out = f"{experiment}_state.npz"
    try:
        save_state(c, state_out, mp=mp)
        print(f"State saved to {state_out}")
    except Exception as e:
        print(f"Could not save state: {e}")

    # Save final PDF if plot_queue is None and layout_file is specified
    if hasattr(mp, "layout_file") and mp.layout_file and plot_queue is None:
        save_final_pdf(
            mp,
            c,
            k,
            species_list_full,
            z,
            D_mol,
            diagenetic_reactions,
            equilibrium_reactions,
        )

    return step, 0.0
