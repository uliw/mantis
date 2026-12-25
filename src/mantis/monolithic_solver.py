# Mantis-RTM: A Python library for reaction-transport modeling
#
# Copyright (C), 2026 - Ulrich G. Wortmann
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or (at
# your option) any later version.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Monolithic Block Newton-Raphson Solver for MANTIS.

Solves the coupled non-steady-state reactive-transport system as a monolithic
nonlinear system using a banded LAPACK LU solver (``dgbsv``) fed by a
Numba-accelerated band packer.

Eliminates decoupled Picard/Gauss-Seidel cross-species lag oscillations by
solving all chemical species simultaneously with a fully coupled chemical Jacobian.
"""

from __future__ import annotations

import contextlib
import copy
import math
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, overload

import numpy as np

from .diff_lib import (
    ArrayProxy,
    advance_age_coupled_porosity,
    build_species_resolved_flux_spec,
    compute_compaction_face_fluxes,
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
from .live_plot_lib import parse_time_to_seconds, write_to_queue_async
from .solvers_numba import (
    blas_thread_limit,
    compute_species_residual_linf,
    compute_species_residual_wrms,
    compute_weighted_residual_norm_wrms,
    pack_block_tridiagonal_dgbsv_from_jacobian,
    pack_block_tridiagonal_dgbsv_full,
    recommended_blas_threads,
    solve_dgbsv_banded,
)
from .species_parser import get_l_mass

SEC_PER_YEAR = 365.25 * 86400.0


@dataclass
class AdaptiveDT:
    """PID-controlled adaptive time stepping with optional failure governors.

    Adapts step sizes using a standard PID controller
    ``(err_prev / err)**kP * (err_ref / err)**kI * (err_ref / err_prev)**kD``
    with optional failure-ceiling (``enable_failure_ceiling``) and MTTF
    governor (``enable_mttf_governor``) safeguards.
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
        """Clamp the initial step size and initialize optional failure-ceiling state."""
        self._dt = max(self.dt_min, min(self.dt_initial, self.dt_max))
        self._dt_prev = self._dt
        self._base_growth_factor = self.growth_factor
        if self.enable_failure_ceiling:
            self._dt_ceiling = self.dt_max
            self._failed_dt = self.dt_max
            self._steps_at_ceiling = 0

    @property
    def dt(self) -> float:
        """Current adaptive time step size [s]."""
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


@overload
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
    return_flux_meta: Literal[False] = False,
    F_faces: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]: ...


@overload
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
    *,
    return_flux_meta: Literal[True],
    F_faces: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]: ...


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
    return_flux_meta: bool = False,
    F_faces: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Construct the exact 1D tridiagonal finite-volume transport stencil in pure NumPy.

    When ``D_irr`` is provided, ``b_transport`` also includes bio-irrigation
    source terms in addition to boundary flux contributions.

    Returns
    -------
    tuple
        ``(ab, b_transport)`` when ``return_flux_meta=False``, or
        ``(ab, b_transport, flux_meta)`` when ``return_flux_meta=True``, where:

        - ``ab``: shape ``(3, N)`` banded matrix (row 0: upper, row 1: diag, row 2: lower).
        - ``b_transport``: shape ``(N,)`` boundary flux and bio-irrigation RHS vector.
        - ``flux_meta``: ``dict[str, Any]`` containing boundary and bio-irrigation
          flux metadata keys (``top_type``, ``top_val``, ``top_diag``, ``a_in_diag``,
          ``a_in_rhs``, ``b_top_rhs``, ``bot_type``, ``bot_val``, ``bot_diag``,
          ``a_out_diag``, ``a_out_rhs``, ``b_bot_rhs``, ``irr_phi_dx``,
          ``irr_f_dis``, ``irr_f0``).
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
    if F_faces is not None:
        F_face = np.asarray(F_faces[1:-1], dtype=np.float64)
    else:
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

    top_diag = 0.0
    b_top_rhs = 0.0
    a_in_diag = 0.0
    a_in_rhs = 0.0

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

        F_top = float(F_faces[0]) if F_faces is not None else float(phi_top * w_arr[0])
        Pe_top = F_top / np.maximum(D_top, 1e-30)
        A_top = np.maximum(0.0, (1.0 - 0.1 * np.abs(Pe_top))**5)
        a_in_diag = float(D_top * A_top + np.maximum(-F_top, 0.0))
        a_in_rhs = float(D_top * A_top + np.maximum(F_top, 0.0))
        ab[1, 0] += a_in_diag
        b_top_rhs = float(a_in_rhs * top_val)
        b_transport[0] += b_top_rhs
        top_diag = a_in_diag
    elif bc_type in ("Robin", "particulate"):
        b_top_rhs = float(top_val)
        b_transport[0] += b_top_rhs
    elif bc_type == "Neumann":
        # Gradient dC/dz = top_val. Diffusive inflow flux = -eff_phi * D * dC/dz
        b_top_rhs = -float(phi_top * d_cell_0 * top_val)
        b_transport[0] += b_top_rhs

    # Right boundary (z=L):
    bot_type = bc_props.get("bot_type", "Neumann")
    bot_val = float(bc_props.get("bot", 0.0))
    bot_diag = 0.0
    b_bot_rhs = 0.0
    a_out_diag = 0.0
    a_out_rhs = 0.0

    if bot_type == "Neumann":
        # Outflow advection carries mass out
        bot_diag = float(F_faces[-1]) if F_faces is not None else float(eff_phi_arr[-1] * w_arr[-1])
        ab[1, -1] += bot_diag
        if bot_val != 0.0:
            b_bot_rhs = -float(eff_phi_arr[-1] * float(D_cell_arr[-1]) * bot_val)
            b_transport[-1] += b_bot_rhs
    elif bot_type == "Dirichlet":
        d_bot = (z[-1] - z[-2]) / 2.0
        phi_bot = eff_phi_arr[-1]
        d_cell_L = max(float(D_cell_arr[-1]), 1e-30)
        D_bot = (phi_bot * d_cell_L) / d_bot
        F_bot = float(F_faces[-1]) if F_faces is not None else float(phi_bot * w_arr[-1])
        Pe_bot = F_bot / np.maximum(D_bot, 1e-30)
        A_bot = np.maximum(0.0, (1.0 - 0.1 * np.abs(Pe_bot))**5)
        a_out_diag = float(D_bot * A_bot + np.maximum(F_bot, 0.0))
        a_out_rhs = float(D_bot * A_bot + np.maximum(-F_bot, 0.0))
        ab[1, -1] += a_out_diag
        b_bot_rhs = float(a_out_rhs * bot_val)
        b_transport[-1] += b_bot_rhs
        bot_diag = a_out_diag

    # Bio-irrigation (non-local exchange for dissolved and mixed species)
    irr_phi_dx: np.ndarray | None = None
    irr_f_dis: float | np.ndarray | None = None
    irr_f0 = 1.0
    if (is_dissolved or sp_phase == "mixed") and D_irr is not None:
        irr_arr = np.asarray(D_irr, dtype=np.float64)
        if np.any(irr_arr > 0):
            phi_pw = np.asarray(phi.value if hasattr(phi, "value") else phi, dtype=np.float64)
            f_dis_arr: float | np.ndarray = (
                np.asarray(f_dis, dtype=np.float64)
                if (sp_phase == "mixed" and f_dis is not None)
                else 1.0
            )
            irr_phi_dx = phi_pw * irr_arr * dx
            irr_coeff = irr_phi_dx * f_dis_arr
            ab[1, :] += irr_coeff
            b_transport += irr_phi_dx * top_val
            irr_f_dis = f_dis_arr

    if return_flux_meta:
        flux_meta: dict[str, Any] = {
            "top_type": bc_type,
            "top_val": top_val,
            "top_diag": top_diag,
            "a_in_diag": a_in_diag,
            "a_in_rhs": a_in_rhs,
            "b_top_rhs": b_top_rhs,
            "bot_type": bot_type,
            "bot_val": bot_val,
            "bot_diag": bot_diag,
            "a_out_diag": a_out_diag,
            "a_out_rhs": a_out_rhs,
            "b_bot_rhs": b_bot_rhs,
            "irr_phi_dx": irr_phi_dx,
            "irr_f_dis": irr_f_dis,
            "irr_f0": irr_f0,
        }
        return ab, b_transport, flux_meta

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
    F_face_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Patankar power-law (or upwind) finite-volume face conductances (aE, aW)."""
    eff_phi_face = 0.5 * (eff_phi_arr[:-1] + eff_phi_arr[1:])
    G = (eff_phi_face * _harmonic_face_mean(D_arr)) / d_centers
    F = (
        np.asarray(F_face_override, dtype=np.float64)
        if F_face_override is not None
        else 0.5 * (eff_phi_arr[:-1] * w_arr[:-1] + eff_phi_arr[1:] * w_arr[1:])
    )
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
    F_override: float | None = None,
) -> tuple[float, float]:
    """Compute boundary face weights (diag_weight, rhs_weight) for a single mobile phase."""
    if delta_dbl > 0.0 and D_b > 1e-30:
        d_free_base = D_b if D_mol_b is None else max(float(D_mol_b), 1e-30)
        theta2 = max(1.0 - np.log(max(phi_b, 1e-4) ** 2), 1.0)
        D_cond = 1.0 / (dz_b / (phi_b * D_b) + delta_dbl / (d_free_base * theta2))
    else:
        D_cond = (phi_b * D_b) / dz_b
    F_b = float(F_override) if F_override is not None else phi_b * w_b
    Pe_b = F_b / max(D_cond, 1e-30)
    A_b = max(0.0, (1.0 - 0.1 * abs(Pe_b)) ** 5)
    if is_outflow_right:
        return D_cond * A_b + max(F_b, 0.0), D_cond * A_b + max(-F_b, 0.0)
    return D_cond * A_b + max(-F_b, 0.0), D_cond * A_b + max(F_b, 0.0)


@overload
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
    return_flux_meta: Literal[False] = False,
    F_pw_faces: np.ndarray | None = None,
    F_solid_faces: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]: ...


@overload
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
    *,
    return_flux_meta: Literal[True],
    F_pw_faces: np.ndarray | None = None,
    F_solid_faces: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]: ...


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
    return_flux_meta: bool = False,
    F_pw_faces: np.ndarray | None = None,
    F_solid_faces: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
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
    aE_liq, aW_liq = _phase_face_weights(
        eff_phi_arr,
        D_liq_arr,
        w_pw_arr,
        d_centers,
        scheme="powerlaw",
        F_face_override=(F_pw_faces[1:-1] if F_pw_faces is not None else None),
    )
    sorb_scheme = "upwind" if (solid_scheme == "upwind" and not is_dissolved) else "powerlaw"
    aE_sorb, aW_sorb = _phase_face_weights(
        eff_phi_arr,
        D_bio_arr,
        w_sol_arr,
        d_centers,
        scheme=sorb_scheme,
        F_face_override=(F_solid_faces[1:-1] if F_solid_faces is not None else None),
    )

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
    top_diag = 0.0
    b_top_rhs = 0.0
    a_in_diag = 0.0
    a_in_rhs = 0.0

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
            F_override=(float(F_pw_faces[0]) if F_pw_faces is not None else None),
        )
        # Solid/sorbed particles cannot diffuse across the SWI into overlying bottom water via D_bio;
        # retain advective burial inflow (w_sol) while setting top solid diffusive conductance to 0.
        d_in_s, r_in_s = _phase_boundary_weights(
            phi_top,
            0.0,
            float(w_sol_arr[0]),
            d_top,
            F_override=(float(F_solid_faces[0]) if F_solid_faces is not None else None),
        )
        a_in_diag = float(d_in_l * f_arr[0] + d_in_s * f_sorb[0])
        a_in_rhs = float(r_in_l * f_arr[0] + r_in_s * f_sorb[0])
        ab[1, 0] += a_in_diag
        b_top_rhs = float(a_in_rhs * top_val)
        b_transport[0] += b_top_rhs
        top_diag = a_in_diag
    elif bc_type in ("Robin", "particulate"):
        b_top_rhs = float(top_val)
        b_transport[0] += b_top_rhs
    elif bc_type == "Neumann":
        b_top_rhs = -float(phi_top * (f_arr[0] * D_liq_arr[0] + f_sorb[0] * D_bio_arr[0]) * top_val)
        b_transport[0] += b_top_rhs

    # Right boundary (z = L)
    bot_type = bc_props.get("bot_type", "Neumann")
    bot_val = float(bc_props.get("bot", 0.0))
    bot_diag = 0.0
    b_bot_rhs = 0.0
    a_out_diag = 0.0
    a_out_rhs = 0.0

    if bot_type == "Neumann":
        f_bot_l = float(F_pw_faces[-1]) if F_pw_faces is not None else float(eff_phi_arr[-1] * w_pw_arr[-1])
        f_bot_s = float(F_solid_faces[-1]) if F_solid_faces is not None else float(eff_phi_arr[-1] * w_sol_arr[-1])
        bot_diag = float(f_arr[-1] * f_bot_l + f_sorb[-1] * f_bot_s)
        ab[1, -1] += bot_diag
        if bot_val != 0.0:
            b_bot_rhs = -float(eff_phi_arr[-1] * (f_arr[-1] * D_liq_arr[-1] + f_sorb[-1] * D_bio_arr[-1]) * bot_val)
            b_transport[-1] += b_bot_rhs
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
            F_override=(float(F_pw_faces[-1]) if F_pw_faces is not None else None),
        )
        d_out_s, r_out_s = _phase_boundary_weights(
            phi_bot,
            float(D_bio_arr[-1]),
            float(w_sol_arr[-1]),
            d_bot,
            is_outflow_right=True,
            F_override=(float(F_solid_faces[-1]) if F_solid_faces is not None else None),
        )
        a_out_diag = float(d_out_l * f_arr[-1] + d_out_s * f_sorb[-1])
        a_out_rhs = float(r_out_l * f_arr[-1] + r_out_s * f_sorb[-1])
        ab[1, -1] += a_out_diag
        b_bot_rhs = float(a_out_rhs * bot_val)
        b_transport[-1] += b_bot_rhs
        bot_diag = a_out_diag

    # Bio-irrigation (porewater exchange)
    irr_phi_dx: np.ndarray | None = None
    irr_f_dis: np.ndarray | None = None
    irr_f0 = float(f_arr[0])
    if D_irr is not None:
        irr_arr = np.asarray(D_irr, dtype=np.float64)
        if np.any(irr_arr > 0):
            phi_pw = _to_arr(phi)
            irr_phi_dx = phi_pw * irr_arr * dx
            ab[1, :] += irr_phi_dx * f_arr
            b_transport += irr_phi_dx * irr_f0 * top_val
            irr_f_dis = f_arr

    if return_flux_meta:
        flux_meta: dict[str, Any] = {
            "top_type": bc_type,
            "top_val": top_val,
            "top_diag": top_diag,
            "a_in_diag": a_in_diag,
            "a_in_rhs": a_in_rhs,
            "b_top_rhs": b_top_rhs,
            "bot_type": bot_type,
            "bot_val": bot_val,
            "bot_diag": bot_diag,
            "a_out_diag": a_out_diag,
            "a_out_rhs": a_out_rhs,
            "b_bot_rhs": b_bot_rhs,
            "irr_phi_dx": irr_phi_dx,
            "irr_f_dis": irr_f_dis,
            "irr_f0": irr_f0,
        }
        return ab, b_transport, flux_meta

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
        """Record sweep statistics for an accepted time step."""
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
        """Record sweep count and truncated reason for a rejected time step."""
        self.total_sweeps += sweeps
        self.rejected_sweeps += sweeps
        short_reason = reason.split("\n")[0][:60]
        self.rejected_reasons[short_reason] = (
            self.rejected_reasons.get(short_reason, 0) + 1
        )

    def format_summary(self) -> str:
        """Format a human-readable summary of accumulated sweep and governor counts."""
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
        """Initialize the monolithic block-tridiagonal system state and transport operators."""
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
        self.eff_phi_vol_old = np.zeros((N, S), dtype=np.float64)
        self._F_pw_faces: np.ndarray | None = None
        self._F_solid_faces: np.ndarray | None = None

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

        self.bc_map = bc_map if bc_map is not None else {}
        self.D_mol = D_mol
        self._species_defs = species_defs
        self._speciation_defs = speciation_defs
        self._species_index_map: dict[str, int] = {
            name: idx for idx, name in enumerate(self.species_names)
        }
        self._boundary_flux_meta: list[dict[str, Any]] = [{} for _ in range(S)]

        newton_atol_base = float(getattr(mp, "newton_atol", 1e-6))
        species_atol_map = getattr(mp, "species_atol", {})
        self.atol_vec = np.full(S, newton_atol_base, dtype=np.float64)

        for s_idx, s_obj in enumerate(species_struct):
            name = s_obj["name"]
            if name in species_atol_map:
                self.atol_vec[s_idx] = float(species_atol_map[name])
            elif "atol" in s_obj:
                self.atol_vec[s_idx] = float(s_obj["atol"])
            else:
                var_val = np.asarray(s_obj["var"].value)
                max_c = np.max(np.abs(var_val)) if len(var_val) > 0 else 0.0
                if max_c > 1.0:
                    self.atol_vec[s_idx] = max(newton_atol_base, 1e-6 * max_c)

            self._build_species_stencil(s_idx, mp=mp)

        self.eff_phi_vol_old[:] = self.eff_phi_vol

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

        self._init_species_resolved_diffusion(mp, species_defs, speciation_defs)

        self.scale_vec = np.ones(S, dtype=np.float64)
        for s_idx in range(S):
            b0 = self.b_transport[0, s_idx]
            B0 = self.B_trans[0, s_idx]
            bc_c = abs(b0 / B0) if B0 != 0 else 0.0
            self.scale_vec[s_idx] = max(bc_c, 1.0)

    def _build_species_stencil(self, s_idx: int, mp: Any | None = None) -> None:
        """Build or rebuild the 1D transport stencil and boundary flux metadata for species ``s_idx``."""
        mp_eval = self.mp if mp is None else mp
        N = self.num_cells
        s_obj = self.species_struct[s_idx]
        name = s_obj["name"]
        props = self.bc_map.get(name, {})
        phi_val = self.phi_val
        D_mol = self.D_mol
        solid_scheme = self.solid_scheme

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

        D_eff = s_obj.get("D_total", None)
        w_val = getattr(mp_eval, "w", 0.0)
        if D_eff is None and sp_phase == "mixed":
            D_mol_val = getattr(D_mol, name, 0.0) if D_mol is not None else 0.0
            D_bio_val = getattr(D_mol, "D_bio", 0.0) if D_mol is not None else 0.0
            f_dis = getattr(mp_eval, f"{name}_dis_frac", getattr(mp_eval, f"{name.lower()}_dis_frac", None))
            if f_dis is None:
                f_dis = getattr(mp_eval, "fe2_dis_frac", getattr(mp_eval, f"{name}_dissolved", getattr(mp_eval, "Fe2_diss", 1.0)))
            f_dis = np.asarray(f_dis, dtype=np.float64)

            d_diss_stored = getattr(D_mol, f"{name}_diss_frac", 1.0) if D_mol is not None else 1.0
            d_stored_arr = np.asarray(d_diss_stored, dtype=np.float64)
            if np.all(d_stored_arr == 1.0):
                D_mol_raw = D_mol_val
            else:
                D_mol_raw = np.asarray(D_mol_val, dtype=np.float64) / np.maximum(d_stored_arr, 1e-30)

            adv_val = float(getattr(mp_eval, "advection", 0.0))
            w_pw, w_solid_comp = compute_compaction_velocities(w_val, adv_val, phi_val)
            w_solid: Any = w_solid_comp if not is_diss else w_val

            f_pw_use = self._F_pw_faces if is_diss else None
            f_sol_use = self._F_solid_faces if not is_diss else None
            ab, b_t, flux_meta = build_two_phase_mixed_stencil(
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
                mp=mp_eval,
                return_flux_meta=True,
                F_pw_faces=f_pw_use,
                F_solid_faces=f_sol_use,
            )

            is_dyn = (
                is_mixed_species_dynamic(name, self._species_defs, self._speciation_defs, mp_eval)
                if (self._species_defs and name in self._species_defs)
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
                "F_pw_faces": f_pw_use,
                "F_solid_faces": f_sol_use,
            }
        else:
            bt_solutes = bool(getattr(mp_eval, "BT_solutes", True)) if mp_eval is not None else True
            D_mol_val = getattr(D_mol, name, 0.0) if D_mol is not None else 0.0
            if D_eff is None:
                D_bio_val = getattr(D_mol, "D_bio", 0.0) if D_mol is not None else 0.0
                if is_diss:
                    D_eff = np.maximum(D_mol_val + (D_bio_val if bt_solutes else 0.0), 1e-20)
                else:
                    D_eff = np.maximum(D_bio_val, 1e-20)
            adv_val = float(getattr(mp_eval, "advection", 0.0))
            w_pw_comp, w_solid_comp = compute_compaction_velocities(w_val, adv_val, phi_val)
            w_val = w_pw_comp if is_diss else w_solid_comp

            ab, b_t, flux_meta = build_native_1d_transport_stencil(
                z=self.z,
                dx=self.vol,
                phi=phi_val,
                D_cell=D_eff,
                w=w_val,
                bc_props=props,
                D_irr=D_irr_val,
                solid_scheme=solid_scheme,
                mp=mp_eval,
                f_dis=None,
                D_mol_cell=(
                    D_mol_val
                    if (is_diss and D_mol is not None and hasattr(D_mol, name))
                    else None
                ),
                return_flux_meta=True,
                F_faces=(self._F_pw_faces if is_diss else self._F_solid_faces),
            )

        self.B_trans[:, s_idx] = ab[1, :]
        if N > 1:
            self.C[:-1, s_idx] = ab[0, 1:]
            self.A[1:, s_idx] = ab[2, :-1]
        self.b_transport[:, s_idx] = b_t
        self._boundary_flux_meta[s_idx] = flux_meta

    def _compute_dissolved_diff_conductances(
        self,
        D_mol_arr: np.ndarray,
        D_bio_eff: np.ndarray,
        w_pw_arr: np.ndarray,
        bc_props: dict[str, Any],
        mp: Any,
        F_pw_faces: np.ndarray | None = None,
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
            F_int = (
                np.asarray(F_pw_faces[1:-1], dtype=np.float64)
                if F_pw_faces is not None
                else 0.5 * (phi_arr[:-1] * w_pw_arr[:-1] + phi_arr[1:] * w_pw_arr[1:])
            )
            aE, _ = _phase_face_weights(
                phi_arr, D_eff, w_pw_arr, d_centers, scheme="powerlaw", F_face_override=F_int
            )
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
            F_top_use = float(F_pw_faces[0]) if F_pw_faces is not None else phi_top * float(w_pw_arr[0])
            d_in, _ = _phase_boundary_weights(
                phi_top,
                float(D_eff[0]),
                float(w_pw_arr[0]),
                float(self.z[0]),
                delta_dbl=delta_val,
                is_outflow_right=False,
                D_mol_b=float(d_mol[0]),
                F_override=F_top_use,
            )
            G_top = d_in - max(-F_top_use, 0.0)

        G_bot = 0.0
        if bc_props.get("bot_type", "Neumann") == "Dirichlet" and N > 1:
            phi_bot = float(phi_arr[-1])
            d_bot = float(self.z[-1] - self.z[-2]) / 2.0
            F_bot_use = float(F_pw_faces[-1]) if F_pw_faces is not None else phi_bot * float(w_pw_arr[-1])
            d_out, _ = _phase_boundary_weights(
                phi_bot,
                float(D_eff[-1]),
                float(w_pw_arr[-1]),
                d_bot,
                is_outflow_right=True,
                F_override=F_bot_use,
            )
            G_bot = d_out - max(F_bot_use, 0.0)

        return G_int, float(G_top), float(G_bot)

    def _refresh_species_resolved_conductances(self, mp: Any) -> bool:
        """Compute or refresh differential diffusive conductances and boundary caches."""
        self._spec_res_cfg = build_species_resolved_flux_spec(
            self.species_names, self._species_defs, self._speciation_defs, self.D_mol, mp
        )
        if self._spec_res_cfg is None:
            return False

        N = self.num_cells
        self._spec_primary_indices = self._spec_res_cfg["spec_primary_indices"]
        self._spec_components = []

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
                comp_cfg["D_ref"], D_bio_eff, w_pw_arr, bc_props, mp, F_pw_faces=self._F_pw_faces
            )
            has_top = bc_props.get("type", "Dirichlet") in ("Dirichlet", "dissolved")
            has_bot = bc_props.get("bot_type", "Neumann") == "Dirichlet"
            any_top_dir = any_top_dir or has_top
            any_bot_dir = any_bot_dir or has_bot

            term_entries = []
            for term in comp_cfg["terms"]:
                G_int_sub, G_top_sub, G_bot_sub = self._compute_dissolved_diff_conductances(
                    term["D_mol"], D_bio_eff, w_pw_arr, bc_props, mp, F_pw_faces=self._F_pw_faces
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
            return False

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

        self._any_top_dir = any_top_dir
        self._any_bot_dir = any_bot_dir
        self._spec_comp_by_idx = {
            comp["comp_idx"]: comp for comp in self._spec_components
        }
        self._spec_relevant_names = {
            self.species_names[idx] for idx in self._spec_primary_indices
        }
        for comp in self._spec_components:
            self._spec_relevant_names.add(comp["comp_name"])
            if comp.get("iso_parent"):
                self._spec_relevant_names.add(comp["iso_parent"])

        self._unique_sub_keys = []
        seen_keys: set[tuple[str, str | None, str, str | None]] = set()
        for comp in self._spec_components:
            iso_p = comp["iso_parent"]
            c_name = comp["comp_name"]
            for term in comp["terms"]:
                key = (term["sub_name"], iso_p, c_name if iso_p else "", term["iso_sub_name"])
                if key not in seen_keys:
                    seen_keys.add(key)
                    self._unique_sub_keys.append(key)
        return True

    def _init_species_resolved_diffusion(
        self,
        mp: Any,
        species_defs: dict[str, Any],
        speciation_defs: dict[str, Any],
    ) -> None:
        """Precompute differential diffusive conductances and boundary data for speciated pools."""
        self.has_species_resolved_diffusion = self._refresh_species_resolved_conductances(mp)
        if not self.has_species_resolved_diffusion:
            return

        N, S = self.num_cells, self.num_species
        # Allocate dense block-tridiagonal Jacobian buffers (bandwidth 2*S - 1)
        bw = 2 * S - 1
        self.A_full = np.zeros((N, S, S), dtype=np.float64)
        self.B_full = np.zeros((N, S, S), dtype=np.float64)
        self.C_full = np.zeros((N, S, S), dtype=np.float64)
        self.ab_banded_full = np.zeros((3 * bw + 1, N * S), dtype=np.float64, order="F")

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
        """Load current concentration state into u_curr and u_old."""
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
        """Update CellVariables in-place with u_target."""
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
            ab, b_t, flux_meta = build_two_phase_mixed_stencil(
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
                return_flux_meta=True,
                F_pw_faces=cfg.get("F_pw_faces"),
                F_solid_faces=cfg.get("F_solid_faces"),
            )
            self.B_trans[:, s_idx] = ab[1, :]
            if N > 1:
                self.C[:-1, s_idx] = ab[0, 1:]
                self.A[1:, s_idx] = ab[2, :-1]
            self.b_transport[:, s_idx] = b_t
            self._boundary_flux_meta[s_idx] = flux_meta

    def update_transport(
        self,
        mp: Any | None = None,
        *,
        w: float | np.ndarray | None = None,
        phi: np.ndarray | None = None,
        dphi_dt: np.ndarray | None = None,
        recompute_D_mol: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        """Rebuild all transport stencils for updated sedimentation rate ``w`` or porosity ``phi``."""
        mp_eval = self.mp if mp is None else mp
        if phi is not None:
            phi_arr = np.asarray(phi, dtype=np.float64)
            self.phi_val = phi_arr
            if recompute_D_mol is not None:
                recompute_D_mol(phi_arr)

        w_use = getattr(mp_eval, "w", 0.0) if w is None else w
        adv_val = float(getattr(mp_eval, "advection", 0.0))
        if dphi_dt is not None:
            F_pw_faces, F_solid_faces, _, _ = compute_compaction_face_fluxes(
                w_use, adv_val, self.phi_val, dphi_dt=dphi_dt, dx=self.vol
            )
            self._F_pw_faces = F_pw_faces
            self._F_solid_faces = F_solid_faces
        else:
            self._F_pw_faces = None
            self._F_solid_faces = None

        for s_idx in range(self.num_species):
            self._build_species_stencil(s_idx, mp=mp_eval)
            b0 = self.b_transport[0, s_idx]
            B0 = self.B_trans[0, s_idx]
            bc_c = abs(b0 / B0) if B0 != 0 else 0.0
            self.scale_vec[s_idx] = max(self.scale_vec[s_idx], bc_c, 1.0)

        if self.has_species_resolved_diffusion:
            self._refresh_species_resolved_conductances(mp_eval)

    def update_boundary_conditions(self, changed_species: Sequence[str], mp: Any | None = None) -> None:
        """Rebuild transport stencils and boundary speciation caches for species with updated BCs."""
        mp_eval = self.mp if mp is None else mp
        for sp_name in changed_species:
            s_idx = self._species_index_map.get(sp_name)
            if s_idx is None:
                continue
            self._build_species_stencil(s_idx, mp=mp_eval)
            b0 = self.b_transport[0, s_idx]
            B0 = self.B_trans[0, s_idx]
            bc_c = abs(b0 / B0) if B0 != 0 else 0.0
            self.scale_vec[s_idx] = max(bc_c, 1.0)

        if self.has_species_resolved_diffusion and any(
            sp in self._spec_relevant_names for sp in changed_species
        ):
            self._c_top_sub_const = (
                evaluate_boundary_speciation(self.bc_map, mp_eval, side="top")
                if (self._any_top_dir and not self._top_non_dir_primaries)
                else None
            )
            self._c_bot_sub_const = (
                evaluate_boundary_speciation(self.bc_map, mp_eval, side="bot")
                if (self._any_bot_dir and not self._bot_non_dir_primaries)
                else None
            )

    def compute_boundary_flux(
        self,
        s_idx: int,
        u_eval: np.ndarray,
        side: str,
        c_eval: Any | None = None,
        mp_eval: Any | None = None,
    ) -> float:
        """Compute exact downward finite-volume flux (mol/(m^2*s)) at top (z=0) or bottom (z=L)."""
        meta = self._boundary_flux_meta[s_idx]
        u_col = u_eval[:, s_idx]
        if side == "top":
            flux = float(meta["b_top_rhs"] - meta["top_diag"] * u_col[0])
            irr_phi_dx = meta.get("irr_phi_dx")
            if irr_phi_dx is not None:
                flux += float(
                    np.sum(irr_phi_dx * (meta["irr_f0"] * meta["top_val"] - meta["irr_f_dis"] * u_col))
                )
        elif side in ("bot", "bottom"):
            flux = float(meta["bot_diag"] * u_col[-1] - meta["b_bot_rhs"])
        else:
            raise ValueError(f"Invalid boundary side '{side}'; expected 'top' or 'bot'.")

        if self.has_species_resolved_diffusion:
            comp = self._spec_comp_by_idx.get(s_idx)
            if comp is not None and c_eval is not None and mp_eval is not None:
                for sp_i, sp_n in enumerate(self.species_names):
                    c_eval[sp_n].value[:] = u_eval[:, sp_i]
                evaluate_acid_base_speciation(c_eval, mp_eval)
                top_dict, bot_dict = self._get_boundary_speciation_dicts(u_eval, mp_eval)
                comp_name = comp["comp_name"]
                iso_parent = comp["iso_parent"]
                if side == "top" and comp["has_top_dir"] and top_dict is not None:
                    for term in comp["terms"]:
                        if term["dG_top"] == 0.0:
                            continue
                        c_sub = resolve_speciated_term_array(
                            c_eval,
                            term["sub_name"],
                            iso_parent_comp=iso_parent,
                            iso_comp_name=comp_name if iso_parent else None,
                            iso_sub_name=term.get("iso_sub_name"),
                        )
                        if c_sub is not None:
                            c_top = self._resolve_boundary_term_val(top_dict, term, comp_name, iso_parent)
                            flux += float(term["alpha"] * term["dG_top"] * (c_top - c_sub[0]))
                elif side in ("bot", "bottom") and comp["has_bot_dir"] and bot_dict is not None:
                    for term in comp["terms"]:
                        if term["dG_bot"] == 0.0:
                            continue
                        c_sub = resolve_speciated_term_array(
                            c_eval,
                            term["sub_name"],
                            iso_parent_comp=iso_parent,
                            iso_comp_name=comp_name if iso_parent else None,
                            iso_sub_name=term.get("iso_sub_name"),
                        )
                        if c_sub is not None:
                            c_bot = self._resolve_boundary_term_val(bot_dict, term, comp_name, iso_parent)
                            flux += float(term["alpha"] * term["dG_bot"] * (c_sub[-1] - c_bot))

        return flux

    def evaluate_transport_operator(self, u: np.ndarray) -> np.ndarray:
        """Compute T * u for all species: A * u_{i-1} + B_trans * u_i + C * u_{i+1}."""
        N, S = u.shape
        Tu = self.B_trans * u
        if N > 1:
            Tu[1:, :] += self.A[1:, :] * u[:-1, :]
            Tu[:-1, :] += self.C[:-1, :] * u[1:, :]
        return Tu


def _apply_server_updates(
    input_specs: Sequence[Any],
    parsed_values: Sequence[Any],
    bc_map: dict[str, Any],
    mp: Any,
    mp_numpy: Any,
    mono_system: MonolithicNewtonSystem,
) -> list[str]:
    """Apply validated external server updates to ``bc_map``, ``mp``, and transport stencils."""
    species_defs = getattr(mp, "species_defs", None) or getattr(mp, "species", {})
    if not isinstance(species_defs, dict):
        species_defs = {}
    iso_stds = getattr(mp, "_iso_stds", {}) or {}

    changed_species: set[str] = set()
    bulk_updates: dict[tuple[str, str], tuple[float, float]] = {}
    delta_updates: dict[tuple[str, str, str], float] = {}

    for spec, val in zip(input_specs, parsed_values, strict=False):
        if spec.kind == "param":
            if spec.param == "w":
                w_new = float(val)
                mp.w = w_new
                mp_numpy.w = w_new
            elif spec.param == "phi":
                phi_arr = np.asarray(val, dtype=np.float64)
                if phi_arr.shape != (mono_system.num_cells,):
                    raise ValueError(
                        f"Porosity profile length {phi_arr.shape} does not match grid size ({mono_system.num_cells},)."
                    )
                mp.compaction_mode = "prescribed"
                mp._server_phi_target = phi_arr
            continue

        sp = spec.species
        if sp is None:
            continue
        if spec.kind == "bc_top":
            old_val = float(bc_map[sp].get("top", 0.0) or 0.0)
            bc_map[sp]["top"] = float(val)
            setattr(mp, f"bc_{sp}", float(val))
            setattr(mp_numpy, f"bc_{sp}", float(val))
            bulk_updates[(sp, "top")] = (old_val, float(val))
            changed_species.add(sp)
        elif spec.kind == "bc_bot":
            old_val = float(bc_map[sp].get("bot", 0.0) or 0.0)
            bc_map[sp]["bot"] = float(val)
            bulk_updates[(sp, "bot")] = (old_val, float(val))
            changed_species.add(sp)
        elif spec.kind in ("bc_top_delta", "bc_bot_delta") and spec.delta_key is not None:
            side = "top" if spec.kind == "bc_top_delta" else "bot"
            delta_field = spec.delta_key if side == "top" else f"bot_{spec.delta_key}"
            bc_map[sp][delta_field] = float(val)
            delta_updates[(sp, side, spec.delta_key)] = float(val)

    for comp_name, comp_meta in species_defs.items():
        if not isinstance(comp_meta, dict):
            continue
        if comp_name not in mono_system._species_index_map or comp_name not in bc_map:
            continue
        parent_sp = comp_meta.get("isotope_of")
        std_key = comp_meta.get("isotope_standard")
        if not parent_sp or not std_key:
            continue
        from mantis.chemistry import get_element_stoichiometry
        stoich = get_element_stoichiometry(species_defs.get(parent_sp), comp_meta.get("element"))

        for side in ("top", "bot"):
            has_bulk = (parent_sp, side) in bulk_updates
            has_delta = (parent_sp, side, std_key) in delta_updates
            if not has_bulk and not has_delta:
                continue

            new_bulk = float(bc_map[parent_sp].get(side, 0.0) or 0.0)
            delta_field = std_key if side == "top" else f"bot_{std_key}"
            if has_delta and std_key in iso_stds:
                d_val = delta_updates[(parent_sp, side, std_key)]
                comp_val = get_l_mass(new_bulk * stoich, d_val, float(iso_stds[std_key]["ratio"]))
            elif delta_field in bc_map[parent_sp] and std_key in iso_stds:
                comp_val = get_l_mass(
                    new_bulk * stoich,
                    float(bc_map[parent_sp][delta_field]),
                    float(iso_stds[std_key]["ratio"]),
                )
            else:
                old_bulk, _ = bulk_updates[(parent_sp, side)]
                old_comp = float(bc_map[comp_name].get(side, 0.0) or 0.0)
                comp_val = old_comp * (new_bulk / old_bulk) if abs(old_bulk) > 1e-30 else 0.0

            bc_map[comp_name][side] = float(comp_val)
            if side == "top":
                setattr(mp, f"bc_{comp_name}", float(comp_val))
                setattr(mp_numpy, f"bc_{comp_name}", float(comp_val))
            changed_species.add(comp_name)

    ordered_changed = sorted(changed_species)
    if ordered_changed:
        mono_system.update_boundary_conditions(ordered_changed, mp)
    return ordered_changed


def _evaluate_instantaneous_returns(
    return_specs: Sequence[Any],
    mono_system: MonolithicNewtonSystem,
    u_eval: np.ndarray,
    c_eval: Any,
    mp_eval: Any,
) -> list[float]:
    """Evaluate instantaneous ``server_returns`` metrics for the current state."""
    vals: list[float] = []
    for rspec in return_specs:
        s_idx = mono_system._species_index_map[rspec.species]
        if rspec.kind == "top_flux":
            vals.append(mono_system.compute_boundary_flux(s_idx, u_eval, "top", c_eval=c_eval, mp_eval=mp_eval))
        elif rspec.kind == "bottom_flux":
            vals.append(mono_system.compute_boundary_flux(s_idx, u_eval, "bot", c_eval=c_eval, mp_eval=mp_eval))
        elif rspec.kind == "top_conc":
            vals.append(float(u_eval[0, s_idx]))
        elif rspec.kind == "bottom_conc":
            vals.append(float(u_eval[-1, s_idx]))
    return vals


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
    """Solve the non-steady-state ADR system with a Monolithic Block Newton-Raphson solver.

    Uses LAPACK banded LU factorization (``dgbsv``) fed by a Numba-accelerated
    band packer. Supports ``prescribed`` and ``age_coupled`` compaction with
    dynamic ``w(t)`` / ``phi(z, t)``, dynamic mixed-phase transport,
    species-resolved differential diffusion, optional Unix-socket lock-step
    ``server_mode`` (with rollback on solver failure), and a ``dt``-independent
    spatial-L2 steady-state convergence check in ``(mol/m^3)/yr``.

    Parameters
    ----------
    mp : Any
        Master model parameter container. Mutated in place with
        ``mp.current_time``, ``mp.steady_state_reached``, and (when active)
        ``mp.sediment_age``.
    c : Any
        Concentration variable container updated in place.
    species_list_full : list of str
        All model species names (including diagnostic/speciated species).
    species_list_partial : list of str
        Active transport PDE species names solved in the monolithic block system.
    k : Any
        Reaction rate constants container.
    diagenetic_reactions : callable
        Compiled reaction rate evaluation function.
    equilibrium_reactions : callable
        Equilibrium reaction callback evaluated between/after steps.
    mesh : Any
        1D finite-volume mesh object.
    D_mol : Any
        Molecular diffusion coefficient container [m^2/s].
    bc_map : dict[str, Any]
        Per-species boundary condition definitions.
    z : numpy.ndarray
        Cell-center depth coordinates [m].
    plot_queue : Any or None, optional
        Optional queue for streaming live plot or video frames.

    Returns
    -------
    tuple[int, float]
        ``(step, 0.0)`` where ``step`` is the number of completed time steps
        (the second element is retained as ``0.0`` for compatibility).
    """
    log_file = (
        open("solver_debug.log", "w", buffering=1)  # noqa: SIM115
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
    mono_system.load_state()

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
        """Evaluate bulk reaction rates for a given concentration state."""
        for s_idx, s_name in enumerate(mono_system.species_names):
            c_numpy[s_name].value[:] = u_eval[:, s_idx]
        if (
            mono_system.dynamic_mixed_indices
            or mono_system.has_species_resolved_diffusion
            or getattr(mp_numpy, "has_dynamic_speciation", False)
        ):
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

    def _compute_fd_chemical_jacobian(
        u_eval: np.ndarray,
        dt_step: float,
        rates_b: dict[str, np.ndarray],
        out_J: np.ndarray,
    ) -> np.ndarray:
        """Compute the N x S x S chemical Jacobian via forward finite differences."""
        out_J.fill(0.0)
        eps_rel = 1e-7
        for m_idx, m_name in enumerate(mono_system.species_names):
            cm_orig = u_eval[:, m_idx].copy()
            delta_m = eps_rel * np.maximum(np.abs(cm_orig), 1e-6)

            u_eval[:, m_idx] = cm_orig + delta_m
            rates_pert = _eval_rates(u_eval, dt_step)
            u_eval[:, m_idx] = cm_orig
            c_numpy[m_name].value[:] = cm_orig

            for s_idx, s_name in enumerate(mono_system.species_names):
                r_p = rates_pert.get(s_name, 0.0)
                r_b = rates_b.get(s_name, 0.0)
                if hasattr(r_p, "value"):
                    r_p = np.asarray(r_p.value)
                if hasattr(r_b, "value"):
                    r_b = np.asarray(r_b.value)
                out_J[:, s_idx, m_idx] = (r_p - r_b) / delta_m
        # Restore c_numpy and speciation at the unperturbed state
        _eval_rates(u_eval, dt_step)
        return out_J

    def _check_analytical_jacobian_vs_fd(
        u_eval: np.ndarray,
        dt_step: float,
        rates_b: dict[str, np.ndarray],
        J_ana: np.ndarray,
    ) -> tuple[float, np.ndarray, list[tuple[float, float, str, str, float, float, float]]]:
        """Compare analytical chemical Jacobian against finite differences at the current state."""
        J_num = np.empty_like(J_ana)
        _compute_fd_chemical_jacobian(u_eval, dt_step, rates_b, J_num)
        z_arr = getattr(mp, "z", None)
        max_j_num = float(np.max(np.abs(J_num))) if J_num.size else 0.0
        max_j_ana = float(np.max(np.abs(J_ana))) if J_ana.size else 0.0
        max_j = max(max_j_num, max_j_ana)
        sig_thresh = 1e-6 * max_j
        mismatches: list[tuple[float, float, str, str, float, float, float]] = []
        max_rel_err = 0.0
        if max_j > 0.0:
            abs_diff = np.abs(J_ana - J_num)
            mag = np.maximum(np.abs(J_ana), np.abs(J_num))
            sig_mask = mag > sig_thresh
            if np.any(sig_mask):
                rel_mat = np.zeros_like(abs_diff)
                rel_mat[sig_mask] = abs_diff[sig_mask] / np.maximum(mag[sig_mask], 1e-30)
                max_rel_err = float(np.max(rel_mat))
                for s_idx, s_name in enumerate(mono_system.species_names):
                    for m_idx, m_name in enumerate(mono_system.species_names):
                        col_rel = rel_mat[:, s_idx, m_idx]
                        idx_max = int(np.argmax(col_rel))
                        r_val = float(col_rel[idx_max])
                        if r_val > 0.15:
                            d_val = float(abs_diff[idx_max, s_idx, m_idx])
                            depth_m = float(z_arr[idx_max]) if z_arr is not None and idx_max < len(z_arr) else float(idx_max)
                            mismatches.append((
                                d_val,
                                r_val,
                                s_name,
                                m_name,
                                depth_m,
                                float(J_ana[idx_max, s_idx, m_idx]),
                                float(J_num[idx_max, s_idx, m_idx]),
                            ))
                mismatches.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return max_rel_err, J_num, mismatches[:3]

    governor_stats = GovernorStats()
    user_forced_analytical = bool(
        getattr(mp, "_jacobian_user_forced", False) and not use_numerical_jacobian
    )
    jac_self_checked = False
    consecutive_cutbacks = 0
    consecutive_slow_steps = 0
    video_dt_sec = parse_time_to_seconds(getattr(mp, "video_dt", None))
    last_video_time = -math.inf
    next_milestone_pct = 10
    t_end = getattr(mp, "t_end", math.inf)
    max_steps = getattr(mp, "max_steps", None)

    step = 0
    total_time = 0.0
    status = "Maximum steps or end time reached"
    mp.steady_state_reached = False
    current_dt = dt_controller.dt
    wall_start_time = time.perf_counter()
    total_newton_iters = 0

    w_callable = getattr(mp, "_w_callable", None)
    phi_callable = getattr(mp, "_phi_callable", None)
    recompute_D_mol = getattr(mp, "_recompute_D_mol", None)

    phi_raw_init = mp.phi.value if hasattr(mp.phi, "value") else mp.phi
    phi_old_arr = np.asarray(phi_raw_init, dtype=np.float64)
    if phi_old_arr.ndim == 0:
        phi_old_arr = np.full(N, float(phi_old_arr), dtype=np.float64)
    else:
        phi_old_arr = phi_old_arr.copy()

    age_old_arr = np.asarray(
        getattr(mp, "sediment_age", np.zeros(N, dtype=np.float64)),
        dtype=np.float64,
    ).copy()
    last_w_used = float(getattr(mp, "w", 0.0))
    last_phi_used = phi_old_arr.copy()
    last_dphi_dt_used: np.ndarray | None = None

    def _advance_window(
        t_target: float,
        stop_on_steady_state: bool,
        return_specs: Sequence[Any] | None = None,
    ) -> tuple[bool, int, int, list[float]]:
        nonlocal step, total_time, current_dt, status, last_video_time, next_milestone_pct, total_newton_iters, last_w_used, last_phi_used, last_dphi_dt_used, jacobian_fn, jac_self_checked, consecutive_cutbacks, consecutive_slow_steps

        t_start = total_time
        substeps = 0
        newton_iters_window = 0
        steady_reached = False
        r_specs = list(return_specs) if return_specs else []
        r_indices = [mono_system._species_index_map[r.species] for r in r_specs]
        flux_accum = [0.0] * len(r_specs)

        while (max_steps is None or step < max_steps) and (
            t_target - total_time
        ) > 1e-12 * max(1.0, abs(t_target), abs(t_target - t_start)):
            step += 1
            substeps += 1

            for s_obj in species_struct:
                s_obj["var"].updateOld()

            mono_system.load_state()
            u_old = mono_system.u_old.copy()

            remaining = t_target - total_time
            dt_unclamped = dt_controller._dt
            was_clamped = remaining < dt_unclamped - 1e-15 * max(1.0, dt_unclamped)
            current_dt = remaining if was_clamped else dt_unclamped
            effective_dt_min = (
                min(dt_controller.dt_min, 0.1 * remaining)
                if was_clamped
                else dt_controller.dt_min
            )
            had_cutback = False

            step_converged = False
            step_first_attempt = True
            phi_trial = phi_old_arr
            age_trial = age_old_arr

            while not step_converged:
                try:
                    t_trial = total_time + current_dt
                    w_trial = (
                        float(w_callable(t_trial))
                        if w_callable is not None
                        else float(getattr(mp, "w", 0.0))
                    )
                    compaction_mode = str(getattr(mp, "compaction_mode", "steady")).lower()
                    phi_trial = phi_old_arr
                    age_trial = age_old_arr
                    dphi_dt_trial: np.ndarray | None = None

                    if compaction_mode == "prescribed":
                        if phi_callable is not None:
                            phi_cand = np.asarray(phi_callable(z, t_trial), dtype=np.float64)
                            phi_trial = (
                                np.full(N, float(phi_cand), dtype=np.float64)
                                if phi_cand.ndim == 0
                                else phi_cand
                            )
                        elif getattr(mp, "_server_phi_target", None) is not None:
                            phi_trial = np.asarray(mp._server_phi_target, dtype=np.float64)
                        if not np.allclose(phi_trial, phi_old_arr, rtol=0.0, atol=1e-15):
                            dphi_dt_trial = (phi_trial - phi_old_arr) / current_dt
                    elif compaction_mode == "age_coupled":
                        phi_top_cfg = float(getattr(mp, "_phi_top", phi_old_arr[0]))
                        phi_bot_cfg = float(getattr(mp, "_phi_bottom", phi_old_arr[-1]))
                        tau_comp_sec = float(
                            getattr(mp, "_tau_comp_sec", 365.25 * 86400.0 * 100.0)
                        )
                        age_trial, phi_trial, dphi_dt_trial = advance_age_coupled_porosity(
                            age_old_arr,
                            phi_old_arr,
                            z,
                            mono_system.vol,
                            w_trial,
                            phi_top_cfg,
                            phi_bot_cfg,
                            tau_comp_sec,
                            current_dt,
                            Db=getattr(D_mol, "D_bio", None) if D_mol is not None else None,
                            advection=float(getattr(mp, "advection", 0.0)),
                        )
                        if np.allclose(phi_trial, phi_old_arr, rtol=0.0, atol=1e-15):
                            dphi_dt_trial = None

                    need_transport_update = (
                        (w_trial != last_w_used)
                        or (dphi_dt_trial is not None)
                        or (last_dphi_dt_used is not None)
                        or (not np.array_equal(phi_trial, last_phi_used))
                    )
                    if need_transport_update:
                        mp.w = w_trial
                        mp_numpy.w = w_trial
                        phi_changed = not np.array_equal(phi_trial, last_phi_used)
                        if phi_changed:
                            if hasattr(mp.phi, "setValue"):
                                mp.phi.setValue(phi_trial)
                            else:
                                mp.phi = phi_trial.copy()
                            mp_numpy.phi.value[:] = phi_trial
                        mono_system.update_transport(
                            mp,
                            w=w_trial,
                            phi=(phi_trial if phi_changed else None),
                            dphi_dt=dphi_dt_trial,
                            recompute_D_mol=(recompute_D_mol if phi_changed else None),
                        )
                        last_w_used = w_trial
                        last_phi_used = phi_trial.copy()
                        last_dphi_dt_used = dphi_dt_trial

                    # Current iterate starting at previous time step solution
                    u_curr = u_old.copy() if step_first_attempt else mono_system.u_curr.copy()

                    for iter_idx in range(1, max_newton_iters + 1):
                        total_newton_iters += 1
                        newton_iters_window += 1
                        governor_stats.total_sweeps += 1

                        # 1. Evaluate base reaction rates & update dynamic mixed-phase transport
                        rates_base = _eval_rates(u_curr, current_dt)
                        mono_system.update_dynamic_transport(c_numpy, mp_numpy)

                        # 2. Form residual vector R = (eff_phi_vol*u - eff_phi_vol_old*u_old)/dt + T*u - b_trans - vol*rates
                        Tu = mono_system.evaluate_transport_operator(u_curr)
                        R = (
                            mono_system.eff_phi_vol * u_curr - mono_system.eff_phi_vol_old * u_old
                        ) / current_dt + Tu - mono_system.b_transport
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
                            if not jac_self_checked and (
                                consecutive_cutbacks >= 3 or consecutive_slow_steps >= 5
                            ):
                                jac_self_checked = True
                                max_rel_err, J_num_chk, top_mis = _check_analytical_jacobian_vs_fd(
                                    u_curr, current_dt, rates_base, mono_system.J_chem
                                )
                                if max_rel_err > 0.15 and top_mis:
                                    msg_lines = [
                                        f"[MANTIS WARNING] Analytical chemical Jacobian mismatch detected during Newton stall "
                                        f"(max relative error = {max_rel_err:.2%}):"
                                    ]
                                    for _d_val, r_val, s_n, m_n, depth_m, j_a, j_n in top_mis:
                                        msg_lines.append(
                                            f"  dR_{s_n}/dC_{m_n} at z={depth_m:.5f} m: "
                                            f"analytical={j_a:+.3e}, numerical={j_n:+.3e} (rel_err={r_val:.1%})"
                                        )
                                    for line in msg_lines:
                                        _log(line)
                                        print(line, flush=True)
                                    if not user_forced_analytical:
                                        jacobian_fn = None
                                        mono_system.J_chem[:] = J_num_chk
                                        fb_msg = "[MANTIS] Automatically switching to finite-difference chemical Jacobian for the remainder of the run."
                                        _log(fb_msg)
                                        print(fb_msg, flush=True)
                                    else:
                                        keep_msg = "[MANTIS] Keeping analytical Jacobian because use_numerical_jacobian=False was explicitly requested."
                                        _log(keep_msg)
                                        print(keep_msg, flush=True)
                        else:
                            _compute_fd_chemical_jacobian(
                                u_curr, current_dt, rates_base, mono_system.J_chem
                            )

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
                            R_trial = (
                                mono_system.eff_phi_vol * u_trial - mono_system.eff_phi_vol_old * u_old
                            ) / current_dt + Tu_trial - mono_system.b_transport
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
                    had_cutback = True
                    consecutive_cutbacks += 1
                    if getattr(mp, "verbose", False):
                        print(f"  [RETRY step {step} at time={get_time_units(total_time):.2f~P}] {ex}", flush=True)
                    current_dt = max(current_dt * dt_controller.cut_factor, effective_dt_min)
                    dt_controller._dt = current_dt
                    if current_dt <= effective_dt_min + 1e-15 * max(1.0, effective_dt_min):
                        from mantis.errors import SolverError

                        raise SolverError(
                            f"Monolithic solver failed at dt_min: {ex}",
                            context="Monolithic solver",
                        ) from ex
                    continue

            # Step accepted
            if not had_cutback:
                consecutive_cutbacks = 0
            governor_stats.total_steps += 1
            phi_old_arr[:] = phi_trial
            mono_system.eff_phi_vol_old[:] = mono_system.eff_phi_vol
            if str(getattr(mp, "compaction_mode", "steady")).lower() == "age_coupled":
                age_old_arr[:] = age_trial
                mp.sediment_age = age_old_arr.copy()
            mono_system.sync_to_variables(u_curr)
            mono_system.u_curr[:] = u_curr
            if (
                mono_system.dynamic_mixed_indices
                or mono_system.has_species_resolved_diffusion
                or getattr(mp, "has_dynamic_speciation", False)
            ):
                evaluate_acid_base_speciation(c, mp)
            if mono_system.dynamic_mixed_indices:
                evaluate_mixed_phase_fractions(
                    c,
                    mp,
                    species_names=mono_system._dynamic_mixed_names,
                    update_mp=True,
                )
                mono_system.update_dynamic_transport(c_numpy, mp_numpy)

            prev_time = total_time
            if abs(current_dt - remaining) <= 1e-12 * max(1.0, abs(t_target)):
                total_time = t_target
                dt_used = t_target - prev_time
            else:
                total_time = prev_time + current_dt
                dt_used = current_dt

            if r_specs:
                for r_i, (rspec, r_s_idx) in enumerate(zip(r_specs, r_indices, strict=True)):
                    if rspec.kind == "top_flux":
                        flux_accum[r_i] += (
                            mono_system.compute_boundary_flux(
                                r_s_idx, u_curr, "top", c_eval=c_numpy, mp_eval=mp_numpy
                            )
                            * dt_used
                        )
                    elif rspec.kind == "bottom_flux":
                        flux_accum[r_i] += (
                            mono_system.compute_boundary_flux(
                                r_s_idx, u_curr, "bot", c_eval=c_numpy, mp_eval=mp_numpy
                            )
                            * dt_used
                        )

            # Optional post-step instantaneous reactions
            if hasattr(mp, "instantenous_reactions") and mp.instantenous_reactions:
                with contextlib.suppress(Exception):
                    equilibrium_reactions(mp, c, k, None, rates_base, dt_used)

            # Adapt dt based on Newton iterations
            if was_clamped and not had_cutback:
                dt_controller._dt = dt_unclamped
            else:
                if last_iters <= target_optimal_iters:
                    dt_controller._dt = min(current_dt * dt_controller.growth_factor, dt_controller.dt_max)
                    governor_stats.multi_sweep_sweeps += 1
                    consecutive_slow_steps = 0
                elif last_iters <= max_acceptable_iters:
                    dt_controller._dt = min(current_dt * 1.05, dt_controller.dt_max)
                    consecutive_slow_steps = 0
                else:
                    dt_controller._dt = max(current_dt * 0.85, dt_controller.dt_min)
                    governor_stats.graceful_sweeps += 1
                    if last_iters >= max(6, max_newton_iters - 3):
                        consecutive_slow_steps += 1
                    else:
                        consecutive_slow_steps = 0
            current_dt = dt_controller._dt

            # Milestone reporting
            pct = min(100, int((total_time / t_end) * 100)) if t_end < math.inf and t_end > 0 else 0
            if step % 25 == 0 or (stop_on_steady_state and pct >= next_milestone_pct):
                t_str = f"{get_time_units(total_time):.1f~P}"
                dt_str = f"{get_time_units(dt_used):.2f~P}"
                print(f"Step {step}, time={t_str} ({pct}%), dt={dt_str}, iters={last_iters}", flush=True)
                if stop_on_steady_state and pct >= next_milestone_pct:
                    next_milestone_pct += 10

            # Grid-independent, dt-independent spatial L2 steady-state check (in (mol/m^3)/yr)
            if stop_on_steady_state and dt_used > 0.0:
                dz_weights = (mono_system.vol / np.sum(mono_system.vol))[:, None]
                rms_change_per_sp = np.sqrt(np.sum(((u_curr - u_old) ** 2) * dz_weights, axis=0))
                rms_rate_per_sp = rms_change_per_sp * (SEC_PER_YEAR / dt_used)
                rms_rate = float(np.max(rms_rate_per_sp))

                steady_tol = getattr(mp, "steady_state_tolerance", None)
                if steady_tol is None:
                    dt_tol = getattr(mp, "dt_tolerance", None)
                    if dt_tol is not None and dt_tol > 1e-11:
                        steady_tol = dt_tol

                if steady_tol is not None and steady_tol > 0.0 and rms_rate < steady_tol and step > 5:
                    status = (
                        f"Steady State Met: rms_rate {rms_rate:.2e} (mol/m^3)/yr "
                        f"< tolerance {steady_tol:.2e}"
                    )
                    print(f"\n[Solver] {status} at time={get_time_units(total_time):.2f~P} (step {step}).", flush=True)
                    steady_reached = True
                    break

            # Live plotting / Video frame dispatch
            if (
                plot_queue is not None
                and video_dt_sec is not None
                and ((total_time - last_video_time) >= video_dt_sec or step == 1 or total_time >= t_target)
            ):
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

        dt_achieved = total_time - t_start
        return_vals: list[float] = []
        if r_specs:
            for r_i, (rspec, r_s_idx) in enumerate(zip(r_specs, r_indices, strict=True)):
                if rspec.kind in ("top_flux", "bottom_flux"):
                    if dt_achieved > 0.0:
                        return_vals.append(float(flux_accum[r_i] / dt_achieved))
                    else:
                        side = "top" if rspec.kind == "top_flux" else "bot"
                        return_vals.append(
                            mono_system.compute_boundary_flux(
                                r_s_idx, mono_system.u_curr, side, c_eval=c_numpy, mp_eval=mp_numpy
                            )
                        )
                elif rspec.kind == "top_conc":
                    return_vals.append(float(mono_system.u_curr[0, r_s_idx]))
                elif rspec.kind == "bottom_conc":
                    return_vals.append(float(mono_system.u_curr[-1, r_s_idx]))

        return steady_reached, substeps, newton_iters_window, return_vals

    server_mode = bool(getattr(mp, "server_mode", False))

    try:
        with blas_thread_limit(effective_blas_threads):
            if not server_mode:
                steady_ok, _, _, _ = _advance_window(t_end, stop_on_steady_state=True)
                mp.steady_state_reached = bool(steady_ok)
            else:
                from .server import (
                    MantisServer,
                    ServerValidationError,
                    validate_step_payload,
                )

                input_specs = list(getattr(mp, "_server_input_specs", []))
                return_specs = list(getattr(mp, "_server_return_specs", []))
                server = MantisServer(
                    socket_path=getattr(mp, "server_socket", f"/tmp/mantis_{getattr(mp, 'experiment', 'mantis')}.sock"),
                    timeout=getattr(mp, "server_timeout", None),
                )
                server.start()
                print(f"[Server] Listening on Unix socket: {server.socket_path}", flush=True)

                try:
                    spinup_steady = False
                    if getattr(mp, "server_waits_for_steady_state", True):
                        spinup_steady, _, _, _ = _advance_window(t_end, stop_on_steady_state=True)
                        mp.steady_state_reached = bool(spinup_steady)
                        if not spinup_steady:
                            print(
                                f"[Server Warning] Spin-up reached t_end={get_time_units(t_end):.2f~P} "
                                "before meeting steady_state_tolerance.",
                                flush=True,
                            )

                    print("[Server] Ready and waiting for external client connection...", flush=True)
                    server.accept()
                    print("[Server] Client connected.", flush=True)

                    while True:
                        try:
                            req = server.recv_request()
                        except ServerValidationError as sve:
                            server.send_response({"status": "error", "code": sve.code, "message": sve.message})
                            continue

                        if req is None:
                            status = "Server client disconnected"
                            break

                        if req == "shutdown" or (isinstance(req, dict) and req.get("cmd") == "shutdown"):
                            server.send_response({"status": "ok", "event": "shutdown"})
                            status = "Server shutdown requested"
                            break

                        if req == "handshake" or (isinstance(req, dict) and req.get("cmd") == "handshake"):
                            server.send_response({
                                "status": "ok",
                                "protocol_version": 1,
                                "ready": True,
                                "experiment": str(getattr(mp, "experiment", "mantis")),
                                "time": float(total_time),
                                "steady_state_reached": bool(spinup_steady),
                                "waits_for": [s.raw for s in input_specs],
                                "returns": [r.raw for r in return_specs],
                                "species": list(mono_system.species_names),
                                "z": np.asarray(z, dtype=np.float64).tolist(),
                            })
                            continue

                        if isinstance(req, dict) and req.get("cmd") == "get_state":
                            req_sp = req.get("species")
                            resp_state: dict[str, Any] = {
                                "status": "ok",
                                "time": float(total_time),
                                "values": _evaluate_instantaneous_returns(
                                    return_specs, mono_system, mono_system.u_curr, c_numpy, mp_numpy
                                ),
                            }
                            if req_sp is not None:
                                if not isinstance(req_sp, list):
                                    server.send_response({
                                        "status": "error",
                                        "code": "invalid_species",
                                        "message": "'species' must be a list of species names.",
                                    })
                                    continue
                                unknown = [s for s in req_sp if not hasattr(c, s)]
                                if unknown:
                                    server.send_response({
                                        "status": "error",
                                        "code": "unknown_species",
                                        "message": f"Unknown species requested: {unknown}",
                                    })
                                    continue
                                profiles: dict[str, list[float]] = {}
                                for s_name in req_sp:
                                    val_sp = getattr(c, s_name)
                                    arr_sp = val_sp.value if hasattr(val_sp, "value") else val_sp
                                    profiles[s_name] = np.asarray(arr_sp, dtype=np.float64).tolist()
                                resp_state["profiles"] = profiles
                            server.send_response(resp_state)
                            continue

                        if isinstance(req, dict) and req.get("cmd") == "save_state":
                            exp_name = getattr(mp, "experiment", "model_output")
                            out_path = str(req.get("path") or f"{exp_name}_state.npz")
                            try:
                                save_state(c, out_path, mp=mp)
                                server.send_response({"status": "ok", "path": out_path})
                            except Exception as exc:
                                server.send_response({
                                    "status": "error",
                                    "code": "save_failed",
                                    "message": str(exc),
                                })
                            continue

                        is_step_req = isinstance(req, list) or (
                            isinstance(req, dict) and req.get("cmd", "step") == "step"
                        )
                        if not is_step_req:
                            server.send_response({
                                "status": "error",
                                "code": "unknown_command",
                                "message": f"Unsupported request: {req!r}",
                            })
                            continue

                        try:
                            dt_ext, parsed_vals = validate_step_payload(
                                req, input_specs, bc_map, num_cells=N
                            )
                        except ServerValidationError as sve:
                            server.send_response({"status": "error", "code": sve.code, "message": sve.message})
                            continue

                        # Snapshot mutable state so solver failures roll back cleanly
                        bc_snapshot = {sp: copy.deepcopy(bc_map[sp]) for sp in bc_map}
                        mp_bc_snapshot = {
                            f"bc_{sp}": getattr(mp, f"bc_{sp}", None) for sp in bc_map
                        }
                        w_snapshot = float(getattr(mp, "w", 0.0))
                        phi_old_snapshot = phi_old_arr.copy()
                        age_old_snapshot = age_old_arr.copy()
                        eff_phi_old_snapshot = mono_system.eff_phi_vol_old.copy()
                        comp_mode_snapshot = getattr(mp, "compaction_mode", "steady")
                        server_phi_snapshot = getattr(mp, "_server_phi_target", None)
                        u_snapshot = mono_system.u_curr.copy()
                        c_snapshot = {
                            s: np.array(
                                getattr(c, s).value if hasattr(getattr(c, s), "value") else getattr(c, s),
                                copy=True,
                            )
                            for s in species_list_full
                        }
                        c_old_snapshot = {
                            s: np.array(getattr(c, s).old.value, copy=True)
                            for s in species_list_full
                            if hasattr(getattr(c, s), "old")
                        }
                        time_snapshot = total_time
                        step_snapshot = step
                        dt_ctrl_snapshot = dt_controller._dt
                        curr_dt_snapshot = current_dt

                        try:
                            changed_sp = _apply_server_updates(
                                input_specs, parsed_vals, bc_map, mp, mp_numpy, mono_system
                            )
                            _ = changed_sp
                            t_before = total_time
                            dt_controller._dt = min(dt_ext, dt_controller.dt_max)
                            current_dt = dt_controller._dt
                            _, win_substeps, win_iters, win_returns = _advance_window(
                                total_time + dt_ext,
                                stop_on_steady_state=False,
                                return_specs=return_specs,
                            )
                            dt_achieved = total_time - t_before
                            resp_step: dict[str, Any] = {
                                "status": "ok",
                                "time": float(total_time),
                                "dt_achieved": float(dt_achieved),
                                "substeps": int(win_substeps),
                                "newton_iters": int(win_iters),
                                "values": win_returns,
                            }
                            if isinstance(req, dict) and req.get("return_profiles"):
                                resp_step["profiles"] = {
                                    s_name: np.asarray(
                                        getattr(c, s_name).value
                                        if hasattr(getattr(c, s_name), "value")
                                        else getattr(c, s_name),
                                        dtype=np.float64,
                                    ).tolist()
                                    for s_name in mono_system.species_names
                                }
                            server.send_response(resp_step)
                        except Exception as exc:
                            # Roll back state cleanly on solver failure
                            for sp_k, sp_data in bc_snapshot.items():
                                bc_map[sp_k].clear()
                                bc_map[sp_k].update(sp_data)
                            for attr_k, attr_v in mp_bc_snapshot.items():
                                if attr_v is not None:
                                    setattr(mp, attr_k, attr_v)
                                    setattr(mp_numpy, attr_k, attr_v)
                            mono_system.update_boundary_conditions(list(bc_map.keys()), mp)
                            for s_k, arr_v in c_snapshot.items():
                                tgt = getattr(c, s_k)
                                if hasattr(tgt, "setValue"):
                                    tgt.setValue(arr_v)
                                else:
                                    tgt[:] = arr_v
                                if s_k in c_numpy:
                                    c_numpy[s_k].value[:] = arr_v
                            for s_k, arr_old in c_old_snapshot.items():
                                getattr(c, s_k).old.setValue(arr_old)
                            mono_system.u_curr[:] = u_snapshot
                            mp.w = w_snapshot
                            mp_numpy.w = w_snapshot
                            mp.compaction_mode = comp_mode_snapshot
                            mp._server_phi_target = server_phi_snapshot
                            phi_old_arr[:] = phi_old_snapshot
                            age_old_arr[:] = age_old_snapshot
                            mp.sediment_age = age_old_snapshot.copy()
                            mono_system.eff_phi_vol_old[:] = eff_phi_old_snapshot
                            if hasattr(mp.phi, "setValue"):
                                mp.phi.setValue(phi_old_snapshot)
                            else:
                                mp.phi = phi_old_snapshot.copy()
                            mp_numpy.phi.value[:] = phi_old_snapshot
                            mono_system.update_transport(
                                mp,
                                w=w_snapshot,
                                phi=phi_old_snapshot,
                                dphi_dt=None,
                                recompute_D_mol=recompute_D_mol,
                            )
                            last_w_used = w_snapshot
                            last_phi_used = phi_old_snapshot.copy()
                            last_dphi_dt_used = None
                            total_time = time_snapshot
                            step = step_snapshot
                            dt_controller._dt = dt_ctrl_snapshot
                            current_dt = curr_dt_snapshot
                            server.send_response({
                                "status": "error",
                                "code": "solver_failed",
                                "message": str(exc),
                            })
                finally:
                    server.close()

    except KeyboardInterrupt:
        status = "Interrupted by user"
        print(f"\nSimulation interrupted by user at step {step}.")
    except Exception as e:
        status = f"Solver crashed: {e}"
        print(f"\nSimulation failed: {e}")
        traceback.print_exc()

    mp.current_time = total_time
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

    return step, 0.0
