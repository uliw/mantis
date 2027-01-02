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

"""Utility library for the MANTIS reactive-transport modeling package.

This module provides core containers, physical transport utilities, isotope
helpers, mesh constructors, diagnostics, and unit conversion routines:

    - :class:`data_container` -- lightweight container initialized from a
      space-separated string of attribute names (with optional defaults) or a
      dictionary mapping attribute names to values.

    - :func:`diff_coeff` -- computes sediment molecular diffusion coefficients
      (m^2 s^-1) from temperature (deg C), porosity fraction ``phi`` in (0, 1),
      and optional salinity/pressure using Boudreau (1997, Table 4.6) with
      Stokes-Einstein viscosity scaling.

    - :func:`get_delta` -- calculates isotopic delta values (mUr) from total
      concentration ``c``, light-isotope concentration ``li``, and standard
      reference ratio ``r``.

    - :func:`get_l_mass` -- derives the concentration of the light isotope from
      total concentration, delta value (mUr), and reference ratio.

    - :func:`get_flux` -- calculates vertical 1D species flux at the lower
      boundary (default) or at a specified depth, including compaction,
      mixed-phase partitioning, and species-resolved differential diffusion.

    - :func:`relax_solution` -- blends a current solution vector with a previous
      one by a specified fraction and clamps negative values to zero.
"""

from __future__ import annotations

import ast
import contextlib
import re
from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np


class data_container(dict):
    """A dictionary-based container with attribute access.

    Supports initialization from a space-separated string or a dictionary.
    """

    def __init__(self, names=None, defaults=None):
        super().__init__()
        if isinstance(names, str):
            names = names.split(" ")
            if isinstance(defaults, list):
                for i, name in enumerate(names):
                    if name != "":
                        self[name] = defaults[i]
            else:
                for name in names:
                    if name != "":
                        self[name] = defaults
        elif isinstance(names, dict):
            self.update(names)

    def __getattr__(self, key):
        """Return dictionary entry ``key`` as an attribute."""
        try:
            return self[key]
        except KeyError as err:
            raise AttributeError(
                f"'{self.__class__.__name__}' object has no attribute '{key}'"
            ) from err

    def __setattr__(self, key, value):
        """Store attribute ``key`` in the underlying dictionary."""
        self[key] = value

    def __delattr__(self, key):
        """Delete attribute ``key`` from the underlying dictionary."""
        try:
            del self[key]
        except KeyError as err:
            raise AttributeError(
                f"'{self.__class__.__name__}' object has no attribute '{key}'"
            ) from err


class FaceSelector:
    """Mock for mesh.facesLeft and mesh.facesRight."""

    def __init__(self, index: int, size: int):
        self.value = np.zeros(size, dtype=bool)
        self.value[index] = True


class Mesh1D:
    """Lightweight 1D non-uniform finite-volume mesh."""

    def __init__(self, dx=None, nx=None, Lx=None):
        if dx is None:
            if nx is not None:
                cell_dx = (Lx / nx) if Lx is not None else 1.0
                dx = np.full(nx, cell_dx, dtype=np.float64)
            else:
                dx = np.array([1.0], dtype=np.float64)
        elif np.ndim(dx) == 0:
            if nx is not None:
                dx = np.full(nx, float(dx), dtype=np.float64)
            else:
                dx = np.array([float(dx)], dtype=np.float64)
        self.dx = np.asarray(dx, dtype=np.float64)
        self.cellVolumes = self.dx
        self.numberOfCells = len(self.dx)
        self.faceCoordinates = np.concatenate(([0.0], np.cumsum(self.dx)))
        self.cellCenters = np.array([
            (self.faceCoordinates[:-1] + self.faceCoordinates[1:]) / 2.0
        ])
        self.faceCenters = np.array([self.faceCoordinates])
        self._cellDistances = np.concatenate((
            [self.dx[0] / 2.0],
            (self.dx[:-1] + self.dx[1:]) / 2.0,
            [self.dx[-1] / 2.0],
        ))
        self.facesLeft = FaceSelector(0, self.numberOfCells + 1)
        self.facesRight = FaceSelector(self.numberOfCells, self.numberOfCells + 1)


class ArrayProxy:
    """Lightweight NumPy array wrapper mimicking FiPy CellVariable for rate evaluations."""

    def __init__(self, val):
        self.value = np.asarray(val, dtype=np.float64)

    def __getattr__(self, name):
        """Delegate attribute lookup to the underlying NumPy array."""
        return getattr(self.value, name)

    def __add__(self, other):
        """Add ``other`` element-wise and return an :class:`ArrayProxy`."""
        val = other.value if hasattr(other, "value") else other
        return ArrayProxy(self.value + val)

    def __radd__(self, other):
        """Right-add ``other`` element-wise and return an :class:`ArrayProxy`."""
        val = other.value if hasattr(other, "value") else other
        return ArrayProxy(val + self.value)

    def __sub__(self, other):
        """Subtract ``other`` element-wise and return an :class:`ArrayProxy`."""
        val = other.value if hasattr(other, "value") else other
        return ArrayProxy(self.value - val)

    def __rsub__(self, other):
        """Right-subtract ``self`` from ``other`` and return an :class:`ArrayProxy`."""
        val = other.value if hasattr(other, "value") else other
        return ArrayProxy(val - self.value)

    def __mul__(self, other):
        """Multiply by ``other`` element-wise and return an :class:`ArrayProxy`."""
        val = other.value if hasattr(other, "value") else other
        return ArrayProxy(self.value * val)

    def __rmul__(self, other):
        """Right-multiply by ``other`` element-wise and return an :class:`ArrayProxy`."""
        val = other.value if hasattr(other, "value") else other
        return ArrayProxy(val * self.value)

    def __truediv__(self, other):
        """Divide by ``other`` element-wise and return an :class:`ArrayProxy`."""
        val = other.value if hasattr(other, "value") else other
        return ArrayProxy(self.value / val)

    def __rtruediv__(self, other):
        """Right-divide ``other`` by ``self`` and return an :class:`ArrayProxy`."""
        val = other.value if hasattr(other, "value") else other
        return ArrayProxy(val / self.value)

    def __pow__(self, power):
        """Raise array values to ``power`` and return an :class:`ArrayProxy`."""
        return ArrayProxy(self.value**power)

    def __neg__(self):
        """Negate array values and return an :class:`ArrayProxy`."""
        return ArrayProxy(-self.value)

    def __pos__(self):
        """Return ``self`` unchanged."""
        return self

    def __abs__(self):
        """Return element-wise absolute values as an :class:`ArrayProxy`."""
        return ArrayProxy(abs(self.value))

    def __array__(self, dtype=None):
        """Return the underlying data as a NumPy array."""
        return np.asarray(self.value, dtype=dtype)

    def __getitem__(self, idx):
        """Index into the underlying NumPy array."""
        return self.value[idx]

    def __setitem__(self, idx, val):
        """Assign values at ``idx`` in the underlying NumPy array."""
        self.value[idx] = val

    def __len__(self):
        """Return the number of elements in the underlying array."""
        return len(self.value)


class FaceValueProxy(ArrayProxy):
    """Array proxy for face-centered fields supporting FaceSelector indexing."""

    def __getitem__(self, idx):
        """Index into face values, unwrapping ``FaceSelector`` masks."""
        if hasattr(idx, "value"):
            idx = idx.value
        return super().__getitem__(idx)


class VariableArray(ArrayProxy):
    """Lightweight NumPy array wrapper mimicking FiPy CellVariable for state & rates."""

    def __init__(self, value=0.0, name="", mesh=None, hasOld=True, **kwargs):
        val = kwargs.get("val", value)
        val_arr = val.value if hasattr(val, "value") else val
        if np.ndim(val_arr) == 0:
            if mesh is not None:
                n_cells = getattr(mesh, "numberOfCells", len(getattr(mesh, "dx", [])))
                val_arr = np.full(n_cells, float(val_arr), dtype=np.float64)
            else:
                val_arr = np.array([float(val_arr)], dtype=np.float64)
        super().__init__(val_arr)
        self.name = name
        self.mesh = mesh
        self.hasOld = hasOld
        self.old = ArrayProxy(self.value.copy())

    def setValue(self, val, where=None):
        """Set array entries globally or at indices/face masks specified by ``where``."""
        if where is not None:
            mask = where.value if hasattr(where, "value") else where
            if (
                isinstance(mask, np.ndarray)
                and mask.dtype == bool
                and len(mask) == len(self.value) + 1
            ):
                if mask[0]:
                    self.value[0] = np.asarray(val)
                if mask[-1]:
                    self.value[-1] = np.asarray(val)
            else:
                self.value[mask] = np.asarray(val)
        else:
            self.value[:] = np.asarray(val)

    def updateOld(self):
        """Copy current cell values into the ``old`` snapshot proxy."""
        self.old.value[:] = self.value

    @property
    def faceValue(self):
        """Linearly interpolated cell-face values as a :class:`FaceValueProxy`."""
        if len(self.value) == 0:
            return FaceValueProxy(self.value)
        faces = np.empty(len(self.value) + 1, dtype=np.float64)
        faces[0] = self.value[0]
        faces[1:-1] = 0.5 * (self.value[:-1] + self.value[1:])
        faces[-1] = self.value[-1]
        return FaceValueProxy(faces)

    @property
    def faceGrad(self):
        """Compatibility property returning ``self``."""
        return self

    def constrain(self, *args, **kwargs):
        """No-op compatibility method for FiPy-style boundary constraints."""
        pass


DEFAULT_SALINITY = 0.0
DEFAULT_PRESSURE_BAR = 1.0


def seawater_viscosity(T, S=DEFAULT_SALINITY, P=DEFAULT_PRESSURE_BAR):
    """Calculate dynamic viscosity of seawater in cP (mPa*s).

    Implements the empirical polynomial of Kestin et al. (1981) / Boudreau (1997,
    Eq. 4.18), matching R ``marelac::viscosity`` and ``SedTrace.jl``.

    Parameters
    ----------
    T : float or array-like
        Temperature in degrees Celsius.
    S : float or array-like, optional
        Practical salinity in PSU (default: 0.0, freshwater).
    P : float or array-like, optional
        Total pressure in bar (default: 1.0).

    Returns
    -------
    float or np.ndarray
        Dynamic viscosity in cP (1e-2 g cm^-1 s^-1 = mPa*s).
    """
    T_val = getattr(T, "value", T)
    S_val = getattr(S, "value", S)
    P_val = getattr(P, "value", P)
    return (
        1.7910
        - T_val * (6.144e-02 - T_val * (1.4510e-03 - T_val * 1.6826e-05))
        - 1.5290e-04 * P_val
        + 8.3885e-08 * P_val * P_val
        + 2.4727e-03 * S_val
        + (6.0574e-06 * P_val - 2.6760e-09 * P_val * P_val) * T_val
        + (T_val * (4.8429e-05 - T_val * (4.7172e-06 - T_val * 7.5986e-08))) * S_val
    )


# Boudreau (1997) Tables 4.5 & 4.6 linear diffusion parameters (1e-10 m^2/s)
# for dissolved carbonate and weak-acid speciation sub-species.
DEFAULT_SPECIATED_DIFFUSION: dict[str, dict[str, float]] = {
    "CO2": {"m0": 9.39, "m1": 0.388},
    "HCO3": {"m0": 5.06, "m1": 0.275},
    "CO3": {"m0": 4.33, "m1": 0.199},
    "Hplus": {"m0": 54.4, "m1": 1.555},
    "OH": {"m0": 25.9, "m1": 1.094},
    "HS": {"m0": 10.4, "m1": 0.273},
    "H2S": {"m0": 8.74, "m1": 0.417},
    "BOH4": {"m0": 5.04, "m1": 0.205},
    "BOH3": {"m0": 5.60, "m1": 0.228},
}


def diff_coeff(T, m0, m1, phi, S=DEFAULT_SALINITY, P=DEFAULT_PRESSURE_BAR):
    """Calculate sediment molecular diffusion coefficient in m^2/s.

    Computes the infinite-dilution pure-water diffusivity from Boudreau (1997,
    Table 4.6), scales by the Stokes-Einstein seawater viscosity ratio
    ``mu(T, 0, 1.0) / mu(T, S, P)``, and divides by the tortuosity factor
    ``1 - ln(phi^2)``.

    Parameters
    ----------
    T : float or array-like
        Temperature in degrees Celsius.
    m0, m1 : float
        Linear temperature regression parameters from Boudreau (1997, Table 4.6).
    phi : float, array-like, or CellVariable
        Sediment porosity fraction in (0, 1).
    S : float or array-like, optional
        Practical salinity in PSU (default: 0.0, freshwater).
    P : float or array-like, optional
        Total pressure in bar (default: 1.0).

    Returns
    -------
    float or np.ndarray
        Sediment molecular diffusion coefficient in m^2/s.
    """
    T_val = getattr(T, "value", T)
    phi_val = getattr(phi, "value", phi)
    mu_pw = seawater_viscosity(T_val, S=0.0, P=DEFAULT_PRESSURE_BAR)
    mu_sw = seawater_viscosity(T_val, S=S, P=P)
    return (m0 + m1 * T_val) * 1e-10 * (mu_pw / mu_sw) / (1.0 - np.log(phi_val**2))


def boudreau_o2(T, phi, S=DEFAULT_SALINITY, P=DEFAULT_PRESSURE_BAR):
    """Calculate temperature-, viscosity-, and porosity-corrected O2 diffusivity in m^2/s.

    Implements Boudreau (1997, Ch. 4):
    ``D_O2 = (0.2604 + 0.006383 * (T + 273.15) / mu(T, S, P)) * 1e-9 / (1 - ln(phi^2))``.

    Parameters
    ----------
    T : float or array-like
        Temperature in degrees Celsius.
    phi : float, array-like, or CellVariable
        Sediment porosity fraction in (0, 1).
    S : float or array-like, optional
        Practical salinity in PSU (default: 0.0, freshwater).
    P : float or array-like, optional
        Total pressure in bar (default: 1.0).

    Returns
    -------
    float or np.ndarray
        Sediment molecular diffusion coefficient of dissolved O2 in m^2/s.
    """
    T_val = getattr(T, "value", T)
    phi_val = getattr(phi, "value", phi)
    mu_sw = seawater_viscosity(T_val, S=S, P=P)
    return (
        (0.2604 + 0.006383 * (T_val + 273.15) / mu_sw)
        * 1e-9
        / (1.0 - np.log(phi_val**2))
    )


def get_delta(c, li, r, threshold: float | np.ndarray | None = 1e-6):
    """Calculate isotopic delta (mUr) from total concentration, light isotope, and reference ratio.

    The heavy isotope concentration is derived as ``max(c, li) - li``. Output
    values are clipped to ``[-1000.0, 1000.0]`` mUr.

    Parameters
    ----------
    c : float or array-like
        Total mass or concentration.
    li : float or array-like
        Light isotope mass or concentration.
    r : float
        Standard reference ratio (heavy / light).
    threshold : float, array-like, or None, default=1e-6
        Concentration threshold on ``li`` below which delta is set to ``NaN``.
        If ``None``, defaults to ``1e-6``.

    Returns
    -------
    float or numpy.ndarray
        Delta value in mUr, clipped to ``[-1000.0, 1000.0]``.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        # 1. Numerical Safeguards
        # Ensure total mass 'c' is at least 'li' (light isotope) to avoid negative heavy mass
        # and prevent division by very near zero or zero.
        li_safe = np.maximum(li, 1e-30)
        c_safe = np.maximum(c, li_safe)

        h = c_safe - li_safe
        ratio = h / li_safe

        # 2. Thresholding for NaN
        thresh = 1e-6 if threshold is None else threshold
        d = np.where(li < thresh, np.nan, 1000 * (ratio - r) / r)

        # 3. Clipping Extreme Values
        d = np.clip(d, -1000.0, 1000.0)

    return d


def get_delta_from_concentration(
    c, li, r, threshold: float | np.ndarray | None = 1e-6
):
    """Calculate isotopic delta (mUr) from total concentration, light isotope, and reference ratio.

    The heavy isotope concentration is derived as ``max(c, li) - li``. Output
    values are clipped to ``[-1000.0, 1000.0]`` mUr.

    Parameters
    ----------
    c : float or array-like
        Total mass or concentration.
    li : float or array-like
        Light isotope mass or concentration.
    r : float
        Standard reference ratio (heavy / light).
    threshold : float, array-like, or None, default=1e-6
        Concentration threshold on ``li`` below which delta is set to ``NaN``.
        If ``None``, defaults to ``1e-6``.

    Returns
    -------
    float or numpy.ndarray
        Delta value in mUr, clipped to ``[-1000.0, 1000.0]``.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        li_safe = np.maximum(li, 1e-30)
        c_safe = np.maximum(c, li_safe)
        h = c_safe - li_safe
        ratio = h / li_safe
        thresh = 1e-6 if threshold is None else threshold
        d = np.where(li < thresh, np.nan, 1000 * (ratio - r) / r)
        d = np.clip(d, -1000.0, 1000.0)

    return d


def is_solid_species(species_name: str, mp: Any = None) -> bool:
    """Determine whether a chemical species is in the solid/particulate phase.

    Checks (in priority order):

    1. ``mp.bc_map``: if species has ``'type'`` in ``('particulate', 'solid')``.
    2. ``mp.species`` or ``mp.species_defs``: first checks ``'phase'``
       (``'solid'``/``'particulate'`` -> ``True``, ``'liquid'``/``'dissolved'`` -> ``False``),
       falling back to ``bool(meta['solid'])`` if ``'phase'`` is absent/unmatched.
    3. Standard diagenetic species conventions (FeS, FeS2, S0, Fe3, POC are solid).
    """
    if not species_name:
        return False

    base_name = species_name.replace("_32", "")

    if mp is not None:
        # 1. Check mp.bc_map
        bc_map = getattr(mp, "bc_map", None)
        if isinstance(bc_map, dict):
            for candidate in (species_name, base_name):
                if candidate in bc_map and isinstance(bc_map[candidate], dict):
                    sp_type = str(bc_map[candidate].get("type", "")).lower()
                    if sp_type in ("particulate", "solid"):
                        return True
                    if sp_type in ("dissolved", "liquid"):
                        return False

        # 2. Check mp.species or mp.species_defs
        for attr in ("species", "species_defs"):
            sp_dict = getattr(mp, attr, None)
            if isinstance(sp_dict, dict):
                for candidate in (species_name, base_name):
                    if candidate in sp_dict and isinstance(sp_dict[candidate], dict):
                        phase = str(sp_dict[candidate].get("phase", "")).lower()
                        if phase in ("solid", "particulate"):
                            return True
                        if phase in ("liquid", "dissolved"):
                            return False
                        is_sol = sp_dict[candidate].get("solid")
                        if is_sol is not None:
                            return bool(is_sol)

    # 3. Known convention fallback
    known_solids = {"FeS", "FeS2", "S0", "Fe3", "POC", "POC_fast", "POC_slow"}
    known_liquids = {"SO4", "H2S_tot", "h2s", "hs", "H2S", "HS", "Fe2_total", "O2"}

    if base_name in known_solids:
        return True
    if base_name in known_liquids:
        return False

    return False


def get_species_delta_threshold(
    species_name: str,
    mp: Any = None,
    phi: Any = None,
) -> float | np.ndarray:
    """Compute concentration threshold for isotope delta calculation based on species type.

    Precedence:

    1. Species-specific parameter: <speciesname>_delta_threshold (e.g. H2S_tot_delta_threshold).
    2. Phase-specific override: mp.delta_threshold_solid or mp.delta_threshold_liquid.
    3. Defaults: Liquids 0.001 mmol/L; solids bulk-equivalent concentration.
    """
    if not species_name:
        return 0.001

    base_name = species_name.replace("_32", "")

    # 1. Species-specific override on mp
    if mp is not None:
        for candidate in (
            f"{species_name}_delta_threshold",
            f"{base_name}_delta_threshold",
            f"{species_name.lower()}_delta_threshold",
            f"{base_name.lower()}_delta_threshold",
        ):
            val = (
                getattr(mp, candidate, None)
                if hasattr(mp, candidate)
                else (mp.get(candidate) if isinstance(mp, dict) else None)
            )
            if val is not None:
                return float(val)

    # 2. Phase-specific overrides / defaults
    thresh_liq = (
        float(getattr(mp, "delta_threshold_liquid", 0.001)) if mp is not None else 0.001
    )

    if is_solid_species(species_name, mp=mp):
        custom_solid = (
            getattr(mp, "delta_threshold_solid", None) if mp is not None else None
        )
        if custom_solid is not None:
            return float(custom_solid)

        # Bulk equivalent: C_bulk = C_solid * (1 - phi) = C_liquid * phi
        # -> C_solid = C_liquid * phi / (1 - phi)
        if phi is None and mp is not None:
            phi = getattr(mp, "phi", None)
        if hasattr(phi, "value"):
            phi = phi.value
        if phi is not None:
            phi_arr = np.asarray(phi, dtype=float)
            denom = np.maximum(1.0 - phi_arr, 1e-12)
            return thresh_liq * phi_arr / denom
        return (
            thresh_liq * 4.0
        )  # default phi=0.8 fallback -> thresh_liq * (0.8 / 0.2) = 0.004
    else:
        return thresh_liq


def get_l_mass(m, d, r):
    """Calculate the light isotope mass from the total mass and delta.

    :param m: total mass/concentration
    :param d: delta
    :param r: reference ratio

    :return: light isotope mass
    """
    return (1000.0 * m) / ((d + 1000.0) * r + 1000.0)


def relax_solution(curr_sol, last_sol, fraction):
    """Blend two solution vectors by ``fraction`` and clamp negative values to zero."""
    sol = last_sol * (1 - fraction) + curr_sol * fraction
    return sol * (sol >= 0)  # exclude negative solutions


def compute_compaction_face_fluxes(
    w_val: float | np.ndarray,
    advection: float,
    phi_val: float | np.ndarray,
    dphi_dt: np.ndarray | None = None,
    dx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(F_pw_faces, F_solid_faces, w_pw_cell, w_solid_cell)`` from fluid/solid continuity.

    When ``dphi_dt`` is provided, integrates full transient continuity upward
    from the lower boundary ``z = L``:

    - ``F_solid[i-1/2] = F_solid[i+1/2] - dphi_dt[i] * dx[i]``
    - ``F_pw[i-1/2]    = F_pw[i+1/2]    + dphi_dt[i] * dx[i]``

    where ``F_pw`` and ``F_solid`` have shape ``(N + 1,)`` (faces ``0 .. N``).
    When ``dphi_dt is None`` and ``w_val`` is uniform, reduces to steady-state
    compaction continuity. When ``dphi_dt is None`` and ``w_val`` is a
    non-uniform cell-centered array, computes cell-wise fluxes
    ``F_s = (1 - phi) * w`` and ``F_p = phi * (w - advection)`` and averages
    them onto interior faces.

    Raises
    ------
    ValueError
        If ``dphi_dt`` is provided without cell widths ``dx``.
    """
    phi_raw = getattr(phi_val, "value", phi_val)
    phi_arr = np.asarray(phi_raw, dtype=np.float64)
    if phi_arr.ndim == 0:
        n_cells = len(dx) if dx is not None else 1
        phi_arr = np.full(n_cells, float(phi_arr), dtype=np.float64)
    else:
        phi_arr = phi_arr.ravel()
        n_cells = len(phi_arr)

    w_raw = getattr(w_val, "value", w_val)
    w_arr = np.asarray(w_raw, dtype=np.float64)
    is_uniform_w = (w_arr.ndim == 0) or (w_arr.size > 0 and bool(np.all(w_arr == w_arr.ravel()[0])))

    F_solid_faces = np.empty(n_cells + 1, dtype=np.float64)
    F_pw_faces = np.empty(n_cells + 1, dtype=np.float64)

    if dphi_dt is None and not is_uniform_w and w_arr.size == n_cells:
        w_cells = w_arr.ravel()
        phis = 1.0 - phi_arr
        F_s_cells = phis * w_cells
        F_p_cells = phi_arr * (w_cells - float(advection))
        F_solid_faces[0] = F_s_cells[0]
        F_solid_faces[-1] = F_s_cells[-1]
        F_pw_faces[0] = F_p_cells[0]
        F_pw_faces[-1] = F_p_cells[-1]
        if n_cells > 1:
            F_solid_faces[1:-1] = 0.5 * (F_s_cells[:-1] + F_s_cells[1:])
            F_pw_faces[1:-1] = 0.5 * (F_p_cells[:-1] + F_p_cells[1:])
        w_solid_cell = w_cells.copy()
        w_pw_cell = w_cells - float(advection)
        return F_pw_faces, F_solid_faces, w_pw_cell, w_solid_cell

    w_top = float(w_arr) if w_arr.ndim == 0 else float(w_arr.ravel()[0])
    phi_top = float(phi_arr[0])
    phi_inf = float(phi_arr[-1])
    w_inf = w_top * (1.0 - phi_top) / max(1.0 - phi_inf, 1e-6)
    F_solid_faces[n_cells] = (1.0 - phi_top) * w_top
    F_pw_faces[n_cells] = phi_inf * w_inf - phi_top * float(advection)

    if dphi_dt is None:
        F_solid_faces[:n_cells] = F_solid_faces[n_cells]
        F_pw_faces[:n_cells] = F_pw_faces[n_cells]
    else:
        if dx is None:
            raise ValueError("Cell widths 'dx' are required when 'dphi_dt' is provided.")
        dphi_arr = np.asarray(dphi_dt, dtype=np.float64).ravel()
        dx_arr = np.asarray(dx, dtype=np.float64).ravel()
        for i in range(n_cells - 1, -1, -1):
            dm = dphi_arr[i] * dx_arr[i]
            F_solid_faces[i] = F_solid_faces[i + 1] - dm
            F_pw_faces[i] = F_pw_faces[i + 1] + dm

    w_solid_cell = 0.5 * (F_solid_faces[:-1] + F_solid_faces[1:]) / np.maximum(1.0 - phi_arr, 1e-6)
    w_pw_cell = 0.5 * (F_pw_faces[:-1] + F_pw_faces[1:]) / np.maximum(phi_arr, 1e-6)
    return F_pw_faces, F_solid_faces, w_pw_cell, w_solid_cell


def compute_compaction_velocities(
    w_val: float | np.ndarray,
    advection: float,
    phi_val: float | np.ndarray,
    dphi_dt: np.ndarray | None = None,
    dx: np.ndarray | None = None,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Return ``(w_pw, w_solid)`` satisfying fluid and solid compaction continuity.

    - When ``dphi_dt`` is not ``None``, delegates to
      :func:`compute_compaction_face_fluxes` (requiring ``dx``) and returns
      transient cell-averaged velocities.
    - When ``dphi_dt is None``, porosity varies with depth, and ``w_val`` is
      uniform, interprets ``w_val`` as the sedimentation rate ``w_0`` at the
      upper boundary (``z = 0``, ``phi_top = phi[0]``):

      - ``w_inf = w_0 * (1 - phi_top) / (1 - phi_inf)``
      - ``w_solid(z) = w_0 * (1 - phi_top) / (1 - phi(z))``
      - ``w_pw(z) = (phi_inf * w_inf - advection * phi_top) / phi(z)``
    - Otherwise (uniform porosity or non-uniform ``w_val`` with
      ``dphi_dt is None``), returns ``(w_val - float(advection), w_val)``.
    """
    if dphi_dt is not None:
        _, _, w_pw_cell, w_solid_cell = compute_compaction_face_fluxes(
            w_val, advection, phi_val, dphi_dt=dphi_dt, dx=dx
        )
        return w_pw_cell, w_solid_cell
    phi_arr = np.asarray(phi_val, dtype=np.float64)
    w_arr = np.asarray(w_val, dtype=np.float64)
    is_uniform_w = (w_arr.ndim == 0) or (len(w_arr) > 0 and bool(np.all(w_arr == w_arr[0])))
    if phi_arr.ndim > 0 and len(phi_arr) > 1 and not np.all(phi_arr == phi_arr[0]) and is_uniform_w:
        w_top = float(w_arr) if w_arr.ndim == 0 else float(w_arr[0])
        phi_top = float(phi_arr[0])
        phi_inf = float(phi_arr[-1])
        w_inf = w_top * (1.0 - phi_top) / max(1.0 - phi_inf, 1e-6)
        w_pw = (phi_inf * w_inf - float(advection) * phi_top) / np.maximum(phi_arr, 1e-6)
        w_solid = w_top * (1.0 - phi_top) / np.maximum(1.0 - phi_arr, 1e-6)
        return w_pw, w_solid
    return w_val - float(advection), w_val


def get_flux(
    species: str,
    depth: float | str | None = None,
    result: Any | None = None,
    c: Any | None = None,
    mp: Any | None = None,
    z: Any | None = None,
    D_mol: Any | None = None,
    df: Any | None = None,
    units: str | None = None,
) -> float:
    """Calculate the 1D vertical flux of a chemical species at a given depth or lower boundary.

    For single-phase species, the total flux ``J(z)`` (positive downwards) is::

        J(z) = J_adv(z) + J_diff(z)
             = eff_phi(z) * w_eff(z) * C(z) - eff_phi(z) * D_eff(z) * (dC / dz)

    where ``w_eff`` is obtained from :func:`compute_compaction_velocities`.

    Special handling:

    - **Mixed-phase species** (``phase == "mixed"``): uses the
      partition-weighted velocity ``w_eff = f_dis * w_pw + (1 - f_dis) * w_solid``
      and split diffusive flux
      ``-eff_phi * (D_liq * d(f_dis * C)/dz + D_bio * d((1 - f_dis) * C)/dz)``.
    - **Species-resolved diffusion**: when ``mp.species_resolved_diffusion`` is
      ``True`` (default) and the species is registered by
      :func:`build_species_resolved_flux_spec` (e.g., ``DIC``, ``TA``,
      ``H2S_tot``, and their isotope companions), calls
      :func:`evaluate_acid_base_speciation` (updating speciation state on
      ``c``/``mp``) and sums sub-species diffusive fluxes
      ``sum(alpha * eff_phi * D_eff_sub * dC_sub/dz)``.

    Parameters
    ----------
    species : str
        Name of the species (e.g. 'SO4', 'Fe2', 'FeS', 'POC').
    depth : float, str, or None, optional
        Depth at which to calculate the flux. Can be a numeric value in meters or a string
        with units (e.g. '10 cm', '0.5 m'). If None (default), the flux is calculated at
        the lower boundary of the domain.
    result : Any, optional
        DiageneticModelResult object or object containing (mp, c, z, D_mol, df).
    c : Any, optional
        Concentration container or dictionary holding species concentration profiles.
    mp : Any, optional
        Model parameters object containing porosity (phi), sedimentation velocity (w),
        species metadata, etc.
    z : Any, optional
        Depth coordinate array (cell centers or profile depths in meters).
    D_mol : Any, optional
        Container holding diffusion coefficients (molecular diffusion and bioturbation D_bio).
    df : Any, optional
        DataFrame of simulation results (e.g. from result.save_csv() or result.df).
    units : str or None, optional
        Desired return unit (e.g. 'mol/(m^2*s)', 'mmol/(m^2*yr)', 'umol/(cm^2*yr)').
        If None (default), returns internal MANTIS flux units: mol/(m^2 * s).

    Returns
    -------
    float
        Calculated flux (in internal mol/(m^2*s) or converted to specified units).

    Raises
    ------
    ValueError
        If the concentration profile for ``species`` cannot be found.
    UnitParseError
        If ``depth`` contains an invalid unit specification.
    """
    # 1. Unpack context from result if provided
    if result is not None:
        if mp is None and hasattr(result, "mp"):
            mp = result.mp
        if c is None and hasattr(result, "c"):
            c = result.c
        if z is None and hasattr(result, "z"):
            z = result.z
        if D_mol is None and hasattr(result, "D_mol"):
            D_mol = result.D_mol
        if df is None and hasattr(result, "df") and result.df is not None:
            df = result.df

    def _get_val(obj: Any) -> Any:
        if hasattr(obj, "value"):
            return obj.value
        return obj

    # 2. Extract z coordinates
    z_arr = None
    if z is not None:
        z_arr = np.asarray(_get_val(z), dtype=np.float64)
    elif df is not None and "z" in df:
        z_arr = np.asarray(df["z"], dtype=np.float64)
    elif mp is not None and hasattr(mp, "z") and mp.z is not None:
        z_arr = np.asarray(_get_val(mp.z), dtype=np.float64)
    elif mp is not None and hasattr(mp, "mesh") and mp.mesh is not None:
        z_arr = np.asarray(mp.mesh.cellCenters[0], dtype=np.float64)

    # 3. Extract concentration profile for the species
    c_arr = None
    if c is not None:
        if hasattr(c, species):
            c_arr = np.asarray(_get_val(getattr(c, species)), dtype=np.float64)
        elif isinstance(c, dict) and species in c:
            c_arr = np.asarray(_get_val(c[species]), dtype=np.float64)
        elif hasattr(c, f"c_{species}"):
            c_arr = np.asarray(_get_val(getattr(c, f"c_{species}")), dtype=np.float64)
        elif isinstance(c, dict) and f"c_{species}" in c:
            c_arr = np.asarray(_get_val(c[f"c_{species}"]), dtype=np.float64)

    if c_arr is None and df is not None:
        for col_cand in (f"c_{species}", species):
            if col_cand in df:
                c_arr = np.asarray(df[col_cand], dtype=np.float64)
                break

    if c_arr is None:
        raise ValueError(f"[MANTIS ERROR] Species '{species}' concentration profile could not be found.")

    N = len(c_arr)
    if z_arr is None:
        # Default uniform 1-meter column if no coordinates provided
        z_arr = np.linspace(0.0, 1.0, N)

    # 4. Determine species phase and basis
    is_solid = is_solid_species(species, mp=mp)
    species_defs = getattr(mp, "species_defs", None) or getattr(mp, "species", None)
    sp_meta = species_defs.get(species, {}) if isinstance(species_defs, dict) else {}
    sp_phase = sp_meta.get("phase", "solid" if is_solid else "liquid")
    sp_basis = sp_meta.get("basis", None)

    if sp_basis in ("liquid", "porewater"):
        is_dissolved = True
    elif sp_basis == "solid":
        is_dissolved = False
    else:
        is_dissolved = (sp_phase == "liquid")

    # 5. Extract porosity phi
    phi_raw = None
    if df is not None and "phi" in df:
        phi_raw = np.asarray(df["phi"], dtype=np.float64)
    elif mp is not None and hasattr(mp, "phi") and mp.phi is not None:
        phi_raw = _get_val(mp.phi)
    elif c is not None and hasattr(c, "phi"):
        phi_raw = _get_val(c.phi)

    if phi_raw is None:
        phi_arr = np.full(N, 0.8, dtype=np.float64)
    else:
        phi_arr = np.asarray(phi_raw, dtype=np.float64)
        if phi_arr.ndim == 0:
            phi_arr = np.full(N, float(phi_arr), dtype=np.float64)

    eff_phi_arr = phi_arr if is_dissolved else (1.0 - phi_arr)

    # Resolve dissolved partition fraction for mixed-phase species before velocity/diffusion scaling
    f_dis_arr: np.ndarray | None = None
    if sp_phase == "mixed":
        f_dis = getattr(mp, f"{species}_dis_frac", getattr(mp, f"{species.lower()}_dis_frac", None)) if mp is not None else None
        if f_dis is None and mp is not None:
            f_dis = getattr(mp, "fe2_dis_frac", getattr(mp, f"{species}_dissolved", getattr(mp, "Fe2_diss", 1.0)))
        if f_dis is None:
            f_dis = 1.0
        f_dis_arr = np.asarray(_get_val(f_dis), dtype=np.float64)

    # 6. Extract advective velocity w
    w_raw = None
    if df is not None and "w" in df:
        w_raw = np.asarray(df["w"], dtype=np.float64)
    elif mp is not None and hasattr(mp, "w") and mp.w is not None:
        w_raw = _get_val(mp.w)

    if w_raw is None:
        w_arr = np.zeros(N, dtype=np.float64)
    else:
        w_arr = np.asarray(w_raw, dtype=np.float64)
        if w_arr.ndim == 0:
            w_arr = np.full(N, float(w_arr), dtype=np.float64)

    # Accounting for compaction or porewater advection
    adv_sub = float(_get_val(getattr(mp, "advection", 0.0) if mp is not None else 0.0))
    w_pw_comp, w_solid_comp = compute_compaction_velocities(w_arr, adv_sub, phi_arr)
    if sp_phase == "mixed":
        w_solid = w_solid_comp if not is_dissolved else w_arr
        f_dis_adv = 1.0 if f_dis_arr is None else f_dis_arr
        w_eff = f_dis_adv * w_pw_comp + (1.0 - f_dis_adv) * w_solid
    elif is_dissolved:
        w_eff = w_pw_comp
    else:
        w_eff = w_solid_comp

    # 7. Extract diffusion/bioturbation coefficients D_eff
    D_mol_val: float | np.ndarray = 0.0
    if D_mol is not None:
        if hasattr(D_mol, species):
            D_mol_val = _get_val(getattr(D_mol, species))
        elif isinstance(D_mol, dict) and species in D_mol:
            D_mol_val = _get_val(D_mol[species])
    elif df is not None:
        for d_cand in (f"D_{species}", species):
            if d_cand in df:
                D_mol_val = np.asarray(df[d_cand], dtype=np.float64)
                break

    D_bio_val: float | np.ndarray = 0.0
    if D_mol is not None:
        if hasattr(D_mol, "D_bio"):
            D_bio_val = _get_val(D_mol.D_bio)
        elif isinstance(D_mol, dict) and "D_bio" in D_mol:
            D_bio_val = _get_val(D_mol["D_bio"])
    elif df is not None and "D_bio" in df:
        D_bio_val = np.asarray(df["D_bio"], dtype=np.float64)
    elif mp is not None and hasattr(mp, "D_bio"):
        D_bio_val = _get_val(mp.D_bio)

    D_mol_arr = np.asarray(D_mol_val, dtype=np.float64)
    if D_mol_arr.ndim == 0:
        D_mol_arr = np.full(N, float(D_mol_arr), dtype=np.float64)

    D_bio_arr = np.asarray(D_bio_val, dtype=np.float64)
    if D_bio_arr.ndim == 0:
        D_bio_arr = np.full(N, float(D_bio_arr), dtype=np.float64)

    bt_solutes = bool(getattr(mp, "BT_solutes", True)) if mp is not None else True

    if sp_phase == "mixed":
        assert f_dis_arr is not None
        d_diss_stored: float | np.ndarray = 1.0
        if D_mol is not None:
            if hasattr(D_mol, f"{species}_diss_frac"):
                d_diss_stored = _get_val(getattr(D_mol, f"{species}_diss_frac"))
            elif isinstance(D_mol, dict) and f"{species}_diss_frac" in D_mol:
                d_diss_stored = _get_val(D_mol[f"{species}_diss_frac"])
        elif df is not None and f"{species}_diss_frac" in df:
            d_diss_stored = np.asarray(df[f"{species}_diss_frac"], dtype=np.float64)

        d_stored_arr = np.asarray(d_diss_stored, dtype=np.float64)
        if np.all(d_stored_arr == 1.0):
            D_mol_raw_arr = D_mol_arr
        else:
            D_mol_raw_arr = D_mol_arr / np.maximum(d_stored_arr, 1e-30)

        f_b = np.clip(f_dis_arr, 0.0, 1.0)
        if N == 1:
            d_cliq_dz = np.zeros(1, dtype=np.float64)
            d_csorb_dz = np.zeros(1, dtype=np.float64)
        else:
            d_cliq_dz = np.gradient(f_b * c_arr, z_arr)
            d_csorb_dz = np.gradient((1.0 - f_b) * c_arr, z_arr)
            bc_map = getattr(mp, "bc_map", None)
            sp_bc = bc_map.get(species, {}) if isinstance(bc_map, dict) else {}
            is_const_f = (f_b.ndim == 0) or bool(np.allclose(f_b, f_b.flat[0], rtol=0.0, atol=1e-12))
            if is_const_f:
                f0 = float(f_b.flat[0]) if f_b.ndim > 0 else float(f_b)
                if sp_bc.get("bot_type") == "Neumann":
                    bot_g = float(sp_bc.get("bot", 0.0))
                    d_cliq_dz[-1] = f0 * bot_g
                    d_csorb_dz[-1] = (1.0 - f0) * bot_g
                if sp_bc.get("type") == "Neumann":
                    top_g = float(sp_bc.get("top", 0.0))
                    d_cliq_dz[0] = f0 * top_g
                    d_csorb_dz[0] = (1.0 - f0) * top_g

        D_liq_arr = D_mol_raw_arr + D_bio_arr if bt_solutes else D_mol_raw_arr
        flux_profile = eff_phi_arr * w_eff * c_arr - eff_phi_arr * (
            D_liq_arr * d_cliq_dz + D_bio_arr * d_csorb_dz
        )
    else:
        used_species_resolved = False
        if (
            not is_solid
            and mp is not None
            and D_mol is not None
            and c is not None
            and getattr(mp, "species_resolved_diffusion", True)
        ):
            s_defs = getattr(mp, "species_defs", None) or {}
            sp_defs_cfg = getattr(mp, "speciation", None) or {}
            cand_names = [
                sp_k for sp_k, sp_m in s_defs.items()
                if isinstance(sp_m, dict) and sp_m.get("include", True)
            ]
            if species not in cand_names:
                cand_names.append(species)
            spec_reg = build_species_resolved_flux_spec(cand_names, s_defs, sp_defs_cfg, D_mol, mp)
            if spec_reg is not None and species in spec_reg["components"]:
                evaluate_acid_base_speciation(c, mp)
                comp_cfg = spec_reg["components"][species]
                sub_arrays: list[tuple[float, np.ndarray, np.ndarray]] = []
                all_found = True
                for term in comp_cfg["terms"]:
                    c_sub = resolve_speciated_term_array(
                        c,
                        term["sub_name"],
                        iso_parent_comp=comp_cfg.get("iso_parent"),
                        iso_comp_name=species if comp_cfg.get("iso_parent") else None,
                        iso_sub_name=term.get("iso_sub_name"),
                    )
                    if c_sub is None or len(c_sub) != N:
                        all_found = False
                        break
                    d_sub_arr = np.asarray(term["D_mol"], dtype=np.float64)
                    if d_sub_arr.ndim == 0:
                        d_sub_arr = np.full(N, float(d_sub_arr), dtype=np.float64)
                    d_eff_sub = np.maximum(d_sub_arr + (D_bio_arr if bt_solutes else 0.0), 0.0)
                    sub_arrays.append((float(term["alpha"]), c_sub, d_eff_sub))
                if all_found and sub_arrays:
                    diff_flux = np.zeros(N, dtype=np.float64)
                    if N > 1:
                        bc_map = getattr(mp, "bc_map", None)
                        sp_bc = bc_map.get(species, {}) if isinstance(bc_map, dict) else {}
                        for alpha, c_sub, d_eff_sub in sub_arrays:
                            dC_sub_dz = np.gradient(c_sub, z_arr)
                            diff_flux += alpha * eff_phi_arr * d_eff_sub * dC_sub_dz
                        if sp_bc.get("bot_type") == "Neumann" and float(sp_bc.get("bot", 0.0)) == 0.0:
                            diff_flux[-1] = 0.0
                        if sp_bc.get("type") == "Neumann" and float(sp_bc.get("top", 0.0)) == 0.0:
                            diff_flux[0] = 0.0
                    flux_profile = eff_phi_arr * w_eff * c_arr - diff_flux
                    used_species_resolved = True

        if not used_species_resolved:
            if is_solid:
                D_eff_arr = np.maximum(D_bio_arr, 0.0)
            else:
                D_eff_arr = np.maximum(D_mol_arr + (D_bio_arr if bt_solutes else 0.0), 0.0)

            # 8. Compute concentration gradient dC/dz
            if N == 1:
                dC_dz = np.zeros(1, dtype=np.float64)
            else:
                dC_dz = np.gradient(c_arr, z_arr)
                # Check boundary condition specifications for exact boundary derivatives if at edges
                bc_map = getattr(mp, "bc_map", None)
                sp_bc = bc_map.get(species, {}) if isinstance(bc_map, dict) else {}
                if sp_bc.get("bot_type") == "Neumann":
                    dC_dz[-1] = float(sp_bc.get("bot", 0.0))
                if sp_bc.get("type") == "Neumann":
                    dC_dz[0] = float(sp_bc.get("top", 0.0))

            # 9. Compute total flux profile: J = eff_phi * w * C - eff_phi * D * (dC/dz)
            flux_profile = eff_phi_arr * w_eff * c_arr - eff_phi_arr * D_eff_arr * dC_dz

    # 10. Evaluate flux at target depth or lower boundary
    if depth is None:
        flux_val = float(flux_profile[-1])
    else:
        target_z = _to_meters(depth)
        flux_val = float(np.interp(target_z, z_arr, flux_profile))

    # 11. Convert units if requested
    if units is not None:
        import pint

        ureg = pint.UnitRegistry()
        q: Any = flux_val * ureg("mol / (meter^2 * second)")
        return float(q.to(units).magnitude)

    return flux_val


def bioturbation_profile(z, D_max, cutoff_depth, threshold=1e-12):
    """Compute a sigmoid bioturbation diffusivity profile truncated at ``cutoff_depth``.

    Fits a dynamic steepness so the profile starts at ``D_max`` near the
    surface, drops to ``threshold`` at ``cutoff_depth``, and is clamped to
    ``0.0`` for ``z > cutoff_depth``. Returns ``np.zeros_like(z)`` if
    ``cutoff_depth <= 0`` or ``D_max <= threshold``.
    """
    # 1. Safety Checks
    if cutoff_depth <= 0 or D_max <= threshold:
        return np.zeros_like(z)

    # 2. Calculate the Magnitude of the Drop
    # We need to drop from D_max down to threshold.
    # ratio represents the magnitude of this drop (e.g., 10,000,000x)
    ratio = (D_max / threshold) - 1
    log_ratio = np.log(ratio)

    # 3. Dynamic Steepness Calculation
    # We want the "slide" to start at z=0 and finish exactly at z=cutoff_depth.
    # To fit the full drop (log_ratio) into the distance (cutoff_depth):
    # k = total_drop_in_log_units / distance
    # We add a safety factor (e.g., 1.1) to ensure the 'shoulder' is slightly below surface
    calculated_steepness = (log_ratio / cutoff_depth) * 1.05

    # 4. Calculate Inflection Point
    # The inflection point is where the value is half of D_max.
    # Based on the calculated steepness, we shift the curve so the tail hits
    # 'threshold' exactly at 'cutoff_depth'.
    shift = log_ratio / calculated_steepness
    inflection_point = cutoff_depth - shift

    # 5. Generate Sigmoid
    sigmoid = D_max / (1 + np.exp(calculated_steepness * (z - inflection_point)))

    # 6. Hard Clamp
    sigmoid[z > cutoff_depth] = 0.0

    return sigmoid


def bioturbation_profile_2(z, D_max, cutoff_depth, threshold=1e-12):
    """Generate a sigmoid mixing profile.

    That fits EXACTLY within 'cutoff_depth'.  Calculates dynamic steepness so shallow
    depths get sharper curves automatically.
    """
    # Safety: If depth is zero or D_max is negligible, return zeros
    if cutoff_depth <= 0 or D_max <= threshold:
        return np.zeros_like(z)

    # 1. Calculate how "steep" we need to be to drop from D_max to threshold
    #    within the allocated depth.
    #    formula: D_max / (1 + exp(k * z)) = threshold
    ratio = (D_max / threshold) - 1
    if ratio <= 0:
        return np.zeros_like(z)

    total_drop_log = np.log(ratio)

    # We want the drop to finish slightly before the cutoff (95% of depth)
    # to ensure the clamp is clean.
    effective_depth = cutoff_depth * 0.95
    calculated_steepness = total_drop_log / effective_depth

    # 2. Calculate the "Shift" (Inflection Point)
    #    We shift the curve so it starts flat at surface and drops at the end.
    #    Shifting by log(ratio)/k moves the tail to the cutoff.
    #    We shift slightly less to keep the 'shoulder' near the surface.
    shift = total_drop_log / calculated_steepness
    inflection_point = cutoff_depth - shift

    # 3. Generate Profile
    sigmoid = D_max / (1 + np.exp(calculated_steepness * (z - inflection_point)))

    # 4. Hard Clamp to ensure true zero below the cutoff
    sigmoid[z > cutoff_depth] = 0.0

    return sigmoid


def compute_sigmoidal_db(z, Db0, xL, xbm):
    """Compute the bio-diffusivity (Db) at a specific depth (z).

    Using Equation 4 from van de Velde and Meysman (2016).

    Parameters
    ----------
    z   : float or np.ndarray
          Depth into the sediment in m
    Db0 : float
          Bio-diffusivity coefficient m^2/s
    xL  : float
          Depth of the mixed layer in m
    xbm : float
          Attenuation coefficient determining the width of the transition zone [m]

    Returns
    -------
    float or np.ndarray: The bio-diffusivity at depth z.

    """
    z_cm = z * 100
    xL_cm = xL * 100
    xbm_cm = xbm * 100

    # Define the term used in the exponents
    exponent_term = -(z_cm - xL_cm) / (0.25 * xbm_cm)

    # Use a robust sigmoid formula to avoid overflow/NaN warnings
    # We clip the exponent to a range that won't overflow double precision floats (~700)
    # This still results in 0.0 or Db0 as expected at the limits.
    Db_z = Db0 / (1.0 + np.exp(np.clip(-exponent_term, -700, 700)))

    return Db_z


def compute_exponential_db(z, Db0, x_atten):
    """Compute the bio-diffusivity (Db) with exponential attenuation with depth.

    Db(z) = Db0 * exp(-z / x_atten)

    Parameters
    ----------
    z       : float or np.ndarray
              Depth into the sediment in m
    Db0     : float
              Bio-diffusivity coefficient at sediment-water interface (m^2/s)
    x_atten : float
              Attenuation depth scale in m

    Returns
    -------
    float or np.ndarray
        The bio-diffusivity at depth z.

    """
    if Db0 == 0.0 or x_atten <= 0.0:
        return np.zeros_like(z, dtype=np.float64)
    z_arr = np.asarray(z.value if hasattr(z, "value") else z, dtype=np.float64)
    return Db0 * np.exp(-z_arr / float(x_atten))


def compute_bio_irrigation_alpha(z, alpha0, x_irr):
    """Compute the bio-irrigation coefficient (alpha) at a specific depth (z).

    Using Equation 6 from van de Velde and Meysman (2016).

    Parameters
    ----------
    z     : float or np.ndarray
            Depth into the sediment (m).
    alpha0: float
            Bio-irrigation coefficient at the sediment-water interface(SWI).
    x_irr : float
            Attenuation coefficient determining the depth of irrigation (m).

    Returns
    -------
    float or np.ndarray
        The irrigation intensity at depth z.

    """
    if alpha0 == 0.0 or x_irr <= 0.0:
        return np.zeros_like(z, dtype=np.float64)
    z = z * 100
    x_irr = x_irr * 100
    # Equation 6: alpha(z) = alpha0 * exp(-z / x_irr)
    alpha_z = alpha0 * np.exp(-z / x_irr)

    return alpha_z


def make_grid(L, initial_spacing, max_spacing, r=1.05):
    """Construct a 1D grid driven by spacing constraints.

    Growth is geometric (at rate r) until max_spacing is reached.

    Parameters
    ----------
    L : float
        Total length of the domain (max depth).
    initial_spacing : float
        The size of the first cell (at z=0).
    max_spacing : float
        Maximum cell size allowed.
    r : float, default=1.05
        Geometric growth rate.

    Returns
    -------
    tuple of (Mesh1D, numpy.ndarray)
        (mesh, z_centers)
    """
    if initial_spacing >= max_spacing:
        initial_spacing = max_spacing

    dx_list = []
    current_z = 0
    current_dx = initial_spacing

    # 1. Geometric Section
    while current_z + current_dx < L and current_dx < max_spacing:
        dx_list.append(current_dx)
        current_z += current_dx
        current_dx *= r

    # 2. Uniform Section
    if current_z < L:
        remaining_L = L - current_z
        n_uniform = int(np.ceil(remaining_L / max_spacing))
        if n_uniform > 0:
            actual_uniform_dx = remaining_L / n_uniform
            dx_list.extend([actual_uniform_dx] * n_uniform)

    dx_array = np.array(dx_list)
    N = len(dx_array)
    print(f"Grid generated with {N} points.")

    mesh = Mesh1D(dx=dx_array)
    z_centers = mesh.cellCenters[0]

    return mesh, z_centers


def save_data(
    mp, c, k, species_list, z, D_mol, diagenetic_reactions
):
    """Save model results synchronously to a CSV file.

    Returns
    -------
    tuple[pandas.DataFrame, pathlib.Path]
        ``(df, fqfn)`` containing the output dataframe and written CSV path.
    """
    c_numpy = data_container(
        {s: ArrayProxy(val.value if hasattr(val, "value") else val) for s, val in c.items()}
    )
    mp_numpy = data_container(mp)
    phi_val = mp.phi.value if hasattr(mp.phi, "value") else mp.phi
    mp_numpy.phi = ArrayProxy(phi_val)
    f_final, RATES = diagenetic_reactions(mp_numpy, c_numpy, k, data_container())

    return _save_data_to_disk(mp, c, k, species_list, z, D_mol, f_final)


def _save_data_to_disk(mp, c, k, species_list, z, D_mol, f_final):
    """Write simulation data to disk."""
    import pathlib as pl

    import pandas as pd

    update_all_species(c, mp)

    data = {"z": z}

    def get_v(obj):
        """Extract value from FiPy-like variables or return as-is."""
        if hasattr(obj, "value"):
            return obj.value
        return obj

    species_defs = getattr(mp, "species_defs", None) or getattr(mp, "species", None)
    if isinstance(species_defs, dict):
        all_species = list(species_defs.keys())
    else:
        all_species = list(species_list)

    # 1. Collect all basic concentrations and rates across all defined species
    for species_name in all_species:
        if hasattr(c, species_name):
            data[f"c_{species_name}"] = get_v(getattr(c, species_name))
        res_tuple = getattr(f_final, species_name, None)
        if res_tuple is not None and hasattr(res_tuple, "__len__") and len(res_tuple) > 2 and res_tuple[2] is not None:
            data[f"f_{species_name}"] = get_v(res_tuple[2])
        elif f"c_{species_name}" in data:
            data[f"f_{species_name}"] = np.zeros(len(z))

    # Export process-specific rates dynamically
    for key in f_final:
        if key not in all_species:
            res_tuple = getattr(f_final, key)
            if res_tuple is not None and hasattr(res_tuple, "__len__") and len(res_tuple) > 2:
                data[f"f_{key}"] = get_v(res_tuple[2])

    # 2. Save all items in D_mol (diffusion coefficients)
    for d_name, d_val in D_mol.items():
        key = f"D_{d_name}" if (d_name in all_species or d_name in species_list) else d_name
        data[key] = get_v(d_val)

    # 3. Calculate delta values dynamically for all isotope companions
    phi_val = data.get("phi", getattr(mp, "phi", None))
    iso_stds = getattr(mp, "isotope_standards", {})

    if isinstance(species_defs, dict):
        from mantis.chemistry import get_element_stoichiometry

        for base, meta in species_defs.items():
            iso_dict = meta.get("isotopes")
            if not iso_dict or not isinstance(iso_dict, dict):
                continue

            if f"c_{base}" not in data:
                continue

            for iso, iso_ref in iso_dict.items():
                if f"c_{iso}" not in data:
                    continue
                c_iso = data[f"c_{iso}"]

                # Resolve standard key
                std_key = iso_ref if iso_ref in iso_stds else None
                if not std_key:
                    for k_std, v_std in iso_stds.items():
                        if isinstance(v_std, dict) and v_std.get("element") == iso_ref:
                            std_key = k_std
                            break
                if not std_key or std_key not in iso_stds or "ratio" not in iso_stds[std_key]:
                    raise ValueError(
                        f"[MANTIS ERROR] Standard '{iso_ref}' with a valid 'ratio' is not defined in isotope_standards in species.py."
                    )
                std_ratio = float(iso_stds[std_key]["ratio"])
                std_elem = iso_stds[std_key].get("element") if isinstance(iso_stds[std_key], dict) else None
                stoich = get_element_stoichiometry(meta, std_elem or (iso_ref if isinstance(iso_ref, str) else None))
                tot = data[f"c_{base}"] * stoich
                thresh = get_species_delta_threshold(base, mp=mp, phi=phi_val)
                delta_val = get_delta(tot, c_iso, std_ratio, threshold=thresh)

                col_name = f"{std_key}_{base}"
                data[col_name] = delta_val
                data[f"d_{base}"] = delta_val
                if "delta_name" in meta:
                    data[meta["delta_name"]] = delta_val
    else:
        # Fallback if species_defs is not passed on mp
        for base in species_list:
            iso_candidates = [f"{base}_32", f"{base}_iso"]
            for iso in iso_candidates:
                if f"c_{base}" in data and f"c_{iso}" in data:
                    tot = data[f"c_{base}"]
                    c_iso = data[f"c_{iso}"]
                    thresh = get_species_delta_threshold(base, mp=mp, phi=phi_val)
                    if (
                        hasattr(mp, "isotope_standards")
                        and "S" in mp.isotope_standards
                        and isinstance(mp.isotope_standards["S"], dict)
                        and "ratio" in mp.isotope_standards["S"]
                    ):
                        r_std = float(mp.isotope_standards["S"]["ratio"])
                    elif hasattr(mp, "VCDT"):
                        r_std = float(mp.VCDT)
                    else:
                        raise ValueError(
                            "[MANTIS ERROR] Standard ratio for 'S' is not defined in isotope_standards or mp.VCDT."
                        )
                    delta_val = get_delta(tot, c_iso, r_std, threshold=thresh)
                    data[f"d_{base}"] = delta_val
                    data[f"d34S_{base}"] = delta_val

    # 4. Carbonate system speciation diagnostics
    if hasattr(c, "TA") and hasattr(c, "DIC"):
        compute_carbonate_speciation(c, mp)
        data["pH"] = get_v(c.pH)
        data["c_CO3"] = get_v(c.CO3)
        data["c_HCO3"] = get_v(c.HCO3)
        data["c_CO2"] = get_v(c.CO2)
        if "c_Ca2" in data and hasattr(mp, "Ksp_calcite"):
            ksp_val = np.asarray(mp.Ksp_calcite, dtype=np.float64)
            data["Omega_calcite"] = (data["c_Ca2"] * data["c_CO3"]) / (ksp_val + 1e-30)

    phi_raw = get_v(getattr(mp, "phi", 0.8))
    phi_arr = np.asarray(phi_raw, dtype=np.float64)
    data["phi"] = phi_arr if phi_arr.ndim > 0 and len(phi_arr) == len(z) else np.full(len(z), float(phi_arr))

    w_raw = get_v(getattr(mp, "w", 0.0))
    w_arr = np.asarray(w_raw, dtype=np.float64)
    data["w"] = w_arr if w_arr.ndim > 0 and len(w_arr) == len(z) else np.full(len(z), float(w_arr))

    df = pd.DataFrame(data)
    # Ensure no NaN from misalignment by strictly using the same structure
    caller_dir = getattr(mp, "base_dir", None) or getattr(mp, "_caller_dir", None) or pl.Path.cwd()
    fqfn = pl.Path(caller_dir) / f"{mp.plot_name}.csv"
    df.to_csv(fqfn, index=False)

    return df, fqfn


def save_state(c, filename, mp=None):
    """Save the current concentration profiles (state) to a compressed numpy file.

    :param c: data_container containing species as CellVariables
    :param filename: Path to save the NPZ file
    :param mp: optional parameter container to update dynamic equilibrium species first
    """
    from pathlib import Path

    if mp is not None:
        with contextlib.suppress(Exception):
            update_all_species(c, mp)

    path = Path(filename)
    if path.exists():
        path.rename(f"{filename}-old")

    state_dict = {}
    for key, var in c.items():
        if hasattr(var, "value"):
            state_dict[key] = var.value
        elif isinstance(var, np.ndarray):
            state_dict[key] = var

    if mp is not None and getattr(mp, "z", None) is not None:
        state_dict["_z"] = np.asarray(mp.z, dtype=np.float64)

    np.savez_compressed(filename, **state_dict)
    print(f"State saved to {filename}")


def read_state(c, filename, z=None):
    """Read concentration profiles (state) from a compressed numpy file and update ``c``.

    When ``z`` is provided and the state file contains grid coordinates (``_z``),
    profiles are linearly interpolated onto ``z`` if the grids differ.

    Parameters
    ----------
    c : data_container
        Container holding species variables.
    filename : str or pathlib.Path
        Path to the ``.npz`` state file.
    z : array-like or None, optional
        Target cell-center coordinates in meters for grid interpolation.

    Returns
    -------
    bool
        ``True`` if the state file was loaded, ``False`` if it does not exist.
    """
    import pathlib as pl

    if not pl.Path(filename).exists():
        print(f"Warning: State file {filename} not found. Skipping initialization.")
        return False

    z_new = np.asarray(z, dtype=np.float64) if z is not None else None
    if z_new is None:
        # Automatically infer target grid coordinates from FiPy CellVariables in `c`
        for var in c.values():
            mesh = getattr(var, "mesh", None)
            if mesh is not None and hasattr(mesh, "cellCenters"):
                cc = getattr(mesh.cellCenters, "value", mesh.cellCenters)
                if isinstance(cc, np.ndarray) and cc.ndim > 1:
                    z_new = np.asarray(cc[0], dtype=np.float64)
                elif hasattr(cc, "__getitem__"):
                    first = cc[0]
                    z_new = np.asarray(getattr(first, "value", first), dtype=np.float64)
                else:
                    z_new = np.asarray(cc, dtype=np.float64)
                break

    interpolated = False
    rescaled_normalized = False
    n_old = None
    len_old = None

    with np.load(filename) as data:
        z_old = np.asarray(data["_z"], dtype=np.float64) if "_z" in data.files else None
        for key in data.files:
            if key == "_z":
                continue
            if hasattr(c, key):
                var = getattr(c, key)
                arr = np.asarray(data[key], dtype=np.float64)
                if z_new is not None:
                    if z_old is not None and (
                        len(arr) != len(z_new)
                        or not np.allclose(z_old, z_new, rtol=1e-9, atol=1e-12)
                    ):
                        arr = np.interp(z_new, z_old, arr)
                        interpolated = True
                        n_old = len(z_old)
                        len_old = float(z_old[-1])
                    elif len(arr) != len(z_new):
                        n_old = len(arr)
                        arr = np.interp(
                            np.linspace(0.0, 1.0, len(z_new)),
                            np.linspace(0.0, 1.0, len(arr)),
                            arr,
                        )
                        rescaled_normalized = True
                elif hasattr(var, "value") and len(arr) != len(np.asarray(var.value)):
                    n_target = len(np.asarray(var.value))
                    n_old = len(arr)
                    arr = np.interp(
                        np.linspace(0.0, 1.0, n_target),
                        np.linspace(0.0, 1.0, len(arr)),
                        arr,
                    )
                    rescaled_normalized = True
                if hasattr(var, "setValue"):
                    var.setValue(arr)
                else:
                    c[key] = arr
            else:
                print(
                    f"Warning: Species {key} found in state file but not in model container."
                )

    if interpolated and z_new is not None:
        print(
            f"State loaded and interpolated from {filename} "
            f"({n_old} cells, L={len_old:.4g} m -> {len(z_new)} cells, L={float(z_new[-1]):.4g} m)"
        )
    elif rescaled_normalized:
        n_target_str = len(z_new) if z_new is not None else "target"
        print(
            f"Warning: State file '{filename}' lacks '_z' coordinates; "
            f"rescaled species profiles by normalized grid index ({n_old} -> {n_target_str} cells)."
        )
    else:
        print(f"State loaded from {filename}")
    return True


def safe_ratio(
    num: np.ndarray,
    den: np.ndarray,
    fill: float | int,
) -> np.ndarray:
    """Return ``num / den`` element‑wise while protecting against division‑by‑zero.

    Parameters
    ----------
    num : np.ndarray
        Numerator array (any shape that broadcasts with ``den``).
    den : np.ndarray
        Denominator array. Zeros are handled gracefully.
    fill : float or int
        Required value to place where ``den == 0`` (e.g. ``np.nan`` or ``0``).

    Returns
    -------
    np.ndarray
        Array of the same shape as the broadcasted inputs containing the
        element‑wise ratios. Positions where ``den`` is zero contain ``fill``.

    Notes
    -----
    * ``np.divide`` is used with the ``where`` argument – this avoids the
      creation of intermediate infinities and suppresses the runtime warning.
    * The output array is allocated with ``np.empty_like(num, dtype=float)`` so
      the result is always a floating‑point array, even if the inputs are integer.

    """
    # Ensure float output – division of ints would truncate otherwise
    out = np.empty_like(num, dtype=float)

    # Perform division only where denominator is non‑zero
    np.divide(num, den, out=out, where=den != 0)

    # Fill the “bad” positions
    out[den == 0] = fill
    return out


def calculate_k_iron_reduction(Fe3, h2s):
    """Calculate the rate constant k_FeOx-SII for an array of Fe3+/H2S ratios.

    Based on Equation 46 and 47 from Halevy et al. (2023).
    """
    # 1. Define the piecewise conditions for half-life (tau_1/2) in hours
    # Condition 1: Ratio < 1 -> tau = 1.5h [cite: 1462]
    # Condition 2: 1 <= Ratio <= 2 -> Linear transition [cite: 1463]
    # Condition 3: Ratio > 2 -> tau = 0.5h [cite: 1464]

    ratios = safe_ratio(Fe3, h2s, 10.0)

    tau_half = np.piecewise(
        ratios,
        [ratios < 1, (ratios >= 1) & (ratios <= 2), ratios > 2],
        [1.5, lambda r: 0.5 + 1.0 * (2.0 - r), 0.5],
    )

    # 2. Calculate the rate constant k = 0.693 / tau_1/2
    k_values = 0.693 / tau_half

    return k_values / (60 * 60 * 24 * 1e3)


def wt_percent_to_solid_conc(wp, mw, d, phi):
    """Convert dry-mass weight percent of a solid component to bulk concentration.

    Output units are mmol L⁻¹ (i.e. mol m⁻³).

    Parameters
    ----------
    wp : float or array‑like
        Weight percentage of the component (0–100 %).
    mw : float
        Molecular weight of the component (g mol⁻¹).
    d  : float
        Grain density of the pure solid (g cm⁻³).
    phi : float
        Porosity of the bulk material (fraction, 0–1).

    Returns
    -------
    C_bulk : float or np.ndarray
        Concentration in mol m⁻³ (identical numerically to mmol L⁻¹).

    Notes
    -----
    The conversion assumes a representative bulk volume of 1 m³.
    1 m³ = 1 000 000 cm³, hence the factor 1e6 in the formula.

    """
    # Ensure inputs are NumPy arrays for broadcasting (works also for scalars)
    wp = np.asarray(wp, dtype=float)
    phi = np.asarray(phi, dtype=float)

    # 1. Mass fraction (dimensionless)
    w_frac = wp / 100.0

    phi_val = getattr(phi, "value", phi)

    # 2. Bulk density of the pure component (g cm⁻³)
    rho_bulk = d * (1.0 - phi_val)

    # 3. Mass of the component per 1 m³ bulk volume (g)
    #    1 m³ = 1 000 000 cm³
    mass_per_m3 = rho_bulk * w_frac * 1.0e6  # g m⁻³

    # 4. Convert mass to moles (mol m⁻³)
    C_bulk = mass_per_m3 / mw  # mol m⁻³

    return C_bulk


def solid_conc_to_umol_per_g(C_solid, d):
    """Convert solid-volume concentration (mmol L^-1 solid) to umol/g dry sediment.

    Parameters
    ----------
    C_solid : float or array-like
        Concentration per unit solid volume (mmol L^-1 solid, i.e. umol/cm^3 or mol/m^3).
    d : float
        Grain (particle) density of the pure solid (g cm^-3).

    Returns
    -------
    umol_gram : float or np.ndarray
        Concentration in umol/g *dry* sediment.
    """
    return C_solid / d


def solid_conc_to_wt_percent(C_solid, mw, d, phi):
    """Convert solid-volume concentration to dry-sediment weight percent.

    Input units are mmol L⁻¹ solid.

    Parameters
    ----------
    C_solid : float or array‑like
        Concentration per unit solid volume (mmol L⁻¹ of solid).
        Numerically this is equivalent to mol m⁻³ of solid because
        1 mmol L⁻¹ = 1 mol m⁻³.
    mw : float
        Molecular weight of the component (g mol⁻¹).
    d : float
        Grain (particle) density of the pure solid (g cm⁻³).
    phi : float
        Porosity of the bulk sediment (fraction, 0 ≤ phi ≤ 1).

    Returns
    -------
    wt_percent : float or np.ndarray
        Weight percentage of the component in the *dry* sediment
        (0 – 100 %).  If `phi == 1` (no solid) the function returns
        `np.nan` because a weight‑percent is undefined.

    Notes
    -----
    The conversion follows the steps:

    1. Convert solid‑phase concentration to bulk‑phase concentration:
       C_bulk = C_solid * (1‑phi)   [mol m⁻³ bulk].

    2. Mass of solute per bulk volume:
       m_sol = C_bulk * mw          [g m⁻³].

    3. Dry bulk density of the sediment:
       rho_dry = d * (1‑phi) * 1e6  [g m⁻³].

    4. Weight fraction = m_sol / rho_dry, then multiplied by 100 for wt%.

    Because the factor (1‑phi) appears in both numerator and denominator,
    it cancels analytically, leaving a result that is independent of porosity.
    The implementation keeps the full expression for clarity and to
    guard against accidental misuse.

    """
    # -----------------------------------------------------------------
    # 1. Input handling / validation
    # -----------------------------------------------------------------
    C_solid = np.asarray(C_solid, dtype=float)

    # -----------------------------------------------------------------
    # 2. Core calculation
    # -----------------------------------------------------------------
    # (a) Bulk concentration (mol m⁻³)
    C_bulk = C_solid * (1.0 - phi)

    # (b) Mass of solute per bulk volume (g m⁻³)
    m_sol = C_bulk * mw  # because 1 mmol L⁻¹ = 1 mol m⁻³

    # (c) Dry bulk density (g m⁻³)
    rho_dry = d * (1.0 - phi) * 1e6  # 1 g cm⁻³ = 1 × 10⁶ g m⁻³

    # (d) Weight percent
    wt_percent = (m_sol / rho_dry) * 100.0

    return wt_percent


def liquid_conc_to_wt_percent(C_pw, mw, d, phi):
    """Convert dissolved porewater concentration to dry-sediment weight percent.

    Converts mmol L⁻¹ porewater to wt % dry mass.

    Parameters
    ----------
    C_pw : float or array‑like
        Pore‑water concentration (mmol L⁻¹).  Numerically this is the
        same as mol m⁻³ because 1 mmol L⁻¹ = 1 mol m⁻³.
    mw : float
        Molecular weight of the dissolved component (g mol⁻¹).
    d : float
        Grain (particle) density of the pure solid (g cm⁻³).  Typical
        values for quartz‑rich sediments are ≈2.65 g cm⁻³.
    phi : float
        Porosity of the bulk material (fraction, 0 ≤ phi ≤ 1).

    Returns
    -------
    wt_percent : float or np.ndarray
        Weight percentage of the component in the *dry* sediment
        (0 – 100 %).  If phi == 0 the function returns 0 because no
        pore‑water (and thus no dissolved iron) can exist.

    Notes
    -----
    The conversion proceeds as

    1. **Moles of solute per bulk volume**
       `n_bulk = C_pw * phi`   (mol m⁻³)

       (`C_pw` is per pore‑water volume, so we multiply by the
       fraction of the bulk that is water.)

    2. **Mass of solute per bulk volume**
       `m_solute = n_bulk * mw`   (g m⁻³)

    3. **Mass of dry solids per bulk volume**
       The dry‑bulk density ρ_bulk = d · (1 – phi)   (g cm⁻³)
       Convert to g m⁻³: `rho_bulk = d * (1 - phi) * 1e6`

    4. **Weight percent**
       `wt% = (m_solute / rho_bulk) * 100`

    The function is fully vectorised (accepts NumPy arrays) and
    performs basic input validation.

    """
    # -----------------------------------------------------------------
    # 1. Input validation
    # -----------------------------------------------------------------
    C_pw = np.asarray(C_pw, dtype=float)

    # -----------------------------------------------------------------
    # 2. Core calculation
    # -----------------------------------------------------------------
    # (a) moles of solute per bulk volume (mol m⁻³)
    n_bulk = C_pw * phi  # because 1 mmol L⁻¹ = 1 mol m⁻³

    # (b) grams of solute per bulk volume (g m⁻³)
    m_solute = n_bulk * mw  # g m⁻³

    # (c) dry‑bulk density (g m⁻³)
    rho_bulk = d * (1.0 - phi) * 1e6  # 1 g cm⁻³ = 1 × 10⁶ g m⁻³

    # (d) weight percent
    wt_percent = (m_solute / rho_bulk) * 100.0

    return wt_percent


def solid_conc_to_wt_percent_old(C_bulk, mw, d, phi):
    """Convert bulk concentration back to dry-solid weight percent.

    Input units are mmol L⁻¹ (≡ mol m⁻³).

    Parameters
    ----------
    C_bulk : float or array‑like
        Bulk concentration (mol m⁻³; same numerically as mmol L⁻¹).
    mw : float
        Molecular weight of the component (g mol⁻¹).
    d  : float
        Grain density of the pure solid (g cm⁻³).
    phi : float
        Porosity of the bulk material (fraction, 0–1).

    Returns
    -------
    wp : float or np.ndarray
        Weight percentage (0–100 %) of the component in the dry mass.

    """
    C_bulk = np.asarray(C_bulk, dtype=float)
    phi = np.asarray(phi, dtype=float)

    # 1. Bulk density of the pure solid (g cm⁻³)
    phi_val = getattr(phi, "value", phi)
    rho_bulk = d * (1.0 - phi_val)

    # 2. Mass of the component per 1 m³ bulk volume (g m⁻³)
    #    mass = concentration × molecular weight
    mass_per_m3 = C_bulk * mw  # g m⁻³

    # 3. Convert mass per m³ to a mass fraction of the dry solid.
    #    mass_per_m3 = rho_bulk * w_frac * 1e6   →  w_frac = mass / (rho_bulk·1e6)
    w_frac = mass_per_m3 / (rho_bulk * 1.0e6)  # dimensionless

    # 4. Finally express as weight percent (0–100 %)
    wp = w_frac * 100.0
    return wp


_executor = None


def _get_executor():
    """Create a module‑wide ThreadPoolExecutor on first use."""
    global _executor
    if _executor is None:
        from concurrent.futures import ThreadPoolExecutor

        _executor = ThreadPoolExecutor(max_workers=1)
    return _executor


def check_peclet_numbers(mesh, mp, D_mol, species_list, bc_map):
    """Compute cell Peclet numbers for dissolved species and warn where ``Pe > 2``."""
    # Get cell sizes (dx)
    # For a 1D mesh, mesh.dx is an array of cell lengths
    dx = mesh.dx

    bt_solutes = bool(getattr(mp, "BT_solutes", True)) if mp is not None else True

    for species in species_list:
        props = bc_map.get(species)
        if not isinstance(props, dict):
            continue

        # 1. Determine Velocity
        if props.get("phase") == "liquid" or props.get("type") == "dissolved":
            vel = mp.w - getattr(mp, "advection", 0.0)

            # 2. Determine Diffusion
            d_mol_arr = np.asarray(getattr(D_mol, species, 0.0), dtype=np.float64)
            if bt_solutes:
                d_val = d_mol_arr + np.asarray(getattr(D_mol, "D_bio", 0.0), dtype=np.float64)
            else:
                d_val = d_mol_arr

            # 3. Calculate Pe for every cell
            # We use a small epsilon to avoid division by zero
            pe_cells = (np.abs(vel) * dx) / (d_val + 1e-20)

            max_pe = np.max(pe_cells)

            if max_pe > 2:
                print(f"Species: {species:10} | Max Pe: {max_pe:.2f}")
                print(
                    "  --> WARNING: Pe > 2. Numerical dispersion/oscillations likely."
                )


def check_reactant_coexistence(
    mesh_or_z,
    c,
    reaction_pairs: list[dict] | None = None,
    k: Any = None,
    D_mol: Any = None,
    threshold_rel: float = 0.05,
    min_cells_resolved: int = 3,
    verbose: bool = True,
    force_grid_report: bool = False,
    current_grid_setup: list | None = None,
) -> list[dict]:
    """Analyze post-simulation concentration profiles for numerical reactant co-existence.

    Evaluates whether steep reaction fronts (e.g. oxic-anoxic transition, FeS precipitation)
    are adequately resolved by the mesh or suffer from artificial numerical mixing within
    discrete grid cells.

    Parameters
    ----------
    mesh_or_z : Mesh1D, np.ndarray, or tuple
        FiPy 1D Mesh object, 1D numpy array of cell center coordinates (z in meters),
        or tuple (z, dz).
    c : dict or data_container
        Mapping of species names (or variable objects) to concentration arrays.
    reaction_pairs : list of dict, optional
        Custom list of reaction definitions to check. If None, default diagenetic
        redox/precipitation pairs are checked (H2S_tot+O2, fe2+O2, fe2+H2S_tot, Fe3+H2S_tot, CH4+SO4).
        Each dict can specify: 'name', 'sp_A', 'sp_B', 'k', 'k_key', 'D_eff'.
    k : object or dict, optional
        Reaction constants container or dictionary.
    D_mol : object or dict, optional
        Diffusion coefficients container or dictionary.
    threshold_rel : float, optional
        Fraction of maximum reaction rate proxy used to demarcate the active front (default 0.05).
    min_cells_resolved : int, optional
        Minimum number of grid cells required to span the front for adequate spatial resolution (default 3).
    verbose : bool, optional
        Whether to print diagnostic messages and warnings (default True).
    force_grid_report : bool, optional
        If True, always invoke :func:`recommend_grid_setup` with ``force=True``
        when ``results`` is non-empty (default False).

    Returns
    -------
    list of dict
        Diagnostic report for each active reaction front found.

    Notes
    -----
    When ``(force_grid_report and results)`` or
    ``(verbose and not warnings_found and results)``, prints grid coarsening
    recommendations via :func:`recommend_grid_setup`.

    """
    # 1. Extract coordinates and cell widths
    if hasattr(mesh_or_z, "dx") and hasattr(mesh_or_z, "cellCenters"):
        dz = np.asarray(getattr(mesh_or_z.dx, "value", mesh_or_z.dx), dtype=float)
        cc = getattr(mesh_or_z.cellCenters, "value", mesh_or_z.cellCenters)
        if isinstance(cc, np.ndarray) and cc.ndim > 1:
            z = np.asarray(cc[0], dtype=float)
        elif hasattr(cc, "__getitem__"):
            first = cc[0]
            z = np.asarray(getattr(first, "value", first), dtype=float)
        else:
            z = np.asarray(getattr(cc, "value", cc), dtype=float)
        if dz.ndim == 0 or len(dz) != len(z):
            dz = np.full_like(z, float(dz) if dz.ndim == 0 else float(dz[0]))
    elif isinstance(mesh_or_z, tuple) and len(mesh_or_z) == 2:
        z = np.asarray(mesh_or_z[0], dtype=float)
        dz = np.asarray(mesh_or_z[1], dtype=float)
    else:
        z = np.asarray(mesh_or_z, dtype=float)
        dz = np.empty_like(z)
        if len(z) <= 1:
            dz = np.ones_like(z)
        else:
            dz[0] = 2.0 * z[0] if z[0] > 0 else (z[1] - z[0])
            dz[1:-1] = 0.5 * (z[2:] - z[:-2])
            dz[-1] = z[-1] - z[-2]

    # 2. Helper to extract species concentration array with aliases
    def _get_species_array(name: str):
        candidates = [name, f"c_{name}", name.lower(), name.upper()]
        if name in ("H2S_tot", "h2s", "c_h2s", "c_H2S_tot"):
            candidates += ["H2S_tot", "c_H2S_tot", "h2s", "c_h2s", "HS", "H2S"]
        elif name in ("fe2", "Fe2", "fe2_total", "Fe2_total", "Fe2_liq"):
            candidates += ["fe2", "c_fe2", "Fe2", "fe2_total", "Fe2_total", "Fe2_liq"]
        elif name in ("Fe3", "c_Fe3"):
            candidates += ["Fe3", "c_Fe3", "Fe3_total"]
        elif name in ("O2", "c_O2"):
            candidates += ["O2", "c_O2"]
        elif name in ("SO4", "c_SO4"):
            candidates += ["SO4", "c_SO4"]
        elif name in ("CH4", "c_CH4"):
            candidates += ["CH4", "c_CH4"]

        for cand in candidates:
            val = None
            if isinstance(c, dict) and cand in c:
                val = c[cand]
            elif hasattr(c, cand):
                val = getattr(c, cand)
            if val is not None:
                arr = getattr(val, "value", val)
                return np.asarray(arr, dtype=float)
        return None

    # 3. Default reaction pairs if not explicitly passed
    if reaction_pairs is None:
        reaction_pairs = [
            {
                "name": "Sulfide Oxidation by O2",
                "sp_A": "H2S_tot",
                "sp_B": "O2",
                "k_key": "H2S_tot_O2",
            },
            {
                "name": "Fe2 Oxidation by O2",
                "sp_A": "fe2",
                "sp_B": "O2",
                "k_key": "fe2_O2",
            },
            {
                "name": "FeS Precipitation (Fe2 + H2S_tot)",
                "sp_A": "fe2",
                "sp_B": "H2S_tot",
                "k_key": "fe2_h2s",
            },
            {
                "name": "Iron Reduction by Sulfide (Fe3 + H2S_tot)",
                "sp_A": "Fe3",
                "sp_B": "H2S_tot",
                "k_key": "Fe3_H2S_tot",
            },
            {
                "name": "Methane Oxidation by SO4 (SMTZ)",
                "sp_A": "CH4",
                "sp_B": "SO4",
                "k_key": "CH4_SO4",
            },
        ]

    results = []
    warnings_found = []

    for rxn in reaction_pairs:
        name = rxn["name"]
        sp_a = rxn["sp_A"]
        sp_b = rxn["sp_B"]

        ca = _get_species_array(sp_a)
        cb = _get_species_array(sp_b)

        if ca is None or cb is None:
            continue

        r_proxy = ca * cb
        r_max = float(np.max(r_proxy))

        if r_max <= 1e-20:
            continue  # Inactive or non-intersecting front

        active = r_proxy >= (threshold_rel * r_max)
        idx_peak = int(np.argmax(r_proxy))
        left = idx_peak
        while left > 0 and active[left - 1]:
            left -= 1
        right = idx_peak
        while right < len(z) - 1 and active[right + 1]:
            right += 1
        front_mask = np.zeros_like(active, dtype=bool)
        front_mask[left : right + 1] = True
        n_cells = int(np.sum(front_mask))

        z_peak = float(z[idx_peak])
        dz_peak = float(dz[idx_peak])

        total_flux = float(np.sum(r_proxy * dz))
        peak_cell_flux_frac = float(
            (r_proxy[idx_peak] * dz_peak) / (total_flux + 1e-30)
        )

        # Resolve rate constant and diffusion coefficient only if explicitly provided
        k_val = rxn.get("k")
        if k_val is None and k is not None:
            k_key = rxn.get("k_key")
            k_candidates = [k_key] if k_key else []
            if k_key == "fe2_O2":
                k_candidates += ["Fe2_O2", "fe2_O2"]
            elif k_key == "Fe3_H2S_tot":
                k_candidates += ["Fe3_hs", "Fe3_H2S_tot", "Fe3_h2s"]
            elif k_key == "fe2_h2s":
                k_candidates += ["FeS_isp", "fe2_h2s", "FeS_H2S_tot"]
            elif k_key == "CH4_SO4":
                k_candidates += ["k_AOM", "AOM", "CH4_SO4"]

            for cand in k_candidates:
                if hasattr(k, cand):
                    k_val = getattr(k, cand)
                    break
                elif isinstance(k, dict) and cand in k:
                    k_val = k[cand]
                    break

        d_eff = rxn.get("D_eff")
        if d_eff is None and D_mol is not None:
            cand_list = [
                sp_a,
                sp_b,
                sp_a.upper(),
                sp_b.upper(),
                sp_a.lower(),
                sp_b.lower(),
            ]
            if sp_a in ("fe2", "Fe2") or sp_b in ("fe2", "Fe2"):
                cand_list += ["Fe2_total", "fe2_total", "Fe2", "fe2"]
            if sp_a in ("H2S_tot", "h2s") or sp_b in ("H2S_tot", "h2s"):
                cand_list += ["H2S_tot", "h2s"]

            for sp_cand in cand_list:
                if hasattr(D_mol, sp_cand):
                    d_eff = getattr(D_mol, sp_cand)
                    break
                elif isinstance(D_mol, dict) and sp_cand in D_mol:
                    d_eff = D_mol[sp_cand]
                    break

        # Extract local scalars at idx_peak (supports depth-dependent arrays)
        k_local = None
        if k_val is not None:
            k_arr = getattr(k_val, "value", k_val)
            if hasattr(k_arr, "__getitem__") and not np.isscalar(k_arr):
                k_local = float(k_arr[idx_peak])
            else:
                k_local = float(k_arr)

        d_local = None
        if d_eff is not None:
            d_arr = getattr(d_eff, "value", d_eff)
            if hasattr(d_arr, "__getitem__") and not np.isscalar(d_arr):
                d_local = float(d_arr[idx_peak])
            else:
                d_local = float(d_arr)
            # Add bioturbation profile if present in D_mol
            if D_mol is not None and hasattr(D_mol, "D_bio"):
                dbio = getattr(D_mol.D_bio, "value", D_mol.D_bio)
                if hasattr(dbio, "__getitem__") and not np.isscalar(dbio):
                    d_local += float(dbio[idx_peak])
                elif dbio is not None:
                    d_local += float(dbio)

        # Use the local concentration scale across the active reaction front rather than
        # the global column maximum (which can be orders of magnitude larger far away from
        # the front, e.g., deep sulfidic zones in long cores).
        c_scale = max(float(np.max(ca[front_mask])), float(np.max(cb[front_mask])))
        delta_phys = None
        da_ii = None
        if k_local is not None and d_local is not None and k_local > 0 and c_scale > 0:
            delta_phys = float(np.sqrt(d_local / (k_local * c_scale + 1e-30)))
            da_ii = float((k_local * c_scale * (dz_peak**2)) / (d_local + 1e-30))

        # Check resolution criteria
        is_warning = False
        reasons = []
        if n_cells < min_cells_resolved:
            is_warning = True
            reasons.append(
                f"Front span ({n_cells} cells) < recommended minimum ({min_cells_resolved})"
            )
        if peak_cell_flux_frac > 0.5:
            is_warning = True
            reasons.append(
                f"Peak cell contains {peak_cell_flux_frac * 100:.1f}% (>50%) of reaction flux"
            )
        if (
            delta_phys is not None
            and dz_peak > (2.0 * delta_phys)
            and (n_cells < (2 * min_cells_resolved) or peak_cell_flux_frac > 0.25)
        ):
            is_warning = True
            reasons.append(
                f"Local grid cell dz ({dz_peak * 1e3:.2f} mm) > 2x physical front width ({delta_phys * 1e3:.2f} mm)"
            )

        z_front_min = float(np.min(z[front_mask]))
        z_front_max = float(np.max(z[front_mask]))
        target_dz = dz_peak * 0.33
        if delta_phys is not None:
            target_dz = min(target_dz, delta_phys * 0.5)

        info = {
            "name": name,
            "sp_A": sp_a,
            "sp_B": sp_b,
            "z_peak": z_peak,
            "dz_peak": dz_peak,
            "front_bounds": (z_front_min, z_front_max),
            "n_cells": n_cells,
            "peak_flux_fraction": peak_cell_flux_frac,
            "da_ii": da_ii,
            "delta_phys": delta_phys,
            "is_warning": is_warning,
            "reasons": reasons,
            "recommended_dz": target_dz,
        }
        results.append(info)

        if is_warning:
            da_ii_str = f"{da_ii:.1e}" if da_ii is not None else "N/A"
            delta_phys_str = (
                f"{delta_phys * 1e3:.2f} mm" if delta_phys is not None else "N/A"
            )
            msg = (
                f"\n[WARNING: Numerical Reactant Co-existence Detected]\n"
                f"  Reaction: '{name}' ({sp_a} + {sp_b})\n"
                f"  Front location (peak): z = {z_peak * 100:.2f} cm (depth cell index: {idx_peak})\n"
                f"  Local grid resolution: dz = {dz_peak * 1e3:.2f} mm\n"
                f"  Estimated physical front width: {delta_phys_str}\n"
                f"  Front cell span (N_cells): {n_cells} cell(s) (minimum recommended: >= {min_cells_resolved})\n"
                f"  Peak cell flux fraction: {peak_cell_flux_frac * 100:.1f}%\n"
                f"  Local spatial Damköhler (Da_II): {da_ii_str}\n"
                f"  Reasons: {'; '.join(reasons)}"
            )
            warnings_found.append((msg, z_front_min, z_front_max, target_dz))
            if verbose:
                print(msg)

    if warnings_found and results:
        rec = recommend_grid_setup(
            mesh_or_z=mesh_or_z,
            front_results=results,
            verbose=False,
            force=True,
            refine_only=True,
            current_grid_setup=current_grid_setup,
        )
        if verbose:
            if rec is not None:
                lines = [
                    f"  --> Action recommended: Update grid_setup "
                    f"({rec['n_current']} -> {rec['n_recommended']} cells):",
                ]
                lines.extend(format_grid_setup_lines(rec["grid_setup"], indent="      "))
                print("\n".join(lines))
            else:
                for _, z_fmin, z_fmax, t_dz in warnings_found:
                    print(
                        f"  --> Action recommended: In grid_setup, refine the mesh around "
                        f"z = [{z_fmin * 100:.4f}, {z_fmax * 100:.4f}] cm "
                        f"to spacing <= {t_dz * 1e3:.4f} mm."
                    )
    elif (force_grid_report and results) or (verbose and results):
        recommend_grid_setup(
            mesh_or_z=mesh_or_z,
            front_results=results,
            verbose=True if force_grid_report else verbose,
            force=force_grid_report,
        )

    return results


def recommend_grid_setup(
    mesh_or_z,
    front_results: list[dict],
    target_cells_per_front: int = 8,
    min_savings_fraction: float = 0.35,
    front_padding_factor: float = 0.5,
    growth_ratio: float = 1.25,
    verbose: bool = True,
    force: bool = False,
    refine_only: bool = False,
    current_grid_setup: list | None = None,
) -> dict | None:
    """Recommend a coarsened ``grid_setup`` when active reaction fronts are over-resolved.

    Builds contiguous ``[start, stop, start_dz, stop_dz]`` sections compatible with
    :func:`make_grid_from_sections` and only emits a message when the recommended grid
    reduces the cell count by more than ``min_savings_fraction`` (default 35%).

    Parameters
    ----------
    mesh_or_z : Mesh1D, np.ndarray, or tuple
        FiPy 1D Mesh object, 1D numpy array of cell center coordinates (z in meters),
        or tuple (z, dz).
    front_results : list of dict
        Diagnostic list returned by :func:`check_reactant_coexistence`.
    target_cells_per_front : int, default=8
        Desired number of grid cells spanning each active reaction front.
    min_savings_fraction : float, default=0.35
        Minimum fractional cell-count reduction required to emit a recommendation.
    front_padding_factor : float, default=0.5
        Fraction of each front's width to pad on both sides.
    growth_ratio : float, default=1.25
        Maximum grading factor between neighboring breakpoints.
    verbose : bool, default=True
        Whether to print the recommendation when savings exceed ``min_savings_fraction``.
    force : bool, default=False
        If True, bypasses the ``min_savings_fraction`` early-return guard and
        returns (and prints if ``verbose``) the recommendation regardless of
        savings.

    Returns
    -------
    dict or None
        Dictionary with keys ``grid_setup``, ``n_current``, ``n_recommended``, and
        ``savings_fraction`` if savings exceed ``min_savings_fraction`` or
        ``force=True``, else ``None``.
    """
    if not front_results:
        return None

    # Extract coordinates and cell widths
    if hasattr(mesh_or_z, "dx") and hasattr(mesh_or_z, "cellCenters"):
        dz = np.asarray(getattr(mesh_or_z.dx, "value", mesh_or_z.dx), dtype=float)
        cc = getattr(mesh_or_z.cellCenters, "value", mesh_or_z.cellCenters)
        if isinstance(cc, np.ndarray) and cc.ndim > 1:
            z = np.asarray(cc[0], dtype=float)
        elif hasattr(cc, "__getitem__"):
            first = cc[0]
            z = np.asarray(getattr(first, "value", first), dtype=float)
        else:
            z = np.asarray(getattr(cc, "value", cc), dtype=float)
        if dz.ndim == 0 or len(dz) != len(z):
            dz = np.full_like(z, float(dz) if dz.ndim == 0 else float(dz[0]))
    elif isinstance(mesh_or_z, tuple) and len(mesh_or_z) == 2:
        z = np.asarray(mesh_or_z[0], dtype=float)
        dz = np.asarray(mesh_or_z[1], dtype=float)
    else:
        z = np.asarray(mesh_or_z, dtype=float)
        if len(z) <= 1:
            return None
        dz = np.empty_like(z)
        dz[0] = 2.0 * z[0] if z[0] > 0 else (z[1] - z[0])
        dz[1:-1] = 0.5 * (z[2:] - z[:-2])
        dz[-1] = z[-1] - z[-2]

    n_current = len(z)
    if n_current < 4:
        return None

    z_min = max(0.0, float(z[0] - 0.5 * dz[0]))
    z_max = float(z[-1] + 0.5 * dz[-1])
    domain_len = z_max - z_min
    if domain_len <= 0:
        return None

    # Allow coarsening away from fronts unless refine_only=True preserves existing spacing
    dz_coarse = min(domain_len * 0.25, max(float(np.max(dz)), 0.05 * domain_len))
    dz_target = dz.copy() if refine_only else np.full(n_current, dz_coarse, dtype=float)

    breakpoints = {z_min, z_max}
    if refine_only and current_grid_setup:
        for sec in current_grid_setup:
            if len(sec) >= 2:
                try:
                    b0 = _to_meters(sec[0])
                    b1 = _to_meters(sec[1])
                    if z_min < b0 < z_max:
                        breakpoints.add(float(b0))
                    if z_min < b1 < z_max:
                        breakpoints.add(float(b1))
                except Exception:
                    continue

    for r in front_results:
        if refine_only and not r.get("is_warning"):
            continue
        zf0, zf1 = r["front_bounds"]
        dz_peak = float(r["dz_peak"])
        width = max(zf1 - zf0, dz_peak)
        pad = max(front_padding_factor * width, dz_peak)
        w0 = max(z_min, zf0 - pad)
        w1 = min(z_max, zf1 + pad)
        if w1 <= w0:
            continue

        if r.get("is_warning"):
            dz_front = float(r["recommended_dz"])
        else:
            dz_from_cells = width / max(target_cells_per_front, 1)
            delta_phys = r.get("delta_phys")
            if delta_phys is not None and delta_phys > 0:
                dz_front = min(dz_from_cells, 0.5 * float(delta_phys))
            else:
                dz_front = dz_from_cells
            dz_front = max(dz_front, dz_peak)

        dz_front = float(np.clip(dz_front, 1e-6, dz_coarse))
        mask = (z >= w0) & (z <= w1)
        if np.any(mask):
            dz_target[mask] = np.minimum(dz_target[mask], dz_front)
        breakpoints.add(w0)
        breakpoints.add(w1)

    # Smooth grading by physical distance (not cell index) forward and backward
    slope = max(growth_ratio - 1.0, 0.05)
    for i in range(1, n_current):
        dz_target[i] = min(dz_target[i], dz_target[i - 1] + slope * (z[i] - z[i - 1]))
    for i in range(n_current - 2, -1, -1):
        dz_target[i] = min(dz_target[i], dz_target[i + 1] + slope * (z[i + 1] - z[i]))

    # Build contiguous [start, stop, start_dz, stop_dz] sections from sorted breakpoints
    pts = sorted(breakpoints)
    extra_pts = set(pts)
    for i in range(len(pts) - 1):
        s0, s1 = pts[i], pts[i + 1]
        if s1 - s0 <= 1e-12:
            continue
        interior = (z > s0) & (z < s1)
        if np.any(interior):
            dz0 = float(np.interp(s0, z, dz_target))
            dz1 = float(np.interp(s1, z, dz_target))
            sub_z = z[interior]
            sub_dz = dz_target[interior]
            idx_max = int(np.argmax(sub_dz))
            if float(sub_dz[idx_max]) > 1.5 * max(dz0, dz1):
                extra_pts.add(float(sub_z[idx_max]))
    pts = sorted(extra_pts)
    sections = []
    for i in range(len(pts) - 1):
        s0, s1 = pts[i], pts[i + 1]
        if s1 - s0 <= 1e-12:
            continue
        dz0 = float(np.interp(s0, z, dz_target))
        dz1 = float(np.interp(s1, z, dz_target))
        dz0 = max(dz0, 1e-6)
        dz1 = max(dz1, 1e-6)
        sections.append([round(s0, 6), round(s1, 6), round(dz0, 6), round(dz1, 6)])

    if not sections:
        return None

    # Ensure exact contiguity after rounding
    sections[0][0] = z_min
    sections[-1][1] = z_max
    for i in range(1, len(sections)):
        sections[i][0] = sections[i - 1][1]

    # Drop any degenerate zero-length sections created by rounding
    sections = [s for s in sections if s[1] > s[0]]
    if not sections:
        return None
    for i in range(1, len(sections)):
        sections[i][0] = sections[i - 1][1]

    # Estimate resulting cell count via make_grid_from_sections when possible
    try:
        _, z_new = make_grid_from_sections(sections, verbose=False)
        n_recommended = int(len(z_new))
    except Exception:
        n_recommended = int(
            round(sum(2.0 * (s[1] - s[0]) / (s[2] + s[3]) for s in sections))
        )

    savings_fraction = (n_current - n_recommended) / n_current
    if not force and savings_fraction <= min_savings_fraction:
        return None

    if verbose:
        lines = [
            "\n[TIP: Grid Coarsening Opportunity]",
            f"  Current grid: {n_current} cells -> Recommended: {n_recommended} cells "
            f"({savings_fraction * 100:.1f}% fewer cells)",
        ]
        lines.extend(format_grid_setup_lines(sections, indent="  "))
        print("\n".join(lines))

    return {
        "grid_setup": sections,
        "n_current": n_current,
        "n_recommended": n_recommended,
        "savings_fraction": savings_fraction,
    }


def _format_length_with_unit(val: Any) -> str:
    """Format a length in meters as a quoted human-readable unit string (mm/cm/m)."""
    if isinstance(val, str):
        return f'"{val}"'
    v = float(val)
    if v == 0.0:
        return '"0 cm"'
    av = abs(v)
    if av >= 1.0:
        return f'"{v:.4g} m"'
    if av >= 0.01:
        return f'"{v * 100.0:.4g} cm"'
    return f'"{v * 1000.0:.4g} mm"'


def format_grid_setup_lines(sections: list, indent: str = "  ") -> list[str]:
    """Return pasteable ``grid_setup=[...],`` lines with human-readable units."""
    lines = [f"{indent}grid_setup=["]
    for s in sections:
        formatted = ", ".join(_format_length_with_unit(v) for v in s)
        lines.append(f"{indent}    [{formatted}],")
    lines.append(f"{indent}],")
    return lines


def save_data_async(
    mp,
    c,
    k,
    species_list,
    z,
    D_mol,
    diagenetic_reactions,
    equilibrium_reactions,
    current_dt,
    title=None,
) -> None:
    """Schedule a background write of model results to CSV and return immediately."""
    # 1. Capture current rates in the main thread (FiPy objects aren't thread-safe)
    c_numpy = data_container(
        {s: ArrayProxy(val.value if hasattr(val, "value") else val) for s, val in c.items()}
    )
    mp_numpy = data_container(mp)
    phi_val = mp.phi.value if hasattr(mp.phi, "value") else mp.phi
    mp_numpy.phi = ArrayProxy(phi_val)
    f_final, RATES = diagenetic_reactions(mp_numpy, c_numpy, k, data_container())
    f_final, RATES = equilibrium_reactions(mp, c, k, f_final, RATES, current_dt)

    # 2. Snapshot values (numpy arrays) to avoid race conditions during solver update
    def snap(obj):
        if hasattr(obj, "value"):
            return obj.value.copy()
        if hasattr(obj, "copy"):
            return obj.copy()
        return obj

    c_snap = data_container({s: snap(getattr(c, s)) for s in species_list})
    f_snap = data_container({
        key: (None, None, snap(getattr(f_final, key)[2])) for key in f_final
    })
    D_mol_snap = data_container({key: snap(val) for key, val in D_mol.items()})

    # Copy metadata
    mp_snap = data_container(mp)
    k_snap = data_container(k)
    z_snap = z.copy()

    # 3. Submit to background worker
    _get_executor().submit(
        _save_data_to_disk,
        mp_snap,
        c_snap,
        k_snap,
        species_list,
        z_snap,
        D_mol_snap,
        f_snap,
    )


_ureg = None


def get_time_units(t):
    """Adjust time units between second to ky."""
    global _ureg
    if _ureg is None:
        import pint

        _ureg = pint.UnitRegistry()
    Q_ = _ureg.Quantity

    seconds = 60
    minutes = seconds * 60
    hours = minutes * 60
    days = hours * 24
    weeks = days * 7
    months = weeks * 4.5
    years = months * 12
    kyears = years * 1000
    Myears = kyears * 1000  # noqa: F841

    if t < seconds:
        t = Q_(f"{t} seconds")
    elif t < minutes:
        t = Q_(f"{t} seconds").to("minutes")
    elif t < hours:
        t = Q_(f"{t} seconds").to("hours")
    elif t < days:
        t = Q_(f"{t} seconds").to("days")
    elif t < weeks:
        t = Q_(f"{t} seconds").to("week")
    elif t < months:
        t = Q_(f"{t} seconds").to("month")
    elif t < years:
        t = Q_(f"{t} seconds").to("year")
    elif t < kyears:
        t = Q_(f"{t} seconds").to("kyear")
    else:
        t = Q_(f"{t} seconds").to("kyear")

    return t


def _to_meters(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val)
        except ValueError:
            import pint

            ureg = pint.UnitRegistry()
            try:
                q = ureg(val)
                return float(q.to("meter").magnitude)
            except Exception as exc:
                from mantis.errors import UnitParseError

                raise UnitParseError(
                    f"Invalid length unit in '{val}' (expected length unit, e.g. 'mm', 'cm', 'm'): {exc}",
                    context="grid length",
                ) from exc
    if hasattr(val, "to"):
        try:
            return float(val.to("meter").magnitude)
        except Exception as exc:
            from mantis.errors import UnitParseError

            raise UnitParseError(
                f"Invalid length unit in '{val}' (expected length unit, e.g. 'mm', 'cm', 'm'): {exc}",
                context="grid length",
            ) from exc
    return float(val)


def _geometric_progression_section(z0: float, z1: float, dz0: float, dz1: float) -> np.ndarray:
    L = z1 - z0
    if np.isclose(dz0, dz1, rtol=1e-5):
        n = max(1, int(np.round(L / dz0)))
        return np.full(n, L / n, dtype=np.float64)

    from scipy.optimize import root_scalar

    def f(n):
        if n <= 1:
            return -L
        r = (dz1 / dz0) ** (1.0 / (n - 1))
        if np.isclose(r, 1.0):
            return dz0 * n - L
        return dz0 * (r**n - 1.0) / (r - 1.0) - L

    n_min = 2
    n_max = max(10, int(np.ceil(L / min(dz0, dz1) * 2)))
    val_min = f(n_min)
    val_max = f(n_max)

    if val_min * val_max > 0:
        n = max(2, int(np.round(2 * L / (dz0 + dz1))))
    else:
        sol = root_scalar(f, bracket=[n_min, n_max], method="brentq")
        n = max(2, int(np.round(sol.root)))

    def f_r(r):
        if np.isclose(r, 1.0):
            return dz0 * n - L
        return dz0 * (r**n - 1.0) / (r - 1.0) - L

    try:
        bracket_r = [1.0000001, 10.0] if dz1 > dz0 else [0.01, 0.9999999]
        r_sol = root_scalar(f_r, bracket=bracket_r, method="brentq").root
        dx = dz0 * (r_sol ** np.arange(n))
        dx = dx * (L / np.sum(dx))
    except Exception:
        dx = np.geomspace(dz0, dz1, n)
        dx = dx * (L / np.sum(dx))
    return np.asarray(dx, dtype=np.float64)


def make_grid_from_sections(
    sections: Sequence[Any] | np.ndarray,
    smoothing: str = "geometric",
    smooth_discontinuities: bool = True,
    verbose: bool = True,
) -> tuple[Mesh1D, np.ndarray]:
    """Construct a 1D non-uniform mesh from one or more contiguous sections.

    Parameters
    ----------
    sections : list, tuple, or numpy.ndarray
        List of sections, where each section is ``[start, stop, initial_dz, final_dz]``.
    smoothing : str, default='geometric'
        'geometric' for geometric progression per section, or 'spline' for monotonic PCHIP.
    smooth_discontinuities : bool, default=True
        Automatically blends across boundaries where final_dz != initial_dz.
    verbose : bool, default=True
        Whether to print grid summary.

    Returns
    -------
    tuple of (Mesh1D, numpy.ndarray)
        (mesh, z_centers)
    """
    if not isinstance(sections, (list, tuple, np.ndarray)) or len(sections) == 0:
        raise ValueError(
            "sections must be a non-empty list, tuple, or array of [start, stop, initial_dz, final_dz]."
        )

    cleaned: list[list[float]] = []
    for i, sec in enumerate(sections):
        if not isinstance(sec, (list, tuple, np.ndarray)) or len(sec) != 4:
            raise ValueError(
                f"Section {i} must have exactly 4 elements: [start, stop, initial_dz, final_dz], got {sec}."
            )
        z0 = _to_meters(sec[0])
        z1 = _to_meters(sec[1])
        dz0 = _to_meters(sec[2])
        dz1 = _to_meters(sec[3])
        if z1 <= z0:
            raise ValueError(
                f"Section {i}: stop ({z1} m) must be strictly greater than start ({z0} m)."
            )
        if dz0 <= 0 or dz1 <= 0:
            raise ValueError(
                f"Section {i}: cell spacings must be positive (initial_dz={dz0}, final_dz={dz1})."
            )
        if i > 0:
            prev_z1 = cleaned[-1][1]
            if not np.isclose(z0, prev_z1, atol=1e-12, rtol=1e-8):
                raise ValueError(
                    f"Section {i} start ({z0} m) does not match previous section stop ({prev_z1} m). "
                    "Sections must be contiguous."
                )
            z0 = prev_z1
        cleaned.append([z0, z1, dz0, dz1])

    if len(cleaned) == 1 and np.isclose(cleaned[0][2], cleaned[0][3], rtol=1e-5):
        L = cleaned[0][1] - cleaned[0][0]
        dz = cleaned[0][2]
        n = max(1, int(np.round(L / dz)))
        actual_dz = L / n
        dx = np.full(n, actual_dz, dtype=np.float64)
        if verbose:
            print(f"Grid generated with {n} points.")
        mesh = Mesh1D(dx=dx)
        return mesh, mesh.cellCenters[0]

    if smoothing == "spline":
        from scipy.integrate import cumulative_trapezoid
        from scipy.interpolate import PchipInterpolator

        knots_z = []
        knots_log_dz = []
        for i, (z0, z1, dz0, dz1) in enumerate(cleaned):
            if i == 0:
                knots_z.append(z0)
                knots_log_dz.append(np.log(dz0))
            else:
                prev_dz1 = cleaned[i - 1][3]
                if not np.isclose(prev_dz1, dz0, rtol=1e-3) and smooth_discontinuities:
                    delta = min(
                        (cleaned[i - 1][1] - cleaned[i - 1][0]) * 0.25,
                        (z1 - z0) * 0.25,
                        max(prev_dz1, dz0) * 4.0,
                    )
                    if delta > 1e-7:
                        z_left = z0 - delta
                        z_right = z0 + delta
                        if len(knots_z) > 0 and z_left > knots_z[-1] + 1e-7:
                            knots_z.append(z_left)
                            knots_log_dz.append(np.log(prev_dz1))
                        knots_z.append(z0)
                        knots_log_dz.append(0.5 * (np.log(prev_dz1) + np.log(dz0)))
                        knots_z.append(z_right)
                        knots_log_dz.append(np.log(dz0))
                    else:
                        knots_z.append(z0)
                        knots_log_dz.append(0.5 * (np.log(prev_dz1) + np.log(dz0)))
                else:
                    knots_z.append(z0)
                    knots_log_dz.append(np.log(dz0))
            if i == len(cleaned) - 1 or not np.isclose(dz0, dz1, rtol=1e-4):
                knots_z.append(z1)
                knots_log_dz.append(np.log(dz1))

        knots_z_arr = np.array(knots_z, dtype=np.float64)
        knots_log_dz_arr = np.array(knots_log_dz, dtype=np.float64)
        uidx = np.concatenate(([True], np.diff(knots_z_arr) > 1e-10))
        knots_z_arr = knots_z_arr[uidx]
        knots_log_dz_arr = knots_log_dz_arr[uidx]

        if len(knots_z_arr) == 1:
            def log_interp(z: np.ndarray) -> np.ndarray:
                return np.full_like(z, knots_log_dz_arr[0])
        elif len(knots_z_arr) == 2:
            def log_interp(z: np.ndarray) -> np.ndarray:
                return knots_log_dz_arr[0] + (z - knots_z_arr[0]) / (
                    knots_z_arr[1] - knots_z_arr[0]
                ) * (knots_log_dz_arr[1] - knots_log_dz_arr[0])
        else:
            pchip = PchipInterpolator(knots_z_arr, knots_log_dz_arr)

            def log_interp(z: np.ndarray) -> np.ndarray:
                return pchip(z)

        all_faces = [cleaned[0][0]]
        for z0, z1, dz0, dz1 in cleaned:
            L_sec = z1 - z0
            min_dz = min(dz0, dz1)
            n_samples = max(200, min(20000, int(np.ceil(L_sec / min_dz * 2))))
            z_eval = np.linspace(z0, z1, n_samples)
            dz_eval = np.exp(log_interp(z_eval))
            rho = 1.0 / dz_eval
            xi = np.concatenate(([0.0], cumulative_trapezoid(rho, z_eval)))
            n_cells = max(1, int(np.round(xi[-1])))
            if n_cells == 1:
                all_faces.append(z1)
            else:
                xi_norm = xi / xi[-1] * n_cells
                sec_faces = np.interp(np.arange(1, n_cells + 1), xi_norm, z_eval)
                sec_faces[-1] = z1
                all_faces.extend(sec_faces.tolist())
        faces = np.array(all_faces, dtype=np.float64)
        dx = np.diff(faces)
    else:
        # Exact geometric progression per section with boundary smoothing
        secs_to_generate: list[list[float]] = []
        for i, (z0, z1, dz0, dz1) in enumerate(cleaned):
            if i > 0 and smooth_discontinuities:
                prev_z0, prev_z1, prev_dz0, prev_dz1 = secs_to_generate[-1]
                if not np.isclose(prev_dz1, dz0, rtol=1e-3):
                    delta = min(
                        (prev_z1 - prev_z0) * 0.25,
                        (z1 - z0) * 0.25,
                        max(prev_dz1, dz0) * 4.0,
                    )
                    if delta > 1e-7:
                        secs_to_generate[-1][1] = z0 - delta
                        secs_to_generate.append([z0 - delta, z0 + delta, prev_dz1, dz0])
                        z0 = z0 + delta
            secs_to_generate.append([z0, z1, dz0, dz1])

        all_dx = []
        for sec in secs_to_generate:
            dx_sec = _geometric_progression_section(*sec)
            all_dx.extend(dx_sec.tolist())
        dx = np.asarray(all_dx, dtype=np.float64)

    N = len(dx)
    if verbose:
        print(f"Grid generated with {N} points.")

    mesh = Mesh1D(dx=dx)
    z_centers = mesh.cellCenters[0]
    return mesh, z_centers


def make_grid2(
    L: float,
    initial_spacing: float,
    reaction_zone_spacing: float,
    max_spacing: float,
    reaction_zone: tuple,
    r=1.05,
):
    """Build a variable distance mesh.

    The mesh transitions (refines or expands) from ``initial_spacing`` to
    ``reaction_zone_spacing``, uses uniform spacing across ``reaction_zone``,
    and then coarsens up to ``max_spacing`` below the reaction zone.

    Parameters
    ----------
    L : float
        Total length of the domain (max depth).
    initial_spacing : float
        The size of the first cell (at z=0).
    reaction_zone_spacing : float
        Cell spacing within the target reaction zone.
    max_spacing : float
        Maximum cell size allowed.
    reaction_zone : tuple
        Reaction zone depth interval (e.g. `(0.5, 1.0)`).
    r : float, default=1.05
        Geometric growth rate.

    Returns
    -------
    tuple of (Mesh1D, numpy.ndarray)
        (mesh, z_centers)
    """
    rz_start, rz_end = reaction_zone
    dx_list = []
    current_z: float = 0.0

    # 1. Refinement / expansion phase: from surface to reaction zone
    current_dx = initial_spacing
    if initial_spacing < reaction_zone_spacing:
        while current_z + current_dx < rz_start:
            dx_list.append(current_dx)
            current_z += current_dx
            current_dx = min(current_dx * r, reaction_zone_spacing)
    else:
        while current_z + current_dx < rz_start:
            dx_list.append(current_dx)
            current_z += current_dx
            current_dx = max(current_dx / r, reaction_zone_spacing)

    if current_z < rz_start:
        dx_list.append(rz_start - current_z)
        current_z = rz_start

    # 2. Reaction zone phase: uniform fine spacing
    n_rz = int(np.ceil((rz_end - rz_start) / reaction_zone_spacing))
    actual_rz_dx = (rz_end - rz_start) / n_rz
    dx_list.extend([actual_rz_dx] * n_rz)
    current_z = rz_end

    # 3. Coarsening phase: from reaction zone to L
    current_dx = actual_rz_dx * r
    while current_z + current_dx < L and current_dx < max_spacing:
        dx_list.append(current_dx)
        current_z += current_dx
        current_dx *= r

    # 4. Uniform Section
    if current_z < L:
        remaining_L = L - current_z
        n_uniform = int(np.ceil(remaining_L / max_spacing))
        if n_uniform > 0:
            actual_uniform_dx = remaining_L / n_uniform
            dx_list.extend([actual_uniform_dx] * n_uniform)

    dx_array = np.array(dx_list)
    N = len(dx_array)
    print(f"Grid generated with {N} points.")

    mesh = Mesh1D(dx=dx_array)
    z_centers = mesh.cellCenters[0]

    return mesh, z_centers


def get_total_delta(
    c: Any,
    mp: Any,
    species: str | Sequence[str] | int | np.integer | None = "SO4, H2S_tot, FeS",
    isotope_standard: str | float | None = None,
    index: int | None = -1,
    isotope_standart: str | float | None = None,
    **kwargs: Any,
) -> float | np.ndarray:
    """Calculate the total isotope delta (e.g. for buried species at boundary or whole column).

    Dynamically sums total element concentration and light isotope companion concentration
    across all specified species, scaled by phase (porosity phi for dissolved/liquid species,
    and solid fraction 1-phi for particulate/solid species).

    Stoichiometry:
    For species such as FeS2 containing multiple atoms of the element (e.g. stoichiometry=2.0),
    the total element mass is scaled by the stoichiometry factor, while its light isotope companion
    (e.g. FeS2_32) is counted per single atom (stoichiometry 1.0) because isotope companion
    variables track individual light isotope atoms.

    Parameters
    ----------
    c : Any
        Concentration container (data_container, object with attributes, or dict)
        containing concentration variables (e.g. CellVariable, ArrayProxy, numpy array).
    mp : Any
        Model parameters object containing phi, species definitions, and isotope standards.
    species : str, Sequence[str], int, or None, optional
        Comma-separated string or sequence of species names to include in the summation
        (e.g., ``"SO4, H2S_tot, FeS"`` or ``["SO4", "H2S_tot", "FeS"]``). Defaults to
        ``"SO4, H2S_tot, FeS"``. Passing an integer treats it as ``index`` for backward
        compatibility and resets ``species`` to the default list.
    isotope_standard : str, float, or None, optional
        Isotope standard identifier (e.g., ``"S"``, ``"VCDT"``) to look up in
        ``mp.isotope_standards`` / ``mp``, or direct numeric reference ratio
        (e.g., ``0.044162589``). If ``None``, defaults to ``"S"``.
    index : int or None, optional
        Spatial grid index at which to compute the total delta (default is -1 for burial
        at the lower boundary). If None, calculates across the entire spatial profile.
    isotope_standart : str or float, optional
        Alias for isotope_standard (supported for user convenience).
    **kwargs : Any
        Additional keyword arguments for backward compatibility.

    Returns
    -------
    float or np.ndarray
        Calculated total delta value in mUr.

    Raises
    ------
    ValueError
        If the isotope standard cannot be found, the species list is empty,
        duplicate species are provided, or zero species are processed.
    TypeError
        If ``species`` has an unsupported type.
    KeyError
        If an explicitly specified (non-default) species is missing from ``c``,
        does not contain the standard's element in its formula, has mismatched
        isotopes, or lacks its isotope companion in ``c``.

    """
    # Backward compatibility: if an int or index-like object was passed as 3rd positional argument
    if isinstance(species, (int, np.integer)) and not isinstance(species, bool):
        index = int(species)
        species = "SO4, H2S_tot, FeS"

    # Resolve isotope reference ratio argument
    std_arg = isotope_standart if isotope_standart is not None else isotope_standard
    if std_arg is None:
        std_arg = kwargs.get("isotope_standard", kwargs.get("isotope_standart", "S"))

    std_ratio = None
    std_elem: str | None = None
    iso_stds: dict[str, Any] = {}
    if isinstance(std_arg, (int, float, np.floating, np.integer)):
        std_ratio = float(std_arg)
    elif isinstance(std_arg, str):
        try:
            std_ratio = float(std_arg)
        except ValueError:
            std_ratio = None

        if std_ratio is None:
            raw_iso_stds = getattr(mp, "isotope_standards", {})
            if isinstance(raw_iso_stds, dict):
                iso_stds = raw_iso_stds
            if iso_stds:
                if std_arg in iso_stds:
                    entry = iso_stds[std_arg]
                    if isinstance(entry, dict) and "ratio" in entry:
                        std_ratio = float(entry["ratio"])
                        if isinstance(entry.get("element"), str):
                            std_elem = entry["element"]
                    elif isinstance(entry, (int, float, np.floating, np.integer)):
                        std_ratio = float(entry)
                else:
                    for k_std, entry in iso_stds.items():
                        if str(k_std).lower() == std_arg.lower() or (isinstance(entry, dict) and entry.get("element") == std_arg):
                            if isinstance(entry, dict) and "ratio" in entry:
                                std_ratio = float(entry["ratio"])
                                if isinstance(entry.get("element"), str):
                                    std_elem = entry["element"]
                            elif isinstance(entry, (int, float, np.floating, np.integer)):
                                std_ratio = float(entry)
                            break

            if std_ratio is None:
                if hasattr(mp, std_arg):
                    std_ratio = float(getattr(mp, std_arg))
                elif std_arg.upper() in ("S", "VCDT") and hasattr(mp, "VCDT"):
                    std_ratio = float(mp.VCDT)
                    std_elem = "S"
        if std_elem is None and std_arg.upper() in ("S", "VCDT"):
            std_elem = "S"

    if std_ratio is None:
        raise ValueError(
            f"[MANTIS ERROR] Isotope standard ratio for '{std_arg}' is not defined in mp.isotope_standards or mp."
        )

    # Parse species list
    is_default_species = species is None or species == "SO4, H2S_tot, FeS"
    if species is None:
        species_list = ["SO4", "H2S_tot", "FeS"]
    elif isinstance(species, str):
        species_list = [s.strip() for s in species.replace(",", " ").split() if s.strip()]
    elif isinstance(species, (list, tuple, set)):
        species_list = [str(s).strip() for s in species if str(s).strip()]
    else:
        raise TypeError(
            f"[MANTIS ERROR] Expected species to be a string or sequence of strings, got {type(species).__name__}"
        )

    if not species_list:
        raise ValueError(
            "[MANTIS ERROR] Empty species list provided to get_total_delta."
        )

    # Reject duplicate species so a pool is never silently double-counted
    seen_species: set[str] = set()
    duplicate_species: list[str] = []
    for sp in species_list:
        if sp in seen_species and sp not in duplicate_species:
            duplicate_species.append(sp)
        seen_species.add(sp)
    if duplicate_species:
        raise ValueError(
            f"[MANTIS ERROR] Duplicate species in species list: {duplicate_species}."
        )

    phi_val = getattr(mp.phi, "value", mp.phi)
    if index is not None and hasattr(phi_val, "__getitem__"):
        try:
            phi = float(phi_val[index])
        except (IndexError, TypeError):
            phi = float(phi_val)
    else:
        phi = phi_val
    f_s = 1.0 - phi

    def _get_c_val(container: Any, key: str) -> Any:
        if hasattr(container, key):
            val = getattr(container, key)
        elif isinstance(container, dict) and key in container:
            val = container[key]
        elif hasattr(container, f"c_{key}"):
            val = getattr(container, f"c_{key}")
        elif isinstance(container, dict) and f"c_{key}" in container:
            val = container[f"c_{key}"]
        else:
            return None
        if hasattr(val, "value"):
            val = val.value
        return val

    def _extract_at_index(val: Any, idx: int | None) -> Any:
        if val is None:
            return None
        if idx is not None and hasattr(val, "__getitem__"):
            try:
                return val[idx]
            except (IndexError, TypeError):
                return val
        return val

    species_defs = getattr(mp, "species_defs", None) or getattr(mp, "species", None)
    if not isinstance(species_defs, dict):
        species_defs = {}

    from mantis.chemistry import get_element_stoichiometry, parse_formula

    def _list_available_species(container: Any) -> list[str]:
        if isinstance(container, dict):
            raw_keys = list(container.keys())
        elif hasattr(container, "__dict__"):
            raw_keys = list(vars(container).keys())
        else:
            raw_keys = []
        return sorted(str(k) for k in raw_keys if not str(k).startswith("_"))

    _elem_suffix_map: dict[str, list[str]] = {
        "S": ["_S32", "_32"],
        "C": ["_C12", "_12"],
        "O": ["_O18", "_18"],
        "N": ["_N14", "_14"],
    }

    s_tot = 0.0
    s_iso = 0.0
    processed_count = 0
    invalid_reasons: list[str] = []
    valid_entries: list[tuple[str, dict[str, Any], Any, str, Any]] = []

    for sp in species_list:
        meta = species_defs.get(sp, {})
        if not isinstance(meta, dict):
            meta = {}

        # 1. Base concentration
        val_base_raw = _get_c_val(c, sp)
        if val_base_raw is None:
            if is_default_species:
                continue
            invalid_reasons.append(f"Species '{sp}' not found in concentration object c")
            continue

        # 2. Check formula element consistency when std_elem is known
        raw_formula = meta.get("formula")
        if std_elem and isinstance(raw_formula, str) and raw_formula.strip():
            try:
                chem = parse_formula(raw_formula)
                if std_elem not in chem.elements:
                    if is_default_species:
                        continue
                    invalid_reasons.append(
                        f"Species '{sp}' (formula '{raw_formula}') does not contain element '{std_elem}'"
                    )
                    continue
            except Exception:
                pass

        # 3. Companion isotope concentration
        iso_name = None
        iso_mismatch_desc: str | None = None
        iso_dict = meta.get("isotopes")
        if isinstance(iso_dict, dict):
            for cand_iso, cand_ref in iso_dict.items():
                if cand_ref == std_arg or cand_iso == std_arg or (std_elem and cand_ref == std_elem):
                    iso_name = cand_iso
                    break
                entry = iso_stds.get(cand_ref, {})
                if isinstance(entry, dict) and (
                    entry.get("element") == std_arg
                    or (std_elem and entry.get("element") == std_elem)
                    or cand_ref == std_arg
                ):
                    iso_name = cand_iso
                    break
            if not iso_name:
                if len(iso_dict) == 1 and std_elem is None:
                    iso_name = next(iter(iso_dict.keys()))
                elif iso_dict:
                    iso_mismatch_desc = (
                        f"Species '{sp}' has isotopes {iso_dict}, none matching "
                        f"standard '{std_arg}'"
                        + (f" (element '{std_elem}')" if std_elem else "")
                    )

        if iso_mismatch_desc is not None:
            if is_default_species:
                continue
            invalid_reasons.append(iso_mismatch_desc)
            continue

        if not iso_name:
            iso_name = meta.get("isotope")
        if not iso_name:
            suffixes = _elem_suffix_map.get(std_elem, ["_S32", "_32", "_12", "_18"]) if std_elem else ["_S32", "_32", "_12", "_18"]
            candidates = [f"{sp}{suf}" for suf in suffixes]
            for cand in candidates:
                if _get_c_val(c, cand) is not None:
                    iso_name = cand
                    break
            if not iso_name:
                iso_name = candidates[0]

        val_iso_raw = _get_c_val(c, iso_name)
        if val_iso_raw is None:
            if is_default_species:
                continue
            invalid_reasons.append(
                f"Isotope companion '{iso_name}' for species '{sp}' not found in concentration object c"
            )
            continue

        valid_entries.append((sp, meta, val_base_raw, iso_name, val_iso_raw))

    if invalid_reasons:
        avail = _list_available_species(c)
        avail_msg = f" Available species in c: {avail}." if avail else ""
        details = "; ".join(invalid_reasons)
        raise KeyError(f"[MANTIS ERROR] Invalid species for get_total_delta: {details}.{avail_msg}")

    for sp, meta, val_base_raw, _iso_name, val_iso_raw in valid_entries:
        c_base = _extract_at_index(val_base_raw, index)
        c_iso = _extract_at_index(val_iso_raw, index)

        # 4. Phase weighting (liquid scaled by phi, solid by 1-phi)
        phase = str(meta.get("phase", "")).lower()
        if phase in ("solid", "particulate"):
            is_solid = True
        elif phase in ("liquid", "dissolved"):
            is_solid = False
        elif meta.get("solid") is not None:
            is_solid = bool(meta.get("solid"))
        else:
            is_solid = is_solid_species(sp, mp)

        weight = f_s if is_solid else phi

        # 5. Stoichiometry:
        # Resolve element atom count from explicit stoichiometry or parsed chemical formula.
        # Companion isotopes are tracked per single atom, so they receive 1 * [c_iso].
        stoich = get_element_stoichiometry(meta, std_elem)
        if stoich == 1.0 and "stoichiometry" not in meta and "formula" not in meta and std_elem:
            stoich = get_element_stoichiometry({"formula": sp}, std_elem)

        s_tot = s_tot + weight * stoich * c_base
        s_iso = s_iso + weight * 1.0 * c_iso
        processed_count += 1

    if processed_count == 0:
        raise ValueError(
            f"[MANTIS ERROR] None of the specified species ({species_list}) could be found in concentration object c."
        )

    delta = get_delta(s_tot, s_iso, std_ratio)
    if hasattr(delta, "shape") and delta.shape == () or isinstance(delta, (float, int, np.floating, np.integer)):
        return float(delta)
    return delta


# =============================================================================
# HELPER FUNCTIONS (Matrix Math Abstraction)
# =============================================================================
def add_implicit_sink(
    LHS,
    RATES,
    species,
    coeff,
    rate,
    mp,
    has_solid: bool,
    c=None,
    reaction=None,
):
    """Add an implicit consumption term to the LHS matrix."""
    phi = mp.phi
    fac = (1.0 - phi) if has_solid else phi

    bulk_rate = rate * fac
    LHS[species] = LHS[species] - coeff * fac
    RATES[species] -= bulk_rate
    if reaction is not None and not getattr(mp, "in_solver", False):
        key = f"r_{reaction}_{species}"
        if key not in RATES:
            RATES[key] = np.zeros_like(bulk_rate)
        RATES[key] -= bulk_rate


def add_explicit_source(
    RHS,
    RATES,
    species,
    rate,
    mp,
    has_solid: bool,
    update_rates=True,
    c=None,
    reaction=None,
):
    """Add a production term to the RHS vector."""
    phi = mp.phi
    fac = (1.0 - phi) if has_solid else phi

    scaled_rate = rate * fac
    RHS[species] = RHS[species] + scaled_rate
    if update_rates:
        RATES[species] += getattr(scaled_rate, "value", scaled_rate)
    if reaction is not None and not getattr(mp, "in_solver", False):
        key = f"r_{reaction}_{species}"
        if key not in RATES:
            RATES[key] = np.zeros_like(scaled_rate)
        RATES[key] += getattr(scaled_rate, "value", scaled_rate)


def add_monod_sink(
    LHS,
    RHS,
    RATES,
    species: str,
    conc: Any,
    K_m: Any,
    R_max: Any,
    mp: Any,
    has_solid: bool,
    scheme: str | None = "hybrid",
    c: Any = None,
    reaction: str | None = None,
    multiplier: float = 1.0,
):
    """Add a Monod consumption term: R = multiplier * R_max * C / (C + K_m).

    Supports three linearization schemes:
    * 'picard': Secant Picard linearization (unconditional positivity, matches legacy).
    * 'newton': Tangent Newton-Raphson linearization (quadratic convergence).
    * 'hybrid': Safeguarded Newton: Newton for C > K_m (zero-order regime), smoothly reverting to Picard for C <= K_m.
    """
    phi = mp.phi
    fac = (1.0 - phi) if has_solid else phi

    # Extract concentration values if CellVariable or ArrayProxy
    C_val = getattr(conc, "value", conc)
    C_val = np.maximum(C_val, 1e-30)

    # Scale R_max by stoichiometric multiplier if provided
    R_max_eff = R_max * multiplier if multiplier != 1.0 else R_max

    denom = C_val + K_m
    monod_frac = C_val / denom
    physical_rate = R_max_eff * monod_frac
    bulk_rate = physical_rate * fac

    scheme_lower = scheme.lower() if isinstance(scheme, str) else "hybrid"

    if scheme_lower == "picard":
        coeff = R_max_eff / denom
        LHS[species] = LHS[species] - coeff * fac
        RATES[species] -= bulk_rate
    elif scheme_lower == "newton":
        J = R_max_eff * (K_m / (denom * denom))
        R_rem = -R_max_eff * (monod_frac * monod_frac)
        scaled_rem = R_rem * fac

        LHS[species] = LHS[species] - J * fac
        RHS[species] = RHS[species] + scaled_rem
        RATES[species] -= bulk_rate
    elif scheme_lower == "hybrid":
        # Newton where C > K_m, Picard where C <= K_m
        is_newton = np.where(C_val > K_m, 1.0, 0.0)
        is_picard = 1.0 - is_newton

        J = R_max_eff * (K_m / (denom * denom))
        R_rem = -R_max_eff * (monod_frac * monod_frac)
        coeff_picard = R_max_eff / denom

        coeff_eff = is_newton * J + is_picard * coeff_picard
        rem_eff = is_newton * R_rem * fac

        LHS[species] = LHS[species] - coeff_eff * fac
        RHS[species] = RHS[species] + rem_eff
        RATES[species] -= bulk_rate
    else:
        raise ValueError(
            f"Unknown Monod scheme '{scheme}'. Choose from 'picard', 'newton', or 'hybrid'."
        )

    if reaction is not None:
        key = f"r_{reaction}_{species}"
        if key not in RATES:
            RATES[key] = np.zeros_like(bulk_rate)
        RATES[key] -= bulk_rate


def smooth_ramp(x, eps=0.02):
    """Evaluate C1 continuous smooth ramp function.

    Approximates ``max(x, 0)`` with continuous value and continuous first derivative:
    ``S_eps(x) = 0 for x <= -eps; (x + eps)^2 / (4 * eps) for -eps < x < eps; x for x >= eps``.
    Eliminates discontinuous operator jumps across phase change boundaries (e.g. Omega = 1).
    """
    quad = (x + eps) * (x + eps) / (4.0 * eps)
    return np.where(x <= -eps, 0.0, np.where(x >= eps, x, quad))


def add_implicit_coupling_new(
    CROSS,
    RATES,
    LHS,
    target_species,
    source_species,
    coeff,
    rate,
    mp,
    has_solid: bool,
    c=None,
    add_lhs_sink=True,
    stoich_ratio=1.0,
    reaction=None,
):
    """Add a coupled implicit source term with optional stoichiometry."""
    phi = mp.phi
    fac = (1.0 - phi) if has_solid else phi

    cross_coeff = coeff * stoich_ratio * fac
    CROSS[target_species].append((source_species, cross_coeff))

    bulk_rate = rate * fac
    if add_lhs_sink:
        LHS[source_species] = LHS[source_species] - coeff * fac
        RATES[source_species] -= bulk_rate
        if reaction is not None and not getattr(mp, "in_solver", False):
            key_src = f"r_{reaction}_{source_species}"
            if key_src not in RATES:
                RATES[key_src] = np.zeros_like(bulk_rate)
            RATES[key_src] -= bulk_rate

    scaled_target_rate = bulk_rate * stoich_ratio
    RATES[target_species] += scaled_target_rate
    if reaction is not None and not getattr(mp, "in_solver", False):
        key_tgt = f"r_{reaction}_{target_species}"
        if key_tgt not in RATES:
            RATES[key_tgt] = np.zeros_like(scaled_target_rate)
        RATES[key_tgt] += scaled_target_rate


def _get_base_species(name: str) -> str:
    if not name:
        return ""
    return name.split("_")[0].upper()


def add_coupled_reaction(
    CROSS,
    LHS,
    RATES,
    mp,
    master_species,
    reactants,
    products,
    coeff_master,
    rate_master,
    has_solid: bool,
    reaction_name: str,
    ref_species: str | None = None,
    stoich_ref: float | None = None,
):
    """Couple multiple reactants and products to a single master reactant."""
    phi = mp.phi
    fac = (1.0 - phi) if has_solid else phi

    # 1. Parse master_species and master_stoich
    if isinstance(master_species, dict):
        # Expecting a single-key dictionary like {"Fe3": 4}
        master_species_name = list(master_species.keys())[0]
        master_stoich = float(list(master_species.values())[0])
    else:
        master_species_name = str(master_species)
        master_stoich = 1.0

    # 2. Automatically compute scaling factor based on ref_species stoichiometry in the unnormalized reaction
    scaling_factor = 1.0
    if ref_species:
        if stoich_ref is not None:
            scaling_factor = master_stoich / float(stoich_ref)
        else:
            ref_base = _get_base_species(ref_species)
            master_base = _get_base_species(master_species_name)

            if ref_base == master_base:
                stoich_ref_local = master_stoich
            else:
                # Check reactants
                for spec, stoich in reactants.items():
                    if _get_base_species(spec) == ref_base:
                        stoich_ref_local = float(stoich)
                        break
                else:
                    # Check products
                    for spec, stoich in products.items():
                        if _get_base_species(spec) == ref_base:
                            stoich_ref_local = float(stoich)
                            break
                    else:
                        stoich_ref_local = 1.0

            scaling_factor = master_stoich / stoich_ref_local

    coeff_master_scaled = coeff_master * scaling_factor
    rate_master_scaled = rate_master * scaling_factor

    # 3. Normalize reactants and products to 1 unit of master species for matrix coupling
    reactants_norm = {k: v / master_stoich for k, v in reactants.items()}
    products_norm = {k: v / master_stoich for k, v in products.items()}

    # 4. Apply self-implicit sink to the master reactant
    LHS[master_species_name] = LHS[master_species_name] - coeff_master_scaled * fac
    bulk_rate_master = rate_master_scaled * fac
    if master_species_name in RATES:
        RATES[master_species_name] -= bulk_rate_master

    if not getattr(mp, "in_solver", False):
        key_master = f"r_{reaction_name}_{master_species_name}"
        if key_master not in RATES:
            RATES[key_master] = np.zeros_like(bulk_rate_master)
        RATES[key_master] -= bulk_rate_master

    # Helper for cross-coupling other species
    def couple_species(species, stoich_norm, sign):
        if species not in CROSS:
            return

        cross_coeff = coeff_master_scaled * stoich_norm * fac
        CROSS[species].append((master_species_name, sign * cross_coeff))

        bulk_rate = bulk_rate_master * stoich_norm
        if species in RATES:
            RATES[species] += sign * bulk_rate

        if not getattr(mp, "in_solver", False):
            key = f"r_{reaction_name}_{species}"
            if key not in RATES:
                RATES[key] = np.zeros_like(bulk_rate)
            RATES[key] += sign * bulk_rate

    # 5. Couple other reactants (consumed -> sign = -1.0)
    for spec, stoich_norm in reactants_norm.items():
        if spec != master_species_name:
            couple_species(spec, stoich_norm, sign=-1.0)

    # 6. Couple products (produced -> sign = 1.0)
    for spec, stoich_norm in products_norm.items():
        couple_species(spec, stoich_norm, sign=1.0)


def calculate_fractionated_rate_coeff(
    coeff_total, c_total, c_iso, alpha, eps=1e-20, stoich: float = 1.0
):
    """Calculate the fractionated isotope rate coefficient for any light/bulk isotope pair.

    For multi-atom species (e.g. FeS2 with ``stoich=2.0`` S atoms per molecule),
    ``c_iso`` is tracked per atom of the element so the atomic light fraction is
    ``c_iso / (stoich * c_total)``.
    """
    c_tot_np = np.asarray(c_total)
    c_iso_np = np.asarray(c_iso)
    eff_stoich = float(stoich) if stoich and stoich > 0.0 else 1.0
    valid = c_tot_np > 1e-12
    alpha_eff = np.where(valid, alpha, 1.0)
    safe_tot = np.where(valid, c_tot_np * eff_stoich, 1.0)
    safe_iso = np.where(valid, c_iso_np, 1.0)
    ratio_iso = np.where(valid, safe_iso / safe_tot, 1.0)
    ratio_iso = np.clip(ratio_iso, 0.0, 1.0)
    denom_ratio = 1.0 + (alpha_eff - 1.0) * ratio_iso
    return coeff_total * alpha_eff / denom_ratio


calculate_fractionated_coeff_32 = calculate_fractionated_rate_coeff


def calculate_disproportionation_branch_coeffs(
    coeff_base: Any,
    c_total: Any,
    c_iso: Any,
    branch_shares: dict[str, float],
    branch_alphas: dict[str, Any],
    eps: float = 1e-30,
    stoich: float = 1.0,
    rtol: float = 5e-4,
    reaction_name: str = "",
) -> dict[str, np.ndarray]:
    """Calculate light-isotope rate coefficients for disproportionation product branches.

    Under disproportionation, the reactant pool is consumed unfractionated at
    ``coeff_base`` and partitioned across product branches with stoichiometric
    atomic shares ``branch_shares`` (summing to 1.0).

    Fractionation factors follow the standard MANTIS convention:
    ``alpha_j = k_light,j / k_heavy,j = R_reactant / R_product,j``
    (``alpha > 1`` depletes branch ``j`` in the heavy isotope; ``alpha < 1`` enriches it).

    If ``M - 1`` branches are specified, the remaining branch coefficient is
    computed as ``coeff_base - sum(other_branch_coeffs)`` for exact light-isotope
    flux conservation. If all ``M`` branches are specified, mass balance is
    checked against ``|sum(w_j / alpha_j) - 1| <= rtol`` before computing the
    final branch by exact complement to eliminate numerical drift.
    """
    rxn_label = f" in reaction '{reaction_name}'" if reaction_name else ""
    if len(branch_shares) < 2:
        raise ValueError(
            f"Disproportionation requires at least 2 product branches{rxn_label}, "
            f"got {len(branch_shares)}."
        )
    if not branch_alphas:
        raise ValueError(
            f"At least one branch fractionation factor must be specified{rxn_label}."
        )
    unknown_branches = [p for p in branch_alphas if p not in branch_shares]
    if unknown_branches:
        raise ValueError(
            f"Unknown disproportionation product branch(es) {unknown_branches}{rxn_label}; "
            f"expected a subset of {list(branch_shares.keys())}."
        )

    share_list = list(branch_shares.keys())
    unspecified = [p for p in share_list if p not in branch_alphas]
    if len(unspecified) > 1:
        raise ValueError(
            f"Disproportionation with {len(share_list)} product branches requires at least "
            f"{len(share_list) - 1} fractionation factor(s){rxn_label}; "
            f"missing branches: {unspecified}."
        )

    for p, alpha_val in branch_alphas.items():
        alpha_arr = np.asarray(alpha_val, dtype=float)
        if np.any(alpha_arr <= 0.0):
            raise ValueError(
                f"Fractionation factor for branch '{p}' must be positive{rxn_label}, "
                f"got {alpha_val!r}."
            )

    if len(unspecified) == 0:
        weighted_inv = sum(
            float(branch_shares[p]) / np.asarray(branch_alphas[p], dtype=float)
            for p in share_list
        )
        max_err = float(np.max(np.abs(weighted_inv - 1.0)))
        if max_err > rtol:
            alpha_summary = ", ".join(
                f"{p}: share={branch_shares[p]:.4g}, alpha={float(np.mean(branch_alphas[p])):.6f}"
                for p in share_list
            )
            raise ValueError(
                f"Disproportionation isotope mass imbalance{rxn_label}: "
                f"sum(w_j / alpha_j) deviates from 1.0 by {max_err * 1000.0:.3f} mUr "
                f"(tolerance {rtol * 1000.0:.3f} mUr). Branches: {alpha_summary}."
            )
        complement_branch = share_list[-1]
    else:
        complement_branch = unspecified[0]

    coeff_base_arr = np.asarray(coeff_base, dtype=float)
    coeffs: dict[str, np.ndarray] = {}
    sum_primary = np.zeros_like(coeff_base_arr, dtype=float)

    for p in share_list:
        if p == complement_branch:
            continue
        w_p = float(branch_shares[p])
        c_p = np.asarray(
            calculate_fractionated_rate_coeff(
                coeff_base_arr * w_p,
                c_total,
                c_iso,
                branch_alphas[p],
                eps=eps,
                stoich=stoich,
            ),
            dtype=float,
        )
        coeffs[p] = c_p
        sum_primary = sum_primary + c_p

    comp_coeff = coeff_base_arr - sum_primary
    if np.any(comp_coeff < -1e-12 * np.abs(coeff_base_arr) - 1e-30):
        raise ValueError(
            f"Unphysical disproportionation fractionation factor(s){rxn_label}: "
            f"complementary branch '{complement_branch}' rate coefficient would be negative."
        )
    coeffs[complement_branch] = np.maximum(comp_coeff, 0.0)
    return coeffs


def partition_equilibrium_isotope(
    c_iso, frac_target, frac_other, alpha_eq, eps=1e-30
):
    """Calculate isotope concentration in a partitioned species under equilibrium fractionation."""
    denom = frac_target + alpha_eq * frac_other + eps
    return c_iso * frac_target / denom


def partition_equilibrium_isotope_32(
    c_iso, frac_target, frac_other, alpha_eq, eps=1e-30
):
    """Backward-compatibility wrapper delegating to :func:`partition_equilibrium_isotope`."""
    return partition_equilibrium_isotope(c_iso, frac_target, frac_other, alpha_eq, eps=eps)


def apply_reservoir_isotope_exchange(
    LHS,
    RATES,
    mp,
    bulk_species: str,
    iso_species: str,
    c_bulk,
    c_iso,
    exchange_flux,
    f_eq_iso: float | np.ndarray,
    has_solid: bool = False,
    reaction_name: str = "isotope_exchange",
    eps: float = 1e-30,
):
    """Apply zero-net-mass isotope exchange with an external reservoir (Wortmann et al., 2007).

    Modifies only the tracked isotope species ``iso_species`` at rate::

        R_ex = b * (f_eq_iso - c_iso / c_bulk)

    treating the sink ``-(b / max(c_bulk, eps)) * fac`` implicitly in ``LHS``
    and adding the **net** rate ``(source_rate - sink_coeff * c_iso_arr) * fac``
    to ``RATES[iso_species]``. Both terms are gated on ``c_bulk > 1e-12``, and
    ``exchange_flux`` is clamped below at ``0.0``.
    """
    if iso_species not in LHS or iso_species not in RATES:
        return

    phi = mp.phi
    fac = (1.0 - phi) if has_solid else phi

    c_bulk_arr = np.asarray(c_bulk, dtype=np.float64)
    c_iso_arr = np.asarray(c_iso, dtype=np.float64)
    b_arr = np.maximum(np.asarray(exchange_flux, dtype=np.float64), 0.0)
    safe_bulk = np.maximum(c_bulk_arr, eps)
    active = c_bulk_arr > 1e-12

    sink_coeff = np.where(active, b_arr / safe_bulk, 0.0)
    source_rate = np.where(active, b_arr * f_eq_iso, 0.0)
    net_rate = source_rate - sink_coeff * c_iso_arr

    LHS[iso_species] = LHS[iso_species] - sink_coeff * fac
    RATES[iso_species] += net_rate * fac

    if not getattr(mp, "in_solver", False):
        key = f"r_{reaction_name}_{iso_species}"
        if key not in RATES:
            RATES[key] = np.zeros_like(net_rate)
        RATES[key] += net_rate * fac


def _classify_mixed_fraction_token(token: str, species_defs: dict[str, Any]) -> str | None:
    """Classify a species/isotope token in an alpha key as 'sorbed' or 'dissolved'."""
    tok = str(token).strip()
    meta = species_defs.get(tok, {})
    if isinstance(meta, dict) and meta:
        base_name = meta.get("isotope_of", tok)
        base_meta = species_defs.get(base_name, meta)
        if isinstance(base_meta, dict):
            alias_str = str(base_meta.get("alias_of", ""))
            if base_meta.get("phase") == "solid" or alias_str.endswith(".sorbed"):
                return "sorbed"
            if base_meta.get("phase") == "liquid" or alias_str.endswith(".dissolved"):
                return "dissolved"
    tl = tok.lower()
    if "sorb" in tl:
        return "sorbed"
    if "liq" in tl or "diss" in tl:
        return "dissolved"
    return None


def resolve_mixed_isotope_alpha(
    sp_name: str,
    parent_name: str,
    mp: Any,
    speciation_defs: dict[str, Any] | None = None,
    species_defs: dict[str, Any] | None = None,
) -> float | None:
    """Resolve equilibrium fractionation factor alpha (R_sorbed / R_dissolved).

    Applies to a mixed-phase isotope companion ``sp_name`` of ``parent_name``.
    """
    explicit = getattr(mp, f"{sp_name.lower()}_alpha", None) if mp is not None else None
    if explicit is not None:
        return float(explicit)

    if species_defs is None and mp is not None:
        species_defs = getattr(mp, "species_defs", None) or getattr(mp, "species", {})
    if not isinstance(species_defs, dict):
        species_defs = {}
    if speciation_defs is None and mp is not None:
        speciation_defs = getattr(mp, "speciation", {})
    if not isinstance(speciation_defs, dict):
        return None

    sp_meta = species_defs.get(sp_name, {})
    sp_std = sp_meta.get("isotope_standard") if isinstance(sp_meta, dict) else None
    sp_elem = sp_meta.get("element") if isinstance(sp_meta, dict) else None

    for _sys_name, sys_cfg in speciation_defs.items():
        if not isinstance(sys_cfg, dict):
            continue
        if sys_cfg.get("primary") != parent_name and sys_cfg.get("parent") != parent_name:
            continue
        eq_frac = sys_cfg.get("equilibrium_fractionation", sys_cfg.get("isotope_fractionation"))
        if eq_frac is None:
            continue
        if isinstance(eq_frac, dict):
            eq_std = eq_frac.get("standard")
            if eq_std and sp_std and eq_std != sp_std and eq_std != sp_elem:
                continue
            a_entry = eq_frac.get("alpha")
        else:
            a_entry = eq_frac

        if isinstance(a_entry, dict):
            for a_k, a_v in a_entry.items():
                clean_k = str(a_k).strip()
                tokens = None
                if "_to_" in clean_k:
                    tokens = clean_k.split("_to_")
                elif " / " in clean_k:
                    tokens = clean_k.split(" / ")
                elif "/" in clean_k:
                    tokens = clean_k.split("/")
                if tokens and len(tokens) == 2:
                    cls1 = _classify_mixed_fraction_token(tokens[0], species_defs)
                    cls2 = _classify_mixed_fraction_token(tokens[1], species_defs)
                    if cls1 == "sorbed" and cls2 == "dissolved":
                        return float(a_v)
                    if cls1 == "dissolved" and cls2 == "sorbed":
                        return 1.0 / float(a_v)
                else:
                    return float(a_v)
        elif isinstance(a_entry, (int, float)):
            return float(a_entry)
    return None


def _expression_is_state_dependent(
    expr: str,
    species_defs: dict[str, Any],
    mp: Any = None,
) -> bool:
    """Return True if an analytical partition expression references any state variable."""
    try:
        tree = ast.parse(str(expr), mode="eval")
    except SyntaxError:
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in species_defs:
            return True
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "c":
            return True
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    is_carb = bool(
        getattr(mp, "is_carbonate", False)
        or ("TA" in species_defs and "DIC" in species_defs)
    )
    return bool(is_carb and ("pH" in names or "Hplus" in names))


def get_mixed_dissolved_fraction_spec(
    sp_name: str,
    species_defs: dict[str, Any],
    speciation_defs: dict[str, Any],
    mp: Any = None,
) -> tuple[str | None, dict[str, float], bool]:
    """Return `(expr, constants, is_dynamic)` for the dissolved fraction of a mixed species."""
    meta = species_defs.get(sp_name, {})
    constants: dict[str, float] = {}
    if isinstance(meta.get("constants"), dict):
        for ck, cv in meta["constants"].items():
            constants[str(ck)] = float(cv)

    matched_systems: list[dict[str, Any]] = []
    if isinstance(speciation_defs, dict):
        for sys_cfg in speciation_defs.values():
            if not isinstance(sys_cfg, dict):
                continue
            if sys_cfg.get("primary") == sp_name or sys_cfg.get("parent") == sp_name:
                matched_systems.append(sys_cfg)
                if isinstance(sys_cfg.get("constants"), dict):
                    for ck, cv in sys_cfg["constants"].items():
                        constants[str(ck)] = float(cv)

    expr: str | None = None
    part = meta.get("partition") if isinstance(meta, dict) else None
    if isinstance(part, dict) and "dissolved" in part:
        expr = str(part["dissolved"])
    else:
        dis_candidates: list[tuple[int, str]] = []
        sorb_candidates: list[str] = []
        for sys_cfg in matched_systems:
            sub_sp = sys_cfg.get("species", {})
            if not isinstance(sub_sp, dict):
                continue
            for sub_name, sub_meta in sub_sp.items():
                if not isinstance(sub_meta, dict) or sub_meta.get("fraction") is None:
                    continue
                sub_expr = str(sub_meta["fraction"])
                if isinstance(sub_meta.get("constants"), dict):
                    for ck, cv in sub_meta["constants"].items():
                        constants[str(ck)] = float(cv)
                sl = sub_name.lower()
                if "dis" in sl:
                    dis_candidates.append((0, sub_expr))
                elif "liq" in sl or sub_meta.get("phase") == "liquid":
                    dis_candidates.append((1, sub_expr))
                elif "sorb" in sl or sub_meta.get("phase") == "solid":
                    sorb_candidates.append(sub_expr)
        if dis_candidates:
            dis_candidates.sort(key=lambda item: item[0])
            expr = dis_candidates[0][1]
        elif sorb_candidates:
            expr = f"1.0 - ({sorb_candidates[0]})"

    if expr is not None:
        is_dynamic = _expression_is_state_dependent(expr, species_defs, mp=mp)
        return expr, constants, is_dynamic

    if sp_name == "Fe2_total" and mp is not None and (
        getattr(mp, "enable_iron_speciation", False) or hasattr(mp, "beta_FeHS")
    ):
        return None, constants, True

    return None, constants, False


def is_mixed_species_dynamic(
    sp_name: str,
    species_defs: dict[str, Any],
    speciation_defs: dict[str, Any],
    mp: Any = None,
) -> bool:
    """Return True if a mixed-phase species (or its parent) has a state-dependent f_dis."""
    meta = species_defs.get(sp_name, {})
    if not isinstance(meta, dict):
        return False
    target_name = meta.get("isotope_of", sp_name) if "isotope_of" in meta else sp_name
    if target_name not in species_defs:
        return False
    return get_mixed_dissolved_fraction_spec(target_name, species_defs, speciation_defs, mp=mp)[2]


def _build_mixed_eval_ctx(c: Any, mp: Any) -> dict[str, Any]:
    """Build evaluation context exposing constants, parameters, pH, phi, dstopw, and live fields."""
    phi_raw = getattr(mp, "phi", 0.8) if mp is not None else 0.8
    phi_val = np.asarray(phi_raw.value if hasattr(phi_raw, "value") else phi_raw, dtype=np.float64)
    dstopw = (1.0 - phi_val) / np.maximum(phi_val, 1e-6)
    mp_ph = getattr(mp, "pH", 7.0) if mp is not None else 7.0
    if c is not None and hasattr(c, "pH"):
        c_ph = c.pH
        ph_arr: Any = np.asarray(c_ph.value if hasattr(c_ph, "value") else c_ph, dtype=np.float64)
    else:
        ph_arr = float(mp_ph) if mp_ph is not None else 7.0
    h_arr = 10.0 ** (-ph_arr)

    eval_ctx: dict[str, Any] = {
        "k": getattr(mp, "k", {}) if mp is not None else {},
        "mp": mp,
        "np": np,
        "phi": phi_val,
        "dstopw": dstopw,
        "Hplus": h_arr,
        "pH": ph_arr,
    }
    if c is not None:
        eval_ctx["c"] = c
    if c is not None:
        keys = c.keys() if isinstance(c, dict) else dir(c)
        for s_name in keys:
            if str(s_name).startswith("_") or s_name in eval_ctx:
                continue
            v = c[s_name] if isinstance(c, dict) else getattr(c, s_name, None)
            if v is not None:
                if hasattr(v, "value"):
                    eval_ctx[s_name] = np.asarray(v.value, dtype=np.float64)
                elif isinstance(v, (np.ndarray, float, int)):
                    eval_ctx[s_name] = np.asarray(v, dtype=np.float64)
    if mp is not None:
        attrs = mp.keys() if isinstance(mp, dict) else dir(mp)
        for attr in attrs:
            if str(attr).startswith("_") or attr in eval_ctx:
                continue
            v = mp[attr] if isinstance(mp, dict) else getattr(mp, attr, None)
            if isinstance(v, (float, int, np.floating, np.integer, np.ndarray)):
                eval_ctx[attr] = v
    return eval_ctx


def evaluate_mixed_phase_fractions(
    c: Any,
    mp: Any,
    species_names: Sequence[str] | None = None,
    update_mp: bool = True,
) -> dict[str, float | np.ndarray]:
    """Evaluate dissolved/sorbed fractions for mixed-phase parents and isotope companions."""
    if mp is None:
        return {}
    species_defs = getattr(mp, "species_defs", None) or getattr(mp, "species", None)
    if not isinstance(species_defs, dict):
        return {}
    speciation_defs = getattr(mp, "speciation", {})
    if not isinstance(speciation_defs, dict):
        speciation_defs = {}

    if species_names is None:
        target_set = {
            s for s, m in species_defs.items()
            if isinstance(m, dict) and m.get("phase") == "mixed"
        }
    else:
        target_set = set(species_names)
        for s in list(target_set):
            m = species_defs.get(s, {})
            if isinstance(m, dict) and "isotope_of" in m:
                target_set.add(m["isotope_of"])

    primaries = [
        s for s in species_defs
        if s in target_set
        and isinstance(species_defs[s], dict)
        and species_defs[s].get("phase") == "mixed"
        and "isotope_of" not in species_defs[s]
    ]
    companions = [
        s for s in species_defs
        if s in target_set
        and isinstance(species_defs[s], dict)
        and species_defs[s].get("phase") == "mixed"
        and "isotope_of" in species_defs[s]
    ]

    eval_ctx: dict[str, Any] | None = None
    results: dict[str, float | np.ndarray] = {}

    def _clip_val(raw_v: Any) -> float | np.ndarray:
        raw_v = raw_v.value if hasattr(raw_v, "value") else raw_v
        arr = np.asarray(raw_v, dtype=np.float64)
        arr = np.clip(arr, 0.0, 1.0)
        return float(arr) if arr.ndim == 0 else arr

    for sp_name in primaries:
        expr, constants, _is_dyn = get_mixed_dissolved_fraction_spec(
            sp_name, species_defs, speciation_defs, mp=mp
        )
        val: float | np.ndarray | None = None
        if expr is not None:
            if eval_ctx is None:
                eval_ctx = _build_mixed_eval_ctx(c, mp)
            local_ctx = dict(eval_ctx)
            for ck, cv in constants.items():
                local_ctx[ck] = float(cv)
                if ck.startswith("pK"):
                    local_ctx[ck[1:]] = 10.0 ** (-float(cv))
            try:
                val = _clip_val(eval(expr, local_ctx))
            except Exception:
                val = None

        if val is None and sp_name == "Fe2_total" and hasattr(mp, "fe2_dis_frac"):
            val = _clip_val(mp.fe2_dis_frac)

        if val is None:
            fb = getattr(
                mp,
                f"{sp_name}_dis_frac",
                getattr(
                    mp,
                    f"{sp_name}_dissolved",
                    getattr(mp, "Fe2_diss", getattr(mp, "fe2_dis_frac", 1.0)) if sp_name == "Fe2_total" else 1.0,
                ),
            )
            val = _clip_val(fb)

        results[sp_name] = val
        if update_mp:
            setattr(mp, f"{sp_name}_dis_frac", val)
            setattr(mp, f"{sp_name}_dissolved", val)
            setattr(mp, f"{sp_name}_sorbed", 1.0 - val)
            if sp_name == "Fe2_total":
                mp.fe2_dis_frac = val
                mp.Fe2_diss = val
                mp.Fe2_sorb = 1.0 - val

    for sp_name in companions:
        parent_name = species_defs[sp_name]["isotope_of"]
        parent_f = results.get(parent_name)
        if parent_f is None:
            parent_f = _clip_val(
                getattr(mp, f"{parent_name}_dis_frac", getattr(mp, f"{parent_name}_dissolved", 1.0))
            )
        alpha_val = resolve_mixed_isotope_alpha(
            sp_name, parent_name, mp, speciation_defs=speciation_defs, species_defs=species_defs
        )
        if alpha_val is not None:
            denom = parent_f + float(alpha_val) * (1.0 - parent_f)
            iso_val = _clip_val(parent_f / np.maximum(denom, 1e-12))
        else:
            iso_val = parent_f

        results[sp_name] = iso_val
        if update_mp:
            setattr(mp, f"{sp_name}_dis_frac", iso_val)
            setattr(mp, f"{sp_name}_dissolved", iso_val)
            setattr(mp, f"{sp_name}_sorbed", 1.0 - iso_val)

    return results


def compute_ph_from_ta_dic(ta: float, dic: float, mp: Any = None) -> float:
    """Calculate porewater pH given Total Alkalinity (TA) and Dissolved Inorganic Carbon (DIC).

    Solves the quadratic equation for [H+]:
        TA * [H+]^2 + K1*(TA - DIC)*[H+] + K1*K2*(TA - 2*DIC) = 0
    """
    pK1 = getattr(mp, "pK1_carb", 5.86) if mp is not None else 5.86
    pK2 = getattr(mp, "pK2_carb", 8.92) if mp is not None else 8.92
    K1 = 10.0 ** (-float(pK1))
    K2 = 10.0 ** (-float(pK2))

    a = max(float(ta), 1e-12)
    b = K1 * (float(ta) - float(dic))
    c_term = K1 * K2 * (float(ta) - 2.0 * float(dic))

    disc = max(b**2 - 4.0 * a * c_term, 0.0)
    h_plus = (-b + np.sqrt(disc)) / (2.0 * a)
    h_plus = max(h_plus, 1e-14)
    return float(-np.log10(h_plus))


def compute_dic_from_ph_ta(pH: float, ta: float, mp: Any = None) -> float:
    """Calculate Dissolved Inorganic Carbon (DIC) given pH and Total Alkalinity (TA)."""
    pK1 = getattr(mp, "pK1_carb", 5.86) if mp is not None else 5.86
    pK2 = getattr(mp, "pK2_carb", 8.92) if mp is not None else 8.92
    K1 = 10.0 ** (-float(pK1))
    K2 = 10.0 ** (-float(pK2))
    h_plus = 10.0 ** (-float(pH))

    denom = h_plus**2 + K1 * h_plus + K1 * K2
    alpha1 = K1 * h_plus / denom
    alpha2 = K1 * K2 / denom
    denom_ta = alpha1 + 2.0 * alpha2
    return float(ta / max(denom_ta, 1e-14))


def compute_calcite_equilibrium(dic: float, ca2: float, mp: Any = None) -> tuple[float, float, float]:
    """Calculate equilibrium pH, TA, and [CO32-] at calcite saturation (Omega_calcite = 1.0).

    Given [Ca2+] and Ksp_calcite: [CO32-]_eq = Ksp_calcite / [Ca2+].
    Then solves for [H+] such that DIC * alpha2 = [CO32-]_eq.

    Returns
    -------
    tuple of (float, float, float)
        (pH_eq, ta_eq, co3_eq)
    """
    pK1 = getattr(mp, "pK1_carb", 5.86) if mp is not None else 5.86
    pK2 = getattr(mp, "pK2_carb", 8.92) if mp is not None else 8.92
    # Ksp_calcite default in (mol/m^3)^2: 10^-6.37 (mol/L)^2 = 0.42658 (mol/m^3)^2
    Ksp = getattr(mp, "Ksp_calcite", None)
    if Ksp is None and hasattr(mp, "k") and hasattr(mp.k, "Ksp_calcite"):
        Ksp = mp.k.Ksp_calcite
    if Ksp is None:
        Ksp = (10.0 ** (-6.37)) * 1e6
    Ksp = float(Ksp)

    K1 = 10.0 ** (-float(pK1))
    K2 = 10.0 ** (-float(pK2))

    co3_eq = Ksp / max(float(ca2), 1e-12)
    alpha2 = co3_eq / max(float(dic), 1e-12)

    a = alpha2
    b = alpha2 * K1
    c_term = (alpha2 - 1.0) * K1 * K2

    disc = max(b**2 - 4.0 * a * c_term, 0.0)
    h_plus = (-b + np.sqrt(disc)) / (2.0 * a)
    h_plus = max(h_plus, 1e-14)
    ph_eq = float(-np.log10(h_plus))

    denom = h_plus**2 + K1 * h_plus + K1 * K2
    hco3_eq = dic * (K1 * h_plus) / denom
    ta_eq = float(hco3_eq + 2.0 * co3_eq)
    return ph_eq, ta_eq, float(co3_eq)


def compute_carbonate_speciation_from_ph_dic(pH: float, dic: float, mp: Any = None) -> tuple[float, float, float, float]:
    """Calculate carbonate speciation (TA, CO3, HCO3, CO2) given pH and DIC.

    Parameters
    ----------
    pH : float
        Porewater pH.
    dic : float
        Total dissolved inorganic carbon concentration (mmol/L or mol/m^3).
    mp : Any, optional
        Model parameters object containing pK1_carb and pK2_carb.

    Returns
    -------
    tuple[float, float, float, float]
        (ta, co3, hco3, co2) in same concentration units as dic.

    """
    pK1 = getattr(mp, "pK1_carb", 5.86) if mp is not None else 5.86
    pK2 = getattr(mp, "pK2_carb", 8.92) if mp is not None else 8.92
    K1 = 10.0 ** (-float(pK1))
    K2 = 10.0 ** (-float(pK2))
    h_plus = 10.0 ** (-float(pH))

    denom = h_plus**2 + K1 * h_plus + K1 * K2
    co3 = dic * (K1 * K2) / denom
    hco3 = dic * (K1 * h_plus) / denom
    co2 = dic * (h_plus**2) / denom
    ta = hco3 + 2.0 * co3
    return float(ta), float(co3), float(hco3), float(co2)


def _get_val_arr(obj: Any) -> np.ndarray:
    """Return a float64 NumPy array view/copy for CellVariable, ArrayProxy, or array-like."""
    if hasattr(obj, "value"):
        return np.asarray(obj.value, dtype=np.float64)
    return np.asarray(obj, dtype=np.float64)


def _set_c_field(c: Any, attr_name: str, arr_val: Any) -> None:
    """Update a CellVariable or array attribute on concentration container ``c`` in place."""
    if hasattr(c, attr_name):
        field_obj = getattr(c, attr_name)
        if hasattr(field_obj, "value"):
            field_obj.value[:] = arr_val
            return
    setattr(c, attr_name, arr_val)


_COMPILED_FRAC_CACHE: dict[str, Any] = {}


def _compile_fraction_expr(expr: str) -> Any:
    """Compile and cache a declarative speciation ``fraction`` expression."""
    code = _COMPILED_FRAC_CACHE.get(expr)
    if code is None:
        code = compile(expr, "<speciation_fraction>", "eval")
        _COMPILED_FRAC_CACHE[expr] = code
    return code


def _topological_sort_subspecies(
    items: list[tuple[str, dict[str, Any]]],
) -> list[tuple[str, dict[str, Any]]]:
    """Order sub-species definitions so dependencies in ``fraction`` evaluate first."""
    if len(items) <= 1:
        return list(items)
    name_to_idx: dict[str, int] = {sp_name: idx for idx, (sp_name, _) in enumerate(items)}
    token_to_owner: dict[str, str] = {}
    for sp_name, _ in items:
        token_to_owner[sp_name] = sp_name
        token_to_owner[f"{sp_name.lower()}_frac"] = sp_name

    adj: list[list[int]] = [[] for _ in items]
    indeg = [0] * len(items)
    for idx, (sp_name, meta) in enumerate(items):
        frac_expr = meta.get("fraction")
        if not isinstance(frac_expr, str):
            continue
        deps_seen: set[int] = set()
        for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", frac_expr):
            owner = token_to_owner.get(tok)
            if owner is not None and owner != sp_name:
                dep_idx = name_to_idx[owner]
                if dep_idx not in deps_seen:
                    deps_seen.add(dep_idx)
                    adj[dep_idx].append(idx)
                    indeg[idx] += 1

    q = deque(i for i, deg in enumerate(indeg) if deg == 0)
    ordered_indices: list[int] = []
    visited = [False] * len(items)
    while q:
        u = q.popleft()
        visited[u] = True
        ordered_indices.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(ordered_indices) < len(items):
        for i in range(len(items)):
            if not visited[i]:
                ordered_indices.append(i)
    return [items[i] for i in ordered_indices]


def _inject_speciation_constants(
    target_ctx: dict[str, Any],
    consts: Any,
    b_side: str | None = None,
) -> None:
    """Populate constants (and derived ``K*`` from ``pK*``) into an eval context."""
    if not isinstance(consts, dict):
        return
    for c_name, c_val in consts.items():
        arr_c = np.asarray(c_val, dtype=np.float64)
        if arr_c.ndim > 0 and b_side is not None and len(arr_c) > 0:
            v_c: Any = float(arr_c[0] if b_side == "top" else arr_c[-1])
        elif arr_c.ndim > 0:
            v_c = arr_c
        else:
            v_c = float(arr_c)
        target_ctx[c_name] = v_c
        if isinstance(c_name, str) and c_name.startswith("pK"):
            target_ctx[c_name[1:]] = 10.0 ** (-v_c)


def _build_speciation_eval_ctx(
    c: Any,
    mp: Any,
    species_defs: dict[str, Any] | None = None,
    h_plus: np.ndarray | None = None,
    ph_arr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build evaluation context for generic speciation ``fraction`` expressions."""
    b_side = getattr(mp, "_boundary_side", None) if mp is not None else None

    def _slice_if_boundary(val: Any) -> Any:
        if b_side is not None and isinstance(val, np.ndarray) and val.ndim > 0 and len(val) > 0:
            return float(val[0] if b_side == "top" else val[-1])
        return val

    phi_raw = getattr(mp, "phi", 0.8) if mp is not None else 0.8
    phi_val = _slice_if_boundary(np.asarray(phi_raw.value if hasattr(phi_raw, "value") else phi_raw, dtype=np.float64))
    dstopw = (1.0 - phi_val) / np.maximum(phi_val, 1e-6)

    h_use: Any = None
    ph_use: Any = None
    if h_plus is not None:
        h_use = h_plus
        ph_use = ph_arr if ph_arr is not None else -np.log10(np.maximum(h_plus, 1e-14))
    elif c is not None and hasattr(c, "pH"):
        ph_use = _get_val_arr(c.pH)
        h_use = 10.0 ** (-ph_use)
    elif mp is not None and getattr(mp, "pH", None) is not None:
        ph_use = _slice_if_boundary(np.asarray(mp.pH, dtype=np.float64))
        h_use = 10.0 ** (-ph_use)

    ctx: dict[str, Any] = {
        "np": np,
        "mp": mp,
        "c": c,
        "k": getattr(mp, "k", {}) if mp is not None else {},
        "phi": phi_val,
        "dstopw": dstopw,
    }
    if h_use is not None:
        ctx["Hplus"] = h_use
    if ph_use is not None:
        ctx["pH"] = ph_use

    if isinstance(species_defs, dict):
        for s_k in species_defs:
            if s_k not in ("Hplus", "pH"):
                ctx.setdefault(s_k, 0.0)

    if c is not None:
        keys = c.keys() if isinstance(c, dict) else dir(c)
        for s_name in keys:
            s_str = str(s_name)
            if s_str.startswith("_") or (s_str in ("Hplus", "pH") and s_str in ctx):
                continue
            v = c[s_name] if isinstance(c, dict) else getattr(c, s_name, None)
            if v is not None:
                if hasattr(v, "value"):
                    ctx[s_str] = np.asarray(v.value, dtype=np.float64)
                elif isinstance(v, (np.ndarray, float, int, np.floating, np.integer)):
                    ctx[s_str] = np.asarray(v, dtype=np.float64)

    if mp is not None:
        attrs = mp.keys() if isinstance(mp, dict) else dir(mp)
        for attr in attrs:
            attr_str = str(attr)
            if attr_str.startswith("_") or attr_str in ctx:
                continue
            v = mp[attr] if isinstance(mp, dict) else getattr(mp, attr, None)
            if isinstance(v, bool):
                continue
            if isinstance(v, (float, int, np.floating, np.integer, np.ndarray)):
                ctx[attr_str] = _slice_if_boundary(v)

    return ctx


def _eval_subspecies_fraction(
    mp: Any,
    meta: dict[str, Any],
    h_plus: np.ndarray,
    ph_arr: np.ndarray,
) -> Any:
    """Evaluate a sub-species' declarative ``fraction`` expression (returns scalar or ndarray)."""
    frac_expr = meta.get("fraction")
    if frac_expr is None:
        return None
    if isinstance(frac_expr, (int, float)):
        return float(frac_expr)
    frac_ctx: dict[str, Any] = {
        "np": np,
        "Hplus": h_plus,
        "pH": ph_arr,
        "mp": mp,
    }
    b_side = getattr(mp, "_boundary_side", None)
    _inject_speciation_constants(frac_ctx, meta.get("constants"), b_side)
    try:
        return eval(_compile_fraction_expr(str(frac_expr)), frac_ctx)
    except Exception:
        return None


def _eval_speciated_subspecies_conc(
    c: Any,
    mp: Any,
    sp_name: str,
    meta: dict[str, Any],
    h_plus: np.ndarray,
    ph_arr: np.ndarray,
) -> np.ndarray | None:
    """Evaluate a declarative equilibrium or alias sub-species concentration from ``c`` and ``h_plus``."""
    parent_raw = meta.get("alias_of") or meta.get("equilibrium_of")
    if parent_raw:
        parent_name = str(parent_raw).split(".", 1)[0]
        if not hasattr(c, parent_name):
            return None
        parent_val = _get_val_arr(getattr(c, parent_name))
        if "fraction" in meta and meta["fraction"] is not None:
            frac_val = _eval_subspecies_fraction(mp, meta, h_plus, ph_arr)
            if frac_val is None:
                return None
            return np.asarray(parent_val * frac_val, dtype=np.float64)
        return parent_val
    if hasattr(c, sp_name):
        return _get_val_arr(getattr(c, sp_name))
    return None


def _populate_acid_base_subspecies(
    c: Any,
    mp: Any,
    h_plus: np.ndarray,
    species_defs: dict[str, Any],
    seen: set[str] | None = None,
) -> None:
    """Evaluate and store all declared ``acid_base`` sub-species and fractions."""
    ph_arr = -np.log10(np.maximum(h_plus, 1e-14))
    skip_names = {"Hplus", "OH", "CO3", "HCO3", "CO2", "H2CO3", "pH"}
    seen_set = seen if seen is not None else set()

    def _apply_sub(sp_name: str, meta: dict[str, Any]) -> None:
        has_frac = meta.get("fraction") is not None
        frac_val = _eval_subspecies_fraction(mp, meta, h_plus, ph_arr) if has_frac else None
        if has_frac and frac_val is None:
            return
        if frac_val is not None:
            frac_arr = np.asarray(frac_val, dtype=np.float64)
            frac_c = np.full(h_plus.shape, float(frac_arr), dtype=np.float64) if (frac_arr.ndim == 0 and h_plus.ndim >= 1) else frac_arr
            setattr(c, f"{sp_name.lower()}_frac", frac_c)
            setattr(mp, f"{sp_name.lower()}_frac", frac_c)
        else:
            frac_c = None
        parent_raw = meta.get("alias_of") or meta.get("equilibrium_of")
        conc: np.ndarray | None = None
        if parent_raw:
            parent_name = str(parent_raw).split(".", 1)[0]
            if hasattr(c, parent_name):
                parent_val = _get_val_arr(getattr(c, parent_name))
                conc = np.asarray(parent_val * frac_c, dtype=np.float64) if frac_c is not None else parent_val
        elif hasattr(c, sp_name):
            conc = _get_val_arr(getattr(c, sp_name))
        if conc is not None:
            _set_c_field(c, sp_name, conc)
            seen_set.add(sp_name)

    speciation_defs = getattr(mp, "speciation", None) or {}
    if isinstance(speciation_defs, dict):
        for sys_cfg in speciation_defs.values():
            if not isinstance(sys_cfg, dict) or sys_cfg.get("type") != "acid_base":
                continue
            sub_sp = sys_cfg.get("species", {})
            if not isinstance(sub_sp, dict):
                continue
            for sp_name, sp_meta in sub_sp.items():
                if sp_name in skip_names or sp_name in seen_set:
                    continue
                meta = species_defs.get(sp_name) if sp_name in species_defs else sp_meta
                if isinstance(meta, dict):
                    _apply_sub(sp_name, meta)


def _populate_complexation_subspecies(
    c: Any,
    mp: Any,
    species_defs: dict[str, Any],
    h_plus: np.ndarray | None = None,
    seen: set[str] | None = None,
) -> None:
    """Evaluate and store any declarative ``complexation`` or general ``fraction`` sub-species."""
    skip_names = {"Hplus", "OH", "CO3", "HCO3", "CO2", "H2CO3", "pH"}
    seen_set = seen if seen is not None else set()

    candidates: list[tuple[str, dict[str, Any]]] = []
    candidate_names: set[str] = set()

    speciation_defs = getattr(mp, "speciation", None) or {}
    if isinstance(speciation_defs, dict):
        for sys_cfg in speciation_defs.values():
            if not isinstance(sys_cfg, dict):
                continue
            stype = str(sys_cfg.get("type", "")).lower()
            if stype in ("carbonate_system", "carbonate", "acid_base", "partition"):
                continue
            sub_sp = sys_cfg.get("species", {})
            if not isinstance(sub_sp, dict):
                continue
            for sp_name, sp_meta in sub_sp.items():
                if sp_name in skip_names or sp_name in seen_set or sp_name in candidate_names:
                    continue
                meta = species_defs.get(sp_name) if sp_name in species_defs else sp_meta
                if isinstance(meta, dict) and meta.get("fraction") is not None and "isotope_of" not in meta:
                    candidates.append((sp_name, meta))
                    candidate_names.add(sp_name)

    for sp_name, meta in species_defs.items():
        if sp_name in skip_names or sp_name in seen_set or sp_name in candidate_names:
            continue
        if not isinstance(meta, dict) or "isotope_of" in meta:
            continue
        if (meta.get("equilibrium_of") or meta.get("alias_of")) and meta.get("fraction") is not None:
            candidates.append((sp_name, meta))
            candidate_names.add(sp_name)

    if not candidates:
        return

    ordered = _topological_sort_subspecies(candidates)
    base_ctx = _build_speciation_eval_ctx(c, mp, species_defs=species_defs, h_plus=h_plus)
    b_side = getattr(mp, "_boundary_side", None) if mp is not None else None

    for sp_name, meta in ordered:
        frac_expr = meta.get("fraction")
        if frac_expr is None:
            continue
        if isinstance(frac_expr, (int, float)):
            frac_val: Any = float(frac_expr)
        else:
            local_ctx = dict(base_ctx)
            _inject_speciation_constants(local_ctx, meta.get("constants"), b_side)
            frac_val = eval(_compile_fraction_expr(str(frac_expr)), local_ctx)
        if frac_val is None:
            continue

        frac_arr = np.asarray(frac_val, dtype=np.float64)
        parent_raw = meta.get("alias_of") or meta.get("equilibrium_of")
        parent_val: np.ndarray | None = None
        if parent_raw:
            parent_name = str(parent_raw).split(".", 1)[0]
            if hasattr(c, parent_name):
                parent_val = _get_val_arr(getattr(c, parent_name))
        if frac_arr.ndim == 0 and parent_val is not None and parent_val.ndim >= 1:
            frac_c: float | np.ndarray = np.full(parent_val.shape, float(frac_arr), dtype=np.float64)
        elif frac_arr.ndim == 0 and h_plus is not None and np.ndim(h_plus) >= 1:
            frac_c = np.full(np.shape(h_plus), float(frac_arr), dtype=np.float64)
        else:
            frac_c = float(frac_arr) if frac_arr.ndim == 0 else frac_arr
        frac_key = f"{sp_name.lower()}_frac"
        setattr(c, frac_key, frac_c)
        setattr(mp, frac_key, frac_c)
        base_ctx[frac_key] = frac_c

        if parent_val is not None:
            conc = np.asarray(parent_val * frac_c, dtype=np.float64)
            _set_c_field(c, sp_name, conc)
            base_ctx[sp_name] = conc
        seen_set.add(sp_name)


def evaluate_acid_base_speciation(c: Any, mp: Any) -> None:
    """Evaluate acid-base and complexation sub-species (or carbonate speciation if active)."""
    if getattr(mp, "is_carbonate", False) and hasattr(c, "TA") and hasattr(c, "DIC"):
        compute_carbonate_speciation(c, mp)
        return
    species_defs = getattr(mp, "species_defs", None) or {}
    if not species_defs:
        return
    grid_shape: tuple[int, ...] | None = None
    c_items = c.items() if isinstance(c, dict) else vars(c).items()
    for _val in (v for _, v in c_items):
        try:
            _v_arr = _get_val_arr(_val)
        except Exception:
            continue
        if _v_arr.ndim >= 1 and _v_arr.size > 0:
            grid_shape = _v_arr.shape
            break
    if grid_shape is None:
        _z_arr = np.asarray(getattr(mp, "z", ()))
        if _z_arr.ndim >= 1 and _z_arr.size > 0:
            grid_shape = _z_arr.shape

    h_plus: np.ndarray | None = None
    if hasattr(c, "pH"):
        ph_arr = _get_val_arr(c.pH)
        if ph_arr.ndim == 0 and grid_shape is not None:
            ph_arr = np.full(grid_shape, float(ph_arr), dtype=np.float64)
        h_plus = np.maximum(10.0 ** (-ph_arr), 1e-14)
    else:
        ph_scalar = getattr(mp, "pH", None)
        if ph_scalar is not None:
            ph_arr = np.asarray(ph_scalar, dtype=np.float64)
            if ph_arr.ndim == 0 and grid_shape is not None:
                ph_arr = np.full(grid_shape, float(ph_arr), dtype=np.float64)
            h_plus = np.maximum(10.0 ** (-ph_arr), 1e-14)

    seen_sub: set[str] = set()
    if h_plus is not None:
        _populate_acid_base_subspecies(c, mp, h_plus, species_defs, seen=seen_sub)
    _populate_complexation_subspecies(c, mp, species_defs, h_plus=h_plus, seen=seen_sub)


def compute_carbonate_speciation(c: Any, mp: Any) -> None:
    """Calculate vectorized carbonate speciation, porewater [H+], [OH-], and pH across all cells.

    Solves the exact quadratic relationship when only carbonate alkalinity is active
    (without water self-ionization), or a vectorized 1D Newton-Raphson loop in
    ``ln([H+])`` whenever water self-ionization (``Kw_carb``) or non-carbonate
    ``include_in_TA`` contributors are active.
    """
    if not getattr(mp, "is_carbonate", False):
        return

    if not hasattr(c, "TA") or not hasattr(c, "DIC"):
        return

    ta_val = _get_val_arr(c.TA)
    dic_val = _get_val_arr(c.DIC)

    K1 = getattr(mp, "K1_carb", None)
    if K1 is None:
        pK1 = getattr(mp, "pK1_carb", 5.996)
        K1 = 10.0 ** (-float(pK1))
    else:
        K1 = np.asarray(K1, dtype=np.float64)
    K2 = getattr(mp, "K2_carb", None)
    if K2 is None:
        pK2 = getattr(mp, "pK2_carb", 9.223)
        K2 = 10.0 ** (-float(pK2))
    else:
        K2 = np.asarray(K2, dtype=np.float64)

    kw_raw = getattr(mp, "Kw_carb", None)
    use_water = bool(getattr(mp, "water_ionization", kw_raw is not None)) and kw_raw is not None
    kw_val = np.asarray(kw_raw, dtype=np.float64) if use_water else 0.0
    rho_sw = np.asarray(getattr(mp, "rho_sw_carb", 1025.0), dtype=np.float64)

    a = np.maximum(ta_val, 1e-12)
    b = K1 * (ta_val - dic_val)
    c_term = K1 * K2 * (ta_val - 2.0 * dic_val)

    disc = np.maximum(b**2 - 4.0 * a * c_term, 0.0)
    h_plus = (-b + np.sqrt(disc)) / (2.0 * a)
    h_plus = np.maximum(h_plus, 1e-14)

    # Check for declarative non-carbonate alkalinity contributors (include_in_TA)
    species_defs = getattr(mp, "species_defs", None) or {}
    carb_builtins = {"CO2", "H2CO3", "HCO3", "CO3", "Hplus", "OH", "pH"}
    non_carb_species: list[tuple[str, dict[str, Any], float]] = []
    for sp_name, meta in species_defs.items():
        if not isinstance(meta, dict) or sp_name in carb_builtins:
            continue
        if "isotope_of" in meta:
            continue
        inc_val = meta.get("include_in_TA", meta.get("include_in_ta"))
        if inc_val is not None:
            try:
                factor = float(inc_val)
            except (ValueError, TypeError):
                continue
            if factor != 0.0:
                non_carb_species.append((sp_name, meta, factor))

    ta_carb = ta_val
    ta_non_carb = np.zeros_like(ta_val, dtype=np.float64)
    ta_water = np.zeros_like(ta_val, dtype=np.float64)

    def _eval_non_carb_ta(H_arr: np.ndarray) -> np.ndarray:
        ph_local = -np.log10(np.maximum(H_arr, 1e-14))
        total = np.zeros_like(ta_val, dtype=np.float64)
        for sp_name, meta, factor in non_carb_species:
            conc = _eval_speciated_subspecies_conc(c, mp, sp_name, meta, H_arr, ph_local)
            if conc is not None:
                total = total + factor * conc
        return total

    if non_carb_species or use_water:
        eps_ln = 1e-6
        h_plus = np.where(
            ta_val <= 0.0,
            np.maximum(-ta_val / np.maximum(rho_sw, 1.0), 1e-7),
            np.where(h_plus < 1e-10, 1e-8, h_plus),
        )
        for _ in range(35):
            H_cur = np.clip(h_plus, 1e-14, 1.0)
            ta_non_carb = _eval_non_carb_ta(H_cur) if non_carb_species else np.zeros_like(ta_val)

            denom_c = H_cur**2 + K1 * H_cur + K1 * K2
            num_c = dic_val * (K1 * H_cur + 2.0 * K1 * K2)
            ta_c = num_c / denom_c
            dnum_c = dic_val * K1 * H_cur
            ddenom_c = (2.0 * H_cur + K1) * H_cur
            dta_c = (dnum_c * denom_c - num_c * ddenom_c) / (denom_c**2)

            if non_carb_species:
                H_pert = H_cur * np.exp(eps_ln)
                d_non_carb = (_eval_non_carb_ta(H_pert) - ta_non_carb) / eps_ln
            else:
                d_non_carb = np.zeros_like(ta_val)

            if use_water:
                ta_w_cur = rho_sw * (kw_val / H_cur - H_cur)
                dta_w = -rho_sw * (kw_val / H_cur + H_cur)
            else:
                ta_w_cur = np.zeros_like(ta_val)
                dta_w = np.zeros_like(ta_val)

            f_val = ta_c + ta_non_carb + ta_w_cur - ta_val
            df_val = dta_c + d_non_carb + dta_w
            delta_ln = -f_val / np.minimum(df_val, -1e-15)
            delta_ln = np.clip(delta_ln, -2.5, 2.5)
            h_plus = np.clip(H_cur * np.exp(delta_ln), 1e-14, 1.0)
            if float(np.max(np.abs(delta_ln))) < 1e-12:
                break

        ta_non_carb = _eval_non_carb_ta(h_plus) if non_carb_species else np.zeros_like(ta_val)
        ta_water = rho_sw * (kw_val / h_plus - h_plus) if use_water else np.zeros_like(ta_val)
        ta_carb = ta_val - ta_non_carb - ta_water
    else:
        # Fallback for bare unit calls without species_defs if H2S_tot is present
        Ka1_H2S = 10.0 ** (-float(getattr(mp, "pKa1_H2S", 7.0)))
        H2S_tot_raw = getattr(c, "H2S_tot", None)
        if H2S_tot_raw is not None:
            H2S_tot_val = _get_val_arr(H2S_tot_raw)
            if np.any(H2S_tot_val > 1e-12):
                ln_h = np.log(np.clip(h_plus, 1e-13, 1e-3))
                for _ in range(10):
                    H_cur = np.exp(ln_h)
                    denom_c = H_cur**2 + K1 * H_cur + K1 * K2
                    num_c = dic_val * (K1 * H_cur + 2.0 * K1 * K2)
                    ta_c = num_c / denom_c
                    dnum_c = dic_val * K1 * H_cur
                    ddenom_c = (2.0 * H_cur + K1) * H_cur
                    dta_c = (dnum_c * denom_c - num_c * ddenom_c) / (denom_c**2)
                    hs_denom = H_cur + Ka1_H2S
                    hs_val = H2S_tot_val * Ka1_H2S / hs_denom
                    dhs = -(H2S_tot_val * Ka1_H2S * H_cur) / (hs_denom**2)
                    f_val = ta_c + hs_val - ta_val
                    df_val = dta_c + dhs
                    delta_ln = -f_val / np.minimum(df_val, -1e-15)
                    delta_ln = np.clip(delta_ln, -2.0, 2.0)
                    ln_h = ln_h + delta_ln
                h_plus = np.exp(ln_h)
                hs_alk = H2S_tot_val * (Ka1_H2S / (h_plus + Ka1_H2S))
                ta_carb = np.maximum(ta_val - hs_alk, 1e-12)
                ta_non_carb = hs_alk

    denom = h_plus**2 + K1 * h_plus + K1 * K2
    co3 = dic_val * (K1 * K2) / denom
    hco3 = dic_val * (K1 * h_plus) / denom
    co2 = dic_val * (h_plus**2) / denom

    _set_c_field(c, "Hplus", h_plus * 1000.0)
    oh_val = (rho_sw * kw_val / np.maximum(h_plus, 1e-16)) if use_water else np.zeros_like(h_plus)
    _set_c_field(c, "OH", oh_val)
    _set_c_field(c, "pH", -np.log10(h_plus))
    _set_c_field(c, "CO3", co3)
    _set_c_field(c, "HCO3", hco3)
    _set_c_field(c, "CO2", co2)
    _set_c_field(c, "ta_carb", ta_carb)
    _set_c_field(c, "ta_non_carb", ta_non_carb)
    _set_c_field(c, "ta_water", ta_water)

    seen_sub: set[str] = set()
    _populate_acid_base_subspecies(c, mp, h_plus, species_defs, seen=seen_sub)

    if "HS" not in species_defs:
        Ka1_H2S = 10.0 ** (-float(getattr(mp, "pKa1_H2S", 7.0)))
        c.hs_frac = Ka1_H2S / (h_plus + Ka1_H2S)
        c.h2s_frac = h_plus / (h_plus + Ka1_H2S)
        mp.hs_frac = c.hs_frac
        mp.h2s_frac = c.h2s_frac

    _populate_complexation_subspecies(c, mp, species_defs, h_plus=h_plus, seen=seen_sub)


def evaluate_boundary_speciation(
    bc_map: dict[str, Any] | None,
    mp: Any,
    side: str = "top",
    fallback_state: dict[str, float] | None = None,
) -> dict[str, float]:
    """Evaluate equilibrium sub-species concentrations at the top or bottom boundary.

    Uses ``Dirichlet`` boundary values from ``bc_map`` for all prescribed species
    on the requested side, falling back to ``fallback_state`` (typically the adjacent
    boundary cell concentration) for any primary species with a non-Dirichlet BC.
    """
    c_b = data_container()
    mp_b = data_container()
    mp_b.is_carbonate = getattr(mp, "is_carbonate", False)
    mp_b.species_defs = getattr(mp, "species_defs", {}) or {}
    mp_b.speciation = getattr(mp, "speciation", {}) or {}
    mp_b.pKa1_H2S = getattr(mp, "pKa1_H2S", 7.0)
    mp_b.pK1_carb = getattr(mp, "pK1_carb", 5.996)
    mp_b.pK2_carb = getattr(mp, "pK2_carb", 9.223)
    mp_b.pH = getattr(mp, "pH", None)
    mp_b.water_ionization = getattr(mp, "water_ionization", True)
    mp_b._boundary_side = side

    for k_attr in ("K1_carb", "K2_carb", "Kw_carb", "rho_sw_carb", "phi"):
        k_raw = getattr(mp, k_attr, None)
        if k_raw is not None:
            k_arr = np.asarray(k_raw, dtype=np.float64)
            if k_arr.ndim > 0 and len(k_arr) > 0:
                setattr(mp_b, k_attr, float(k_arr[0] if side == "top" else k_arr[-1]))
            else:
                setattr(mp_b, k_attr, float(k_arr))

    if hasattr(mp, "k"):
        mp_b.k = mp.k

    if isinstance(mp_b.speciation, dict):
        for sys_cfg in mp_b.speciation.values():
            if not isinstance(sys_cfg, dict):
                continue
            consts = sys_cfg.get("constants")
            if isinstance(consts, dict):
                for c_name, c_val in consts.items():
                    if isinstance(c_val, (float, int, np.floating, np.integer, np.ndarray)):
                        c_arr = np.asarray(c_val, dtype=np.float64)
                        if c_arr.ndim > 0 and len(c_arr) > 0:
                            setattr(mp_b, c_name, float(c_arr[0] if side == "top" else c_arr[-1]))
                        else:
                            setattr(mp_b, c_name, float(c_arr))

    for sp_name, props in (bc_map or {}).items():
        if not isinstance(props, dict):
            continue
        val = None
        if side == "top":
            if props.get("type", "Dirichlet") in ("Dirichlet", "dissolved") and props.get("top") is not None:
                val = float(props["top"])
            elif fallback_state is not None and sp_name in fallback_state:
                val = float(fallback_state[sp_name])
        else:
            if props.get("bot_type") == "Dirichlet" and props.get("bot") is not None:
                val = float(props["bot"])
            elif fallback_state is not None and sp_name in fallback_state:
                val = float(fallback_state[sp_name])
        if val is not None:
            setattr(c_b, sp_name, np.array([val], dtype=np.float64))

    if fallback_state is not None:
        for sp_name, val in fallback_state.items():
            if not hasattr(c_b, sp_name):
                setattr(c_b, sp_name, np.array([float(val)], dtype=np.float64))

    if getattr(mp_b, "is_carbonate", False) and hasattr(c_b, "TA") and hasattr(c_b, "DIC"):
        compute_carbonate_speciation(c_b, mp_b)
    else:
        evaluate_acid_base_speciation(c_b, mp_b)

    out: dict[str, float] = {}
    for attr_name in list(c_b.keys()):
        raw = getattr(c_b, attr_name)
        arr = np.asarray(getattr(raw, "value", raw), dtype=np.float64)
        if arr.ndim == 0:
            out[attr_name] = float(arr)
        elif arr.size > 0:
            out[attr_name] = float(arr.flat[0])
    return out


def resolve_speciated_term_array(
    c: Any,
    sub_name: str,
    iso_parent_comp: str | None = None,
    iso_comp_name: str | None = None,
    iso_sub_name: str | None = None,
) -> np.ndarray | None:
    """Return the vectorized concentration array for a bulk or isotope-companion sub-species."""
    if iso_parent_comp is None:
        if not hasattr(c, sub_name):
            return None
        return _get_val_arr(getattr(c, sub_name))

    if iso_sub_name and hasattr(c, iso_sub_name):
        return _get_val_arr(getattr(c, iso_sub_name))

    if not hasattr(c, sub_name) or not hasattr(c, iso_parent_comp) or not iso_comp_name or not hasattr(c, iso_comp_name):
        return None
    c_sub = _get_val_arr(getattr(c, sub_name))
    c_parent = _get_val_arr(getattr(c, iso_parent_comp))
    c_iso = _get_val_arr(getattr(c, iso_comp_name))
    frac = np.where(c_parent > 1e-30, c_sub / np.maximum(c_parent, 1e-30), 0.0)
    return frac * c_iso


def build_species_resolved_flux_spec(
    species_names: list[str],
    species_defs: dict[str, Any] | None,
    speciation_defs: dict[str, Any] | None,
    D_mol: Any,
    mp: Any,
) -> dict[str, Any] | None:
    """Build registry of speciated components whose sub-species have distinct molecular diffusivities.

    Returns ``None`` when ``species_resolved_diffusion`` is disabled or when every
    sub-species shares its parent component's diffusivity.
    """
    if mp is not None and not getattr(mp, "species_resolved_diffusion", True):
        return None
    if D_mol is None:
        return None

    species_defs = species_defs or {}
    speciation_defs = speciation_defs or {}
    is_carbonate = bool(getattr(mp, "is_carbonate", False)) if mp is not None else False
    has_acid_base = any(
        isinstance(cfg, dict) and cfg.get("type") == "acid_base"
        for cfg in speciation_defs.values()
    )
    if not is_carbonate and not has_acid_base:
        return None

    name_to_idx = {name: idx for idx, name in enumerate(species_names)}

    def _get_d(sp_name: str) -> np.ndarray | None:
        val = None
        if hasattr(D_mol, sp_name):
            val = getattr(D_mol, sp_name)
        elif isinstance(D_mol, dict) and sp_name in D_mol:
            val = D_mol[sp_name]
        if val is None:
            return None
        return np.asarray(getattr(val, "value", val), dtype=np.float64)

    def _d_differs(d1: np.ndarray, d2: np.ndarray) -> bool:
        return not bool(np.allclose(d1, d2, rtol=1e-12, atol=1e-24))

    components: dict[str, dict[str, Any]] = {}
    coupled_primary_names: set[str] = set()

    # 1. DIC = CO2 + HCO3- + CO3^2-
    if is_carbonate and "DIC" in name_to_idx:
        d_ref = _get_d("DIC")
        if d_ref is not None:
            terms = []
            has_diff = False
            for sub in ("CO2", "HCO3", "CO3"):
                d_sub = _get_d(sub)
                if d_sub is None or np.all(d_sub == 0.0):
                    d_sub = d_ref
                if _d_differs(d_sub, d_ref):
                    has_diff = True
                terms.append({
                    "sub_name": sub,
                    "alpha": 1.0,
                    "D_mol": d_sub,
                    "parent": "DIC",
                    "iso_sub_name": None,
                })
            if has_diff:
                components["DIC"] = {
                    "comp_idx": name_to_idx["DIC"],
                    "D_ref": d_ref,
                    "iso_parent": None,
                    "terms": terms,
                }
                coupled_primary_names.add("DIC")
                if "TA" in name_to_idx:
                    coupled_primary_names.add("TA")

    # 2. TA = HCO3- + 2*CO3^2- + sum(alpha_k * C_k for all include_in_TA species)
    if is_carbonate and "TA" in name_to_idx:
        d_ref = _get_d("TA")
        d_dic = _get_d("DIC")
        if d_ref is not None:
            terms = []
            has_diff = False
            for sub, alpha in (("HCO3", 1.0), ("CO3", 2.0)):
                d_sub = _get_d(sub)
                if d_sub is None or np.all(d_sub == 0.0):
                    d_sub = d_dic if d_dic is not None else d_ref
                if _d_differs(d_sub, d_ref):
                    has_diff = True
                terms.append({
                    "sub_name": sub,
                    "alpha": alpha,
                    "D_mol": d_sub,
                    "parent": "DIC",
                    "iso_sub_name": None,
                })

            for sp_name, meta in species_defs.items():
                if not isinstance(meta, dict) or "isotope_of" in meta:
                    continue
                if sp_name in ("CO2", "H2CO3", "HCO3", "CO3", "Hplus", "OH", "pH"):
                    continue
                inc_val = meta.get("include_in_TA", meta.get("include_in_ta"))
                if inc_val is None:
                    continue
                try:
                    alpha = float(inc_val)
                except (ValueError, TypeError):
                    continue
                if alpha == 0.0:
                    continue

                parent_raw = meta.get("alias_of") or meta.get("equilibrium_of")
                parent_name = str(parent_raw).split(".", 1)[0] if parent_raw else None
                d_sub = _get_d(sp_name)
                if d_sub is None or np.all(d_sub == 0.0):
                    d_parent = _get_d(parent_name) if parent_name else None
                    d_sub = d_parent if (d_parent is not None and not np.all(d_parent == 0.0)) else d_ref
                if _d_differs(d_sub, d_ref):
                    has_diff = True
                terms.append({
                    "sub_name": sp_name,
                    "alpha": alpha,
                    "D_mol": d_sub,
                    "parent": parent_name or sp_name,
                    "iso_sub_name": None,
                })
                if parent_name and parent_name in name_to_idx:
                    coupled_primary_names.add(parent_name)
                elif sp_name in name_to_idx:
                    coupled_primary_names.add(sp_name)

            use_water = (
                getattr(mp, "Kw_carb", None) is not None
                and bool(getattr(mp, "water_ionization", True))
            )
            if use_water:
                for w_sp, w_alpha in (("OH", 1.0), ("Hplus", -1.0)):
                    d_w = _get_d(w_sp)
                    if d_w is not None and not np.all(d_w == 0.0):
                        if _d_differs(d_w, d_ref):
                            has_diff = True
                        terms.append({
                            "sub_name": w_sp,
                            "alpha": w_alpha,
                            "D_mol": d_w,
                            "parent": "TA",
                            "iso_sub_name": None,
                        })

            if has_diff:
                components["TA"] = {
                    "comp_idx": name_to_idx["TA"],
                    "D_ref": d_ref,
                    "iso_parent": None,
                    "terms": terms,
                }
                coupled_primary_names.add("TA")
                if "DIC" in name_to_idx:
                    coupled_primary_names.add("DIC")

    # 3. General acid_base primary pools (e.g. H2S_tot = H2S + HS-, TBOH4 = B(OH)3 + B(OH)4-)
    for sys_cfg in speciation_defs.values():
        if not isinstance(sys_cfg, dict) or sys_cfg.get("type") != "acid_base":
            continue
        primary = sys_cfg.get("primary")
        sub_sp = sys_cfg.get("species", {})
        if not isinstance(primary, str) or primary not in name_to_idx or not isinstance(sub_sp, dict):
            continue
        d_ref = _get_d(primary)
        if d_ref is None:
            continue
        terms = []
        has_diff = False
        for sp_name in sub_sp:
            d_sub = _get_d(sp_name)
            if d_sub is None or np.all(d_sub == 0.0):
                d_sub = d_ref
            if _d_differs(d_sub, d_ref):
                has_diff = True
            terms.append({
                "sub_name": sp_name,
                "alpha": 1.0,
                "D_mol": d_sub,
                "parent": primary,
                "iso_sub_name": None,
            })
        if has_diff:
            components[primary] = {
                "comp_idx": name_to_idx[primary],
                "D_ref": d_ref,
                "iso_parent": None,
                "terms": terms,
            }
            coupled_primary_names.add(primary)
            if is_carbonate:
                for carb_p in ("DIC", "TA"):
                    if carb_p in name_to_idx:
                        coupled_primary_names.add(carb_p)

    # Also include any non-carbonate include_in_TA parent species so dC_sub/du covers them
    if "TA" in components:
        for sp_name, meta in species_defs.items():
            if not isinstance(meta, dict) or "isotope_of" in meta:
                continue
            if meta.get("include_in_TA", meta.get("include_in_ta")) is not None:
                p_raw = meta.get("alias_of") or meta.get("equilibrium_of")
                p_name = str(p_raw).split(".", 1)[0] if p_raw else sp_name
                if p_name in name_to_idx:
                    coupled_primary_names.add(p_name)

    # 4. Companion isotope species of any speciated primary component (e.g. DIC_C12, H2S_tot_S32)
    for sp_name in species_names:
        meta = species_defs.get(sp_name, {})
        if not isinstance(meta, dict):
            continue
        parent_bulk = meta.get("isotope_of")
        if not parent_bulk or parent_bulk not in components:
            continue
        _d_iso = _get_d(sp_name)
        parent_d_ref = components[parent_bulk]["D_ref"]
        d_iso_ref = _d_iso if _d_iso is not None else parent_d_ref
        iso_d_scale = np.where(parent_d_ref > 1e-30, d_iso_ref / np.maximum(parent_d_ref, 1e-30), 1.0)
        iso_std = meta.get("isotope_standard")
        iso_terms = []
        for term in components[parent_bulk]["terms"]:
            sub_name = term["sub_name"]
            sub_meta = species_defs.get(sub_name, {})
            iso_sub_name = None
            if isinstance(sub_meta, dict) and isinstance(sub_meta.get("isotopes"), dict):
                for cand_iso, _cand_ref in sub_meta["isotopes"].items():
                    if cand_iso in species_defs and species_defs[cand_iso].get("isotope_standard") == iso_std:
                        iso_sub_name = cand_iso
                        break
            _d_iso_sub = _get_d(iso_sub_name) if iso_sub_name else None
            if _d_iso_sub is not None and not np.all(_d_iso_sub == 0.0):
                term_d_iso = _d_iso_sub
            else:
                term_d_iso = term["D_mol"] * iso_d_scale
            iso_terms.append({
                "sub_name": sub_name,
                "alpha": term["alpha"],
                "D_mol": term_d_iso,
                "parent": term["parent"],
                "iso_sub_name": iso_sub_name,
            })
        components[sp_name] = {
            "comp_idx": name_to_idx[sp_name],
            "D_ref": d_iso_ref,
            "iso_parent": parent_bulk,
            "terms": iso_terms,
        }
        coupled_primary_names.add(sp_name)

    if not components:
        return None

    spec_primary_indices = sorted(name_to_idx[p] for p in coupled_primary_names if p in name_to_idx)
    return {
        "components": components,
        "spec_primary_indices": spec_primary_indices,
    }


def update_all_species(c: Any, mp: Any) -> None:
    """Update dynamic equilibrium, diagnostic, and partition species across the grid.

    Ensures that all species defined in species.py (including non-transported equilibrium
    and diagnostic species like Fe2_liq, HS, H2S, CO3, HCO3, Hplus) have their spatial
    profiles computed from their parent state variables and environmental parameters.
    """
    species_defs = getattr(mp, "species_defs", None) or getattr(mp, "species", None)
    if not isinstance(species_defs, dict):
        return

    def get_v(obj):
        if hasattr(obj, "value"):
            return np.asarray(obj.value, dtype=np.float64)
        return np.asarray(obj, dtype=np.float64)

    # 1. Update carbonate or acid-base/complexation speciation
    if hasattr(c, "TA") and hasattr(c, "DIC") and getattr(mp, "is_carbonate", False):
        compute_carbonate_speciation(c, mp)
    else:
        evaluate_acid_base_speciation(c, mp)

    # 1b. Update dynamic mixed-phase dissolved/sorbed fractions & companion f_dis
    evaluate_mixed_phase_fractions(c, mp, update_mp=True)

    # 2. Setup evaluation context for equilibrium and partition fractions
    eval_ctx = _build_mixed_eval_ctx(c, mp)

    # Order non-isotope species (topologically sorted by fraction dependencies) before isotope companions
    non_iso_items = [
        (sp_n, sp_m) for sp_n, sp_m in species_defs.items()
        if isinstance(sp_m, dict) and "isotope_of" not in sp_m
    ]
    non_iso_frac = _topological_sort_subspecies(
        [(sp_n, sp_m) for sp_n, sp_m in non_iso_items if sp_m.get("fraction") is not None]
    )
    non_iso_rest = [(sp_n, sp_m) for sp_n, sp_m in non_iso_items if sp_m.get("fraction") is None]
    iso_items = [
        (sp_n, sp_m) for sp_n, sp_m in species_defs.items()
        if isinstance(sp_m, dict) and "isotope_of" in sp_m
    ]
    ordered_species = non_iso_frac + non_iso_rest + iso_items

    # Evaluate dynamic / equilibrium species
    is_carb_active = bool(getattr(mp, "is_carbonate", False) and hasattr(c, "TA") and hasattr(c, "DIC"))
    carb_builtins = {"Hplus", "OH", "CO3", "HCO3", "CO2", "H2CO3", "pH"}
    for sp_name, meta in ordered_species:
        if is_carb_active and sp_name in carb_builtins and meta.get("fraction") is None:
            continue
        parent_raw = meta.get("alias_of") or meta.get("equilibrium_of")
        if parent_raw:
            parts = str(parent_raw).split(".", 1)
            parent_name = parts[0]
            subphase = parts[1] if len(parts) > 1 else None

            if hasattr(c, parent_name):
                parent_val = get_v(getattr(c, parent_name))
                child_val = None

                if meta.get("fraction") is not None:
                    frac_expr = meta["fraction"]
                    if isinstance(frac_expr, (int, float)):
                        frac_val: Any = float(frac_expr)
                    else:
                        frac_ctx = dict(eval_ctx)
                        _inject_speciation_constants(frac_ctx, meta.get("constants"))
                        frac_val = eval(_compile_fraction_expr(str(frac_expr)), frac_ctx)
                    child_val = parent_val * frac_val
                    if "isotope_of" not in meta:
                        frac_arr = np.asarray(frac_val, dtype=np.float64)
                        frac_out: float | np.ndarray = float(frac_arr) if frac_arr.ndim == 0 else frac_arr
                        frac_key = f"{sp_name.lower()}_frac"
                        setattr(c, frac_key, frac_out)
                        setattr(mp, frac_key, frac_out)
                        eval_ctx[frac_key] = frac_out

                elif subphase is not None:
                    attr_name = f"{parent_name}_{subphase}"
                    if hasattr(mp, attr_name):
                        child_val = parent_val * np.asarray(getattr(mp, attr_name), dtype=np.float64)
                    else:
                        parent_meta = species_defs.get(parent_name, {})
                        parent_part = parent_meta.get("partition", {})
                        p_expr = parent_part.get(subphase, "1.0")
                        sub_ctx = dict(eval_ctx)
                        for p_consts in (meta.get("constants"), parent_meta.get("constants")):
                            if isinstance(p_consts, dict):
                                for c_name, c_val in p_consts.items():
                                    sub_ctx[c_name] = float(c_val)
                                    if c_name.startswith("pK"):
                                        sub_ctx[c_name[1:]] = 10.0 ** (-float(c_val))
                        p_val = eval(p_expr, sub_ctx)
                        child_val = parent_val * p_val

                elif "partition" in meta:
                    part_dict = meta["partition"]
                    p_expr = part_dict.get("dissolved", "1.0")
                    p_val = eval(p_expr, eval_ctx)
                    child_val = parent_val * p_val

                else:
                    # Check parent partition
                    parent_meta = species_defs.get(parent_name, {})
                    parent_part = parent_meta.get("partition", {})
                    if "dissolved" in parent_part and (sp_name.endswith("_liq") or sp_name.endswith("_diss")):
                        p_val = eval(parent_part["dissolved"], eval_ctx)
                        child_val = parent_val * p_val
                    elif "sorbed" in parent_part and (sp_name.endswith("_sorb") or sp_name.endswith("_sorbed")):
                        p_val = eval(parent_part["sorbed"], eval_ctx)
                        child_val = parent_val * p_val
                    else:
                        child_val = parent_val

                if child_val is not None:
                    target = getattr(c, sp_name, None)
                    if target is not None and hasattr(target, "setValue"):
                        target.setValue(child_val)
                    elif target is not None and hasattr(target, "__setitem__"):
                        target[:] = child_val
                    else:
                        setattr(c, sp_name, child_val)
                    eval_ctx[sp_name] = np.asarray(child_val, dtype=np.float64)

        elif not meta.get("include", True) and hasattr(c, sp_name):
            # Non-transported diagnostic species with constant top boundary (e.g. Ca2)
            bc_meta = meta.get("bc_top", meta.get("bc"))
            if bc_meta and isinstance(bc_meta, dict):
                top_val = bc_meta.get("Dirichlet", bc_meta.get("top"))
                if top_val is not None:
                    target = getattr(c, sp_name, None)
                    if target is not None:
                        curr_val = get_v(target)
                        if np.all(curr_val == 0.0) and top_val != 0.0:
                            if hasattr(target, "setValue"):
                                target.setValue(top_val)
                            elif hasattr(target, "__setitem__"):
                                target[:] = top_val

    # 3. Update equilibrium isotope speciation companions (e.g. HS_S32, H2S_S32 from H2S_tot_S32)
    speciation_defs = getattr(mp, "speciation", {})
    if getattr(mp, "isotopes", False) and isinstance(speciation_defs, dict):
        for _sys_name, sys_cfg in speciation_defs.items():
            if not isinstance(sys_cfg, dict):
                continue
            eq_frac_cfg = sys_cfg.get("equilibrium_fractionation", sys_cfg.get("isotope_fractionation"))
            if not eq_frac_cfg:
                continue
            primary_sp = sys_cfg.get("primary") or sys_cfg.get("parent")
            if not primary_sp:
                continue

            primary_meta = species_defs.get(primary_sp, {})
            primary_iso_dict = primary_meta.get("isotopes", {})
            if not primary_iso_dict or not isinstance(primary_iso_dict, dict):
                continue

            sub_sp_map = sys_cfg.get("species", {})
            if not isinstance(sub_sp_map, dict) or len(sub_sp_map) < 2:
                continue

            alpha_entry = eq_frac_cfg.get("alpha") if isinstance(eq_frac_cfg, dict) else eq_frac_cfg
            sp_keys = list(sub_sp_map.keys())
            sp1, sp2 = sp_keys[0], sp_keys[1]

            # If alpha_entry explicitly names two species/companions (e.g. in a 3-species complexation block),
            # resolve (sp1, sp2) from those named pair tokens so the right pair is partitioned.
            if isinstance(alpha_entry, dict):
                iso_to_parent: dict[str, str] = {}
                for sk, sm in sub_sp_map.items():
                    iso_to_parent[sk] = sk
                    if isinstance(sm, dict) and isinstance(sm.get("isotopes"), dict):
                        for ik in sm["isotopes"]:
                            iso_to_parent[str(ik)] = sk
                for s_k, s_m in species_defs.items():
                    if isinstance(s_m, dict) and s_m.get("isotope_of") in sub_sp_map:
                        iso_to_parent.setdefault(str(s_k), str(s_m["isotope_of"]))
                for k_a in alpha_entry:
                    ck = str(k_a).strip()
                    toks = None
                    if "_to_" in ck:
                        toks = ck.split("_to_")
                    elif " / " in ck:
                        toks = ck.split(" / ")
                    elif "/" in ck:
                        toks = ck.split("/")
                    if toks and len(toks) == 2:
                        p_a = iso_to_parent.get(toks[0].strip())
                        p_b = iso_to_parent.get(toks[1].strip())
                        if p_a and p_b and p_a != p_b:
                            sp1, sp2 = p_b, p_a
                            break

            c_sp1 = getattr(c, sp1, None)
            c_sp2 = getattr(c, sp2, None)
            c_primary = getattr(c, primary_sp, None)
            if c_sp1 is None or c_sp2 is None or c_primary is None:
                continue

            val_sp1 = get_v(c_sp1)
            val_sp2 = get_v(c_sp2)

            denom_tot = val_sp1 + val_sp2 + 1e-30
            f1 = val_sp1 / denom_tot
            f2 = val_sp2 / denom_tot

            for prim_iso, iso_ref in primary_iso_dict.items():
                if not hasattr(c, prim_iso):
                    continue
                prim_iso_val = get_v(getattr(c, prim_iso))

                iso1_name: str | None = None
                iso2_name: str | None = None
                meta1 = sub_sp_map.get(sp1, {})
                meta2 = sub_sp_map.get(sp2, {})
                if isinstance(meta1, dict) and "isotopes" in meta1:
                    for k_i, ref_i in meta1["isotopes"].items():
                        if ref_i == iso_ref:
                            iso1_name = str(k_i)
                            break
                if isinstance(meta2, dict) and "isotopes" in meta2:
                    for k_i, ref_i in meta2["isotopes"].items():
                        if ref_i == iso_ref:
                            iso2_name = str(k_i)
                            break

                if not iso1_name:
                    for s_k, s_m in species_defs.items():
                        if isinstance(s_m, dict) and s_m.get("isotope_of") == sp1:
                            iso1_name = str(s_k)
                            break
                if not iso2_name:
                    for s_k, s_m in species_defs.items():
                        if isinstance(s_m, dict) and s_m.get("isotope_of") == sp2:
                            iso2_name = str(s_k)
                            break

                # Resolve alpha for this specific pair
                alpha_val = None
                if isinstance(alpha_entry, dict):
                    # Check direct keys like H2S_S32_to_HS_S32 or HS_S32_to_H2S_S32
                    for k_a, v_a in alpha_entry.items():
                        clean_k = str(k_a).strip()
                        tokens = None
                        if "_to_" in clean_k:
                            tokens = clean_k.split("_to_")
                        elif " / " in clean_k:
                            tokens = clean_k.split(" / ")
                        elif "/" in clean_k:
                            tokens = clean_k.split("/")

                        if tokens and len(tokens) == 2:
                            t1, t2 = tokens[0].strip(), tokens[1].strip()
                            # If key specifies iso2_to_iso1 (e.g. H2S_S32_to_HS_S32)
                            if (t1 in (iso2_name, sp2)) and (t2 in (iso1_name, sp1)):
                                alpha_val = float(v_a)
                                break
                            elif (t1 in (iso1_name, sp1)) and (t2 in (iso2_name, sp2)):
                                alpha_val = 1.0 / float(v_a)
                                break
                        else:
                            # Fallback generic key
                            alpha_val = float(v_a)
                            break
                elif isinstance(alpha_entry, (int, float)):
                    alpha_val = float(alpha_entry)

                if alpha_val is None:
                    continue

                iso1_val = partition_equilibrium_isotope(prim_iso_val, f1, f2, alpha_val)
                iso2_val = np.maximum(prim_iso_val - iso1_val, 0.0)

                if iso1_name:
                    target1 = getattr(c, iso1_name, None)
                    if target1 is not None and hasattr(target1, "setValue"):
                        target1.setValue(iso1_val)
                    elif target1 is not None and hasattr(target1, "__setitem__"):
                        target1[:] = iso1_val
                    else:
                        setattr(c, iso1_name, iso1_val)

                if iso2_name:
                    target2 = getattr(c, iso2_name, None)
                    if target2 is not None and hasattr(target2, "setValue"):
                        target2.setValue(iso2_val)
                    elif target2 is not None and hasattr(target2, "__setitem__"):
                        target2[:] = iso2_val
                    else:
                        setattr(c, iso2_name, iso2_val)


def compute_porosity_profile(
    z: Any,
    phi_top: float,
    phi_bottom: float,
    z_half: float | str | None = None,
    z_decay: float | str | None = None,
) -> np.ndarray:
    """Calculate exponential sediment porosity profile with depth.

    Porosity decreases exponentially from phi_top at the sediment-water interface (z=0)
    towards an asymptotic baseline phi_bottom at depth:
    ``phi(z) = phi_bottom + (phi_top - phi_bottom) * exp(-z / z_decay)``

    Parameters
    ----------
    z : array-like
        Sediment depth coordinates [m].
    phi_top : float
        Porosity at the sediment-water interface (z=0).
    phi_bottom : float
        Asymptotic porosity at depth (z -> infinity).
    z_half : float or str, optional
        Depth at which porosity has dropped by half towards baseline,
        i.e. phi(z_half) = phi_bottom + (phi_top - phi_bottom) / 2.
        Related to decay depth by: z_decay = z_half / ln(2).
    z_decay : float or str, optional
        e-folding attenuation depth: z_decay = 1 / lambda.

    Returns
    -------
    np.ndarray
        Porosity profile across depth coordinates z.

    """
    import pint
    ureg = pint.UnitRegistry()

    def _to_meters(val):
        if val is None:
            return None
        if isinstance(val, str):
            try:
                return ureg.Quantity(val).to("meter").magnitude
            except Exception as exc:
                from mantis.errors import UnitParseError

                raise UnitParseError(
                    f"Invalid length unit in '{val}' (expected length unit, e.g. 'mm', 'cm', 'm'): {exc}",
                    context="porosity profile",
                ) from exc
        return float(val)

    zh_m = _to_meters(z_half)
    zd_m = _to_meters(z_decay)

    if zh_m is not None:
        zd_m = zh_m / np.log(2.0)
    elif zd_m is None:
        raise ValueError("Either 'z_half' or 'z_decay' must be specified.")

    z_arr = np.asarray(z.value if hasattr(z, "value") else z, dtype=np.float64)
    return float(phi_bottom) + (float(phi_top) - float(phi_bottom)) * np.exp(-z_arr / zd_m)


def compute_sediment_age(
    z: Any,
    w: float | np.ndarray,
    phi: Any = None,
    Db: Any = None,
) -> np.ndarray:
    """Calculate steady-state mean sediment age profile A(z) [yr].

    Solves the 1D advective-diffusive aging equation for solid sediment particles:
    ``d/dz [ -(1 - phi) * Db * dA/dz + (1 - phi) * vs * A ] = 1 - phi``

    Physical considerations:

    - Bioturbation (Db) mixes solid sediment grains, broadening particle age distributions.
    - Bioirrigation affects only dissolved solute flushing and does not alter solid particle age.
    - If Db is None or 0, evaluates pure advective burial.
    - Compaction is incorporated through the solid volume fraction (1 - phi).

    Parameters
    ----------
    z : array-like
        Sediment depth coordinates [m] or [cm].
    w : float or array-like
        Solid sediment burial velocity vs(z) [depth_unit / yr].
    phi : float or array-like, optional
        Sediment porosity profile. If None, porosity is assumed uniform (no compaction).
    Db : float or array-like, optional
        Bioturbation biodiffusion coefficient profile [depth_unit^2 / yr].
        If None or all zero, evaluates the unmixed advective integral.

    Returns
    -------
    np.ndarray
        Mean sediment age profile A(z) in [yr].

    """
    z_arr = np.asarray(z.value if hasattr(z, "value") else z, dtype=np.float64)
    N = len(z_arr)
    if N < 2:
        return np.zeros_like(z_arr)

    vs = np.asarray(w.value if hasattr(w, "value") else w, dtype=np.float64) if np.ndim(w) > 0 else np.full(N, float(w), dtype=np.float64)
    phi_raw = phi.value if hasattr(phi, "value") else phi
    phi_arr = np.asarray(phi_raw, dtype=np.float64) if phi_raw is not None else np.zeros(N)
    phis = np.maximum(1.0 - phi_arr, 1e-6)

    dz = np.diff(z_arr)

    # If Db is None or all zero: pure advective integration
    if Db is None:
        has_db = False
    else:
        Db_raw = Db.value if hasattr(Db, "value") else Db
        Db_arr = np.asarray(Db_raw, dtype=np.float64) if np.ndim(Db_raw) > 0 else np.full(N, float(Db_raw), dtype=np.float64)
        has_db = bool(np.any(Db_arr > 1e-20))

    if not has_db:
        age = np.zeros(N, dtype=np.float64)
        inv_v = 1.0 / np.maximum(vs, 1e-20)
        inv_v_mid = 0.5 * (inv_v[:-1] + inv_v[1:])
        age[1:] = np.cumsum(inv_v_mid * dz)
        return age

    # Cell control widths h
    h = np.zeros(N, dtype=np.float64)
    h[0] = 0.5 * dz[0]
    h[-1] = 0.5 * dz[-1]
    h[1:-1] = 0.5 * (dz[:-1] + dz[1:])

    # Face properties
    phis_f = 0.5 * (phis[:-1] + phis[1:])
    Db_f = 0.5 * (Db_arr[:-1] + Db_arr[1:])
    vs_f = 0.5 * (vs[:-1] + vs[1:])

    d_f = phis_f * Db_f / dz
    v_f = phis_f * vs_f

    # Tridiagonal system: diag_l (subdiagonal), diag_m (main), diag_u (superdiagonal)
    diag_l = np.zeros(N - 1, dtype=np.float64)
    diag_m = np.zeros(N, dtype=np.float64)
    diag_u = np.zeros(N - 1, dtype=np.float64)
    rhs = np.zeros(N, dtype=np.float64)

    # Top boundary i=0: zero incoming age flux
    diag_m[0] = -(d_f[0] + v_f[0])
    diag_u[0] = d_f[0]
    rhs[0] = -phis[0] * h[0]

    # Interior cells i=1..N-2
    for i in range(1, N - 1):
        diag_l[i - 1] = d_f[i - 1] + v_f[i - 1]
        diag_m[i] = -(d_f[i - 1] + d_f[i] + v_f[i])
        diag_u[i] = d_f[i]
        rhs[i] = -phis[i] * h[i]

    # Bottom boundary i=N-1: dA/dz = 1 / vs
    diag_l[N - 2] = -1.0 / dz[-1]
    diag_m[N - 1] = 1.0 / dz[-1]
    rhs[N - 1] = 1.0 / np.maximum(vs[-1], 1e-20)

    # Solve tridiagonal system using Thomas algorithm
    c_prime = np.zeros(N - 1, dtype=np.float64)
    d_prime = np.zeros(N, dtype=np.float64)

    c_prime[0] = diag_u[0] / diag_m[0]
    d_prime[0] = rhs[0] / diag_m[0]

    for i in range(1, N - 1):
        denom = diag_m[i] - diag_l[i - 1] * c_prime[i - 1]
        c_prime[i] = diag_u[i] / denom
        d_prime[i] = (rhs[i] - diag_l[i - 1] * d_prime[i - 1]) / denom

    denom_end = diag_m[N - 1] - diag_l[N - 2] * c_prime[N - 2]
    d_prime[N - 1] = (rhs[N - 1] - diag_l[N - 2] * d_prime[N - 2]) / denom_end

    age = np.zeros(N, dtype=np.float64)
    age[N - 1] = d_prime[N - 1]
    for i in range(N - 2, -1, -1):
        age[i] = d_prime[i] - c_prime[i] * age[i + 1]

    return np.maximum(age, 0.0)


def compute_age_coupled_porosity(
    age_sec: np.ndarray,
    phi_top: float,
    phi_bottom: float,
    tau_comp_sec: float,
) -> np.ndarray:
    """Compute sediment porosity from mean particle age ``age_sec`` [s]."""
    tau_eff = max(float(tau_comp_sec), 1e-30)
    age_arr = np.maximum(np.asarray(age_sec, dtype=np.float64), 0.0)
    return float(phi_bottom) + (float(phi_top) - float(phi_bottom)) * np.exp(-age_arr / tau_eff)


def step_sediment_age(
    age_old: np.ndarray,
    z: np.ndarray,
    dx: np.ndarray,
    phi_old: np.ndarray,
    phi_new: np.ndarray,
    F_solid_faces: np.ndarray,
    Db: float | np.ndarray | None,
    dt: float | None,
) -> np.ndarray:
    """Advance mean sediment age [s] over ``dt`` (or solve steady state when ``dt is None``)."""
    from scipy.linalg import solve_banded

    z_arr = np.asarray(z, dtype=np.float64).ravel()
    dx_arr = np.asarray(dx, dtype=np.float64).ravel()
    N = len(z_arr)
    phis_old = np.maximum(1.0 - np.asarray(phi_old, dtype=np.float64).ravel(), 1e-6)
    phis_new = np.maximum(1.0 - np.asarray(phi_new, dtype=np.float64).ravel(), 1e-6)
    age_prev = np.asarray(age_old, dtype=np.float64).ravel()

    if N == 1:
        f_bot = float(F_solid_faces[-1])
        if dt is None:
            denom = max(f_bot, 1e-30)
            return np.array([max(0.0, phis_new[0] * dx_arr[0] / denom)], dtype=np.float64)
        stor = phis_new[0] * dx_arr[0] / dt
        rhs0 = phis_new[0] * dx_arr[0] + (phis_old[0] * dx_arr[0] / dt) * age_prev[0]
        return np.array([max(0.0, rhs0 / max(stor + f_bot, 1e-30))], dtype=np.float64)

    if Db is None:
        Db_arr = np.zeros(N, dtype=np.float64)
    else:
        Db_raw = getattr(Db, "value", Db)
        Db_arr = np.asarray(Db_raw, dtype=np.float64)
        if Db_arr.ndim == 0:
            Db_arr = np.full(N, float(Db_arr), dtype=np.float64)
        else:
            Db_arr = Db_arr.ravel()

    both_pos = (Db_arr[:-1] > 1e-30) & (Db_arr[1:] > 1e-30)
    Db_face = np.zeros(N - 1, dtype=np.float64)
    if np.any(both_pos):
        Db_face[both_pos] = 2.0 / (1.0 / Db_arr[:-1][both_pos] + 1.0 / Db_arr[1:][both_pos])

    phis_face = 0.5 * (phis_new[:-1] + phis_new[1:])
    d_centers = z_arr[1:] - z_arr[:-1]
    G = (phis_face * Db_face) / np.maximum(d_centers, 1e-30)
    F_face = np.asarray(F_solid_faces[1:-1], dtype=np.float64)
    Pe = F_face / np.maximum(G, 1e-30)
    A_pe = np.where(G > 1e-30, np.maximum(0.0, (1.0 - 0.1 * np.abs(Pe)) ** 5), 0.0)
    a_E = G * A_pe + np.maximum(F_face, 0.0)
    a_W = G * A_pe + np.maximum(-F_face, 0.0)

    ab = np.zeros((3, N), dtype=np.float64)
    ab[0, 1:] = -a_W
    ab[2, :-1] = -a_E
    ab[1, 0] = a_E[0]
    if N > 2:
        ab[1, 1:-1] = a_W[:-1] + a_E[1:]
    f_bot = float(F_solid_faces[-1])
    if dt is None:
        f_bot = max(f_bot, 1e-30)
    ab[1, -1] = a_W[-1] + f_bot

    rhs = phis_new * dx_arr
    if dt is not None:
        ab[1, :] += phis_new * dx_arr / dt
        rhs = rhs + (phis_old * dx_arr / dt) * age_prev

    age_new = solve_banded((1, 1), ab, rhs)
    return np.maximum(age_new, 0.0)


def solve_steady_age_porosity(
    z: np.ndarray,
    dx: np.ndarray,
    w_inf: float,
    phi_top: float,
    phi_bottom: float,
    tau_comp_sec: float,
    Db: float | np.ndarray | None = None,
    advection: float = 0.0,
    max_iter: int = 30,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve self-consistent steady-state ``(age_sec, phi)`` for age-coupled compaction."""
    N = len(z)
    phi = np.full(N, 0.5 * (float(phi_top) + float(phi_bottom)), dtype=np.float64)
    age_sec = np.zeros(N, dtype=np.float64)
    dx_arr = np.asarray(dx, dtype=np.float64).ravel()

    for _ in range(max_iter):
        _, F_solid, _, _ = compute_compaction_face_fluxes(
            w_inf, advection, phi, dphi_dt=None, dx=dx_arr
        )
        age_sec = step_sediment_age(
            age_sec, z, dx_arr, phi, phi, F_solid, Db, dt=None
        )
        phi_next = compute_age_coupled_porosity(age_sec, phi_top, phi_bottom, tau_comp_sec)
        if float(np.max(np.abs(phi_next - phi))) < tol:
            phi = phi_next
            break
        phi = phi_next

    return age_sec, phi


def advance_age_coupled_porosity(
    age_old: np.ndarray,
    phi_old: np.ndarray,
    z: np.ndarray,
    dx: np.ndarray,
    w_inf: float,
    phi_top: float,
    phi_bottom: float,
    tau_comp_sec: float,
    dt: float,
    Db: float | np.ndarray | None = None,
    advection: float = 0.0,
    max_iter: int = 12,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance coupled ``(age_sec, phi, dphi_dt)`` implicitly over one time step ``dt``."""
    dx_arr = np.asarray(dx, dtype=np.float64).ravel()
    phi_prev = np.asarray(phi_old, dtype=np.float64).ravel()
    age_prev = np.asarray(age_old, dtype=np.float64).ravel()
    phi_curr = phi_prev.copy()
    age_curr = age_prev.copy()

    for _ in range(max_iter):
        dphi_dt = (phi_curr - phi_prev) / dt
        _, F_solid, _, _ = compute_compaction_face_fluxes(
            w_inf, advection, phi_curr, dphi_dt=dphi_dt, dx=dx_arr
        )
        age_curr = step_sediment_age(
            age_prev, z, dx_arr, phi_prev, phi_curr, F_solid, Db, dt=dt
        )
        phi_next = compute_age_coupled_porosity(age_curr, phi_top, phi_bottom, tau_comp_sec)
        if float(np.max(np.abs(phi_next - phi_curr))) < tol:
            phi_curr = phi_next
            break
        phi_curr = phi_next

    dphi_dt = (phi_curr - phi_prev) / dt
    return age_curr, phi_curr, dphi_dt


def compute_apparent_rate_constant(
    age: Any,
    a0: float = 1.0,
    a: float = 0.21,
    b: float = 1.22,
) -> np.ndarray:
    """Compute Middelburg power-law organic matter degradation rate constant [1/s].

    k_POC(age) = a * (age + a0)**(-b) [yr^-1] converted to SI [s^-1].

    Parameters
    ----------
    age : array-like or float
        Sediment age in [yr].
    a0 : float, default 1.0
        Initial sediment age offset [yr] at sediment-water interface.
    a : float, default 0.21
        Middelburg scaling parameter [yr^-1].
    b : float, default 1.22
        Middelburg decay exponent.

    Returns
    -------
    np.ndarray
        Apparent degradation rate constant profile in SI units [1/s].

    """
    age_arr = np.asarray(age.value if hasattr(age, "value") else age, dtype=np.float64)
    sec_per_yr = 365.25 * 86400.0
    return (float(a) * (age_arr + float(a0)) ** (-float(b))) / sec_per_yr


class AgeProfile:
    """Represents a sediment-age dependent profile for reaction rate constants."""

    def __init__(
        self,
        mode: str = "relative",
        a0: float = 1.0,
        a: float = 0.21,
        b: float = 1.22,
        z: Any = None,
        w: Any = None,
        phi: Any = None,
        Db: Any = None,
    ):
        self.mode = mode.lower()
        self.a0 = float(a0)
        self.a = float(a)
        self.b = float(b)
        self.z = z
        self.w = w
        self.phi = phi
        self.Db = Db
        self._cached_profile: np.ndarray | None = None

    def evaluate(
        self,
        z: Any = None,
        w: Any = None,
        phi: Any = None,
        Db: Any = None,
    ) -> np.ndarray:
        """Evaluate the age profile on the given grid coordinates and transport parameters."""
        z_use = z if z is not None else self.z
        w_use = w if w is not None else self.w
        phi_use = phi if phi is not None else self.phi
        Db_use = Db if Db is not None else self.Db

        if z_use is None or w_use is None:
            raise ValueError(
                "Cannot evaluate AgeProfile without sediment depth coordinates 'z' and burial velocity 'w'."
            )

        # Convert w to yr^-1 or m/yr if passed in m/s
        sec_per_yr = 365.25 * 86400.0
        w_val = w_use.value if hasattr(w_use, "value") else w_use
        if np.ndim(w_val) == 0 and float(w_val) < 1e-4:
            w_use = float(w_val) * sec_per_yr
        elif hasattr(w_val, "__iter__") and np.any(np.asarray(w_val) < 1e-4):
            w_use = np.asarray(w_val) * sec_per_yr

        if Db_use is not None:
            Db_val = Db_use.value if hasattr(Db_use, "value") else Db_use
            if np.ndim(Db_val) == 0 and float(Db_val) < 1e-6:
                Db_use = float(Db_val) * sec_per_yr
            elif hasattr(Db_val, "__iter__") and np.any(np.asarray(Db_val) < 1e-6):
                Db_use = np.asarray(Db_val) * sec_per_yr

        age_yr = compute_sediment_age(z_use, w=w_use, phi=phi_use, Db=Db_use)

        if self.mode == "relative":
            # Dimensionless scaling factor: ((age + a0) / a0)^(-b). At surface age=0, factor is 1.0.
            return ((age_yr + self.a0) / self.a0) ** (-self.b)
        elif self.mode == "direct":
            # Direct Middelburg apparent rate in SI [1/s]
            return compute_apparent_rate_constant(age_yr, a0=self.a0, a=self.a, b=self.b)
        else:
            raise ValueError(f"Unknown sed_age mode: '{self.mode}'. Must be 'relative' or 'direct'.")

    def __mul__(self, other: Any) -> AgeScaledExpression:
        """Scale this age profile by ``other``."""
        return AgeScaledExpression(self, other)

    def __rmul__(self, other: Any) -> AgeScaledExpression:
        """Right-scale this age profile by ``other``."""
        return AgeScaledExpression(self, other)

    def __repr__(self) -> str:
        """Return a developer-readable representation of this profile."""
        return f"sed_age(mode={self.mode!r}, a0={self.a0}, a={self.a}, b={self.b})"


class AgeScaledExpression:
    """Represents an expression combining an AgeProfile with a rate or unit string."""

    def __init__(self, age_profile: AgeProfile, factor: Any):
        self.age_profile = age_profile
        self.factor = factor

    def evaluate(self, z: Any = None, w: Any = None, phi: Any = None, Db: Any = None) -> np.ndarray:
        """Evaluate the scaled age-profile expression in SI base units."""
        import pint

        ureg = pint.UnitRegistry()
        age_arr = self.age_profile.evaluate(z=z, w=w, phi=phi, Db=Db)
        if isinstance(self.factor, (int, float)):
            return age_arr * float(self.factor)
        elif isinstance(self.factor, str):
            try:
                base_mag = ureg.Quantity(self.factor).to_base_units().magnitude
            except Exception as exc:
                from mantis.errors import UnitParseError

                raise UnitParseError(
                    f"Cannot parse/convert unit in AgeScaledExpression factor '{self.factor}': {exc}",
                    context="AgeScaledExpression",
                ) from exc
            return age_arr * float(base_mag)
        else:
            raise TypeError(f"Unsupported factor type in AgeScaledExpression: {type(self.factor)}")

    def __repr__(self) -> str:
        """Return a developer-readable representation of this expression."""
        return f"{self.factor} * {self.age_profile!r}"


class CellProfile:
    """Represents a depth-dependent live microbial cell abundance scaling profile X(z).

    Supports multi-order-of-magnitude downcore decline of active cells:

    - ``mode="power_law"``: ``X0 * ((z + z0) / z0) ** (-b)`` (value ``X0`` at ``z = 0``)
    - ``mode="exponential"``: ``X0 * exp(-z / z_decay)`` (value ``X0`` at ``z = 0``)
    """

    def __init__(
        self,
        mode: str = "power_law",
        X0: float = 1.0,
        z0: float = 0.01,
        b: float = 1.0,
        z_decay: float = 0.1,
        z: Any = None,
    ):
        self.mode = mode.lower().strip()
        self.X0 = float(X0)
        self.z0 = float(z0)
        self.b = float(b)
        self.z_decay = float(z_decay)
        self.z = z

    def evaluate(self, z: Any = None) -> np.ndarray:
        """Evaluate the live-cell profile on grid coordinates ``z`` (in meters)."""
        z_use = z if z is not None else self.z
        if z_use is None:
            raise ValueError("Cannot evaluate CellProfile without sediment depth coordinates 'z'.")
        z_arr = np.maximum(np.asarray(z_use, dtype=np.float64), 0.0)
        if self.mode == "power_law":
            if self.z0 <= 0.0:
                raise ValueError("CellProfile 'z0' must be > 0 for power_law mode.")
            return self.X0 * ((z_arr + self.z0) / self.z0) ** (-self.b)
        elif self.mode == "exponential":
            if self.z_decay <= 0.0:
                raise ValueError("CellProfile 'z_decay' must be > 0 for exponential mode.")
            return self.X0 * np.exp(-z_arr / self.z_decay)
        else:
            raise ValueError(f"Unknown CellProfile mode: '{self.mode}'. Expected 'power_law' or 'exponential'.")

    def __mul__(self, other: Any) -> CellScaledExpression:
        """Scale this cell profile by ``other``."""
        return CellScaledExpression(self, other)

    def __rmul__(self, other: Any) -> CellScaledExpression:
        """Right-scale this cell profile by ``other``."""
        return CellScaledExpression(self, other)

    def __repr__(self) -> str:
        """Return a developer-readable representation of this profile."""
        return f"CellProfile(mode={self.mode!r}, X0={self.X0}, z0={self.z0}, b={self.b})"


class CellScaledExpression:
    """Combines a CellProfile with a cell-specific rate constant or unit string."""

    def __init__(self, cell_profile: CellProfile, factor: Any):
        self.cell_profile = cell_profile
        self.factor = factor

    def evaluate(self, z: Any = None) -> np.ndarray:
        """Evaluate the scaled live-cell profile expression in SI base units."""
        import pint

        ureg = pint.UnitRegistry()
        cell_arr = self.cell_profile.evaluate(z=z)
        if isinstance(self.factor, (int, float)):
            return cell_arr * float(self.factor)
        elif isinstance(self.factor, str):
            base_mag = ureg.Quantity(self.factor).to_base_units().magnitude
            return cell_arr * float(base_mag)
        raise TypeError(f"Unsupported factor type in CellScaledExpression: {type(self.factor)}")

    def __repr__(self) -> str:
        """Return a developer-readable representation of this expression."""
        return f"{self.factor} * {self.cell_profile!r}"


def cell_abundance(
    mode: str = "power_law",
    X0: float = 1.0,
    z0: float = 0.01,
    b: float = 1.0,
    z_decay: float = 0.1,
    z: Any = None,
) -> CellProfile:
    """Create a depth-dependent live-cell abundance profile for scaling V_max(z)."""
    return CellProfile(mode=mode, X0=X0, z0=z0, b=b, z_decay=z_decay, z=z)


class _ActiveAgeContext:
    """Thread/module context holding the latest defined sed_age instance."""

    last_profile: AgeProfile | None = None


def sed_age(
    mode: str = "relative",
    a0: float = 1.0,
    a: float = 0.21,
    b: float = 1.22,
    z: Any = None,
    w: Any = None,
    phi: Any = None,
    Db: Any = None,
) -> AgeProfile:
    """Create a sediment-age dependent profile for organic matter reaction rate constants.

    Supports two operation modes:

    * mode="relative": Dimensionless attenuation factor ((age + a0) / a0)**(-b) with surface value 1.0.
    * ``mode="direct"``: Direct Middelburg apparent degradation rate constant [1/s]: ``a * (age + a0)**(-b) / (365.25 * 86400.0)``.

    Parameters
    ----------
    mode : {"relative", "direct"}, default "relative"
        Scaling mode.
    a0 : float, default 1.0
        Initial sediment age offset [yr] at surface.
    a : float, default 0.21
        Middelburg scaling parameter [yr^-1].
    b : float, default 1.22
        Middelburg decay exponent.
    z : array-like, optional
        Sediment depth coordinates.
    w : float or array-like, optional
        Sediment burial velocity.
    phi : float or array-like, optional
        Porosity profile.
    Db : float or array-like, optional
        Bioturbation biodiffusion coefficient.

    Returns
    -------
    AgeProfile
        A profile proxy that scales reaction rate constants with depth/age.

    """
    profile = AgeProfile(mode=mode, a0=a0, a=a, b=b, z=z, w=w, phi=phi, Db=Db)
    _ActiveAgeContext.last_profile = profile
    return profile


def _find_constant_location(
    key: str, filename: str | Any = None, calling_frame: Any = None
) -> tuple[str | None, int | None]:
    """Find the source file name and line number where constant key was defined."""
    import ast
    import inspect
    from pathlib import Path

    cand_path: Path | None = None
    frame_lineno: int | None = None

    if filename is not None:
        p = Path(str(filename))
        if p.exists():
            cand_path = p

    if cand_path is None:
        frame = calling_frame or inspect.currentframe()
        while frame:
            fn = frame.f_code.co_filename
            if fn and not fn.endswith("diff_lib.py") and fn != "<string>":
                p = Path(fn)
                if p.exists():
                    cand_path = p
                    frame_lineno = frame.f_lineno
                    break
            frame = frame.f_back

    if cand_path and cand_path.exists():
        try:
            tree = ast.parse(cand_path.read_text(encoding="utf-8", errors="ignore"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Dict):
                    for k in node.keys:
                        if isinstance(k, ast.Constant) and k.value == key:
                            return str(cand_path), getattr(k, "lineno", None)
        except Exception:
            pass
        return str(cand_path), frame_lineno

    return None, frame_lineno


def convert_reaction_constants(
    constants: dict,
    k_values: dict | Any = None,
    filename: str | Any = None,
    mp: Any = None,
) -> dict:
    """Convert a dictionary of reaction constants with units into model SI base units.

    Each constant value may be a string parsable by pint (e.g. ``'10 1/year'``,
    ``'1e-3 dimensionless'``, ``'0.9 umol/cm^3'``, ``'age * 0.01 1/year'``), an
    :class:`AgeProfile` / :class:`AgeScaledExpression`, a :class:`CellProfile` /
    :class:`CellScaledExpression`, a ``callable(z)``, a ``numpy.ndarray``, or a
    numeric scalar. When ``mp`` lacks ``z`` (or ``w`` for age profiles), profile
    objects are stored for deferred evaluation. Converts directly to SI base
    units (meter, second, mole).

    Parameters
    ----------
    constants : dict
        Mapping from constant name to unit string, profile/expression, callable,
        array, or numeric value.
    k_values : dict, optional
        Target dictionary or data_container to populate. If None, a new dict is returned.
    filename : str or Path, optional
        Source file path for error reporting.
    mp : Any, optional
        Model parameters container supplying grid coordinates ``z``, burial
        velocity ``w``, porosity ``phi``, and bioturbation ``Db`` when evaluating
        age or cell profiles.

    Returns
    -------
    dict
        The populated ``k_values`` dictionary.

    Raises
    ------
    UnitParseError
        If pint cannot parse or convert a unit string (subclass of
        ``MantisError`` and ``ValueError``).
    InputFileError
        If a constant has an unsupported value type (subclass of ``MantisError``
        and ``ValueError``).

    """
    import inspect
    import re

    import pint

    ureg = pint.UnitRegistry()
    if k_values is None:
        k_values = {}

    calling_frame = inspect.currentframe()
    if calling_frame is not None:
        calling_frame = calling_frame.f_back

    # Helper to resolve mp context for age profiles
    def _eval_age_profile(ap: AgeProfile, factor_mag: float = 1.0) -> np.ndarray | AgeScaledExpression:
        z = getattr(mp, "z", None) if mp is not None else ap.z
        w = getattr(mp, "w", None) if mp is not None else ap.w
        phi = getattr(mp, "phi", None) if mp is not None else ap.phi
        Db = getattr(mp, "Db", None) if mp is not None else ap.Db
        if z is None or w is None:
            # Deferred evaluation placeholder or return AgeScaledExpression
            return AgeScaledExpression(ap, factor_mag)
        evaluated = ap.evaluate(z=z, w=w, phi=phi, Db=Db)
        return evaluated * factor_mag

    for k, v in constants.items():
        if isinstance(v, (int, float)):
            k_values[k] = float(v)
            continue
        elif isinstance(v, np.ndarray):
            k_values[k] = v
            continue
        elif isinstance(v, AgeProfile):
            k_values[k] = _eval_age_profile(v, factor_mag=1.0)
            continue
        elif isinstance(v, AgeScaledExpression):
            if isinstance(v.factor, str):
                try:
                    q = ureg.Quantity(v.factor)
                    f_mag = float(q.to_base_units().magnitude)
                except Exception as exc:
                    from mantis.errors import UnitParseError

                    filepath, lineno = _find_constant_location(k, filename, calling_frame)
                    raise UnitParseError(
                        f"Cannot parse/convert unit for reaction constant '{k}' with factor '{v.factor}': {exc}",
                        file_path=filepath,
                        line=lineno,
                        context=f"[{k}] reaction constant",
                    ) from exc
            else:
                f_mag = float(v.factor)
            k_values[k] = _eval_age_profile(v.age_profile, factor_mag=f_mag)
            continue

        elif isinstance(v, CellProfile):
            z = getattr(mp, "z", None) if mp is not None else v.z
            if z is None:
                k_values[k] = v
            else:
                k_values[k] = v.evaluate(z=z)
            continue
        elif isinstance(v, CellScaledExpression):
            if isinstance(v.factor, str):
                try:
                    q = ureg.Quantity(v.factor)
                    f_mag = float(q.to_base_units().magnitude)
                except Exception as exc:
                    from mantis.errors import UnitParseError

                    filepath, lineno = _find_constant_location(k, filename, calling_frame)
                    raise UnitParseError(
                        f"Cannot parse/convert unit for reaction constant '{k}' with factor '{v.factor}': {exc}",
                        file_path=filepath,
                        line=lineno,
                        context=f"[{k}] reaction constant",
                    ) from exc
            else:
                f_mag = float(v.factor)
            z = getattr(mp, "z", None) if mp is not None else v.cell_profile.z
            if z is None:
                k_values[k] = v
            else:
                k_values[k] = v.cell_profile.evaluate(z=z) * f_mag
            continue
        elif callable(v):
            z = getattr(mp, "z", None) if mp is not None else None
            if z is None:
                k_values[k] = v
            else:
                k_values[k] = np.asarray(v(z), dtype=np.float64)
            continue

        if not isinstance(v, str):
            from mantis.errors import InputFileError

            filepath, lineno = _find_constant_location(k, filename, calling_frame)
            raise InputFileError(
                f"Reaction constant '{k}' must be a string or number, got {type(v).__name__}.",
                file_path=filepath,
                line=lineno,
                context=f"[{k}] reaction constant",
            )

        # Check for sediment age expression in string e.g. "age * 0.01 1/year" or "0.01 1/year * age"
        if re.search(r"\bage\b", v):
            stripped = re.sub(r"\bage\s*\*\s*", "", v)
            stripped = re.sub(r"\s*\*\s*\bage\b", "", stripped).strip()
            if stripped == "age" or stripped == "":
                stripped = "1.0 dimensionless"

            try:
                q = ureg.Quantity(stripped)
                base_mag = float(q.to_base_units().magnitude)
            except Exception as exc:
                from mantis.errors import UnitParseError

                filepath, lineno = _find_constant_location(k, filename, calling_frame)
                raise UnitParseError(
                    f"Cannot parse/convert unit for reaction constant '{k}' with value '{v}': {exc}",
                    file_path=filepath,
                    line=lineno,
                    context=f"[{k}] reaction constant",
                ) from exc

            active_ap = _ActiveAgeContext.last_profile or AgeProfile(mode="relative")
            k_values[k] = _eval_age_profile(active_ap, factor_mag=base_mag)
            continue

        try:
            q = ureg.Quantity(v)
            base_q = q.to_base_units()
            k_values[k] = float(base_q.magnitude)
        except Exception as exc:
            from mantis.errors import UnitParseError

            filepath, lineno = _find_constant_location(k, filename, calling_frame)
            raise UnitParseError(
                f"Cannot parse/convert unit for reaction constant '{k}' with value '{v}': {exc}",
                file_path=filepath,
                line=lineno,
                context=f"[{k}] reaction constant",
            ) from exc

    return k_values
