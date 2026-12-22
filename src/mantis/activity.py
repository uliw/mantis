# Mantis-RTM: A Python library for reaction-transport modeling.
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
#
# Aqueous activity coefficient models (ideal, Davies, B-dot) and molality conversion.

"""Activity coefficient models (ideal, Davies, and B-dot) for aqueous speciation."""

from __future__ import annotations

from typing import Any

import numpy as np

from mantis.chemistry import parse_formula

VALID_ACTIVITY_MODELS = frozenset({"ideal", "davies", "b_dot"})

# Kielland / Truesdell-Jones ion-size parameters a_0 (Angstrom) for B-dot model
DEFAULT_ION_SIZES_A: dict[str, float] = {
    "H+": 9.0,
    "Hplus": 9.0,
    "OH-": 3.5,
    "OHminus": 3.5,
    "Na+": 4.0,
    "K+": 3.5,
    "NH4+": 2.5,
    "NH4": 2.5,
    "Mg2+": 8.0,
    "Mg^2+": 8.0,
    "Ca2+": 6.0,
    "Ca^2+": 6.0,
    "Fe2+": 6.0,
    "Fe^2+": 6.0,
    "Fe2_liq": 6.0,
    "Fe2_total": 6.0,
    "Mn2+": 6.0,
    "Mn^2+": 6.0,
    "Cl-": 3.5,
    "Cl": 3.5,
    "NO3-": 3.0,
    "NO3": 3.0,
    "NO2-": 3.0,
    "NO2": 3.0,
    "HCO3-": 4.5,
    "HCO3": 4.5,
    "CO3^2-": 4.5,
    "CO3": 4.5,
    "SO4^2-": 4.0,
    "SO4": 4.0,
    "HSO4-": 4.5,
    "HS-": 3.5,
    "HS": 3.5,
    "H2PO4-": 4.5,
    "HPO4^2-": 4.0,
    "PO4^3-": 4.0,
    "CH3COO-": 4.5,
    "Acetate-": 4.5,
    "Acetate": 4.5,
    "HCOO-": 3.5,
    "Formate-": 3.5,
}

# Neutral aqueous gases subject to Setchenow salting-out in saline porewater
NEUTRAL_GASES = frozenset({"CO2", "CH4", "H2", "O2", "N2", "H2S", "N2O", "NO", "CO", "C2H6", "C3H8"})


def seawater_ionic_strength(salinity_psu: float | np.ndarray) -> float | np.ndarray:
    """Estimate seawater/brine molal ionic strength I (mol/kg-H2O) from salinity (PSU)."""
    s = np.asarray(salinity_psu, dtype=np.float64)
    # Millero (1995): I = 19.924 * S / (1000 - 1.005 * S)
    res = np.where(s > 0.0, (19.924 * s) / np.maximum(1000.0 - 1.005 * s, 100.0), 0.0)
    return float(res) if np.ndim(salinity_psu) == 0 else res


def seawater_density_kg_m3(temp_c: float | np.ndarray, salinity_psu: float | np.ndarray) -> float | np.ndarray:
    """Compute 1-atm seawater density (kg/m^3) using UNESCO (Millero & Poisson, 1981)."""
    t = np.asarray(temp_c, dtype=np.float64)
    s = np.asarray(salinity_psu, dtype=np.float64)
    rho_w = (
        999.842594
        + 6.793952e-2 * t
        - 9.095290e-3 * t**2
        + 1.001685e-4 * t**3
        - 1.120083e-6 * t**4
        + 6.536332e-9 * t**5
    )
    A = 8.24493e-1 - 4.0899e-3 * t + 7.6438e-5 * t**2 - 8.2467e-7 * t**3 + 5.3875e-9 * t**4
    B = -5.72466e-3 + 1.0227e-4 * t - 1.6546e-6 * t**2
    C = 4.8314e-4
    rho = rho_w + A * s + B * (s ** 1.5) + C * (s ** 2)
    return float(rho) if np.ndim(temp_c) == 0 and np.ndim(salinity_psu) == 0 else rho


def conc_to_molality_factor(temp_c: float | np.ndarray, salinity_psu: float | np.ndarray) -> float | np.ndarray:
    """Return factor F such that molality (mol/kg-H2O) = F * conc (mol/m^3 = mmol/L)."""
    rho = seawater_density_kg_m3(temp_c, salinity_psu)
    s = np.asarray(salinity_psu, dtype=np.float64)
    # kg_H2O per m^3 of solution = rho * (1 - 0.001005 * S)
    kg_h2o_per_m3 = np.maximum(rho * (1.0 - 0.001005 * s), 100.0)
    fac = 1.0 / kg_h2o_per_m3
    return float(fac) if np.ndim(temp_c) == 0 and np.ndim(salinity_psu) == 0 else fac


def water_activity(salinity_psu: float | np.ndarray) -> float | np.ndarray:
    """Estimate H2O activity a_w from salinity (PSU) via seawater osmotic relation."""
    s = np.asarray(salinity_psu, dtype=np.float64)
    # Robinson & Stokes / Millero osmotic approximation: a_w ~ 1 - 0.000537 * S
    aw = np.clip(1.0 - 0.000537 * s, 0.1, 1.0)
    return float(aw) if np.ndim(salinity_psu) == 0 else aw


def debye_huckel_AB(temp_c: float | np.ndarray) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Return Debye-Huckel A_gamma (kg^0.5/mol^0.5) and B_gamma (kg^0.5/(mol^0.5 * Angstrom))."""
    t = np.asarray(temp_c, dtype=np.float64)
    # Polynomial fits to Helgeson & Kirkham (1974) / PHREEQC along P_SAT (0-200 C):
    # At 25 C: A = 0.5092, B = 0.3283 (when a_0 is in Angstrom)
    A = 0.4918 + 6.614e-4 * t + 3.86e-6 * t**2
    B = 0.3247 + 1.42e-4 * t + 2.5e-7 * t**2
    if np.ndim(temp_c) == 0:
        return float(A), float(B)
    return A, B


def b_dot_parameter(temp_c: float | np.ndarray) -> float | np.ndarray:
    """Return Helgeson (1969) B_dot parameter for NaCl-dominated electrolytes (kg/mol)."""
    t = np.asarray(temp_c, dtype=np.float64)
    # Smooth fit: ~0.037 at 0 C, 0.041 at 25 C, 0.046 at 100 C, 0.043 at 200 C
    bd = 0.0374 + 1.8e-4 * t - 7.5e-7 * t**2
    return float(bd) if np.ndim(temp_c) == 0 else bd


def compute_activity_coefficient(
    charge: float,
    temp_c: float | np.ndarray,
    ionic_strength: float | np.ndarray,
    model: str = "b_dot",
    ion_size_a: float = 4.0,
    is_neutral_gas: bool = False,
) -> float | np.ndarray:
    """Compute molal activity coefficient gamma_i for an aqueous species."""
    m = str(model).lower().strip()
    if m not in VALID_ACTIVITY_MODELS:
        raise ValueError(f"Unknown activity_model '{model}'. Expected one of {sorted(VALID_ACTIVITY_MODELS)}.")

    ionic_str = np.maximum(np.asarray(ionic_strength, dtype=np.float64), 0.0)
    if m == "ideal" or np.all(ionic_str <= 0.0):
        out = np.ones_like(ionic_str, dtype=np.float64)
        return float(out) if np.ndim(temp_c) == 0 and np.ndim(ionic_strength) == 0 else out

    z = float(charge)
    sqrt_i = np.sqrt(ionic_str)
    A, B = debye_huckel_AB(temp_c)

    if abs(z) < 1e-9:
        if m == "b_dot" and is_neutral_gas:
            # Setchenow salting-out k_s ~ 0.10 kg/mol for neutral dissolved gases
            log_g = 0.10 * ionic_str
        else:
            log_g = np.zeros_like(ionic_str, dtype=np.float64)
    elif m == "davies":
        log_g = -A * (z ** 2) * (sqrt_i / (1.0 + sqrt_i) - 0.3 * ionic_str)
    else:  # b_dot
        bd = b_dot_parameter(temp_c)
        log_g = -(A * (z ** 2) * sqrt_i) / (1.0 + ion_size_a * B * sqrt_i) + bd * ionic_str

    gamma = 10.0 ** log_g
    return float(gamma) if np.ndim(temp_c) == 0 and np.ndim(ionic_strength) == 0 else gamma


def get_species_activity_factor(
    sp_name: str,
    species_defs: dict[str, Any] | None,
    temp_c: float | np.ndarray,
    salinity_psu: float | np.ndarray,
    activity_model: str = "b_dot",
    phase: str = "liquid",
) -> float | np.ndarray:
    """Return total multiplier converting Mantis concentration (mol/m^3) to activity (mol/kg-H2O).

    For solid phases, returns 1.0 (pure solid activity = 1).
    For H2O, returns water_activity(salinity_psu).
    For aqueous solutes, returns gamma_i * conc_to_molality_factor(T, S).
    """
    if phase == "solid":
        return 1.0
    if sp_name in ("H2O", "H2O(l)"):
        return water_activity(salinity_psu)

    sp_meta = (species_defs or {}).get(sp_name, {})
    formula_str = str(sp_meta.get("formula", sp_name)) if isinstance(sp_meta, dict) else sp_name

    charge = 0.0
    is_gas = False
    try:
        chem = parse_formula(formula_str)
        charge = chem.charge
        if abs(charge) < 1e-9 and chem.raw in NEUTRAL_GASES:
            is_gas = True
    except Exception:
        if sp_name in NEUTRAL_GASES:
            is_gas = True

    ion_a = float(
        sp_meta.get("ion_size", DEFAULT_ION_SIZES_A.get(sp_name, DEFAULT_ION_SIZES_A.get(formula_str, 4.0)))
        if isinstance(sp_meta, dict)
        else DEFAULT_ION_SIZES_A.get(sp_name, 4.0)
    )

    ionic_str = seawater_ionic_strength(salinity_psu)
    gamma = compute_activity_coefficient(
        charge=charge,
        temp_c=temp_c,
        ionic_strength=ionic_str,
        model=activity_model,
        ion_size_a=ion_a,
        is_neutral_gas=is_gas,
    )
    mol_fac = conc_to_molality_factor(temp_c, salinity_psu)
    return gamma * mol_fac
