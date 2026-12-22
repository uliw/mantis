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

"""Marine carbonate system thermodynamics and chemical speciation.

Thermodynamic equilibrium calculations for the marine carbonate system as a function
of temperature, salinity, and hydrostatic pressure.

Formulations and Citations
--------------------------
1. Carbonic Acid Dissociation Constants (K1, K2):
   Lueker, T. J., Dickson, A. G., and Keeling, C. D. (2000). Ocean pCO2 calculated from
   dissolved inorganic carbon, alkalinity, and equations for K1 and K2: validation based
   on laboratory measurements of CO2 in gas and seawater at equilibrium.
   Marine Chemistry, 70(1-3), 105-119.
   (Refit of Mehrbach et al. 1973 onto the Total pH scale).

2. Calcite Stoichiometric Solubility Product (K'sp_calcite):
   Mucci, A. (1983). The solubility of calcite and aragonite in seawater at various
   salinities and temperatures, and at one atmosphere total pressure.
   American Journal of Science, 283(7), 780-799.

3. Hydrostatic Pressure Corrections (K1, K2, K'sp):
   Millero, F. J. (1995). Thermodynamics of the carbon dioxide system in the oceans.
   Geochimica et Cosmochimica Acta, 59(4), 661-677.
   Ingle, S. E. (1975). Solubility of calcite in the ocean.
   Marine Chemistry, 3(4), 301-319.
   Millero, F. J. (1979). The thermodynamics of the carbonate system in seawater.
   Geochimica et Cosmochimica Acta, 43(10), 1651-1661.

4. Seawater Density (rho_sw):
   Millero, F. J., and Poisson, A. (1981). International one-atmosphere equation of
   state of seawater. Deep Sea Research Part A, 28(6), 625-629.
   (UNESCO 1981 equation of state).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

# Universal gas constant in cm^3 * bar / (mol * K)
# R = 8.314462618 J / (mol * K) = 83.14462618 cm^3 * bar / (mol * K)
R_GAS_BAR = 83.1446261815324


def _maybe_scalar(val: Any) -> float | np.ndarray:
    """Return a Python float for 0-D inputs, or a float64 ndarray for array inputs."""
    arr = np.asarray(val, dtype=np.float64)
    return float(arr) if arr.ndim == 0 else arr


@dataclass
class CarbonateConstants:
    """Stores thermodynamic carbonate equilibrium constants and seawater density.

    Fields may be scalar floats (e.g. at the sediment-water interface) or 1D
    NumPy arrays matching the vertical sediment grid ``z``.
    """

    temp_c: float | np.ndarray
    temp_k: float | np.ndarray
    salinity: float | np.ndarray
    pressure_bar: float | np.ndarray
    rho_sw: float | np.ndarray        # kg/m^3
    K1: float | np.ndarray            # mol/kg-SW
    K2: float | np.ndarray            # mol/kg-SW
    pK1: float | np.ndarray
    pK2: float | np.ndarray
    Ksp_calcite: float | np.ndarray   # (mol/m^3)^2 (= (mmol/L)^2)
    K1_mol_kg: float | np.ndarray     # mol/kg-SW
    K2_mol_kg: float | np.ndarray     # mol/kg-SW
    Ksp_mol_kg: float | np.ndarray    # (mol/kg-SW)^2
    ph_scale: str = "free"
    scale_factor: float | np.ndarray = 1.0  # (1 + St / Ks) conversion factor between Total and Free scales
    Ksp_aragonite: float | np.ndarray = 0.0  # (mol/m^3)^2
    Ksp_aragonite_mol_kg: float | np.ndarray = 0.0  # (mol/kg-SW)^2
    Kw: float | np.ndarray = 0.0             # (mol/kg-SW)^2 on requested ph_scale
    pKw: float | np.ndarray = 14.0


def calc_total_sulfate(salinity: float | np.ndarray) -> float | np.ndarray:
    """Calculate total sulfate concentration in mol/kg-SW from practical salinity.

    Parameters
    ----------
    salinity : float or np.ndarray
        Practical salinity in PSU.

    Returns
    -------
    float or np.ndarray
        Total sulfate concentration in mol/kg-SW.

    References
    ----------
    - Morris, A. W., and Riley, J. P. (1966). The bromide/chlorinity and
      sulphate/chlorinity ratio in sea water. Deep Sea Research 13, 699-705.
    - Dickson, A. G., Sabine, C. L., and Christian, J. R. (2007). Guide to best
      practices for ocean CO2 measurements. PICES Special Publication 3, Chap. 5.

    """
    S = _maybe_scalar(salinity)
    return _maybe_scalar((0.1400 / 96.062) * (S / 1.80655))


def calc_bisulfate_constant(
    temp_c: float | np.ndarray,
    salinity: float | np.ndarray,
    pressure_bar: float | np.ndarray = 1.0,
) -> float | np.ndarray:
    """Calculate stoichiometric dissociation constant of bisulfate (HSO4-) in seawater on the free scale.

    Parameters
    ----------
    temp_c : float or np.ndarray
        Temperature in degrees Celsius.
    salinity : float or np.ndarray
        Practical salinity in PSU.
    pressure_bar : float or np.ndarray, optional
        Hydrostatic pressure in bars (default: 1.0).

    Returns
    -------
    float or np.ndarray
        Stoichiometric KS in mol/kg-SW on the free scale.

    References
    ----------
    - 1 atm constant (KS0):
      Dickson, A. G. (1990). Standard potential of the reaction:
      AgCl(s) + 1/2 H2(g) = Ag(s) + HCl(aq), and the standard acidity constant of the ion
      HSO4- in synthetic seawater from 273.15 to 318.15 K.
      The Journal of Chemical Thermodynamics, 22(2), 113-127.
    - Pressure correction:
      Millero, F. J. (1995). Thermodynamics of the carbon dioxide system in the oceans.
      Geochimica et Cosmochimica Acta, 59(4), 661-677 (Table 9).

    """
    T_c = _maybe_scalar(temp_c)
    T_k = T_c + 273.15
    S = _maybe_scalar(salinity)
    P_bar = _maybe_scalar(pressure_bar)

    # Ionic strength on free scale (Dickson 1990)
    ion_str = 19.924 * S / (1000.0 - 1.005 * S)

    ln_Ks_0 = (
        -4276.1 / T_k
        + 141.328
        - 23.093 * np.log(T_k)
        + (-13856.0 / T_k + 324.57 - 47.986 * np.log(T_k)) * np.sqrt(ion_str)
        + (35474.0 / T_k - 771.54 + 114.723 * np.log(T_k)) * ion_str
        - (2698.0 / T_k) * (ion_str**1.5)
        + (1776.0 / T_k) * (ion_str**2)
        + np.log(1.0 - 0.001005 * S)
    )
    Ks_0 = np.exp(ln_Ks_0)

    # Pressure correction (Millero 1995)
    deltaVS = -18.03 + 0.0466 * T_c + 0.000316 * (T_c**2)
    kappaS = (-4.53 + 0.09 * T_c) / 1000.0
    lnKsfac = (-deltaVS + 0.5 * kappaS * P_bar) * P_bar / (R_GAS_BAR * T_k)
    Ks_P = Ks_0 * np.exp(lnKsfac)

    return _maybe_scalar(Ks_P)


def calc_total_boron(
    salinity: float | np.ndarray,
    rho_sw: float | np.ndarray | None = None,
) -> float | np.ndarray:
    """Calculate total seawater boron concentration from salinity (Uppström 1974).

    Parameters
    ----------
    salinity : float or np.ndarray
        Practical salinity in PSU.
    rho_sw : float, np.ndarray, or None, optional
        If provided (in kg/m^3), converts the result from mol/kg-SW to mol/m^3 (mmol/L).

    Returns
    -------
    float or np.ndarray
        Total boron in mol/kg-SW (or mol/m^3 if ``rho_sw`` is provided).

    References
    ----------
    Uppström, L. R. (1974). The boron/chlorinity ratio of deep-sea water from the
    Pacific Ocean. Deep Sea Research, 21(2), 161-162.

    """
    S = _maybe_scalar(salinity)
    bt_mol_kg = 0.0004157 * (S / 35.0)
    if rho_sw is not None:
        return _maybe_scalar(bt_mol_kg * _maybe_scalar(rho_sw))
    return _maybe_scalar(bt_mol_kg)


def calc_borate_constant(
    temp_c: float | np.ndarray,
    salinity: float | np.ndarray = 34.0,
    pressure_bar: float | np.ndarray = 1.0,
    ph_scale: str = "free",
) -> float | np.ndarray:
    """Calculate stoichiometric boric acid dissociation constant ``K_B`` in seawater.

    Parameters
    ----------
    temp_c : float or np.ndarray
        Temperature in degrees Celsius.
    salinity : float or np.ndarray, optional
        Practical salinity in PSU (default: 34.0).
    pressure_bar : float or np.ndarray, optional
        Hydrostatic pressure in bars (default: 1.0).
    ph_scale : str, optional
        pH scale convention: ``'free'`` (default) or ``'total'``.

    Returns
    -------
    float or np.ndarray
        Stoichiometric ``K_B`` in mol/kg-SW on the requested pH scale.

    References
    ----------
    - 1 atm constant (Total scale): Dickson, A. G. (1990). Thermodynamics of the
      dissociation of boric acid in synthetic seawater from 273.15 to 318.15 K.
      Deep Sea Research Part A, 37(5), 755-766.
    - Pressure correction: Millero, F. J. (1995). Geochimica et Cosmochimica Acta,
      59(4), 661-677 (Table 9).

    """
    T_c = _maybe_scalar(temp_c)
    T_k = T_c + 273.15
    S = _maybe_scalar(salinity)
    P_bar = _maybe_scalar(pressure_bar)
    scale_norm = str(ph_scale).lower().strip()
    if scale_norm not in ("free", "total"):
        raise ValueError(f"Invalid ph_scale '{ph_scale}'. Supported scales are 'free' and 'total'.")

    sqrt_S = np.sqrt(S)
    ln_KB_0 = (
        (-8966.90 - 2890.53 * sqrt_S - 77.942 * S + 1.728 * (S**1.5) - 0.0996 * (S**2)) / T_k
        + (148.0248 + 137.1942 * sqrt_S + 1.62142 * S)
        + (-24.4344 - 25.085 * sqrt_S - 0.2474 * S) * np.log(T_k)
        + 0.053105 * sqrt_S * T_k
    )
    deltaVB = -29.48 + 0.1622 * T_c - 0.002608 * (T_c**2)
    kappaB = -2.84 / 1000.0
    lnKBfac = (-deltaVB + 0.5 * kappaB * P_bar) * P_bar / (R_GAS_BAR * T_k)
    KB_total = np.exp(ln_KB_0 + lnKBfac)

    if scale_norm == "free":
        Ks_P = calc_bisulfate_constant(temp_c=T_c, salinity=S, pressure_bar=P_bar)
        St = calc_total_sulfate(salinity=S)
        KB = KB_total / (1.0 + St / Ks_P)
    else:
        KB = KB_total

    return _maybe_scalar(KB)


def calc_seawater_density(
    temp_c: float | np.ndarray,
    salinity: float | np.ndarray = 34.0,
) -> float | np.ndarray:
    """Calculate seawater density at 1 atm pressure using the UNESCO 1981 equation of state.

    Parameters
    ----------
    temp_c : float or np.ndarray
        Temperature in degrees Celsius.
    salinity : float or np.ndarray, optional
        Practical salinity in PSU (default: 34.0).

    Returns
    -------
    float or np.ndarray
        Density in kg/m^3 (divide by 1000 for kg/L or g/cm^3).

    References
    ----------
    Millero, F. J., and Poisson, A. (1981). International one-atmosphere equation
    of state of seawater. Deep Sea Research Part A, 28(6), 625-629.

    """
    T = _maybe_scalar(temp_c)
    S = _maybe_scalar(salinity)

    # Pure water density SMOW (kg/m^3)
    rho_w = (
        999.842594
        + 6.793952e-2 * T
        - 9.095290e-3 * T**2
        + 1.001685e-4 * T**3
        - 1.120083e-6 * T**4
        + 6.536332e-9 * T**5
    )

    # Salinity contribution terms
    A = (
        0.824493
        - 4.0899e-3 * T
        + 7.6438e-5 * T**2
        - 8.2467e-7 * T**3
        + 5.3875e-9 * T**4
    )
    B = -5.72466e-3 + 1.0227e-4 * T - 1.6546e-6 * T**2
    C = 4.8314e-4

    rho = rho_w + A * S + B * (S**1.5) + C * (S**2)
    return _maybe_scalar(rho)


def _validate_ph_scale(ph_scale: str) -> str:
    """Normalize and validate pH scale convention ('free' or 'total')."""
    scale_norm = str(ph_scale).lower().strip()
    if scale_norm not in ("free", "total"):
        raise ValueError(f"Invalid ph_scale '{ph_scale}'. Supported scales are 'free' and 'total'.")
    return scale_norm


def _pressure_correction_factor(
    delta_v: float | np.ndarray,
    kappa: float | np.ndarray,
    pressure_bar: float | np.ndarray,
    temp_k: float | np.ndarray,
) -> float | np.ndarray:
    """Compute Millero (1995) hydrostatic pressure multiplier exp((-dV + 0.5*kappa*P)*P/(R*T))."""
    ln_fac = (-delta_v + 0.5 * kappa * pressure_bar) * pressure_bar / (R_GAS_BAR * temp_k)
    return _maybe_scalar(np.exp(ln_fac))


def _total_to_free_scale(
    k_total: float | np.ndarray,
    temp_c: float | np.ndarray,
    salinity: float | np.ndarray,
    pressure_bar: float | np.ndarray,
    ph_scale: str,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Convert a Total-scale dissociation constant to Free scale if requested.

    Returns
    -------
    tuple[float | np.ndarray, float | np.ndarray]
        ``(k_converted, scale_factor)`` where ``scale_factor = 1 + S_T / K_S``.
    """
    scale_norm = _validate_ph_scale(ph_scale)
    ks_p = calc_bisulfate_constant(temp_c=temp_c, salinity=salinity, pressure_bar=pressure_bar)
    st = calc_total_sulfate(salinity=salinity)
    scale_factor = _maybe_scalar(1.0 + (st / ks_p))
    if scale_norm == "free":
        return _maybe_scalar(np.asarray(k_total, dtype=np.float64) / scale_factor), scale_factor
    return _maybe_scalar(k_total), scale_factor


def calc_water_constant(
    temp_c: float | np.ndarray,
    salinity: float | np.ndarray = 34.0,
    pressure_bar: float | np.ndarray = 1.0,
    ph_scale: str = "free",
) -> float | np.ndarray:
    """Calculate stoichiometric water ion product ``K_w`` in (mol/kg-SW)^2.

    References
    ----------
    - Dickson, A. G., and Riley, J. P. (1979). The estimation of acid dissociation
      constants in seawater media from potentiometric titrations with strong base.
      I. The ionic product of water - Kw. Marine Chemistry, 7, 89-99.
    - Millero, F. J. (1995). Thermodynamics of the carbon dioxide system in the oceans.
      Geochimica et Cosmochimica Acta, 59(4), 661-677 (Table 9).
    """
    T_c = _maybe_scalar(temp_c)
    T_k = T_c + 273.15
    S = _maybe_scalar(salinity)
    P_bar = _maybe_scalar(pressure_bar)
    sqrt_S = np.sqrt(S)

    ln_kw_0 = (
        148.9652
        - 13847.26 / T_k
        - 23.6521 * np.log(T_k)
        + (-5.977 + 118.67 / T_k + 1.0495 * np.log(T_k)) * sqrt_S
        - 0.01615 * S
    )
    delta_vw = -25.60 + 0.2324 * T_c - 0.0036246 * (T_c**2)
    kappa_w = (-5.13 + 0.0794 * T_c) / 1000.0
    kw_total = np.exp(ln_kw_0) * _pressure_correction_factor(delta_vw, kappa_w, P_bar, T_k)
    kw_scaled, _ = _total_to_free_scale(kw_total, T_c, S, P_bar, ph_scale)
    return kw_scaled


def calc_aragonite_ksp(
    temp_c: float | np.ndarray,
    salinity: float | np.ndarray = 34.0,
    pressure_bar: float | np.ndarray = 1.0,
) -> float | np.ndarray:
    """Calculate stoichiometric aragonite solubility product ``K'sp_aragonite`` in (mol/m^3)^2.

    References
    ----------
    - Mucci, A. (1983). The solubility of calcite and aragonite in seawater.
      American Journal of Science, 283(7), 780-799.
    - Millero, F. J. (1979, 1995). Pressure correction for aragonite solubility.
    """
    T_c = _maybe_scalar(temp_c)
    T_k = T_c + 273.15
    S = _maybe_scalar(salinity)
    P_bar = _maybe_scalar(pressure_bar)

    log_ksp_0 = (
        -171.945
        - 0.077993 * T_k
        + 2903.293 / T_k
        + 71.595 * np.log10(T_k)
        + (-0.068393 + 0.0017276 * T_k + 88.135 / T_k) * np.sqrt(S)
        - 0.10018 * S
        + 0.0059415 * (S**1.5)
    )
    delta_v = -45.96 + 0.5304 * T_c
    kappa = (-11.76 + 0.3692 * T_c) / 1000.0
    ksp_mol_kg = (10.0**log_ksp_0) * _pressure_correction_factor(delta_v, kappa, P_bar, T_k)
    rho_sw = calc_seawater_density(T_c, S)
    return _maybe_scalar(ksp_mol_kg * (rho_sw**2))


def calc_sulfide_constant(
    temp_c: float | np.ndarray,
    salinity: float | np.ndarray = 34.0,
    pressure_bar: float | np.ndarray = 1.0,
    ph_scale: str = "free",
) -> float | np.ndarray:
    """Calculate first stoichiometric dissociation constant ``K_a1`` of H2S in seawater (mol/kg-SW).

    References
    ----------
    - Millero, F. J., Plese, T., and Fernandez, M. (1988). Limnology and Oceanography, 33, 269-274.
    - Millero, F. J. (1995). Geochimica et Cosmochimica Acta, 59(4), 661-677 (Table 9).
    """
    T_c = _maybe_scalar(temp_c)
    T_k = T_c + 273.15
    S = _maybe_scalar(salinity)
    P_bar = _maybe_scalar(pressure_bar)

    ln_k_0 = 225.838 - 13275.3 / T_k - 34.6435 * np.log(T_k) + 0.3449 * np.sqrt(S) - 0.0274 * S
    delta_v = -14.80 + 0.0020 * T_c - 0.0004 * (T_c**2)
    kappa = (2.89 + 0.054 * T_c) / 1000.0
    k_total = np.exp(ln_k_0) * _pressure_correction_factor(delta_v, kappa, P_bar, T_k)
    k_scaled, _ = _total_to_free_scale(k_total, T_c, S, P_bar, ph_scale)
    return k_scaled


def calc_ammonium_constant(
    temp_c: float | np.ndarray,
    salinity: float | np.ndarray = 34.0,
    pressure_bar: float | np.ndarray = 1.0,
    ph_scale: str = "free",
) -> float | np.ndarray:
    """Calculate stoichiometric dissociation constant of ammonium ``NH4+`` in seawater (mol/kg-SW).

    References
    ----------
    - Yao, W., and Millero, F. J. (1995). Aquatic Geochemistry, 1, 53-88.
    - Millero, F. J. (1995). Geochimica et Cosmochimica Acta, 59(4), 661-677 (Table 9).
    """
    T_c = _maybe_scalar(temp_c)
    T_k = T_c + 273.15
    S = _maybe_scalar(salinity)
    P_bar = _maybe_scalar(pressure_bar)
    sqrt_S = np.sqrt(S)

    ln_k_0 = (
        -6285.33 / T_k
        + 0.0001635 * T_k
        - 0.25444
        + (0.46532 - 123.7184 / T_k) * sqrt_S
        + (-0.01992 + 3.17556 / T_k) * S
    )
    delta_v = -26.43 + 0.0889 * T_c - 0.000905 * (T_c**2)
    kappa = (-5.03 + 0.0814 * T_c) / 1000.0
    k_total = np.exp(ln_k_0) * _pressure_correction_factor(delta_v, kappa, P_bar, T_k)
    k_scaled, _ = _total_to_free_scale(k_total, T_c, S, P_bar, ph_scale)
    return k_scaled


def calc_phosphate_constants(
    temp_c: float | np.ndarray,
    salinity: float | np.ndarray = 34.0,
    pressure_bar: float | np.ndarray = 1.0,
    ph_scale: str = "free",
) -> tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray]:
    """Calculate stoichiometric phosphoric acid dissociation constants ``(Kp1, Kp2, Kp3)`` (mol/kg-SW).

    References
    ----------
    - Dickson, A. G., et al. (2007). PICES Special Publication 3, Chap. 5.
    - Millero, F. J. (1995). Geochimica et Cosmochimica Acta, 59(4), 661-677 (Table 9).
    """
    T_c = _maybe_scalar(temp_c)
    T_k = T_c + 273.15
    S = _maybe_scalar(salinity)
    P_bar = _maybe_scalar(pressure_bar)
    sqrt_S = np.sqrt(S)

    ln_kp1_0 = (
        -4576.752 / T_k + 115.525 - 18.453 * np.log(T_k)
        + (-106.736 / T_k + 0.69171) * sqrt_S
        + (-0.65643 / T_k - 0.01844) * S
    )
    ln_kp2_0 = (
        -8814.715 / T_k + 172.0883 - 27.927 * np.log(T_k)
        + (-160.340 / T_k + 1.3566) * sqrt_S
        + (0.37335 / T_k - 0.05778) * S
    )
    ln_kp3_0 = (
        -3070.75 / T_k - 18.141
        + (17.27039 / T_k + 2.81197) * sqrt_S
        + (-44.99486 / T_k - 0.09984) * S
    )

    dv1 = -14.51 + 0.1211 * T_c - 0.000321 * (T_c**2)
    k1_p = (-2.67 + 0.0427 * T_c) / 1000.0
    dv2 = -23.12 + 0.1758 * T_c - 0.002647 * (T_c**2)
    k2_p = (-5.15 + 0.0900 * T_c) / 1000.0
    dv3 = -26.57 + 0.2020 * T_c - 0.003042 * (T_c**2)
    k3_p = (-4.08 + 0.0714 * T_c) / 1000.0

    kp1_tot = np.exp(ln_kp1_0) * _pressure_correction_factor(dv1, k1_p, P_bar, T_k)
    kp2_tot = np.exp(ln_kp2_0) * _pressure_correction_factor(dv2, k2_p, P_bar, T_k)
    kp3_tot = np.exp(ln_kp3_0) * _pressure_correction_factor(dv3, k3_p, P_bar, T_k)

    kp1, _ = _total_to_free_scale(kp1_tot, T_c, S, P_bar, ph_scale)
    kp2, _ = _total_to_free_scale(kp2_tot, T_c, S, P_bar, ph_scale)
    kp3, _ = _total_to_free_scale(kp3_tot, T_c, S, P_bar, ph_scale)
    return kp1, kp2, kp3


def calc_silicate_constant(
    temp_c: float | np.ndarray,
    salinity: float | np.ndarray = 34.0,
    pressure_bar: float | np.ndarray = 1.0,
    ph_scale: str = "free",
) -> float | np.ndarray:
    """Calculate stoichiometric silicic acid dissociation constant ``K_Si`` in seawater (mol/kg-SW).

    References
    ----------
    - Dickson, A. G., et al. (2007). PICES Special Publication 3, Chap. 5.
    - Millero, F. J. (1995). Geochimica et Cosmochimica Acta, 59(4), 661-677 (Table 9).
    """
    T_c = _maybe_scalar(temp_c)
    T_k = T_c + 273.15
    S = _maybe_scalar(salinity)
    P_bar = _maybe_scalar(pressure_bar)
    ion_str = 19.924 * S / (1000.0 - 1.005 * S)

    ln_ksi_0 = (
        -8904.2 / T_k
        + 117.385
        - 19.334 * np.log(T_k)
        + (-458.79 / T_k + 3.5913) * np.sqrt(ion_str)
        + (188.74 / T_k - 1.5998) * ion_str
        + (-12.1652 / T_k + 0.07871) * (ion_str**2)
        + np.log(1.0 - 0.001005 * S)
    )
    delta_v = -29.48 + 0.1622 * T_c - 0.002608 * (T_c**2)
    kappa = -2.84 / 1000.0
    k_total = np.exp(ln_ksi_0) * _pressure_correction_factor(delta_v, kappa, P_bar, T_k)
    k_scaled, _ = _total_to_free_scale(k_total, T_c, S, P_bar, ph_scale)
    return k_scaled


def calc_carbonate_constants(
    temp_c: float | np.ndarray,
    salinity: float | np.ndarray = 34.0,
    pressure_bar: float | np.ndarray = 1.0,
    ph_scale: str = "free",
) -> CarbonateConstants:
    """Calculate K1, K2, Kw, K'sp(calcite), and K'sp(aragonite) corrected for T, S, P, and pH scale."""
    T_c = _maybe_scalar(temp_c)
    T_k = T_c + 273.15
    S = _maybe_scalar(salinity)
    P_bar = _maybe_scalar(pressure_bar)
    scale_norm = _validate_ph_scale(ph_scale)

    # 1. First and Second Dissociation Constants of Carbonic Acid at 1 atm (LDK00)
    pK1_0 = (
        3633.86 / T_k
        - 61.2172
        + 9.6777 * np.log(T_k)
        - 0.011555 * S
        + 0.0001152 * S**2
    )
    K1_0 = 10.0 ** (-pK1_0)

    pK2_0 = (
        471.78 / T_k
        + 25.929
        - 3.16967 * np.log(T_k)
        - 0.01781 * S
        + 0.0001122 * S**2
    )
    K2_0 = 10.0 ** (-pK2_0)

    deltaV1 = -25.5 + 0.1271 * T_c
    Kappa1 = (-3.08 + 0.0877 * T_c) / 1000.0
    K1_mol_kg_total = K1_0 * _pressure_correction_factor(deltaV1, Kappa1, P_bar, T_k)

    deltaV2 = -15.82 - 0.0219 * T_c
    Kappa2 = (1.13 - 0.1475 * T_c) / 1000.0
    K2_mol_kg_total = K2_0 * _pressure_correction_factor(deltaV2, Kappa2, P_bar, T_k)

    # 2. Conversion between Total scale and Free scale
    K1_mol_kg, scale_factor = _total_to_free_scale(K1_mol_kg_total, T_c, S, P_bar, scale_norm)
    K2_mol_kg, _ = _total_to_free_scale(K2_mol_kg_total, T_c, S, P_bar, scale_norm)

    # 3. Calcite & Aragonite Stoichiometric Solubility Products (Mucci 1983 + Ingle/Millero)
    logKsp_0 = (
        -171.9065
        - 0.077993 * T_k
        + 2839.319 / T_k
        + 71.595 * np.log10(T_k)
        + (-0.77712 + 0.0028426 * T_k + 178.34 / T_k) * np.sqrt(S)
        - 0.07711 * S
        + 0.0041249 * (S**1.5)
    )
    deltaVKCa = -48.76 + 0.5304 * T_c
    KappaKCa = (-11.76 + 0.3692 * T_c) / 1000.0
    Ksp_mol_kg = (10.0**logKsp_0) * _pressure_correction_factor(deltaVKCa, KappaKCa, P_bar, T_k)

    rho_sw = calc_seawater_density(T_c, S)  # kg/m^3
    Ksp_m3 = Ksp_mol_kg * (rho_sw**2)
    Ksp_arag_m3 = calc_aragonite_ksp(temp_c=T_c, salinity=S, pressure_bar=P_bar)
    Ksp_arag_mol_kg = Ksp_arag_m3 / (rho_sw**2)
    Kw_mol_kg = calc_water_constant(temp_c=T_c, salinity=S, pressure_bar=P_bar, ph_scale=scale_norm)

    return CarbonateConstants(
        temp_c=T_c,
        temp_k=T_k,
        salinity=S,
        pressure_bar=P_bar,
        rho_sw=_maybe_scalar(rho_sw),
        K1=_maybe_scalar(K1_mol_kg),
        K2=_maybe_scalar(K2_mol_kg),
        pK1=_maybe_scalar(-np.log10(K1_mol_kg)),
        pK2=_maybe_scalar(-np.log10(K2_mol_kg)),
        Ksp_calcite=_maybe_scalar(Ksp_m3),
        K1_mol_kg=_maybe_scalar(K1_mol_kg),
        K2_mol_kg=_maybe_scalar(K2_mol_kg),
        Ksp_mol_kg=_maybe_scalar(Ksp_mol_kg),
        ph_scale=scale_norm,
        scale_factor=_maybe_scalar(scale_factor),
        Ksp_aragonite=_maybe_scalar(Ksp_arag_m3),
        Ksp_aragonite_mol_kg=_maybe_scalar(Ksp_arag_mol_kg),
        Kw=_maybe_scalar(Kw_mol_kg),
        pKw=_maybe_scalar(-np.log10(Kw_mol_kg)),
    )


def _scalar_val(v: float | np.ndarray) -> float:
    arr = np.asarray(v, dtype=np.float64)
    return float(arr.flat[0]) if arr.ndim > 0 else float(arr)


def _water_ta_scalar(h_plus: float, const: CarbonateConstants, include_water: bool) -> tuple[float, float]:
    """Return ``(ta_water_mol_m3, oh_mol_m3)`` at scalar ``h_plus``."""
    kw = _scalar_val(getattr(const, "Kw", 0.0))
    rho = _scalar_val(getattr(const, "rho_sw", 1025.0))
    if not include_water or kw <= 0.0:
        return 0.0, 0.0
    oh = rho * (kw / max(h_plus, 1e-16))
    h_m3 = rho * h_plus
    return oh - h_m3, oh


def solve_carbonate_speciation_from_dic_ph(
    dic: float,
    ph: float,
    const: CarbonateConstants,
    include_water: bool = True,
    non_carb_ta_fn: Callable[[float], float] | None = None,
) -> dict[str, float]:
    """Calculate full carbonate speciation given DIC and pH (including water & non-carb TA)."""
    h_plus = 10.0 ** (-float(ph))
    K1 = _scalar_val(const.K1)
    K2 = _scalar_val(const.K2)
    dic_val = float(dic)

    denom = h_plus**2 + K1 * h_plus + K1 * K2
    co2 = dic_val * (h_plus**2) / denom
    hco3 = dic_val * (K1 * h_plus) / denom
    co3 = dic_val * (K1 * K2) / denom
    ta_w, oh = _water_ta_scalar(h_plus, const, include_water)
    ta_nc = float(non_carb_ta_fn(h_plus)) if non_carb_ta_fn is not None else 0.0
    ta = hco3 + 2.0 * co3 + ta_w + ta_nc

    return {
        "DIC": dic_val,
        "pH": float(ph),
        "Hplus": float(h_plus),
        "OH": float(oh),
        "TA": float(ta),
        "CO2": float(co2),
        "HCO3": float(hco3),
        "CO3": float(co3),
    }


def solve_carbonate_speciation_from_ta_dic(
    ta: float,
    dic: float,
    const: CarbonateConstants,
    include_water: bool = True,
    non_carb_ta_fn: Callable[[float], float] | None = None,
) -> dict[str, float]:
    """Calculate full carbonate speciation given TA and DIC."""
    ta_val = float(ta)
    dic_val = float(dic)
    K1 = _scalar_val(const.K1)
    K2 = _scalar_val(const.K2)
    kw = _scalar_val(getattr(const, "Kw", 0.0))
    use_newton = (include_water and kw > 0.0) or (non_carb_ta_fn is not None)

    # Initial guess from pure carbonate quadratic
    a = max(ta_val, 1e-12)
    b = K1 * (ta_val - dic_val)
    c_term = K1 * K2 * (ta_val - 2.0 * dic_val)
    disc = max(b**2 - 4.0 * a * c_term, 0.0)
    h_plus = float((-b + np.sqrt(disc)) / (2.0 * a))
    h_plus = max(h_plus, 1e-14)

    if use_newton:
        rho = _scalar_val(getattr(const, "rho_sw", 1025.0))
        if ta_val <= 0.0:
            h_plus = max(-ta_val / max(rho, 1.0), 1e-7)
        elif h_plus < 1e-10:
            h_plus = 1e-8
        eps_ln = 1e-6
        for _ in range(40):
            h_cur = min(max(h_plus, 1e-14), 1.0)
            denom_c = h_cur**2 + K1 * h_cur + K1 * K2
            num_c = dic_val * (K1 * h_cur + 2.0 * K1 * K2)
            ta_c = num_c / denom_c
            dnum_c = dic_val * K1 * h_cur
            ddenom_c = (2.0 * h_cur + K1) * h_cur
            dta_c = (dnum_c * denom_c - num_c * ddenom_c) / (denom_c**2)

            ta_w, _ = _water_ta_scalar(h_cur, const, include_water)
            ta_nc = float(non_carb_ta_fn(h_cur)) if non_carb_ta_fn is not None else 0.0

            h_pert = h_cur * float(np.exp(eps_ln))
            ta_w_p, _ = _water_ta_scalar(h_pert, const, include_water)
            ta_nc_p = float(non_carb_ta_fn(h_pert)) if non_carb_ta_fn is not None else 0.0
            d_rest = ((ta_w_p + ta_nc_p) - (ta_w + ta_nc)) / eps_ln

            f_val = ta_c + ta_w + ta_nc - ta_val
            df_val = min(dta_c + d_rest, -1e-18)
            delta_ln = max(min(-f_val / df_val, 2.5), -2.5)
            h_plus = min(max(h_cur * float(np.exp(delta_ln)), 1e-14), 1.0)
            if abs(delta_ln) < 1e-12:
                break

    ph = float(-np.log10(h_plus))
    denom = h_plus**2 + K1 * h_plus + K1 * K2
    co2 = dic_val * (h_plus**2) / denom
    hco3 = dic_val * (K1 * h_plus) / denom
    co3 = dic_val * (K1 * K2) / denom
    _, oh = _water_ta_scalar(h_plus, const, include_water)

    return {
        "DIC": dic_val,
        "pH": ph,
        "Hplus": float(h_plus),
        "OH": float(oh),
        "TA": ta_val,
        "CO2": float(co2),
        "HCO3": float(hco3),
        "CO3": float(co3),
    }


def solve_carbonate_speciation_from_ta_ph(
    ta: float,
    ph: float,
    const: CarbonateConstants,
    include_water: bool = True,
    non_carb_ta_fn: Callable[[float], float] | None = None,
) -> dict[str, float]:
    """Calculate full carbonate speciation given TA and pH (including water & non-carb TA)."""
    ta_val = float(ta)
    h_plus = 10.0 ** (-float(ph))
    K1 = _scalar_val(const.K1)
    K2 = _scalar_val(const.K2)

    denom = h_plus**2 + K1 * h_plus + K1 * K2
    alpha1 = K1 * h_plus / denom
    alpha2 = K1 * K2 / denom
    denom_ta = alpha1 + 2.0 * alpha2
    ta_w, oh = _water_ta_scalar(h_plus, const, include_water)
    ta_nc = float(non_carb_ta_fn(h_plus)) if non_carb_ta_fn is not None else 0.0
    ta_carb = ta_val - ta_w - ta_nc
    dic_val = ta_carb / max(denom_ta, 1e-14)

    co2 = dic_val * (h_plus**2) / denom
    hco3 = dic_val * (K1 * h_plus) / denom
    co3 = dic_val * (K1 * K2) / denom

    return {
        "DIC": float(dic_val),
        "pH": float(ph),
        "Hplus": float(h_plus),
        "OH": float(oh),
        "TA": ta_val,
        "CO2": float(co2),
        "HCO3": float(hco3),
        "CO3": float(co3),
    }


def adjust_for_calcite_equilibrium(
    ca2_top: float | None,
    dic: float | None = None,
    ta: float | None = None,
    ph: float | None = None,
    const: CarbonateConstants | None = None,
    include_water: bool = True,
    non_carb_ta_fn: Callable[[float], float] | None = None,
) -> tuple[dict[str, float], str]:
    """Adjust carbonate boundary conditions to achieve exact calcite equilibrium (Omega = 1.0)."""
    if ca2_top is None or float(ca2_top) <= 0.0:
        raise ValueError(
            "[MANTIS ERROR] Carbonate equilibrium chemistry requires species 'Ca2' "
            "with a positive concentration at the upper boundary to compute calcite saturation state Omega."
        )

    if const is None:
        raise ValueError("[MANTIS ERROR] CarbonateConstants must be provided.")

    ca2_val = float(ca2_top)
    co3_eq = _scalar_val(const.Ksp_calcite) / ca2_val
    K1 = _scalar_val(const.K1)
    K2 = _scalar_val(const.K2)

    # Case 1: pH & DIC given -> adjust TA
    if ph is not None and dic is not None and ta is None:
        dic_val = float(dic)
        alpha2_target = co3_eq / max(dic_val, 1e-12)
        if alpha2_target >= 1.0:
            raise ValueError(
                f"[MANTIS ERROR] DIC={dic_val} mol/m^3 is too low to satisfy [CO32-]_eq={co3_eq:.4e} mol/m^3."
            )
        a = alpha2_target
        b = alpha2_target * K1
        c_term = (alpha2_target - 1.0) * K1 * K2
        disc = max(b**2 - 4.0 * a * c_term, 0.0)
        h_plus_eq = float((-b + np.sqrt(disc)) / (2.0 * a))
        ph_eq = float(-np.log10(h_plus_eq))

        denom = h_plus_eq**2 + K1 * h_plus_eq + K1 * K2
        co2_eq = dic_val * (h_plus_eq**2) / denom
        hco3_eq = dic_val * (K1 * h_plus_eq) / denom
        ta_w, oh_eq = _water_ta_scalar(h_plus_eq, const, include_water)
        ta_nc = float(non_carb_ta_fn(h_plus_eq)) if non_carb_ta_fn is not None else 0.0
        ta_eq = float(hco3_eq + 2.0 * co3_eq + ta_w + ta_nc)

        spec = {
            "DIC": dic_val,
            "pH": ph_eq,
            "Hplus": float(h_plus_eq),
            "OH": float(oh_eq),
            "TA": ta_eq,
            "CO2": float(co2_eq),
            "HCO3": float(hco3_eq),
            "CO3": float(co3_eq),
        }
        msg = (
            f"Given pH={ph:.2f} & DIC={dic_val:.2f} mol/m^3: "
            f"Adjusted TA to {ta_eq:.3f} mol/m^3 (and equilibrium pH to {ph_eq:.2f}) "
            f"to achieve Omega_calcite = 1.00 ([CO32-] = {co3_eq:.4f} mol/m^3)."
        )
        return spec, msg

    # Case 2: pH & TA given -> adjust DIC
    elif ph is not None and ta is not None and dic is None:
        ta_val = float(ta)
        kw = _scalar_val(getattr(const, "Kw", 0.0))
        if not ((include_water and kw > 0.0) or (non_carb_ta_fn is not None)):
            hco3_eq = ta_val - 2.0 * co3_eq
            if hco3_eq <= 0:
                raise ValueError(
                    f"[MANTIS ERROR] TA={ta_val} mol/m^3 is too low for [CO32-]_eq={co3_eq:.4e} mol/m^3."
                )
            h_plus_eq = K2 * hco3_eq / co3_eq
            oh_eq = 0.0
        else:
            # Solve TA(H) = (H/K2)*co3_eq + 2*co3_eq + ta_water(H) + ta_nc(H) == ta_val
            # Note dTA/d(ln H) = (H/K2)*co3_eq + d(ta_water + ta_nc)/d(ln H); sign can vary, so use dTA/dlnH carefully:
            # Actually TA increases as H decreases (dTA/d(ln H) < 0) except (H/K2)*co3_eq?! Wait:
            # At fixed [CO32-] = co3_eq, [HCO3-] = [H+]*co3_eq / K2 INCREASES with [H+], while non_carb_ta DECREASES!
            # Solve via safeguarded Newton + bisection in pH in [2, 13]
            def _f_ta(h_try: float) -> float:
                tw, _ = _water_ta_scalar(h_try, const, include_water)
                tnc = float(non_carb_ta_fn(h_try)) if non_carb_ta_fn is not None else 0.0
                return (h_try / K2) * co3_eq + 2.0 * co3_eq + tw + tnc - ta_val

            h_guess = max((ta_val - 2.0 * co3_eq) * K2 / co3_eq, 1e-11)
            h_plus_eq = min(max(h_guess, 1e-13), 1e-3)
            eps_ln = 1e-6
            for _ in range(40):
                f0 = _f_ta(h_plus_eq)
                if abs(f0) < 1e-12:
                    break
                df = (_f_ta(h_plus_eq * float(np.exp(eps_ln))) - f0) / eps_ln
                if abs(df) < 1e-18:
                    break
                step = max(min(-f0 / df, 2.0), -2.0)
                h_plus_eq = min(max(h_plus_eq * float(np.exp(step)), 1e-14), 1e-2)
            hco3_eq = h_plus_eq * co3_eq / K2
            _, oh_eq = _water_ta_scalar(h_plus_eq, const, include_water)

        ph_eq = float(-np.log10(h_plus_eq))
        co2_eq = h_plus_eq * hco3_eq / K1
        dic_eq = float(co2_eq + hco3_eq + co3_eq)

        spec = {
            "DIC": dic_eq,
            "pH": ph_eq,
            "Hplus": float(h_plus_eq),
            "OH": float(oh_eq),
            "TA": ta_val,
            "CO2": float(co2_eq),
            "HCO3": float(hco3_eq),
            "CO3": float(co3_eq),
        }
        msg = (
            f"Given pH={ph:.2f} & TA={ta_val:.2f} mol/m^3: "
            f"Adjusted DIC to {dic_eq:.3f} mol/m^3 (and equilibrium pH to {ph_eq:.2f}) "
            f"to achieve Omega_calcite = 1.00 ([CO32-] = {co3_eq:.4f} mol/m^3)."
        )
        return spec, msg

    # Case 3: DIC & TA given -> adjust pH and TA
    elif dic is not None and ta is not None and ph is None:
        dic_val = float(dic)
        ta_orig = float(ta)
        alpha2_target = co3_eq / max(dic_val, 1e-12)
        if alpha2_target >= 1.0:
            raise ValueError(
                f"[MANTIS ERROR] DIC={dic_val} mol/m^3 is too low to satisfy [CO32-]_eq={co3_eq:.4e} mol/m^3."
            )
        a = alpha2_target
        b = alpha2_target * K1
        c_term = (alpha2_target - 1.0) * K1 * K2
        disc = max(b**2 - 4.0 * a * c_term, 0.0)
        h_plus_eq = float((-b + np.sqrt(disc)) / (2.0 * a))
        ph_eq = float(-np.log10(h_plus_eq))

        denom = h_plus_eq**2 + K1 * h_plus_eq + K1 * K2
        co2_eq = dic_val * (h_plus_eq**2) / denom
        hco3_eq = dic_val * (K1 * h_plus_eq) / denom
        ta_w, oh_eq = _water_ta_scalar(h_plus_eq, const, include_water)
        ta_nc = float(non_carb_ta_fn(h_plus_eq)) if non_carb_ta_fn is not None else 0.0
        ta_eq = float(hco3_eq + 2.0 * co3_eq + ta_w + ta_nc)

        spec = {
            "DIC": dic_val,
            "pH": ph_eq,
            "Hplus": float(h_plus_eq),
            "OH": float(oh_eq),
            "TA": ta_eq,
            "CO2": float(co2_eq),
            "HCO3": float(hco3_eq),
            "CO3": float(co3_eq),
        }
        msg = (
            f"Given DIC={dic_val:.2f} & TA={ta_orig:.2f} mol/m^3: "
            f"Adjusted pH to {ph_eq:.2f} (and TA from {ta_orig:.2f} to {ta_eq:.3f} mol/m^3) "
            f"to achieve Omega_calcite = 1.00 ([CO32-] = {co3_eq:.4f} mol/m^3)."
        )
        return spec, msg

    else:
        raise ValueError(
            "[MANTIS ERROR] Invalid combination in carbonate_equilibrium_chemistry. "
            "Please specify exactly two of (pH, DIC, TA)."
        )
