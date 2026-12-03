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
"""Define reaction constants."""

kinetic_constants: dict = {
    "POC_fast": "0.2 1/year",
    "POC_slow": "3.0e-4 1/year",
    # Luff & Wallmann (2003) Table 2 lists k_CH4SO4 = 100 (printed as cm^3/(mmol*a),
    # actually L/(mmol*a) = m^3/(mol*yr) matching Table 3 AOM ~ 925 and Table 5 CH4 flux ~ 0)
    "k_AOM": "100.0 m^3/(mol*year)",
    "K_SO4": "0.5 umol/cm^3",
    # Zero-order carbonate precipitation constants from Luff & Wallmann (2003) Table 2
    # (10 and 100 umol cm^-3_solid yr^-1 = mol m^-3_solid yr^-1; text p. 3410 confirms
    # 10 -> 11 umol m^-2 h^-1), scaled by (1 - phi)/phi ~ 0.4 to Mantis porewater-volume basis.
    "k_calcite_precip": "4.0 mol/(m^3*year)",
    "k_calcite_diss": "0.015 1/year",
    "k_aragonite_precip": "40.0 mol/(m^3*year)",
    "k_aragonite_diss": "5.0 1/year",
    # Redfield stoichiometry: C:N:P = 106:16:1
    "C_N_ratio": 106.0 / 16.0,
    "C_P_ratio": 106.0 / 1.0,
}
