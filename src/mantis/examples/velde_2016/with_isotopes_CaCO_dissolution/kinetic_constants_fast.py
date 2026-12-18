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
"""Define reaction constants.

Matches Van de Velde & Meysman (2016) run ``04 CSFe Steady Db~xL=6 KFIS=696``
(see ``no_isotopes/04_info.txt``) plus sulfur/carbon isotopes and calcite
dissolution/precipitation kinetics, with MANTIS stoichiometric/basis
conversions noted inline.
Note: ``FeS_sp = 3.16e-3 mol/l`` gives
``K_IS = k.FeS_sp * k.Hplus = 10**-7.5 * 1000 * 3.16 = 9.9928e-5 (mmol/L)^2``.
"""

kinetic_constants: dict = {
    "POC_fast": "10 1/year",  # highly reactive OM
    "POC_slow": "0.1 1/year",  # reactive OM, Velde et al
    "Fe2_p_eq": "696.8 dimensionless",  # sorbed (X.Fe) vs dissolved (Fe) equilibrium ratio (K.FIS)
    # FeS + HS -> FeS2
    "FeS_H2S_tot": "5e-8 m^3/(mol*second)",  # FeS + H2S -> FeS2, at 10C -> notes.org
    "Hplus": f"{10 ** (-7.5)} mol/l",
    # Oxidation reactions after Velde et al. 2016
    "H2S_tot_O2": "1e7 cm^3/(umol*year)",
    # Velde CSFO (HS + 8 Fe3 -> SO4 + 8 Fe2): R = svf * 494 * Fe3 * HS consumes 8 Fe3;
    # MANTIS ref_species='Fe3' (stoich_ref=8) consumes 1/8*k per reaction, so k = 8 * 494 = 3952.
    "Fe3_hs": "3952 cm^3/(umol*year)",
    "FeS_O2": "1e7 cm^3/(umol*year)",
    # Velde FIO (4 Fe2_liq + O2 -> 4 Fe3): R = phi * 1e7 * Fe2_liq * O2 consumes 1 Fe2;
    # MANTIS ref_species='O2' (stoich_ref=1) scales master Fe2 consumption by 4, so k = 1e7 / 4 = 2.5e6.
    "Fe2_O2": "2.5e6 cm^3/(umol*year)",
    # Velde SIO: R = svf * 1e7 * X.Fe * O2 = phi * 1e7 * Fe2_sorb_pw * O2; for phi=0.8 porewater-basis
    # Fe2_total (has_solid=True -> svf factor, ref='O2' -> 4x), k = (phi / (1 - phi)) * (1e7 / 4) = 1e7.
    "Fe2_sorb_O2": "1e7 cm^3/(umol*year)",
    # Iron sulfide reactions after Velde et al. 2016
    # Velde ISP is per solid volume (svf * 1e4); MANTIS uses porewater volume (phi * k_isp), so (0.2/0.8)*1e4 = 2500.
    "FeS_isp": "2500 umol/((cm^3*year))",  # FeS precipitation
    "FeS_isd": "3 1/year",  # FeS dissolution
    "FeS_sp": "3.16e-3 mol/l",  # FeS equilibrium constant (gives K_IS = 9.9928e-5 mM^2)
    # Monod half-saturation & inhibition thresholds
    "K_O2": "0.001 umol/cm^3",
    "K_O2_H2S_tot": "0.001 umol/cm^3",
    "K_SO4": "0.9 umol/cm^3",
    "K_Fe3_diss_red": "520 umol/cm^3",  # K_FeOOH = 200 umol/g * rho_sed(2.6) = 520 umol/cm^3_solid
    "K_Fe3": "1e-3 dimensionless",
    # Isotope fractionation factors & transition thresholds
    "msr_alpha": 1.07,
    "H2S_tot_O2_alpha": 0.995,
    "dispro_hs_alpha": 0.993,
    "K_SO4_alpha": "1e-3 umol/cm^3",
    "K_H2S_tot_alpha": "1e-3 umol/cm^3",
    # Primary respiration stoichiometry
    "POC_O2_ratio": 1.0,
    "k_calcite_precip": "0.08 mol/(m^3*year)",
    "k_calcite_diss": "0.015, 1/year",
}


if __name__ == "__main__":
    from mantis.diff_lib import convert_reaction_constants

    k_values = convert_reaction_constants(kinetic_constants)
    for k, v in k_values.items():
        print(f"{k} = {v:.2e}")

    print(f"k.FeS_sp * k.Hplus: {k_values['FeS_sp'] * k_values['Hplus']:.2e}")
    print(f"k.Hplus: {k_values['Hplus']:.2e}")
