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
"""reactions.py

Reaction network and kinetic limiters for the Luff & Wallmann (2003) Hydrate Ridge model.
"""

limiters = {
    # Sulfate limitation and inhibition
    "SO4": "1.0 / (c.SO4 + K_SO4)",
}

reactions = [
    # -------------------------------------------------------------------------
    # 1. Anaerobic Oxidation of Methane (AOM)
    # CH4 + SO4^2- -> HCO3^- + HS^- + H2O  (dDIC = +1, dTA = +2)
    # Rate: k_AOM * [CH4] * [SO4] (already bimolecular by master/reactant)
    # -------------------------------------------------------------------------
    {
        "reaction_name": "AOM",
        "reaction": "CH4 + SO4^2- -> HCO3- + HS- + H2O",
        "k_value_name": "k_AOM",
    },

    # -------------------------------------------------------------------------
    # 2. Organic Carbon Degradation via Sulfate Reduction
    # 2 CH2O(NH3)0.151(H3PO4)0.0094 + SO4^2- ->
    #     2 HCO3^- + HS^- + H+ + 0.302 TNH4 + 0.0188 TPO4  (dDIC = +2, dTA = +2)
    # -------------------------------------------------------------------------
    {
        "reaction_name": "POC_fast_sulfate_reduction",
        "reaction": "2 POC_fast + SO4^2- -> 2 HCO3- + HS- + H+ + 0.302 TNH4 + 0.0188 TPO4",
        "k_value_name": "POC_fast",
        "limiters": ["SO4"],
    },
    {
        "reaction_name": "POC_slow_sulfate_reduction",
        "reaction": "2 POC_slow + SO4^2- -> 2 HCO3- + HS- + H+ + 0.302 TNH4 + 0.0188 TPO4",
        "k_value_name": "POC_slow",
        "limiters": ["SO4"],
    },

    # -------------------------------------------------------------------------
    # 3. Methanogenesis of Organic Matter (when SO4 depleted)
    # 2 CH2O(NH3)0.151(H3PO4)0.0094 -> CH4 + CO2 + 0.302 TNH4 + 0.0188 TPO4
    # -------------------------------------------------------------------------
    {
        "reaction_name": "POC_fast_methanogenesis",
        "reaction": "2 POC_fast -> CH4 + CO2 + 0.302 TNH4 + 0.0188 TPO4",
        "k_value_name": "POC_fast",
        "inhibitors": ["SO4"],
    },
    {
        "reaction_name": "POC_slow_methanogenesis",
        "reaction": "2 POC_slow -> CH4 + CO2 + 0.302 TNH4 + 0.0188 TPO4",
        "k_value_name": "POC_slow",
        "inhibitors": ["SO4"],
    },

    # -------------------------------------------------------------------------
    # 4. Authigenic Carbonate Mineral Dynamics
    # Ca^2+ + CO3^2- <-> CaCO3  (Equation 4: RPPT = kPPT * max(Omega - 1, 0))
    # -------------------------------------------------------------------------
    {
        "reaction_name": "calcite_saturation",
        "reaction": "Ca^2+ + CO3^2- <-> Calcite",
        "k_value_name": {
            "precipitation": "k_calcite_precip",
            "dissolution": "k_calcite_diss",
            "equilibrium": "Ksp_calcite",
        },
        "smooth_epsilon": 0.0,
    },
    {
        "reaction_name": "aragonite_saturation",
        "reaction": "Ca^2+ + CO3^2- <-> Aragonite",
        "k_value_name": {
            "precipitation": "k_aragonite_precip",
            "dissolution": "k_aragonite_diss",
            "equilibrium": "Ksp_aragonite",
        },
        "smooth_epsilon": 0.0,
    },
]
