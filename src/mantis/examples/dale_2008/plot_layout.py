"""Mantis-RTM: A Python library for reaction-transport modeling.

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
"""plot_layout.py

Declarative layout configuration for Dale et al. (2008) Station S13 bioenergetic simulation,
with linear depth scale and digitized Dale et al. (2008) Fig. 2 comparison profiles.
"""

# ---- 1. Domain & Scale Configuration ---- #
z_scale = "lin"
z_lim = (0, 2.0)

# ---- 2. Comparison Against Digitized Dale et al. (2008) Station S13 ---- #
comparison_data = "dale_2008_s13_digitized.csv"
comparison_data_as = "dotted_lines"

species_mapping = {
    "z": ["depth_cm", "cm", "m"],
    "SO4": ["SO4_mM", "mmol/L", "mmol/L"],
    "CH4": ["CH4_mM", "mmol/L", "mmol/L"],
    "H2": ["H2_nM", "nmol/L", "mmol/L"],
    "Acetate": ["Ac_uM", "umol/L", "mmol/L"],
    "LMW_DOC": ["LMW_DOC_uM", "umol/L", "mmol/L"],
}

colormap = "default"

# ---- 3. Concentration Data Panels ---- #
panel_liquid = liquid_species({
    "scale": "log",
    "species": [
        "SO4",
        "CH4",
        "Acetate",
        "H2",
        "LMW_DOC",
    ],
    "lim": (1e-7, 30),
    "units": "mmol/l",
})

panel_solid = solid_species([
    {
        "scale": "lin",
        "units": ["mmol/l"],
        "species": ["POC_LAB"],
        "lim": (0, 900),
    }
])

# ---- 4. Reaction Rate Data Panel ---- #
panel_rates = reaction_rates({
    "species": [
        "POC_LAB",
        "SO4",
        "CH4",
        "Acetate",
        "H2",
    ],
})

plot_panels = [
    [panel_liquid, panel_solid],
    [panel_rates],
]
