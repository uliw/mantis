"""Bioenergetic reaction network for Dale et al. (2008), Table 1 (Station S13)."""
from __future__ import annotations

limiters = {
    "LMW_DOC_ferm": "1.0 / (c.LMW_DOC + K_LMW_DOC_ferm)",
    "SO4": "1.0 / (c.SO4 + K_SO4)",
    "H2_hySR": "1.0 / (c.H2 + K_H2_hySR)",
    "Ac_acSR": "1.0 / (c.Acetate + K_Ac_acSR)",
    "H2_hyME": "1.0 / (c.H2 + K_H2_hyME)",
    "Ac_acME": "1.0 / (c.Acetate + K_Ac_acME)",
    "CH4_AOM": "1.0 / (c.CH4 + K_CH4_AOM)",
    "H2_acet": "1.0 / (c.H2 + K_H2_acet)",
    "Ac_actr": "1.0 / (c.Acetate + K_Ac_actr)",
    "H2S_above_10uM": "np.maximum(c.H2S_tot - 0.01, 0.0) / (np.maximum(c.H2S_tot, 0.0) + 1e-6)",
}

reactions = [
    # R1: Extracellular hydrolysis of POC_LAB to LMW-DOC (first-order kinetic)
    {
        "reaction_name": "R1_hydrolysis_LAB",
        "reaction": "POC_LAB -> 1/6 LMW_DOC",
        "k_value_name": "k_hyLAB",
    },
    # R3: Fermentation of LMW-DOC to Acetate and H2
    {
        "reaction_name": "R3_fermentation",
        "reaction": "1/24 LMW_DOC + 1/6 H2O -> 1/12 Acetate + 1/6 H2 + 1/6 H+ + 1/12 HCO3-",
        "k_value_name": "vmax_ferm",
        "limiters": ["LMW_DOC_ferm"],
        "bioenergetics": {"chi": 1.0, "dG_min": 1.25},
    },
    # R4: Hydrogenotrophic sulfate reduction (hySR)
    {
        "reaction_name": "R4_hySR",
        "reaction": "1/2 H2 + 1/8 SO4^2- + 1/8 H+ -> 1/8 HS + 1/2 H2O",
        "k_value_name": "vmax_hySR",
        "limiters": ["H2_hySR", "SO4"],
        "bioenergetics": {"chi": 1.0, "dG_min": 3.0},
    },
    # R5: Acetotrophic sulfate reduction (acSR)
    {
        "reaction_name": "R5_acSR",
        "reaction": "1/8 Acetate + 1/8 SO4^2- -> 1/8 HS + 1/4 HCO3-",
        "k_value_name": "vmax_acSR",
        "limiters": ["Ac_acSR", "SO4"],
        "bioenergetics": {"chi": 1.0, "dG_min": 1.25},
    },
    # R6: Hydrogenotrophic methanogenesis (hyME)
    {
        "reaction_name": "R6_hyME",
        "reaction": "1/2 H2 + 1/8 HCO3- + 1/8 H+ -> 1/8 CH4 + 3/8 H2O",
        "k_value_name": "vmax_hyME",
        "limiters": ["H2_hyME"],
        "bioenergetics": {"chi": 1.0, "dG_min": 1.25},
    },
    # R7: Acetotrophic methanogenesis (acME)
    {
        "reaction_name": "R7_acME",
        "reaction": "1/8 Acetate + 1/8 H2O -> 1/8 CH4 + 1/8 HCO3-",
        "k_value_name": "vmax_acME",
        "limiters": ["Ac_acME"],
        "bioenergetics": {"chi": 1.0, "dG_min": 2.0},
    },
    # R8: Anaerobic oxidation of methane (AOM via reverse methanogenesis)
    {
        "reaction_name": "R8_AOM",
        "reaction": "1/8 CH4 + 3/8 H2O -> 1/2 H2 + 1/8 HCO3- + 1/8 H+",
        "k_value_name": "vmax_AOM",
        "limiters": ["CH4_AOM"],
        "bioenergetics": {"chi": 1.0, "dG_min": 1.42},
    },
    # R9: Acetogenesis (acet)
    {
        "reaction_name": "R9_acetogenesis",
        "reaction": "1/2 H2 + 1/4 HCO3- + 1/8 H+ -> 1/8 Acetate + 1/2 H2O",
        "k_value_name": "vmax_acet",
        "limiters": ["H2_acet"],
        "bioenergetics": {"chi": 1.0, "dG_min": 1.25},
    },
    # R10: Acetotrophy (actr)
    {
        "reaction_name": "R10_acetotrophy",
        "reaction": "1/8 Acetate + 1/2 H2O -> 1/2 H2 + 1/4 HCO3- + 1/8 H+",
        "k_value_name": "vmax_actr",
        "limiters": ["Ac_actr"],
        "bioenergetics": {"chi": 1.0, "dG_min": 1.25},
    },
    # Sulfide buffering (FeS precipitation) keeping Sigma_H2S ~ 10 uM (Dale et al., 2008, Sec. 3.2)
    {
        "reaction_name": "R_sulfide_buffer",
        "reaction": "FeO + HS + H+ -> FeS + H2O",
        "k_value_name": "k_H2S_buf",
        "limiters": ["H2S_above_10uM"],
        "reaction_order": 1,
    },
]
