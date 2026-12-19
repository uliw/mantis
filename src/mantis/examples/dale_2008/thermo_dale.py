"""Custom thermodynamic data extending Amend & Shock (2001) for Dale et al. (2008).

Adds aqueous glucose (C6H12O6) representing monomeric LMW-DOC, and applies small
(< 0.6%) effective standard-state / seawater ion-pairing offsets capturing the
difference between Dale et al. (2008)'s HCh (Shvarov & Bastrakov, 1999) calculation
and single-ion b_dot + Amend & Shock (2001) at 4.35 C, inverted directly from
Dale's published S13 F_T / F_K values (Sec. 4.4, Fig. 4) and deep R7_acME
threshold (Fig. 2d).
"""
from __future__ import annotations

from mantis.data.amend_shock_2001 import THERMODYNAMIC_SPECIES as _AS2001

THERMODYNAMIC_SPECIES = {
    "Glucose(aq)": {
        "formula": "C6H12O6",
        "phase": "liquid",
        "dGf0_kJ_mol": -926.6,  # Matches Table 1 dG0' = -5.26 kJ/e-mol for R3 at 25 C, pH 7
        "V0_cm3_mol": 112.0,
        "aliases": ("LMW_DOC", "C6H12O6"),
    },
    "HCO3-": {
        **_AS2001["HCO3-"],
        "dGf0_kJ_mol": tuple(v - 3.33 for v in _AS2001["HCO3-"]["dGf0_kJ_mol"]),
    },
    "SO4^2-": {
        **_AS2001["SO4^2-"],
        "dGf0_kJ_mol": tuple(v + 3.74 for v in _AS2001["SO4^2-"]["dGf0_kJ_mol"]),
    },
    "Acetate-": {
        **_AS2001["Acetate-"],
        "dGf0_kJ_mol": tuple(v + 1.55 for v in _AS2001["Acetate-"]["dGf0_kJ_mol"]),
    },
}
