"""Kinetic and Monod parameters for Dale et al. (2008), Station S13 (Tables 2 & 3)."""
from __future__ import annotations

# Station S13 temperature T = 277.5 K (4.35 C), reference T_ref = 278.15 K, Q10 = 2.0
_T_CORR = 2.0 ** ((277.5 - 278.15) / 10.0)

kinetic_constants = {
    # Hydrolysis of labile POC (R1)
    "k_hyLAB": "0.017 1/yr",
    # Maximum substrate uptake rates (Table 3, S13, mol_substrate / (L_pw * yr) = kmol/(m^3*yr))
    # Table 3 vmax_ferm = 1.29 is on a 1 C (CH2O) basis (matching ~1.10-1.15 for Ac/CH4);
    # dividing by 6 converts to mol C6H12O6 / (m^3 * yr) and reconciles Fig. 2f (13 uM) with Fig. 2k (~6-7 nmol glu cm^-3 d^-1).
    "vmax_ferm": f"{(1.29e3 / 6.0) * _T_CORR} mol/(m^3*yr)",
    "vmax_hySR": f"{2.23e3 * _T_CORR} mol/(m^3*yr)",
    "vmax_acSR": f"{1.15e3 * _T_CORR} mol/(m^3*yr)",
    "vmax_hyME": f"{2.22e3 * _T_CORR} mol/(m^3*yr)",
    "vmax_acME": f"{1.12e3 * _T_CORR} mol/(m^3*yr)",
    "vmax_AOM": f"{1.10e3 * _T_CORR} mol/(m^3*yr)",
    "vmax_acet": f"{2.20e3 * _T_CORR} mol/(m^3*yr)",
    "vmax_actr": f"{1.10e3 * _T_CORR} mol/(m^3*yr)",
    # Half-saturation constants (Table 3, converted from M to mol/m^3 = mM)
    "K_LMW_DOC_ferm": "1.0 mol/m^3",      # 1e-3 M
    "K_SO4": "1.0 mol/m^3",               # 1e-3 M
    "K_H2_hySR": "1.0e-5 mol/m^3",        # 1e-8 M
    "K_Ac_acSR": "0.1 mol/m^3",           # 1e-4 M
    "K_H2_hyME": "1.0e-3 mol/m^3",        # 1e-6 M
    "K_Ac_acME": "5.0 mol/m^3",           # 5e-3 M
    "K_CH4_AOM": "1.5 mol/m^3",           # 1.5e-3 M
    "K_H2_acet": "1.0e-4 mol/m^3",        # 1e-7 M
    "K_Ac_actr": "1.0 mol/m^3",           # 1e-3 M
    "k_H2S_buf": "50.0 1/yr",            # Buffers HS- near 10 uM as in Dale et al. (2008) Sec. 3.2
}
