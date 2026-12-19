"""Species definitions for Dale et al. (2008), Station S13 (Skagerrak, Denmark)."""
from __future__ import annotations

# Diffusivities use Boudreau (1997, Table 4.6) / Schulz (2000) linear T coefficients (m0, m1)
# in 10^-6 cm^2/s pure water, scaled to seawater viscosity and tortuosity by Mantis diff_coeff()
# at S13 in situ T = 4.35 C, S = 34.5, P = 40 bar. (Reproduces Dale Table 2 at 0 C within ~0.5%.)
_CM2_YR_TO_M0 = 1.0e6 / (365.25 * 86400.0)

# Dry sediment density rho_s = 2.5 g/cm^3 = 2.5e6 g/m^3.
# Note: Dale et al. (2008) Table 2 lists POC_0 = 1.39e-4 mol/g (347.5 mol/m^3 = 0.167 wt% C),
# which cannot sustain Table 4's integrated hydrolysis rate (R_hydr_LAB = 95.3 nmol glu cm^-2 d^-1)
# or SRR (315 nmol SO4 cm^-2 d^-1). Their text (p. 2886-2888) cites ~0.38-0.39 wt% C.
# With surface sedimentation rate w = 0.50 cm/yr at phi_0 = 0.50 (Dale et al., 2008, Table 2c),
# 834.0 mol/m^3 (0.40 wt% C) matches Table 4's R_hydr_LAB = 95.3 nmol glu cm^-2 d^-1 and
# 5.6% hydrolysis fraction in 75-120 cm.

species = {
    "POC_LAB": {
        "formula": "CH2O",
        "phase": "solid",
        "bc_top": {"Dirichlet": "834.0 mol/m^3"},
        "bc_bot": {"Neumann": 0.0},
    },
    "LMW_DOC": {
        "formula": "C6H12O6",
        "phase": "liquid",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 0.95, "m1": 0.038},  # D0(0C,sw)~29, D0(4.35C,sw)~34 cm^2/yr
        "bc_top": {"Dirichlet": "2.3e-3 mol/m^3"},  # 2.3 uM
        "bc_bot": {"Neumann": 0.0},
    },
    "Acetate": {
        "formula": "CH3COO^-",
        "phase": "liquid",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 4.81, "m1": 0.193},  # D0(0C,sw)=144.9, D0(4.35C,sw)=169.0 cm^2/yr
        "bc_top": {"Dirichlet": "0.100 mol/m^3"},  # 100 uM
        "bc_bot": {"Neumann": 0.0},
    },
    "H2": {
        "formula": "H2",
        "phase": "liquid",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 20.2, "m1": 0.575},  # D0(0C,sw)=608.5, D0(4.35C,sw)=679.2 cm^2/yr
        "bc_top": {"Dirichlet": "1.0e-7 mol/m^3"},  # 0.1 nM
        "bc_bot": {"Neumann": 0.0},
    },
    "SO4": {
        "formula": "SO4^2-",
        "phase": "liquid",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 4.88, "m1": 0.232},  # D0(0C,sw)=147.0, D0(4.35C,sw)=176.2 cm^2/yr
        "bc_top": {"Dirichlet": "22.0 mol/m^3"},  # 22 mM
        "bc_bot": {"Neumann": 0.0},
    },
    "CH4": {
        "formula": "CH4",
        "phase": "liquid",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 7.67, "m1": 0.256},  # D0(0C,sw)=231.0, D0(4.35C,sw)=262.8 cm^2/yr
        "bc_top": {"Dirichlet": "1.0e-6 mol/m^3"},  # 1.0 nM
        "bc_bot": {"Dirichlet": "8.0 mol/m^3"},    # 8.0 mM at L = 200 cm
    },
    "HCO3": {
        "formula": "HCO3^-",
        "phase": "liquid",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 146.0 * _CM2_YR_TO_M0 * 100.0, "m1": 0.0},
        "bc_top": {"Dirichlet": "20.0 mol/m^3"},
        "bc_bot": {"Dirichlet": "20.0 mol/m^3"},
    },
    "H2S_tot": {
        "formula": "HS^-",
        "phase": "liquid",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 160.0 * _CM2_YR_TO_M0, "m1": 0.0},
        "bc_top": {"Dirichlet": "0.01 mol/m^3"},
        "bc_bot": {"Neumann": 0.0},
    },
    "S_precip": {
        "formula": "FeS",
        "phase": "solid",
        "bc_top": {"Robin": "0.0 umol/(cm^2*yr)"},
        "bc_bot": {"Neumann": 0.0},
    },
    "Fe_buf": {
        "formula": "FeO",
        "phase": "solid",
        "bc_top": {"Robin": "500.0 umol/(cm^2*yr)"},
        "bc_bot": {"Neumann": 0.0},
    },
}

speciation = {
    "sulfide_acid_base": {
        "type": "acid_base",
        "primary": "H2S_tot",
        "constants": {"pKa1": 7.0},
        "species": {
            "HS": {
                "phase": "liquid",
                "formula": "HS-",
                "fraction": "Ka1 / (Hplus + Ka1)",
                "include_in_TA": 1.0,
            },
            "H2S": {
                "phase": "liquid",
                "formula": "H2S",
                "fraction": "Hplus / (Hplus + Ka1)",
            },
        },
    },
}
