"""Tests for bioenergetic isotope fractionation and opt-in back-flux modes."""
from __future__ import annotations

import numpy as np

from mantis import DiageneticModel
from mantis.diff_lib import data_container


def _build_isotope_model(tmp_path, extra_rxn_fields: str, extra_species: str = ""):
    species_py = tmp_path / "species.py"
    species_py.write_text(
        f"""
isotope_standards = {{
    "d34S": {{"standard": "VCDT", "ratio": 0.0441626, "unit": "mUr", "element": "S"}},
    "d18O": {{"standard": "VSMOW", "ratio": 0.0020052, "unit": "mUr", "element": "O"}},
}}

species = {{
    "Acetate": {{
        "formula": "CH3COO^-",
        "phase": "liquid",
        "D_mol": 1.0e-9,
        "bc_top": {{"Dirichlet": "5.0 mol/m^3"}},
        "bc_bot": {{"Neumann": 0.0}},
    }},
    "SO4": {{
        "formula": "SO4^2-",
        "phase": "liquid",
        "D_mol": 1.0e-9,
        "bc_top": {{"Dirichlet": "28.0 mol/m^3", "d34S": 21.0}},
        "bc_bot": {{"Neumann": 0.0}},
        "isotopes": {{"SO4_S32": "d34S"}},
    }},
    "H2S_tot": {{
        "formula": "HS^-",
        "phase": "liquid",
        "D_mol": 1.5e-9,
        "bc_top": {{"Dirichlet": "0.1 mol/m^3", "d34S": -10.0}},
        "bc_bot": {{"Neumann": 0.0}},
        "isotopes": {{"H2S_tot_S32": "d34S"}},
    }},
    "DIC": {{
        "formula": "HCO3^-",
        "phase": "liquid",
        "D_mol": 1.0e-9,
        "bc_top": {{"Dirichlet": "2.0 mol/m^3"}},
        "bc_bot": {{"Neumann": 0.0}},
    }},
    {extra_species}
}}
""",
        encoding="utf-8",
    )

    constants_py = tmp_path / "kinetic_constants.py"
    constants_py.write_text(
        """
kinetic_constants = {
    "vmax_SRB": "2.0 mol/(m^3*yr)",
    "K_Acetate": "0.05 mol/m^3",
    "K_SO4": "0.2 mol/m^3",
    "msr_alpha": 1.025,
    "msr_alpha_eq": 1.070,
}
""",
        encoding="utf-8",
    )

    reactions_py = tmp_path / "reactions.py"
    reactions_py.write_text(
        f"""
limiters = {{
    "Acetate": "1.0 / (c.Acetate + K_Acetate)",
    "SO4": "1.0 / (c.SO4 + K_SO4)",
}}

reactions = [
    {{
        "reaction_name": "acetoclastic_sr",
        "reaction": "Acetate + SO4 -> 2 HCO3- + HS-",
        "k_value_name": "vmax_SRB",
        "limiters": ["Acetate", "SO4"],
        "bioenergetics": {{
            "chi": 1.0,
            "m_atp": 1.0,
            "dG_atp": 45.0,
        }},
        "isotope_species": {{"SO4": "SO4_S32", "H2S_tot": "H2S_tot_S32"}},
        {extra_rxn_fields}
    }},
]
""",
        encoding="utf-8",
    )

    model = DiageneticModel(
        species=species_py,
        reactions=reactions_py,
        constants=constants_py,
        equations=tmp_path / "equations.py",
    )
    model.configure(
        temp=15.0,
        salinity=35.0,
        pressure=1.01325,
        pH=7.5,
        isotopes=True,
        w="0.1 cm/yr",
        phi=0.8,
        t_end="2 yr",
        dt_init="0.1 yr",
        dt_max="0.5 yr",
        max_depth="0.1 m",
        grid_setup=[[0.0, 0.1, 0.01, 0.01]],
        use_live_plot=False,
        generate_report=False,
    )
    model.setup()
    return model


def test_reversible_isotope_backflux_equilibrium_limit(tmp_path):
    """Verify reversible backflux preserves bulk rate and relaxes toward alpha_eq at F_T -> 0."""
    model = _build_isotope_model(
        tmp_path,
        extra_rxn_fields="""
        "isotope_fractionation": {"SO4_S32 to H2S_tot_S32": "msr_alpha"},
        "isotope_backflux": {
            "mode": "reversible",
            "alpha_fwd": "msr_alpha",
            "alpha_eq": "msr_alpha_eq",
        },
""",
    )
    eq_mod = model.mp.reactions_module
    N = len(model.mp.z)

    # Set concentrations near equilibrium (F_T = 0 -> R_net = 0, R_fwd = R_rev)
    c_test = data_container()
    c_test["Acetate"] = np.full(N, 1e-6)
    c_test["SO4"] = np.full(N, 10.0)
    c_test["DIC"] = np.full(N, 100.0)
    c_test["H2S_tot"] = np.full(N, 50.0)

    # Give SO4 and H2S identical isotope ratios (far from equilibrium fractionation alpha_eq = 1.07)
    r_std = 0.0441626
    f32 = 1.0 / (1.0 + r_std)
    c_test["SO4_S32"] = c_test["SO4"] * f32
    c_test["H2S_tot_S32"] = c_test["H2S_tot"] * f32

    _, rates = eq_mod.diagenetic_reactions(model.mp, c_test, model.mp.k)
    # Bulk net rate is zero at F_T = 0
    assert np.allclose(rates["F_T_acetoclastic_sr"], 0.0)
    assert np.allclose(rates["SO4"], 0.0)
    # Yet H2S_tot_S32 exchanges toward equilibrium enrichment (net positive flux of 32S into H2S)
    assert np.all(rates["H2S_tot_S32"] > 0.0)
    assert np.allclose(rates["SO4_S32"], -rates["H2S_tot_S32"])


def test_reservoir_exchange_backflux_wortmann2007(tmp_path):
    """Verify zero-net-mass reservoir exchange (Wortmann et al., 2007) leaves bulk SO4 untouched."""
    model = _build_isotope_model(
        tmp_path,
        extra_species="""
    "SO4_O16": {
        "formula": "SO4^2-",
        "phase": "liquid",
        "D_mol": 1.0e-9,
        "bc_top": {"Dirichlet": "27.94 mol/m^3"},
        "bc_bot": {"Neumann": 0.0},
    },
""",
        extra_rxn_fields="""
        "isotope_fractionation": {"SO4_S32 to H2S_tot_S32": "msr_alpha"},
        "isotope_backflux": {
            "mode": "reservoir_exchange",
            "bulk_species": "SO4",
            "iso_species": "SO4_O16",
            "kappa": 14.0,
            "basis": "gross",
            "epsilon_eq": 25.0,
            "reservoir_delta": 0.0,
            "standard_ratio": 0.0020052,
            "track_heavy": False,
        },
""",
    )
    eq_mod = model.mp.reactions_module
    N = len(model.mp.z)

    # Evaluate at equilibrium (F_T = 0) with gross exchange active
    c_test = data_container()
    c_test["Acetate"] = np.full(N, 1e-6)
    c_test["SO4"] = np.full(N, 10.0)
    c_test["DIC"] = np.full(N, 100.0)
    c_test["H2S_tot"] = np.full(N, 50.0)
    c_test["SO4_S32"] = c_test["SO4"] * 0.95
    c_test["H2S_tot_S32"] = c_test["H2S_tot"] * 0.95
    # Start SO4_O16 at d18O = 0 permil (depleted relative to eq +25 permil -> too much 16O)
    r_vsmow = 0.0020052
    c_test["SO4_O16"] = c_test["SO4"] * (1.0 / (1.0 + r_vsmow))

    _, rates = eq_mod.diagenetic_reactions(model.mp, c_test, model.mp.k)
    # Bulk SO4 net rate is 0 (zero net mass change from exchange!)
    assert np.allclose(rates["SO4"], 0.0)
    # SO4_O16 decreases as it exchanges toward +25 permil (enriched in 18O)
    assert np.all(rates["SO4_O16"] < 0.0)
