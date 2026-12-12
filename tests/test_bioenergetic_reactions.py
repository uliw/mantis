"""Tests for native Jin-Bethke bioenergetic reactions, CellProfile, and dynamic biomass."""
from __future__ import annotations

import numpy as np

from mantis import DiageneticModel
from mantis.diff_lib import cell_abundance, convert_reaction_constants


def test_cell_profile_downcore_decline():
    """Verify CellProfile scales rate constants downcore by orders of magnitude."""
    z = np.array([0.0, 0.09, 0.99, 9.99])
    prof = cell_abundance(mode="power_law", X0=1.0, z0=0.01, b=2.0)
    vals = prof.evaluate(z=z)
    assert np.isclose(vals[0], 1.0)
    assert np.isclose(vals[1], 0.01)
    assert np.isclose(vals[2], 1e-4)
    assert np.isclose(vals[3], 1e-6)

    # Integration with convert_reaction_constants
    class _MP:
        pass
    mp = _MP()
    mp.z = z
    k_out = convert_reaction_constants({"vmax": prof * "1.0 mol/(m^3*yr)"}, mp=mp)
    sec_per_yr = 365.25 * 86400.0
    assert np.allclose(k_out["vmax"], vals / sec_per_yr)


def test_bioenergetic_thermodynamic_shutdown_and_biomass(tmp_path):
    """End-to-end test: AOM / sulfate reduction stalls cleanly at thermodynamic threshold."""
    species_py = tmp_path / "species.py"
    species_py.write_text(
        """
species = {
    "Acetate": {
        "formula": "CH3COO^-",
        "phase": "liquid",
        "D_mol": 1.0e-9,
        "bc_top": {"Dirichlet": "2.0 mol/m^3"},
        "bc_bot": {"Neumann": 0.0},
    },
    "SO4": {
        "formula": "SO4^2-",
        "phase": "liquid",
        "D_mol": 1.0e-9,
        "bc_top": {"Dirichlet": "28.0 mol/m^3"},
        "bc_bot": {"Neumann": 0.0},
    },
    "DIC": {
        "formula": "HCO3^-",
        "phase": "liquid",
        "D_mol": 1.0e-9,
        "bc_top": {"Dirichlet": "2.0 mol/m^3"},
        "bc_bot": {"Neumann": 0.0},
    },
    "H2S_tot": {
        "formula": "HS^-",
        "phase": "liquid",
        "D_mol": 1.5e-9,
        "bc_top": {"Dirichlet": "0.0 mol/m^3"},
        "bc_bot": {"Neumann": 0.0},
    },
}
""",
        encoding="utf-8",
    )

    constants_py = tmp_path / "kinetic_constants.py"
    constants_py.write_text(
        """
from mantis.diff_lib import cell_abundance

X_cells = cell_abundance(mode="power_law", X0=1.0, z0=0.05, b=1.0)

kinetic_constants = {
    "vmax_SRB": X_cells * "5.0 mol/(m^3*yr)",
    "K_Acetate": "0.05 mol/m^3",
    "K_SO4": "0.2 mol/m^3",
}
""",
        encoding="utf-8",
    )

    reactions_py = tmp_path / "reactions.py"
    reactions_py.write_text(
        """
limiters = {
    "Acetate": "1.0 / (c.Acetate + K_Acetate)",
    "SO4": "1.0 / (c.SO4 + K_SO4)",
}

reactions = [
    {
        "reaction_name": "acetoclastic_sr",
        "reaction": "Acetate + SO4^2- -> 2 HCO3- + HS-",
        "k_value_name": "vmax_SRB",
        "limiters": ["Acetate", "SO4"],
        "bioenergetics": {
            "chi": 1.0,
            "m_atp": 1.0,
            "dG_atp": 45.0,
        },
    },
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
        activity_model="b_dot",
        w="0.1 cm/yr",
        phi=0.8,
        t_end="10 yr",
        dt_init="0.1 yr",
        dt_max="1.0 yr",
        max_depth="0.2 m",
        grid_setup=[[0.0, 0.2, 0.01, 0.01]],
        use_live_plot=False,
        generate_report=False,
    )
    res = model.run()

    # Auto-selected numerical Jacobian
    assert model.mp.use_numerical_jacobian is True
    # Concentrations remain strictly non-negative and physical
    assert np.all(np.asarray(res.c["Acetate"].value) >= -1e-12)
    assert np.all(np.asarray(res.c["SO4"].value) >= -1e-12)
    assert np.all(np.asarray(res.c["H2S_tot"].value) >= -1e-12)
    # Sulfate is reduced and sulfide is produced
    assert float(res.c["H2S_tot"].value[-1]) > 0.0

    # Direct check of F_T shutdown when products are high (endergonic regime)
    eq_mod = model.mp.reactions_module
    from mantis.diff_lib import data_container
    c_test = data_container()
    N = len(res.z)
    c_test["Acetate"] = np.full(N, 1e-6)
    c_test["SO4"] = np.full(N, 1e-3)
    c_test["DIC"] = np.full(N, 100.0)
    c_test["H2S_tot"] = np.full(N, 50.0)
    _, rates = eq_mod.diagenetic_reactions(model.mp, c_test, model.mp.k)
    assert np.all(rates["F_T_acetoclastic_sr"] == 0.0)
    assert np.all(rates["H2S_tot"] == 0.0)
