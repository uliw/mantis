"""Tests for Amend & Shock (2001) thermodynamic database, T/P corrections, and activity models."""
from __future__ import annotations

import numpy as np

from mantis.activity import (
    compute_activity_coefficient,
    conc_to_molality_factor,
    get_species_activity_factor,
    seawater_ionic_strength,
    water_activity,
)
from mantis.thermodynamics import ThermodynamicDatabase, p_sat_bar


def test_amend_2001_reaction_dgr0_at_25C_and_elevated_T():
    """Verify Delta_G_r^0(T) matches Amend & Shock (2001) tabulated values."""
    db = ThermodynamicDatabase()

    # 1. Acetoclastic sulfate reduction: Acetate- + SO4^2- -> 2 HCO3- + HS-
    dgr_25 = db.compute_reaction_dGr0(
        reactants=[(1.0, "Acetate-"), (1.0, "SO4^2-")],
        products=[(2.0, "HCO3-"), (1.0, "HS-")],
        temp_c=25.0,
    )
    assert np.isclose(dgr_25, -48.12, atol=0.05)

    # 2. AOM: CH4(aq) + SO4^2- -> HCO3- + HS- + H2O(l)
    dgr_aom_25 = db.compute_reaction_dGr0(
        reactants=[(1.0, "CH4(aq)"), (1.0, "SO4^2-")],
        products=[(1.0, "HCO3-"), (1.0, "HS-"), (1.0, "H2O(l)")],
        temp_c=25.0,
    )
    assert np.isclose(dgr_aom_25, -33.23, atol=0.05)

    # 3. Temperature interpolation (e.g. 10 C and 100 C)
    dgr_100 = db.compute_reaction_dGr0(
        reactants=[(1.0, "CH4(aq)"), (1.0, "SO4^2-")],
        products=[(1.0, "HCO3-"), (1.0, "HS-"), (1.0, "H2O(l)")],
        temp_c=100.0,
    )
    # At 100 C: HCO3(-594.11) + HS(-7.55 -> +7.55) + H2O(-243.08) - CH4(-43.17) - SO4(-743.94) = -42.53
    assert np.isclose(dgr_100, -42.53, atol=0.1)

    # 4. Vectorized T and P evaluation
    t_arr = np.array([2.0, 25.0, 50.0, 100.0])
    p_arr = np.array([300.0, 1.01325, 100.0, 200.0])
    dgr_vec = db.compute_reaction_dGr0(
        reactants=[(1.0, "H2(aq)"), (0.5, "O2(aq)")],
        products=[(1.0, "H2O(l)")],
        temp_c=t_arr,
        pressure_bar=p_arr,
    )
    assert dgr_vec.shape == (4,)
    assert np.isclose(dgr_vec[1], -263.17, atol=0.05)
    assert p_sat_bar(200.0) > 10.0


def test_user_thermodynamics_python_dict_override(tmp_path):
    """Verify user-provided Python dict thermodynamics file overrides and extends DB."""
    custom_file = tmp_path / "custom_thermo.py"
    custom_file.write_text(
        """
TEMPERATURES_C = (2.0, 25.0, 50.0)
THERMODYNAMIC_SPECIES = {
    "CustomFeOOH": {
        "formula": "FeOOH",
        "phase": "solid",
        "dGf0_kJ_mol": (-486.0, -488.6, -491.5),
        "V0_cm3_mol": 20.8,
        "aliases": ("Fe3",),
    },
    "ScalarProxy": -150.0,
}
""",
        encoding="utf-8",
    )
    db = ThermodynamicDatabase(user_file=custom_file)
    assert np.isclose(db.get_dGf0("Fe3", temp_c=25.0), -488.6, atol=1e-6)
    assert np.isclose(db.get_dGf0("ScalarProxy", temp_c=10.0), -150.0, atol=1e-6)

    # Species-level thermodynamic_species mapping
    sp_defs = {"POC_fast": {"formula": "CH2O", "phase": "solid", "thermodynamic_species": "Acetate-"}}
    assert np.isclose(db.get_dGf0("POC_fast", temp_c=25.0, species_defs=sp_defs), -369.33, atol=0.05)


def test_activity_models_and_molality():
    """Verify ideal, Davies, and B-dot activity coefficients and water activity."""
    I_sw = seawater_ionic_strength(35.0)
    assert 0.70 < I_sw < 0.75

    # Ideal -> gamma = 1
    assert compute_activity_coefficient(-2.0, 25.0, I_sw, model="ideal") == 1.0

    # Davies & B-dot for divalent anion (SO4^2-) at seawater I ~ 0.72
    g_davies = compute_activity_coefficient(-2.0, 25.0, I_sw, model="davies")
    g_bdot = compute_activity_coefficient(-2.0, 25.0, I_sw, model="b_dot", ion_size_a=4.0)
    assert 0.1 < g_davies < 0.4
    assert 0.1 < g_bdot < 0.4

    # Neutral gas salting-out in B-dot (> 1.0 in saline water)
    g_ch4 = compute_activity_coefficient(0.0, 25.0, I_sw, model="b_dot", is_neutral_gas=True)
    assert g_ch4 > 1.1

    # Water activity and molality conversion
    aw_sw = water_activity(35.0)
    assert 0.97 < aw_sw < 0.99
    mol_fac = conc_to_molality_factor(25.0, 35.0)
    assert np.isclose(mol_fac, 1.0e-3, rtol=0.03)

    # Solid phase always returns factor 1.0
    assert get_species_activity_factor("Pyrite", {}, 25.0, 35.0, phase="solid") == 1.0
