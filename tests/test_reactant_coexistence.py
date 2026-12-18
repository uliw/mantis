"""Tests for post-simulation reactant co-existence diagnostics."""

import numpy as np
import pytest
from mantis.diff_lib import check_reactant_coexistence, data_container


def test_reactant_coexistence_well_resolved():
    """Test that a smoothly resolved reaction front passes without warnings."""
    # 100 points over 10 cm, dz = 1 mm
    z = np.linspace(0.0005, 0.0995, 100)

    # Smooth front around z = 3 cm with width ~ 1 cm (spanning ~10 cells)
    z_front = 0.03
    width = 0.008
    o2 = 0.5 * (1.0 - np.tanh((z - z_front) / width))
    H2S_tot = 0.5 * (1.0 + np.tanh((z - z_front) / width))

    c = {"O2": o2, "H2S_tot": H2S_tot}

    results = check_reactant_coexistence(z, c, verbose=False)
    assert len(results) > 0
    sulfide_ox = next(r for r in results if r["name"] == "Sulfide Oxidation by O2")
    assert sulfide_ox["n_cells"] >= 6
    assert not sulfide_ox["is_warning"]


def test_reactant_coexistence_under_resolved_warning():
    """Test that an unresolved, single-cell collision triggers a co-existence warning."""
    # Coarse grid: dz = 1 cm, 20 cells
    z = np.arange(0.005, 0.205, 0.01)
    assert len(z) == 20

    # Very sharp step collision at cell 5
    o2 = np.zeros_like(z)
    H2S_tot = np.zeros_like(z)
    o2[:6] = [1.0, 0.8, 0.6, 0.4, 0.2, 0.05]
    # Remaining 15 elements: index 5 to 19 inclusive
    H2S_tot[5:] = [0.05, 0.3, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

    c = data_container({"O2": o2, "H2S_tot": H2S_tot})

    results = check_reactant_coexistence(z, c, verbose=True)
    sulfide_ox = next(r for r in results if r["name"] == "Sulfide Oxidation by O2")
    assert sulfide_ox["is_warning"]
    assert sulfide_ox["n_cells"] <= 2
    assert sulfide_ox["recommended_dz"] < sulfide_ox["dz_peak"]
    assert len(sulfide_ox["reasons"]) > 0


def test_reactant_coexistence_custom_pairs_and_aliases():
    """Test species aliases and custom reaction definitions."""
    z = np.linspace(0.001, 0.1, 50)
    fe2 = np.exp(-z / 0.02)
    h2s = 1.0 - np.exp(-z / 0.02)

    # Aliased names: c_fe2, c_h2s
    c = {"c_fe2": fe2, "c_h2s": h2s}

    custom_pairs = [
        {
            "name": "Custom FeS",
            "sp_A": "fe2",
            "sp_B": "H2S_tot",
            "k": 5e4,
            "D_eff": 5e-10,
        }
    ]

    results = check_reactant_coexistence(z, c, reaction_pairs=custom_pairs, verbose=False)
    assert len(results) == 1
    assert results[0]["name"] == "Custom FeS"
    assert results[0]["da_ii"] is not None
    assert results[0]["delta_phys"] is not None


def test_reactant_coexistence_ignores_distant_deep_maximum():
    """Regression: a large distant concentration (e.g. deep SMTZ H2S) must not trigger a false warning at a well-resolved shallow front."""
    # 400 cm core with fine 0.05 mm spacing near the shallow oxic front
    z_shallow = np.arange(0.000025, 0.005, 0.00005)
    z_deep = np.linspace(0.006, 4.0, 200)
    z = np.concatenate([z_shallow, z_deep])

    # Shallow well-resolved O2 / H2S front at z = 0.14 cm (~0.5 mm wide, >10 cells)
    o2 = 0.28 * 0.5 * (1.0 - np.tanh((z - 0.0014) / 0.0003))
    # Trace H2S at the shallow front (~1e-3 mM), rising to 15 mM deep in the core
    h2s = 0.001 * 0.5 * (1.0 + np.tanh((z - 0.0014) / 0.0003)) + 15.0 * (z / 4.0) ** 2

    c = {"O2": o2, "H2S_tot": h2s}
    k = {"H2S_tot_O2": 3.17e-4}  # ~1e7 cm^3/(umol*yr) in m^3/(mol*s)
    d_mol = {"O2": 1.2e-9, "H2S_tot": 1.0e-9}

    results = check_reactant_coexistence(z, c, k=k, D_mol=d_mol, verbose=False)
    sulfide_ox = next(r for r in results if r["name"] == "Sulfide Oxidation by O2")
    assert sulfide_ox["n_cells"] >= 10
    assert sulfide_ox["delta_phys"] is not None
    assert sulfide_ox["delta_phys"] > sulfide_ox["dz_peak"]
    assert not sulfide_ox["is_warning"]


def test_reactant_coexistence_broad_solid_liquid_front_no_false_warning():
    """Regression: a broad solid-liquid front spanning many cells with low peak flux must not warn on crude Da_II alone."""
    # Fine 0.05 mm grid over 2 cm (400 cells)
    z = np.arange(0.000025, 0.02, 0.00005)
    # High solid Fe3 (~300 mM) decaying smoothly over ~1 cm, meeting low dissolved H2S
    fe3 = 300.0 * np.exp(-z / 0.008)
    h2s = 0.01 * (1.0 - np.exp(-z / 0.005))

    c = {"Fe3": fe3, "H2S_tot": h2s}
    # Large stoichiometric k (e.g. Fe3_hs = 3952 cm^3/(umol*yr)) makes crude sqrt(D/(k*Fe3)) tiny
    k = {"Fe3_hs": 1.25e-4}
    d_mol = {"H2S_tot": 1.0e-9}

    results = check_reactant_coexistence(z, c, k=k, D_mol=d_mol, verbose=False)
    fe_hs = next(r for r in results if "Fe3 + H2S_tot" in r["name"])
    assert fe_hs["n_cells"] >= 50
    assert fe_hs["peak_flux_fraction"] < 0.05
    assert not fe_hs["is_warning"]


