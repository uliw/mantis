"""Tests for post-simulation reactant co-existence diagnostics."""

import numpy as np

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


def test_reactant_coexistence_deep_smtz_uses_recommend_grid_setup(capsys):
    """Deep sharp SMTZ with trace surface CH4 localizes front_bounds and prints optimized grid_setup."""
    from mantis.diff_lib import recommend_grid_setup

    # 40 m core: fine top 4 cm, grading to ~25 cm around 15 m and 60 cm near bottom
    z_top = np.arange(0.000025, 0.005, 0.00005)
    z_mid = np.geomspace(0.0055, 14.0, 120)
    z_deep = np.arange(14.25, 40.0, 0.25)
    z = np.concatenate([z_top, z_mid, z_deep])

    # Shallow well-resolved O2 + H2S front at 0.3 cm
    o2 = 0.28 * 0.5 * (1.0 - np.tanh((z - 0.003) / 0.0003))
    h2s = 0.01 * 0.5 * (1.0 + np.tanh((z - 0.003) / 0.0003))

    # Deep sharp SMTZ at 15.0 m, plus trace CH4 = 1e-6 mM near z = 0
    so4 = 28.2 * 0.5 * (1.0 - np.tanh((z - 15.0) / 0.12))
    ch4 = 10.0 * 0.5 * (1.0 + np.tanh((z - 15.0) / 0.12)) + 1e-6 * np.exp(-z / 0.5)

    c = {"O2": o2, "H2S_tot": h2s, "SO4": so4, "CH4": ch4}
    k = {"H2S_tot_O2": 3.17e-1, "k_AOM": 6.57e-6}
    d_mol = {"O2": 1.2e-9, "H2S_tot": 1.0e-9, "SO4": 6.0e-10, "CH4": 8.0e-10}

    results = check_reactant_coexistence(z, c, k=k, D_mol=d_mol, verbose=True)
    out = capsys.readouterr().out

    smtz = next(r for r in results if "Methane Oxidation by SO4" in r["name"])
    assert smtz["front_bounds"][0] > 10.0, f"Expected localized deep front, got {smtz['front_bounds']}"
    assert smtz["front_bounds"][1] < 20.0
    assert smtz["is_warning"]
    assert "Action recommended: Update grid_setup" in out
    assert "grid_setup=[" in out
    assert "refine the mesh around z =" not in out

    rec = recommend_grid_setup(z, results, verbose=False, force=True, refine_only=True)
    assert rec is not None
    assert rec["n_recommended"] < 3000, f"Unexpectedly huge grid: {rec['n_recommended']}"

    # Verify refine_only + physical-distance grading preserves fine top/suboxic spacing
    from mantis.diff_lib import make_grid_from_sections

    _, z_new = make_grid_from_sections(rec["grid_setup"], verbose=False)
    dz_new = np.diff(z_new)
    top_mask = z_new[:-1] < 0.04
    assert np.all(dz_new[top_mask] < 0.005), f"Top/suboxic spacing coarsened excessively: max={dz_new[top_mask].max()}"


def test_save_and_read_state_interpolates_across_grids(tmp_path):
    """save_state stores _z and read_state interpolates species profiles onto a different grid."""
    from mantis.diff_lib import read_state, save_state

    z_old = np.linspace(0.0, 10.0, 51)
    c_old = data_container({"SO4": 28.0 - 2.0 * z_old, "CH4": 0.5 * z_old})
    mp_old = data_container({"z": z_old})
    state_file = tmp_path / "state_with_z.npz"
    save_state(c_old, state_file, mp=mp_old)

    with np.load(state_file) as data:
        assert "_z" in data.files
        np.testing.assert_allclose(data["_z"], z_old)

    # Interpolate onto a finer, shifted grid
    z_new = np.linspace(0.0, 10.0, 101)
    c_new = data_container({"SO4": np.zeros_like(z_new), "CH4": np.zeros_like(z_new)})
    loaded = read_state(c_new, state_file, z=z_new)
    assert loaded is True
    np.testing.assert_allclose(c_new["SO4"], 28.0 - 2.0 * z_new, atol=1e-12)
    np.testing.assert_allclose(c_new["CH4"], 0.5 * z_new, atol=1e-12)

    # Legacy file without _z loads cleanly when lengths match
    legacy_file = tmp_path / "state_legacy.npz"
    np.savez_compressed(legacy_file, SO4=c_old["SO4"], CH4=c_old["CH4"])
    c_same = data_container({"SO4": np.zeros_like(z_old), "CH4": np.zeros_like(z_old)})
    assert read_state(c_same, legacy_file, z=z_old) is True
    np.testing.assert_allclose(c_same["SO4"], c_old["SO4"])

    # Legacy file without _z rescales by normalized index when grid lengths differ
    c_rescaled = data_container({"SO4": np.zeros_like(z_new), "CH4": np.zeros_like(z_new)})
    assert read_state(c_rescaled, legacy_file, z=z_new) is True
    np.testing.assert_allclose(c_rescaled["SO4"], 28.0 - 2.0 * z_new, atol=1e-12)

    # Domain length change with _z: shorter domain truncates, longer domain extends with bottom value
    z_short = np.linspace(0.0, 5.0, 26)
    c_short = data_container({"SO4": np.zeros_like(z_short), "CH4": np.zeros_like(z_short)})
    assert read_state(c_short, state_file, z=z_short) is True
    np.testing.assert_allclose(c_short["SO4"], 28.0 - 2.0 * z_short, atol=1e-12)

    z_long = np.linspace(0.0, 15.0, 76)
    c_long = data_container({"SO4": np.zeros_like(z_long), "CH4": np.zeros_like(z_long)})
    assert read_state(c_long, state_file, z=z_long) is True
    np.testing.assert_allclose(c_long["SO4"][z_long >= 10.0], 8.0, atol=1e-12)


def test_auto_refine_grid_configure_defaults_and_override(tmp_path):
    """auto_refine_grid is enabled by default and configurable via DiageneticModel.configure."""
    from mantis import DiageneticModel

    model = DiageneticModel(base_dir=tmp_path)
    assert model.p_dict["auto_refine_grid"] is True
    assert model.p_dict["max_auto_refinements"] == 2

    model.configure(auto_refine_grid=False, max_auto_refinements=3)
    assert model.p_dict["auto_refine_grid"] is False
    assert model.p_dict["max_auto_refinements"] == 3
