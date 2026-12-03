"""test_diagenetic_model.py

Unit and regression tests for DiageneticModel interface in mantis.model.
"""

from pathlib import Path

import pytest

from mantis import DiageneticModel

BASE_DIR = Path(__file__).resolve().parent.parent
EXP_DIR = BASE_DIR / "src" / "mantis" / "examples" / "velde_et_al_2016" / "with_isotopes"


def test_diagenetic_model_experiment_name_derivation():
    model = DiageneticModel(
        base_dir=EXP_DIR,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants_fast.py",
    )
    # Since caller frame is test_diagenetic_model.py, stem should be test_diagenetic_model
    assert model.experiment == "test_diagenetic_model"


def test_diagenetic_model_cli_empty_arg_query(capsys):
    model = DiageneticModel(
        base_dir=EXP_DIR,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants_fast.py",
        experiment="test_exp",
    )
    with pytest.raises(SystemExit) as exc_info:
        model.parse_cli_args(["--solver"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "--solver" in captured.out
    assert "coupled" in captured.out or "monolithic" in captured.out


def test_diagenetic_model_setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    eq_file = tmp_path / "test_setup_exp_equations.py"
    model = DiageneticModel(
        base_dir=tmp_path,
        species=EXP_DIR / "species.py",
        reactions=EXP_DIR / "reactions.py",
        constants=EXP_DIR / "kinetic_constants_fast.py",
        equations=eq_file,
        layout=EXP_DIR / "plot_layout.py",
        experiment="test_setup_exp",
    )
    model.configure(
        grid_setup=[["0 cm", "10 cm", "1 mm", "5 mm"]],
        t_end="1 day",
        phi=0.8,
        temp=10.0,
        salinity=35.0,
        pressure=1.013,
        bioirrigation={"BI0": 0.0, "depth": "0 cm"},
    )
    mp, c, k, species_transport, z, D_mol, rxn_fn = model.setup()
    assert len(species_transport) > 0
    assert hasattr(c, "SO4")
    assert hasattr(c, "Fe3")
    assert hasattr(c, "H2S_tot")
    assert hasattr(mp, "get_limiters")
    assert callable(mp.get_limiters)
    assert hasattr(mp, "isotope_standards")
    assert "d34S" in mp.isotope_standards
    assert mp.isotope_standards["d34S"]["unit"] == "mUr"
    assert hasattr(mp, "bc_SO4_S32")
    assert mp.bc_SO4_S32 > 0.0

    # Verify save_data produces d34S_<species>
    from mantis.diff_lib import save_data
    df, _ = save_data(mp, c, k, species_transport, z, D_mol, rxn_fn)
    assert "d34S_SO4" in df.columns
    assert "d34S_H2S_tot" in df.columns
    assert "d34S_FeS" in df.columns


def test_diagenetic_model_missing_species_file_exits(tmp_path, capsys):
    """Verify that a missing species file produces a suitable exit message and exits."""
    model = DiageneticModel(
        base_dir=tmp_path,
        species="nonexistent_species.py",
        reactions=EXP_DIR / "reactions.py",
        constants=EXP_DIR / "kinetic_constants_fast.py",
    )
    with pytest.raises(SystemExit) as exc_info:
        model.setup()
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "[MANTIS ERROR] Could not find species definitions file: 'nonexistent_species.py'" in captured.err
    assert "Current working directory:" in captured.err
    assert "Model directory:" in captured.err


def test_diagenetic_model_missing_reactions_file_exits(tmp_path, capsys):
    """Verify that a missing reactions file produces a suitable exit message and exits."""
    model = DiageneticModel(
        base_dir=tmp_path,
        species=EXP_DIR / "species.py",
        reactions="nonexistent_reactions.py",
        constants=EXP_DIR / "kinetic_constants_fast.py",
    )
    with pytest.raises(SystemExit) as exc_info:
        model.setup()
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "[MANTIS ERROR] Could not find declarative reactions file: 'nonexistent_reactions.py'" in captured.err
    assert "Current working directory:" in captured.err


def test_diagenetic_model_missing_constants_file_exits(tmp_path, capsys):
    """Verify that a missing constants file produces a suitable exit message and exits."""
    model = DiageneticModel(
        base_dir=tmp_path,
        species=EXP_DIR / "species.py",
        reactions=EXP_DIR / "reactions.py",
        constants="nonexistent_constants.py",
    )
    with pytest.raises(SystemExit) as exc_info:
        model.setup()
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "[MANTIS ERROR] Could not find reaction constants file: 'nonexistent_constants.py'" in captured.err


def test_diagenetic_model_finds_files_in_cwd(tmp_path, monkeypatch):
    """Verify that DiageneticModel finds simulation files in the current working directory."""
    import shutil
    shutil.copy(EXP_DIR / "species.py", tmp_path / "species.py")
    shutil.copy(EXP_DIR / "reactions.py", tmp_path / "reactions.py")
    shutil.copy(EXP_DIR / "kinetic_constants_fast.py", tmp_path / "kinetic_constants_fast.py")

    monkeypatch.chdir(tmp_path)
    model = DiageneticModel(
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants_fast.py",
    )
    assert model.species_file == (tmp_path / "species.py").resolve()
    assert model.reactions_file == (tmp_path / "reactions.py").resolve()
    assert model.constants_file == (tmp_path / "kinetic_constants_fast.py").resolve()


def test_diagenetic_model_finds_files_in_model_directory(tmp_path):
    """Verify that DiageneticModel finds simulation files in the directory where the model resides."""
    import shutil
    model_dir = tmp_path / "sim_subfolder"
    model_dir.mkdir()
    shutil.copy(EXP_DIR / "species.py", model_dir / "species.py")
    shutil.copy(EXP_DIR / "reactions.py", model_dir / "reactions.py")
    shutil.copy(EXP_DIR / "kinetic_constants_fast.py", model_dir / "kinetic_constants_fast.py")

    model = DiageneticModel(
        base_dir=model_dir,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants_fast.py",
    )
    assert model.species_file == (model_dir / "species.py").resolve()
    assert model.reactions_file == (model_dir / "reactions.py").resolve()
    assert model.constants_file == (model_dir / "kinetic_constants_fast.py").resolve()


def test_plot_summary_missing_layout_message(tmp_path, capsys):
    """Verify that plot_summary displays a suitable message when layout file is not found."""
    from mantis.diff_lib import data_container
    from mantis.model import DiageneticModelResult
    mp = data_container()
    mp.plot_name = "test_run"
    mp.max_depth = 1.0
    mp._caller_dir = str(tmp_path)
    result = DiageneticModelResult(
        mp=mp,
        c=data_container(),
        k=data_container(),
        species_list=[],
        z=[],
        D_mol=data_container(),
        diagenetic_reactions=None,
        converged="Yes",
        step=1,
        total_time=100.0,
        df=None,
    )
    res = result.plot_summary(layout_file="nonexistent_layout.py")
    assert res is None
    captured = capsys.readouterr()
    assert "[MANTIS ERROR] Plot layout file 'nonexistent_layout.py' not found." in captured.err


def test_diagenetic_model_generic_configure():
    """Verify that model.configure generically converts any parameter with physical units via Pint."""
    model = DiageneticModel(
        base_dir=EXP_DIR,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants_fast.py",
        experiment="test_generic_cfg",
    )
    model.configure(
        custom_depth="25 cm",
        custom_duration="5 kyr",
        custom_rate="0.1 /year",
        custom_velocity="1.5 cm/yr",
        custom_diffusion="2e-5 cm^2/s",
        custom_conc="0.05 mmol/L",
        custom_flux="1.2 mol/(m^2 * year)",
        custom_tuple=("2 cm", "10 cm"),
        custom_dict={"inner_len": "5 mm", "inner_time": "2 hours"},
        plain_string="arbitrary_text",
        plain_int=42,
        plain_float=3.14,
    )
    p = model.p_dict
    assert p["custom_depth"] == pytest.approx(0.25)
    assert p["custom_duration"] == pytest.approx(5000.0 * 365.25 * 86400.0, rel=1e-3)
    assert p["custom_rate"] == pytest.approx(0.1 / (365.25 * 86400.0), rel=1e-3)
    assert p["custom_velocity"] == pytest.approx(0.015 / (365.25 * 86400.0), rel=1e-3)
    assert p["custom_diffusion"] == pytest.approx(2e-9)
    assert p["custom_conc"] == pytest.approx(0.05)
    assert p["custom_flux"] == pytest.approx(1.2 / (365.25 * 86400.0), rel=1e-3)
    assert p["custom_tuple"] == (pytest.approx(0.02), pytest.approx(0.1))
    assert p["custom_dict"]["inner_len"] == pytest.approx(0.005)
    assert p["custom_dict"]["inner_time"] == pytest.approx(7200.0)
    assert p["plain_string"] == "arbitrary_text"
    assert p["plain_int"] == 42
    assert p["plain_float"] == 3.14


def test_resolve_and_prepare_equations_triggers_regen(tmp_path):
    """Verify resolve_and_prepare_equations regenerates equations when species, reactions, constants, or force_regen is updated."""
    import time

    from mantis.generate_equation_system import resolve_and_prepare_equations

    sp_file = tmp_path / "species.py"
    rxn_file = tmp_path / "test_reactions.py"
    kc_file = tmp_path / "kinetic_constants_fast.py"
    eq_file = tmp_path / "test_equations.py"

    import shutil
    shutil.copy(EXP_DIR / "species.py", sp_file)
    shutil.copy(EXP_DIR / "reactions.py", rxn_file)
    shutil.copy(EXP_DIR / "kinetic_constants_fast.py", kc_file)

    p_dict = {
        "experiment": "test",
        "species": str(sp_file),
        "reactions": str(rxn_file),
        "kinetic_constants": str(kc_file),
        "equations": str(eq_file),
    }

    # First call: generates equation file
    eq_mod, _, _ = resolve_and_prepare_equations(p_dict, base_dir=tmp_path)
    assert eq_file.exists()
    mtime_init = eq_file.stat().st_mtime

    # Immediate second call without changes: no regeneration
    time.sleep(0.05)
    eq_mod2, _, _ = resolve_and_prepare_equations(p_dict, base_dir=tmp_path)
    assert eq_file.stat().st_mtime == mtime_init

    # Touch species.py to make it newer
    time.sleep(0.05)
    sp_file.touch()
    eq_mod3, _, _ = resolve_and_prepare_equations(p_dict, base_dir=tmp_path)
    assert eq_file.stat().st_mtime > mtime_init
    mtime_after_sp = eq_file.stat().st_mtime

    # Touch kinetic_constants to make it newer
    time.sleep(0.05)
    kc_file.touch()
    eq_mod4, _, _ = resolve_and_prepare_equations(p_dict, base_dir=tmp_path)
    assert eq_file.stat().st_mtime > mtime_after_sp
    mtime_after_kc = eq_file.stat().st_mtime

    # Force regen flag
    time.sleep(0.05)
    p_dict["force_regen"] = True
    eq_mod5, _, _ = resolve_and_prepare_equations(p_dict, base_dir=tmp_path)
    assert eq_file.stat().st_mtime > mtime_after_kc


def test_exponential_bioturbation_profile():
    """Verify exponential bioturbation profile formula and configuration."""
    import numpy as np
    from mantis.diff_lib import compute_exponential_db

    z = np.array([0.0, 0.03, 0.06])
    Db0 = 10.0
    x_atten = 0.03
    db = compute_exponential_db(z, Db0, x_atten)
    np.testing.assert_allclose(db[0], 10.0)
    np.testing.assert_allclose(db[1], 10.0 / np.e)
    np.testing.assert_allclose(db[2], 10.0 / (np.e**2))


def test_all_species_exported_and_saved(tmp_path, monkeypatch):
    """Verify all species defined in species.py are exported to CSV/df and state .npz."""
    import numpy as np
    from mantis.diff_lib import save_data, save_state

    monkeypatch.chdir(tmp_path)
    model = DiageneticModel(
        base_dir=tmp_path,
        species=EXP_DIR / "species.py",
        reactions=EXP_DIR / "reactions.py",
        constants=EXP_DIR / "kinetic_constants_fast.py",
        equations=tmp_path / "test_export_exp_equations.py",
        layout=EXP_DIR / "plot_layout.py",
        experiment="test_export_exp",
    )
    model.configure(
        grid_setup=[["0 cm", "10 cm", "1 mm", "5 mm"]],
        t_end="1 day",
        phi=0.8,
        temp=5.0,
        salinity=35.0,
        pressure=50.0,
        bioturbation={"BT0": "10 cm^2/year", "profile": "exponential", "attenuation": "3 cm"},
    )
    mp, c, k, species_transport, z, D_mol, rxn_fn = model.setup()

    # Fe2_total initial value
    c.Fe2_total.setValue(1.0)

    df, _ = save_data(mp, c, k, species_transport, z, D_mol, rxn_fn)
    # Fe2_liq should be present in df even though include=False in species.py
    assert "c_Fe2_liq" in df.columns
    assert "c_Fe2_total" in df.columns
    assert np.all(df["c_Fe2_liq"] > 0.0)

    # State file should also contain Fe2_liq
    state_file = tmp_path / "test_state.npz"
    save_state(c, str(state_file), mp=mp)
    assert state_file.exists()
    loaded = np.load(str(state_file))
    assert "Fe2_liq" in loaded
    assert np.all(loaded["Fe2_liq"] > 0.0)


def test_diffusive_boundary_layer_stencil():
    """Verify that a diffusive boundary layer (DBL) reduces interfacial conductance."""
    import numpy as np
    from mantis.monolithic_solver import build_native_1d_transport_stencil

    z = np.linspace(0.001, 0.1, 10)
    dx = np.full(10, 0.01)
    phi = 0.8
    D = np.full(10, 1e-9)
    w = 1e-10

    # 1. Pure Dirichlet (no DBL)
    bc_dirichlet = {"type": "dissolved", "top": 28.0}
    ab_dir, b_dir = build_native_1d_transport_stencil(
        z=z, dx=dx, phi=phi, D_cell=D, w=w, bc_props=bc_dirichlet
    )

    # 2. Robin with DBL (delta = 0.5 mm = 0.0005 m)
    bc_dbl = {"type": "dissolved", "top": 28.0, "dbl": 0.0005}
    ab_dbl, b_dbl = build_native_1d_transport_stencil(
        z=z, dx=dx, phi=phi, D_cell=D, w=w, bc_props=bc_dbl
    )

    assert ab_dir.shape == (3, 10)
    assert ab_dbl.shape == (3, 10)
    # The added DBL series resistance must lower interfacial exchange conductance
    assert b_dbl[0] < b_dir[0]
    assert ab_dbl[1, 0] < ab_dir[1, 0]


def test_diffusive_boundary_layer_configure():
    """Verify that model.configure correctly parses and converts DBL units."""
    import numpy as np
    from mantis import DiageneticModel
    model = DiageneticModel()
    model.configure(diffusive_boundary_layer="0.05 cm")
    assert np.isclose(model.p_dict["diffusive_boundary_layer"], 0.0005)
    assert np.isclose(model.p_dict["dbl"], 0.0005)


def test_coupled_speciation_auto_numerical_jacobian(tmp_path):
    """Verify that coupled non-linear speciation auto-enables numerical jacobian unless explicitly set."""
    eq_file = tmp_path / "test_auto_jac_eq.py"
    model = DiageneticModel(
        base_dir=tmp_path,
        species=EXP_DIR / "species.py",
        reactions=EXP_DIR / "reactions.py",
        constants=EXP_DIR / "kinetic_constants_fast.py",
        equations=eq_file,
    )
    model.configure(
        temp=10.0,
        salinity=35.0,
        pressure=1.013,
        enable_iron_speciation=True,
        beta_FeHS=251.2,
    )
    model.setup()
    assert model.p_dict["use_numerical_jacobian"] is True
    assert model.mp.use_numerical_jacobian is True

    # When explicitly overridden to False by user, should respect user setting
    model2 = DiageneticModel(
        base_dir=tmp_path,
        species=EXP_DIR / "species.py",
        reactions=EXP_DIR / "reactions.py",
        constants=EXP_DIR / "kinetic_constants_fast.py",
        equations=eq_file,
    )
    model2.configure(
        temp=10.0,
        salinity=35.0,
        pressure=1.013,
        enable_iron_speciation=True,
        beta_FeHS=251.2,
        use_numerical_jacobian=False,
    )
    model2.setup()
    assert model2.p_dict["use_numerical_jacobian"] is False
    assert getattr(model2.mp, "use_numerical_jacobian", False) is False


def test_uncoupled_fixed_ph_selects_analytical_jacobian(tmp_path):
    """Verify that uncoupled / static scalar speciation with fixed pH selects analytical Jacobian."""
    eq_file = tmp_path / "test_ana_jac_eq.py"
    model = DiageneticModel(
        base_dir=tmp_path,
        species=EXP_DIR / "species.py",
        reactions=EXP_DIR / "reactions.py",
        constants=EXP_DIR / "kinetic_constants_fast.py",
        equations=eq_file,
    )
    model.configure(temp=10.0, salinity=35.0, pressure=1.013)
    # Default Velde 2016 has fixed pH, constant Fe2 partition -> uncoupled
    model.setup()
    assert model.p_dict["use_numerical_jacobian"] is False
    assert model.mp.use_numerical_jacobian is False


def test_missing_ph_warning_only_when_reactions_require_ph(tmp_path, capsys):
    """Verify that models without pH only fail/warn if reactions or species actually depend on pH."""
    # 1. Model that does NOT use pH (like nbk/start_here)
    start_here_dir = BASE_DIR / "nbk" / "start_here"
    if (start_here_dir / "species.py").exists():
        eq_file = tmp_path / "test_no_ph_eq.py"
        model_no_ph = DiageneticModel(
            base_dir=start_here_dir,
            species="species.py",
            reactions="reactions.py",
            constants="kinetic_constants.py",
            equations=eq_file,
        )
        # Should set up cleanly without error even though pH is not defined
        model_no_ph.configure(temp=10.0, salinity=35.0, pressure=1.013)
        model_no_ph.setup()
        assert model_no_ph.mp.pH is None

    # 2. Model that DOES use pH (Velde 2016), but with pH omitted
    # Create temporary species without Hplus
    tmp_species = tmp_path / "species.py"
    tmp_reactions = tmp_path / "reactions.py"
    tmp_constants = tmp_path / "kinetic_constants.py"
    
    # Read Velde species and remove Hplus definition
    with open(EXP_DIR / "species.py") as f:
        sp_content = f.read()
    # Write a species file with acid_base speciation that depends on Hplus/pH
    with open(tmp_species, "w") as f:
        f.write(
            "species = {\n"
            "    'H2S_tot': {'phase': 'liquid', 'include': True, 'bc_top': {'Dirichlet': 0.0}},\n"
            "    'HS': {'phase': 'liquid', 'include': False},\n"
            "}\n"
            "speciation = {\n"
            "    'sulfide_acid_base': {\n"
            "        'type': 'acid_base',\n"
            "        'primary': 'H2S_tot',\n"
            "        'species': {\n"
            "            'HS': {'phase': 'liquid', 'fraction': 'Ka1 / (Hplus + Ka1)'},\n"
            "        },\n"
            "    },\n"
            "}\n"
        )
    with open(tmp_reactions, "w") as f:
        f.write(
            "reactions = [{'reaction_name': 'r1', 'reaction': '1 HS -> 1 H2S_tot', 'k_value_name': 'k1'}]\n"
        )
    with open(tmp_constants, "w") as f:
        f.write(
            "def get_reaction_constants(pH, phi, k_values={}):\n"
            "    return {}, {'k1': 1.0}\n"
        )

    model_needs_ph = DiageneticModel(
        base_dir=tmp_path,
        species=tmp_species,
        reactions=tmp_reactions,
        constants=tmp_constants,
        equations=tmp_path / "eq.py",
    )
    model_needs_ph.configure(temp=10.0, salinity=35.0, pressure=1.013)
    with pytest.raises(SystemExit) as exc_info:
        model_needs_ph.setup()
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "[MANTIS ERROR] pH is not defined in the model, but is required" in captured.err


def test_purely_diffusive_model_reactions_none(tmp_path, monkeypatch):
    """Verify that setting reactions=None runs purely diffusive transport without requiring reactions.py or constants."""
    monkeypatch.chdir(tmp_path)
    sp_file = tmp_path / "species.py"
    sp_file.write_text(
        "species = {\n"
        "    'Tracer': {\n"
        "        'phase': 'liquid',\n"
        "        'include': True,\n"
        "        'formula': 'Tracer',\n"
        "        'diffusion': {'m0': 5.0, 'm1': 0.2},\n"
        "        'bc_top': {'Dirichlet': 10.0},\n"
        "        'bc_bottom': {'Neumann': 0.0},\n"
        "    }\n"
        "}\n"
    )
    model = DiageneticModel(
        base_dir=tmp_path,
        species=sp_file,
        reactions=None,
        constants=None,
    )
    assert model.is_diffusion_only is True
    model.configure(
        grid_setup=[["0 cm", "20 cm", "2 mm", "2 mm"]],
        t_end="2 days",
        dt_max="1 day",
        temp=10.0,
        salinity=0.0,
        pressure=1.0,
        phi=0.8,
    )
    res = model.run()
    assert res is not None
    # Verify that tracer has diffused into top cells and concentration decreases with depth
    tracer_vals = model._c.Tracer.value
    assert 9.0 < tracer_vals[0] <= 10.0
    assert tracer_vals[0] > tracer_vals[10] > tracer_vals[-1]
    assert tracer_vals[-1] == pytest.approx(0.0, abs=1e-3)


def test_purely_diffusive_model_empty_reactions_list(tmp_path, monkeypatch):
    """Verify that an empty reactions list (reactions = []) is recognized as diffusion-only."""
    monkeypatch.chdir(tmp_path)
    sp_file = tmp_path / "species.py"
    sp_file.write_text(
        "species = {\n"
        "    'Tracer': {\n"
        "        'phase': 'liquid',\n"
        "        'include': True,\n"
        "        'formula': 'Tracer',\n"
        "        'diffusion': {'m0': 5.0, 'm1': 0.2},\n"
        "        'bc_top': {'Dirichlet': 5.0},\n"
        "        'bc_bottom': {'Neumann': 0.0},\n"
        "    }\n"
        "}\n"
    )
    rxn_file = tmp_path / "reactions.py"
    rxn_file.write_text("reactions = []\n")

    model = DiageneticModel(
        base_dir=tmp_path,
        species=sp_file,
        reactions=rxn_file,
        constants=None,
    )
    assert model.is_diffusion_only is True
    model.configure(
        grid_setup=[["0 cm", "5 cm", "1 mm", "1 mm"]],
        t_end="1 day",
        dt_max="1 day",
        temp=10.0,
        salinity=0.0,
        pressure=1.0,
        phi=0.8,
    )
    res = model.run()
    assert res is not None
    assert 4.5 < model._c.Tracer.value[0] <= 5.0


def test_diagenetic_model_blas_threads_config_and_cli(tmp_path):
    """Verify blas_threads configuration, validation, and CLI parsing."""
    sp_file = tmp_path / "species.py"
    sp_file.write_text(
        "species = {\n"
        "    'Tracer': {\n"
        "        'phase': 'liquid',\n"
        "        'include': True,\n"
        "        'formula': 'Tracer',\n"
        "        'diffusion': {'m0': 5.0, 'm1': 0.2},\n"
        "        'bc_top': {'Dirichlet': 5.0},\n"
        "        'bc_bottom': {'Neumann': 0.0},\n"
        "    }\n"
        "}\n"
    )
    rxn_file = tmp_path / "reactions.py"
    rxn_file.write_text("reactions = []\n")

    model = DiageneticModel(
        base_dir=tmp_path,
        species=sp_file,
        reactions=rxn_file,
        constants=None,
        experiment="test_blas_threads",
    )
    assert model.p_dict["blas_threads"] is None

    model.configure(blas_threads=2)
    assert model.p_dict["blas_threads"] == 2
    assert model.mp.blas_threads == 2

    model.configure(blas_threads=None)
    assert model.p_dict["blas_threads"] is None
    assert model.mp.blas_threads is None

    for bad in (0, -3, True, "abc", 1.5):
        with pytest.raises(ValueError, match="blas_threads"):
            model.configure(blas_threads=bad)

    model.parse_cli_args(["--blas-threads", "3"])
    assert model.p_dict["blas_threads"] == 3
    assert model.mp.blas_threads == 3


def test_diagenetic_model_scalar_and_depth_linear_temp(tmp_path):
    """Verify scalar float temp works and [T_top, T_bot] interpolates linearly in depth."""
    import numpy as np
    from mantis.diff_lib import diff_coeff

    sp_file = tmp_path / "species.py"
    sp_file.write_text(
        "species = {\n"
        "    'Tracer': {\n"
        "        'phase': 'liquid',\n"
        "        'include': True,\n"
        "        'formula': 'Tracer',\n"
        "        'diffusion': {'m0': 5.0, 'm1': 0.2},\n"
        "        'bc_top': {'Dirichlet': 1.0},\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    rxn_file = tmp_path / "reactions.py"
    rxn_file.write_text("reactions = []\n", encoding="utf-8")

    # 1. Scalar float temperature
    m_scalar = DiageneticModel(
        base_dir=tmp_path,
        species=sp_file,
        reactions=rxn_file,
        constants=None,
        experiment="test_temp_scalar",
    )
    m_scalar.configure(
        grid_setup=[["0 m", "1 m", "0.01 m", "0.1 m"]],
        temp=10.0,
        salinity=0.0,
        pressure=1.0,
        phi=0.8,
    )
    mp_s, _c, _k, _sp, _z, d_mol_s, _fn = m_scalar.setup()
    expected_d_const = diff_coeff(10.0, 5.0, 0.2, 0.8, S=0.0, P=mp_s.pressure_profile)
    assert np.allclose(d_mol_s.Tracer, expected_d_const, rtol=1e-12, atol=0.0)

    # 2. [T_top, T_bot] on a stretched non-uniform grid: must vary linearly in physical depth z
    m_grad = DiageneticModel(
        base_dir=tmp_path,
        species=sp_file,
        reactions=rxn_file,
        constants=None,
        experiment="test_temp_grad",
    )
    m_grad.configure(
        grid_setup=[["0 m", "10 m", "0.01 m", "1.0 m"]],
        temp=[4.0, 19.0],
        salinity=0.0,
        pressure=1.0,
        phi=0.8,
    )
    mp_g, _c, _k, _sp, z_g, d_mol_g, _fn = m_grad.setup()
    expected_t_z = 4.0 + 15.0 * (z_g / float(mp_g.max_depth))
    expected_d_z = diff_coeff(expected_t_z, 5.0, 0.2, 0.8, S=0.0, P=mp_g.pressure_profile)
    assert np.allclose(d_mol_g.Tracer, expected_d_z, rtol=1e-12, atol=0.0)


def test_diagenetic_model_warranty_mentions_mantis(capsys):
    """Verify _display_warranty cites Mantis rather than ESBMTK."""
    model = DiageneticModel(
        base_dir=EXP_DIR,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants_fast.py",
        experiment="test_warranty",
    )
    model._display_warranty(lambda _pkg: "0.9.4")
    out = capsys.readouterr().out
    assert "Mantis" in out
    assert "ESBMTK" not in out


def test_check_peclet_numbers_liquid_phase_warning(capsys):
    """Verify check_peclet_numbers warns for modern phase='liquid' species when Pe > 2."""
    from mantis.diff_lib import Mesh1D, check_peclet_numbers, data_container

    mesh = Mesh1D(dx=0.1, nx=10)
    mp = data_container({"w": 1.0, "advection": 0.0})
    d_mol = data_container({"Tracer": 1e-3, "D_bio": 0.0})
    bc_map = {"Tracer": {"type": "Dirichlet", "phase": "liquid"}}

    check_peclet_numbers(mesh, mp, d_mol, ["Tracer"], bc_map)
    out = capsys.readouterr().out
    assert "Tracer" in out
    assert "Pe > 2" in out









