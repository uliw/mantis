"""Unit tests for seawater viscosity, temperature/salinity/pressure diffusion, and solute bioturbation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mantis import DiageneticModel
from mantis.diff_lib import (
    DEFAULT_PRESSURE_BAR,
    DEFAULT_SALINITY,
    boudreau_o2,
    check_peclet_numbers,
    data_container,
    diff_coeff,
    get_flux,
    seawater_viscosity,
)
from mantis.model import DiageneticModelResult
from mantis.monolithic_solver import (
    MonolithicNewtonSystem,
    build_native_1d_transport_stencil,
    build_two_phase_mixed_stencil,
)
from mantis.seawater_carbonate import calc_seawater_density


def _write_minimal_files(
    target_dir: Path,
    species_code: str,
    reactions_code: str = "reactions = []\n",
    constants_code: str = "kinetic_constants = {}\n",
) -> None:
    """Write minimal declarative model files for unit tests."""
    (target_dir / "species.py").write_text(species_code, encoding="utf-8")
    (target_dir / "reactions.py").write_text(reactions_code, encoding="utf-8")
    (target_dir / "kinetic_constants.py").write_text(constants_code, encoding="utf-8")


def test_seawater_viscosity_values_and_monotonicity():
    """Verify Kestin/Boudreau (1997 Eq. 4.18) seawater viscosity values, monotonicity, and proxies."""
    assert pytest.approx(DEFAULT_SALINITY) == 0.0
    assert pytest.approx(DEFAULT_PRESSURE_BAR) == 1.0

    # Known reference values (marelac::viscosity / Boudreau 1997 Eq. 4.18)
    mu_0_0 = seawater_viscosity(0.0, S=0.0, P=1.01)
    mu_20_0 = seawater_viscosity(20.0, S=0.0, P=1.01)
    mu_25_35 = seawater_viscosity(25.0, S=35.0, P=1.01)
    mu_25_35_hiP = seawater_viscosity(25.0, S=35.0, P=500.0)

    assert pytest.approx(1.790845, rel=1e-5) == mu_0_0
    assert pytest.approx(1.007958, rel=1e-5) == mu_20_0
    assert pytest.approx(0.966248, rel=1e-5) == mu_25_35
    assert mu_25_35 > seawater_viscosity(25.0, S=0.0, P=1.01)
    assert mu_0_0 > mu_20_0 > seawater_viscosity(25.0, S=0.0, P=1.01)
    assert mu_25_35_hiP != pytest.approx(mu_25_35, rel=1e-4)

    # Array and .value proxy support
    t_arr = np.array([0.0, 10.0, 25.0])
    s_proxy = SimpleNamespace(value=np.array([0.0, 35.0, 35.0]))
    mu_arr = seawater_viscosity(SimpleNamespace(value=t_arr), S=s_proxy, P=1.01)
    assert isinstance(mu_arr, np.ndarray)
    assert mu_arr.shape == (3,)
    assert pytest.approx(mu_0_0, rel=1e-12) == mu_arr[0]
    assert pytest.approx(mu_25_35, rel=1e-12) == mu_arr[2]


def test_diff_coeff_viscosity_and_tortuosity():
    """Verify freshwater limit, Stokes-Einstein viscosity scaling, and pressure dependence in diff_coeff."""
    phi = np.array([0.6, 0.8, 0.9])
    m0, m1 = 4.99, 0.231

    # Pure water (S=0.0, P=1.0) must match unscaled Boudreau linear formula / (1 - ln(phi^2))
    d_pw = diff_coeff(10.0, m0, m1, phi)
    expected_pw = (m0 + m1 * 10.0) * 1e-10 / (1.0 - np.log(phi**2))
    np.testing.assert_allclose(d_pw, expected_pw, rtol=1e-12)
    np.testing.assert_allclose(diff_coeff(10.0, m0, m1, phi, S=0.0, P=1.0), expected_pw, rtol=1e-12)

    # Seawater (S=35, P=1.01) scales by mu(T, 0, 1.0) / mu(T, S, P)
    d_sw = diff_coeff(10.0, m0, m1, phi, S=35.0, P=1.01)
    mu_ratio = seawater_viscosity(10.0, S=0.0, P=1.0) / seawater_viscosity(10.0, S=35.0, P=1.01)
    np.testing.assert_allclose(d_sw, expected_pw * mu_ratio, rtol=1e-12)
    assert np.all(d_sw < d_pw)

    # High pressure modifies viscosity slightly at cold T (~5 C, 500 bar)
    d_500bar = diff_coeff(5.0, m0, m1, 0.8, S=35.0, P=500.0)
    d_1bar = diff_coeff(5.0, m0, m1, 0.8, S=35.0, P=1.0)
    assert d_500bar != pytest.approx(d_1bar, rel=1e-5)


def test_boudreau_o2_formula_and_builtin_dispatch(tmp_path: Path, monkeypatch):
    """Verify boudreau_o2 formula (including / mu_sw) and built-in lookup without species.py def."""
    T, phi, S, P = 25.0, 1.0, 35.0, 1.01
    mu_sw = seawater_viscosity(T, S=S, P=P)
    expected_free = (0.2604 + 0.006383 * (T + 273.15) / mu_sw) * 1e-9 / (1.0 - np.log(phi**2))
    d_o2_free = boudreau_o2(T, phi, S=S, P=P)
    assert pytest.approx(expected_free, rel=1e-12) == d_o2_free
    assert 2.20e-9 < d_o2_free < 2.27e-9  # ~2.23e-9 m^2/s at 25 C, 35 PSU

    species_code = """
species = {
    "O2": {
        "phase": "liquid",
        "include": True,
        "formula": "O2",
        "diff_coeff_function": "boudreau_o2",
        "bc_top": {"Dirichlet": 0.25},
        "prefill": True,
    },
    "CO2": {"phase": "liquid", "include": False, "formula": "CO2"},
    "H2O": {"phase": "liquid", "include": False, "formula": "H2O"},
}
"""
    _write_minimal_files(tmp_path, species_code)
    monkeypatch.chdir(tmp_path)
    model = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        experiment="builtin_o2",
    )
    model.configure(
        grid_setup=[["0 cm", "20 cm", "1 cm", "1 cm"]],
        temp=10.0,
        phi=0.85,
        salinity=35.0,
        pressure=1.01,
    )
    mp, _c, _k, _sp, z, d_mol, _fn = model.setup()
    expected_z = boudreau_o2(10.0, 0.85, S=35.0, P=mp.pressure_profile)
    np.testing.assert_allclose(np.asarray(getattr(d_mol.O2, "value", d_mol.O2)), expected_z, rtol=1e-12)


def test_salinity_pressure_defaults_units_precedence_and_report(tmp_path: Path, monkeypatch):
    """Verify salinity/pressure defaults, hydrostatic P(z), unit parsing, precedence, and Table 1."""
    species_plain = """
species = {
    "SO4": {
        "phase": "liquid",
        "include": True,
        "formula": "SO4",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 4.99, "m1": 0.231},
        "bc_top": {"Dirichlet": 28.0},
        "prefill": True,
    },
    "CO2": {"phase": "liquid", "include": False, "formula": "CO2"},
    "H2O": {"phase": "liquid", "include": False, "formula": "H2O"},
}
"""
    _write_minimal_files(tmp_path, species_plain)
    monkeypatch.chdir(tmp_path)

    # 1. Init defaults (S=0.0, P=1.0) & hydrostatic pressure profile with explicit freshwater config
    m_def = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        experiment="def_sp",
    )
    assert m_def.p_dict["salinity"] == pytest.approx(0.0)
    assert m_def.p_dict["pressure"] == pytest.approx(1.0)
    assert m_def.p_dict["BT_solutes"] is True
    m_def.configure(
        grid_setup=[["0 m", "10 m", "0.5 m", "0.5 m"]],
        temp=5.0,
        salinity=0.0,
        pressure=1.0,
        phi=0.8,
    )
    mp_d, c_d, k_d, sp_d, z_d, d_mol_d, _fn = m_def.setup()
    assert mp_d.salinity == pytest.approx(0.0)
    assert mp_d.pressure == pytest.approx(1.0)
    assert mp_d.BT_solutes is True
    rho_top = float(calc_seawater_density(temp_c=5.0, salinity=0.0))
    expected_pz = 1.0 + rho_top * 9.80665 * z_d * 1e-5
    np.testing.assert_allclose(mp_d.pressure_profile, expected_pz, rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(getattr(d_mol_d.SO4, "value", d_mol_d.SO4)),
        diff_coeff(5.0, 4.99, 0.231, 0.8, S=0.0, P=expected_pz),
        rtol=1e-12,
    )

    # 2. Unit string parsing ("500 dbar" = 50 bar, "1 atm" = 1.01325 bar, "34.5 psu") + Table 1
    m_units = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        experiment="units_sp",
    )
    m_units.configure(
        grid_setup=[["0 m", "1 m", "0.1 m", "0.1 m"]],
        temp=12.0,
        phi=0.8,
        salinity="34.5 psu",
        pressure="500 dbar",
    )
    mp_u, c_u, k_u, sp_u, z_u, d_mol_u, _fn = m_units.setup()
    assert mp_u.salinity == pytest.approx(34.5)
    assert mp_u.pressure == pytest.approx(50.0)

    res_u = DiageneticModelResult(
        mp=mp_u,
        c=c_u,
        k=k_u,
        species_list=sp_u,
        z=z_u,
        D_mol=d_mol_u,
        diagenetic_reactions=None,
        converged="Yes",
        step=1,
        total_time=10.0,
    )
    rep = res_u.save_report(output_dir=tmp_path / "logs_units")
    t1 = pd.read_csv(rep["csv_paths"]["02_parameters"])
    sal_row = t1.loc[t1["Parameter"] == "Salinity", "Value"].iloc[0]
    p_row = t1.loc[t1["Parameter"] == "Pressure", "Value"].iloc[0]
    assert float(str(sal_row)) == pytest.approx(34.5, rel=1e-3)
    assert float(str(p_row)) == pytest.approx(50.0, rel=1e-3)

    # Also test "1 atm"
    m_atm = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        experiment="atm_sp",
    )
    m_atm.configure(pressure="1 atm")
    assert m_atm.p_dict["pressure"] == pytest.approx(1.01325, rel=1e-6)

    # 3. Precedence: model.configure(...) > carbonate_system > defaults
    carb_dir = tmp_path / "carb_prec"
    carb_dir.mkdir()
    species_carb = """
species = {
    "DIC": {
        "phase": "liquid",
        "include": True,
        "formula": "CO2",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 5.06, "m1": 0.275},
        "bc_top": {"Dirichlet": 2.3},
        "prefill": True,
    },
    "TA": {
        "phase": "liquid",
        "include": True,
        "formula": "HCO3",
        "diff_coeff_function": "diff_coeff",
        "diffusion": "DIC",
        "bc_top": {"Dirichlet": 2.4},
        "prefill": True,
    },
    "Hplus": {"phase": "liquid", "include": False, "formula": "H", "bc_top": {"Dirichlet": 7.8}},
    "Ca2": {"phase": "liquid", "include": False, "formula": "Ca", "bc_top": {"Dirichlet": 10.3}},
    "CO3": {"phase": "liquid", "include": False, "formula": "CO3"},
    "HCO3": {"phase": "liquid", "include": False, "formula": "HCO3"},
    "CO2": {"phase": "liquid", "include": False, "formula": "CO2"},
    "H2O": {"phase": "liquid", "include": False, "formula": "H2O"},
}
speciation = {
    "carbonate_system": {
        "type": "carbonate_system",
        "primary": {"dic": "DIC", "ta": "TA"},
        "species": ["Hplus", "CO3", "HCO3"],
        "salinity": 33.0,
        "pressure": "20 bar",
        "adjust_omega": False,
        "ph_scale": "free",
        "controls": ["DIC", "pH"],
    }
}
"""
    _write_minimal_files(carb_dir, species_carb)
    monkeypatch.chdir(carb_dir)

    # Without explicit model.configure override -> inherits carbonate_system (33.0, 20.0)
    m_c1 = DiageneticModel(
        base_dir=carb_dir,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        experiment="carb_inherit",
    )
    m_c1.configure(grid_setup=[["0 m", "1 m", "0.2 m", "0.2 m"]], temp=8.0, phi=0.8)
    mp_c1, *_ = m_c1.setup()
    assert mp_c1.salinity == pytest.approx(33.0)
    assert mp_c1.pressure == pytest.approx(20.0)

    # Explicit model.configure overrides carbonate_system
    m_c2 = DiageneticModel(
        base_dir=carb_dir,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        experiment="carb_override",
    )
    m_c2.configure(
        grid_setup=[["0 m", "1 m", "0.2 m", "0.2 m"]],
        temp=8.0,
        phi=0.8,
        salinity=36.0,
        pressure="80 bar",
    )
    mp_c2, *_ = m_c2.setup()
    assert mp_c2.salinity == pytest.approx(36.0)
    assert mp_c2.pressure == pytest.approx(80.0)


def test_bt_solutes_and_stencils_consistency_dbl_and_swi():
    """Verify BT_solutes, D_mol-only DBL resistance, mixed==liquid limit, SWI d_in_s=0, get_flux, and Pe."""
    N = 40
    L = 0.20
    dx = np.full(N, L / N)
    z = (np.arange(N) + 0.5) * (L / N)
    phi = np.full(N, 0.85)
    D_mol = np.full(N, 1.0e-9)
    D_bio = 5.0e-9 * np.exp(-z / 0.05)  # Larger than D_mol at SWI to highlight bugs clearly
    delta_dbl = 5e-4

    # 1. Mixed-phase stencil with f_dis=1.0 must match pure liquid stencil for BT_solutes=True and False
    bc_liq = {
        "type": "Dirichlet",
        "top": 28.0,
        "phase": "liquid",
        "bot_type": "Neumann",
        "bot": 0.0,
        "dbl": delta_dbl,
    }
    bc_mix = {**bc_liq, "phase": "mixed", "basis": "porewater"}

    for bt_flag in (True, False):
        mp_flag = SimpleNamespace(BT_solutes=bt_flag, diffusive_boundary_layer=delta_dbl)
        D_liq_eff = D_mol + (D_bio if bt_flag else 0.0)
        ab_l, b_l = build_native_1d_transport_stencil(
            z=z,
            dx=dx,
            phi=phi,
            D_cell=D_liq_eff,
            w=1e-10,
            bc_props=bc_liq,
            mp=mp_flag,
            D_mol_cell=D_mol,
        )
        ab_m, b_m = build_two_phase_mixed_stencil(
            z=z,
            dx=dx,
            phi=phi,
            D_mol_raw=D_mol,
            D_bio=D_bio,
            w_pw=1e-10,
            w_solid=2e-10,
            f_dis=np.ones(N),
            bc_props=bc_mix,
            mp=mp_flag,
        )
        np.testing.assert_allclose(ab_m, ab_l, rtol=1e-12, atol=1e-20)
        np.testing.assert_allclose(b_m, b_l, rtol=1e-12, atol=1e-20)

    # 2. DBL free-water resistance must use D_mol only (never D_bio)
    ab_dbl_t, b_dbl_t = build_native_1d_transport_stencil(
        z=z,
        dx=dx,
        phi=phi,
        D_cell=D_mol + D_bio,
        w=0.0,
        bc_props={"type": "Dirichlet", "top": 1.0, "phase": "liquid", "bot_type": "Neumann", "bot": 0.0, "dbl": delta_dbl},
        D_mol_cell=D_mol,
    )
    theta2 = 1.0 - np.log(phi[0] ** 2)
    expected_top_cond = 1.0 / (z[0] / (phi[0] * (D_mol[0] + D_bio[0])) + delta_dbl / (D_mol[0] * theta2))
    wrong_top_cond_with_dbio = 1.0 / (
        z[0] / (phi[0] * (D_mol[0] + D_bio[0])) + delta_dbl / ((D_mol[0] + D_bio[0]) * theta2)
    )
    assert b_dbl_t[0] == pytest.approx(expected_top_cond, rel=1e-12)
    assert b_dbl_t[0] != pytest.approx(wrong_top_cond_with_dbio, rel=1e-2)

    # Verify build_two_phase_mixed_stencil also uses D_mol only for DBL when f_dis < 1
    f_part = np.full(N, 0.4)
    ab_mix_dbl, b_mix_dbl = build_two_phase_mixed_stencil(
        z=z,
        dx=dx,
        phi=phi,
        D_mol_raw=D_mol,
        D_bio=D_bio,
        w_pw=0.0,
        w_solid=0.0,
        f_dis=f_part,
        bc_props={"type": "Dirichlet", "top": 1.0, "phase": "mixed", "basis": "porewater", "bot_type": "Neumann", "bot": 0.0, "dbl": delta_dbl},
        mp=SimpleNamespace(BT_solutes=True, diffusive_boundary_layer=delta_dbl),
    )
    expected_mix_dbl = 0.4 / (z[0] / (phi[0] * (D_mol[0] + D_bio[0])) + delta_dbl / (D_mol[0] * theta2))
    assert b_mix_dbl[0] == pytest.approx(expected_mix_dbl, rel=1e-12)

    # 3. Mixed-phase top Dirichlet SWI BC: no upward bioturbative solid leakage (d_in_s == 0) + constant C invariance
    ab_no_leak, b_no_leak = build_two_phase_mixed_stencil(
        z=z,
        dx=dx,
        phi=phi,
        D_mol_raw=np.zeros(N),
        D_bio=D_bio,
        w_pw=0.0,
        w_solid=2e-9,
        f_dis=np.zeros(N),  # 100% sorbed solid fraction
        bc_props={"type": "Dirichlet", "top": 5.0, "phase": "mixed", "basis": "porewater", "bot_type": "Neumann", "bot": 0.0},
        mp=SimpleNamespace(BT_solutes=True),
    )
    # With f_dis=0 and w_solid>0, top boundary inflow conductance must be pure advective (phi * w_solid)
    expected_adv_in = phi[0] * 2e-9
    assert b_no_leak[0] == pytest.approx(expected_adv_in * 5.0, rel=1e-12)

    # Constant concentration invariance (C(z) == top everywhere -> T*C == b) with D_bio > 0, w > 0, 0 < f_dis < 1
    ab_inv, b_inv = build_two_phase_mixed_stencil(
        z=z,
        dx=dx,
        phi=phi,
        D_mol_raw=D_mol,
        D_bio=D_bio,
        w_pw=1e-9,
        w_solid=1e-9,
        f_dis=f_part,
        bc_props={"type": "Dirichlet", "top": 3.0, "phase": "mixed", "basis": "porewater", "bot_type": "Neumann", "bot": 0.0},
        mp=SimpleNamespace(BT_solutes=True),
    )
    c_const = np.full(N, 3.0)
    Tu_const = ab_inv[1] * c_const
    Tu_const[1:] += ab_inv[2, :-1] * c_const[:-1]
    Tu_const[:-1] += ab_inv[0, 1:] * c_const[1:]
    np.testing.assert_allclose(Tu_const, b_inv, rtol=1e-12, atol=1e-18)

    # 4. MonolithicNewtonSystem & get_flux & check_peclet_numbers honor BT_solutes=True vs False
    c_lin = 10.0 - 5.0 * z
    c_obj = data_container({"SO4": c_lin})
    d_obj = data_container({"SO4": D_mol, "D_bio": D_bio})
    mp_t = data_container({
        "phi": phi,
        "w": 0.0,
        "advection": 0.0,
        "BT_solutes": True,
        "species_defs": {"SO4": {"phase": "liquid"}},
    })
    mp_f = data_container({
        "phi": phi,
        "w": 0.0,
        "advection": 0.0,
        "BT_solutes": False,
        "species_defs": {"SO4": {"phase": "liquid"}},
    })
    j_t = get_flux("SO4", depth=0.05, c=c_obj, mp=mp_t, z=z, D_mol=d_obj)
    j_f = get_flux("SO4", depth=0.05, c=c_obj, mp=mp_f, z=z, D_mol=d_obj)
    expected_d_t = D_mol[0] + float(np.interp(0.05, z, D_bio))
    assert j_t == pytest.approx(0.85 * expected_d_t * 5.0, rel=1e-3)
    assert j_f == pytest.approx(0.85 * D_mol[0] * 5.0, rel=1e-3)

    # MonolithicNewtonSystem diagonal for pure liquid uses D_mol + D_bio when BT_solutes=True vs D_mol when False
    so4_var_t = SimpleNamespace(value=np.ones(N), old=SimpleNamespace(value=np.ones(N)))
    struct_t = [{"name": "SO4", "var": so4_var_t, "phase": "liquid", "is_dissolved": True}]
    bc_map_pe = {"SO4": {"type": "Dirichlet", "top": 1.0, "phase": "liquid", "bot_type": "Neumann", "bot": 0.0}}
    mp_sys_t = SimpleNamespace(phi=phi, w=1e-6, advection=0.0, BT_solutes=True, is_carbonate=False)
    mp_sys_f = SimpleNamespace(phi=phi, w=1e-6, advection=0.0, BT_solutes=False, is_carbonate=False)
    mesh_mock = SimpleNamespace(numberOfCells=N, cellVolumes=dx, cellCenters=(z,), dx=dx)
    sys_t = MonolithicNewtonSystem(struct_t, mesh_mock, mp_sys_t, bc_map=bc_map_pe, D_mol=d_obj, z=z)
    sys_f = MonolithicNewtonSystem(struct_t, mesh_mock, mp_sys_f, bc_map=bc_map_pe, D_mol=d_obj, z=z)
    assert sys_t.b_transport[0, 0] > sys_f.b_transport[0, 0]

    # check_peclet_numbers warns only when Pe > 2 (with D_bio=5e-9, w=1e-6, dx=5e-3 -> Pe = 0.83 < 2; without D_bio, Pe = 5 > 2)
    import io
    from contextlib import redirect_stdout

    d_obj_pe = data_container({"SO4": D_mol, "D_bio": np.full(N, 5.0e-9)})
    buf_t, buf_f = io.StringIO(), io.StringIO()
    with redirect_stdout(buf_t):
        check_peclet_numbers(mesh_mock, mp_sys_t, d_obj_pe, ["SO4"], bc_map_pe)
    with redirect_stdout(buf_f):
        check_peclet_numbers(mesh_mock, mp_sys_f, d_obj_pe, ["SO4"], bc_map_pe)
    assert "WARNING: Pe > 2" not in buf_t.getvalue()
    assert "WARNING: Pe > 2" in buf_f.getvalue()


def test_missing_temp_salinity_pressure_exits_with_error(tmp_path: Path, monkeypatch, capsys):
    """Verify setup() exits with clear [MANTIS ERROR] if temp, salinity, or pressure is unset."""
    species_plain = """
species = {
    "SO4": {
        "phase": "liquid",
        "include": True,
        "formula": "SO4",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 4.99, "m1": 0.231},
        "bc_top": {"Dirichlet": 28.0},
        "prefill": True,
    },
    "CO2": {"phase": "liquid", "include": False, "formula": "CO2"},
    "H2O": {"phase": "liquid", "include": False, "formula": "H2O"},
}
"""
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    _write_minimal_files(plain_dir, species_plain)
    monkeypatch.chdir(plain_dir)

    cases = [
        ({}, ("'temp'", "'salinity'", "'pressure'")),
        ({"salinity": 35.0, "pressure": 1.0}, ("'temp'",)),
        ({"temp": 10.0, "pressure": 1.0}, ("'salinity'",)),
        ({"temp": 10.0, "salinity": 35.0}, ("'pressure'",)),
    ]
    for cfg, expected_tokens in cases:
        m = DiageneticModel(
            base_dir=plain_dir,
            species="species.py",
            reactions="reactions.py",
            constants="kinetic_constants.py",
            experiment="missing_env",
        )
        m.configure(grid_setup=[["0 m", "1 m", "0.2 m", "0.2 m"]], phi=0.8, **cfg)
        with pytest.raises(SystemExit) as exc_info:
            m.setup()
        assert exc_info.value.code == 1
        err_out = capsys.readouterr().err
        assert "[MANTIS ERROR]" in err_out
        for tok in expected_tokens:
            assert tok in err_out

    # Carbonate model setting salinity & pressure in speciation still requires explicit temp
    carb_dir = tmp_path / "carb_missing_temp"
    carb_dir.mkdir()
    species_carb = """
species = {
    "DIC": {
        "phase": "liquid",
        "include": True,
        "formula": "CO2",
        "diffusion": {"m0": 5.06, "m1": 0.275},
        "bc_top": {"Dirichlet": 2.3},
    },
    "TA": {
        "phase": "liquid",
        "include": True,
        "formula": "HCO3",
        "diffusion": "DIC",
        "bc_top": {"Dirichlet": 2.4},
    },
    "Hplus": {"phase": "liquid", "include": False, "formula": "H", "bc_top": {"Dirichlet": 7.8}},
    "Ca2": {"phase": "liquid", "include": False, "formula": "Ca", "bc_top": {"Dirichlet": 10.3}},
    "CO3": {"phase": "liquid", "include": False, "formula": "CO3"},
    "HCO3": {"phase": "liquid", "include": False, "formula": "HCO3"},
    "CO2": {"phase": "liquid", "include": False, "formula": "CO2"},
    "H2O": {"phase": "liquid", "include": False, "formula": "H2O"},
}
speciation = {
    "carbonate_system": {
        "type": "carbonate_system",
        "primary": {"dic": "DIC", "ta": "TA"},
        "species": ["Hplus", "CO3", "HCO3"],
        "salinity": 35.0,
        "pressure": 1.0,
        "adjust_omega": False,
        "controls": ["DIC", "pH"],
    }
}
"""
    _write_minimal_files(carb_dir, species_carb)
    monkeypatch.chdir(carb_dir)
    m_carb = DiageneticModel(
        base_dir=carb_dir,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        experiment="carb_missing_temp",
    )
    m_carb.configure(grid_setup=[["0 m", "1 m", "0.2 m", "0.2 m"]], phi=0.8)
    with pytest.raises(SystemExit) as exc_info:
        m_carb.setup()
    assert exc_info.value.code == 1
    err_carb = capsys.readouterr().err
    first_line = err_carb.strip().splitlines()[0]
    assert "[MANTIS ERROR]" in first_line
    assert "'temp'" in first_line
    assert "'salinity'" not in first_line
    assert "'pressure'" not in first_line


def test_lumped_mixed_species_bioturbation_modes():
    """Verify lumped phase='mixed' species conserve mass and transport properly with D_bio=0, BT_solutes=False, and BT_solutes=True."""
    N = 40
    L = 0.20
    dx = np.full(N, L / N)
    z = (np.arange(N) + 0.5) * (L / N)
    phi = np.full(N, 0.8)
    f_dis = np.full(N, 0.35)
    D_mol = np.full(N, 1.0e-9)
    D_bio_on = np.full(N, 4.0e-9)

    bc_nf = {
        "type": "Neumann",
        "top": 0.0,
        "phase": "mixed",
        "basis": "porewater",
        "bot_type": "Neumann",
        "bot": 0.0,
    }
    bc_dir = {
        "type": "Dirichlet",
        "top": 2.0,
        "phase": "mixed",
        "basis": "porewater",
        "bot_type": "Neumann",
        "bot": 0.0,
    }

    for mode_label, d_bio_val, bt_solutes, expected_d_eff in [
        ("bioturbation_off", 0.0, True, f_dis[0] * D_mol[0]),
        ("solids_only_bt_solutes_false", D_bio_on, False, f_dis[0] * D_mol[0] + (1.0 - f_dis[0]) * D_bio_on[0]),
        ("bulk_interphase_bt_solutes_true", D_bio_on, True, f_dis[0] * D_mol[0] + D_bio_on[0]),
    ]:
        mp_mode = SimpleNamespace(BT_solutes=bt_solutes, bc_map={"Fe2_total": bc_dir})

        # 1. Exact mass conservation under zero-flux Neumann BCs
        ab_cons, b_cons = build_two_phase_mixed_stencil(
            z=z,
            dx=dx,
            phi=phi,
            D_mol_raw=D_mol,
            D_bio=d_bio_val,
            w_pw=0.0,
            w_solid=0.0,
            f_dis=f_dis,
            bc_props=bc_nf,
            mp=mp_mode,
        )
        assert np.max(np.abs(b_cons)) == 0.0, mode_label
        col_sums = ab_cons[1].copy()
        col_sums[:-1] += ab_cons[2, :-1]
        col_sums[1:] += ab_cons[0, 1:]
        assert np.max(np.abs(col_sums)) <= 1e-18, mode_label

        # 2. Uniform steady-state invariance with Dirichlet top + Neumann bot (w=0)
        ab_dir, b_dir = build_two_phase_mixed_stencil(
            z=z,
            dx=dx,
            phi=phi,
            D_mol_raw=D_mol,
            D_bio=d_bio_val,
            w_pw=0.0,
            w_solid=0.0,
            f_dis=f_dis,
            bc_props=bc_dir,
            mp=mp_mode,
        )
        c_unif = np.full(N, 2.0)
        Tu = ab_dir[1] * c_unif
        Tu[1:] += ab_dir[2, :-1] * c_unif[:-1]
        Tu[:-1] += ab_dir[0, 1:] * c_unif[1:]
        np.testing.assert_allclose(Tu, b_dir, rtol=1e-12, atol=1e-18)

        # 3. Interior stencil coupling strength matches expected effective diffusivity (phi * D_eff / dz)
        expected_offdiag = -phi[0] * expected_d_eff / (z[1] - z[0])
        assert ab_cons[0, 1] == pytest.approx(expected_offdiag, rel=1e-12), mode_label

        # 4. get_flux matches exact effective diffusivity on a linear gradient (w=0)
        c_grad = 2.0 + 3.0 * z
        c_obj = data_container({"Fe2_total": c_grad})
        mp_flux = data_container({
            "phi": phi,
            "w": 0.0,
            "advection": 0.0,
            "BT_solutes": bt_solutes,
            "Fe2_total_dis_frac": f_dis,
            "species_defs": {"Fe2_total": {"phase": "mixed", "basis": "porewater"}},
        })
        d_mol_obj = data_container({
            "Fe2_total": D_mol,
            "Fe2_total_diss_frac": 1.0,
            "D_bio": d_bio_val,
        })
        flux = get_flux("Fe2_total", depth=0.10, c=c_obj, mp=mp_flux, z=z, D_mol=d_mol_obj)
        assert flux == pytest.approx(-phi[0] * expected_d_eff * 3.0, rel=1e-3), mode_label
