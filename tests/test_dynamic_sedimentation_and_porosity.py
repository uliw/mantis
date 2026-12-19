"""Tests for time-dependent sedimentation rate w(t) and dynamic porosity phi(z, t)."""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pytest

from mantis import DiageneticModel, MantisClient
from mantis.diff_lib import solve_steady_age_porosity

SEC_PER_YR = 365.25 * 86400.0


def _short_sock_path() -> Path:
    return Path(f"/tmp/mantis_dyn_{uuid.uuid4().hex[:10]}.sock")


def _write_model_files(
    target_dir: Path,
    species_code: str,
    reactions_code: str,
    constants_code: str,
) -> None:
    (target_dir / "species.py").write_text(species_code, encoding="utf-8")
    (target_dir / "reactions.py").write_text(reactions_code, encoding="utf-8")
    (target_dir / "kinetic_constants.py").write_text(constants_code, encoding="utf-8")
    (target_dir / "plot_layout.py").write_text("layout = {}\n", encoding="utf-8")


def _make_tracer_files(target_dir: Path) -> None:
    species_code = """species = {
    "Cd": {
        "phase": "liquid",
        "include": True,
        "formula": "SO4^2-",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 5.0, "m1": 0.2},
        "bc_top": {"Dirichlet": 1.0},
        "init": 1.0,
    },
    "Cs": {
        "phase": "solid",
        "include": True,
        "formula": "CH2O",
        "diffusion": None,
        "bc_top": {"Dirichlet": 1.0},
        "init": 1.0,
    },
}
"""
    reactions_code = "reactions = []\n"
    constants_code = "kinetic_constants = {}\n"
    _write_model_files(target_dir, species_code, reactions_code, constants_code)


def _make_reactive_files(target_dir: Path) -> None:
    species_code = """species = {
    "POC": {
        "phase": "solid",
        "include": True,
        "formula": "CH2O",
        "diffusion": None,
        "bc_top": {"Robin": "0.2 mol/(m^2 * yr)"},
        "prefill": True,
    },
    "SO4": {
        "phase": "liquid",
        "include": True,
        "formula": "SO4^2-",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 4.99, "m1": 0.231},
        "bc_top": {"Dirichlet": 28.0, "dbl": "0.05 cm"},
        "prefill": True,
    },
    "H2S": {
        "phase": "liquid",
        "include": True,
        "formula": "H2S",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 10.4, "m1": 0.273},
        "bc_top": {"Dirichlet": 0.0},
        "prefill": False,
    },
    "CO2": {
        "phase": "liquid",
        "include": True,
        "formula": "CO2",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 10.0, "m1": 0.30},
        "bc_top": {"Dirichlet": 2.0},
        "prefill": True,
    },
}
"""
    reactions_code = """limiters = {
    "SO4": "1.0 / (c.SO4 + K_SO4)",
}

reactions = [
    {
        "reaction_name": "sulfate_reduction_poc",
        "reaction": "2 POC + SO4^2- + 2 H+ -> 2 CO2 + H2S + 2 H2O",
        "k_value_name": "k_POC",
        "ref_species": "POC",
        "limiters": ["SO4"],
    },
]
"""
    constants_code = """kinetic_constants = {
    "k_POC": "0.05 1/year",
    "K_SO4": "1.0 mol/m^3",
}
"""
    _write_model_files(target_dir, species_code, reactions_code, constants_code)


# ---------------------------------------------------------------------------
# 1. Machine-Precision Uniform Tracer Invariance
# ---------------------------------------------------------------------------


def test_uniform_tracer_invariance_prescribed_and_age_coupled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_tracer_files(tmp_path)

    w1 = 0.001 / SEC_PER_YR  # 0.1 cm/yr
    w2 = 0.003 / SEC_PER_YR  # 0.3 cm/yr

    def w_var(t: float) -> float:
        return w1 + (w2 - w1) * (1.0 - np.exp(-t / (20.0 * SEC_PER_YR)))

    def phi_prescribed(z: np.ndarray, t: float) -> np.ndarray:
        # Both depth- and time-varying porosity profile
        z_decay = 0.03 + 0.02 * (1.0 - np.exp(-t / (15.0 * SEC_PER_YR)))
        return 0.72 + (0.88 - 0.72) * np.exp(-z / z_decay)

    # (a) Prescribed phi(z, t) + time-varying w(t)
    m_pres = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="tracer_prescribed",
    )
    m_pres.configure(
        grid_setup=[["0 cm", "20 cm", "2 mm", "1 cm"]],
        t_end="40 yr",
        dt_init="0.1 yr",
        dt_max="1 yr",
        steady_state_tolerance=1e-18,
        dt_tolerance=1e-18,
        temp=5.0,
        salinity=35.0,
        pressure=1.0,
        w=w_var,
        phi=phi_prescribed,
        bioturbation={"BT0": "4 cm^2/yr", "depth": "5 cm", "profile": "exponential", "solutes": True},
        bioirrigation={"BI0": "1.0 / yr", "depth": "3 cm", "profile": "exponential"},
        save_report=False,
        check_reactant_coexistence=False,
    )
    res_pres = m_pres.run()
    assert res_pres.converged == "Yes" and res_pres.step > 5
    cd_pres = np.asarray(res_pres.c.Cd.value, dtype=np.float64)
    cs_pres = np.asarray(res_pres.c.Cs.value, dtype=np.float64)
    assert np.max(np.abs(cd_pres - 1.0)) < 1e-11
    assert np.max(np.abs(cs_pres - 1.0)) < 1e-11

    # (b) Age-coupled phi(z, t) + step jump in w(t)
    m_age = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="tracer_age_coupled",
    )
    m_age.configure(
        grid_setup=[["0 cm", "20 cm", "2 mm", "1 cm"]],
        t_end="40 yr",
        dt_init="0.1 yr",
        dt_max="1 yr",
        steady_state_tolerance=1e-18,
        dt_tolerance=1e-18,
        temp=5.0,
        salinity=35.0,
        pressure=1.0,
        w=lambda t: w1 if t <= 5.0 * SEC_PER_YR else w2,
        phi={
            "top": 0.88,
            "bottom": 0.72,
            "decay": "3 cm",
            "compaction_mode": "age_coupled",
            "compaction_timescale": "25 yr",
        },
        bioturbation={"BT0": "4 cm^2/yr", "depth": "5 cm", "profile": "exponential", "solutes": True},
        bioirrigation={"BI0": "1.0 / yr", "depth": "3 cm", "profile": "exponential"},
        save_report=False,
        check_reactant_coexistence=False,
    )
    res_age = m_age.run()
    assert res_age.converged == "Yes" and res_age.step > 5
    cd_age = np.asarray(res_age.c.Cd.value, dtype=np.float64)
    cs_age = np.asarray(res_age.c.Cs.value, dtype=np.float64)
    assert np.max(np.abs(cd_age - 1.0)) < 1e-11
    assert np.max(np.abs(cs_age - 1.0)) < 1e-11


# ---------------------------------------------------------------------------
# 2. Steady-Compaction Step Change Equivalence (Restart vs Callable vs Server)
# ---------------------------------------------------------------------------


def test_steady_compaction_step_change_equivalence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_reactive_files(tmp_path)

    w1_str = "0.1 cm/yr"
    w2_str = "0.25 cm/yr"
    w1 = 0.001 / SEC_PER_YR
    w2 = 0.0025 / SEC_PER_YR

    common_cfg = dict(
        grid_setup=[["0 cm", "20 cm", "2 mm", "1 cm"]],
        dt_init="1 day",
        dt_min="1 minute",
        dt_max="0.5 yr",
        temp=5.0,
        salinity=35.0,
        pressure=1.0,
        phi={"top": 0.85, "bottom": 0.75, "decay": "3 cm", "compaction_mode": "steady"},
        bioturbation={"BT0": "5 cm^2/yr", "depth": "5 cm", "profile": "exponential", "solutes": True},
        bioirrigation={"BI0": "1.0 / yr", "depth": "3 cm", "profile": "exponential"},
        save_report=False,
        check_reactant_coexistence=False,
    )

    # (a) Two-stage restart
    m1 = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="w_stage1",
    )
    m1.configure(**common_cfg, t_end="500 yr", steady_state_tolerance=1e-6, w=w1_str)
    r1 = m1.run()
    t_ss = r1.total_time
    state_file = Path(r1.save_state(tmp_path / "w_ss.npz"))

    m2 = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="w_stage2",
    )
    m2.configure(
        **common_cfg,
        t_end="30 yr",
        steady_state_tolerance=1e-18,
        dt_tolerance=1e-18,
        w=w2_str,
        state_data=str(state_file),
    )
    r2 = m2.run()

    # (b) Single run with callable w(t) switching at t_ss
    mc = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="w_callable",
    )
    mc.configure(
        **common_cfg,
        t_end=t_ss + 30.0 * SEC_PER_YR,
        steady_state_tolerance=1e-18,
        dt_tolerance=1e-18,
        w=lambda t: w1 if t <= t_ss + 1e-6 else w2,
    )
    rc = mc.run()

    # (c) Server mode pushing w2 after steady-state spin-up
    sock = _short_sock_path()
    ms = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="w_server",
    )
    ms.configure(
        **common_cfg,
        t_end="500 yr",
        steady_state_tolerance=1e-6,
        w=w1_str,
        server_mode=True,
        server_waits_for_steady_state=True,
        server_waits_for=["w"],
        server_returns=["top.flux.SO4", "bottom.flux.POC"],
        server_socket=str(sock),
    )

    srv_res: list = []
    exc_holder: list[BaseException] = []

    def _run_srv():
        try:
            srv_res.append(ms.run())
        except BaseException as exc:  # pragma: no cover
            exc_holder.append(exc)

    th = threading.Thread(target=_run_srv, daemon=True)
    th.start()
    try:
        for _ in range(200):
            if sock.exists():
                break
            time.sleep(0.01)

        with MantisClient(sock, timeout=30.0) as client:
            hs = client.handshake()
            assert hs["steady_state_reached"] is True
            for _ in range(3):
                resp = client.step("10 yr", [w2_str])
                assert resp["status"] == "ok"
            client.shutdown()
    finally:
        th.join(timeout=30.0)

    assert not exc_holder, f"Server failed: {exc_holder[0]}"
    rs = srv_res[0]

    for sp in ("SO4", "POC", "H2S"):
        p_restart = np.asarray(getattr(r2.c, sp).value, dtype=np.float64)
        p_call = np.asarray(getattr(rc.c, sp).value, dtype=np.float64)
        p_srv = np.asarray(getattr(rs.c, sp).value, dtype=np.float64)
        assert np.allclose(p_call, p_restart, rtol=5e-3, atol=1e-4)
        assert np.allclose(p_srv, p_restart, rtol=5e-3, atol=1e-4)
        assert np.allclose(p_srv, p_call, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 3. Age-Coupled Compaction Physics
# ---------------------------------------------------------------------------


def test_age_coupled_compaction_stationarity_and_doubling_w(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_tracer_files(tmp_path)

    w1 = 0.001 / SEC_PER_YR  # 0.1 cm/yr
    w2 = 2.0 * w1            # 0.2 cm/yr
    tau_comp_yr = 30.0
    tau_comp_sec = tau_comp_yr * SEC_PER_YR

    base_cfg = dict(
        grid_setup=[["0 cm", "20 cm", "2 mm", "1 cm"]],
        dt_init="0.2 yr",
        dt_max="2 yr",
        steady_state_tolerance=1e-18,
        dt_tolerance=1e-18,
        temp=5.0,
        salinity=35.0,
        pressure=1.0,
        phi={
            "top": 0.88,
            "bottom": 0.72,
            "decay": "3 cm",
            "compaction_mode": "age_coupled",
            "compaction_timescale": f"{tau_comp_yr} yr",
        },
        bioturbation={"BT0": "2 cm^2/yr", "depth": "4 cm", "profile": "exponential", "solutes": True},
        save_report=False,
        check_reactant_coexistence=False,
    )

    # (a) Constant w1 must preserve initial steady-state porosity to machine precision
    m_const = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="age_const",
    )
    m_const.configure(**base_cfg, t_end="50 yr", w=w1)
    m_const.setup()
    phi_init = np.asarray(m_const.mp.phi.value, dtype=np.float64).copy()
    r_const = m_const.run()
    phi_after = np.asarray(r_const.mp.phi.value, dtype=np.float64)
    assert np.max(np.abs(phi_after - phi_init)) < 1e-10

    # (b) Doubling w -> younger sediment & higher porosity propagate downward and converge to new steady state
    m_dbl = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="age_double",
    )
    m_dbl.configure(**base_cfg, t_end="500 yr", w=lambda t: w1 if t <= 1e-3 else w2)
    r_dbl = m_dbl.run()
    phi_dbl = np.asarray(r_dbl.mp.phi.value, dtype=np.float64)

    _, phi_eq_w2 = solve_steady_age_porosity(
        r_dbl.z,
        m_dbl._mesh.cellVolumes,
        w2,
        0.88,
        0.72,
        tau_comp_sec,
        Db=r_dbl.D_mol.D_bio,
    )
    # Interior porosity increased substantially over w1 steady state and matches w2 steady state
    assert np.max(phi_dbl - phi_init) > 0.02
    assert np.allclose(phi_dbl, phi_eq_w2, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. End-to-End Server Mode with Dynamic w, SO4 BC, and Age-Coupled Porosity
# ---------------------------------------------------------------------------


def test_server_mode_dynamic_w_and_age_coupled_porosity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_reactive_files(tmp_path)
    sock = _short_sock_path()

    model = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="srv_w_age",
    )
    model.configure(
        grid_setup=[["0 cm", "20 cm", "2 mm", "1 cm"]],
        t_end="500 yr",
        dt_init="1 day",
        dt_min="1 minute",
        dt_max="0.5 yr",
        steady_state_tolerance=1e-6,
        temp=5.0,
        salinity=35.0,
        pressure=1.0,
        w="0.1 cm/yr",
        phi={
            "top": 0.88,
            "bottom": 0.74,
            "decay": "3 cm",
            "compaction_mode": "age_coupled",
        },
        bioturbation={"BT0": "5 cm^2/yr", "depth": "5 cm", "profile": "exponential", "solutes": True},
        bioirrigation={"BI0": "1.0 / yr", "depth": "3 cm", "profile": "exponential"},
        save_report=False,
        check_reactant_coexistence=False,
        server_mode=True,
        server_waits_for_steady_state=True,
        server_waits_for=["species.SO4.bc_top", "w"],
        server_returns=["top.flux.SO4", "bottom.flux.POC"],
        server_socket=str(sock),
    )

    res_holder: list = []
    exc_holder: list[BaseException] = []

    def _run():
        try:
            res_holder.append(model.run())
        except BaseException as exc:  # pragma: no cover
            exc_holder.append(exc)

    th = threading.Thread(target=_run, daemon=True)
    th.start()

    try:
        for _ in range(200):
            if sock.exists():
                break
            time.sleep(0.01)

        with MantisClient(sock, timeout=30.0) as client:
            hs = client.handshake()
            assert hs["status"] == "ok"
            assert hs["steady_state_reached"] is True
            assert hs["waits_for"] == ["species.SO4.bc_top", "w"]

            st0 = client.get_state()
            flux0_so4, flux0_poc = st0["values"]

            # Reject negative sedimentation rate
            err = client.step("5 yr", [20.0, "-0.1 cm/yr"])
            assert err["status"] == "error"
            assert err["code"] == "invalid_sedimentation_rate"

            # Valid dynamic step: drop SO4 to 18 mM and double sedimentation rate to 0.25 cm/yr
            r1 = client.step("15 yr", [18.0, "0.25 cm/yr"])
            assert r1["status"] == "ok"
            assert len(r1["values"]) == 2
            assert r1["values"][0] != pytest.approx(flux0_so4)
            assert r1["values"][1] != pytest.approx(flux0_poc)

            client.shutdown()
    finally:
        th.join(timeout=30.0)

    assert not exc_holder, f"Server failed: {exc_holder[0]}"
    assert not sock.exists()
    res = res_holder[0]
    assert res.mp.w == pytest.approx(0.0025 / SEC_PER_YR)
    assert np.max(res.mp.phi.value) <= 0.880001


# ---------------------------------------------------------------------------
# 5. Surface-Referenced Sedimentation Rate w_0 Under Compaction
# ---------------------------------------------------------------------------


def test_compaction_velocities_referenced_to_upper_boundary():
    """Verify w is interpreted as surface sedimentation rate w_0 at z = 0 (phi_top = phi[0])."""
    from mantis.diff_lib import (
        compute_compaction_face_fluxes,
        compute_compaction_velocities,
    )

    z = np.linspace(0.0, 2.0, 101)
    phi_top = 0.50
    phi_bot = 0.39
    phi = phi_bot + (phi_top - phi_bot) * np.exp(-0.9 * z)
    w_0 = 0.005 / SEC_PER_YR  # 0.50 cm/yr at z = 0
    adv = 0.0

    w_pw, w_solid = compute_compaction_velocities(w_0, adv, phi)
    F_pw, F_solid, w_pw_f, w_solid_f = compute_compaction_face_fluxes(w_0, adv, phi)

    expected_w_inf = w_0 * (1.0 - phi[0]) / (1.0 - phi[-1])
    expected_F_solid = (1.0 - phi[0]) * w_0
    expected_F_pw = phi[-1] * expected_w_inf

    # Upper-boundary sedimentation rate matches w_0 identically
    assert np.isclose(w_solid[0], w_0, rtol=1e-12)
    # Deep compacted burial velocity matches w_inf = w_0 * (1 - phi_top) / (1 - phi_bot)
    assert np.isclose(w_solid[-1], expected_w_inf, rtol=1e-12)
    assert np.isclose(w_pw[-1], expected_w_inf, rtol=1e-12)
    # Solid and porewater fluxes are constant everywhere
    assert np.allclose((1.0 - phi) * w_solid, expected_F_solid, rtol=1e-12)
    assert np.allclose(phi * w_pw, expected_F_pw, rtol=1e-12)
    # Face-flux helper agrees identically with cell-velocity helper in steady state
    assert np.allclose(F_solid, expected_F_solid, rtol=1e-12)
    assert np.allclose(F_pw, expected_F_pw, rtol=1e-12)
    assert np.allclose(w_solid_f, w_solid, rtol=1e-12)
    assert np.allclose(w_pw_f, w_pw, rtol=1e-12)

    # With external advection, porewater flux shifts by -phi_top * advection
    adv_flow = 0.10 / SEC_PER_YR
    w_pw_adv, w_solid_adv = compute_compaction_velocities(w_0, adv_flow, phi)
    assert np.isclose(w_solid_adv[0], w_0, rtol=1e-12)
    assert np.allclose(phi * w_pw_adv, expected_F_pw - phi[0] * adv_flow, rtol=1e-12)
