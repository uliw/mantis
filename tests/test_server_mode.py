"""Tests for Mantis server mode, Unix socket IPC, and dynamic boundary conditions."""

from __future__ import annotations

import json
import socket
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pytest

from mantis import DiageneticModel, MantisClient
from mantis.errors import InputFileError
from mantis.monolithic_solver import MonolithicNewtonSystem
from mantis.server import (
    ServerValidationError,
    parse_server_returns,
    parse_server_waits_for,
    validate_step_payload,
)

SEC_PER_YR = 365.25 * 86400.0


def _short_sock_path() -> Path:
    return Path(f"/tmp/mantis_test_{uuid.uuid4().hex[:10]}.sock")


def _write_model_files(
    target_dir: Path,
    species_code: str,
    reactions_code: str,
    constants_code: str,
    layout_code: str = "layout = {}\n",
) -> None:
    (target_dir / "species.py").write_text(species_code, encoding="utf-8")
    (target_dir / "reactions.py").write_text(reactions_code, encoding="utf-8")
    (target_dir / "kinetic_constants.py").write_text(constants_code, encoding="utf-8")
    (target_dir / "plot_layout.py").write_text(layout_code, encoding="utf-8")


def _make_simple_model_files(target_dir: Path, *, with_isotopes: bool = False) -> None:
    iso_std_block = (
        'isotope_standards = {"d34S": {"standard": "VCDT", "element": "S", "ratio": 0.0441626, "unit": "mUr"}}\n'
        if with_isotopes
        else ""
    )
    so4_iso_block = '        "isotopes": {"SO4_32": "d34S"},\n' if with_isotopes else ""
    h2s_iso_block = '        "isotopes": {"H2S_32": "d34S"},\n' if with_isotopes else ""
    so4_delta = ', "d34S": 21.0' if with_isotopes else ""

    species_code = f"""{iso_std_block}
species = {{
    "POC": {{
        "phase": "solid",
        "include": True,
        "formula": "CH2O",
        "diffusion": None,
        "bc_top": {{"Robin": "0.2 mol/(m^2 * yr)"}},
        "prefill": True,
    }},
    "SO4": {{
        "phase": "liquid",
        "include": True,
        "formula": "SO4^2-",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {{"m0": 4.99, "m1": 0.231}},
        "bc_top": {{"Dirichlet": 28.0, "dbl": "0.05 cm"{so4_delta}}},
        "prefill": True,
{so4_iso_block}    }},
    "H2S": {{
        "phase": "liquid",
        "include": True,
        "formula": "H2S",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {{"m0": 10.4, "m1": 0.273}},
        "bc_top": {{"Dirichlet": 0.0}},
        "prefill": False,
{h2s_iso_block}    }},
    "CO2": {{
        "phase": "liquid",
        "include": True,
        "formula": "CO2",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {{"m0": 10.0, "m1": 0.30}},
        "bc_top": {{"Dirichlet": 2.0}},
        "prefill": True,
    }},
}}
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


def _configure_fast_model(
    model: DiageneticModel,
    *,
    server_mode: bool = False,
    server_waits_for_steady_state: bool = True,
    server_waits_for: list[str] | None = None,
    server_returns: list[str] | None = None,
    server_socket: Path | str | None = None,
    t_end: str = "500 yr",
    state_data: str | Path | None = None,
) -> DiageneticModel:
    kwargs: dict = dict(
        grid_setup=[["0 cm", "20 cm", "2 mm", "1 cm"]],
        t_end=t_end,
        dt_init="1 day",
        dt_min="1 minute",
        dt_max="2 yr",
        steady_state_tolerance=1e-6,
        temp=5.0,
        salinity=35.0,
        pressure=1.0,
        w="0.1 cm/yr",
        phi={"top": 0.85, "bottom": 0.75, "decay": "3 cm"},
        bioturbation={"BT0": "5 cm^2/yr", "depth": "5 cm", "profile": "exponential", "solutes": True},
        bioirrigation={"BI0": "1.0 / yr", "depth": "3 cm", "profile": "exponential"},
        save_report=False,
        check_reactant_coexistence=False,
        server_mode=server_mode,
        server_waits_for_steady_state=server_waits_for_steady_state,
        server_waits_for=server_waits_for or [],
        server_returns=server_returns,
        server_socket=str(server_socket) if server_socket is not None else None,
    )
    if state_data is not None:
        kwargs["state_data"] = str(state_data)
    return model.configure(**kwargs)


# ---------------------------------------------------------------------------
# 1. Schema Parsing & Payload Validation
# ---------------------------------------------------------------------------


def test_parse_server_selectors_and_validation():
    species_transport = ["POC", "SO4", "H2S", "SO4_32"]
    bc_map = {
        "POC": {"type": "Robin", "top": 1e-8, "bot_type": "Neumann", "bot": 0.0},
        "SO4": {"type": "Dirichlet", "top": 28.0, "bot_type": "Neumann", "bot": 0.0, "d34S": 21.0},
        "H2S": {"type": "Dirichlet", "top": 0.0, "bot_type": "Neumann", "bot": 0.0},
        "SO4_32": {"type": "Dirichlet", "top": 26.8, "bot_type": "Neumann", "bot": 0.0},
    }
    species_defs = {
        "SO4": {"phase": "liquid", "include": True},
        "SO4_32": {"phase": "liquid", "include": True, "isotope_of": "SO4", "isotope_standard": "d34S"},
    }
    iso_stds = {"d34S": {"element": "S", "ratio": 0.0441626, "unit": "mUr"}}

    in_specs = parse_server_waits_for(
        [
            "species.SO4.bc_top",
            "top.bc.poc",
            "species.SO4.bc_bot",
            "top.bc.SO4.d34S",
        ],
        species_transport,
        bc_map,
        species_defs=species_defs,
        iso_stds=iso_stds,
    )
    assert [s.kind for s in in_specs] == ["bc_top", "bc_top", "bc_bot", "bc_top_delta"]
    assert [s.species for s in in_specs] == ["SO4", "POC", "SO4", "SO4"]
    assert in_specs[3].delta_key == "d34S"

    ret_specs = parse_server_returns(
        ["top.flux.so4", "bottom.flux.POC", "top.conc.H2S", "bottom.conc.SO4"],
        species_transport,
    )
    assert [(r.kind, r.species) for r in ret_specs] == [
        ("top_flux", "SO4"),
        ("bottom_flux", "POC"),
        ("top_conc", "H2S"),
        ("bottom_conc", "SO4"),
    ]
    assert parse_server_returns(None, species_transport) == []

    # Phase 2 parameter selectors: w and phi
    param_specs = parse_server_waits_for(
        ["w", "model.configure.w", "phi"],
        species_transport,
        bc_map,
    )
    assert [(s.kind, s.param) for s in param_specs] == [
        ("param", "w"),
        ("param", "w"),
        ("param", "phi"),
    ]
    with pytest.raises(InputFileError):
        parse_server_waits_for(["species.UNKNOWN.bc_top"], species_transport, bc_map)
    with pytest.raises(InputFileError):
        parse_server_waits_for(["species.SO4.invalid_attr"], species_transport, bc_map)
    with pytest.raises(InputFileError):
        parse_server_returns(["middle.flux.SO4"], species_transport)
    with pytest.raises(InputFileError):
        parse_server_waits_for(["species.H2S.bc_top.d34S"], species_transport, bc_map, species_defs, iso_stds)

    # Ambiguous case-insensitive match
    with pytest.raises(InputFileError):
        parse_server_returns(["top.flux.FE"], ["Fe", "fe"])


def test_validate_step_payload():
    bc_map = {
        "SO4": {"type": "Dirichlet", "top": 28.0, "bot_type": "Neumann", "bot": 0.0, "d34S": 21.0},
        "POC": {"type": "Robin", "top": 1e-8, "bot_type": "Neumann", "bot": 0.0},
    }
    specs = parse_server_waits_for(
        ["species.SO4.bc_top", "species.POC.bc_top", "species.SO4.bc_top.d34S"],
        ["SO4", "POC", "SO4_32"],
        bc_map,
        species_defs={"SO4_32": {"isotope_of": "SO4", "isotope_standard": "d34S"}},
        iso_stds={"d34S": {"element": "S", "ratio": 0.0441626, "unit": "mUr"}},
    )

    dt_s, vals = validate_step_payload([SEC_PER_YR, 20.0, 2e-8, 25.0], specs, bc_map)
    assert dt_s == pytest.approx(SEC_PER_YR)
    assert vals == pytest.approx([20.0, 2e-8, 25.0])

    dt_s2, vals2 = validate_step_payload(
        {"cmd": "step", "dt": "2 yr", "values": ["25 mmol/m^3", "0.31 mmol/(cm^2 * yr)", "22.5"]},
        specs,
        bc_map,
    )
    assert dt_s2 == pytest.approx(2.0 * SEC_PER_YR)
    assert vals2[0] == pytest.approx(0.025)
    assert vals2[1] == pytest.approx(3.1 / SEC_PER_YR)
    assert vals2[2] == pytest.approx(22.5)

    for bad in (
        [SEC_PER_YR, 20.0],  # wrong arity
        [0.0, 20.0, 1e-8, 21.0],  # dt == 0
        [-10.0, 20.0, 1e-8, 21.0],  # dt < 0
        [True, 20.0, 1e-8, 21.0],  # bool dt
        [SEC_PER_YR, -1.0, 1e-8, 21.0],  # negative Dirichlet conc
        [SEC_PER_YR, float("nan"), 1e-8, 21.0],  # NaN
        [SEC_PER_YR, "not_a_unit", 1e-8, 21.0],  # bad unit string
    ):
        with pytest.raises(ServerValidationError):
            validate_step_payload(bad, specs, bc_map)


# ---------------------------------------------------------------------------
# 2. MonolithicNewtonSystem.update_boundary_conditions Equivalence
# ---------------------------------------------------------------------------


def test_update_boundary_conditions_matches_fresh_system(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    simplefe_dir = Path(__file__).resolve().parent.parent / "src" / "mantis" / "examples" / "SimpleFe"
    model = DiageneticModel(
        base_dir=simplefe_dir,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="test_bc_equiv",
    )
    model.configure(
        grid_setup=[["0 cm", "10 cm", "1 mm", "1 cm"]],
        t_end="10 yr",
        temp=5.0,
        salinity=35.0,
        pressure=50.0,
        w="0.1404 cm/yr",
        phi={"top": 0.9, "bottom": 0.8, "decay": "2 cm"},
        bioturbation={"BT0": "10 cm^2/yr", "depth": "3 cm", "profile": "exponential", "solutes": True},
        bioirrigation={"BI0": "1.0 / yr", "depth": "2 cm", "profile": "exponential"},
    )
    mp, c, k, species_transport, z, D_mol, _ = model.setup()

    species_struct = [{"name": s, "var": getattr(c, s)} for s in species_transport]
    sys_upd = MonolithicNewtonSystem(species_struct, model._mesh, mp, model._bc_map, D_mol, z)

    # Update Dirichlet + DBL (SO4), Robin (POC), mixed-phase (Fe2_total), and speciated DIC/TA
    model._bc_map["SO4"]["top"] = 14.0
    model._bc_map["POC"]["top"] = model._bc_map["POC"]["top"] * 2.0
    model._bc_map["Fe2_total"]["top"] = 0.05
    model._bc_map["DIC"]["top"] = 2.4
    model._bc_map["TA"]["top"] = 2.5

    sys_upd.update_boundary_conditions(["SO4", "POC", "Fe2_total", "DIC", "TA"], mp)

    sys_fresh = MonolithicNewtonSystem(species_struct, model._mesh, mp, model._bc_map, D_mol, z)

    assert np.allclose(sys_upd.A, sys_fresh.A, rtol=1e-13, atol=1e-14)
    assert np.allclose(sys_upd.B_trans, sys_fresh.B_trans, rtol=1e-13, atol=1e-14)
    assert np.allclose(sys_upd.C, sys_fresh.C, rtol=1e-13, atol=1e-14)
    assert np.allclose(sys_upd.b_transport, sys_fresh.b_transport, rtol=1e-13, atol=1e-14)
    assert np.allclose(sys_upd.scale_vec, sys_fresh.scale_vec, rtol=1e-13, atol=1e-14)
    if sys_fresh._c_top_sub_const is not None and sys_upd._c_top_sub_const is not None:
        for key in sys_fresh._c_top_sub_const:
            assert sys_upd._c_top_sub_const[key] == pytest.approx(sys_fresh._c_top_sub_const[key], rel=1e-13, abs=1e-14)


# ---------------------------------------------------------------------------
# 3. Exact Finite-Volume Mass Conservation of server_returns Fluxes
# ---------------------------------------------------------------------------


def test_fv_boundary_flux_mass_conservation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_simple_model_files(tmp_path, with_isotopes=False)
    sock = _short_sock_path()

    model = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="test_fv_cons",
    )
    _configure_fast_model(
        model,
        server_mode=True,
        server_waits_for_steady_state=False,
        server_waits_for=["species.SO4.bc_top", "species.POC.bc_top"],
        server_returns=[
            "top.flux.SO4",
            "bottom.flux.SO4",
            "top.flux.POC",
            "bottom.flux.POC",
            "top.flux.H2S",
            "bottom.flux.H2S",
        ],
        server_socket=sock,
        t_end="10 yr",
    )

    exc_holder: list[BaseException] = []

    def _run():
        try:
            model.run()
        except BaseException as exc:  # pragma: no cover
            exc_holder.append(exc)

    th = threading.Thread(target=_run, daemon=True)
    th.start()

    try:
        # Wait briefly until socket is ready
        for _ in range(100):
            if sock.exists():
                break
            time.sleep(0.02)

        with MantisClient(sock, timeout=15.0) as client:
            hs = client.handshake()
            assert hs["status"] == "ok"
            z = np.asarray(hs["z"], dtype=np.float64)

            st0 = client.get_state(species=["SO4", "POC", "H2S"])
            so4_0 = np.asarray(st0["profiles"]["SO4"], dtype=np.float64)
            poc_0 = np.asarray(st0["profiles"]["POC"], dtype=np.float64)
            h2s_0 = np.asarray(st0["profiles"]["H2S"], dtype=np.float64)

            dt_ext = 2.0 * SEC_PER_YR
            resp = client.step(dt_ext, [18.0, 0.35 / SEC_PER_YR])
            assert resp["status"] == "ok"
            j_so4_top, j_so4_bot, j_poc_top, j_poc_bot, j_h2s_top, j_h2s_bot = resp["values"]

            st1 = client.get_state(species=["SO4", "POC", "H2S"])
            so4_1 = np.asarray(st1["profiles"]["SO4"], dtype=np.float64)
            poc_1 = np.asarray(st1["profiles"]["POC"], dtype=np.float64)
            h2s_1 = np.asarray(st1["profiles"]["H2S"], dtype=np.float64)

            client.shutdown()
    finally:
        th.join(timeout=15.0)

    assert not exc_holder, f"Server thread failed: {exc_holder[0]}"
    assert not sock.exists()

    vol = np.asarray(model._mesh.cellVolumes, dtype=np.float64)
    phi = np.asarray(model.mp.phi.value, dtype=np.float64)

    # Check total sulfur conservation: OSR converts 1 SO4 -> 1 H2S (stoich 1:1), so S_tot = SO4 + H2S has zero net reaction source!
    d_inv_s = float(np.sum(phi * vol * ((so4_1 + h2s_1) - (so4_0 + h2s_0))))
    net_flux_s = ((j_so4_top + j_h2s_top) - (j_so4_bot + j_h2s_bot)) * dt_ext
    assert net_flux_s == pytest.approx(d_inv_s, rel=1e-10, abs=1e-11)

    # Also verify carbon conservation if we set reaction rate? Here POC reacts via OSR (-2 * R_OSR) while SO4 reacts (-1 * R_OSR),
    # so d_inv(POC) - 2 * d_inv(SO4) eliminates R_OSR identically!
    d_inv_poc = float(np.sum((1.0 - phi) * vol * (poc_1 - poc_0)))
    d_inv_so4 = float(np.sum(phi * vol * (so4_1 - so4_0)))
    net_poc_minus_2so4 = ((j_poc_top - 2.0 * j_so4_top) - (j_poc_bot - 2.0 * j_so4_bot)) * dt_ext
    assert net_poc_minus_2so4 == pytest.approx(d_inv_poc - 2.0 * d_inv_so4, rel=1e-10, abs=1e-11)
    assert len(z) == len(vol)


# ---------------------------------------------------------------------------
# 4. End-to-End Unix Socket Protocol, Sync, Error Recovery & Raw Client
# ---------------------------------------------------------------------------


def test_server_end_to_end_protocol_and_raw_socket(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_simple_model_files(tmp_path, with_isotopes=True)
    sock = _short_sock_path()

    model = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="test_e2e_srv",
    )
    _configure_fast_model(
        model,
        server_mode=True,
        server_waits_for_steady_state=True,
        server_waits_for=["species.SO4.bc_top", "species.SO4.bc_top.d34S"],
        server_returns=["top.flux.so4", "top.conc.SO4", "bottom.conc.SO4_32"],
        server_socket=sock,
        t_end="500 yr",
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
        # Connect as soon as socket is bound (before spin-up necessarily completes!)
        for _ in range(200):
            if sock.exists():
                break
            time.sleep(0.01)
        assert sock.exists()

        # Use raw Unix domain socket to prove language-agnostic JSON-line IPC
        raw_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        raw_sock.settimeout(30.0)
        raw_sock.connect(str(sock))
        rfile = raw_sock.makefile("r", encoding="utf-8", newline="\n")
        wfile = raw_sock.makefile("w", encoding="utf-8", newline="\n")
        try:
            def _rpc(line_str: str) -> dict:
                wfile.write(line_str + "\n")
                wfile.flush()
                resp_line = rfile.readline()
                assert resp_line, "EOF from Mantis server"
                return json.loads(resp_line)

            # Handshake blocks until spin-up to steady state finishes
            hs = _rpc(json.dumps({"cmd": "handshake"}))
            assert hs["status"] == "ok"
            assert hs["steady_state_reached"] is True
            assert hs["waits_for"] == ["species.SO4.bc_top", "species.SO4.bc_top.d34S"]
            assert hs["returns"] == ["top.flux.so4", "top.conc.SO4", "bottom.conc.SO4_32"]
            t0 = hs["time"]
            assert t0 > 0.0

            # Invalid inputs must return error without crashing or corrupting state
            err_json = _rpc("{not valid json")
            assert err_json["status"] == "error" and err_json["code"] == "invalid_json"

            err_arity = _rpc(json.dumps([SEC_PER_YR, 20.0]))
            assert err_arity["status"] == "error" and err_arity["code"] == "invalid_arity"

            err_neg = _rpc(json.dumps([SEC_PER_YR, -5.0, 21.0]))
            assert err_neg["status"] == "error" and err_neg["code"] == "negative_concentration"

            err_dt = _rpc(json.dumps([-10.0, 20.0, 21.0]))
            assert err_dt["status"] == "error" and err_dt["code"] == "invalid_dt"

            # 1) Minimal raw tuple step with dt_ext > dt_max (multiple substeps)
            dt1 = 5.0 * SEC_PER_YR
            r1 = _rpc(json.dumps([dt1, 20.0, 25.0]))
            assert r1["status"] == "ok"
            assert r1["dt_achieved"] == pytest.approx(dt1, rel=1e-12)
            assert r1["time"] == pytest.approx(t0 + dt1, rel=1e-12)
            assert r1["substeps"] >= 2
            assert len(r1["values"]) == 3

            # 2) Structured step with dt_ext < dt_init (100 s < 1 day)
            dt2 = 100.0
            r2 = _rpc(json.dumps({"cmd": "step", "dt": dt2, "values": [20.0, 25.0]}))
            assert r2["status"] == "ok"
            assert r2["dt_achieved"] == pytest.approx(dt2, rel=1e-12)
            assert r2["substeps"] == 1
            assert r2["time"] == pytest.approx(t0 + dt1 + dt2, rel=1e-12)

            # 3) Next larger step should NOT be throttled down to 100s
            dt3 = 4.0 * SEC_PER_YR
            r3 = _rpc(json.dumps({"cmd": "step", "dt": "4 yr", "values": ["18 mmol/m^3", 25.0]}))
            assert r3["status"] == "ok"
            assert r3["dt_achieved"] == pytest.approx(dt3, rel=1e-12)
            assert r3["substeps"] <= 5

            # 4) save_state and get_state
            chk_path = tmp_path / "chk.npz"
            sv = _rpc(json.dumps({"cmd": "save_state", "path": str(chk_path)}))
            assert sv["status"] == "ok"
            assert chk_path.exists()

            gs = _rpc(json.dumps({"cmd": "get_state", "species": ["SO4", "SO4_32"]}))
            assert gs["status"] == "ok"
            assert "SO4" in gs["profiles"] and "SO4_32" in gs["profiles"]

            # 5) Clean shutdown
            sd = _rpc(json.dumps({"cmd": "shutdown"}))
            assert sd["status"] == "ok" and sd["event"] == "shutdown"
        finally:
            wfile.close()
            rfile.close()
            raw_sock.close()
    finally:
        th.join(timeout=30.0)

    assert not exc_holder, f"Server thread failed: {exc_holder[0]}"
    assert not sock.exists()
    assert len(res_holder) == 1
    assert res_holder[0].total_time == pytest.approx(t0 + dt1 + dt2 + dt3, rel=1e-12)


def test_server_returns_none_and_empty_waits_for(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_simple_model_files(tmp_path, with_isotopes=False)
    sock = _short_sock_path()

    model = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="test_param_srv",
    )
    _configure_fast_model(
        model,
        server_mode=True,
        server_waits_for_steady_state=False,
        server_waits_for=[],
        server_returns=None,
        server_socket=sock,
        t_end="10 yr",
    )

    exc_holder: list[BaseException] = []

    def _run():
        try:
            model.run()
        except BaseException as exc:  # pragma: no cover
            exc_holder.append(exc)

    th = threading.Thread(target=_run, daemon=True)
    th.start()

    try:
        for _ in range(100):
            if sock.exists():
                break
            time.sleep(0.01)

        with MantisClient(sock, timeout=15.0) as client:
            hs = client.handshake()
            assert hs["waits_for"] == []
            assert hs["returns"] == []
            r = client.step("1 yr", [], raw_tuple=True)
            assert r["status"] == "ok"
            assert r["values"] == []
            client.shutdown()
    finally:
        th.join(timeout=15.0)

    assert not exc_holder
    assert not sock.exists()


# ---------------------------------------------------------------------------
# 5. Physical Equivalence: Two-Stage Restart vs Server Mode
# ---------------------------------------------------------------------------


def test_server_mode_matches_two_stage_restart(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _make_simple_model_files(tmp_path, with_isotopes=False)

    # Standalone Stage 1: spin up to steady state at SO4 = 28 mM
    m1 = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="standalone_s1",
    )
    _configure_fast_model(m1, server_mode=False, t_end="500 yr")
    res1 = m1.run()
    state_file = Path(res1.save_state(tmp_path / "steady_s1.npz"))

    # Standalone Stage 2: restart from steady state, drop SO4 bc_top to 14 mM, run 20 yr
    m2 = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="standalone_s2",
    )
    _configure_fast_model(m2, server_mode=False, t_end="20 yr", state_data=state_file)
    m2.configure(steady_state_tolerance=1e-18, dt_tolerance=1e-18, bc_overrides={"SO4": {"top": 14.0}})
    res2 = m2.run()

    # Server-mode single run: spin up to steady state, then 4 x 5 yr steps at SO4 = 14 mM
    sock = _short_sock_path()
    ms = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="server_equiv",
    )
    _configure_fast_model(
        ms,
        server_mode=True,
        server_waits_for_steady_state=True,
        server_waits_for=["species.SO4.bc_top"],
        server_returns=["top.flux.SO4"],
        server_socket=sock,
        t_end="500 yr",
    )

    srv_res_holder: list = []
    exc_holder: list[BaseException] = []

    def _run_srv():
        try:
            srv_res_holder.append(ms.run())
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
            for _ in range(4):
                step_r = client.step("5 yr", [14.0])
                assert step_r["status"] == "ok"
            client.shutdown()
    finally:
        th.join(timeout=30.0)

    assert not exc_holder, f"Server run failed: {exc_holder[0]}"
    res_srv = srv_res_holder[0]

    for sp in ("SO4", "POC", "H2S"):
        p_standalone = np.asarray(getattr(res2.c, sp).value, dtype=np.float64)
        p_server = np.asarray(getattr(res_srv.c, sp).value, dtype=np.float64)
        assert np.allclose(p_server, p_standalone, rtol=5e-3, atol=1e-4)


def test_variable_external_dt_sync_after_large_spinup_dt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify driver-transmitted dt overrides a large spin-up dt and tracks variable steps."""
    monkeypatch.chdir(tmp_path)
    _make_simple_model_files(tmp_path, with_isotopes=False)
    sock = _short_sock_path()

    model = DiageneticModel(
        base_dir=tmp_path,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
        experiment="test_var_dt_sync",
    )
    _configure_fast_model(
        model,
        server_mode=True,
        server_waits_for_steady_state=True,
        server_waits_for=["species.SO4.bc_top"],
        server_returns=["top.flux.SO4"],
        server_socket=sock,
        t_end="500 yr",
    )
    model.configure(dt_max="10 yr")

    res_holder: list = []
    exc_holder: list[BaseException] = []

    def _run() -> None:
        try:
            res_holder.append(model.run())
        except BaseException as exc:  # pragma: no cover
            exc_holder.append(exc)

    th = threading.Thread(target=_run, daemon=True)
    th.start()

    try:
        with MantisClient(sock, timeout=30.0, wait_timeout=15.0) as client:
            hs = client.handshake()
            assert hs["steady_state_reached"] is True
            t_curr = float(hs["time"])

            dt_seq_yr = [0.5, 2.0, 0.1, 5.0]
            for dt_yr, bc_so4 in zip(dt_seq_yr, [24.0, 20.0, 18.0, 22.0]):
                dt_s = dt_yr * SEC_PER_YR
                resp = client.step(dt_s, [bc_so4], raw_tuple=True)
                assert resp["status"] == "ok"
                assert resp["dt_achieved"] == pytest.approx(dt_s, rel=1e-12)
                t_curr += dt_s
                assert resp["time"] == pytest.approx(t_curr, rel=1e-12)
                # First three steps (0.5, 2.0, 0.1 yr) should each complete in 1 substep
                if dt_yr <= 2.0:
                    assert resp["substeps"] == 1

            client.shutdown()
    finally:
        th.join(timeout=30.0)

    assert not exc_holder, f"Server failed: {exc_holder[0]}"
    assert len(res_holder) == 1
    assert res_holder[0].total_time == pytest.approx(t_curr, rel=1e-12)

