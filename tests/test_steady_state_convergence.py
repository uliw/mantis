"""Tests for dt-independent steady-state convergence detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mantis import DiageneticModel

SEC_PER_YR = 365.25 * 86400.0


def _write_test_model(target_dir: Path) -> None:
    (target_dir / "species.py").write_text(
        """species = {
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
}
""",
        encoding="utf-8",
    )
    (target_dir / "reactions.py").write_text(
        """limiters = {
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
""",
        encoding="utf-8",
    )
    (target_dir / "kinetic_constants.py").write_text(
        """kinetic_constants = {
    "k_POC": "0.05 1/year",
    "K_SO4": "1.0 mol/m^3",
}
""",
        encoding="utf-8",
    )
    (target_dir / "plot_layout.py").write_text("layout = {}\n", encoding="utf-8")


def _run_model(
    work_dir: Path,
    experiment: str,
    *,
    t_end: str = "2000 yr",
    dt_init: str = "1 day",
    dt_min: str = "1 minute",
    dt_max: str = "2 yr",
    steady_state_tolerance: float = 1e-5,
    state_data: str | Path | None = None,
):
    model = DiageneticModel(
        base_dir=work_dir,
        species=work_dir / "species.py",
        reactions=work_dir / "reactions.py",
        constants=work_dir / "kinetic_constants.py",
        layout=work_dir / "plot_layout.py",
        experiment=experiment,
    )
    cfg: dict = dict(
        grid_setup=[["0 cm", "20 cm", "2 mm", "1 cm"]],
        t_end=t_end,
        dt_init=dt_init,
        dt_min=dt_min,
        dt_max=dt_max,
        steady_state_tolerance=steady_state_tolerance,
        temp=5.0,
        salinity=35.0,
        pressure=1.0,
        w="0.1 cm/yr",
        phi={"top": 0.85, "bottom": 0.75, "decay": "3 cm"},
        bioturbation={
            "BT0": "5 cm^2/yr",
            "depth": "5 cm",
            "profile": "exponential",
            "solutes": True,
        },
        bioirrigation={
            "BI0": "1.0 / yr",
            "depth": "3 cm",
            "profile": "exponential",
        },
        save_report=False,
        check_reactant_coexistence=False,
    )
    if state_data is not None:
        cfg["state_data"] = str(state_data)
    model.configure(**cfg)
    return model.run()


def test_steady_state_convergence_is_dt_independent(tmp_path: Path):
    """Shutoff time and profiles must agree across 100x span in dt_max."""
    _write_test_model(tmp_path)

    res_ref = _run_model(
        tmp_path,
        "ss_ref",
        t_end="2000 yr",
        dt_init="1 day",
        dt_max="2 yr",
        steady_state_tolerance=0.0,
    )
    assert res_ref.mp.steady_state_reached is False

    configs = [
        ("ss_dt_0p25yr", "0.1 day", "0.25 yr"),
        ("ss_dt_2yr", "1 day", "2 yr"),
        ("ss_dt_25yr", "10 day", "25 yr"),
    ]
    results = []
    for name, dt_init, dt_max in configs:
        res = _run_model(
            tmp_path,
            name,
            t_end="2000 yr",
            dt_init=dt_init,
            dt_max=dt_max,
            steady_state_tolerance=1e-5,
        )
        t_yr = res.total_time / SEC_PER_YR
        assert res.mp.steady_state_reached is True, f"{name} did not reach steady state"
        assert 50.0 < t_yr < 2000.0, f"{name} stopped at unexpected time {t_yr:.2f} yr"
        results.append((name, t_yr, res))

    times_yr = {name: t_yr for name, t_yr, _ in results}
    # Well-resolved runs (dt_max << tau_POC = 20 yr) must trigger at nearly the same physical time
    # even though their timestep sizes differ by 8x.
    assert abs(times_yr["ss_dt_2yr"] - times_yr["ss_dt_0p25yr"]) < 25.0, (
        f"Resolved steady-state shutoff times varied too much across dt_max: {times_yr}"
    )
    # Even at dt_max = 25 yr (~ tau_POC, where Backward Euler damps decay slightly slower than exp(-t/tau)),
    # shutoff stays in the same physical window rather than inflating by 25x (the old unnormalized behavior).
    assert times_yr["ss_dt_25yr"] < 550.0, (
        f"Coarse dt_max=25 yr run terminated far too late: {times_yr}"
    )

    for sp in ("POC", "SO4", "H2S"):
        p_ref = np.asarray(getattr(res_ref.c, sp).value, dtype=np.float64)
        scale = max(float(np.max(np.abs(p_ref))), 1.0)
        for name, _, res in results:
            p = np.asarray(getattr(res.c, sp).value, dtype=np.float64)
            assert np.allclose(p, p_ref, rtol=2e-3, atol=1e-4 * scale), (
                f"{name} profile for {sp} deviated from 2000-yr reference"
            )
        p_fine = np.asarray(getattr(results[0][2].c, sp).value, dtype=np.float64)
        p_coarse = np.asarray(getattr(results[2][2].c, sp).value, dtype=np.float64)
        assert np.allclose(p_fine, p_coarse, rtol=2e-3, atol=1e-4 * scale), (
            f"Fine and coarse dt_max profiles for {sp} deviated"
        )


def test_restart_from_unconverged_state_does_not_exit_early(tmp_path: Path):
    """Restarting an unconverged state with tiny dt_init must not falsely stop at step 6."""
    _write_test_model(tmp_path)

    res_full = _run_model(
        tmp_path,
        "full_baseline",
        t_end="2000 yr",
        dt_init="1 day",
        dt_max="2 yr",
        steady_state_tolerance=1e-5,
    )
    assert res_full.mp.steady_state_reached is True

    res_partial = _run_model(
        tmp_path,
        "partial_10yr",
        t_end="10 yr",
        dt_init="1 day",
        dt_max="2 yr",
        steady_state_tolerance=0.0,
    )
    partial_path = Path(res_partial.save_state(tmp_path / "partial_state.npz"))

    res_restart = _run_model(
        tmp_path,
        "restart_unconverged",
        t_end="2000 yr",
        dt_init="1 hour",
        dt_min="1 minute",
        dt_max="2 yr",
        steady_state_tolerance=1e-5,
        state_data=partial_path,
    )
    assert res_restart.step > 20, f"Restart exited falsely early at step {res_restart.step}"
    assert res_restart.mp.steady_state_reached is True

    for sp in ("POC", "SO4", "H2S"):
        p_full = np.asarray(getattr(res_full.c, sp).value, dtype=np.float64)
        p_restart = np.asarray(getattr(res_restart.c, sp).value, dtype=np.float64)
        assert np.allclose(p_restart, p_full, rtol=2e-3, atol=1e-4), (
            f"Restarted run profile for {sp} deviated from uninterrupted steady state"
        )


def test_restart_from_converged_state_exits_immediately(tmp_path: Path):
    """Restarting an already-converged steady-state archive should exit at step 6."""
    _write_test_model(tmp_path)

    res_ss = _run_model(
        tmp_path,
        "converged_origin",
        t_end="2000 yr",
        dt_init="1 day",
        dt_max="2 yr",
        steady_state_tolerance=1e-5,
    )
    assert res_ss.mp.steady_state_reached is True
    ss_path = Path(res_ss.save_state(tmp_path / "converged_state.npz"))

    res_restart = _run_model(
        tmp_path,
        "restart_converged",
        t_end="2000 yr",
        dt_init="1 day",
        dt_max="100 yr",
        steady_state_tolerance=1e-5,
        state_data=ss_path,
    )
    assert res_restart.mp.steady_state_reached is True
    assert res_restart.step == 6
