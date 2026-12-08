#!/usr/bin/env python
"""drive_velde_server.py

External client script driving the Van de Velde et al. (2016) Mantis server
with a 1000-year sinusoidal (+/-50%) organic matter delivery cycle followed by
100 years at baseline delivery to return to steady state, using dt = 2 years.

Run `python run_velde_server.py` in Terminal 1, then run this script in Terminal 2:
    python drive_velde_server.py
"""

from __future__ import annotations

import csv
import math
import statistics
import time
from pathlib import Path

from mantis import MantisClient

SOCKET_PATH = "/tmp/mantis_velde_server.sock"

SEC_PER_YR = 365.25 * 86400.0
POC_FAST_BASE = (365.25 * 1e-2) / SEC_PER_YR   # 365.25 umol/(cm^2 * yr) in mol/(m^2 * s)
POC_SLOW_BASE = (182.625 * 1e-2) / SEC_PER_YR  # 182.625 umol/(cm^2 * yr) in mol/(m^2 * s)

DT_YR = 1.0
DT_SEC = DT_YR * SEC_PER_YR
CYCLE_STEPS = 1000     # 1000 years (full 2*pi cycle)
RECOVERY_STEPS = 50   # 100 years return to steady state
TOTAL_STEPS = CYCLE_STEPS + RECOVERY_STEPS


def main() -> None:
    step_times_ms: list[float] = []
    total_substeps = 0
    total_newton_iters = 0
    rows: list[list[float | int]] = []

    with MantisClient(SOCKET_PATH, timeout=120.0, wait_timeout=30.0) as client:
        t_hs = time.perf_counter()
        hs = client.handshake()
        if hs.get("status") != "ok":
            raise RuntimeError(f"Handshake failed: {hs}")

        print(
            f"[Client] Connected to '{hs['experiment']}' "
            f"(spin-up steady={hs['steady_state_reached']}, "
            f"t_spinup={hs['time'] / SEC_PER_YR:.2f} yr, "
            f"wait={time.perf_counter() - t_hs:.3f} s)",
            flush=True,
        )
        print(f"[Client] Driving {TOTAL_STEPS} steps at dt = {DT_YR:.1f} yr...", flush=True)

        wall_start = time.perf_counter()
        for idx in range(TOTAL_STEPS):
            t_rel_yr = (idx + 1) * DT_YR
            factor = (
                1.0 + 0.5 * math.sin(2.0 * math.pi * t_rel_yr / 1000.0)
                if idx < CYCLE_STEPS
                else 1.0
            )

            # Transmit [dt, val_0, val_1, ...] so Mantis synchronizes its timestep to the driver
            t0 = time.perf_counter()
            resp = client.step(
                DT_SEC,
                [POC_FAST_BASE * factor, POC_SLOW_BASE * factor],
                raw_tuple=True,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            if resp.get("status") != "ok":
                raise RuntimeError(f"Step {idx + 1} failed: {resp}")

            step_times_ms.append(elapsed_ms)
            substeps = int(resp["substeps"])
            n_iters = int(resp["newton_iters"])
            total_substeps += substeps
            total_newton_iters += n_iters

            flux_o2, flux_so4, flux_fe2, flux_fes = resp["values"]
            rows.append([
                t_rel_yr, factor, flux_o2, flux_so4, flux_fe2, flux_fes,
                elapsed_ms, substeps, n_iters,
            ])

            if (idx + 1) % 100 == 0 or idx == TOTAL_STEPS - 1:
                print(
                    f"  step {idx + 1:3d}/{TOTAL_STEPS} (t_rel={t_rel_yr:6.1f} yr, "
                    f"OM_factor={factor:.3f}): step_time={elapsed_ms:6.2f} ms, "
                    f"substeps={substeps}, iters={n_iters}",
                    flush=True,
                )

        wall_total_s = time.perf_counter() - wall_start
        client.shutdown()

    csv_path = Path(__file__).resolve().parent / "velde_server_timeseries.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "t_rel_yr",
            "om_factor",
            "top_flux_O2_mol_m2_s",
            "top_flux_SO4_mol_m2_s",
            "top_flux_Fe2_total_mol_m2_s",
            "bottom_flux_FeS_mol_m2_s",
            "step_wall_ms",
            "substeps",
            "newton_iters",
        ])
        writer.writerows(rows)

    sorted_ms = sorted(step_times_ms)
    p95_ms = sorted_ms[min(len(sorted_ms) - 1, int(0.95 * len(sorted_ms)))]
    sim_years = TOTAL_STEPS * DT_YR

    print("\n--- Coupled Benchmark Summary ---")
    print(f"Total coupled steps : {TOTAL_STEPS} (dt = {DT_YR} yr, {sim_years:.0f} yr simulated)")
    print(f"Total wall time     : {wall_total_s:.3f} s ({sim_years / wall_total_s:.1f} sim-yr/s)")
    print(f"Total substeps      : {total_substeps} (avg {total_substeps / TOTAL_STEPS:.2f}/step)")
    print(f"Total Newton iters  : {total_newton_iters} (avg {total_newton_iters / TOTAL_STEPS:.2f}/step)")
    print(
        "Per-step latency    : "
        f"min={min(step_times_ms):.2f} ms, "
        f"median={statistics.median(step_times_ms):.2f} ms, "
        f"mean={statistics.mean(step_times_ms):.2f} ms, "
        f"p95={p95_ms:.2f} ms, "
        f"max={max(step_times_ms):.2f} ms"
    )
    print(f"Saved time series   : {csv_path}")


if __name__ == "__main__":
    main()
