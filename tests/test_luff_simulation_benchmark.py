"""Test regression benchmark for Luff and Wallmann (2003) simulation."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_luff_and_wallmann_2003_simulation_benchmark(tmp_path: Path):
    """
    Run Luff and Wallmann (2003) simulation in an isolated temp directory and verify accuracy against reference results.

    Requirements:
    1. Copies examples/Luff_and_Wallmann_2003 to tmp_path and runs run_luff_model.py.
    2. Exits cleanly with returncode == 0 in under 60 seconds.
    3. Compares simulated concentrations with run_luff_model_reference.csv.
    4. Asserts normalized mean error across grid spacing is <= 1% for every active species.
    """
    repo_root = Path(__file__).resolve().parent.parent
    src_sim_dir = repo_root / "src" / "mantis" / "examples" / "Luff_and_Wallmann_2003"
    reference_csv = src_sim_dir / "run_luff_model_reference.csv"

    assert src_sim_dir.is_dir(), f"Simulation directory not found: {src_sim_dir}"
    assert reference_csv.exists(), f"Reference CSV not found: {reference_csv}"

    work_dir = tmp_path / "Luff_and_Wallmann_2003"
    shutil.copytree(src_sim_dir, work_dir, ignore=shutil.ignore_patterns("__pycache__"))
    sim_script = work_dir / "run_luff_model.py"
    output_csv = work_dir / "run_luff_model.csv"
    output_csv.unlink(missing_ok=True)

    assert sim_script.exists(), f"Simulation script not found: {sim_script}"

    # 1 & 2. Run simulation with a 60-second timeout
    try:
        proc = subprocess.run(
            [sys.executable, str(sim_script)],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"Simulation timed out (> 60 seconds): {exc}")

    assert proc.returncode == 0, (
        f"Simulation exited with return code {proc.returncode}.\n"
        f"--- STDOUT ---\n{proc.stdout}\n"
        f"--- STDERR ---\n{proc.stderr}\n"
    )

    assert output_csv.exists(), f"Output CSV was not produced: {output_csv}"

    # 3. Load results and reference
    sim_df = pd.read_csv(output_csv)
    ref_df = pd.read_csv(reference_csv)

    assert len(sim_df) == len(ref_df), (
        f"Grid size mismatch: sim has {len(sim_df)} points, ref has {len(ref_df)} points."
    )

    # Calculate grid spacing weights (normalized by total domain length)
    z = ref_df["z"].to_numpy()
    dz = np.diff(z)
    dz = np.append(dz, dz[-1])
    total_length = z[-1] - z[0]
    weights = dz / total_length

    # 4. Compare all concentration columns (c_*)
    cols_to_check = [c for c in ref_df.columns if c.startswith("c_") and c in sim_df.columns]
    assert len(cols_to_check) > 0, "No concentration columns found to compare."

    errors = {}
    failing_species = {}

    for col in cols_to_check:
        c_ref = ref_df[col].to_numpy()
        c_sim = sim_df[col].to_numpy()

        valid_mask = ~np.isnan(c_ref) & ~np.isnan(c_sim)
        if not np.any(valid_mask):
            continue

        scale = np.max(np.abs(c_ref[valid_mask]))

        # Skip species that are identically zero (inactive or zero-background)
        if scale < 1e-15:
            continue

        normalized_pointwise_err = np.abs(c_sim[valid_mask] - c_ref[valid_mask]) / scale
        w_sub = weights[valid_mask]
        w_sub_norm = w_sub / np.sum(w_sub)
        mean_err = np.sum(normalized_pointwise_err * w_sub_norm)
        errors[col] = mean_err

        if mean_err > 0.01:
            failing_species[col] = mean_err

    if failing_species:
        report = "\n".join(
            f"  {col}: {err * 100:.3f}% error (exceeds 1.000% threshold)"
            for col, err in failing_species.items()
        )
        pytest.fail(f"Simulation accuracy check failed for Luff and Wallmann (2003):\n{report}")
