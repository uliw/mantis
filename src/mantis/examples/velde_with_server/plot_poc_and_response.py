#!/usr/bin/env python
"""plot_poc_and_response.py

Plot the time-varying POC delivery flux together with the per-step response
time of the Van de Velde et al. (2016) Mantis server in a single figure.

Response times are drawn as thin vertical columns on a secondary y-axis scaled
so that the tallest column stays below 20% of the plot height.

Usage:
    python plot_poc_and_response.py
    python plot_poc_and_response.py --csv velde_server_timeseries.csv --show
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Baseline POC fluxes from drive_velde_server.py in umol / (cm^2 * yr)
POC_FAST_BASE_UMOL_CM2_YR = 365.25
POC_SLOW_BASE_UMOL_CM2_YR = 182.625
POC_TOTAL_BASE_UMOL_CM2_YR = POC_FAST_BASE_UMOL_CM2_YR + POC_SLOW_BASE_UMOL_CM2_YR


def load_timeseries(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load time (yr), OM forcing factor, and per-step wall time (ms)."""
    data = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=float)
    t_yr = np.atleast_1d(data["t_rel_yr"])
    om_factor = np.atleast_1d(data["om_factor"])
    step_wall_ms = np.atleast_1d(data["step_wall_ms"])
    return t_yr, om_factor, step_wall_ms


def make_plot(
    csv_path: Path,
    out_pdf: Path,
    out_png: Path | None = None,
    max_bar_fraction: float = 0.18,
    show: bool = False,
) -> None:
    """Generate the combined POC flux and server response-time figure."""
    t_yr, om_factor, step_wall_ms = load_timeseries(csv_path)
    poc_flux = om_factor * POC_TOTAL_BASE_UMOL_CM2_YR

    dt_yr = float(np.median(np.diff(t_yr))) if len(t_yr) > 1 else 1.0
    bar_width = 0.65 * dt_yr

    fig, ax_poc = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax_rt = ax_poc.twinx()

    # Keep the POC line above the response-time bars
    ax_poc.set_zorder(ax_rt.get_zorder() + 1)
    ax_poc.patch.set_visible(False)

    # Response time as thin columns, capped below 20% of the graph height
    bar_color = "#6c757d"
    bars = ax_rt.bar(
        t_yr,
        step_wall_ms,
        width=bar_width,
        color=bar_color,
        alpha=0.75,
        linewidth=0.0,
        label="Model response time",
    )

    max_rt = float(np.max(step_wall_ms))
    ax_rt.set_ylim(0.0, max_rt / max_bar_fraction)

    # Show clean ticks on the right axis covering only the data range
    rt_top_tick = float(np.ceil(max_rt / 5.0) * 5.0) if max_rt > 5.0 else float(np.ceil(max_rt))
    ax_rt.set_yticks(np.linspace(0.0, rt_top_tick, 3))
    ax_rt.set_ylabel("Response time (ms)", color=bar_color)
    ax_rt.tick_params(axis="y", colors=bar_color)

    # POC flux line on primary y-axis
    line_color = "#1f5a99"
    (line,) = ax_poc.plot(
        t_yr,
        poc_flux,
        color=line_color,
        linewidth=1.8,
        label="Total POC flux",
    )
    ax_poc.axhline(
        POC_TOTAL_BASE_UMOL_CM2_YR,
        color=line_color,
        linestyle="--",
        linewidth=0.9,
        alpha=0.5,
        label="Baseline POC flux",
    )

    ax_poc.set_xlim(float(t_yr[0]), float(t_yr[-1]))
    ax_poc.set_ylim(0.0, float(np.max(poc_flux)) * 1.12)
    ax_poc.set_xlabel("Time (yr)")
    ax_poc.set_ylabel(r"Total POC flux ($\mu\mathrm{mol}\,\mathrm{cm}^{-2}\,\mathrm{yr}^{-1}$)", color=line_color)
    ax_poc.tick_params(axis="y", colors=line_color)
    ax_poc.grid(True, axis="x", linestyle=":", alpha=0.4)

    # Combined legend
    handles = [line, bars]
    labels = [h.get_label() for h in handles]
    ax_poc.legend(handles, labels, loc="upper right", frameon=True, framealpha=0.9)

    ax_poc.set_title("MANTIS Server Mode: POC Flux and Response Time")

    fig.savefig(out_pdf)
    if out_png is not None:
        fig.savefig(out_png, dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Plot POC flux and Mantis server response time in a single graph."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=here / "velde_server_timeseries.csv",
        help="Path to velde_server_timeseries.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=here / "poc_flux_and_response_time.pdf",
        help="Output PDF path",
    )
    parser.add_argument(
        "--png",
        type=Path,
        default=here / "poc_flux_and_response_time.pdf",
        help="Output PNG path",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot interactively",
    )
    args = parser.parse_args()

    make_plot(args.csv, args.out, out_png=args.png, show=args.show)
    print(f"Saved {args.out} and {args.png}")


if __name__ == "__main__":
    main()
