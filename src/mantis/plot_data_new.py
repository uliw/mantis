#!/usr/bin/env python
# Mantis-RTM: A Python library for reaction-transport modeling
#
# Copyright (C), 2026 - Ulrich G. Wortmann
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or (at
# your option) any later version.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Plot diagenetic modeling data.

This module provides flexible plotting functionality for diagenetic modeling data.
The main `plot()` function can be used with default settings or with a custom
plot_description dictionary for complete control over plot structure.

It also supports overlaying measured data from a CSV file and loading plot
layouts dynamically from external Python files.

Examples
--------
Basic Usage::

    import plot_data_new
    import pandas as pd

    df = pd.read_csv("model_output.csv")
    plot_data_new.plot(df, display_length=4, outfile="output.pdf")

Overlaying Measured Data::

    plot_data_new.plot(df, 4, "output.pdf", measured_data_path="measured.csv")

Custom Plot Description::

    plot_description = {
        "first_subplot": {
            "xaxis": [df.z, "Depth [m]"],
            "left": [
                [df.c_SO4, "SO4 [mmol]", {"color": "blue"}],
                [df.c_h2s, "H2S [mmol]", {"color": "red", "linestyle": "--"}],
            ],
            "left_ylabel": "Concentration [mmol/l]",
            "right": [[df.c_o2, "O2 [μmol]", {"color": "green"}]],
            "right_ylabel": "O2 [μmol/l]",
            "options-left": ["set_ylim(-55, 30)", "exclude_y(-4, 20)"],
        },
    }
    plot_data_new.plot(df, 10, "output.pdf", plot_description=plot_description)

"""

import argparse
import contextlib
import importlib.util
import pathlib as pl
import re
import warnings

from cycler import cycler
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.scale as mscale
import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd

__all__ = [
    "liquid_species",
    "solid_species",
    "reaction_rates",
    "isotopes",
    "SpecConfig",
    "plot",
    "load_layout_from_file",
    "compile_declarative_layout",
    "exclude_y",
    "broken_y",
    "broken_axis",
    "show_grid",
]

# import matplotlib
# matplotlib.use("TkAgg")

# Maximum number of right y-axes supported per subplot
MAX_RIGHT_AXES = 10

# Line styles cycled when the color palette wraps around
_LINESTYLE_CYCLE = ("-", "--", "-.", ":")


def _cycle_color_and_linestyle(cmap, color_idx):
    """Return ``(color, linestyle)`` for ``color_idx``, cycling linestyle on color wrap."""
    num_colors = getattr(cmap, "N", 10) or 10
    color = cmap(color_idx % num_colors)
    cycle_idx = color_idx // num_colors
    linestyle = _LINESTYLE_CYCLE[cycle_idx % len(_LINESTYLE_CYCLE)]
    return color, linestyle


def _apply_linestyle_prop_cycle(ax):
    """Configure an axis prop_cycle to cycle linestyles when colors repeat."""
    prop_keys = plt.rcParams["axes.prop_cycle"].by_key()
    if "color" in prop_keys and "linestyle" not in prop_keys:
        ax.set_prop_cycle(
            cycler(linestyle=list(_LINESTYLE_CYCLE)) * cycler(color=prop_keys["color"])
        )


class SpecConfig(dict):
    """Base dictionary wrapper for declarative plot specifications."""

    kind = "generic"

    def __new__(cls, *args, **kwargs):
        """Construct new instance or wrap list of specification dictionaries."""
        if len(args) == 1 and isinstance(args[0], (list, tuple)):
            # If user passed a list of spec dicts, wrap each one
            return [cls(item) for item in args[0]]
        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        """Initialize declarative spec dictionary with kind metadata."""
        if len(args) == 1 and isinstance(args[0], (list, tuple)):
            return
        super().__init__(*args, **kwargs)
        self["_kind"] = getattr(self, "kind", "generic")


class liquid_species(SpecConfig):
    """Declarative plot configuration for dissolved porewater solutes."""

    kind = "liquid"


class solid_species(SpecConfig):
    """Declarative plot configuration for solid sediment minerals."""

    kind = "solid"


class reaction_rates(SpecConfig):
    """Declarative plot configuration for reaction kinetic rates."""

    kind = "reaction_rates"


class isotopes(SpecConfig):
    """Declarative plot configuration for isotopic delta signatures."""

    kind = "isotopes"


def _parse_dimension_inches(value):
    """Parse a figure dimension (number or string like '5 in', '12 cm') into inches."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.strip().lower()
        units = {
            "inches": 1.0,
            "inch": 1.0,
            "in": 1.0,
            "cm": 1.0 / 2.54,
            "mm": 1.0 / 25.4,
            "pts": 1.0 / 72.0,
            "pt": 1.0 / 72.0,
        }
        for suffix, scale in units.items():
            if s.endswith(suffix):
                num_str = s[: -len(suffix)].strip()
                return float(num_str) * scale
        return float(s)
    raise ValueError(f"Unsupported figure dimension: {value!r}")


def plot(
    df,
    display_length,
    outfile,
    show=True,
    plot_description=None,
    measured_data_path=None,
    fig_handle=None,
    keep_open=False,
    title=None,
):
    """Plot sediment geochemical profiles dynamically based on a layout description.

    Parameters
    ----------
    df : pandas.DataFrame
        Simulation output dataframe containing depth (`z`) and chemical concentrations/rates.
    display_length : float
        Maximum sediment depth to display on the profile axis [m].
    outfile : str
        Output file path for the rendered figure (e.g. `'output.pdf'`).
    show : bool, default=True
        Whether to display the plot interactively using `plt.show()`.
    plot_description : dict or None, optional
        Dictionary mapping subplot identifiers to axis configurations and series definitions.
        If None, generates an automated default overview plot for all present species.
    measured_data_path : str, Path, or None, optional
        Optional path to a CSV file of empirical field or lab measurements to overlay
        as scatter points on the simulated continuous profiles.
    fig_handle : matplotlib.figure.Figure or None, optional
        Optional existing matplotlib figure to clear and reuse (e.g. during live video frame rendering).
    keep_open : bool, default=False
        If True, prevents closing the matplotlib figure handle upon return.
    title : str or None, optional
        Title string displayed at the top of the plot.

    Returns
    -------
    tuple[matplotlib.figure.Figure, list[matplotlib.axes.Axes]]
        ``(fig, ax_objects)`` containing the rendered figure and subplot axes.

    """
    # Use default plot structure if none provided
    if plot_description is None:
        plot_description = _get_default_plot_description(df)

    # Filter for valid subplot configurations (must be dictionaries)
    valid_subplots = {k: v for k, v in plot_description.items() if isinstance(v, dict)}
    n_subplots = len(valid_subplots)

    if n_subplots == 0:
        raise ValueError("No valid subplots to create")

    # Load measured data if path provided
    df2 = _load_measured_data(measured_data_path)

    # Create figure and subplots with constrained layout
    if fig_handle is None:
        try:
            fig, axes = plt.subplots(n_subplots, 1, layout="constrained")
        except TypeError:
            fig, axes = plt.subplots(n_subplots, 1, constrained_layout=True)
        if n_subplots == 1:
            axes = [axes]
    else:
        fig = fig_handle
        for ax in fig.axes:
            try:
                ax.set_xscale("linear")
                ax.set_yscale("linear")
            except Exception:
                pass
        fig.clear()
        if hasattr(fig, "set_layout_engine"):
            fig.set_layout_engine("constrained")
        else:
            with contextlib.suppress(Exception):
                fig.set_constrained_layout(True)
        axes = fig.subplots(n_subplots, 1)
        if n_subplots == 1:
            axes = [axes]

    # Get figure width from top-level or first subplot
    # Support both 'fig_width' and 'plot_width'
    fig_width = plot_description.get("fig_width", plot_description.get("plot_width"))
    if fig_width is None and valid_subplots:
        first_config = list(valid_subplots.values())[0]
        fig_width = first_config.get("fig_width", first_config.get("plot_width", 12))
    elif fig_width is None:
        fig_width = 12
    fig_width = _parse_dimension_inches(fig_width)

    # Get figure height from top-level or first subplot
    # Support both 'fig_height' and 'plot_height'
    fig_height = plot_description.get("fig_height", plot_description.get("plot_height"))
    if fig_height is None and valid_subplots:
        first_config = list(valid_subplots.values())[0]
        fig_height = first_config.get("fig_height", first_config.get("plot_height"))
    if fig_height is None:
        fig_height = 2 + 2 * n_subplots
    else:
        fig_height = _parse_dimension_inches(fig_height)

    # Calculate maximum number of right axes across all subplots
    max_right_axes = 0
    # Potential keys: "right", "right1", "right2", ...
    keys_to_check = ["right"] + [f"right{i}" for i in range(1, MAX_RIGHT_AXES + 1)]
    for subplot_config in valid_subplots.values():
        n_right = sum(
            1 for key in keys_to_check if key in subplot_config and subplot_config[key]
        )
        max_right_axes = max(max_right_axes, n_right)

    # Grow figure width only for extra right axes beyond the first one
    # Each extra right axis is offset by 60 points (~0.83 inches)
    extra_right_axes = max(0, max_right_axes - 1)
    fig_width += extra_right_axes * 0.83

    if fig_handle is None:
        fig.set_size_inches(fig_width, fig_height)

    if title is not None:
        fig.suptitle(f"{title}", fontsize=16)
    # Track all axes for xlim adjustment
    all_axes = []
    ax_objects = []

    # Process each subplot
    for idx, (_subplot_key, subplot_config) in enumerate(valid_subplots.items()):
        # Setup axes for this subplot
        ax_main, right_axes = _setup_subplot_axes(axes[idx], subplot_config)
        all_axes.append(ax_main)
        ax_objects.append(ax_main)
        for rax, _, _, _ in right_axes:
            all_axes.append(rax)

        # Get x-axis data
        x_data, x_label = _get_xaxis_data(df, subplot_config)

        # Plot on left axis
        left_config = subplot_config.get("left", [])
        if left_config:
            left_lines, left_labels = _draw_series(ax_main, x_data, left_config, df2)

            # Set left axis properties
            if left_lines:
                ylabel = subplot_config.get(
                    "left_ylabel", left_labels[0] if left_labels else ""
                )
                ax_main.set_ylabel(ylabel)
                if len(left_lines) == 1:
                    ax_main.yaxis.label.set_color(left_lines[0].get_color())
                    ax_main.tick_params(axis="y", colors=left_lines[0].get_color())

        # Plot on right axes
        for twin_ax, config_key, series_idx, series in right_axes:
            lines, labels = _draw_series(twin_ax, x_data, [series], df2)
            if not lines:
                continue

            # Only set axis properties for the first series in a group
            if series_idx == 0:
                line = lines[0]
                label = labels[0]

                ylabel_key = f"{config_key}_ylabel"
                ylabel = subplot_config.get(ylabel_key, label)
                twin_ax.set_ylabel(ylabel)
                twin_ax.yaxis.label.set_color(line.get_color())
                twin_ax.tick_params(axis="y", colors=line.get_color())
                twin_ax.spines["right"].set_color(line.get_color())

        # Set x-label (usually only on bottom plot)
        if idx == n_subplots - 1:
            ax_main.set_xlabel(x_label)

        # Apply scale and any special axis properties
        if "yscale" in subplot_config:
            ax_main.set_yscale(subplot_config["yscale"])
        if "xscale" in subplot_config:
            ax_main.set_xscale(subplot_config["xscale"])
        if "xlim" in subplot_config:
            ax_main.set_xlim(subplot_config["xlim"])
        if "ylim" in subplot_config:
            ax_main.set_ylim(subplot_config["ylim"])
        if "broken_axis" in subplot_config:
            b_val = subplot_config["broken_axis"]
            if isinstance(b_val, (tuple, list)):
                broken_axis(ax_main, *b_val)
            elif isinstance(b_val, str):
                _apply_matplotlib_options(ax_main, f"broken_axis({b_val})" if "(" not in b_val else b_val)
        elif "broken_y" in subplot_config:
            b_val = subplot_config["broken_y"]
            if isinstance(b_val, (tuple, list)):
                broken_axis(ax_main, *b_val)
            elif isinstance(b_val, str):
                _apply_matplotlib_options(ax_main, f"broken_axis({b_val})" if "(" not in b_val else b_val)
        elif "exclude_y" in subplot_config:
            ex = subplot_config["exclude_y"]
            if isinstance(ex, (tuple, list)) and len(ex) >= 2:
                exclude_y(ax_main, ex[0], ex[1])
            elif isinstance(ex, str):
                _apply_matplotlib_options(ax_main, f"exclude_y({ex})" if "(" not in ex else ex)
        if "grid" in subplot_config:
            grid_config = subplot_config["grid"]
            if isinstance(grid_config, dict):
                ax_main.grid(**grid_config)
            else:
                ax_main.grid(grid_config)

        # Handle show_grid_options
        if "show_grid_options" in subplot_config:
            opts = subplot_config["show_grid_options"]
            if isinstance(opts, dict):
                g_kwargs = opts.copy()
                grid_data = g_kwargs.pop("grid", df.z if "z" in df.columns else None)
                if grid_data is not None:
                    show_grid(ax_main, grid_data, **g_kwargs)

        # Apply properties to right axes if specified (e.g., "right_yscale", "right2_ylim")
        seen_right_axes = set()
        for twin_ax, key, _, _ in right_axes:
            if twin_ax not in seen_right_axes:
                for prop in ["yscale", "xscale", "xlim", "ylim", "grid"]:
                    key_prop = f"{key}_{prop}"
                    if key_prop in subplot_config:
                        val = subplot_config[key_prop]
                        if prop == "grid":
                            if isinstance(val, dict):
                                twin_ax.grid(**val)
                            else:
                                twin_ax.grid(val)
                        else:
                            getattr(twin_ax, f"set_{prop}")(val)
                seen_right_axes.add(twin_ax)

        # Handle legend display
        _add_unified_legend(ax_main, right_axes, subplot_config)

        # Apply arbitrary matplotlib options
        _apply_all_options(ax_main, right_axes, subplot_config)

    # Adjust x-axis length for all plots that don't have an explicit xlim or have None boundary
    for idx, (_subplot_key, subplot_config) in enumerate(valid_subplots.items()):
        ax_main = ax_objects[idx]
        cfg_xlim = subplot_config.get("xlim")
        if cfg_xlim is None:
            if ax_main.get_xscale() == "log":
                ax_main.set_xlim(1e-4, display_length)
            else:
                ax_main.set_xlim(0, display_length)
        elif isinstance(cfg_xlim, (tuple, list)) and len(cfg_xlim) == 2:
            x_min, x_max = cfg_xlim
            if x_min is None:
                x_min = 1e-4 if ax_main.get_xscale() == "log" else 0.0
            if x_max is None:
                x_max = display_length
            ax_main.set_xlim(x_min, x_max)

    # Determine if constrained layout is active
    is_constrained = False
    if hasattr(fig, "get_layout_engine"):
        is_constrained = fig.get_layout_engine() is not None
    elif hasattr(fig, "get_constrained_layout"):
        is_constrained = fig.get_constrained_layout()

    if not is_constrained:
        fig.tight_layout()
    _finalize_broken_axes(fig)
    if outfile:
        # Save current size to restore it later (preserves GUI window state)
        original_size = fig.get_size_inches()

        # Set figure size strictly for PDF output to ensure independence from GUI/handle state
        fig.set_size_inches(fig_width, fig_height)
        if not is_constrained:
            fig.tight_layout()
        _finalize_broken_axes(fig)
        fig.savefig(outfile, bbox_inches="tight")

        # Restore original size if the figure is meant to stay open or be shown
        if show or keep_open:
            fig.set_size_inches(*original_size)
            if not is_constrained:
                fig.tight_layout()
            _finalize_broken_axes(fig)

    if show:
        _finalize_broken_axes(fig)
        plt.show()
    elif not keep_open:
        plt.close(fig)

    return fig, ax_objects


def _load_measured_data(measured_data_path):
    """Load measured data from a CSV file.

    Args:
    ----
    measured_data_path: Path to the CSV file.

    Returns
    -------
    pd.DataFrame or None: Loaded data or None if path not provided/invalid.

    """
    if not measured_data_path:
        return None

    mpath = pl.Path(measured_data_path)
    if mpath.exists():
        return pd.read_csv(mpath)

    warnings.warn(f"Measured data file not found: {measured_data_path}", stacklevel=2)
    return None


def _setup_subplot_axes(ax_main, subplot_config):
    """Configure twin axes for a subplot based on configuration.

    Series under the same key share a twin axis.

    Args:
    ----
    ax_main: The primary matplotlib axis.
    subplot_config: Configuration dictionary for this subplot.

    Returns
    -------
    tuple: (ax_main, right_axes_list) where right_axes_list is [(ax, config_key, series_idx, series), ...]

    """
    right_axes = []
    current_axis_idx = 0

    _apply_linestyle_prop_cycle(ax_main)

    # Potential keys: "right", "right1", "right2", ...
    keys_to_check = ["right"] + [f"right{i}" for i in range(1, MAX_RIGHT_AXES + 1)]

    for key in keys_to_check:
        if key in subplot_config and subplot_config[key] is not None:
            series_list = subplot_config[key]
            if not series_list:
                continue

            # Create ONE twin axis for this key
            twin_ax = ax_main.twinx()
            _apply_linestyle_prop_cycle(twin_ax)
            # Position the spine outward based on the axis index (60 points ~ 0.83 inches)
            # The first axis (idx 0) is at the default position ("outward", 0)
            twin_ax.spines.right.set_position(("outward", 60 * current_axis_idx))

            for series_idx, series in enumerate(series_list):
                right_axes.append((twin_ax, key, series_idx, series))

            current_axis_idx += 1

    for twin_ax, _, _, _ in right_axes:
        twin_ax._is_twin_right = True
    ax_main._has_right_axes = len(right_axes) > 0

    return ax_main, right_axes


def _get_xaxis_data(df, subplot_config):
    """Get x-axis data and label from subplot configuration.

    Args:
    ----
    df: Data source.
    subplot_config: Subplot configuration.

    Returns
    -------
    tuple: (x_data, x_label)

    """
    xaxis_config = subplot_config.get("xaxis")
    if xaxis_config is None:
        if "z" in df.columns:
            return df.z, "Depth [m]"
        return df.index, "Index"

    x_data = xaxis_config[0]
    x_label = xaxis_config[1] if len(xaxis_config) > 1 else ""
    return x_data, x_label


def _draw_series(ax, x_data, series_list, df2):
    """Draw lines and measured scatter points on an axis.

    Args:
    ----
    ax: Matplotlib axis.
    x_data: default x-axis data.
    series_list: List of series configurations.
    df2: Measured data DataFrame.

    Returns
    -------
    tuple: (lines, labels)

    """
    lines = []
    labels = []
    for series in series_list:
        if len(series) < 2:
            continue

        # Determine if custom x-data is provided:
        # Standard: [y_data, label, kwargs] where series[1] is a string.
        # Custom:   [x_data, y_data, label, kwargs] where series[1] is an array/Series (not a string).
        has_custom_x = False
        if (
            len(series) >= 3
            and not isinstance(series[1], (str, bytes))
            and (hasattr(series[1], "__len__") or hasattr(series[1], "__array__"))
        ):
            has_custom_x = True

        if has_custom_x:
            series_x_data = series[0]
            y_data = series[1]
            label = series[2]
            kwargs = dict(series[3]) if len(series) > 3 else {}
        else:
            y_data = series[0]
            label = series[1]
            kwargs = dict(series[2]) if len(series) > 2 else {}
            
            # Legacy check: if y_data is actually from df2 (different length than default x_data),
            # use df2's z as the x-axis to prevent dimension mismatches.
            if df2 is not None and "z" in df2.columns and hasattr(y_data, "__len__") and len(y_data) != len(x_data) and len(y_data) == len(df2):
                series_x_data = df2.z
            else:
                series_x_data = x_data

        fill_only = kwargs.pop("fill_only", False) or kwargs.pop("fillonly", False)
        fill = kwargs.pop("fill", False) or kwargs.pop("fillonly", False) or fill_only
        fill_alpha = kwargs.pop("alpha", 0.3) if fill else None
        if fill_only:
            kwargs["lw"] = 0

        # When fill_only: hide line from legend, label the fill patch instead
        plot_label = "_nolegend_" if fill_only else label
        fill_label = label if fill_only else "_nolegend_"

        (line,) = ax.plot(series_x_data, y_data, label=plot_label, **kwargs)

        if fill:
            fill_kwargs = {
                "alpha": fill_alpha,
                "color": line.get_color(),
                "label": fill_label,
            }
            if "zorder" in kwargs:
                fill_kwargs["zorder"] = kwargs["zorder"]
            ax.fill_between(
                series_x_data, y_data,
                **fill_kwargs,
            )
        lines.append(line)
        labels.append(label)

    return lines, labels


def _add_unified_legend(ax_main, right_axes, subplot_config):
    """Collect all labels from axes and add a unified legend.

    Args:
    ----
    ax_main: Primary axis.
    right_axes: List of twin axes.
    subplot_config: Subplot configuration.

    """
    if not subplot_config.get("legend", True):
        return

    raw_lines = []
    raw_labels = []

    # Main axis
    l_lines, l_labels = ax_main.get_legend_handles_labels()
    raw_lines.extend(l_lines)
    raw_labels.extend(l_labels)

    # Right axes - only collect from each unique twin axis once
    seen_axes = {ax_main}
    for twin_ax, _, _, _ in right_axes:
        if twin_ax not in seen_axes:
            r_lines, r_labels = twin_ax.get_legend_handles_labels()
            raw_lines.extend(r_lines)
            raw_labels.extend(r_labels)
            seen_axes.add(twin_ax)

    # Deduplicate by label while preserving order
    final_lines = []
    final_labels = []
    seen_labels = set()
    for line, label in zip(raw_lines, raw_labels, strict=False):
        if label not in seen_labels:
            final_lines.append(line)
            final_labels.append(label)
            seen_labels.add(label)

    if final_lines:
        default_fontsize = plt.rcParams.get("legend.fontsize", 10)
        fontsize = (
            "small" if isinstance(default_fontsize, str) else default_fontsize * 0.8
        )
        target_ax = right_axes[-1][0] if right_axes else ax_main

        leg = target_ax.legend(
            final_lines,
            final_labels,
            loc="upper left",
            frameon=True,
            framealpha=0.7,
            facecolor="white",
            edgecolor="none",
            prop={"size": fontsize},
        )
        leg.set_zorder(100)


def _apply_all_options(ax_main, right_axes, subplot_config):
    """Apply matplotlib options to all axes in a subplot.

    Args:
    ----
    ax_main: Primary axis.
    right_axes: List of twin axes.
    subplot_config: Subplot configuration.

    """
    # Left axis
    if "options-left" in subplot_config:
        _apply_matplotlib_options(ax_main, subplot_config["options-left"])
    elif "options" in subplot_config:
        _apply_matplotlib_options(ax_main, subplot_config["options"])

    # Right axes
    right_axis_map = {}
    current_idx = 0
    keys_to_check = ["right"] + [f"right{i}" for i in range(1, MAX_RIGHT_AXES + 1)]

    # Map each active key to the twin axis it was assigned (0, 1, 2...)
    for key in keys_to_check:
        if key in subplot_config and subplot_config[key]:
            right_axis_map[key] = current_idx
            current_idx += 1

    # Get distinct twin axes from the right_axes list (which is [(ax, key, s_idx, s), ...])
    # The axes were created in order of 'keys_to_check' in _setup_subplot_axes.
    unique_twin_axes = []
    seen_axes = set()
    for ax, _key, _s_idx, _s in right_axes:
        if ax not in seen_axes:
            unique_twin_axes.append(ax)
            seen_axes.add(ax)

    # Apply options to the correct twin axis
    for key, axis_idx in right_axis_map.items():
        opt_key = f"options-{key}"
        if opt_key in subplot_config and axis_idx < len(unique_twin_axes):
            _apply_matplotlib_options(
                unique_twin_axes[axis_idx], subplot_config[opt_key]
            )


ATOMIC_WEIGHTS = {
    "H": 1.008,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "Na": 22.990,
    "Mg": 24.305,
    "Al": 26.982,
    "Si": 28.085,
    "P": 30.974,
    "S": 32.06,
    "Cl": 35.45,
    "K": 39.098,
    "Ca": 40.078,
    "Mn": 54.938,
    "Fe": 55.845,
    "Cu": 63.546,
    "Zn": 65.38,
    "Ba": 137.327,
    "CaCO3": 100.086,
}

DEFAULT_GEOCHEM_COLORS = {
    "SO4": "cornflowerblue",
    "H2S_tot": "slateblue",
    "HS": "slateblue",
    "H2S": "slateblue",
    "O2": "#AA4499",
    "Fe3": "saddlebrown",
    "FeOOH": "saddlebrown",
    "FeS": "#ee3377",
    "FeS2": "darkorange",
    "Fe2S": "darkorange",
    "Fe2_total": "indianred",
    "Fe2_liq": "#cc3311",
    "Fe2_sorbed": "indianred",
    "POC": "forestgreen",
    "POC_fast": "goldenrod",
    "POC_slow": "black",
    "CH4": "teal",
    "CaCO3": "cadetblue",
    "Calcite": "cadetblue",
    "Hplus": "crimson",
    "pH": "crimson",
    "D_bio": "#bbbbbb",
    "D_irr": "gold",
    "phi": "darkcyan",
}


def _resolve_species_column(df, name):
    """Find the concentration column in df corresponding to species name (e.g. c_SO4, composite CaCO3/POC, etc.)."""
    if name == "CaCO3" and f"c_{name}" not in df.columns and name not in df.columns:
        if "c_Calcite" in df.columns and "c_Aragonite" in df.columns:
            return df["c_Calcite"] + df["c_Aragonite"]
        if "Calcite" in df.columns and "Aragonite" in df.columns:
            return df["Calcite"] + df["Aragonite"]
    if name == "POC" and f"c_{name}" not in df.columns and name not in df.columns:
        if "c_POC_fast" in df.columns and "c_POC_slow" in df.columns:
            return df["c_POC_fast"] + df["c_POC_slow"]
        if "POC_fast" in df.columns and "POC_slow" in df.columns:
            return df["POC_fast"] + df["POC_slow"]
    if f"c_{name}" in df.columns:
        return df[f"c_{name}"]
    if name in df.columns:
        return df[name]
    for c in df.columns:
        if c.lower() == f"c_{name}".lower() or c.lower() == name.lower():
            return df[c]
    raise KeyError(
        f"Species '{name}' not found in simulation dataframe. Available columns: {list(df.columns)}"
    )


def _resolve_rate_column(df, name):
    """Find a reaction rate column in ``df`` (summing ``CaCO3``/``POC`` pools, scaling ``D_bio`` by ``1e6``)."""
    if name == "CaCO3":
        if "f_Calcite" in df.columns and "f_Aragonite" in df.columns:
            return df["f_Calcite"] + df["f_Aragonite"]
        if "f_CaCO3" in df.columns:
            return df["f_CaCO3"]
    if name == "POC":
        if "f_POC_slow" in df.columns and "f_POC_fast" in df.columns:
            return df["f_POC_slow"] + df["f_POC_fast"]
        if "f_POC" in df.columns:
            return df["f_POC"]
    if f"f_{name}" in df.columns:
        return df[f"f_{name}"]
    if name in df.columns:
        if name == "D_bio":
            return df["D_bio"] * 1e6
        return df[name]
    for c in df.columns:
        if c.lower() == f"f_{name}".lower():
            return df[c]
    raise KeyError(
        f"Reaction rate species '{name}' not found in simulation dataframe. Available columns: {list(df.columns)}"
    )


def _unpack_species_entry(entry):
    """Unpack species entry which may be a string, (name, dict), or {'species': name, ...}."""
    if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], dict):
        return entry[0], dict(entry[1])
    elif isinstance(entry, dict):
        sp_name = entry.get("name") or entry.get("species")
        inline_st = {k: v for k, v in entry.items() if k not in ("name", "species")}
        return sp_name, inline_st
    return entry, {}


def _extract_base_entity(name):
    """Extract the canonical chemical entity/species from a variable name.

    Examples
    --------
        'd34S_SO4' -> 'SO4'
        'd18O_SO4' -> 'SO4'
        'd_SO4'    -> 'SO4'
        'f_SO4'    -> 'SO4'
        'c_SO4'    -> 'SO4'
        'SO4'      -> 'SO4'
        'D_bio'    -> 'D_bio'
        'POC'      -> 'POC'

    """
    if not isinstance(name, str):
        return str(name)

    if name.lower() in ("d_bio", "d_irr", "phi", "porosity", "w", "temp", "temperature"):
        return name

    # 1. Strip rate or concentration prefix (f_SO4 -> SO4, c_SO4 -> SO4)
    if (name.startswith("f_") or name.startswith("c_")) and len(name) > 2:
        return _extract_base_entity(name[2:])

    # 2. Strip delta isotope prefix (d34S_SO4 -> SO4, d_SO4 -> SO4, d18O_SO4 -> SO4)
    m_iso = re.match(r"^d[0-9]*[A-Za-z]*_(.+)$", name)
    if m_iso:
        return m_iso.group(1)

    # 3. Strip isotope companion suffix (SO4_S32 -> SO4, SO4_iso -> SO4)
    m_suf = re.match(r"^(.+)_(?:S32|32|iso|S34|34|12|13|16|18)$", name)
    if m_suf:
        return m_suf.group(1)

    return name


def _collect_all_layout_species(module):
    """Collect all species entries across plot_panels or module attributes."""
    collected = []

    def _add_entries(entries):
        for entry in entries:
            sp, _ = _unpack_species_entry(entry)
            if sp and sp not in collected:
                collected.append(sp)

    def _inspect_spec(spec):
        if not spec:
            return
        if isinstance(spec, (list, tuple)):
            for item in spec:
                _inspect_spec(item)
            return
        if isinstance(spec, dict):
            _add_entries(spec.get("species", []))

    if hasattr(module, "plot_panels") and module.plot_panels:
        for panel in module.plot_panels:
            _inspect_spec(panel)
    else:
        for attr in ["liquid_species", "solid_species", "reaction_rates", "isotopes"]:
            if hasattr(module, attr):
                _inspect_spec(getattr(module, attr))

    if hasattr(module, "species_mapping") and isinstance(module.species_mapping, dict):
        for k in module.species_mapping:
            if k != "z" and k not in collected:
                collected.append(k)

    return collected


def _build_layout_palette(module, colormap_spec, colormap_override):
    """Collect plotted names across layout panels and assign unified entity styles.

    Establishes entity groupings so related columns (e.g. SO4, f_SO4, d34S_SO4)
    share color attributes before building panels.
    """
    # 1. Collect all data names that will be plotted by the layout file
    collected_names = _collect_all_layout_species(module)

    # 2. Group names by canonical base entity
    entity_groups = {}  # base -> list of species names
    for name in collected_names:
        base = _extract_base_entity(name)
        if base not in entity_groups:
            entity_groups[base] = []
        if name not in entity_groups[base]:
            entity_groups[base].append(name)

    # 3. Establish base color/style for each entity group by rotating through the colormap
    base_styles = {}
    color_idx = 0
    cmap_name = colormap_spec if isinstance(colormap_spec, str) and colormap_spec != "default" else "tab10"

    is_species_dict = isinstance(colormap_override, dict) and any(
        k not in ("color", "lw", "linestyle", "ls", "fill_only", "fillonly", "zorder", "alpha", "marker")
        for k in colormap_override
    )

    try:
        cmap = plt.get_cmap(cmap_name)
    except Exception:
        cmap = plt.get_cmap("tab10")

    for base, members in entity_groups.items():
        base_st = {}

        # Check colormap_override
        override_match = None
        if isinstance(colormap_override, dict):
            if is_species_dict:
                if base in colormap_override:
                    override_match = colormap_override[base]
                else:
                    for k, v in colormap_override.items():
                        if k.lower() == base.lower():
                            override_match = v
                            break
                if override_match is None:
                    for m in members:
                        if m in colormap_override:
                            override_match = colormap_override[m]
                            break
                        for k, v in colormap_override.items():
                            if k.lower() == m.lower():
                                override_match = v
                                break
                        if override_match is not None:
                            break
            else:
                override_match = colormap_override

        if override_match is not None:
            if not isinstance(override_match, dict):
                base_st["color"] = override_match
            else:
                base_st.update(override_match)

        # Check colormap_spec if dict
        if "color" not in base_st and isinstance(colormap_spec, dict):
            cmap_dict_match = None
            if base in colormap_spec:
                cmap_dict_match = colormap_spec[base]
            else:
                for k, v in colormap_spec.items():
                    if k.lower() == base.lower():
                        cmap_dict_match = v
                        break
            if cmap_dict_match is not None:
                if isinstance(cmap_dict_match, dict):
                    base_st.update(cmap_dict_match)
                else:
                    base_st["color"] = cmap_dict_match

        # Rotate through the colormap, switching linestyle on each wrap
        if "color" not in base_st:
            color, linestyle = _cycle_color_and_linestyle(cmap, color_idx)
            base_st["color"] = color
            if "linestyle" not in base_st and "ls" not in base_st:
                base_st["linestyle"] = linestyle
            color_idx += 1

        if "lw" not in base_st:
            base_st["lw"] = 2

        base_styles[base] = base_st

    # 4. Construct final styles for all plotted species
    palette = {}
    for name in collected_names:
        base = _extract_base_entity(name)
        st = dict(base_styles[base])

        # If name has its own specific override in colormap_override, apply it
        if isinstance(colormap_override, dict) and is_species_dict:
            sp_ov = colormap_override.get(name)
            if sp_ov is None:
                for k, v in colormap_override.items():
                    if k.lower() == name.lower():
                        sp_ov = v
                        break
            if sp_ov is not None:
                if isinstance(sp_ov, dict):
                    st.update(sp_ov)
                else:
                    st["color"] = sp_ov

        if "fillonly" in st:
            st["fill_only"] = st.pop("fillonly")
        if "lw" not in st:
            st["lw"] = 2

        palette[name] = st

    return palette


def _get_species_style(species_name, colormap_spec=None, colormap_override=None, color_idx_state=None, palette=None):
    """Determine line and color attributes for a species."""
    if palette:
        if species_name in palette:
            return dict(palette[species_name])
        for k, v in palette.items():
            if k.lower() == species_name.lower():
                return dict(v)
        base = _extract_base_entity(species_name)
        if base in palette:
            return dict(palette[base])
        for k, v in palette.items():
            if k.lower() == base.lower():
                return dict(v)

    base = _extract_base_entity(species_name)
    override = {}
    if isinstance(colormap_override, dict):
        if species_name in colormap_override:
            override = colormap_override[species_name]
        elif base in colormap_override:
            override = colormap_override[base]
        else:
            for k, v in colormap_override.items():
                if k.lower() in (species_name.lower(), base.lower()):
                    override = v
                    break

    if not isinstance(override, dict):
        override = {"color": override}

    style = dict(override)
    if "fillonly" in style:
        style["fill_only"] = style.pop("fillonly")

    if "color" not in style:
        if isinstance(colormap_spec, dict):
            val = colormap_spec.get(species_name) or colormap_spec.get(base)
            if val is None:
                for k, v in colormap_spec.items():
                    if k.lower() in (species_name.lower(), base.lower()):
                        val = v
                        break
            if val is not None:
                if isinstance(val, dict):
                    style.update(val)
                    if "fillonly" in style:
                        style["fill_only"] = style.pop("fillonly")
                else:
                    style["color"] = val
        if "color" not in style:
            cmap_name = colormap_spec if isinstance(colormap_spec, str) and colormap_spec != "default" else "tab10"
            try:
                cmap = plt.get_cmap(cmap_name)
                current_idx = color_idx_state[0] if color_idx_state else 0
                color, linestyle = _cycle_color_and_linestyle(cmap, current_idx)
                style["color"] = color
                if "linestyle" not in style and "ls" not in style:
                    style["linestyle"] = linestyle
                if color_idx_state:
                    color_idx_state[0] += 1
            except Exception:
                style["color"] = "black"

    if "lw" not in style:
        style["lw"] = 2
    return style


def _resolve_measured_data_style(base_style, measured_data_as=None):
    """Format style dict for measured / external comparison data overlay.

    Parameters
    ----------
    base_style : dict
        Base style of the species (color, lw, etc.).
    measured_data_as : str or dict, optional
        Style specification, e.g.:
        - 'lines' / 'solid': solid line
        - 'dotted_lines' / 'dotted': dotted line (default)
        - 'dashed_lines' / 'dashed': dashed line
        - 'dashdot_lines' / 'dashdot': dash-dotted line
        - 'stars' / '*': star markers only
        - 'points' / 'dots' / '.': point markers only
        - 'circles' / 'o': circle markers only
        - 'diamonds' / 'd' / 'D': diamond markers only
        - 'squares' / 's': square markers only
        - 'triangles' / '^': triangle markers only
        - dict: custom kwargs (e.g. {'marker': '*', 'linestyle': 'None', 'markersize': 8})

    """
    est = dict(base_style)
    est.pop("fill_only", None)
    est.pop("fill", None)
    est.pop("fillonly", None)

    if isinstance(measured_data_as, dict):
        est.update(measured_data_as)
        return est

    opt = str(measured_data_as or "dotted_lines").strip().lower()

    if opt in ("stars", "*"):
        est["linestyle"] = "None"
        est["marker"] = "*"
        est.setdefault("markersize", 8)
    elif opt in ("circles", "circle", "o"):
        est["linestyle"] = "None"
        est["marker"] = "o"
        est.setdefault("markersize", 6)
    elif opt in ("points", "point", "dots", "dot", "."):
        est["linestyle"] = "None"
        est["marker"] = "."
        est.setdefault("markersize", 6)
    elif opt in ("diamonds", "diamond", "d"):
        est["linestyle"] = "None"
        est["marker"] = "D"
        est.setdefault("markersize", 6)
    elif opt in ("squares", "square", "s"):
        est["linestyle"] = "None"
        est["marker"] = "s"
        est.setdefault("markersize", 6)
    elif opt in ("triangles", "triangle", "^"):
        est["linestyle"] = "None"
        est["marker"] = "^"
        est.setdefault("markersize", 6)
    elif opt in ("lines", "line", "solid", "-"):
        est["linestyle"] = "-"
    elif opt in ("dashed_lines", "dashed", "--"):
        est["linestyle"] = "--"
    elif opt in ("dashdot_lines", "dashdot", "-."):
        est["linestyle"] = "-."
    elif opt in ("dotted_lines", "dotted", ":"):
        est["linestyle"] = ":"
    else:
        # If user passed a custom matplotlib linestyle or marker string
        if opt in ("-", "--", "-.", ":"):
            est["linestyle"] = opt
        else:
            est["linestyle"] = "None"
            est["marker"] = opt
            est.setdefault("markersize", 7)

    return est


_ureg = None


def _get_ureg():
    global _ureg
    if _ureg is None:
        import pint
        _ureg = pint.UnitRegistry()
    return _ureg


def _clean_unit_str(unit_str):
    """Clean unit string by removing phase qualifiers (e.g. _pw, _solid, _dry) and spaces."""
    if not unit_str:
        return ""
    s = str(unit_str).strip().replace(" ", "")
    for suffix in ("_pw", "_solid", "_dry", "_porewater"):
        s = s.replace(suffix, "")
    return s


def _convert_concentration_unit(series, target_units, base_units="mmol/L"):
    """Convert concentration series from base_units (mmol/L) to target_units using pint."""
    if not target_units:
        return series
    return _convert_generic_unit(series, base_units, target_units)


def _convert_generic_unit(series, from_unit, to_unit, df=None, ext_df=None, rel_to="Fe"):
    """Convert data series from an arbitrary source unit to a target display unit.

    Supports Pint dimensional analysis as well as geochemical dry weight percent (wt%).
    """
    if from_unit is None or to_unit is None:
        return series
    from_clean = _clean_unit_str(from_unit).lower()
    to_clean = _clean_unit_str(to_unit).lower()

    if from_clean == to_clean:
        return series

    # 1. Handling dry weight percent conversions ('wt', 'wt%')
    if "wt" in to_clean or "%" in to_clean or "percent" in to_clean:
        from mantis.diff_lib import solid_conc_to_wt_percent

        rel_elem = str(rel_to).strip() if rel_to else "Fe"
        mw = ATOMIC_WEIGHTS.get(rel_elem, 55.845)
        if ext_df is not None and "phi" in ext_df.columns:
            v_phi = ext_df["phi"]
        elif df is not None and "phi" in df.columns:
            if hasattr(df["phi"], "__len__") and len(df["phi"]) != len(series):
                v_phi = float(df["phi"].iloc[0])
            else:
                v_phi = df["phi"]
        else:
            v_phi = 0.8
        rho_solid = getattr(df, "rho_solid", 2.6) if df is not None else 2.6
        if hasattr(rho_solid, "iloc"):
            rho_solid = float(rho_solid.iloc[0])
        elif not isinstance(rho_solid, (int, float)):
            rho_solid = 2.6

        # If input is in mmol/cm^3 or mol/m^3
        # solid_conc_to_wt_percent expects mmol/L_solid (= mol/m^3_solid).
        # Note: 1 mmol/cm^3 = 1000 mmol/L.
        input_series = series
        if "cm^3" in from_clean or "cm3" in from_clean:
            input_series = series * 1000.0
        return solid_conc_to_wt_percent(input_series, mw, rho_solid, v_phi)

    # 2. Handling mass-normalized dry sediment conversions ('umol/g')
    if "/g" in to_clean or "per_g" in to_clean:
        from mantis.diff_lib import solid_conc_to_umol_per_g

        rho_solid = getattr(df, "rho_solid", 2.6) if df is not None else 2.6
        if hasattr(rho_solid, "iloc"):
            rho_solid = float(rho_solid.iloc[0])
        elif not isinstance(rho_solid, (int, float)):
            rho_solid = 2.6

        input_series = series
        if "cm^3" in from_clean or "cm3" in from_clean:
            input_series = series * 1000.0
        umol_g = solid_conc_to_umol_per_g(input_series, rho_solid)
        if to_clean not in ("umol/g", "umol_per_g"):
            return _convert_concentration_unit(umol_g, to_unit, base_units="umol/g")
        return umol_g

    # 3. Standard Pint conversion
    try:
        ureg = _get_ureg()
        f_q = 1.0 * ureg(_clean_unit_str(from_unit))
        t_q = ureg(_clean_unit_str(to_unit))
        factor = float(f_q.to(t_q).magnitude)
        return series * factor
    except Exception:
        # If conversion fails or dimensions differ, return unchanged
        return series


def _convert_rate_unit(series, target_units, base_units="mol/(m^3*s)"):
    """Convert a reaction rate series from base_units (mol/(m^3*s)) to target_units using pint."""
    if not target_units:
        return series
    t_clean = str(target_units).strip().replace(" ", "")
    if t_clean in ("mol/(m^3*s)", "mol/m^3/s", "mol*m^-3*s^-1"):
        return series
    try:
        ureg = _get_ureg()
        q_base = 1.0 * ureg(base_units)
        target_q = ureg(t_clean)
        factor = float(q_base.to(target_q).magnitude)
        return series * factor
    except Exception:
        return series


def _convert_solid_to_wt(series, relative_to, df):
    """Convert solid concentration (mmol/L_solid) to wt% dry sediment."""
    from mantis.diff_lib import solid_conc_to_wt_percent

    rel_elem = str(relative_to).strip()
    if rel_elem in ATOMIC_WEIGHTS:
        mw = ATOMIC_WEIGHTS[rel_elem]
    else:
        try:
            mw = float(rel_elem)
        except ValueError:
            mw = 55.845  # default to Fe

    rho_solid = getattr(df, "rho_solid", 2.6)
    if hasattr(rho_solid, "iloc"):
        rho_solid = float(rho_solid.iloc[0])
    elif not isinstance(rho_solid, (int, float)):
        rho_solid = 2.6

    phi = df["phi"] if "phi" in df.columns else 0.8
    return solid_conc_to_wt_percent(series, mw, rho_solid, phi)


def _convert_solid_to_umol_per_g(series, df):
    """Convert solid concentration (mmol/L_solid) to umol/g dry sediment."""
    from mantis.diff_lib import solid_conc_to_umol_per_g

    rho_solid = getattr(df, "rho_solid", 2.6)
    if hasattr(rho_solid, "iloc"):
        rho_solid = float(rho_solid.iloc[0])
    elif not isinstance(rho_solid, (int, float)):
        rho_solid = 2.6

    return solid_conc_to_umol_per_g(series, rho_solid)


def _pretty_species_label(name, rel_elem=None):
    """Format chemical species nicely with subscripts/superscripts."""
    label_map = {
        "SO4": r"SO$_{4}$",
        "O2": r"O$_{2}$",
        "H2S_tot": "TS$^{2-}$",
        "HS": "HS$^{-}$",
        "H2S": r"H$_{2}$S",
        "Fe3": r"Fe$^{3+}$",
        "FeOOH": "FeOOH",
        "FeS": "FeS",
        "FeS2": r"FeS$_{2}$",
        "Fe2S": r"FeS$_{2}$",
        "Fe2_liq": r"Fe$^{2+}_{liq}$",
        "Fe2_total": r"Fe$^{2+}_{tot}$",
        "Fe2_dis": r"Fe$^{2+}_{dis}$",
        "Fe2_sorbed": r"Fe$^{2+}_{sorb}$",
        "d56Fe_Fe2_total": r"$\delta^{56}$Fe (Fe$^{2+}_{tot}$)",
        "d56Fe_Fe2_liq": r"$\delta^{56}$Fe (Fe$^{2+}_{liq}$)",
        "d56Fe_Fe2_sorbed": r"$\delta^{56}$Fe (Fe$^{2+}_{sorb}$)",
        "POC": "POC",
        "POC_fast": "POC$_{fast}$",
        "POC_slow": "POC$_{slow}$",
        "D_bio": r"1e6 $\times$ D$_{bio}$ [$m^{2}/s$]",
        "CH4": r"CH$_{4}$",
        "Ca2": r"Ca$^{2+}$",
        "TPO4": r"PO$_{4}^{3-}$",
        "TNH4": r"NH$_{4}^{+}$",
        "CaCO3": r"CaCO$_{3}$",
        "Omega_calcite": r"$\Omega_{calcite}$",
        "Omega_aragonite": r"$\Omega_{aragonite}$",
    }
    base = label_map.get(name, name)
    if rel_elem:
        return f"{base} [wt% {rel_elem}]"
    return base


def _apply_lim_and_scale(config, lim, scale, axis_prefix="left"):
    """Apply scale and limits (including broken axis) to subplot config."""
    if scale:
        s_low = str(scale).lower()
        if "log" in s_low and "sym" not in s_low:
            scale_val = "log"
        elif "sym" in s_low:
            scale_val = "symlog"
        else:
            scale_val = "linear"

        if axis_prefix == "left":
            config["yscale"] = scale_val
        else:
            config[f"{axis_prefix}_yscale"] = scale_val

    if lim is not None and isinstance(lim, (list, tuple)):
        if len(lim) == 2:
            if axis_prefix == "left":
                config["ylim"] = tuple(lim)
            else:
                config[f"{axis_prefix}_ylim"] = tuple(lim)
        elif len(lim) == 4:
            # Broken axis syntax (-45, -37, 20, 30)
            opt_key = f"options-{axis_prefix}"
            cmd = f"broken_axis({lim[0]}, {lim[1]}, {lim[2]}, {lim[3]})"
            if opt_key in config:
                if isinstance(config[opt_key], list):
                    config[opt_key].append(cmd)
                else:
                    config[opt_key] = [config[opt_key], cmd]
            else:
                config[opt_key] = [cmd]


def _infer_spec_kind(spec):
    """Infer the kind of spec dictionary ('liquid', 'solid', 'reaction_rates', 'isotopes')."""
    if not isinstance(spec, dict):
        return "liquid"
    if "_kind" in spec:
        return spec["_kind"]
    if "relative_to" in spec:
        return "solid"
    species = spec.get("species", [])
    if isinstance(species, (str, bytes)):
        species = [species]
    if species:
        first_sp = species[0]
        sp_name, _ = _unpack_species_entry(first_sp)
        if isinstance(sp_name, str) and (
            re.match(r"^d[0-9]*[A-Za-z]*_", sp_name) or sp_name.startswith("d_")
        ):
            return "isotopes"
    if "units" in spec:
        u = str(spec["units"]).lower()
        if "wt" in u:
            return "solid"
    # Check if any species is a known rate-only name (like POC, D_bio)
    for sp_entry in species:
        sp_name, _ = _unpack_species_entry(sp_entry)
        if sp_name in ("POC", "D_bio"):
            return "reaction_rates"
    return "liquid"


def _compile_single_spec(
    spec,
    df,
    target_subplot,
    pos_axis_key,
    colormap_spec,
    colormap_override,
    color_idx_state,
    palette,
    mapped_external_series,
    measured_data_as=None,
):
    """Compile a single spec dictionary into ``target_subplot`` at ``pos_axis_key``.

    Handles liquid, solid, reaction_rate, or isotope specs at ``'left'``,
    ``'right1'``, ``'right2'``, etc.
    """
    kind = _infer_spec_kind(spec)
    species_list = spec.get("species", [])
    if isinstance(species_list, (str, bytes)):
        species_list = [species_list]
    scale = spec.get("scale")
    lim = spec.get("lim")
    broken = spec.get("broken_axis") or spec.get("broken_y")
    units = spec.get("units")
    spec_measured_data_as = spec.get("measured_data_as", measured_data_as)
    rel_to = spec.get("relative_to")
    if isinstance(units, (list, tuple)):
        units = units[0]

    series_data = []

    def _append_external(target_series, sp_key, base_st):
        if sp_key not in mapped_external_series:
            return
        ext_info = mapped_external_series[sp_key]
        if isinstance(ext_info, dict):
            ez = ext_info["z"]
            ey = ext_info["data"]
            elbl = ext_info["label"]
            t_unit = ext_info.get("target_unit")
            s_unit = ext_info.get("source_unit")
            # If target_unit was not explicitly set in species_mapping,
            # convert to the spec's units if applicable
            if t_unit is None and s_unit is not None and units:
                ey = _convert_generic_unit(
                    ey, s_unit, units, df=df, ext_df=None, rel_to=rel_to or "Fe"
                )
        else:
            ez, ey, elbl = ext_info
        est = _resolve_measured_data_style(base_st, spec_measured_data_as)
        target_series.append([ez, ey, elbl, est])

    def _isotope_ylabel(prefix):
        if "34S" in prefix:
            return r"$\delta^{34}$ [mUr VCDT]"
        if "18O" in prefix:
            return r"$\delta^{18}$O [mUr VSMOW]"
        if "13C" in prefix:
            return r"$\delta^{13}$C [mUr VPDB]"
        if "56Fe" in prefix:
            return r"$\delta^{56}$Fe [mUr IRMM-014]"
        return rf"$\delta$ [{prefix}]"

    if kind == "reaction_rates":
        for sp_entry in species_list:
            sp, inline_st = _unpack_species_entry(sp_entry)
            raw_col = _resolve_rate_column(df, sp)
            col_data = _convert_rate_unit(raw_col, units) if units else raw_col
            st = _get_species_style(sp, colormap_spec, colormap_override, color_idx_state, palette=palette)
            st.update(inline_st)
            if "fillonly" in st:
                st["fill_only"] = st.pop("fillonly")
            lbl = _pretty_species_label(sp)
            series_data.append([col_data, lbl, st])

        target_subplot[pos_axis_key] = series_data
        default_ylabel = spec.get(
            "ylabel",
            f"Reaction rate [{units}]" if units else r"reaction rate [mol m$^{-3}s^{-1}$]"
        )
        target_subplot[f"{pos_axis_key}_ylabel"] = default_ylabel
        _apply_lim_and_scale(target_subplot, lim, scale or "symlog", pos_axis_key)
        if broken:
            _apply_lim_and_scale(target_subplot, broken, None, pos_axis_key)
        if pos_axis_key == "left" and "options-left" not in target_subplot and str(scale or "symlog").lower() == "symlog":
            target_subplot["options-left"] = "set_yscale('symlog', linthresh=1e-9, linscale=0.5, base=10)"

    elif kind == "isotopes":
        groups = {}
        for sp_entry in species_list:
            sp, inline_st = _unpack_species_entry(sp_entry)
            m = re.match(r"^(d[0-9]+[A-Za-z]+|d_[A-Za-z]+|d)(.*)$", sp)
            prefix = m.group(1) if m else "d"
            suffix = m.group(2) if m else ""
            base = suffix.lstrip("_")

            if prefix not in groups:
                groups[prefix] = []

            col = None
            candidates = [
                sp,
                f"d_{sp}",
                f"d_{base}" if base else None,
                f"d34S_{base}" if base else None,
                f"d18O_{base}" if base else None,
                f"d13C_{base}" if base else None,
            ]
            for cand in candidates:
                if cand and cand in df.columns:
                    col = cand
                    break
            if col is None:
                for cand in candidates:
                    if not cand:
                        continue
                    matches = [c for c in df.columns if c.lower() == cand.lower()]
                    if matches:
                        col = matches[0]
                        break
            if col is None:
                raise KeyError(f"Isotope species '{sp}' not found in simulation dataframe columns: {list(df.columns)}")
            groups[prefix].append((col, sp, inline_st))

        prefix_list = list(groups.keys())
        p0 = prefix_list[0] if prefix_list else "d"

        # First isotope group placed at pos_axis_key
        p0_series = []
        for col, sp, inline_st in groups.get(p0, []):
            st = _get_species_style(sp, colormap_spec, colormap_override, color_idx_state, palette=palette)
            st.update(inline_st)
            if "fillonly" in st:
                st["fill_only"] = st.pop("fillonly")
            lbl = _pretty_species_label(sp)
            p0_series.append([df[col], lbl, st])
            _append_external(p0_series, sp, st)

        target_subplot[pos_axis_key] = p0_series
        target_subplot[f"{pos_axis_key}_ylabel"] = spec.get("ylabel", _isotope_ylabel(p0))

        _apply_lim_and_scale(target_subplot, lim, scale or "linear", pos_axis_key)
        if broken:
            _apply_lim_and_scale(target_subplot, broken, None, pos_axis_key)

        # If there are additional isotope prefixes and pos_axis_key was 'left',
        # place second group on right1 axis automatically
        if len(prefix_list) > 1 and pos_axis_key == "left":
            p1 = prefix_list[1]
            p1_series = []
            for col, sp, inline_st in groups[p1]:
                st = _get_species_style(sp, colormap_spec, colormap_override, color_idx_state, palette=palette)
                st.update(inline_st)
                if "fillonly" in st:
                    st["fill_only"] = st.pop("fillonly")
                lbl = _pretty_species_label(sp)
                p1_series.append([df[col], lbl, st])
                _append_external(p1_series, sp, st)
            target_subplot["right1"] = p1_series
            target_subplot["right1_ylabel"] = _isotope_ylabel(p1)

    elif kind == "solid":
        for sp_entry in species_list:
            sp, inline_st = _unpack_species_entry(sp_entry)
            raw_col = _resolve_species_column(df, sp)
            u_str = str(units).lower() if units else ""
            if units and ("wt" in u_str or "percent" in u_str):
                converted_col = _convert_solid_to_wt(raw_col, rel_to or "Fe", df)
            elif units and ("/g" in u_str or "per_g" in u_str):
                converted_col = _convert_solid_to_umol_per_g(raw_col, df)
                if u_str not in ("umol/g", "umol/g_dry", "umol_per_g"):
                    converted_col = _convert_concentration_unit(converted_col, units, base_units="umol/g")
            elif units:
                converted_col = _convert_concentration_unit(raw_col, units, base_units="mmol/L")
            else:
                converted_col = raw_col
            st = _get_species_style(sp, colormap_spec, colormap_override, color_idx_state, palette=palette)
            st.update(inline_st)
            if "fillonly" in st:
                st["fill_only"] = st.pop("fillonly")
            lbl = _pretty_species_label(sp, rel_elem=rel_to if units and "wt" in str(units).lower() else None)
            series_data.append([converted_col, lbl, st])
            _append_external(series_data, sp, st)

        target_subplot[pos_axis_key] = series_data
        if rel_to:
            target_subplot[f"{pos_axis_key}_ylabel"] = f"[{units} {rel_to}]"
        elif units:
            target_subplot[f"{pos_axis_key}_ylabel"] = f"[{units}]"
        else:
            target_subplot[f"{pos_axis_key}_ylabel"] = ""

        _apply_lim_and_scale(target_subplot, lim, scale or "linear", pos_axis_key)
        if broken:
            _apply_lim_and_scale(target_subplot, broken, None, pos_axis_key)

    else:
        # liquid
        for sp_entry in species_list:
            sp, inline_st = _unpack_species_entry(sp_entry)
            raw_col = _resolve_species_column(df, sp)
            col_data = _convert_concentration_unit(raw_col, units, base_units="mmol/L") if units else raw_col
            st = _get_species_style(sp, colormap_spec, colormap_override, color_idx_state, palette=palette)
            st.update(inline_st)
            if "fillonly" in st:
                st["fill_only"] = st.pop("fillonly")
            lbl = _pretty_species_label(sp)
            series_data.append([col_data, lbl, st])
            _append_external(series_data, sp, st)

        target_subplot[pos_axis_key] = series_data
        units = units or "mmol/l"
        target_subplot[f"{pos_axis_key}_ylabel"] = (
            f"Concentration [{units}]" if ("mmol" in str(units).lower() or "umol" in str(units).lower() or "mol" in str(units).lower() or "m" in str(units).lower()) else f"[{units}]"
        )
        _apply_lim_and_scale(target_subplot, lim, scale or "log", pos_axis_key)
        if broken:
            _apply_lim_and_scale(target_subplot, broken, None, pos_axis_key)


def _compile_panel(
    panel_specs,
    df,
    fig_width,
    xaxis,
    depth_scale,
    depth_lim,
    colormap_spec,
    colormap_override,
    color_idx_state,
    palette,
    mapped_external_series,
    default_spec_kind=None,
    measured_data_as=None,
):
    """Compile a list of specs (or single spec) forming one subplot panel."""
    if not isinstance(panel_specs, (list, tuple)):
        panel_specs = [panel_specs]

    # Flatten any nested lists/tuples
    flat_specs = []
    for s in panel_specs:
        if isinstance(s, (list, tuple)):
            for item in s:
                if isinstance(item, dict) and default_spec_kind and "_kind" not in item:
                    item_copy = dict(item)
                    item_copy["_kind"] = default_spec_kind
                    flat_specs.append(item_copy)
                else:
                    flat_specs.append(item)
        else:
            flat_specs.append(s)

    subplot_dict = {
        "fig_width": fig_width,
        "xaxis": xaxis,
        "xscale": depth_scale,
        "xlim": depth_lim,
    }

    right_count = 0
    for idx, spec in enumerate(flat_specs):
        if not isinstance(spec, dict):
            continue
        # Positional default: first plot object in a panel defaults to 'left',
        # subsequent plot objects in the panel default to 'right'.
        default_pos = "left" if idx == 0 else "right"
        pos = spec.get("position", default_pos)
        pos = str(pos).strip().lower()

        if pos == "left":
            pos_key = "left"
        elif pos.startswith("right"):
            if pos == "right":
                right_count += 1
                pos_key = f"right{right_count}"
            else:
                pos_key = pos
                # track max right index
                m_r = re.match(r"^right([0-9]+)$", pos)
                if m_r:
                    right_count = max(right_count, int(m_r.group(1)))
        else:
            # Fallback
            pos_key = "left"

        _compile_single_spec(
            spec,
            df,
            subplot_dict,
            pos_key,
            colormap_spec,
            colormap_override,
            color_idx_state,
            palette,
            mapped_external_series,
            measured_data_as=measured_data_as,
        )

    return subplot_dict


def compile_declarative_layout(module, df, layout_path, measured_data_path=None):
    """Compile a declarative layout module into a plot_description dictionary.

    Supports flexible ``'plot_panels'`` lists as well as top-level declarations
    (``'liquid_species'``, ``'solid_species'``, etc.).
    """
    # 1. Global settings
    # Support z_scale, depth_scale, or zscale
    depth_scale = getattr(
        module,
        "z_scale",
        getattr(module, "depth_scale", getattr(module, "zscale", "log")),
    )
    depth_scale = "linear" if str(depth_scale).lower() in ("lin", "linear") else "log"

    # Support z_lim, depth_lim, or zlim
    depth_lim = getattr(
        module,
        "z_lim",
        getattr(module, "depth_lim", getattr(module, "zlim", None)),
    )
    if depth_lim is None and depth_scale == "log":
        depth_lim = (1e-4, None)
    elif depth_lim is not None and isinstance(depth_lim, (list, tuple)) and len(depth_lim) == 2:
        depth_lim = tuple(depth_lim)

    fig_width = getattr(module, "fig_width", getattr(module, "plot_width", 8))
    fig_height = getattr(module, "fig_height", getattr(module, "plot_height", None))
    xaxis = [df.z, "Depth [m]"]

    colormap_spec = getattr(module, "colormap", "default")
    colormap_override = getattr(module, "colormap_override", {})
    palette = _build_layout_palette(module, colormap_spec, colormap_override)
    color_idx_state = [0]

    # 2. Comparison data & species mapping
    comp_file = getattr(module, "comparison_data", None) or measured_data_path
    mapped_external_series = {}

    if comp_file:
        layout_dir = pl.Path(layout_path).resolve().parent
        comp_path = layout_dir / comp_file
        if not comp_path.exists():
            comp_path = pl.Path(comp_file)
        if not comp_path.exists():
            raise FileNotFoundError(f"Comparison data file not found: '{comp_file}' (searched in '{layout_dir}')")

        ext_df = pd.read_csv(comp_path)
        mapping = getattr(module, "species_mapping", {})
        if not mapping or not isinstance(mapping, dict):
            raise ValueError("When 'comparison_data' is provided, 'species_mapping' must be defined as a dict.")

        # z mapping
        if "z" not in mapping:
            for col in ["depth_cm", "depth", "z", "Depth_cm", "Depth"]:
                if col in ext_df.columns:
                    factor = 1 / 100 if "cm" in col.lower() else 1.0
                    mapping["z"] = [col, factor]
                    break
        if "z" not in mapping:
            raise KeyError(f"'species_mapping' must contain a mapping for 'z'. Comparison columns: {list(ext_df.columns)}")

        z_spec = mapping["z"]
        z_col = z_spec[0]
        if z_col not in ext_df.columns:
            raise KeyError(f"External depth column '{z_col}' not found in comparison data '{comp_file}'.")

        if len(z_spec) >= 3 and isinstance(z_spec[1], str) and isinstance(z_spec[2], str):
            # ["col", "from_unit", "to_unit"]
            from_u, to_u = z_spec[1], z_spec[2]
            ext_z = _convert_generic_unit(ext_df[z_col], from_u, to_u, df=df, ext_df=ext_df)
        elif len(z_spec) > 1:
            z_conv = z_spec[1]
            if callable(z_conv):
                ext_z = z_conv(ext_df[z_col])
            elif isinstance(z_conv, str):
                ext_z = _convert_generic_unit(ext_df[z_col], z_conv, "m", df=df, ext_df=ext_df)
            else:
                ext_z = ext_df[z_col] * float(z_conv)
        else:
            ext_z = ext_df[z_col]

        # Process mapped species
        for sp_key, spec_val in mapping.items():
            if sp_key == "z":
                continue
            ext_col = spec_val[0]

            # Validation: key and value must exist in respective dataframes
            try:
                _resolve_species_column(df, sp_key)
            except KeyError:
                if f"f_{sp_key}" not in df.columns and f"c_{sp_key}" not in df.columns and sp_key not in df.columns:
                    raise KeyError(f"Species mapping key '{sp_key}' does not exist in mantis dataframe.") from None
            if ext_col not in ext_df.columns:
                raise KeyError(
                    f"Mapped external column '{ext_col}' does not exist in comparison data '{comp_file}'. "
                    f"Available columns: {list(ext_df.columns)}"
                )

            raw_val = ext_df[ext_col]
            target_unit = None
            source_unit = None

            if len(spec_val) >= 3 and isinstance(spec_val[1], str) and isinstance(spec_val[2], str):
                # 3-element format: [ext_col, source_unit, target_display_unit]
                source_unit = spec_val[1]
                target_unit = spec_val[2]
                converted_val = _convert_generic_unit(
                    raw_val, source_unit, target_unit, df=df, ext_df=ext_df, rel_to="Fe"
                )
            elif len(spec_val) > 1:
                conv = spec_val[1]
                if callable(conv):
                    try:
                        converted_val = conv(raw_val, ext_df, df)
                    except TypeError:
                        try:
                            converted_val = conv(raw_val, df)
                        except TypeError:
                            converted_val = conv(raw_val)
                elif isinstance(conv, (int, float)):
                    converted_val = raw_val * float(conv)
                elif isinstance(conv, str) and conv.lower() in ("wt", "wt%"):
                    from mantis.diff_lib import solid_conc_to_wt_percent

                    mw = 55.845
                    v_phi = (
                        ext_df["phi"].values
                        if "phi" in ext_df.columns
                        else (df.phi.values[0] if "phi" in df.columns else 0.8)
                    )
                    converted_val = solid_conc_to_wt_percent(raw_val, mw, 2.6, v_phi)
                elif isinstance(conv, str):
                    # Could be source unit with default target unit
                    source_unit = conv
                    target_unit = None
                    converted_val = raw_val
                else:
                    converted_val = raw_val
            else:
                converted_val = raw_val

            mapped_external_series[sp_key] = {
                "z": ext_z,
                "data": converted_val,
                "label": f"{_pretty_species_label(sp_key)} (data)",
                "source_unit": source_unit,
                "target_unit": target_unit,
            }

    # 3. Build subplots
    measured_data_as = getattr(
        module,
        "measured_data_as",
        getattr(module, "comparison_data_as", "dotted_lines"),
    )
    plt_desc = {}

    ordinal_names = ["first_subplot", "second_subplot", "third_subplot", "fourth_subplot", "fifth_subplot"]

    if hasattr(module, "plot_panels") and module.plot_panels:
        for idx, panel_entry in enumerate(module.plot_panels):
            subplot_key = ordinal_names[idx] if idx < len(ordinal_names) else f"subplot_{idx + 1}"
            plt_desc[subplot_key] = _compile_panel(
                panel_entry,
                df,
                fig_width,
                xaxis,
                depth_scale,
                depth_lim,
                colormap_spec,
                colormap_override,
                color_idx_state,
                palette,
                mapped_external_series,
                measured_data_as=measured_data_as,
            )
    else:
        # Fallback to default panel composition from top-level variables
        panel_map = {}
        has_liquid = hasattr(module, "liquid_species") and module.liquid_species
        has_solid = hasattr(module, "solid_species") and module.solid_species
        if has_liquid or has_solid:
            first_panel = []
            if has_liquid:
                first_panel.append(module.liquid_species)
            if has_solid:
                raw_solid = module.solid_species
                if isinstance(raw_solid, (list, tuple)):
                    for s in raw_solid:
                        if isinstance(s, dict):
                            s = dict(s)
                            if "_kind" not in s:
                                s["_kind"] = "solid"
                            if "position" not in s:
                                s["position"] = "right"
                        first_panel.append(s)
                else:
                    s = raw_solid
                    if isinstance(s, dict):
                        s = dict(s)
                        if "_kind" not in s:
                            s["_kind"] = "solid"
                        if "position" not in s:
                            s["position"] = "right"
                    first_panel.append(s)
            panel_map["first_subplot"] = first_panel

        if hasattr(module, "reaction_rates") and module.reaction_rates:
            panel_map["second_subplot"] = [module.reaction_rates]

        if hasattr(module, "isotopes") and module.isotopes:
            panel_map["third_subplot"] = [module.isotopes]

        for subplot_key, panel_entry in panel_map.items():
            plt_desc[subplot_key] = _compile_panel(
                panel_entry,
                df,
                fig_width,
                xaxis,
                depth_scale,
                depth_lim,
                colormap_spec,
                colormap_override,
                color_idx_state,
                palette,
                mapped_external_series,
                measured_data_as=measured_data_as,
            )

    if not plt_desc:
        raise ValueError(
            f"Layout file '{layout_path}' must define at least one of "
            f"'liquid_species', 'solid_species', 'reaction_rates', 'isotopes', or 'plot_panels'."
        )

    plt_desc["fig_width"] = fig_width
    if fig_height is not None:
        plt_desc["fig_height"] = fig_height

    return plt_desc


def load_layout_from_file(df, layout_path, measured_data_path=None):
    """Load a plot layout from a Python file.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing the data to plot.
    layout_path : str or Path
        Path to the Python file containing the layout.
    measured_data_path : str, Path, or None, optional
        Optional path to the measured data CSV.

    Returns
    -------
    dict
        The plot description dictionary.
    """
    path = pl.Path(layout_path)
    if not path.exists():
        import sys

        argv0_dir = pl.Path(sys.argv[0]).parent
        fallback_cwd = pl.Path.cwd() / path.name
        fallback_argv0 = argv0_dir / path.name
        if fallback_cwd.exists():
            path = fallback_cwd
        elif fallback_argv0.exists():
            path = fallback_argv0
        else:
            raise FileNotFoundError(
                f"Layout file not found: '{layout_path}'. "
                f"Searched in current working directory ({pl.Path.cwd()}) "
                f"and script directory ({argv0_dir})."
            )

    spec = importlib.util.spec_from_file_location("declarative_layout", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module specification from '{path}'")
    module = importlib.util.module_from_spec(spec)
    # Inject helper constructors into module namespace so layouts don't require explicit imports
    # Note: layouts may define variables named 'liquid_species', etc., so only provide if not set
    # Using builtins allows layouts to call liquid_species(...) even if executed in clean namespace
    builtins = spec.loader.__dict__.get("__builtins__", None)
    if builtins is None:
        import builtins
    if isinstance(builtins, dict):
        builtins["liquid_species"] = liquid_species
        builtins["solid_species"] = solid_species
        builtins["reaction_rates"] = reaction_rates
        builtins["isotopes"] = isotopes
    else:
        builtins.liquid_species = liquid_species
        builtins.solid_species = solid_species
        builtins.reaction_rates = reaction_rates
        builtins.isotopes = isotopes
    spec.loader.exec_module(module)

    return compile_declarative_layout(module, df, path, measured_data_path=measured_data_path)


class BrokenYTransform(mtransforms.Transform):
    """Forward matplotlib transform omitting the interval ``[y1, y2]`` from an axis."""

    input_dims = 1
    output_dims = 1
    is_separable = True
    has_inverse = True

    def __init__(self, axis, y1, y2, gap_ratio=0.03, split_ratio=0.5):
        """Initialize the broken-axis transform with break bounds and visual gap ratios."""
        super().__init__()
        self.axis = axis
        self.y1 = float(min(y1, y2))
        self.y2 = float(max(y1, y2))
        self.gap_ratio = float(gap_ratio)
        self.split_ratio = split_ratio

    def _get_params(self):
        if self.axis is not None:
            ymin, ymax = self.axis.get_view_interval()
        else:
            ymin, ymax = -55.0, 30.0

        y_low = self.y1
        y_high = self.y2

        if ymin > ymax:
            ymin, ymax = ymax, ymin

        if self.split_ratio == "proportional" or self.split_ratio is None:
            range1 = max(y_low - ymin, 1e-9)
            range2 = max(ymax - y_high, 1e-9)
            total = range1 + range2
            f1 = range1 / total
            f1 = min(max(f1, 0.2), 0.8)
        else:
            f1 = float(self.split_ratio)

        p1 = (1.0 - self.gap_ratio) * f1
        p2 = p1 + self.gap_ratio
        return ymin, ymax, y_low, y_high, p1, p2

    def transform_non_affine(self, a):
        """Map data coordinates onto compressed axis-fraction coordinates across the break."""
        ymin, ymax, y_low, y_high, p1, p2 = self._get_params()
        vals = np.asarray(a, dtype=float)
        res = np.zeros_like(vals)
        mask1 = vals <= y_low
        mask2 = vals >= y_high
        mask_mid = ~mask1 & ~mask2

        if y_low > ymin:
            res[mask1] = (vals[mask1] - ymin) / (y_low - ymin) * p1
        else:
            res[mask1] = 0.0

        if ymax > y_high:
            res[mask2] = p2 + (vals[mask2] - y_high) / (ymax - y_high) * (1.0 - p2)
        else:
            res[mask2] = 1.0

        if y_high > y_low:
            res[mask_mid] = p1 + (vals[mask_mid] - y_low) / (y_high - y_low) * (p2 - p1)
        else:
            res[mask_mid] = p1
        return res

    def inverted(self):
        """Return the inverse transform corresponding to this broken-axis mapping."""
        return InvertedBrokenYTransform(self)


class InvertedBrokenYTransform(mtransforms.Transform):
    """Inverse transform mapping compressed broken-axis coordinates back to data space."""

    input_dims = 1
    output_dims = 1
    is_separable = True
    has_inverse = True

    def __init__(self, fwd):
        """Initialize with a reference to the forward :class:`BrokenYTransform`."""
        super().__init__()
        self.fwd = fwd

    def transform_non_affine(self, a):
        """Map axis-fraction coordinates back into original data coordinates."""
        ymin, ymax, y_low, y_high, p1, p2 = self.fwd._get_params()
        vals = np.asarray(a, dtype=float)
        res = np.zeros_like(vals)
        mask1 = vals <= p1
        mask2 = vals >= p2
        mask_mid = ~mask1 & ~mask2

        if p1 > 0:
            res[mask1] = ymin + (vals[mask1] / p1) * (y_low - ymin)
        else:
            res[mask1] = ymin

        if (1.0 - p2) > 0:
            res[mask2] = y_high + ((vals[mask2] - p2) / (1.0 - p2)) * (ymax - y_high)
        else:
            res[mask2] = ymax

        if (p2 - p1) > 0:
            res[mask_mid] = y_low + ((vals[mask_mid] - p1) / (p2 - p1)) * (y_high - y_low)
        else:
            res[mask_mid] = y_low
        return res

    def inverted(self):
        """Return the original forward :class:`BrokenYTransform`."""
        return self.fwd


class BrokenLocator(mticker.Locator):
    """Matplotlib tick locator that omits ticks inside a broken interval ``[y1, y2]``."""

    def __init__(self, y1, y2, axis=None):
        """Initialize tick locators for the lower and upper segments outside ``[y1, y2]``."""
        super().__init__()
        self.y1 = float(min(y1, y2))
        self.y2 = float(max(y1, y2))
        self.axis = axis
        self.loc1 = mticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
        self.loc2 = mticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])

    def tick_values(self, vmin, vmax):
        """Compute major tick locations across ``[vmin, vmax]`` excluding the break gap."""
        y1 = self.y1
        y2 = self.y2
        low_min, low_max = min(vmin, y1), max(vmin, y1)
        high_min, high_max = min(vmax, y2), max(vmax, y2)

        t1 = self.loc1.tick_values(low_min, low_max)
        t1 = t1[(t1 >= low_min) & (t1 <= low_max)]

        t2 = self.loc2.tick_values(high_min, high_max)
        t2 = t2[(t2 >= high_min) & (t2 <= high_max)]

        all_ticks = np.unique(np.concatenate([t1, t2]))
        tol1 = (low_max - low_min) * 0.03 if low_max > low_min else 1e-4
        tol2 = (high_max - high_min) * 0.03 if high_max > high_min else 1e-4
        filtered = [
            t for t in all_ticks
            if (t < y1 - tol1) or (t > y2 + tol2)
        ]
        if not filtered:
            filtered = [t for t in all_ticks if t <= y1 or t >= y2]
        return np.array(filtered)

    def __call__(self):
        """Return tick locations for the attached axis view interval."""
        if hasattr(self, "axis") and self.axis is not None:
            vmin, vmax = self.axis.get_view_interval()
        else:
            vmin, vmax = -55.0, 30.0
        return self.tick_values(vmin, vmax)


class BrokenYScale(mscale.ScaleBase):
    """Custom matplotlib scale named ``'broken_y'`` that hides an interior interval."""

    name = "broken_y"

    def __init__(self, *args, y1=-4, y2=20, gap_ratio=0.03, split_ratio=0.5, **kwargs):
        """Initialize the broken-axis scale for the given axis and break interval."""
        axis = args[0] if args else None
        super().__init__(axis)
        self.axis = axis
        self.y1 = float(min(y1, y2))
        self.y2 = float(max(y1, y2))
        self.gap_ratio = float(gap_ratio)
        self.split_ratio = split_ratio
        self._transform = BrokenYTransform(axis, self.y1, self.y2, self.gap_ratio, self.split_ratio)

    def get_transform(self):
        """Return the forward :class:`BrokenYTransform` for this scale."""
        return self._transform

    def set_default_locators_and_formatters(self, axis):
        """Attach :class:`BrokenLocator` and a scalar formatter to ``axis``."""
        self.axis = axis
        self._transform.axis = axis
        axis.set_major_locator(BrokenLocator(self.y1, self.y2, axis=axis))
        axis.set_major_formatter(mticker.ScalarFormatter())

    def limit_range_for_scale(self, vmin, vmax, minpos):
        """Return ``(vmin, vmax)`` unchanged."""
        return vmin, vmax


mscale.register_scale(BrokenYScale)


def _update_broken_y_marks(ax):
    """Draw or update broken-axis visual marks (gap mask and slash lines) on the axis."""
    if not hasattr(ax, "_broken_y_info"):
        return

    # Clean up previous artists
    for artist in getattr(ax, "_broken_y_artists", []):
        with contextlib.suppress(Exception):
            artist.remove()
    ax._broken_y_artists = []

    transform = ax.yaxis.get_transform()
    if not hasattr(transform, "_get_params"):
        return

    ymin, ymax, y_low, y_high, p1, p2 = transform._get_params()

    bg_color = ax.get_facecolor()
    if isinstance(bg_color, tuple) and len(bg_color) == 4 and bg_color[3] == 0:
        bg_color = ax.figure.get_facecolor() if ax.figure else "white"
        if isinstance(bg_color, tuple) and len(bg_color) == 4 and bg_color[3] == 0:
            bg_color = "white"

    # Mask patch covering the excluded gap across the plot width
    patch = mpatches.Rectangle(
        (0.0, p1),
        1.0,
        p2 - p1,
        transform=ax.transAxes,
        facecolor=bg_color,
        edgecolor="none",
        zorder=49,
        clip_on=False,
    )
    ax.add_patch(patch)
    ax._broken_y_artists.append(patch)

    is_twin_right = getattr(ax, "_is_twin_right", False)
    if is_twin_right:
        sides = [1.0]
    else:
        has_right_axes = getattr(ax, "_has_right_axes", False)
        sides = [0.0] if has_right_axes else [0.0, 1.0]

    fig = ax.figure
    bbox = ax.get_window_extent()
    dpi = fig.dpi if fig else 100
    if bbox.width > 0 and bbox.height > 0:
        w_pts = bbox.width / dpi * 72
        h_pts = bbox.height / dpi * 72
    else:
        w_pts = fig.get_figwidth() * 72 * 0.7 if fig else 400
        h_pts = fig.get_figheight() * 72 * 0.7 if fig else 200

    dx = 5.0 / max(w_pts, 1.0)
    dy = 3.5 / max(h_pts, 1.0)

    for x_pos in sides:
        spine_name = "right" if x_pos == 1.0 else "left"
        spine_color = "k"
        spine_lw = 1.0
        if spine_name in ax.spines:
            spine = ax.spines[spine_name]
            spine_color = spine.get_edgecolor()
            spine_lw = spine.get_linewidth() or 1.0

        # Spine gap line (colored like background)
        (gap_line,) = ax.plot(
            [x_pos, x_pos],
            [p1, p2],
            color=bg_color,
            lw=spine_lw + 2.5,
            transform=ax.transAxes,
            zorder=50,
            clip_on=False,
        )
        ax._broken_y_artists.append(gap_line)

        # Diagonal slash marks at p1 and p2
        for y_pos in [p1, p2]:
            (slash,) = ax.plot(
                [x_pos - dx, x_pos + dx],
                [y_pos - dy, y_pos + dy],
                color=spine_color,
                lw=spine_lw,
                transform=ax.transAxes,
                zorder=51,
                clip_on=False,
            )
            ax._broken_y_artists.append(slash)


def _finalize_broken_axes(fig):
    """Update all broken axis marks in the figure to reflect final layout and limits."""
    for ax in fig.axes:
        if hasattr(ax, "_broken_y_info"):
            _update_broken_y_marks(ax)


def exclude_y(ax, y1, y2, gap_ratio=0.03, split_ratio=0.5, **kwargs):
    """Set a broken y-axis on an axis, excluding the interval [y1, y2].

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target matplotlib axes object.
    y1 : float
        First boundary value of excluded interval.
    y2 : float
        Second boundary value of excluded interval.
    gap_ratio : float, default=0.03
        Fraction of axis height allocated to the visual break gap.
    split_ratio : float or str, default=0.5
        Height fraction allocated to the lower section (or 'proportional').
    **kwargs : Any
        Additional keyword arguments forwarded to the scale constructor.
    """
    y_low = min(float(y1), float(y2))
    y_high = max(float(y1), float(y2))

    cur_ylim = ax.get_ylim()

    ax.set_yscale(
        "broken_y",
        y1=y_low,
        y2=y_high,
        gap_ratio=gap_ratio,
        split_ratio=split_ratio,
        **kwargs,
    )

    if cur_ylim != (0.0, 1.0):
        ax.set_ylim(cur_ylim)

    ax._broken_y_info = {
        "y1": y_low,
        "y2": y_high,
        "gap_ratio": gap_ratio,
        "split_ratio": split_ratio,
    }

    if not hasattr(ax, "_broken_y_cid"):
        ax._broken_y_cid = ax.callbacks.connect(
            "ylim_changed", lambda a: _update_broken_y_marks(a)
        )

    _update_broken_y_marks(ax)


def broken_axis(ax, *args, **kwargs):
    """Configure a broken axis by specifying the two intervals to display.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target matplotlib axes object.
    *args : float or tuple of float
        Either 4 numbers (y1_min, y1_max, y2_min, y2_max) or 2 tuples/lists ((y1_min, y1_max), (y2_min, y2_max)).
    **kwargs : Any
        Keyword arguments including `gap_ratio` (default 0.03) and `split_ratio` (default 0.5).

    Examples
    --------
    ::

        broken_axis(ax, -45, -35, 20, 30)
        broken_axis(ax, (-45, -35), (20, 30))
        broken_axis(ax, -45, -35, 20, 30, split_ratio=0.5, gap_ratio=0.03)
    """
    gap_ratio = kwargs.pop("gap_ratio", 0.03)
    split_ratio = kwargs.pop("split_ratio", 0.5)

    if len(args) == 1 and isinstance(args[0], (tuple, list)) and len(args[0]) == 4:
        y1_min, y1_max, y2_min, y2_max = args[0]
    elif len(args) == 2 and isinstance(args[0], (tuple, list)) and isinstance(args[1], (tuple, list)):
        y1_min, y1_max = args[0]
        y2_min, y2_max = args[1]
    elif len(args) >= 4:
        y1_min, y1_max, y2_min, y2_max = args[:4]
    else:
        raise ValueError(
            "broken_axis requires 4 boundary values or 2 pairs defining intervals: "
            "e.g. broken_axis(-45, -35, 20, 30) or broken_axis((-45, -35), (20, 30))"
        )

    interval_a = (min(float(y1_min), float(y1_max)), max(float(y1_min), float(y1_max)))
    interval_b = (min(float(y2_min), float(y2_max)), max(float(y2_min), float(y2_max)))
    if interval_a[0] > interval_b[0]:
        interval_a, interval_b = interval_b, interval_a

    ymin, y_low = interval_a
    y_high, ymax = interval_b

    ax.set_ylim(ymin, ymax)
    exclude_y(ax, y_low, y_high, gap_ratio=gap_ratio, split_ratio=split_ratio, **kwargs)


broken_y = broken_axis

# Attach as methods to matplotlib.axes.Axes
plt.Axes.exclude_y = exclude_y  # type: ignore[attr-defined]
plt.Axes.broken_axis = broken_axis  # type: ignore[attr-defined]
plt.Axes.broken_y = broken_axis  # type: ignore[attr-defined]


def _apply_matplotlib_options(ax, options):
    """Apply arbitrary matplotlib method calls to an axis.

    Args:
    ----
    ax: Matplotlib axis object
    options: String or list/tuple containing matplotlib method calls.
             Separated by commas if multiple calls are within a single string.

    Examples
    --------
                 "set_ylim(1e-10, 1e-5), set_title('My Title')"
                 ["broken_axis(-45, -35, 20, 30)"]
                 ["set_ylim(-55, 30)", "exclude_y(-4, 20)"]

    The function safely parses and executes each method call on the provided axis.
    Each method call should be in the format: method_name(arg1, arg2, ...)
    Multiple calls can be separated by commas.

    """
    if not options:
        return

    if isinstance(options, str):
        raw_items = [options]
    elif isinstance(options, (list, tuple)):
        raw_items = list(options)
    else:
        raw_items = [str(options)]

    method_calls = []
    for item in raw_items:
        if not isinstance(item, str):
            item = str(item)
        item = item.strip()
        if not item:
            continue

        # Split by comma to get individual method calls, respecting parentheses
        current_call = ""
        paren_depth = 0
        for char in item:
            if char == "(":
                paren_depth += 1
                current_call += char
            elif char == ")":
                paren_depth -= 1
                current_call += char
            elif char == "," and paren_depth == 0:
                if current_call.strip():
                    method_calls.append(current_call.strip())
                current_call = ""
            else:
                current_call += char
        if current_call.strip():
            method_calls.append(current_call.strip())

    # Execute each method call
    for call in method_calls:
        call = call.strip()
        if not call:
            continue

        # Parse method name and arguments
        if "(" not in call:
            method_name = call
            args_str = ""
        else:
            method_name = call[: call.index("(")].strip()
            args_str = call[call.index("(") + 1 : call.rindex(")")].strip()

        # Intercept broken_axis / broken_y
        if method_name in ("broken_axis", "broken_y"):
            try:
                safe_dict = {
                    "ax": ax,
                    "broken_axis": broken_axis,
                    "broken_y": broken_axis,
                    "__builtins__": {},
                }
                eval(f"broken_axis(ax, {args_str})", safe_dict)
            except Exception as e:
                warnings.warn(f"Failed to execute {method_name}({args_str}): {e}", stacklevel=2)
            continue

        # Intercept exclude_y
        if method_name == "exclude_y":
            try:
                safe_dict = {"ax": ax, "exclude_y": exclude_y, "__builtins__": {}}
                eval(f"exclude_y(ax, {args_str})", safe_dict)
            except Exception as e:
                warnings.warn(f"Failed to execute exclude_y({args_str}): {e}", stacklevel=2)
            continue

        # Check if method exists on axis
        if not hasattr(ax, method_name):
            warnings.warn(f"Axis does not have method '{method_name}', skipping", stacklevel=2)
            continue

        # Execute the method call using eval in a context where 'ax' is local
        try:
            safe_dict = {"ax": ax, "__builtins__": {}}
            eval(f"ax.{method_name}({args_str})", safe_dict)
        except Exception as e:
            warnings.warn(f"Failed to execute {method_name}({args_str}): {e}", stacklevel=2)


def _get_default_plot_description(df):
    """Generate generic plot description dynamically from DataFrame columns.

    Inspects available species concentrations (``c_*``), isotope delta values
    (``d_*``, ``d34*``, ``d13*``), and reaction rates (``f_*``).
    """
    if "z" not in df.columns:
        raise ValueError("DataFrame missing 'z' column for plot x-axis.")

    # Find concentration columns
    c_cols = [c for c in df.columns if c.startswith("c_")]
    f_cols = [c for c in df.columns if c.startswith("f_")]
    d_cols = [c for c in df.columns if c.startswith("d_") or c.startswith("d34") or c.startswith("d13")]

    plot_desc = {}

    if c_cols:
        left_plots = []
        for i, col in enumerate(c_cols[:8]):
            sp_name = col[2:]
            left_plots.append(
                [
                    df[col],
                    sp_name,
                    {
                        "color": f"C{i % 10}",
                        "linestyle": _LINESTYLE_CYCLE[(i // 10) % len(_LINESTYLE_CYCLE)],
                    },
                ]
            )
        plot_desc["concentrations"] = {
            "xaxis": [df.z, "Depth [m]"],
            "left": left_plots,
            "left_ylabel": "Concentration [mmol/l]",
            "yscale": "linear",
            "legend": True,
        }

    if d_cols:
        delta_plots = []
        for i, col in enumerate(d_cols[:8]):
            d_name = col
            delta_plots.append(
                [
                    df[col],
                    d_name,
                    {
                        "color": f"C{(i + 2) % 10}",
                        "linestyle": _LINESTYLE_CYCLE[(i // 10) % len(_LINESTYLE_CYCLE)],
                    },
                ]
            )
        plot_desc["isotopes"] = {
            "xaxis": [df.z, "Depth [m]"],
            "left": delta_plots,
            "left_ylabel": r"$\delta$ [mUr]",
            "legend": True,
        }

    if f_cols:
        rate_plots = []
        for i, col in enumerate(f_cols[:8]):
            r_name = col[2:]
            rate_plots.append(
                [
                    df[col],
                    r_name,
                    {
                        "color": f"C{i % 10}",
                        "linestyle": _LINESTYLE_CYCLE[(i // 10) % len(_LINESTYLE_CYCLE)],
                    },
                ]
            )
        plot_desc["rates"] = {
            "xaxis": [df.z, "Depth [m]"],
            "left": rate_plots,
            "left_ylabel": r"Rate [mol m$^{-3}$ s$^{-1}$]",
            "legend": True,
        }

    if not plot_desc:
        raise ValueError("No concentration ('c_*') or rate ('f_*') columns found in DataFrame to plot.")

    return plot_desc


def main(argv=None):
    """Run the command-line plotting utility for MANTIS CSV outputs."""
    parser = argparse.ArgumentParser(
        description="Plot diagenetic modeling results with optional measured data overlay.",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument("input_file", help="Path to the model output CSV file.")
    parser.add_argument(
        "-d",
        "--display-length",
        dest="display_length",
        default=0,
        type=float,
        help="Depth limit for the x-axis (default: full length of data).",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_file",
        default=None,
        type=str,
        help="Path for the output PDF (default: <input_file_stem>.pdf).",
    )
    parser.add_argument(
        "-m",
        "--measured-data",
        dest="measured_data",
        default=None,
        type=str,
        help="Path to CSV containing measured data to overlay as scatter points.",
    )
    parser.add_argument(
        "-l",
        "--layout",
        dest="layout_file",
        default=None,
        type=str,
        help=(
            "Path to a declarative Python plot layout module.\n"
            "Compiled via load_layout_from_file / compile_declarative_layout.\n\n"
            "Example layout file content:\n"
            "--------------------------------------------------\n"
            "PLOT_LAYOUT = {\n"
            "    'subplot1': {\n"
            "        'xaxis': ('z', 'Depth [m]'),\n"
            "        'left':  [('c_SO4', 'SO4', {'color': 'C0'})],\n"
            "    }\n"
            "}\n"
            "--------------------------------------------------"
        ),
    )
    parser.add_argument(
        "--hide",
        action="store_false",
        dest="show",
        help="If set, do not show the plot window, only save the PDF.",
    )
    parser.set_defaults(show=True)

    args = parser.parse_args(argv)

    input_path = pl.Path(args.input_file)
    if not input_path.exists():
        parser.error(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)

    # Determine display length
    if args.display_length > 0:
        display_length = args.display_length
    elif "z" in df.columns:
        display_length = df.z.iat[-1]
    else:
        display_length = len(df)

    # Determine output file
    if args.output_file:
        outfile = pl.Path(args.output_file)
    else:
        outfile = input_path.with_suffix(".pdf")

    # Load custom layout if provided
    plt_desc = None
    if args.layout_file:
        plt_desc = load_layout_from_file(df, args.layout_file, args.measured_data)

    plot(
        df,
        display_length,
        outfile,
        show=args.show,
        plot_description=plt_desc,
        measured_data_path=args.measured_data,
    )
    print(f"Plot generated: {outfile}")


if __name__ == "__main__":
    main()


def show_grid(
    ax, grid, step=50, thickness="0.1 pt", color="lightgrey", alpha=0.3, **kwargs
):
    """Plot a vertical line at every ``step``-th grid index.

    Line thickness, color, and transparency can be customized via the
    parameters above (or ``linewidth`` / ``lw`` in ``kwargs``).
    """
    import numpy as np

    # Handle thickness -> linewidth conversion
    if "linewidth" in kwargs:
        lw = kwargs.pop("linewidth")
    elif "lw" in kwargs:
        lw = kwargs.pop("lw")
    else:
        lw = thickness
        if isinstance(thickness, str):
            if "pt" in thickness:
                lw = float(thickness.replace("pt", "").strip())
            else:
                try:
                    lw = float(thickness)
                except ValueError:
                    lw = 0.1

    # Get defaults for color and alpha if not in kwargs
    c = kwargs.pop("color", color)
    a = kwargs.pop("alpha", alpha)

    # Get z values from grid (could be array or fipy mesh)
    if hasattr(grid, "cellCenters"):
        z_vals = np.array(grid.cellCenters[0])
    elif hasattr(grid, "value"):
        z_vals = np.array(grid.value)
    else:
        z_vals = np.array(grid)

    # Plot vertical lines at every 'step' index
    for i in range(0, len(z_vals), step):
        ax.axvline(z_vals[i], color=c, linewidth=lw, alpha=a, zorder=-1, **kwargs)
