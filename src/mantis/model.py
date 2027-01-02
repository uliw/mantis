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

"""Unified, declarative DiageneticModel interface for MANTIS reaction-transport simulations.

Provides a clean object-oriented entry point that:

- Automatically resolves paths relative to the calling script.
- Centralizes species, phases, dynamic speciation, and default boundary conditions.
- Resolves pH from ``configure(pH=...)``, module-level ``pH`` in ``species.py``,
  ``species_defs["Hplus"]["bc_top"]["Dirichlet"]``, or
  ``carbonate_equilibrium_chemistry["pH"]``.
- Sets bioirrigation explicitly to zero by default.
- Provides built-in CLI argument parsing (``--help``, ``--solver``, ``--video``).
"""

from __future__ import annotations

import argparse
import ast
import copy
import importlib.util
import inspect
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pint

from mantis.diff_lib import (
    VariableArray as CellVariable,
)
from mantis.diff_lib import (
    _expression_is_state_dependent,
    check_peclet_numbers,
    compute_bio_irrigation_alpha,
    compute_exponential_db,
    compute_sigmoidal_db,
    data_container,
    make_grid_from_sections,
    read_state,
    save_data,
    save_state,
)
from mantis.generate_equation_system import (
    _resolve_limiter_def,
    parse_monod_limiter,
    resolve_and_prepare_equations,
)
from mantis.live_plot_lib import LivePlotter
from mantis.monolithic_solver import (
    run_non_steady_state_solver_monolithic as run_solver,
)
from mantis.reaction_translator import SpeciesChemicalTable, parse_reaction_string
from mantis.solvers_numba import normalize_blas_threads


class DiageneticModelResult:
    """Encapsulate the output of a completed DiageneticModel simulation.

    Parameters
    ----------
    mp : data_container
        Master model parameter container with all grid, transport, and solver settings.
    c : data_container
        Concentration state variables for each chemical species (CellVariable arrays).
    k : data_container
        Reaction rate constants and half-saturation parameters.
    species_list : list of str
        All species in the model (including diagnostic and speciated species;
        populated from ``self._species_all``).
    z : numpy.ndarray
        Sediment depth coordinates at cell centers [m].
    D_mol : data_container
        Molecular diffusion coefficient profiles for each species [m^2/s].
    diagenetic_reactions : callable
        Compiled function evaluating reaction source/sink rates.
    converged : str
        Simulation completion indicator (``"Yes"`` if ``max_steps`` was not
        reached, otherwise ``"No"``).
    step : int
        Total number of adaptive time steps completed.
    total_time : float
        Total simulated physical time [seconds].
    df : pandas.DataFrame or None, optional
        Tabular dataframe containing depth profiles of concentrations and rates.
    fqfn : str or None, optional
        Fully qualified file path to saved CSV output.
    cpu_time : float, optional
        Elapsed CPU time for the run [seconds]. Default is ``0.0``.
    wall_time : float, optional
        Elapsed wall-clock time for the run [seconds]. Default is ``0.0``.

    """

    def __init__(
        self,
        mp: data_container,
        c: data_container,
        k: data_container,
        species_list: list[str],
        z: np.ndarray,
        D_mol: data_container,
        diagenetic_reactions: Any,
        converged: str,
        step: int,
        total_time: float,
        df: Any = None,
        fqfn: str | None = None,
        cpu_time: float = 0.0,
        wall_time: float = 0.0,
    ):
        """Initialize simulation result container."""
        self.mp = mp
        self.c = c
        self.k = k
        self.species_list = species_list
        self.z = z
        self.D_mol = D_mol
        self.diagenetic_reactions = diagenetic_reactions
        self.converged = converged
        self.step = step
        self.total_time = total_time
        self.df = df
        self.fqfn = fqfn
        self.cpu_time = cpu_time
        self.wall_time = wall_time

    def save_csv(self) -> tuple[Any, str]:
        """Save tabular concentration and rate data to a CSV file.

        Returns
        -------
        tuple of (pandas.DataFrame, str)
            Dataframe of results and the fully qualified output file path.

        """
        df, fqfn = save_data(
            self.mp, self.c, self.k, self.species_list, self.z, self.D_mol, self.diagenetic_reactions
        )
        self.df = df
        self.fqfn = fqfn
        return df, fqfn

    def save_report(
        self,
        output_dir: str | Path | None = None,
        save_csv_tables: bool = True,
        save_org_file: bool = True,
        save_txt_summary: bool = True,
    ) -> dict[str, Any]:
        """Generate simulation documentation reports and publication-ready tables.

        Creates machine-readable CSV tables, an Org-mode file formatted with LaTeX equations
        (analogous to Tables 1–5 in Van de Velde et al., 2016), and a plaintext summary.

        Parameters
        ----------
        output_dir : str, Path, or None, optional
            Output folder (defaults to '<model_dir>/logs/').
        save_csv_tables : bool, optional
            Export individual CSV tables (default True).
        save_org_file : bool, optional
            Export formatted Org-mode document (default True).
        save_txt_summary : bool, optional
            Export plaintext summary (default True).

        Returns
        -------
        dict
            Paths and DataFrames of generated tables.
        """
        from mantis.report_generator import generate_simulation_report

        return generate_simulation_report(
            result=self,
            output_dir=output_dir,
            save_csv_tables=save_csv_tables,
            save_org_file=save_org_file,
            save_txt_summary=save_txt_summary,
        )

    def save_state(self, filepath: str | Path | None = None) -> str:
        """Save complete state variable arrays to a compressed .npz archive.

        Parameters
        ----------
        filepath : str, Path, or None, optional
            Destination .npz file path. If None, saves as '<plot_name>_state.npz'
            in the model directory.

        Returns
        -------
        str
            Saved archive file path.

        """
        if filepath is None:
            caller_dir = getattr(self.mp, "base_dir", None) or getattr(self.mp, "_caller_dir", None) or Path.cwd()
            filepath = Path(caller_dir) / f"{self.mp.plot_name}_state.npz"
        filepath_str = str(filepath)
        save_state(self.c, filepath_str, mp=self.mp)
        return filepath_str

    def get_flux(
        self,
        species: str,
        depth: float | str | None = None,
        units: str | None = None,
    ) -> float:
        """Calculate the vertical flux of a species at the lower boundary or specified depth.

        Parameters
        ----------
        species : str
            Species name (e.g. 'SO4', 'Fe2', 'FeS').
        depth : float, str, or None, optional
            Depth in meters or unit string (e.g. '10 cm'). Default is None (lower boundary).
        units : str or None, optional
            Output unit (e.g. 'mol/(m^2*s)', 'mmol/(m^2*yr)', 'umol/(cm^2*yr)').
            Default is None (internal MANTIS unit: mol/(m^2 * s)).

        Returns
        -------
        float
            Species flux.
        """
        from mantis.diff_lib import get_flux

        return get_flux(species=species, depth=depth, result=self, units=units)

    def plot_summary(self, layout_file: str | Path | None = None, outfile: str | None = None) -> str | None:
        """Render the final summary plot PDF.

        Parameters
        ----------
        layout_file : str, Path, or None, optional
            Path to layout definition file (default: model's layout_file or 'plot_layout.py').
        outfile : str or None, optional
            Destination filename. If None, defaults to '<plot_name>.pdf'.

        Returns
        -------
        str or None
            Path to generated PDF, or None if plotting was skipped or failed.

        """
        import mantis.plot_data_new as pdn
        layout = layout_file or getattr(self.mp, "layout_file", "plot_layout.py") or "plot_layout.py"
        p_layout = Path(layout)
        if not p_layout.is_absolute():
            if (Path.cwd() / p_layout).exists():
                p_layout = Path.cwd() / p_layout
            elif hasattr(self.mp, "_caller_dir") and (Path(self.mp._caller_dir) / p_layout.name).exists():
                p_layout = Path(self.mp._caller_dir) / p_layout.name
            elif (Path.cwd() / p_layout.name).exists():
                p_layout = Path.cwd() / p_layout.name
            elif hasattr(self.mp, "_caller_dir") and (Path(self.mp._caller_dir) / p_layout).exists():
                p_layout = Path(self.mp._caller_dir) / p_layout

        if not p_layout.exists():
            caller_dir = getattr(self.mp, "_caller_dir", Path.cwd())
            print(
                f"\n[MANTIS ERROR] Plot layout file '{layout}' not found.\n"
                f"Searched in:\n"
                f"  • Current working directory: {Path.cwd()}\n"
                f"  • Model directory:           {caller_dir}\n"
                f"Plot summary rendering skipped.\n",
                file=sys.stderr,
            )
            return None

        if self.df is not None:
            caller_dir = getattr(self.mp, "base_dir", None) or getattr(self.mp, "_caller_dir", None) or Path.cwd()
            pdf_out = outfile or str(Path(caller_dir) / f"{self.mp.plot_name}.pdf")
            try:
                plt_desc = pdn.load_layout_from_file(self.df, str(p_layout))
                display_len = getattr(self.mp, "display_length", None) or getattr(self.mp, "max_depth", 1.0)
                pdn.plot(self.df, display_len, outfile=pdf_out, show=False, plot_description=plt_desc)
                return pdf_out
            except Exception as e:
                print(f"[DiageneticModel] Plot rendering skipped or failed: {e}")
                return None
        return None


class DiageneticModel:
    """Unified declarative Diagenetic Model Runner for MANTIS reaction-transport simulations.

    Provides a clean, object-oriented entry point for setting up sediment columns,
    assembling advective-diffusive-reactive partial differential equations, configuring
    chemical equilibrium and kinetic reactions, and solving the resulting nonlinear system
    using an implicit monolithic block Newton method.

    Parameters
    ----------
    species : str or Path, default="species.py"
        Path to species definition file declaring participating dissolved and solid
        phases, diffusion coefficients, and boundary conditions.
    reactions : str, Path, or None, default="reactions.py"
        Path to declarative chemical reactions file containing stoichiometries and rate
        laws. If None or empty, simulation runs in purely diffusive transport mode.
    constants : str, Path, or None, default="reaction_constants.py"
        Path to reaction kinetic constants and half-saturation parameters.
    equations : str, Path, or None, optional
        Pre-compiled equation module filename. If omitted, MANTIS automatically compiles
        declarative reactions into an assembled system on demand.
    limiters : str, Path, or None, optional
        Path to custom limitation/inhibition expressions.
    layout : str or Path, default="plot_layout.py"
        Path to declarative plot layout specification used for live video rendering
        and post-run PDF summaries.
    experiment : str or None, optional
        Simulation experiment name used as the base filename for outputs (.csv, .npz, .mp4, .pdf).
        If omitted, inferred automatically from the caller script filename.
    base_dir : str, Path, or None, optional
        Root directory for resolving relative file paths. Defaults to caller script's directory.

    Examples
    --------
    >>> from mantis import DiageneticModel
    >>> model = DiageneticModel(species="species.py", reactions="reactions.py")
    >>> model.configure(
    ...     temp=4.0,
    ...     salinity=35.0,
    ...     pressure=1.0,
    ...     w="0.2 cm/yr",
    ...     t_end="10 kyr",
    ...     grid_setup=[[0.0, 0.5, 0.0001, 0.01]],
    ... )
    >>> result = model.run()
    >>> df, csv_path = result.save_csv()

    """

    def __init__(
        self,
        species: str | Path = "species.py",
        reactions: str | Path | None = "reactions.py",
        constants: str | Path | None = "reaction_constants.py",
        equations: str | Path | None = None,
        limiters: str | Path | None = None,
        layout: str | Path = "plot_layout.py",
        experiment: str | None = None,
        base_dir: str | Path | None = None,
    ):
        """Initialize DiageneticModel instance and resolve simulation paths."""
        # 1. Determine caller directory and caller frame automatically
        caller_frame = None
        for frame_info in inspect.stack()[1:]:
            frame_file = frame_info.filename
            frame_name = Path(frame_file).name
            if (
                frame_name not in ("model.py", "__init__.py")
                and "_pytest" not in frame_file
                and "pluggy" not in frame_file
                and frame_name not in ("pytest", "pytest.py")
            ):
                caller_frame = frame_info
                break

        if base_dir is not None:
            self.base_dir = Path(base_dir).resolve()
        elif caller_frame is not None and caller_frame.filename != "<stdin>":
            self.base_dir = Path(caller_frame.filename).resolve().parent
        else:
            self.base_dir = Path.cwd()

        # Derive experiment name automatically from caller filename stem
        if experiment is not None:
            self.experiment = experiment
        elif caller_frame is not None and caller_frame.filename not in ("<stdin>", "") and not Path(caller_frame.filename).name.startswith("pytest"):
            self.experiment = Path(caller_frame.filename).stem
        elif sys.argv and sys.argv[0] and not Path(sys.argv[0]).name.startswith("pytest"):
            self.experiment = Path(sys.argv[0]).stem
        else:
            self.experiment = "diagenetic_run"

        # 2. Store original user inputs for clear diagnostics
        self._orig_species = species
        self._orig_reactions = reactions
        self._orig_constants = constants
        self._orig_equations = equations
        self._orig_limiters = limiters
        self._orig_layout = layout

        # 3. Resolve filenames relative to cwd or base_dir (wherever the model resides)
        self.species_file = self._resolve(species)
        rxn_fallbacks = [f"{self.experiment}_reactions.py"] if str(reactions) == "reactions.py" else None
        self.reactions_file = self._resolve(reactions, fallbacks=rxn_fallbacks) if reactions else None
        self.constants_file = self._resolve(constants) if constants else None
        self.equations_file = self._resolve(equations) if equations else None
        self.limiters_file = self._resolve(limiters) if limiters else None
        self.layout_file = self._resolve(layout)

        # 4. If running as a script (not querying CLI help/options or in pytest), validate files immediately
        is_cli_query = any(arg in sys.argv for arg in ("-h", "--help", "--solver", "--video", "--run"))
        in_pytest = "pytest" in sys.modules or (sys.argv and Path(sys.argv[0]).name.startswith("pytest"))
        if not is_cli_query and not in_pytest:
            self.validate_simulation_files()

        self.ureg = pint.UnitRegistry()
        self.Q_ = self.ureg.Quantity

        # Master parameter container
        self.mp = data_container()
        self.p_dict: dict[str, Any] = {}
        self._user_configured_keys: set = set()

        # Default parameters
        self._init_defaults()

    def _exit_with_missing_file_error(self, filename: str | Path, file_description: str) -> None:
        """Print a user-friendly error message and exit when a simulation file cannot be found."""
        print(f"\n[MANTIS ERROR] Could not find {file_description}: '{filename}'", file=sys.stderr)
        print("Searched locations:", file=sys.stderr)
        print(f"  • Current working directory: {Path.cwd()}", file=sys.stderr)
        if self.base_dir.resolve() != Path.cwd().resolve():
            print(f"  • Model directory:           {self.base_dir}", file=sys.stderr)
        print(
            f"\nPlease ensure that '{filename}' is located in the current working directory "
            f"or the directory where the model script resides ({self.base_dir}).\n",
            file=sys.stderr,
        )
        sys.exit(1)

    def validate_simulation_files(self) -> None:
        """Validate that all required files describing the simulation exist in cwd or model directory."""
        if not self.species_file.exists():
            self._exit_with_missing_file_error(self._orig_species, "species definitions file")
        if self._orig_reactions is not None and self.reactions_file is not None and not self.reactions_file.exists():
            self._exit_with_missing_file_error(self._orig_reactions, "declarative reactions file")
        if (
            self._orig_constants is not None
            and self.constants_file is not None
            and not self.constants_file.exists()
            and not self.is_diffusion_only
        ):
            self._exit_with_missing_file_error(self._orig_constants, "reaction constants file")
        if self._orig_limiters is not None and self.limiters_file is not None and not self.limiters_file.exists():
            self._exit_with_missing_file_error(self._orig_limiters, "limiters file")

    def _resolve(self, path_like: str | Path, fallbacks: list[str] | None = None) -> Path:
        p = Path(path_like)
        # Check absolute path
        if p.is_absolute() and p.exists():
            return p.resolve()

        # Check in current working directory
        if (Path.cwd() / p).exists():
            return (Path.cwd() / p).resolve()

        # Check in model directory (base_dir)
        if (self.base_dir / p).exists():
            return (self.base_dir / p).resolve()

        # Check fallbacks if provided
        if fallbacks:
            for fb in fallbacks:
                fb_p = Path(fb)
                if (Path.cwd() / fb_p).exists():
                    return (Path.cwd() / fb_p).resolve()
                if (self.base_dir / fb_p).exists():
                    return (self.base_dir / fb_p).resolve()

        # Fallback to model directory or cwd
        if self.base_dir != Path.cwd():
            return (self.base_dir / p).resolve()
        return (Path.cwd() / p).resolve()

    def _init_defaults(self) -> None:
        """Initialize default numerical solver, video output, and experiment metadata parameters."""
        Q_ = self.Q_
        self.p_dict.update({
            # Experiment metadata
            "experiment": self.experiment,
            "plot_name": self.experiment,
            "state_data": None,
            "layout_file": str(self.layout_file),
            "start_time": 0,

            # Video recording options
            "video_dt": None,
            "video_dpi": 120,
            "video_queue_size": 100,
            "video_resume_threshold": 50,
            "video_workers": None,

            # Solver parameters
            "solver": "monolithic",
            "t_end": Q_("1 kyr").to("seconds").magnitude,
            "dt_min": Q_("1 minute").to("seconds").magnitude,
            "dt_init": Q_("1 day").to("seconds").magnitude,
            "dt_max": Q_("1 year").to("seconds").magnitude,
            "tolerance": 1e-12,
            "dt_tolerance": 1e-5,

            # Environmental & Transport defaults
            "salinity": 0.0,
            "pressure": 1.0,
            "BT_solutes": True,

            # Monolithic Newton Settings
            "max_newton_iters": 12,
            "newton_tol": 1e-3,
            "newton_norm": "linf",
            "newton_target_optimal": 4,
            "newton_max_acceptable": 8,
            "use_numerical_jacobian": False,
            "blas_threads": None,
            "auto_refine_grid": True,
            "max_auto_refinements": 2,

            # External-process server mode
            "server_mode": False,
            "server_waits_for_steady_state": True,
            "server_waits_for": [],
            "server_returns": None,
            "server_socket": None,
            "server_timeout": None,
        })

    _PHYSICAL_PARAM_UNITS: dict[str, tuple[str, str]] = {
        # param_name: (canonical_unit, human_description)
        "t_end": ("seconds", "time unit, e.g. 's', 'day', 'yr', 'kyr'"),
        "dt_init": ("seconds", "time unit, e.g. 's', 'day', 'yr'"),
        "dt_min": ("seconds", "time unit, e.g. 's', 'minute', 'day'"),
        "dt_max": ("seconds", "time unit, e.g. 's', 'day', 'yr'"),
        "video_dt": ("seconds", "time unit, e.g. 's', 'yr', 'kyr'"),
        "max_depth": ("meter", "length unit, e.g. 'mm', 'cm', 'm'"),
        "display_length": ("meter", "length unit, e.g. 'mm', 'cm', 'm'"),
        "initial_spacing": ("meter", "length unit, e.g. 'mm', 'cm', 'm'"),
        "dx_min": ("meter", "length unit, e.g. 'mm', 'cm', 'm'"),
        "diffusive_boundary_layer": ("meter", "length unit, e.g. 'mm', 'cm', 'm'"),
        "dbl": ("meter", "length unit, e.g. 'mm', 'cm', 'm'"),
        "w": ("m/s", "velocity unit, e.g. 'cm/yr', 'm/s'"),
        "BT0": ("m^2/second", "diffusivity unit, e.g. 'cm^2/yr', 'm^2/s'"),
        "BT_depth": ("meter", "length unit, e.g. 'cm', 'm'"),
        "BT_attenuation": ("meter", "length unit, e.g. 'cm', 'm'"),
        "BI0": ("1/second", "rate unit, e.g. '1/yr', '1/s'"),
        "BI_depth": ("meter", "length unit, e.g. 'cm', 'm'"),
        "BI_attenuation": ("meter", "length unit, e.g. 'cm', 'm'"),
        "depth": ("meter", "length unit, e.g. 'cm', 'm'"),
        "attenuation": ("meter", "length unit, e.g. 'cm', 'm'"),
        "decay": ("meter", "length unit, e.g. 'cm', 'm'"),
        "z_decay": ("meter", "length unit, e.g. 'cm', 'm'"),
        "half_depth": ("meter", "length unit, e.g. 'cm', 'm'"),
        "z_half": ("meter", "length unit, e.g. 'cm', 'm'"),
        "compaction_timescale": ("seconds", "time unit, e.g. 'yr', 'kyr', 's'"),
        "pressure": ("bar", "pressure unit, e.g. 'bar', 'atm', 'dbar', 'MPa'"),
    }

    @staticmethod
    def _caller_location() -> tuple[str | None, int | None]:
        """Return ``(filename, lineno)`` of the first call frame outside ``mantis/model.py``."""
        import inspect

        this_file = os.path.abspath(__file__)
        frame = inspect.currentframe()
        try:
            while frame is not None:
                fname = os.path.abspath(frame.f_code.co_filename)
                if fname != this_file:
                    return frame.f_code.co_filename, frame.f_lineno
                frame = frame.f_back
        finally:
            del frame
        return None, None

    def _convert_value(self, val: Any, param_name: str | None = None) -> Any:
        Q_ = self.Q_
        if isinstance(val, (list, tuple)):
            converted = [self._convert_value(item) for item in val]
            return tuple(converted) if isinstance(val, tuple) else converted
        if isinstance(val, dict):
            return {k: self._convert_value(v, param_name=k) for k, v in val.items()}
        if param_name in self._PHYSICAL_PARAM_UNITS and isinstance(val, str):
            target_unit, unit_desc = self._PHYSICAL_PARAM_UNITS[param_name]
            try:
                q = Q_(val)
                if not hasattr(q, "dimensionality") or q.dimensionality != Q_(f"1 {target_unit}").dimensionality:
                    from mantis.errors import UnitParseError

                    caller_file, caller_line = self._caller_location()
                    raise UnitParseError(
                        f"Incompatible unit in '{val}' for '{param_name}' (expected {unit_desc}).",
                        file_path=caller_file,
                        line=caller_line,
                        context=f"configure({param_name}={val!r})",
                    )
                return q.to(target_unit).magnitude
            except Exception as exc:
                from mantis.errors import UnitParseError

                if isinstance(exc, UnitParseError):
                    raise
                caller_file, caller_line = self._caller_location()
                raise UnitParseError(
                    f"Invalid unit in '{val}' for '{param_name}' (expected {unit_desc}): {exc}",
                    file_path=caller_file,
                    line=caller_line,
                    context=f"configure({param_name}={val!r})",
                ) from exc
        if isinstance(val, str):
            try:
                q = Q_(val)
                if hasattr(q, "dimensionality"):
                    dim = q.dimensionality
                    if dim == Q_("1 second").dimensionality:
                        return q.to("seconds").magnitude
                    elif dim == Q_("1 meter").dimensionality:
                        return q.to("meter").magnitude
                    elif dim == Q_("1 m/s").dimensionality:
                        return q.to("m/s").magnitude
                    elif dim == Q_("1 m^2/s").dimensionality:
                        return q.to("m^2/second").magnitude
                    elif dim == Q_("1 / second").dimensionality:
                        return q.to("1/second").magnitude
                    elif dim == Q_("1 mol/m^3").dimensionality:
                        return q.to("mol/m^3").magnitude
                    elif dim == Q_("1 mol/(m^2 * second)").dimensionality:
                        return q.to("mol/(m^2 * second)").magnitude
                    elif dim == Q_("1 bar").dimensionality:
                        return q.to("bar").magnitude
                    elif q.dimensionless and not isinstance(q.magnitude, str):
                        return q.magnitude
            except Exception:
                pass
        elif hasattr(val, "dimensionality"):
            dim = val.dimensionality
            if dim == Q_("1 second").dimensionality:
                return val.to("seconds").magnitude
            elif dim == Q_("1 meter").dimensionality:
                return val.to("meter").magnitude
            elif dim == Q_("1 m/s").dimensionality:
                return val.to("m/s").magnitude
            elif dim == Q_("1 m^2/s").dimensionality:
                return val.to("m^2/second").magnitude
            elif dim == Q_("1 / second").dimensionality:
                return val.to("1/second").magnitude
            elif dim == Q_("1 mol/m^3").dimensionality:
                return val.to("mol/m^3").magnitude
            elif dim == Q_("1 mol/(m^2 * second)").dimensionality:
                return val.to("mol/(m^2 * second)").magnitude
            elif dim == Q_("1 bar").dimensionality:
                return val.to("bar").magnitude
            elif val.dimensionless:
                return val.to_base_units().magnitude
        return val

    def configure(self, **kwargs) -> DiageneticModel:
        """Set or override model configuration parameters with automatic physical unit handling.

        Accepts simulation options across grid geometry, physical transport, adaptive time-stepping,
        numerical solver convergence, and video recording. Any parameter passed with physical units
        (as a string such as ``'0.5 m'``, ``'10 kyr'``, or a Pint Quantity) is automatically detected
        and converted into canonical SI simulation units:

        - **Time**: converted to seconds (e.g. ``t_end='2 kyr'``, ``dt_max='1 year'``, ``dt_min='1 s'``)
        - **Length**: converted to meters (e.g. ``display_length='0.5 m'``, ``dbl='1 mm'``)
        - **Advection Velocity**: converted to m/s (e.g. ``w='0.2 cm/yr'``)
        - **Diffusion / Bioturbation**: converted to m²/s (e.g. ``BT0='4 cm^2/year'``)
        - **Irrigation Rate**: converted to 1/s (e.g. ``BI0='0.1 /year'``)
        - **Pressure**: converted to bar (e.g. ``pressure='50 bar'``, ``'1 atm'``, ``'500 dbar'``)
        - **Concentration**: converted to mol/m³ (e.g. ``'0.001 umol/cm^3'``)
        - **Flux**: converted to mol/(m²·s) (e.g. ``'1.2 mol/(m^2*yr)'``)

        Parameters
        ----------
        **kwargs : Any
            Named configuration parameters. Supported options include:

            **Grid & Domain Dimensions**
            * ``grid_setup`` (list of lists, default=``[[0.0, 0.5, 0.0001, 0.01]]``): Piecewise grid specification passed to ``make_grid_from_sections``.
            * ``display_length`` (float or str, optional): Vertical column depth shown in video frames and PDF plots.
            * ``max_depth`` (float or str, optional): Deprecated/ignored during ``setup()``; overwritten by ``float(mesh.faceCoordinates[-1])`` from ``grid_setup`` (default domain depth is ``0.5 m``).

            **Duration & Adaptive Timestepping**
            * ``t_end`` (float or str, default='1 kyr'): Total physical duration to simulate.
            * ``max_steps`` (int or None, default=None): Optional hard limit on total time steps.
            * ``dt_init`` (float or str, default='1 day'): Initial time step size.
            * ``dt_min`` (float or str, default='1 minute'): Minimum allowable time step size before aborting.
            * ``dt_max`` (float or str, default='1 year'): Maximum ceiling on adaptive time step expansion.
            * ``steady_state_tolerance`` or ``dt_tolerance`` (float, default=1e-5): Aliases setting the spatial-L2 RMS rate-of-change threshold in ``(mol/m^3)/yr`` to declare steady state (``dt``-independent, numerically equivalent to per-step spatial-L2 change at ``dt = 1 year``). Adaptive step-size growth is controlled by Newton iteration counts, not ``dt_tolerance``.

            **Transport & Environment**
            * ``temp`` (float, list, or np.ndarray, required): Sediment temperature in degrees Celsius (scalar, ``[T_top, T_bottom]``, or 1D array of length ``grid_points``). Must be explicitly configured.
            * ``salinity`` (float or str, required): Bottom-water salinity in PSU (e.g. ``35.0``, or ``0.0`` for freshwater; standalone ``diff_lib`` defaults to ``0.0``). Must be explicitly configured (either here or inside ``speciation['carbonate_system']``).
            * ``pressure`` (float or str, required): Total pressure at the SWI in bar (accepts unit strings like ``'50 bar'``, ``'1 atm'``, ``'500 dbar'``; standalone ``diff_lib`` defaults to ``1.0``). Must be explicitly configured (either here or inside ``speciation['carbonate_system']``).
            * ``w`` (float, str, or callable, default='0.2 cm/yr'): Sediment accumulation rate / burial velocity (scalar, unit string, or time-dependent callable ``w(t)``).
            * ``advection`` (float or str, default=0.0): External porewater advection velocity relative to burial.
            * ``phi`` (float, dict, or callable, optional): Porosity specification as a scalar, dict (``top``, ``bottom``/``inf``, ``half_depth``/``decay``, ``compaction_mode``, ``compaction_timescale``), or callable ``phi(z)`` / ``phi(z, t)``.
            * ``diffusive_boundary_layer`` or ``dbl`` (float or str, default=0.0): Thickness of stagnant boundary layer above SWI.
            * ``bioturbation`` (dict): Bulk biodiffusion parameterization, e.g. ``{'BT0': '4 cm^2/yr', 'depth': '10 cm', 'profile': 'exponential', 'solutes': True}``. Set ``'solutes': False`` to apply biodiffusion exclusively to solid/sorbed phases.
            * ``bioirrigation`` (dict): Solute flushing parameterization, e.g. ``{'BI0': '2 /yr', 'depth': '5 cm', 'profile': 'exponential'}``.
            * ``species_resolved_diffusion`` (bool, default=True): Enable species-resolved differential diffusion for lumped acid-base pools.
            * ``bc_overrides`` (dict, optional): Per-species boundary condition overrides.

            **Chemical, Thermodynamics & Solver Settings**
            * ``pH`` (float, optional): Fixed or master water-column pH.
            * ``carbonate_equilibrium_chemistry`` (dict, optional): Override configuration for seawater carbonate system thermodynamics.
            * ``isotopes`` (bool, default=True): Enable isotope tracking when defined in ``species.py``.
            * ``thermodynamics_file`` (str or Path, optional): Path to custom thermodynamic data module for bioenergetic reactions.
            * ``activity_model`` (str, optional): Aqueous activity model (``'ideal'``, ``'davies'``, or ``'b_dot'``).
            * ``dG_atp`` (float or str, optional): ATP synthesis free energy threshold for bioenergetic reactions.
            * ``state_data`` (str or Path, optional): Path to an ``.npz`` state file to restart from.
            * ``solver`` (str, default='monolithic'): Nonlinear solver engine (``'monolithic'``).
            * ``newton_tol`` (float, default=1e-3): Convergence tolerance for block Newton iterations.
            * ``newton_norm`` (str, default='linf'): Residual norm metric (``'linf'`` or ``'wrms'``).
            * ``max_newton_iters`` (int, default=12): Maximum Newton iterations per time step.
            * ``newton_target_optimal`` (int, default=4): Iterations target to trigger time step expansion.
            * ``newton_max_acceptable`` (int, default=8): Iterations threshold before time step reduction.
            * ``use_numerical_jacobian`` (bool, default=False): Fall back to finite-difference numerical Jacobian.
            * ``blas_threads`` (int or None, default=None): Max BLAS/LAPACK threads during linear solves (``None`` = auto policy).
            * ``check_reactant_coexistence`` (bool, default=True): Verify mutual exclusivity of designated reactants after the run.
            * ``auto_refine_grid`` (bool, default=True): Automatically refine ``grid_setup``, interpolate the state onto the new grid, and re-run when numerical reactant co-existence is detected.
            * ``max_auto_refinements`` (int, default=2): Maximum number of automatic grid refinement passes per ``run()``.
            * ``grid_diagnostics`` (bool, default=False): Force printing the post-simulation grid coarsening report even if cell savings are <= 35%.
            * ``save_report`` (bool, default=True): Automatically save simulation report files after ``run()``.
            * ``report_dir`` (str or Path, optional): Output directory for generated simulation reports.
            * ``verbose`` (bool, default=True): Enable diagnostic logging during setup and execution.

            **Live Video Recording**
            * ``video`` or ``video_dt`` (float, str, or None, default=None): Time interval between video frames (e.g. ``'10 yr'``).
            * ``video_dpi`` (int, default=120): Output resolution for generated video frames.
            * ``video_workers`` (int or None, optional): Background worker process count for rendering.
            * ``video_queue_size`` (int, default=100): Maximum buffered frames in the video queue.
            * ``video_resume_threshold`` (int, default=50): Occupancy threshold at which consumers proactively wake waiting producers.

            **Server / Lock-Step Coupling Mode**
            * ``server_mode`` (bool, default=False): Enable Unix-socket IPC lock-step coupling.
            * ``server_waits_for_steady_state`` (bool, default=False): Wait for steady state between IPC exchanges.
            * ``server_waits_for`` (list of str, optional): Input fields expected from the external client.
            * ``server_returns`` (list of str or None, optional): Output fields returned to the external client.
            * ``server_socket`` (str or None, optional): Unix domain socket path for IPC.
            * ``server_timeout`` (float or None, optional): Socket wait timeout [seconds].

        Returns
        -------
        DiageneticModel
            Self reference, enabling fluent chaining (e.g. ``model.configure(...).run()``).

        """
        self._user_configured_keys.update(kwargs.keys())
        _valid_configure_keys = {
            "experiment", "plot_name", "state_data", "layout_file", "start_time",
            "grid_setup", "display_length", "max_depth", "initial_spacing", "dx_min",
            "t_end", "max_steps", "dt_init", "dt_min", "dt_max",
            "steady_state_tolerance", "dt_tolerance", "tolerance",
            "temp", "salinity", "pressure", "w", "advection", "phi",
            "diffusive_boundary_layer", "dbl", "bioturbation", "bioirrigation",
            "BT0", "BT_depth", "BT_attenuation", "BT_profile", "BT_solutes",
            "BI0", "BI_depth", "BI_attenuation", "BI_profile",
            "species_resolved_diffusion", "bc_overrides",
            "pH", "carbonate_equilibrium_chemistry", "isotopes",
            "thermodynamics_file", "activity_model", "dG_atp",
            "solver", "newton_tol", "newton_norm", "newton_res_tol", "newton_line_search_norm",
            "max_newton_iters", "newton_target_optimal", "newton_max_acceptable",
            "use_numerical_jacobian", "blas_threads",
            "check_reactant_coexistence", "auto_refine_grid", "max_auto_refinements",
            "grid_diagnostics", "save_report", "report_dir",
            "verbose", "force_regen",
            "video", "video_dt", "video_dpi", "video_workers", "video_queue_size", "video_resume_threshold",
            "server_mode", "server_waits_for_steady_state", "server_waits_for",
            "server_returns", "server_socket", "server_timeout",
        }
        unknown_keys = sorted(set(kwargs.keys()) - _valid_configure_keys)
        if unknown_keys:
            import difflib

            typo_hints = []
            for uk in unknown_keys:
                matches = difflib.get_close_matches(uk, _valid_configure_keys, n=1, cutoff=0.8)
                if matches:
                    typo_hints.append(f"'{uk}' (did you mean '{matches[0]}'?)")
            if typo_hints:
                raise ValueError(
                    f"Likely typo in configure() parameter(s): {', '.join(typo_hints)}."
                )
        for key, val in kwargs.items():
            if key in ("video", "video_dt"):
                if str(val).lower() in ("none", "null", "false"):
                    self.p_dict["video_dt"] = None
                else:
                    self.p_dict["video_dt"] = self._convert_value(val, param_name="video_dt")
            elif key == "pH":
                self.p_dict["pH"] = float(val)
            elif key == "salinity":
                if isinstance(val, str):
                    s_clean = val.strip().lower().replace("psu", "").strip()
                    self.p_dict["salinity"] = float(s_clean)
                else:
                    self.p_dict["salinity"] = float(val)
            elif key == "pressure":
                self.p_dict["pressure"] = float(self._convert_value(val, param_name="pressure"))
            elif key in ("steady_state_tolerance", "dt_tolerance"):
                f_val = float(val)
                self.p_dict["steady_state_tolerance"] = f_val
                self.p_dict["dt_tolerance"] = f_val
            elif key == "check_reactant_coexistence":
                self.p_dict["check_reactant_coexistence"] = bool(val)
            elif key == "auto_refine_grid":
                self.p_dict["auto_refine_grid"] = bool(val)
            elif key == "max_auto_refinements":
                self.p_dict["max_auto_refinements"] = max(0, int(val))
            elif key == "grid_diagnostics":
                self.p_dict["grid_diagnostics"] = bool(val)
            elif key in ("diffusive_boundary_layer", "dbl"):
                if val is None or val == 0.0 or val == 0:
                    self.p_dict["diffusive_boundary_layer"] = 0.0
                    self.p_dict["dbl"] = 0.0
                else:
                    val_m = self._convert_value(val, param_name=key)
                    self.p_dict["diffusive_boundary_layer"] = float(val_m)
                    self.p_dict["dbl"] = float(val_m)
            elif key == "bioturbation" and isinstance(val, dict):
                unknown_bt = sorted(set(val.keys()) - {"BT0", "depth", "attenuation", "decay", "profile", "solutes"})
                if unknown_bt:
                    raise ValueError(f"Unknown bioturbation key(s): {unknown_bt}.")
                c_val = self._convert_value(val)
                if "BT0" in c_val:
                    self.p_dict["BT0"] = float(c_val["BT0"])
                if "depth" in c_val:
                    self.p_dict["BT_depth"] = float(c_val["depth"])
                if "attenuation" in c_val:
                    self.p_dict["BT_attenuation"] = float(c_val["attenuation"])
                if "decay" in c_val:
                    self.p_dict["BT_attenuation"] = float(c_val["decay"])
                if "profile" in c_val:
                    self.p_dict["BT_profile"] = str(c_val["profile"]).lower()
                if "solutes" in c_val:
                    self.p_dict["BT_solutes"] = bool(c_val["solutes"])
                self.p_dict["bioturbation"] = c_val
            elif key == "bioirrigation" and isinstance(val, dict):
                unknown_bi = sorted(set(val.keys()) - {"BI0", "depth", "attenuation", "decay", "profile"})
                if unknown_bi:
                    raise ValueError(f"Unknown bioirrigation key(s): {unknown_bi}.")
                c_val = self._convert_value(val)
                if "BI0" in c_val:
                    self.p_dict["BI0"] = float(c_val["BI0"])
                if "depth" in c_val:
                    self.p_dict["BI_depth"] = float(c_val["depth"])
                if "attenuation" in c_val:
                    self.p_dict["BI_attenuation"] = float(c_val["attenuation"])
                if "decay" in c_val:
                    self.p_dict["BI_attenuation"] = float(c_val["decay"])
                if "profile" in c_val:
                    self.p_dict["BI_profile"] = str(c_val["profile"]).lower()
                self.p_dict["bioirrigation"] = c_val
            elif key == "blas_threads":
                self.p_dict["blas_threads"] = normalize_blas_threads(val, param_name="blas_threads")
            elif key == "species_resolved_diffusion":
                self.p_dict["species_resolved_diffusion"] = bool(val)
            elif key == "w" and callable(val):
                self.p_dict["w"] = val
            elif key == "phi":
                if callable(val):
                    self.p_dict["phi"] = val
                elif isinstance(val, dict):
                    c_phi = self._convert_value(val)
                    if "compaction_mode" in c_phi and c_phi["compaction_mode"] is not None:
                        c_phi["compaction_mode"] = str(c_phi["compaction_mode"]).strip().lower()
                    self.p_dict["phi"] = c_phi
                else:
                    self.p_dict["phi"] = self._convert_value(val, param_name=key)
            elif key == "server_mode":
                self.p_dict["server_mode"] = bool(val)
            elif key == "server_waits_for_steady_state":
                self.p_dict["server_waits_for_steady_state"] = bool(val)
            elif key == "server_waits_for":
                self.p_dict["server_waits_for"] = [] if val is None else list(val)
            elif key == "server_returns":
                self.p_dict["server_returns"] = None if val is None else list(val)
            elif key == "server_socket":
                self.p_dict["server_socket"] = None if val is None else str(val)
            elif key == "server_timeout":
                self.p_dict["server_timeout"] = None if val is None else float(val)
            else:
                self.p_dict[key] = self._convert_value(val, param_name=key)

        self.mp.update(self.p_dict)
        return self

    def parse_cli_args(self, args: list[str] | None = None) -> None:
        """Parse CLI arguments if requested, supporting category inspection and option overrides."""
        cur_solver = self.p_dict.get("solver", "monolithic")
        cur_tol = self.p_dict.get("newton_tol", 1e-3)
        cur_jac = self.p_dict.get("use_numerical_jacobian", False)
        cur_max_iters = self.p_dict.get("max_newton_iters", 8)
        cur_norm = self.p_dict.get("newton_norm", "linf")
        cur_opt_iters = self.p_dict.get("newton_target_optimal", 4)
        cur_max_acc_iters = self.p_dict.get("newton_max_acceptable", 6)
        cur_blas_threads = self.p_dict.get("blas_threads", None)

        cur_video = self.p_dict.get("video_dt", "None")
        cur_dpi = self.p_dict.get("video_dpi", 120)

        cur_tend = self.p_dict.get("t_end", "None")
        cur_dtmax = self.p_dict.get("dt_max", "None")
        cur_dtinit = self.p_dict.get("dt_init", "None")
        cur_dtmin = self.p_dict.get("dt_min", "None")
        cur_max_depth = self.p_dict.get("max_depth", "None")
        cur_disp_len = self.p_dict.get("display_length", "None")

        cur_dt_tol = self.p_dict.get("dt_tolerance", 1e-5)
        cur_vqueue = self.p_dict.get("video_queue_size", 100)
        cur_vresume = self.p_dict.get("video_resume_threshold", 50)
        cur_vworkers = self.p_dict.get("video_workers", None)

        solver_section = [
            ("--solver <backend>", cur_solver, "Backend solver choice ('monolithic' or 'coupled')"),
            ("--solver-tol <float>", cur_tol, "Newton convergence tolerance (e.g. 1e-3)"),
            ("--numerical-jacobian", cur_jac, "Use finite-difference Jacobian instead of analytical Jacobian"),
            ("--max-newton-iters <int>", cur_max_iters, "Maximum Newton iterations allowed per timestep"),
            ("--newton-norm <choice>", cur_norm, "Residual norm formulation ('linf' or 'wrms')"),
            ("--newton-target-optimal <int>", cur_opt_iters, "Target Newton iterations for timestep expansion"),
            ("--newton-max-acceptable <int>", cur_max_acc_iters, "Max acceptable iterations before timestep reduction"),
            ("--dt-tolerance <float>", cur_dt_tol, "Adaptive timestep convergence tolerance (e.g. 1e-5)"),
            ("--blas-threads <int>", cur_blas_threads, "Max BLAS/LAPACK threads for linear solver (None = auto)"),
            ("--force-regen", False, "Force regeneration of equation system and analytical Jacobian"),
        ]

        video_section = [
            ("--video <interval>", cur_video, "Live video recording frame interval (e.g. '10 year', 'none')"),
            ("--video-dpi <int>", cur_dpi, "Resolution (DPI) of recorded video frames"),
            ("--video-queue-size <int>", cur_vqueue, "Maximum video frame render queue size"),
            ("--video-resume-threshold <int>", cur_vresume, "Video frame resume queue threshold"),
            ("--video-workers <int>", cur_vworkers, "Dedicated background worker count for video rendering"),
        ]

        run_section = [
            ("--t-end <duration>", f"{cur_tend} s" if isinstance(cur_tend, (int, float)) else str(cur_tend), "Total duration of simulation (e.g. '10 kyr')"),
            ("--dt-max <timestep>", f"{cur_dtmax} s" if isinstance(cur_dtmax, (int, float)) else str(cur_dtmax), "Maximum adaptive timestep cap (e.g. '1 year')"),
            ("--dt-init <timestep>", f"{cur_dtinit} s" if isinstance(cur_dtinit, (int, float)) else str(cur_dtinit), "Initial timestep size (e.g. '1 day')"),
            ("--dt-min <timestep>", f"{cur_dtmin} s" if isinstance(cur_dtmin, (int, float)) else str(cur_dtmin), "Minimum allowable timestep before aborting"),
            ("--max-depth <length>", f"{cur_max_depth} m" if isinstance(cur_max_depth, (int, float)) else str(cur_max_depth), "Total depth of sediment model column (e.g. '10 m')"),
            ("--display-length <length>", f"{cur_disp_len} m" if isinstance(cur_disp_len, (int, float)) else str(cur_disp_len), "Plotted column depth for video and PDF summaries"),
        ]

        parser = argparse.ArgumentParser(
            description=(
                f"MANTIS Diagenetic Model: {self.experiment}\n\n"
                "Interactive Category Query:\n"
                "  Passing category flags without arguments displays all configurable options and current defaults:\n"
                "    %(prog)s --solver        Show all solver options and current settings\n"
                "    %(prog)s --video         Show all video output options\n"
                "    %(prog)s --run           Show all time, grid, and domain options\n"
            ),
            formatter_class=argparse.RawDescriptionHelpFormatter,
            add_help=True,
        )

        # Solver options
        parser.add_argument(
            "--solver",
            nargs="?",
            const="__SHOW__",
            metavar="BACKEND",
            help="Solver backend: 'monolithic' or 'coupled' (or query section: pass flag with no value)",
        )
        parser.add_argument(
            "--solver-tol",
            "--newton-tol",
            nargs="?",
            const="__SHOW__",
            metavar="TOL",
            help=f"Newton convergence tolerance (default: {cur_tol})",
        )
        parser.add_argument(
            "--numerical-jacobian",
            action="store_true",
            help=f"Use finite-difference Jacobian instead of analytical Jacobian (default: {cur_jac})",
        )
        parser.add_argument(
            "--max-newton-iters",
            type=int,
            metavar="ITERS",
            help=f"Max Newton iterations per step (default: {cur_max_iters})",
        )
        parser.add_argument(
            "--newton-norm",
            choices=["linf", "wrms"],
            metavar="NORM",
            help=f"Residual norm metric: 'linf' or 'wrms' (default: {cur_norm})",
        )
        parser.add_argument(
            "--newton-target-optimal",
            type=int,
            metavar="ITERS",
            help=f"Target iterations for timestep expansion (default: {cur_opt_iters})",
        )
        parser.add_argument(
            "--newton-max-acceptable",
            type=int,
            metavar="ITERS",
            help=f"Max iterations before timestep reduction (default: {cur_max_acc_iters})",
        )
        parser.add_argument(
            "--dt-tolerance",
            type=float,
            metavar="TOL",
            help=f"Adaptive timestep tolerance (default: {cur_dt_tol})",
        )
        parser.add_argument(
            "--blas-threads",
            type=int,
            metavar="THREADS",
            help=f"Max BLAS/LAPACK threads for linear solver (default: {cur_blas_threads})",
        )
        parser.add_argument(
            "--force-regen",
            "--rebuild-equations",
            action="store_true",
            help="Force regeneration of equations and analytical Jacobian",
        )

        # Video options
        parser.add_argument(
            "--video",
            nargs="?",
            const="__SHOW__",
            metavar="INTERVAL",
            help="Live video recording interval, e.g. '10 year' or 'none' (or query section: pass flag with no value)",
        )
        parser.add_argument(
            "--video-dpi",
            nargs="?",
            const="__SHOW__",
            metavar="DPI",
            help=f"Video DPI resolution (default: {cur_dpi})",
        )
        parser.add_argument(
            "--video-queue-size",
            type=int,
            metavar="SIZE",
            help=f"Max video queue size (default: {cur_vqueue})",
        )
        parser.add_argument(
            "--video-resume-threshold",
            type=int,
            metavar="SIZE",
            help=f"Video queue resume threshold (default: {cur_vresume})",
        )
        parser.add_argument(
            "--video-workers",
            type=int,
            metavar="COUNT",
            help="Worker count for video encoding",
        )

        # Run / Domain options
        parser.add_argument(
            "--run",
            nargs="?",
            const="__SHOW__",
            metavar="SETTINGS",
            help="Query time and domain run settings (pass flag with no value)",
        )
        parser.add_argument(
            "--t-end",
            metavar="DURATION",
            help=f"Simulation duration, e.g. '10 kyr' (default: {cur_tend} s)",
        )
        parser.add_argument(
            "--dt-max",
            metavar="TIMESTEP",
            help=f"Maximum timestep, e.g. '1 year' (default: {cur_dtmax} s)",
        )
        parser.add_argument(
            "--dt-init",
            metavar="TIMESTEP",
            help=f"Initial timestep, e.g. '1 day' (default: {cur_dtinit} s)",
        )
        parser.add_argument(
            "--dt-min",
            metavar="TIMESTEP",
            help=f"Minimum timestep, e.g. '1 second' (default: {cur_dtmin} s)",
        )
        parser.add_argument(
            "--max-depth",
            metavar="LENGTH",
            help=f"Sediment column depth, e.g. '10 m' (default: {cur_max_depth} m)",
        )
        parser.add_argument(
            "--display-length",
            metavar="LENGTH",
            help=f"Plotted display depth, e.g. '0.5 m' (default: {cur_disp_len} m)",
        )
        parser.add_argument(
            "--server-socket",
            "--socket",
            dest="server_socket",
            metavar="PATH",
            help="Unix domain socket path for server mode",
        )

        parsed, _ = parser.parse_known_args(args)

        # Check section queries first
        def _print_section(title: str, rows: list[tuple[str, Any, str]]) -> None:
            print(f"\n[{self.experiment}] {title}:")
            for flag, cur_val, desc in rows:
                print(f"  {flag:<30} : {str(cur_val):<12} ({desc})")
            print()

        show_solver = parsed.solver in ("__SHOW__", "help", "?", "show") or parsed.solver_tol == "__SHOW__"
        show_video = parsed.video in ("__SHOW__", "help", "?", "show") or parsed.video_dpi == "__SHOW__"
        show_run = parsed.run in ("__SHOW__", "help", "?", "show")

        if show_solver or show_video or show_run:
            if show_solver:
                _print_section("Solver Configuration & Configurable Options", solver_section)
            if show_video:
                _print_section("Video Output Configuration & Configurable Options", video_section)
            if show_run:
                _print_section("Simulation Time & Domain Configuration & Configurable Options", run_section)
            sys.exit(0)

        # Apply solver overrides
        if parsed.solver is not None:
            if parsed.solver in ("monolithic", "coupled"):
                self.p_dict["solver"] = parsed.solver
            else:
                parser.error(f"argument --solver: invalid choice: '{parsed.solver}' (choose from 'monolithic', 'coupled')")

        if parsed.solver_tol is not None:
            self.p_dict["newton_tol"] = float(parsed.solver_tol)
        if parsed.numerical_jacobian:
            self.p_dict["use_numerical_jacobian"] = True
            self._user_configured_keys.add("use_numerical_jacobian")
        if parsed.max_newton_iters is not None:
            self.p_dict["max_newton_iters"] = parsed.max_newton_iters
        if parsed.newton_norm is not None:
            self.p_dict["newton_norm"] = parsed.newton_norm
        if parsed.newton_target_optimal is not None:
            self.p_dict["newton_target_optimal"] = parsed.newton_target_optimal
        if parsed.newton_max_acceptable is not None:
            self.p_dict["newton_max_acceptable"] = parsed.newton_max_acceptable
        if parsed.dt_tolerance is not None:
            self.configure(dt_tolerance=parsed.dt_tolerance)
        if parsed.blas_threads is not None:
            self.configure(blas_threads=parsed.blas_threads)
        if parsed.force_regen:
            self.p_dict["force_regen"] = True

        # Apply video overrides
        if parsed.video is not None:
            self.p_dict["video_dt"] = None if parsed.video.lower() in ("none", "null", "false") else parsed.video
        if parsed.video_dpi is not None:
            self.p_dict["video_dpi"] = int(parsed.video_dpi)
        if parsed.video_queue_size is not None:
            self.p_dict["video_queue_size"] = int(parsed.video_queue_size)
        if parsed.video_resume_threshold is not None:
            self.p_dict["video_resume_threshold"] = int(parsed.video_resume_threshold)
        if parsed.video_workers is not None:
            self.p_dict["video_workers"] = int(parsed.video_workers)

        # Apply run / domain overrides
        if parsed.t_end is not None:
            self.configure(t_end=parsed.t_end)
        if parsed.dt_max is not None:
            self.configure(dt_max=parsed.dt_max)
        if parsed.dt_init is not None:
            self.configure(dt_init=parsed.dt_init)
        if parsed.dt_min is not None:
            self.configure(dt_min=parsed.dt_min)
        if parsed.max_depth is not None:
            self.configure(max_depth=parsed.max_depth)
        if parsed.display_length is not None:
            self.configure(display_length=parsed.display_length)
        if parsed.server_socket is not None:
            self.configure(server_socket=parsed.server_socket)

    def _load_species_definitions(self) -> dict[str, Any]:
        """Load and parse the species definitions dictionary from species.py."""
        if not self.species_file.exists():
            self._exit_with_missing_file_error(self._orig_species, "species definitions file")
        spec = importlib.util.spec_from_file_location("species_mod", self.species_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load species file: {self.species_file}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "species") or not isinstance(mod.species, dict):
            raise ValueError(f"Species file {self.species_file} must define a 'species' dictionary.")
        self._species_mod = mod
        return mod.species

    @property
    def is_diffusion_only(self) -> bool:
        """Determines if the simulation is purely diffusive without diagenetic reactions."""
        if self._orig_reactions is None or self.reactions_file is None:
            return True
        if hasattr(self, "_raw_reactions") and len(self._raw_reactions) == 0:
            return True
        if self.reactions_file.exists():
            try:
                with open(self.reactions_file) as f:
                    rxn_tree = ast.parse(f.read())
                for node in rxn_tree.body:
                    if isinstance(node, ast.Assign):
                        for target in node.targets:
                            if (
                                isinstance(target, ast.Name)
                                and target.id == "reactions"
                                and isinstance(node.value, (ast.List, ast.Tuple))
                                and len(node.value.elts) == 0
                            ):
                                return True
            except Exception:
                pass
        return False

    def check_requires_ph(self, species_defs: dict[str, Any], speciation_defs: dict[str, Any]) -> tuple[bool, str]:
        """Detect whether the chemical model (species, speciation, reactions, or kinetic constants) requires pH."""
        ph_re = re.compile(r"\b(pH|Hplus|H\+)\b")

        # 1. Species definitions (skip auto-synthesized placeholder entries from carbonate_system)
        for sp_name, meta in species_defs.items():
            if isinstance(meta, dict) and meta.get("_auto_synthesized", False):
                continue
            if sp_name in ("Hplus", "H+", "pH"):
                return True, f"species '{sp_name}' is defined"
            if isinstance(meta, dict):
                formula = meta.get("formula", "")
                if formula in ("H+", "Hplus"):
                    return True, f"species '{sp_name}' has formula '{formula}'"
                for field in ("fraction", "partition"):
                    val = meta.get(field)
                    if isinstance(val, str) and ph_re.search(val):
                        return True, f"species '{sp_name}' {field} expression '{val}'"
                    elif isinstance(val, dict):
                        for pk, pv in val.items():
                            if isinstance(pv, str) and ph_re.search(pv):
                                return True, f"species '{sp_name}' {field}.{pk} expression '{pv}'"

        # 2. Speciation definitions
        if isinstance(speciation_defs, dict):
            for sys_name, sys_cfg in speciation_defs.items():
                if not isinstance(sys_cfg, dict):
                    continue
                for sub_k, sub_v in sys_cfg.get("species", {}).items():
                    if isinstance(sub_v, dict) and isinstance(sub_v.get("fraction"), str) and ph_re.search(sub_v["fraction"]):
                        return True, f"speciation '{sys_name}.{sub_k}' fraction expression"
                for f_k, f_expr in sys_cfg.get("fractions", {}).items():
                    if isinstance(f_expr, str) and ph_re.search(f_expr):
                        return True, f"speciation '{sys_name}' partition fraction '{f_k}'"

        # 3. Kinetic constants file
        if hasattr(self, "constants_file") and self.constants_file and self.constants_file.exists():
            try:
                with open(self.constants_file) as f:
                    const_tree = ast.parse(f.read())
                for node in const_tree.body:
                    if isinstance(node, ast.Assign):
                        for target in node.targets:
                            if isinstance(target, ast.Name) and target.id == "kinetic_constants":
                                for sub in ast.walk(node.value):
                                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in ("pH", "Hplus"):
                                        return True, f"kinetic_constants uses variable '{sub.id}'"
                                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and ph_re.search(sub.value):
                                        return True, f"kinetic_constants references '{sub.value}'"
                    if isinstance(node, ast.FunctionDef) and node.name == "get_reaction_constants":
                        for stmt in node.body:
                            for sub in ast.walk(stmt):
                                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in ("pH", "Hplus"):
                                    return True, f"get_reaction_constants uses variable '{sub.id}'"
                                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and ph_re.search(sub.value):
                                    return True, f"get_reaction_constants references '{sub.value}'"
            except Exception:
                pass

        # 4. Reactions file (ignore H+ used purely for stoichiometric balance in general_kinetic 'reaction' strings)
        if hasattr(self, "reactions_file") and self.reactions_file and self.reactions_file.exists():
            try:
                with open(self.reactions_file) as f:
                    rxn_tree = ast.parse(f.read())
                for node in rxn_tree.body:
                    if isinstance(node, ast.Assign):
                        for target in node.targets:
                            if not isinstance(target, ast.Name):
                                continue
                            if target.id == "limiters":
                                for sub in ast.walk(node.value):
                                    if isinstance(sub, ast.Name) and sub.id in ("pH", "Hplus"):
                                        return True, f"limiters reference '{sub.id}'"
                                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and ph_re.search(sub.value):
                                        return True, f"limiters reference '{sub.value}'"
                            elif target.id == "reactions" and isinstance(node.value, (ast.List, ast.Tuple)):
                                for elt in node.value.elts:
                                    if not isinstance(elt, ast.Dict):
                                        continue
                                    kv: dict[str, ast.expr] = {}
                                    for k_node, v_node in zip(elt.keys, elt.values, strict=False):
                                        if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                                            kv[k_node.value] = v_node
                                    rxn_str_val = ""
                                    if "reaction" in kv and isinstance(kv["reaction"], ast.Constant) and isinstance(kv["reaction"].value, str):
                                        rxn_str_val = kv["reaction"].value
                                    rxn_type_val = ""
                                    if "type" in kv and isinstance(kv["type"], ast.Constant) and isinstance(kv["type"].value, str):
                                        rxn_type_val = kv["type"].value
                                    is_rev_sat = (
                                        "<->" in rxn_str_val
                                        or "<=>" in rxn_str_val
                                        or rxn_type_val in ("reversible_saturation", "reversible_equilibrium")
                                        or ("k_value_name" in kv and isinstance(kv["k_value_name"], ast.Dict))
                                    )
                                    for k_str, v_node in kv.items():
                                        # Only check 'reaction' string for H+ in reversible saturation (omega denominator)
                                        if k_str == "reaction" and not is_rev_sat:
                                            continue
                                        for sub in ast.walk(v_node):
                                            if isinstance(sub, ast.Name) and sub.id in ("pH", "Hplus"):
                                                return True, f"reactions file references '{sub.id}'"
                                            if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and ph_re.search(sub.value):
                                                return True, f"reactions file references '{sub.value}'"
                            elif target.id == "reactions":
                                for sub in ast.walk(node.value):
                                    if isinstance(sub, ast.Name) and sub.id in ("pH", "Hplus"):
                                        return True, f"reactions file references '{sub.id}'"
                                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and ph_re.search(sub.value):
                                        return True, f"reactions file references '{sub.value}'"
            except Exception:
                pass

        return False, "no reactions or species depend on pH or Hplus"

    def classify_jacobian_strategy(self) -> tuple[bool, str]:
        """Classify whether the model requires the vectorized numerical Jacobian or analytical Jacobian.

        Forces ``requires_numerical = True`` when any of the following apply:

        - Procedural speciation hooks or dynamically coupled speciation fractions
          (including nonlinear self-sorption depending on its own parent species
          when reactions are present).
        - Dynamic carbonate equilibrium coupled to mineral saturation states.
        - Bioenergetic (Jin-Bethke) reactions.
        - Reactions using ``isotope_backflux``.
        - Limiters or inhibitors that couple two or more species, apply
          nonlinear math functions (e.g. ``exp``, ``log``, ``where``, ``tanh``,
          ``erf``) to species concentrations, or depend on species concentrations
          in zero-order reactions.

        Returns
        -------
        tuple of (bool, str)
            ``(requires_numerical, rationale)``
        """
        species_defs = getattr(self.mp, "species_defs", {})
        speciation_defs = getattr(self.mp, "speciation", {})
        transport_species = {
            name for name, meta in species_defs.items()
            if isinstance(meta, dict) and meta.get("include", True)
        }

        # 1. Procedural speciation hooks (e.g. Du 2023 iron speciation)
        if (
            self.p_dict.get("enable_iron_speciation", False)
            or "beta_FeHS" in self.p_dict
            or hasattr(self.mp, "beta_FeHS")
            or getattr(self.mp, "enable_iron_speciation", False)
        ):
            return True, "coupled non-linear iron speciation (enable_iron_speciation/beta_FeHS)"

        # 2. Check speciation systems for cross-species dependencies
        is_carb_cfg = (
            getattr(self.mp, "is_carbonate", False)
            or "carbonate_equilibrium_chemistry" in self.p_dict
            or ("TA" in transport_species and "DIC" in transport_species)
        )
        has_rxns = len(getattr(self, "_raw_reactions", [])) > 0
        sub_to_parents: dict[str, set[str]] = {}
        for sp_k, sp_v in species_defs.items():
            if not isinstance(sp_v, dict):
                continue
            parent_raw = sp_v.get("equilibrium_of") or sp_v.get("alias_of")
            if parent_raw:
                parent_name = str(parent_raw).split(".", 1)[0]
                if parent_name in transport_species:
                    sub_to_parents.setdefault(sp_k, set()).add(parent_name)
                    sub_to_parents.setdefault(f"{sp_k.lower()}_frac", set()).add(parent_name)
        if is_carb_cfg:
            carb_parents = {"DIC", "TA"} & transport_species
            if carb_parents:
                for tok in ("pH", "Hplus", "OH", "CO2", "HCO3", "CO3"):
                    sub_to_parents.setdefault(tok, set()).update(carb_parents)

        for sys_name, sys_cfg in speciation_defs.items():
            primary = sys_cfg.get("primary") or sys_cfg.get("parent")
            parent_names = set()
            if isinstance(primary, str):
                parent_names.add(primary)
            elif isinstance(primary, dict):
                parent_names.update(primary.values())
            elif isinstance(primary, (list, tuple)):
                parent_names.update(primary)

            # Check sub-species fractions
            sub_species = sys_cfg.get("species", {})
            if isinstance(sub_species, dict):
                for sp_k, sp_v in sub_species.items():
                    if isinstance(sp_v, dict):
                        frac_expr = sp_v.get("fraction", "")
                        if isinstance(frac_expr, str):
                            for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", frac_expr):
                                if tok in transport_species and (tok not in parent_names or has_rxns):
                                    return True, f"speciation '{sys_name}.{sp_k}' dynamically couples transport species '{tok}'"
                                dep_parents = sub_to_parents.get(tok)
                                if dep_parents and ((dep_parents - parent_names) or (has_rxns and (dep_parents & parent_names))):
                                    return True, f"speciation '{sys_name}.{sp_k}' dynamically couples '{tok}'"

            # Check phase partition fractions
            fractions = sys_cfg.get("fractions", {})
            if isinstance(fractions, dict):
                for f_k, f_expr in fractions.items():
                    if isinstance(f_expr, str):
                        for tsp in transport_species:
                            if tsp not in parent_names and re.search(r'\b' + re.escape(tsp) + r'\b', f_expr):
                                return True, f"phase partition '{sys_name}.{f_k}' dynamically couples transport species '{tsp}'"
                            if has_rxns and tsp in parent_names and re.search(r'\b' + re.escape(tsp) + r'\b', f_expr):
                                return True, f"nonlinear self-sorption partition '{sys_name}.{f_k}' depends on '{tsp}'"
                        if is_carb_cfg and (re.search(r'\bpH\b', f_expr) or re.search(r'\bHplus\b', f_expr)):
                            return True, f"phase partition '{sys_name}.{f_k}' depends on dynamic carbonate pH"

        # 3. Dynamic carbonate chemistry coupling to mineral saturation
        is_carbonate = getattr(self.mp, "is_carbonate", False) or "carbonate_equilibrium_chemistry" in self.p_dict
        has_ta_dic = "TA" in transport_species and "DIC" in transport_species
        if is_carbonate and has_ta_dic:
            carb_builtins = {"CO2", "H2CO3", "HCO3", "CO3", "Hplus", "OH", "pH"}
            has_non_carb_ta = False
            non_carb_species = []
            for sp_k, sp_v in species_defs.items():
                if not isinstance(sp_v, dict) or sp_k in carb_builtins or "isotope_of" in sp_v:
                    continue
                inc_v = sp_v.get("include_in_TA", sp_v.get("include_in_ta"))
                if inc_v is not None:
                    try:
                        if float(inc_v) != 0.0:
                            has_non_carb_ta = True
                            non_carb_species.append(sp_k)
                    except (TypeError, ValueError):
                        pass

            # Check if reactions contain mineral saturation
            # (reversible_equilibrium has an exact analytical Jacobian and does not force numerical Jacobian)
            _rev_eq_keys = ("rate", "pK_eq", "K_eq", "forward", "backward")
            has_saturation = False
            sat_rxn_name = ""
            for r in getattr(self, "_raw_reactions", []):
                rtype = r.get("type", "")
                rname = r.get("reaction_name", "")
                rname_low = rname.lower()
                rstr = r.get("reaction", "")
                rk = r.get("k_value_name")
                is_rev_eq = rtype == "reversible_equilibrium" or (
                    ("<->" in rstr or "<=>" in rstr)
                    and isinstance(rk, dict)
                    and any(k in rk for k in _rev_eq_keys)
                )
                if is_rev_eq:
                    continue
                if (
                    rtype == "reversible_saturation"
                    or "<->" in rstr
                    or "<=>" in rstr
                    or isinstance(rk, dict)
                    or "saturation" in rname_low
                    or "caco3" in rname_low
                    or "fes_precip" in rname_low
                    or "fes_diss" in rname_low
                ):
                    has_saturation = True
                    sat_rxn_name = rname
                    break

            if has_non_carb_ta and has_saturation:
                return True, f"non-carbonate alkalinity ({', '.join(non_carb_species)}) coupled to carbonate equilibrium and mineral saturation ({sat_rxn_name})"
            if has_saturation:
                return True, f"dynamic carbonate equilibrium coupled to mineral saturation ({sat_rxn_name})"

        # 4. Inspect active limiters, bioenergetic reactions, and zero-order reactions
        lim_file = getattr(self, "limiters_file", None)
        if lim_file is not None and lim_file.exists():
            return (
                True,
                "external limiters.py cannot be analytically differentiated",
            )
        raw_limiters = getattr(self.mp, "limiters", {}) or {}
        raw_reactions = getattr(self, "_raw_reactions", []) or []
        for r in raw_reactions:
            if not isinstance(r, dict):
                continue
            rname = r.get("reaction_name", "<unnamed>")
            if r.get("bioenergetics") is not None:
                return (
                    True,
                    f"bioenergetic reaction '{rname}' (Jin-Bethke thermodynamic coupling)",
                )
            if r.get("isotope_backflux") is not None:
                return (
                    True,
                    f"reaction '{rname}' uses isotope_backflux coupling",
                )
        if isinstance(raw_limiters, dict) and raw_reactions:
            nonlinear_funcs = {
                "exp", "log", "log10", "log2", "log1p", "expm1",
                "where", "tanh", "sinh", "cosh", "clip", "power", "pow",
                "erf", "erfc",
            }

            def _extract_limiter_names(val: Any) -> list[str]:
                names: list[str] = []
                if isinstance(val, str):
                    names.append(val)
                elif isinstance(val, (list, tuple)):
                    for item in val:
                        if isinstance(item, str):
                            names.append(item)
                elif isinstance(val, dict):
                    for item in val.values():
                        if isinstance(item, str):
                            names.append(item)
                return names

            def _resolve_limiter_key(name: str) -> str | None:
                if name in raw_limiters:
                    return name
                for suffix in ("_implicit", "_explicit", "_inhibit", "_inhib"):
                    if name.endswith(suffix):
                        base = name[: -len(suffix)]
                        if base in raw_limiters:
                            return base
                return None

            def _inspect_limiter_expr(expr_src: str) -> tuple[set[str], set[str]]:
                ref_species: set[str] = set()
                nonlin_calls: set[str] = set()
                try:
                    tree = ast.parse(expr_src, mode="eval")
                except SyntaxError:
                    return ref_species, nonlin_calls
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Attribute)
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "c"
                    ):
                        ref_species.add(node.attr)
                    elif isinstance(node, ast.Call):
                        fn_name = None
                        if isinstance(node.func, ast.Name):
                            fn_name = node.func.id
                        elif isinstance(node.func, ast.Attribute):
                            fn_name = node.func.attr
                        if fn_name in nonlinear_funcs:
                            nonlin_calls.add(fn_name)
                return ref_species, nonlin_calls

            inspected_cache: dict[str, tuple[set[str], set[str]]] = {}
            for r in raw_reactions:
                if not isinstance(r, dict):
                    continue
                rxn_lim_names = _extract_limiter_names(r.get("limiters")) + _extract_limiter_names(
                    r.get("inhibitors")
                )
                rxn_order = r.get("reaction_order", r.get("order"))
                if rxn_order is not None:
                    is_zero_order = int(rxn_order) == 0
                elif "reactants_in_rate" in r:
                    is_zero_order = not bool(r["reactants_in_rate"])
                elif "order_from_reactants" in r:
                    is_zero_order = not bool(r["order_from_reactants"])
                else:
                    is_zero_order = False

                zero_order_sp_lims: list[str] = []
                for lname in rxn_lim_names:
                    lkey = _resolve_limiter_key(lname)
                    if lkey is None:
                        continue
                    if lkey not in inspected_cache:
                        expr_val = raw_limiters.get(lkey, "")
                        inspected_cache[lkey] = (
                            _inspect_limiter_expr(expr_val)
                            if isinstance(expr_val, str)
                            else (set(), set())
                        )
                    ref_sp, nonlin_calls = inspected_cache[lkey]
                    if len(ref_sp) >= 2:
                        return (
                            True,
                            f"limiter '{lkey}' couples multiple species ({', '.join(sorted(ref_sp))})",
                        )
                    if ref_sp and nonlin_calls:
                        return (
                            True,
                            f"non-linear limiter '{lkey}' applies {', '.join(sorted(nonlin_calls))} to species concentrations",
                        )
                    if is_zero_order and ref_sp:
                        zero_order_sp_lims.append(lkey)
                    elif ref_sp and parse_monod_limiter(raw_limiters.get(lkey, "")) is None:
                        return (
                            True,
                            f"non-standard limiter '{lkey}' is not a simple Monod form 1/(C + K)",
                        )

                if zero_order_sp_lims:
                    rname = r.get("reaction_name", "<unnamed>")
                    return (
                        True,
                        f"zero-order reaction '{rname}' uses species-dependent limiter(s) ({', '.join(zero_order_sp_lims)})",
                    )

        # 5. Otherwise, all speciation fractions are static scalars (fixed pH, constant Kd)
        return False, "all speciation fractions are static scalars / uncoupled (analytical Jacobian is mathematically exact)"

    def _check_second_order_reactant_limiters(
        self, raw_rc_dict: dict[str, Any] | None
    ) -> None:
        """Warn when a genuinely second-order reaction uses a reactant-based limiter."""
        raw_reactions = getattr(self, "_raw_reactions", []) or []
        raw_limiters = getattr(self.mp, "limiters", {}) or {}
        if not raw_reactions or not isinstance(raw_limiters, dict) or not raw_limiters:
            return

        species_defs = getattr(self.mp, "species_defs", {}) or {}
        speciation_defs = getattr(self.mp, "speciation", {}) or {}
        is_carb = bool(getattr(self.mp, "is_carbonate", False))
        try:
            chem_table = SpeciesChemicalTable(
                species_defs, speciation_defs, is_carbonate=is_carb
            )
        except Exception:
            chem_table = None

        ureg = getattr(self, "ureg", None) or pint.UnitRegistry()

        def _is_bimolecular_k(k_name: Any, explicit_order_2: bool) -> bool:
            if explicit_order_2:
                return True
            if not isinstance(k_name, str) or not isinstance(raw_rc_dict, dict):
                return False
            raw_val = raw_rc_dict.get(k_name)
            if not isinstance(raw_val, str):
                return False
            try:
                q = ureg.Quantity(raw_val)
                dim_sub = q.dimensionality.get("[substance]", 0)
                return bool(float(dim_sub) < 0.0) if not isinstance(dim_sub, complex) else False
            except Exception:
                return False

        for r in raw_reactions:
            if not isinstance(r, dict):
                continue
            rname = r.get("reaction_name", "<unnamed>")
            rtype = r.get("type", "")
            rstr = r.get("reaction", "")
            if (
                r.get("bioenergetics") is not None
                or rtype in ("reversible_equilibrium", "reversible_saturation")
                or "<->" in rstr
                or "<=>" in rstr
            ):
                continue

            lim_names = r.get("limiters")
            if not lim_names:
                continue
            if isinstance(lim_names, str):
                lim_list = [lim_names]
            elif isinstance(lim_names, (list, tuple)):
                lim_list = [x for x in lim_names if isinstance(x, str)]
            elif isinstance(lim_names, dict):
                lim_list = [x for x in lim_names.values() if isinstance(x, str)]
            else:
                continue
            if not lim_list:
                continue

            try:
                parsed = parse_reaction_string(rstr)
                lhs_terms = parsed.reactants
            except Exception:
                continue

            rxn_order_raw = r.get("reaction_order", r.get("order"))
            explicit_order_2 = False
            if rxn_order_raw is not None:
                rxn_order = int(rxn_order_raw)
                explicit_order_2 = rxn_order == 2
            elif "reactants_in_rate" in r:
                rxn_order = 2 if r["reactants_in_rate"] else 0
            elif "order_from_reactants" in r:
                rxn_order = 2 if r["order_from_reactants"] else 0
            else:
                rxn_order = 1 if len(lhs_terms) == 1 else 2

            if rxn_order != 2:
                continue

            k_name = r.get("k_value_name")
            if not _is_bimolecular_k(k_name, explicit_order_2):
                continue

            reactant_parents: set[str] = set()
            for _coeff, tok in lhs_terms:
                if chem_table is not None:
                    try:
                        info = chem_table.resolve_token(tok, r.get("dynamic_vars"))
                        reactant_parents.add(info.name)
                        if info.transport_parent:
                            reactant_parents.add(info.transport_parent)
                        continue
                    except Exception:
                        pass
                reactant_parents.add(tok)

            for lname in lim_list:
                resolved = _resolve_limiter_def(raw_limiters, lname)
                if resolved is None:
                    continue
                _base_key, expr_src = resolved
                try:
                    tree = ast.parse(expr_src.strip().strip("'\""), mode="eval")
                except SyntaxError:
                    continue
                ref_species: list[str] = []
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Attribute)
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "c"
                    ):
                        sp_ref = node.attr
                        if sp_ref not in ref_species:
                            ref_species.append(sp_ref)
                for sp_ref in ref_species:
                    sp_parent = sp_ref
                    if chem_table is not None and sp_ref in chem_table.entries:
                        sp_parent = chem_table.entries[sp_ref].transport_parent or sp_ref
                    if sp_ref in reactant_parents or sp_parent in reactant_parents:
                        msg = (
                            f"Second-order reaction '{rname}' (k='{k_name}') has limiter "
                            f"'{lname}' depending on reactant '{sp_ref}'. Multiplying a "
                            f"bimolecular rate constant by an implicit Monod limiter "
                            f"1/({sp_ref} + K) reduces the effective order to first-order, "
                            f"introduces a dimensional mismatch, and inflates stiffness by "
                            f"1/K at low [{sp_ref}]. Consider removing the limiter or using "
                            f"a first-order rate constant."
                        )
                        warnings.warn(msg, UserWarning, stacklevel=2)
                        print(f"[MANTIS WARNING] {msg}")

    def _resolve_salinity_and_pressure(
        self, carb_cfg: Any, is_carbonate: bool
    ) -> tuple[float, float]:
        """Resolve bottom-water salinity (PSU) and SWI pressure (bar) with user > carbonate > default precedence."""
        if "salinity" in self._user_configured_keys and self.p_dict.get("salinity") is not None:
            sal_val = float(self.p_dict["salinity"])
        elif is_carbonate and isinstance(carb_cfg, dict) and carb_cfg.get("salinity") is not None:
            raw_sal = carb_cfg["salinity"]
            if isinstance(raw_sal, str):
                sal_val = float(raw_sal.strip().lower().replace("psu", "").strip())
            else:
                sal_val = float(raw_sal)
        else:
            sal_val = float(self.p_dict.get("salinity", 0.0))

        if "pressure" in self._user_configured_keys and self.p_dict.get("pressure") is not None:
            p0_bar = float(self.p_dict["pressure"])
        elif is_carbonate and isinstance(carb_cfg, dict) and carb_cfg.get("pressure") is not None:
            p0_bar = float(self._convert_value(carb_cfg["pressure"], param_name="pressure"))
        else:
            p0_bar = float(self.p_dict.get("pressure", 1.0))

        return sal_val, p0_bar

    def setup(self) -> tuple[data_container, data_container, data_container, list[str], np.ndarray, data_container, Any]:
        """Assemble grid, species variables, transport coefficients, and reaction equations.

        Initializes carbonate thermodynamics, acid-base presets, bioenergetic
        thermodynamics, prescribed or age-coupled compaction, species-resolved
        diffusion defaults, Peclet number diagnostics, and server-mode IPC
        specifications. Calls ``sys.exit(1)`` on missing required files, missing
        ``temp``/``salinity``/``pressure``, missing ``bc_top`` definitions,
        over/underdefined carbonate systems, or missing required ``pH``.

        Returns
        -------
        tuple
            7-tuple ``(mp, c, k, species_transport, z, D_mol, diagenetic_reactions)``.
        """
        self.validate_simulation_files()
        self.mp.update(self.p_dict)
        self.mp._caller_dir = str(self.base_dir)

        # Fallback defaults for geometry if not specified by user configuration
        if not hasattr(self.mp, "grid_setup") or self.mp.grid_setup is None:
            self.mp.grid_setup = [
                [0.0, 0.5, 0.0001, 0.01],
            ]

        # Fallback defaults for environmental and transport parameters
        if not hasattr(self.mp, "w"):
            self.mp.w = self.Q_("0.2 cm/yr").to("m/s").magnitude
        if not hasattr(self.mp, "advection"):
            self.mp.advection = 0.0
        if not hasattr(self.mp, "phi"):
            self.mp.phi = 0.8
        if not hasattr(self.mp, "BT0"):
            self.mp.BT0 = 0.0
        if not hasattr(self.mp, "BT_depth"):
            self.mp.BT_depth = self.Q_("7.6 cm").to("meter").magnitude
        if not hasattr(self.mp, "BT_attenuation"):
            self.mp.BT_attenuation = self.Q_("2 cm").to("meter").magnitude
        if not hasattr(self.mp, "BI0"):
            self.mp.BI0 = 0.0
        if not hasattr(self.mp, "BI_depth"):
            self.mp.BI_depth = 0.0
        if not hasattr(self.mp, "isotopes"):
            self.mp.isotopes = True
        if not hasattr(self.mp, "BT_solutes"):
            self.mp.BT_solutes = True

        # 1. Parse species definitions & isotope standards
        raw_species = self._load_species_definitions()
        raw_stds = getattr(self._species_mod, "isotope_standards", {})
        raw_speciation = getattr(self._species_mod, "speciation", None)
        module_ph = getattr(self._species_mod, "pH", None)

        from mantis.species_parser import (
            get_l_mass,
            parse_and_validate_species_dict,
            validate_and_normalize_speciation,
        )
        species_defs, self._parsed_bc_map, iso_stds = parse_and_validate_species_dict(
            raw_species, raw_stds, ureg=self.Q_
        )
        speciation_defs = validate_and_normalize_speciation(
            raw_speciation,
            species_defs,
            ureg=self.Q_,
            bc_map=self._parsed_bc_map,
            carbonate_override=self.p_dict.get("carbonate_equilibrium_chemistry"),
            module_ph=module_ph,
            isotope_standards=iso_stds,
        )
        for sp_k, sp_meta in species_defs.items():
            if (
                isinstance(sp_meta, dict)
                and sp_meta.get("include", True)
                and "isotope_of" not in sp_meta
                and sp_k not in self._parsed_bc_map
            ):
                print(
                    f"\n[MANTIS ERROR] Species '{sp_k}' has include=True but is missing 'bc_top'.\n",
                    file=sys.stderr,
                )
                sys.exit(1)

        self.mp.species_defs = species_defs
        self.mp.speciation = speciation_defs
        self.mp.isotope_standards = iso_stds

        # Expose standards on mp
        for std_k, std_m in iso_stds.items():
            setattr(self.mp, f"{std_k}_ratio", float(std_m["ratio"]))
            if std_m.get("element") == "S":
                self.mp.VCDT = float(std_m["ratio"])
            elif std_m.get("element") == "O":
                self.mp.VSMOW = float(std_m["ratio"])

        # Expose constants declared in speciation systems (e.g. fe2_speciation) on self.mp
        if isinstance(speciation_defs, dict):
            for sys_name, sys_cfg in speciation_defs.items():
                if "constants" in sys_cfg and isinstance(sys_cfg["constants"], dict):
                    for c_name, c_val in sys_cfg["constants"].items():
                        if not hasattr(self.mp, c_name):
                            setattr(self.mp, c_name, c_val)
                if sys_name == "fe2_speciation" or "beta_FeHS" in sys_cfg.get("constants", {}):
                    self.mp.enable_iron_speciation = True

        # 2. Extract pH and check carbonate system boundary consistency
        spec_carb_cfg = None
        if isinstance(speciation_defs, dict):
            for _sys_name, sys_cfg in speciation_defs.items():
                if sys_cfg.get("type") in ("carbonate_system", "carbonate"):
                    spec_carb_cfg = dict(sys_cfg)
                    break

        runtime_carb_cfg = self.p_dict.get("carbonate_equilibrium_chemistry")
        carb_cfg: dict[str, Any] | None = None
        if isinstance(runtime_carb_cfg, dict) and spec_carb_cfg is not None:
            merged_carb = dict(spec_carb_cfg)
            merged_carb.update(runtime_carb_cfg)
            carb_cfg = merged_carb
        elif isinstance(runtime_carb_cfg, dict):
            carb_cfg = dict(runtime_carb_cfg)
        elif spec_carb_cfg is not None:
            carb_cfg = spec_carb_cfg

        is_carbonate = carb_cfg is not None
        self.mp.is_carbonate = is_carbonate

        has_dynamic_spec = False
        for sys_cfg in speciation_defs.values():
            if str(sys_cfg.get("type", "")).lower() in ("complexation", "acid_base"):
                has_dynamic_spec = True
                break
        if not has_dynamic_spec:
            for sp_meta in species_defs.values():
                if not isinstance(sp_meta, dict) or "isotope_of" in sp_meta:
                    continue
                frac_expr = sp_meta.get("fraction")
                if (
                    isinstance(frac_expr, str)
                    and _expression_is_state_dependent(frac_expr, species_defs, mp=self.mp)
                ) or (
                    not is_carbonate
                    and frac_expr is not None
                    and (sp_meta.get("equilibrium_of") or sp_meta.get("alias_of"))
                ):
                    has_dynamic_spec = True
                    break
        self.mp.has_dynamic_speciation = has_dynamic_spec
        if "species_resolved_diffusion" in self.p_dict:
            self.mp.species_resolved_diffusion = bool(self.p_dict["species_resolved_diffusion"])
        elif isinstance(carb_cfg, dict) and "species_resolved_diffusion" in carb_cfg:
            self.mp.species_resolved_diffusion = bool(carb_cfg["species_resolved_diffusion"])
        else:
            self.mp.species_resolved_diffusion = True

        # Require explicit temperature, salinity, and pressure configuration
        missing_env = []
        if not ("temp" in self._user_configured_keys and self.p_dict.get("temp") is not None):
            missing_env.append("temp")
        has_sal = ("salinity" in self._user_configured_keys and self.p_dict.get("salinity") is not None) or (
            is_carbonate and isinstance(carb_cfg, dict) and carb_cfg.get("salinity") is not None
        )
        if not has_sal:
            missing_env.append("salinity")
        has_pres = ("pressure" in self._user_configured_keys and self.p_dict.get("pressure") is not None) or (
            is_carbonate and isinstance(carb_cfg, dict) and carb_cfg.get("pressure") is not None
        )
        if not has_pres:
            missing_env.append("pressure")
        if missing_env:
            missing_str = ", ".join(f"'{k}'" for k in missing_env)
            print(
                f"\n[MANTIS ERROR] Missing required environmental parameter(s): {missing_str}.\n"
                "Please set 'temp', 'salinity', and 'pressure' explicitly via "
                "model.configure(temp=..., salinity=..., pressure=...) "
                "(or provide 'salinity'/'pressure' inside speciation['carbonate_system']).\n",
                file=sys.stderr,
            )
            sys.exit(1)

        ph_val = None
        if "pH" in self.p_dict and self.p_dict["pH"] is not None:
            ph_val = float(self.p_dict["pH"])
        elif module_ph is not None:
            ph_val = float(module_ph)
        elif "Hplus" in species_defs and "bc_top" in species_defs["Hplus"]:
            h_bc = species_defs["Hplus"]["bc_top"]
            if isinstance(h_bc, dict) and "Dirichlet" in h_bc and h_bc["Dirichlet"] is not None:
                ph_val = float(h_bc["Dirichlet"])

        def _apply_thermodynamic_presets(
            t_val: float | np.ndarray,
            sal_v: float,
            p_val: float | np.ndarray,
            ph_sc_v: str,
        ) -> None:
            import mantis.seawater_carbonate as swc_mod
            from mantis.chemistry import ACID_BASE_PRESETS

            if not speciation_defs:
                return
            for sys_cfg_p in speciation_defs.values():
                p_key = sys_cfg_p.get("_thermodynamic_preset")
                if not p_key or p_key not in ACID_BASE_PRESETS:
                    continue
                p_info = ACID_BASE_PRESETS[p_key]
                calc_fn = getattr(swc_mod, p_info["calc_fn"])
                k_raw = calc_fn(temp_c=t_val, salinity=sal_v, pressure_bar=p_val, ph_scale=ph_sc_v)
                k_tuple = k_raw if isinstance(k_raw, tuple) else (k_raw,)
                new_consts: dict[str, Any] = {}
                for c_name, k_item in zip(p_info["const_names"], k_tuple, strict=False):
                    arr_k = np.asarray(k_item, dtype=np.float64)
                    pk_arr = -np.log10(np.maximum(arr_k, 1e-30))
                    new_consts[f"p{c_name}"] = float(pk_arr) if np.ndim(pk_arr) == 0 else pk_arr
                sys_cfg_p["constants"] = new_consts
                sub_sp_p = sys_cfg_p.get("species", {})
                if isinstance(sub_sp_p, dict):
                    for sp_k_p in sub_sp_p:
                        if sp_k_p in species_defs and isinstance(species_defs[sp_k_p], dict):
                            species_defs[sp_k_p]["constants"] = dict(new_consts)

        def _make_non_carb_ta_fn(side: str = "top", bc_src: dict[str, Any] | None = None):
            from mantis.diff_lib import _eval_subspecies_fraction

            src_map = self._parsed_bc_map if bc_src is None else bc_src
            bc_ov = self.mp.get("bc_overrides", {})
            nc_items: list[tuple[dict[str, Any], float, float]] = []
            skip_names = {"CO2", "H2CO3", "HCO3", "CO3", "DIC", "TA", "Hplus", "OH", "pH", "H2O"}
            for sp_n, sp_m in species_defs.items():
                if not isinstance(sp_m, dict) or "isotope_of" in sp_m or sp_n in skip_names:
                    continue
                inc_raw = sp_m.get("include_in_TA", sp_m.get("include_in_ta"))
                if inc_raw is None:
                    continue
                factor = float(inc_raw)
                if abs(factor) < 1e-12:
                    continue
                parent_raw = sp_m.get("alias_of") or sp_m.get("equilibrium_of") or sp_n
                parent_name = str(parent_raw).split(".", 1)[0]
                p_conc: float | None = None

                def _to_conc(v: Any) -> float:
                    if isinstance(v, str):
                        return float(self.Q_(v).to("mol/m^3").magnitude)
                    if hasattr(v, "magnitude"):
                        return float(v.to("mol/m^3").magnitude)
                    return float(v)

                if side == "top" and parent_name in bc_ov:
                    ov = bc_ov[parent_name]
                    if isinstance(ov, dict) and ov.get("top") is not None:
                        p_conc = _to_conc(ov["top"])
                    elif not isinstance(ov, dict) and ov is not None:
                        p_conc = _to_conc(ov)
                elif side == "bot" and parent_name in bc_ov:
                    ov = bc_ov[parent_name]
                    if isinstance(ov, dict) and ov.get("bot_type") == "Dirichlet" and ov.get("bot") is not None:
                        p_conc = _to_conc(ov["bot"])
                if p_conc is None and src_map and parent_name in src_map:
                    b_e = src_map[parent_name]
                    if side == "top" and b_e.get("type", "Dirichlet") in ("Dirichlet", "dissolved") and b_e.get("top") is not None:
                        p_conc = float(b_e["top"])
                    elif side == "bot" and b_e.get("bot_type") == "Dirichlet" and b_e.get("bot") is not None:
                        p_conc = float(b_e["bot"])
                if p_conc is not None and abs(p_conc) > 0.0:
                    nc_items.append((sp_m, factor, p_conc))

            if not nc_items:
                return None

            mp_tmp = data_container()
            mp_tmp.update(self.mp)
            mp_tmp._boundary_side = side

            def _fn(h_val: float) -> float:
                h_arr = np.array([max(float(h_val), 1e-14)], dtype=np.float64)
                ph_arr = -np.log10(h_arr)
                total = 0.0
                for sp_m, factor, p_conc in nc_items:
                    if sp_m.get("fraction") is not None:
                        f_v = _eval_subspecies_fraction(mp_tmp, sp_m, h_arr, ph_arr)
                        if f_v is None:
                            continue
                        frac = float(np.asarray(f_v).flat[0])
                    else:
                        frac = 1.0
                    total += factor * p_conc * frac
                return total

            return _fn

        if is_carbonate and isinstance(carb_cfg, dict):
            from mantis.seawater_carbonate import (
                adjust_for_calcite_equilibrium,
                calc_carbonate_constants,
                calc_total_boron,
                solve_carbonate_speciation_from_dic_ph,
                solve_carbonate_speciation_from_ta_dic,
                solve_carbonate_speciation_from_ta_ph,
            )

            # 1. Environmental parameters (P, S, T)
            salinity, pressure_bar = self._resolve_salinity_and_pressure(carb_cfg, is_carbonate)
            adjust_omega = bool(carb_cfg.get("adjust_omega", self.p_dict.get("adjust_omega", False)))
            self.mp.adjust_omega = adjust_omega
            water_ionization = bool(carb_cfg.get("water_ionization", self.p_dict.get("water_ionization", True)))
            self.mp.water_ionization = water_ionization
            ph_scale = str(carb_cfg.get("ph_scale", carb_cfg.get("pH_scale", self.p_dict.get("ph_scale", "free")))).lower().strip()

            temp_val = self.mp.temp
            if isinstance(temp_val, (list, tuple)) or (
                isinstance(temp_val, np.ndarray) and temp_val.ndim > 0
            ):
                temp_c = float(temp_val[0])
            else:
                temp_c = float(temp_val)

            carb_constants = calc_carbonate_constants(
                temp_c=temp_c, salinity=salinity, pressure_bar=pressure_bar, ph_scale=ph_scale
            )
            self.mp.carb_constants = carb_constants
            self.mp.ph_scale = carb_constants.ph_scale
            self.mp.scale_factor = carb_constants.scale_factor
            self.mp.pK1_carb = carb_constants.pK1
            self.mp.pK2_carb = carb_constants.pK2
            self.mp.K1_carb = carb_constants.K1
            self.mp.K2_carb = carb_constants.K2
            self.mp.Ksp_calcite = carb_constants.Ksp_calcite
            self.mp.Ksp_aragonite = carb_constants.Ksp_aragonite
            self.mp.Kw_carb = carb_constants.Kw
            self.mp.pKw_carb = carb_constants.pKw
            self.mp.rho_sw_carb = carb_constants.rho_sw

            # Pre-compute top-boundary thermodynamic presets and optional auto-boron for boundary solver
            _apply_thermodynamic_presets(temp_c, salinity, pressure_bar, ph_scale)
            if "TBOH4" in species_defs and species_defs["TBOH4"].get("_auto_boron"):
                tb_top = float(calc_total_boron(salinity, rho_sw=carb_constants.rho_sw))
                if "TBOH4" in self._parsed_bc_map and self._parsed_bc_map["TBOH4"].get("_auto_boron"):
                    self._parsed_bc_map["TBOH4"]["top"] = tb_top

            # 2. Check Ca2 (mandatory ONLY when adjust_omega=True)
            ca2_top: Any = None
            if "Ca2" in carb_cfg and carb_cfg["Ca2"] is not None:
                ca2_top = carb_cfg["Ca2"]
            elif "Ca2" in self.mp.get("bc_overrides", {}):
                ca2_top = self.mp["bc_overrides"]["Ca2"]
            elif hasattr(self, "_parsed_bc_map") and "Ca2" in self._parsed_bc_map:
                if self._parsed_bc_map["Ca2"].get("type", "Dirichlet") in ("Dirichlet", "dissolved"):
                    ca2_top = self._parsed_bc_map["Ca2"].get("top")
            elif "Ca2" in species_defs:
                ca2_meta = species_defs["Ca2"].get("bc_top", species_defs["Ca2"].get("bc", {}))
                if isinstance(ca2_meta, dict) and ca2_meta.get("type", "Dirichlet") != "Neumann":
                    ca2_top = ca2_meta.get("Dirichlet", ca2_meta.get("top"))

            if isinstance(ca2_top, dict):
                ca2_top = ca2_top.get("top")
            if isinstance(ca2_top, str):
                ca2_top = self.Q_(ca2_top).to("mol/m^3").magnitude
            ca2_val_opt = float(ca2_top) if (ca2_top is not None and float(ca2_top) > 0.0) else None

            if adjust_omega and ca2_val_opt is None:
                print(
                    "\n[MANTIS ERROR] adjust_omega=True requires species 'Ca2' with a valid, positive "
                    "upper-boundary concentration to compute calcite saturation state Omega.\n"
                    "Please define 'Ca2' in species.py or specify it in carbonate_equilibrium_chemistry, "
                    "or set adjust_omega=False.\n",
                    file=sys.stderr,
                )
                sys.exit(1)

            # 3. Extract TA, DIC, pH
            def _extract_bc_val(sp_name: str) -> Any:
                if hasattr(self, "_parsed_bc_map") and sp_name in self._parsed_bc_map:
                    entry = self._parsed_bc_map[sp_name]
                    if entry.get("type", "Dirichlet") in ("Dirichlet", "dissolved"):
                        v = entry.get("top")
                        if v is not None:
                            return v
                if sp_name in species_defs and not species_defs[sp_name].get("_auto_synthesized"):
                    meta = species_defs[sp_name].get("bc_top", species_defs[sp_name].get("bc", {}))
                    if isinstance(meta, dict):
                        if "Dirichlet" in meta or "top" in meta:
                            v = meta.get("Dirichlet", meta.get("top"))
                            if v is not None:
                                return v
                    elif meta is not None:
                        return meta
                return None

            prim_cfg = carb_cfg.get("primary")
            dic_key = str(prim_cfg.get("dic", prim_cfg.get("DIC", "DIC"))) if isinstance(prim_cfg, dict) else "DIC"
            ta_key = str(prim_cfg.get("ta", prim_cfg.get("TA", "TA"))) if isinstance(prim_cfg, dict) else "TA"
            dic_bc_type = self._parsed_bc_map.get(dic_key, {}).get("type")
            ta_bc_type = self._parsed_bc_map.get(ta_key, {}).get("type")

            ta_top = carb_cfg.get("TA")
            if ta_top is None:
                ta_top = _extract_bc_val(ta_key)
            if isinstance(ta_top, dict):
                ta_top = ta_top.get("top")
            if isinstance(ta_top, str):
                ta_top = self.Q_(ta_top).to("mol/m^3").magnitude

            dic_top = carb_cfg.get("DIC")
            if dic_top is None:
                dic_top = _extract_bc_val(dic_key)
            if isinstance(dic_top, dict):
                dic_top = dic_top.get("top")
            if isinstance(dic_top, str):
                dic_top = self.Q_(dic_top).to("mol/m^3").magnitude

            ph_top = carb_cfg.get("pH")
            if ph_top is None:
                h_bc = _extract_bc_val("Hplus")
                if h_bc is not None:
                    ph_top = float(h_bc)
                elif module_ph is not None:
                    ph_top = float(module_ph)
                elif "pH" in self.p_dict and self.p_dict["pH"] is not None:
                    ph_top = float(self.p_dict["pH"])
            elif ph_top is not None:
                ph_top = float(ph_top)

            is_closed_neumann = (
                dic_bc_type == "Neumann"
                and ta_bc_type == "Neumann"
                and carb_cfg.get("DIC") is None
                and carb_cfg.get("TA") is None
                and carb_cfg.get("pH") is None
            )

            if is_closed_neumann:
                self.mp.pH = float(ph_top) if ph_top is not None else float(self.p_dict.get("pH") or 7.5)
            else:
                controls = carb_cfg.get("controls")
                if isinstance(controls, (list, tuple)):
                    controls_upper = [str(c_tok).upper() for c_tok in controls]
                    has_ph = ("PH" in controls_upper or "HPLUS" in controls_upper) and ph_top is not None
                    has_dic = "DIC" in controls_upper and dic_top is not None
                    has_ta = "TA" in controls_upper and ta_top is not None
                else:
                    has_ph = ph_top is not None
                    has_ta = ta_top is not None
                    has_dic = dic_top is not None
                    # If all three are defined from species.py and not all three were explicitly passed in carb_cfg,
                    # default to DIC and pH as master controls since TA is the dependent variable
                    if has_ph and has_ta and has_dic and not ("TA" in carb_cfg and "DIC" in carb_cfg and "pH" in carb_cfg):
                        has_ta = False

                if has_ph and has_ta and has_dic:
                    print(
                        "\n[MANTIS ERROR] Overdefined carbonate system in carbonate_equilibrium_chemistry.\n"
                        "You have specified boundary values for all three: pH, DIC, and TA.\n"
                        "Because pH, DIC, and TA are thermodynamically linked in seawater, only two of the three\n"
                        "can be independently specified as boundary controls.\n"
                        "Please leave one of them unspecified (or None) in carbonate_equilibrium_chemistry.\n",
                        file=sys.stderr,
                    )
                    sys.exit(1)

                num_specified = sum([has_ph, has_ta, has_dic])
                if num_specified < 2:
                    print(
                        "\n[MANTIS ERROR] Underdefined carbonate system in carbonate_equilibrium_chemistry.\n"
                        "At least two of (pH, DIC, TA) must be specified.\n",
                        file=sys.stderr,
                    )
                    sys.exit(1)

                non_carb_fn_top = _make_non_carb_ta_fn(side="top")

                if adjust_omega:
                    assert ca2_val_opt is not None
                    carb_spec, adjust_msg = adjust_for_calcite_equilibrium(
                        ca2_top=ca2_val_opt,
                        dic=float(dic_top) if (has_dic and dic_top is not None) else None,
                        ta=float(ta_top) if (has_ta and ta_top is not None) else None,
                        ph=float(ph_top) if (has_ph and ph_top is not None) else None,
                        const=carb_constants,
                        include_water=water_ionization,
                        non_carb_ta_fn=non_carb_fn_top,
                    )
                    self.mp.pH = carb_spec["pH"]
                    self.mp.carb_spec_top = carb_spec
                    print(
                        f"\n[MANTIS CARBONATE] Carbonate equilibrium chemistry enabled:\n"
                        f"         Temperature: {temp_c:.1f} °C, Salinity: {salinity:.1f} PSU, Pressure: {pressure_bar:.1f} bar\n"
                        f"         pH scale: {carb_constants.ph_scale.capitalize()} (scale factor = {carb_constants.scale_factor:.4f})\n"
                        f"         Thermodynamic constants (Lueker et al. 2000, Mucci 1983, Millero 1995, Dickson 1990):\n"
                        f"           pK1 = {carb_constants.pK1:.3f}, pK2 = {carb_constants.pK2:.3f}, pKw = {carb_constants.pKw:.3f}, K'sp(calcite) = {carb_constants.Ksp_calcite:.4f} (mol/m^3)^2\n"
                        f"         adjust_omega = True:\n"
                        f"           {adjust_msg}\n"
                    )
                else:
                    if has_ta and has_dic and ta_top is not None and dic_top is not None:
                        carb_spec = solve_carbonate_speciation_from_ta_dic(
                            float(ta_top),
                            float(dic_top),
                            carb_constants,
                            include_water=water_ionization,
                            non_carb_ta_fn=non_carb_fn_top,
                        )
                    elif has_ph and has_dic and dic_top is not None and ph_top is not None:
                        carb_spec = solve_carbonate_speciation_from_dic_ph(
                            float(dic_top),
                            float(ph_top),
                            carb_constants,
                            include_water=water_ionization,
                            non_carb_ta_fn=non_carb_fn_top,
                        )
                    elif ta_top is not None and ph_top is not None:
                        carb_spec = solve_carbonate_speciation_from_ta_ph(
                            float(ta_top),
                            float(ph_top),
                            carb_constants,
                            include_water=water_ionization,
                            non_carb_ta_fn=non_carb_fn_top,
                        )
                    else:
                        raise ValueError("Insufficient carbonate boundary conditions specified.")

                    self.mp.pH = carb_spec["pH"]
                    self.mp.carb_spec_top = carb_spec
                    omega_line = ""
                    if ca2_val_opt is not None:
                        omega = (ca2_val_opt * carb_spec["CO3"]) / carb_constants.Ksp_calcite
                        omega_state = "supersaturated" if omega > 1.05 else ("undersaturated" if omega < 0.95 else "near equilibrium")
                        omega_line = f"           Overlying water calcite saturation state: Omega = {omega:.2f} ({omega_state}).\n"
                    print(
                        f"\n[MANTIS CARBONATE] Carbonate equilibrium chemistry enabled:\n"
                        f"         Temperature: {temp_c:.1f} °C, Salinity: {salinity:.1f} PSU, Pressure: {pressure_bar:.1f} bar\n"
                        f"         pH scale: {carb_constants.ph_scale.capitalize()} (scale factor = {carb_constants.scale_factor:.4f})\n"
                        f"         Thermodynamic constants (Lueker et al. 2000, Mucci 1983, Millero 1995, Dickson 1990):\n"
                        f"           pK1 = {carb_constants.pK1:.3f}, pK2 = {carb_constants.pK2:.3f}, pKw = {carb_constants.pKw:.3f}, K'sp(calcite) = {carb_constants.Ksp_calcite:.4f} (mol/m^3)^2\n"
                        f"         adjust_omega = False: Using boundary conditions as is.\n"
                        f"{omega_line}"
                        f"           Top boundary speciation: DIC = {carb_spec['DIC']:.2f}, TA = {carb_spec['TA']:.2f} mol/m^3, pH = {carb_spec['pH']:.2f}.\n"
                    )
        else:
            if ph_val is not None:
                self.mp.pH = ph_val
            else:
                needs_ph, reason = self.check_requires_ph(species_defs, speciation_defs)
                if needs_ph:
                    print(
                        f"\n[MANTIS ERROR] pH is not defined in the model, but is required ({reason}).\n"
                        "Please specify pH in species.py (e.g. Hplus: {'bc': {'pH': 7.5}}) "
                        "or pass model.configure(pH=7.5).\n",
                        file=sys.stderr,
                    )
                    sys.exit(1)
                else:
                    self.mp.pH = None

        # 3. Compile or load reaction equations
        if self.is_diffusion_only:
            from mantis.generate_equation_system import make_null_reactions
            eq_mod = make_null_reactions()
            self.mp.reactions_module = eq_mod
            self._raw_reactions: list[dict[str, Any]] = []
            raw_rc_dict = None
            get_rc_fn = None
            self.p_dict["use_numerical_jacobian"] = False
            self.mp.use_numerical_jacobian = False
        else:
            prep_dict = dict(self.mp)
            prep_dict["reactions"] = str(self.reactions_file) if self.reactions_file else None
            prep_dict["species"] = str(self.species_file)
            prep_dict["kinetic_constants"] = str(self.constants_file) if self.constants_file else None
            prep_dict["carbonate_override"] = self.p_dict.get("carbonate_equilibrium_chemistry")
            prep_dict["is_carbonate"] = is_carbonate
            if self.limiters_file and self.limiters_file.exists():
                prep_dict["limiters"] = str(self.limiters_file)
            if self.equations_file:
                prep_dict["equations"] = str(self.equations_file)

            eq_mod, _rxn_p, _eq_p = resolve_and_prepare_equations(
                prep_dict, experiment_name=self.experiment, base_dir=self.base_dir
            )
            self.mp.reactions_module = eq_mod
            if hasattr(eq_mod, "get_limiters"):
                self.mp.get_limiters = eq_mod.get_limiters

            # Extract raw reaction and limiter definitions
            if hasattr(self, "reactions_file") and self.reactions_file and self.reactions_file.exists():
                spec_rxn = importlib.util.spec_from_file_location("rxn_param_mod", self.reactions_file)
                if spec_rxn and spec_rxn.loader:
                    mod_rxn = importlib.util.module_from_spec(spec_rxn)
                    spec_rxn.loader.exec_module(mod_rxn)
                    self._raw_reactions = getattr(mod_rxn, "reactions", [])
                    self.mp.reactions = self._raw_reactions
                    self.mp.limiters = getattr(mod_rxn, "limiters", {})
            else:
                self._raw_reactions = []
                self.mp.reactions = []
                self.mp.limiters = {}

            # 4. Load reaction constants
            raw_rc_dict = None
            raw_rc_dict = None
            get_rc_fn = None
            spec_rc = importlib.util.spec_from_file_location("rc_mod", self.constants_file)
            if spec_rc is None or spec_rc.loader is None:
                raise ImportError(f"Cannot load reaction constants file: {self.constants_file}")
            mod_rc = importlib.util.module_from_spec(spec_rc)
            spec_rc.loader.exec_module(mod_rc)

            if hasattr(mod_rc, "kinetic_constants"):
                raw_rc_dict = mod_rc.kinetic_constants
                if not isinstance(raw_rc_dict, dict):
                    raise TypeError(f"kinetic_constants in {self.constants_file} must be a dict.")
            elif hasattr(mod_rc, "get_reaction_constants"):
                get_rc_fn = mod_rc.get_reaction_constants
            else:
                raise AttributeError(
                    f"{self.constants_file} must define a 'kinetic_constants' dict (or get_reaction_constants)."
                )

            # 4b. Warn if a second-order reaction uses a reactant-based limiter
            self._check_second_order_reactant_limiters(raw_rc_dict)

            # 5. Chemical Jacobian strategy selection (heuristic switching between analytical and numerical)
            self.mp._jacobian_user_forced = "use_numerical_jacobian" in getattr(
                self, "_user_configured_keys", set()
            )
            if "use_numerical_jacobian" not in getattr(self, "_user_configured_keys", set()):
                requires_num, reason = self.classify_jacobian_strategy()
                if requires_num:
                    self.p_dict["use_numerical_jacobian"] = True
                    self.mp.use_numerical_jacobian = True
                    print(
                        f"\n[MANTIS] Non-linear chemical coupling detected ({reason}).\n"
                        "         Automatically enabled vectorized finite-difference chemical Jacobian for exact cross-coupling.\n"
                    )
                else:
                    self.p_dict["use_numerical_jacobian"] = False
                    self.mp.use_numerical_jacobian = False

        # 6. Grid generation
        mesh, z = make_grid_from_sections(self.mp.grid_setup)
        self.mp.mesh = mesh
        self.mp.z = z
        self.mp.grid_points = len(z)
        self.mp.max_depth = float(mesh.faceCoordinates[-1])
        if not hasattr(self.mp, "display_length") or self.mp.display_length is None:
            self.mp.display_length = self.mp.max_depth

        self.mp._w_callable = None
        if callable(getattr(self.mp, "w", None)):
            self.mp._w_callable = self.mp.w
            self.mp.w = float(self.mp._w_callable(0.0))

        self.mp._phi_callable = None
        self.mp.compaction_mode = "steady"
        if isinstance(self.mp.phi, dict):
            from mantis.diff_lib import compute_porosity_profile

            phi_cfg = dict(self.mp.phi)
            comp_mode = str(phi_cfg.get("compaction_mode", "steady")).strip().lower()
            if comp_mode not in ("steady", "prescribed", "age_coupled"):
                raise ValueError(
                    f"Invalid phi['compaction_mode']={comp_mode!r}. "
                    "Expected 'steady', 'prescribed', or 'age_coupled'."
                )
            self.mp.compaction_mode = comp_mode
            phi_top = float(phi_cfg.get("top", 0.9))
            phi_bottom_val = phi_cfg.get("bottom", phi_cfg.get("inf", 0.8))
            phi_bottom = float(phi_bottom_val) if phi_bottom_val is not None else 0.8
            z_half = phi_cfg.get("half_depth", phi_cfg.get("z_half"))
            z_decay = phi_cfg.get("decay", phi_cfg.get("z_decay"))
            phi_arr = compute_porosity_profile(
                z,
                phi_top=phi_top,
                phi_bottom=phi_bottom,
                z_half=z_half,
                z_decay=z_decay,
            )
            self.mp._phi_top = phi_top
            self.mp._phi_bottom = phi_bottom
            if z_half is not None:
                self.mp._phi_z_decay = float(self._convert_value(z_half, param_name="z_half")) / np.log(2.0)
            elif z_decay is not None:
                self.mp._phi_z_decay = float(self._convert_value(z_decay, param_name="z_decay"))
            else:
                self.mp._phi_z_decay = 0.02
            tau_raw = phi_cfg.get("compaction_timescale")
            self.mp._phi_compaction_timescale = (
                float(self._convert_value(tau_raw, param_name="compaction_timescale"))
                if tau_raw is not None
                else None
            )
            self.mp.phi = CellVariable(name="porosity", mesh=mesh, value=phi_arr)
        elif callable(self.mp.phi):
            sig_phi = inspect.signature(self.mp.phi)
            if len(sig_phi.parameters) >= 2:
                self.mp._phi_callable = self.mp.phi
                self.mp.compaction_mode = "prescribed"
                self.mp.phi = CellVariable(name="porosity", mesh=mesh, value=self.mp._phi_callable(z, 0.0))
            else:
                self.mp.phi = CellVariable(name="porosity", mesh=mesh, value=self.mp.phi(z))
        else:
            self.mp.phi = CellVariable(name="porosity", mesh=mesh, value=self.mp.phi)

        # 6. Evaluate k values
        k = data_container()
        if raw_rc_dict is not None:
            self.mp.raw_reaction_constants = raw_rc_dict
            from mantis.diff_lib import convert_reaction_constants
            convert_reaction_constants(raw_rc_dict, k_values=k, filename=self.constants_file, mp=self.mp)
        elif get_rc_fn is not None:
            res = get_rc_fn(self.mp.pH, self.mp.phi)
            if isinstance(res, tuple) and len(res) == 2:
                # User returned (raw_constants, converted_k)
                k_raw, k_vals = res
                self.mp.raw_reaction_constants = k_raw
                if isinstance(k_vals, dict) and k_vals:
                    k.update(k_vals)
                elif isinstance(k_raw, dict):
                    from mantis.diff_lib import convert_reaction_constants
                    convert_reaction_constants(k_raw, k_values=k, filename=self.constants_file, mp=self.mp)
            elif isinstance(res, dict):
                self.mp.raw_reaction_constants = res
                from mantis.diff_lib import convert_reaction_constants
                convert_reaction_constants(res, k_values=k, filename=self.constants_file, mp=self.mp)
            elif res is not None:
                raise TypeError(
                    f"get_reaction_constants in {self.constants_file} must return a dict of reaction constants."
                )
        self.mp.k = k

        # Propagate reaction and equilibrium constants from k to self.mp if not already configured
        k_items = k.items() if hasattr(k, "items") else k.__dict__.items()
        for k_name, k_val in k_items:
            if not hasattr(self.mp, k_name):
                setattr(self.mp, k_name, k_val)

        # 7. Species lists & phase classification
        species_transport: list[str] = []
        species_all: list[str] = []
        bc_map: dict[str, dict[str, Any]] = {}
        D_mol = data_container()
        c = data_container()

        # Dynamic speciation & phase partition calculations from species_defs
        Hplus = 10.0 ** (-float(self.mp.pH)) if self.mp.pH is not None else None
        phi_eval = self.mp.phi.value if hasattr(self.mp.phi, "value") else self.mp.phi
        phi_arr = np.asarray(phi_eval, dtype=np.float64)
        dstopw_eval = (1.0 - phi_arr) / np.maximum(phi_arr, 1e-6)
        eval_ctx: dict[str, Any] = {
            "k": k,
            "mp": self.mp,
            "np": np,
            "phi": phi_arr,
            "dstopw": dstopw_eval,
            "Hplus": Hplus,
            "pH": float(self.mp.pH) if self.mp.pH is not None else None,
        }

        spec_consts_by_primary: dict[str, dict[str, Any]] = {}
        for _sys_cfg in speciation_defs.values():
            _prim = _sys_cfg.get("primary") or _sys_cfg.get("parent")
            _consts = _sys_cfg.get("constants")
            if isinstance(_prim, str) and isinstance(_consts, dict):
                c_map = spec_consts_by_primary.setdefault(_prim, {})
                for _ck, _cv in _consts.items():
                    cv_val: Any = float(_cv) if np.ndim(_cv) == 0 else np.asarray(_cv, dtype=np.float64)
                    c_map[str(_ck)] = cv_val
                    if str(_ck).startswith("pK"):
                        c_map[str(_ck)[1:]] = 10.0 ** (-cv_val)

        for sp_name, meta in species_defs.items():
            # Check partition for mixed species (e.g. Fe2_total: dissolved, sorbed)
            if "partition" in meta and isinstance(meta["partition"], dict):
                part_ctx = dict(eval_ctx)
                if sp_name in spec_consts_by_primary:
                    part_ctx.update(spec_consts_by_primary[sp_name])
                for p_key, p_expr in meta["partition"].items():
                    try:
                        raw_val = eval(str(p_expr), part_ctx)
                        val = float(raw_val) if np.ndim(raw_val) == 0 else np.asarray(raw_val, dtype=np.float64)
                        setattr(self.mp, f"{sp_name}_{p_key}", val)
                        eval_ctx[f"{sp_name}_{p_key}"] = val
                        # Alias for Fe2_total.dissolved / sorbed
                        if sp_name == "Fe2_total" and p_key == "dissolved":
                            self.mp.Fe2_diss = val
                            eval_ctx["Fe2_diss"] = val
                        elif sp_name == "Fe2_total" and p_key == "sorbed":
                            self.mp.Fe2_sorb = val
                            eval_ctx["Fe2_sorb"] = val
                    except Exception:
                        # Dynamic partition expression depends on state fields not yet initialized;
                        # evaluated after initial conditions in evaluate_mixed_phase_fractions().
                        pass

            # Check fraction for equilibrium speciation (e.g. HS: Ka1 / (Hplus + Ka1))
            if meta.get("fraction") is not None:
                frac_ctx = dict(eval_ctx)
                if "constants" in meta and isinstance(meta["constants"], dict):
                    for c_name, c_val in meta["constants"].items():
                        cv_f: Any = float(c_val) if np.ndim(c_val) == 0 else np.asarray(c_val, dtype=np.float64)
                        frac_ctx[c_name] = cv_f
                        if c_name.startswith("pK"):
                            base_c = c_name[1:]
                            frac_ctx[base_c] = 10.0 ** (-cv_f)
                frac_raw = meta["fraction"]
                try:
                    if isinstance(frac_raw, (int, float)):
                        f_val: Any = float(frac_raw)
                    else:
                        raw_f_res = eval(str(frac_raw), frac_ctx)
                        f_val = float(raw_f_res) if np.ndim(raw_f_res) == 0 else np.asarray(raw_f_res, dtype=np.float64)
                    setattr(self.mp, f"{sp_name.lower()}_frac", f_val)
                    eval_ctx[f"{sp_name.lower()}_frac"] = f_val
                except Exception:
                    # Dynamic fraction depends on spatially varying species not yet initialized;
                    # will be updated across grid by update_all_species during setup and solver steps.
                    pass

        # Bioenergetic thermodynamics & activity coefficients (Jin-Bethke)
        if any(isinstance(r, dict) and r.get("bioenergetics") is not None for r in getattr(self, "_raw_reactions", [])):
            from mantis.activity import get_species_activity_factor, water_activity
            from mantis.reaction_translator import (
                SpeciesChemicalTable,
                translate_and_validate_reaction,
            )
            from mantis.thermodynamics import ThermodynamicDatabase

            thermo_file = self.p_dict.get("thermodynamics_file")
            thermo_db = ThermodynamicDatabase(user_file=thermo_file)
            sal_val = float(getattr(self.mp, "salinity", 0.0) or 0.0)
            act_model = str(
                self.p_dict.get("activity_model") or ("b_dot" if sal_val > 0.0 else "ideal")
            ).lower().strip()
            self.mp.activity_model = act_model
            self.mp.dG_atp = float(self.p_dict.get("dG_atp", 45.0))
            self.mp.water_activity = water_activity(sal_val)

            temp_val = getattr(self.mp, "temp", 25.0)
            press_val = getattr(self.mp, "pressure", 1.01325)
            self.mp.bio_dGr0 = {}
            self.mp.bio_activity_factors = {}

            chem_tbl = SpeciesChemicalTable(species_defs, speciation_defs or {}, is_carbonate=is_carbonate)
            for r in self._raw_reactions:
                if r.get("bioenergetics") is None:
                    continue
                r_name = r.get("reaction_name", "rxn")
                bio_cfg = r.get("bioenergetics") or {}
                tr = translate_and_validate_reaction(r, chem_tbl)
                if "dGr0" in bio_cfg and bio_cfg["dGr0"] is not None:
                    self.mp.bio_dGr0[r_name] = float(bio_cfg["dGr0"])
                else:
                    self.mp.bio_dGr0[r_name] = thermo_db.compute_reaction_dGr0(
                        reactants=tr.canonical_reactants,
                        products=tr.canonical_products,
                        temp_c=temp_val,
                        pressure_bar=press_val,
                        species_defs=species_defs,
                        implied_h2o=tr.implied_h2o,
                    )
                for _c, sp_tok in list(tr.canonical_reactants) + list(tr.canonical_products):
                    if sp_tok not in self.mp.bio_activity_factors:
                        sp_entry = chem_tbl.entries.get(sp_tok)
                        sp_phase = sp_entry.phase if sp_entry is not None else "liquid"
                        self.mp.bio_activity_factors[sp_tok] = get_species_activity_factor(
                            sp_tok,
                            species_defs=species_defs,
                            temp_c=temp_val,
                            salinity_psu=sal_val,
                            activity_model=act_model,
                            phase=sp_phase,
                        )

        # Register equilibrium isotope fractionation factors from speciation definitions
        if isinstance(speciation_defs, dict):
            for sys_name, sys_cfg in speciation_defs.items():
                eq_frac = sys_cfg.get("equilibrium_fractionation", sys_cfg.get("isotope_fractionation"))
                if eq_frac is not None:
                    alpha_entry = eq_frac.get("alpha") if isinstance(eq_frac, dict) else eq_frac
                    sub_sp = sys_cfg.get("species", {})
                    sp_keys = list(sub_sp.keys()) if isinstance(sub_sp, dict) else []

                    if isinstance(alpha_entry, dict):
                        for a_name, a_val in alpha_entry.items():
                            val = float(a_val)
                            clean_name = str(a_name).strip()
                            # Check for A_to_B or A/B
                            tokens = None
                            if "_to_" in clean_name:
                                tokens = clean_name.split("_to_")
                            elif " / " in clean_name:
                                tokens = clean_name.split(" / ")
                            elif "/" in clean_name:
                                tokens = clean_name.split("/")

                            if tokens and len(tokens) == 2:
                                s1, s2 = tokens[0].strip(), tokens[1].strip()
                                # Set specific key e.g. h2s_s32_to_hs_s32_alpha
                                setattr(self.mp, f"{s1.lower()}_to_{s2.lower()}_alpha", val)
                                setattr(self.mp, f"{s2.lower()}_to_{s1.lower()}_alpha", 1.0 / val)
                                # Also derive base species names (strip _32 or _S32)
                                s1_base = species_defs.get(s1, {}).get("isotope_of", s1)
                                s2_base = species_defs.get(s2, {}).get("isotope_of", s2)
                                setattr(self.mp, f"{s1_base.lower()}_{s2_base.lower()}_alpha", val)
                                setattr(self.mp, f"{s2_base.lower()}_{s1_base.lower()}_alpha", 1.0 / val)
                            else:
                                if not clean_name.endswith("_alpha"):
                                    clean_name = f"{clean_name}_alpha"
                                setattr(self.mp, clean_name.lower(), val)
                    elif isinstance(alpha_entry, (int, float)):
                        val = float(alpha_entry)
                        setattr(self.mp, f"{sys_name.lower()}_alpha", val)
                        if len(sp_keys) == 2:
                            setattr(self.mp, f"{sp_keys[1].lower()}_{sp_keys[0].lower()}_alpha", val)
                            setattr(self.mp, f"{sp_keys[0].lower()}_{sp_keys[1].lower()}_alpha", 1.0 / val)

        # Initialize CellVariables
        zeros = np.zeros(self.mp.grid_points)
        temp_raw = self.mp.temp
        if isinstance(temp_raw, (int, float, np.floating, np.integer)) or (
            isinstance(temp_raw, np.ndarray) and temp_raw.ndim == 0
        ):
            T_profile = np.full(self.mp.grid_points, float(temp_raw), dtype=np.float64)
        else:
            t_arr = np.asarray(temp_raw, dtype=np.float64)
            if t_arr.ndim != 1:
                raise ValueError(
                    f"Temperature 'temp' must be a scalar, 2-element [top, bottom] sequence, "
                    f"or 1D array of length {self.mp.grid_points}; got shape {t_arr.shape}."
                )
            if len(t_arr) == 1:
                T_profile = np.full(self.mp.grid_points, float(t_arr[0]), dtype=np.float64)
            elif len(t_arr) == 2:
                z_max = float(self.mp.max_depth) if float(self.mp.max_depth) > 0.0 else 1.0
                T_profile = float(t_arr[0]) + (float(t_arr[1]) - float(t_arr[0])) * (z / z_max)
            elif len(t_arr) == self.mp.grid_points:
                T_profile = t_arr.copy()
            else:
                raise ValueError(
                    f"Temperature 'temp' array length ({len(t_arr)}) does not match "
                    f"grid size ({self.mp.grid_points}); pass a scalar, [T_top, T_bot], "
                    f"or a length-{self.mp.grid_points} profile."
                )

        # Resolve salinity and SWI pressure, then compute hydrostatic pressure profile P(z)
        sal_val, p0_bar = self._resolve_salinity_and_pressure(carb_cfg, is_carbonate)
        if is_carbonate and hasattr(self.mp, "carb_constants"):
            rho_top = float(self.mp.carb_constants.rho_sw)
        else:
            from mantis.seawater_carbonate import calc_seawater_density

            rho_top = float(calc_seawater_density(temp_c=float(T_profile[0]), salinity=sal_val))
        # Hydrostatic pressure in bar: P(z) = P_0 + rho_sw * g * z * 1e-5
        P_z = p0_bar + rho_top * 9.80665 * z * 1e-5
        self.mp.salinity = sal_val
        self.mp.pressure = p0_bar
        self.mp.pressure_profile = P_z
        self.mp.temp_profile = T_profile

        # Depth-dependent hydrostatic pressure & temperature profiles for carbonate thermodynamics
        if is_carbonate and isinstance(carb_cfg, dict):
            from mantis.seawater_carbonate import (
                calc_carbonate_constants,
                solve_carbonate_speciation_from_dic_ph,
                solve_carbonate_speciation_from_ta_dic,
                solve_carbonate_speciation_from_ta_ph,
            )

            T_z = T_profile
            ph_sc = str(carb_cfg.get("ph_scale", carb_cfg.get("pH_scale", self.p_dict.get("ph_scale", "free")))).lower().strip()

            self.mp.carb_constants_top = self.mp.carb_constants
            carb_z = calc_carbonate_constants(
                temp_c=T_z, salinity=sal_val, pressure_bar=P_z, ph_scale=ph_sc
            )
            self.mp.carb_constants_profile = carb_z
            self.mp.scale_factor = carb_z.scale_factor
            self.mp.pK1_carb = carb_z.pK1
            self.mp.pK2_carb = carb_z.pK2
            self.mp.K1_carb = carb_z.K1
            self.mp.K2_carb = carb_z.K2
            self.mp.Ksp_calcite = carb_z.Ksp_calcite
            self.mp.Ksp_aragonite = carb_z.Ksp_aragonite
            self.mp.Kw_carb = carb_z.Kw
            self.mp.pKw_carb = carb_z.pKw
            self.mp.rho_sw_carb = carb_z.rho_sw

            # Evaluate depth-dependent acid-base preset constants over (T_profile, S, P_z)
            _apply_thermodynamic_presets(T_z, sal_val, P_z, ph_sc)

            # Solve optional bottom carbonate boundary condition (e.g. bc_bot: {"DIC": ..., "pH": ...})
            bot_blk = carb_cfg.get("bc_bot")
            if isinstance(bot_blk, dict) and bot_blk:
                b_dic = bot_blk.get("DIC", bot_blk.get("dic"))
                b_ta = bot_blk.get("TA", bot_blk.get("ta"))
                b_ph = bot_blk.get("pH", bot_blk.get("ph"))
                if b_dic is not None and isinstance(b_dic, str):
                    b_dic = self.Q_(b_dic).to("mol/m^3").magnitude
                if b_ta is not None and isinstance(b_ta, str):
                    b_ta = self.Q_(b_ta).to("mol/m^3").magnitude
                n_bot = sum(v is not None for v in (b_dic, b_ta, b_ph))
                if n_bot >= 2:
                    const_bot = calc_carbonate_constants(
                        temp_c=float(np.asarray(T_z).flat[-1]),
                        salinity=sal_val,
                        pressure_bar=float(np.asarray(P_z).flat[-1]),
                        ph_scale=ph_sc,
                    )
                    non_carb_fn_bot = _make_non_carb_ta_fn(side="bot")
                    w_ion = bool(getattr(self.mp, "water_ionization", True))
                    if b_ta is not None and b_dic is not None:
                        self.mp.carb_spec_bot = solve_carbonate_speciation_from_ta_dic(
                            float(b_ta), float(b_dic), const_bot, include_water=w_ion, non_carb_ta_fn=non_carb_fn_bot
                        )
                    elif b_dic is not None and b_ph is not None:
                        self.mp.carb_spec_bot = solve_carbonate_speciation_from_dic_ph(
                            float(b_dic), float(b_ph), const_bot, include_water=w_ion, non_carb_ta_fn=non_carb_fn_bot
                        )
                    elif b_ta is not None and b_ph is not None:
                        self.mp.carb_spec_bot = solve_carbonate_speciation_from_ta_ph(
                            float(b_ta), float(b_ph), const_bot, include_water=w_ion, non_carb_ta_fn=non_carb_fn_bot
                        )
        else:
            _apply_thermodynamic_presets(T_profile, sal_val, P_z, str(self.p_dict.get("ph_scale", "free")).lower().strip())

        # Sort species: included in transport vs diagnostic
        for sp_name, meta in species_defs.items():
            species_all.append(sp_name)
            setattr(D_mol, sp_name, zeros.copy())
            setattr(c, sp_name, CellVariable(name=sp_name, mesh=mesh, value=0.0, hasOld=True))

            is_inc = meta.get("include", True)
            is_iso = "isotope_of" in meta

            if is_inc and (not is_iso or self.mp.isotopes):
                species_transport.append(sp_name)

        # Build boundary conditions from strictly parsed bc_map
        bc_map = copy.deepcopy(self._parsed_bc_map)
        if "TBOH4" in bc_map and bc_map["TBOH4"].get("_auto_boron"):
            from mantis.seawater_carbonate import calc_total_boron as _calc_tb
            bc_map["TBOH4"]["top"] = float(_calc_tb(sal_val, rho_sw=rho_top))

        dbl_val = float(self.p_dict.get("diffusive_boundary_layer", self.p_dict.get("dbl", 0.0)))
        if dbl_val > 0.0:
            for _sp_name, b_entry in bc_map.items():
                if b_entry.get("phase") == "liquid" and "dbl" not in b_entry:
                    b_entry["dbl"] = dbl_val

        # Apply any explicit user overrides to boundary conditions
        def _parse_bc_override_val(v: Any, target_unit: str = "mol/m^3") -> float:
            if isinstance(v, str):
                return float(self.Q_(v).to(target_unit).magnitude)
            if hasattr(v, "magnitude"):
                return float(v.to(target_unit).magnitude)
            return float(v)

        bc_overrides = self.mp.get("bc_overrides", {})
        for sp_k, ov in bc_overrides.items():
            if sp_k in bc_map:
                if isinstance(ov, dict):
                    ov_parsed = dict(ov)
                    top_type = ov_parsed.get("type", bc_map[sp_k].get("type", "Dirichlet"))
                    bot_type = ov_parsed.get("bot_type", bc_map[sp_k].get("bot_type", "Neumann"))
                    if ov_parsed.get("top") is not None:
                        u = "mol/(m^2 * yr)" if top_type == "Neumann" else "mol/m^3"
                        ov_parsed["top"] = _parse_bc_override_val(ov_parsed["top"], u)
                    if ov_parsed.get("bot") is not None:
                        u = "mol/(m^2 * yr)" if bot_type == "Neumann" else "mol/m^3"
                        ov_parsed["bot"] = _parse_bc_override_val(ov_parsed["bot"], u)
                    if ov_parsed.get("dbl") is not None:
                        ov_parsed["dbl"] = _parse_bc_override_val(ov_parsed["dbl"], "m")
                    bc_map[sp_k].update(ov_parsed)
                else:
                    top_type = bc_map[sp_k].get("type", "Dirichlet")
                    u = "mol/(m^2 * yr)" if top_type == "Neumann" else "mol/m^3"
                    bc_map[sp_k]["top"] = _parse_bc_override_val(ov, u)

        # Carbonate system boundary condition consistency (including DIC isotope companions & bc_bot)
        if is_carbonate and hasattr(self.mp, "carb_spec_top"):
            carb_spec = self.mp.carb_spec_top
            old_dic_top = float(bc_map["DIC"].get("top") or 0.0) if "DIC" in bc_map else 0.0
            if "TA" in bc_map and bc_map["TA"].get("type", "Dirichlet") in ("Dirichlet", "dissolved"):
                bc_map["TA"]["top"] = carb_spec["TA"]
            if "DIC" in bc_map and bc_map["DIC"].get("type", "Dirichlet") in ("Dirichlet", "dissolved"):
                bc_map["DIC"]["top"] = carb_spec["DIC"]
                for comp_k, comp_m in species_defs.items():
                    if isinstance(comp_m, dict) and comp_m.get("isotope_of") == "DIC" and comp_k in bc_map:
                        std_k = comp_m.get("isotope_standard", "")
                        if std_k in bc_map["DIC"] and std_k in iso_stds:
                            bc_map[comp_k]["top"] = get_l_mass(
                                float(carb_spec["DIC"]),
                                float(bc_map["DIC"][std_k]),
                                float(iso_stds[std_k]["ratio"]),
                            )
                        elif old_dic_top > 0.0:
                            bc_map[comp_k]["top"] = float(bc_map[comp_k].get("top") or 0.0) * (float(carb_spec["DIC"]) / old_dic_top)
            if "CO3" in bc_map:
                bc_map["CO3"]["top"] = carb_spec["CO3"]
            if "HCO3" in bc_map:
                bc_map["HCO3"]["top"] = carb_spec["HCO3"]

        if is_carbonate and hasattr(self.mp, "carb_spec_bot"):
            bot_spec = self.mp.carb_spec_bot
            if "TA" in bc_map:
                bc_map["TA"]["bot_type"] = "Dirichlet"
                bc_map["TA"]["bot"] = bot_spec["TA"]
            if "DIC" in bc_map:
                bc_map["DIC"]["bot_type"] = "Dirichlet"
                bc_map["DIC"]["bot"] = bot_spec["DIC"]
                for comp_k, comp_m in species_defs.items():
                    if isinstance(comp_m, dict) and comp_m.get("isotope_of") == "DIC" and comp_k in bc_map:
                        std_k = comp_m.get("isotope_standard", "")
                        if std_k in bc_map["DIC"] and std_k in iso_stds:
                            bc_map[comp_k]["bot_type"] = "Dirichlet"
                            bc_map[comp_k]["bot"] = get_l_mass(
                                float(bot_spec["DIC"]),
                                float(bc_map["DIC"][std_k]),
                                float(iso_stds[std_k]["ratio"]),
                            )

        # 8. Compute molecular diffusion coefficients from species recipes
        # Import diff_lib module for diff_coeff functions
        import mantis.diff_lib as diff_lib_mod
        from mantis.diff_lib import (
            evaluate_acid_base_speciation,
            evaluate_mixed_phase_fractions,
            is_mixed_species_dynamic,
            resolve_mixed_isotope_alpha,
        )

        def _compute_D_mol_for_phi(phi_input: Any) -> None:
            phi_arr_cur = np.asarray(getattr(phi_input, "value", phi_input), dtype=np.float64)
            dstopw_cur = (1.0 - phi_arr_cur) / np.maximum(phi_arr_cur, 1e-6)
            deferred_diff_inherits: list[tuple[str, str]] = []
            for sp_name, meta in species_defs.items():
                diff_spec = meta.get("diffusion")
                fn_name = meta.get("diff_coeff_function")

                # Defer string diffusion inheritance until computed/default diffusivities are populated
                if isinstance(diff_spec, str):
                    deferred_diff_inherits.append((sp_name, diff_spec))
                    continue

                # Determine function name from diff_coeff_function or dict 'type'
                if fn_name is None and isinstance(diff_spec, dict):
                    fn_name = diff_spec.get("type", "diff_coeff")

                if fn_name is not None:
                    # 1. Look up function in species.py module first, then diff_lib
                    diff_fn = None
                    if hasattr(self, "_species_mod") and hasattr(self._species_mod, fn_name):
                        diff_fn = getattr(self._species_mod, fn_name)
                    elif hasattr(diff_lib_mod, fn_name):
                        diff_fn = getattr(diff_lib_mod, fn_name)

                    if diff_fn is not None:
                        sig = inspect.signature(diff_fn)
                        kwargs: dict[str, Any] = {}
                        if "T" in sig.parameters:
                            kwargs["T"] = T_profile
                        if "T_profile" in sig.parameters:
                            kwargs["T_profile"] = T_profile
                        if "temp" in sig.parameters:
                            kwargs["temp"] = T_profile
                        if "phi" in sig.parameters:
                            kwargs["phi"] = phi_input
                        if "S" in sig.parameters:
                            kwargs["S"] = sal_val
                        if "salinity" in sig.parameters:
                            kwargs["salinity"] = sal_val
                        if "P" in sig.parameters:
                            kwargs["P"] = P_z
                        if "pressure" in sig.parameters:
                            kwargs["pressure"] = P_z
                        if isinstance(diff_spec, dict):
                            if "m0" in sig.parameters and "m0" in diff_spec:
                                kwargs["m0"] = diff_spec["m0"]
                            if "m1" in sig.parameters and "m1" in diff_spec:
                                kwargs["m1"] = diff_spec["m1"]
                        try:
                            d_val = diff_fn(**kwargs)
                            setattr(D_mol, sp_name, d_val)
                        except Exception as e:
                            raise RuntimeError(f"Failed to compute diffusion for '{sp_name}' with {fn_name}(): {e}") from e
                    else:
                        raise AttributeError(f"Diffusion function '{fn_name}' for species '{sp_name}' not found in species.py or diff_lib.")

            # Populate default Boudreau (1997) molecular diffusivities for carbonate & water sub-species
            # when species-resolved diffusion is enabled and no explicit override was provided.
            if is_carbonate and getattr(self.mp, "species_resolved_diffusion", True):
                for sub_sp in ("CO2", "HCO3", "CO3", "Hplus", "OH"):
                    sub_meta = species_defs.get(sub_sp, {})
                    if not isinstance(sub_meta, dict) or (
                        sub_meta.get("diffusion") is None and sub_meta.get("diff_coeff_function") is None
                    ):
                        d_params = diff_lib_mod.DEFAULT_SPECIATED_DIFFUSION[sub_sp]
                        d_sub_val = diff_lib_mod.diff_coeff(
                            T=T_profile,
                            m0=d_params["m0"],
                            m1=d_params["m1"],
                            phi=phi_input,
                            S=sal_val,
                            P=P_z,
                        )
                        setattr(D_mol, sub_sp, d_sub_val)

            # Second pass for inherited string diffusivities (supports chained references too)
            for _ in range(max(1, len(deferred_diff_inherits))):
                if not deferred_diff_inherits:
                    break
                remaining: list[tuple[str, str]] = []
                for sp_name, target_sp in deferred_diff_inherits:
                    if hasattr(D_mol, target_sp) and target_sp not in dict(remaining):
                        setattr(D_mol, sp_name, getattr(D_mol, target_sp))
                    else:
                        remaining.append((sp_name, target_sp))
                if len(remaining) == len(deferred_diff_inherits):
                    break
                deferred_diff_inherits = remaining

            # Lumped mixed-phase diffusion scaling (porewater retardation)
            mixed_items = sorted(
                species_defs.items(),
                key=lambda kv: ("isotope_of" in kv[1]) if isinstance(kv[1], dict) else False,
            )
            for sp_name, meta in mixed_items:
                if not isinstance(meta, dict) or meta.get("phase") != "mixed" or not hasattr(D_mol, sp_name):
                    continue

                if is_mixed_species_dynamic(sp_name, species_defs, speciation_defs, self.mp):
                    # Dynamic partitioning f_dis(z, t) will be applied directly in the conservative
                    # two-phase transport stencil using unscaled D_mol.<sp_name>.
                    setattr(D_mol, f"{sp_name}_diss_frac", 1.0)
                    continue

                diss_frac: float | np.ndarray = 1.0
                is_companion = "isotope_of" in meta
                parent_name = meta.get("isotope_of")

                if is_companion and parent_name in species_defs:
                    parent_diss = getattr(
                        self.mp,
                        f"{parent_name}_dis_frac",
                        getattr(
                            self.mp,
                            f"{parent_name}_dissolved",
                            getattr(self.mp, "fe2_dis_frac", getattr(self.mp, "Fe2_diss", 1.0)),
                        ),
                    )
                    parent_diss_val = (
                        float(parent_diss) if np.ndim(parent_diss) == 0 else np.asarray(parent_diss, dtype=np.float64)
                    )
                    alpha_val = resolve_mixed_isotope_alpha(
                        sp_name,
                        parent_name,
                        self.mp,
                        speciation_defs=speciation_defs,
                        species_defs=species_defs,
                    )
                    if alpha_val is not None:
                        # f_dis_iso = f_dis / (f_dis + alpha_eq * (1 - f_dis))
                        # where alpha_eq = R_sorbed / R_dissolved
                        denom_iso = parent_diss_val + float(alpha_val) * (1.0 - parent_diss_val)
                        diss_frac = parent_diss_val / np.maximum(denom_iso, 1e-12)
                    else:
                        diss_frac = parent_diss_val

                    setattr(self.mp, f"{sp_name}_dis_frac", diss_frac)
                    setattr(self.mp, f"{sp_name}_dissolved", diss_frac)
                    setattr(self.mp, f"{sp_name}_sorbed", 1.0 - diss_frac)
                else:
                    part = meta.get("partition", {})
                    if isinstance(part, dict) and "dissolved" in part:
                        try:
                            part_ctx = dict(eval_ctx)
                            part_ctx["phi"] = phi_arr_cur
                            part_ctx["dstopw"] = dstopw_cur
                            if sp_name in spec_consts_by_primary:
                                part_ctx.update(spec_consts_by_primary[sp_name])
                            raw_diss = eval(str(part["dissolved"]), part_ctx)
                            diss_frac = float(raw_diss) if np.ndim(raw_diss) == 0 else np.asarray(raw_diss, dtype=np.float64)
                            setattr(self.mp, f"{sp_name}_dis_frac", diss_frac)
                            setattr(self.mp, f"{sp_name}_dissolved", diss_frac)
                            setattr(self.mp, f"{sp_name}_sorbed", 1.0 - diss_frac)
                        except Exception:
                            diss_frac = getattr(self.mp, f"{sp_name}_dissolved", getattr(self.mp, f"{sp_name}_dis_frac", getattr(self.mp, "Fe2_diss", getattr(self.mp, "fe2_dis_frac", 1.0))))
                    else:
                        diss_frac = getattr(self.mp, f"{sp_name}_dissolved", getattr(self.mp, f"{sp_name}_dis_frac", getattr(self.mp, "Fe2_diss", getattr(self.mp, "fe2_dis_frac", 1.0))))

                setattr(D_mol, sp_name, getattr(D_mol, sp_name) * diss_frac)
                setattr(D_mol, f"{sp_name}_diss_frac", diss_frac)

        _compute_D_mol_for_phi(self.mp.phi)
        self.mp._recompute_D_mol = _compute_D_mol_for_phi

        # Bioturbation & Bio-irrigation profiles
        bi_atten = getattr(self.mp, "BI_attenuation", self.mp.BI_depth)
        D_mol.D_irr = compute_bio_irrigation_alpha(z, self.mp.BI0, bi_atten)

        bt_profile = getattr(self.mp, "BT_profile", "sigmoidal")
        if bt_profile == "exponential":
            bt_atten = getattr(self.mp, "BT_attenuation", getattr(self.mp, "BT_depth", 0.03))
            D_mol.D_bio = compute_exponential_db(z, self.mp.BT0, bt_atten)
        else:
            D_mol.D_bio = compute_sigmoidal_db(z, self.mp.BT0, self.mp.BT_depth, self.mp.BT_attenuation)

        if getattr(self.mp, "compaction_mode", "steady") == "age_coupled":
            from mantis.diff_lib import (
                compute_compaction_velocities,
                compute_sediment_age,
                solve_steady_age_porosity,
            )

            w_0 = float(self.mp.w)
            phi_top_cfg = float(getattr(self.mp, "_phi_top", float(self.mp.phi.value[0])))
            phi_bot_cfg = float(getattr(self.mp, "_phi_bottom", float(self.mp.phi.value[-1])))
            adv_0 = float(getattr(self.mp, "advection", 0.0))
            tau_cfg = getattr(self.mp, "_phi_compaction_timescale", None)
            if tau_cfg is not None:
                tau_comp_sec = float(tau_cfg)
            else:
                sec_per_yr = 365.25 * 86400.0
                zd_m = float(getattr(self.mp, "_phi_z_decay", 0.02))
                if w_0 > 1e-30:
                    _, w_solid_0 = compute_compaction_velocities(w_0, adv_0, self.mp.phi.value)
                    age_yr_0 = compute_sediment_age(
                        z,
                        w_solid_0 * sec_per_yr,
                        phi=self.mp.phi.value,
                        Db=D_mol.D_bio * sec_per_yr,
                    )
                    tau_comp_sec = max(float(np.interp(zd_m, z, age_yr_0 * sec_per_yr)), zd_m / w_0 * 0.1)
                else:
                    tau_comp_sec = 100.0 * sec_per_yr

            age_0, phi_0 = solve_steady_age_porosity(
                z,
                mesh.cellVolumes,
                w_0,
                phi_top_cfg,
                phi_bot_cfg,
                tau_comp_sec,
                Db=D_mol.D_bio,
                advection=adv_0,
            )
            self.mp.phi.setValue(phi_0)
            self.mp.sediment_age = age_0
            self.mp._tau_comp_sec = tau_comp_sec
            self.mp._phi_top = phi_top_cfg
            self.mp._phi_bottom = phi_bot_cfg
            _compute_D_mol_for_phi(phi_0)

        # 9. Register boundary values on mp
        self.mp.bc_map = bc_map
        for sp_k, b_entry in bc_map.items():
            setattr(self.mp, f"bc_{sp_k}", b_entry.get("top", 0.0))

        # 10. Initial conditions and boundary constraints
        phi_val = self.mp.phi.value if hasattr(self.mp.phi, "value") else self.mp.phi
        phi_top = phi_val[0] if hasattr(phi_val, "__getitem__") else phi_val
        phi_bottom = phi_val[-1] if hasattr(phi_val, "__getitem__") else phi_val
        w_top = self.mp.w
        if hasattr(phi_val, "__getitem__") and len(phi_val) > 1 and np.ndim(self.mp.w) == 0:
            w_top = float(self.mp.w) * (1.0 - phi_bottom) / np.maximum(1.0 - phi_top, 1e-6)

        def _eval_init(init_raw: Any) -> Any:
            """Evaluate initial condition specifications (scalars, units, callables, or spatial expressions)."""
            if callable(init_raw):
                return np.asarray(init_raw(z), dtype=np.float64)
            if isinstance(init_raw, str):
                if "z" in init_raw or "np." in init_raw:
                    return np.asarray(eval(init_raw, {"z": z, "np": np}), dtype=np.float64)
                return self.Q_(init_raw).to("mol/m^3").magnitude
            return init_raw

        for sp_name in species_transport:
            var = getattr(c, sp_name)
            props = bc_map.get(sp_name, {"top": 0.0, "type": "Dirichlet", "phase": "liquid"})
            meta = species_defs.get(sp_name, {})

            # Determine prefill flag (default: False)
            if "isotope_of" in meta:
                parent_name = meta["isotope_of"]
                parent_meta = species_defs.get(parent_name, {})
                prefill = meta.get("prefill", parent_meta.get("prefill", False))
            else:
                prefill = meta.get("prefill", False)

            bc_type = props.get("type", "Dirichlet")
            is_solid = (props.get("phase") == "solid")

            if bc_type == "Robin":
                eff_phi_top = (1.0 - phi_top) if is_solid else phi_top
                J_flux = props["top"] / np.maximum(eff_phi_top, 1e-6)
                val = J_flux / w_top if w_top > 0 else 0.0

                if "init" in meta and meta["init"] is not None:
                    var.setValue(_eval_init(meta["init"]))
                elif prefill:
                    var.setValue(val)
                else:
                    var.setValue(0.0)

                bt_solutes = bool(getattr(self.mp, "BT_solutes", True))
                D_total = getattr(D_mol, sp_name, 0.0) + (
                    D_mol.D_bio if (is_solid or bt_solutes) else 0.0
                )
                if not isinstance(D_total, CellVariable):
                    D_total = CellVariable(mesh=mesh, value=D_total)

                d_left = D_total.faceValue[mesh.facesLeft.value][0]
                if d_left > 1e-20:
                    var.faceGrad.constrain(
                        [(self.mp.w * var.faceValue - J_flux) / D_total.faceValue],
                        mesh.facesLeft,
                    )
                else:
                    var.constrain(val, mesh.facesLeft)
            elif bc_type == "Dirichlet":
                val = props["top"]
                if "init" in meta and meta["init"] is not None:
                    var.setValue(_eval_init(meta["init"]))
                elif prefill:
                    var.setValue(val)
                else:
                    var.setValue(0.0)
                var.constrain(val, mesh.facesLeft)
            elif bc_type == "Neumann":
                grad = props["top"]
                if "init" in meta and meta["init"] is not None:
                    var.setValue(_eval_init(meta["init"]))
                elif prefill:
                    var.setValue(0.0)
                else:
                    var.setValue(0.0)
                var.faceGrad.constrain([grad], mesh.facesLeft)

            bot_val = float(props.get("bot", 0.0))
            var.faceGrad.constrain([bot_val], mesh.facesRight)

        # Initialize carbonate speciation diagnostics across cells if carbonate system is active
        if getattr(self.mp, "is_carbonate", False) and hasattr(self.mp, "carb_spec_top"):
            from mantis.diff_lib import compute_carbonate_speciation

            carb_spec = self.mp.carb_spec_top
            if (
                hasattr(c, "TA")
                and species_defs.get("TA", {}).get("init") is None
                and bc_map.get("TA", {}).get("type", "Dirichlet") in ("Dirichlet", "dissolved")
            ):
                c.TA.setValue(carb_spec["TA"])
            if (
                hasattr(c, "DIC")
                and species_defs.get("DIC", {}).get("init") is None
                and bc_map.get("DIC", {}).get("type", "Dirichlet") in ("Dirichlet", "dissolved")
            ):
                c.DIC.setValue(carb_spec["DIC"])
            if hasattr(c, "CO3"):
                c.CO3.setValue(carb_spec["CO3"])
            if hasattr(c, "HCO3"):
                c.HCO3.setValue(carb_spec["HCO3"])
            if hasattr(c, "CO2"):
                c.CO2.setValue(carb_spec["CO2"])
            if hasattr(c, "pH"):
                c.pH.setValue(carb_spec["pH"])
            if hasattr(c, "Hplus"):
                c.Hplus.setValue(carb_spec["Hplus"] * 1000.0)

            compute_carbonate_speciation(c, self.mp)

        # Restore state if specified
        if self.mp.state_data:
            read_state(c, self.mp.state_data, z=z)

        # Evaluate equilibrium acid-base/complexation sub-species under fixed pH before solver snapshots c_numpy
        if not is_carbonate and getattr(self.mp, "has_dynamic_speciation", False):
            evaluate_acid_base_speciation(c, self.mp)

        # Evaluate mixed-phase dissolved/sorbed fractions & isotope companions from initial state
        evaluate_mixed_phase_fractions(c, self.mp, update_mp=True)

        check_peclet_numbers(mesh, self.mp, D_mol, species_transport, bc_map)

        self.mp._iso_stds = iso_stds
        if getattr(self.mp, "server_mode", False):
            from mantis.server import parse_server_returns, parse_server_waits_for

            if not getattr(self.mp, "server_socket", None):
                env_sock = os.environ.get("MANTIS_SERVER_SOCKET")
                if env_sock:
                    self.mp.server_socket = env_sock
                else:
                    exp_name = str(getattr(self.mp, "experiment", "mantis")).replace("/", "_")
                    self.mp.server_socket = f"/tmp/mantis_{exp_name}.sock"

            self.mp._server_input_specs = parse_server_waits_for(
                getattr(self.mp, "server_waits_for", []),
                species_transport=species_transport,
                bc_map=bc_map,
                species_defs=species_defs,
                iso_stds=iso_stds,
            )
            self.mp._server_return_specs = parse_server_returns(
                getattr(self.mp, "server_returns", None),
                species_transport=species_transport,
            )

        self._c = c
        self._k = k
        self._species_transport = species_transport
        self._species_all = species_all
        self._D_mol = D_mol
        self._bc_map = bc_map
        self._mesh = mesh

        return self.mp, c, k, species_transport, z, D_mol, eq_mod.diagenetic_reactions

    def run(self, plot_queue=None, **override_kwargs) -> DiageneticModelResult:
        """Run the reactive transport simulation to completion or steady state.

        After the solver finishes, runs :func:`check_reactant_coexistence` by
        default (controlled by ``check_reactant_coexistence=True``) and writes
        simulation report files via :meth:`DiageneticModelResult.save_report`
        by default (controlled by ``save_report=True``).

        Parameters
        ----------
        plot_queue : multiprocessing.Queue or None, optional
            Queue for streaming video frames to the background video renderer.
        **override_kwargs : Any
            Convenience overrides for model configuration parameters before running
            (forwarded to :meth:`configure`).

        Returns
        -------
        DiageneticModelResult
            Results object containing state variables, parameters, grid, and output helpers.

        """
        if override_kwargs:
            self.configure(**override_kwargs)

        # Record simulation start metrics
        import tempfile
        import time
        from datetime import datetime

        run_start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cpu_start = time.process_time()
        wall_start = time.perf_counter()

        orig_state_data = self.p_dict.get("state_data")
        max_refinements = max(0, int(self.p_dict.get("max_auto_refinements", 2)))
        initial_grid_points: int | None = None
        auto_refine_passes = 0
        step = 0
        diag_rxn_func = None

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                for refine_iter in range(max_refinements + 1):
                    self.setup()
                    if refine_iter == 0:
                        initial_grid_points = len(self.mp.z)
                    self.mp.run_start_time = run_start_datetime

                    plotter = None
                    video_dt = getattr(self.mp, "video_dt", None)
                    active_plot_queue = plot_queue
                    if active_plot_queue is None and video_dt is not None:
                        if not self.layout_file.exists():
                            self._exit_with_missing_file_error(
                                self._orig_layout,
                                "plot layout file (required for video recording)",
                            )
                        output_path = f"{self.mp.plot_name}.pdf"
                        video_path = os.path.abspath(f"{self.mp.plot_name}.mp4")
                        plotter = LivePlotter(
                            layout_path=self.mp.layout_file,
                            display_length=self.mp.display_length,
                            output_path=output_path,
                            video_path=video_path,
                            gui=False,
                            max_queue_size=getattr(self.mp, "video_queue_size", 100),
                            resume_threshold=getattr(self.mp, "video_resume_threshold", 50),
                            video_dpi=getattr(self.mp, "video_dpi", 120),
                            video_workers=getattr(self.mp, "video_workers", None),
                        )
                        plotter.start()
                        active_plot_queue = plotter.queue

                    try:
                        diag_rxn_func = self.mp.reactions_module.diagenetic_reactions

                        def default_equilibrium_reactions(mp, c, k, f, RATES, dt):
                            inst_rxns = getattr(mp, "instantenous_reactions", [])
                            for r in inst_rxns:
                                sig = inspect.signature(r[0])
                                if "f" in sig.parameters:
                                    r[0](c, r[1], mp, dt, RATES, f=f)
                                else:
                                    r[0](c, r[1], mp, dt, RATES)
                            return f, RATES

                        step, max_change = run_solver(
                            self.mp,
                            self._c,
                            self._species_all,
                            self._species_transport,
                            self._k,
                            diag_rxn_func,
                            default_equilibrium_reactions,
                            self._mesh,
                            self._D_mol,
                            self._bc_map,
                            self.mp.z,
                            plot_queue=active_plot_queue,
                        )
                    finally:
                        if plotter:
                            plotter.stop()

                    # Run post-simulation reactant coexistence diagnostic by default
                    fronts = None
                    if getattr(self.mp, "check_reactant_coexistence", True):
                        try:
                            from .diff_lib import check_reactant_coexistence

                            fronts = check_reactant_coexistence(
                                mesh_or_z=self._mesh,
                                c=self._c,
                                k=self._k,
                                D_mol=self._D_mol,
                                verbose=True,
                                force_grid_report=bool(
                                    getattr(self.mp, "grid_diagnostics", False)
                                ),
                                current_grid_setup=self.mp.grid_setup,
                            )
                        except Exception as e:
                            print(f"[Warning] Reactant coexistence diagnostic failed: {e}")

                    has_warnings = bool(fronts and any(r.get("is_warning") for r in fronts))
                    can_refine = (
                        has_warnings
                        and getattr(self.mp, "auto_refine_grid", True)
                        and refine_iter < max_refinements
                        and getattr(self.mp, "max_steps", None) != 0
                        and not getattr(self.mp, "server_mode", False)
                    )
                    if can_refine:
                        try:
                            from .diff_lib import recommend_grid_setup, save_state

                            rec = recommend_grid_setup(
                                mesh_or_z=self._mesh,
                                front_results=fronts,
                                verbose=False,
                                force=True,
                                refine_only=True,
                                current_grid_setup=self.mp.grid_setup,
                            )
                            if (
                                rec is not None
                                and rec.get("grid_setup")
                                and rec["n_recommended"] <= max(5000, 4 * rec["n_current"])
                                and rec["grid_setup"] != self.mp.grid_setup
                            ):
                                tmp_state = Path(tmpdir) / f"auto_refine_state_{refine_iter}.npz"
                                save_state(self._c, tmp_state, mp=self.mp)
                                print(
                                    f"[MANTIS] Auto-refining grid (pass {refine_iter + 1}/{max_refinements}): "
                                    f"{rec['n_current']} -> {rec['n_recommended']} cells. "
                                    "Interpolating state onto new grid and re-running..."
                                )
                                self.p_dict["grid_setup"] = rec["grid_setup"]
                                self.p_dict["state_data"] = str(tmp_state)
                                auto_refine_passes += 1
                                continue
                        except Exception as e:
                            print(f"[Warning] Automatic grid refinement skipped: {e}")

                    break
        finally:
            self.p_dict["state_data"] = orig_state_data

        self.mp.grid_auto_refined = auto_refine_passes > 0
        self.mp.grid_auto_refine_passes = auto_refine_passes
        self.mp.initial_grid_points = (
            initial_grid_points if initial_grid_points is not None else len(self.mp.z)
        )
        if auto_refine_passes > 0:
            from .diff_lib import format_grid_setup_lines

            pass_word = "pass" if auto_refine_passes == 1 else "passes"
            lines = [
                f"\n[MANTIS] Final Auto-Refined Grid Summary "
                f"({auto_refine_passes} {pass_word}: {self.mp.initial_grid_points} -> {len(self.mp.z)} cells):"
            ]
            lines.extend(format_grid_setup_lines(self.mp.grid_setup, indent="  "))
            print("\n".join(lines))

        max_steps = getattr(self.mp, "max_steps", None)
        converged = "Yes" if (max_steps is None or step < max_steps) else "No"
        total_time = getattr(self.mp, "current_time", getattr(self.mp, "t_end", 0.0))

        cpu_elapsed = time.process_time() - cpu_start
        wall_elapsed = time.perf_counter() - wall_start
        self.mp.cpu_time = cpu_elapsed
        self.mp.wall_time = wall_elapsed

        result = DiageneticModelResult(
            mp=self.mp,
            c=self._c,
            k=self._k,
            species_list=self._species_all if hasattr(self, "_species_all") else self._species_transport,
            z=self.mp.z,
            D_mol=self._D_mol,
            diagenetic_reactions=diag_rxn_func,
            converged=converged,
            step=step,
            total_time=total_time,
            cpu_time=cpu_elapsed,
            wall_time=wall_elapsed,
        )

        # Automatically generate simulation report upon completion
        if getattr(self.mp, "save_report", True):
            try:
                report_dir = getattr(self.mp, "report_dir", None)
                result.save_report(output_dir=report_dir)
            except Exception as e:
                print(f"[Warning] Automatic report generation failed: {e}")

        from importlib.metadata import PackageNotFoundError, version

        def _get_version(pkg_name: str) -> str:
            try:
                return version(pkg_name)
            except PackageNotFoundError:
                return "dev"

        self._display_warranty(_get_version)

        return result

    def _display_warranty(self, version_func):
        """Display warranty and citation information."""
        import datetime

        warranty_text = (
            f"\n"
            f"Mantis {version_func('mantis_rtm')}  \n Copyright (C) 2026 - "
            f"{datetime.date.today().year}  Ulrich G.Wortmann\n"
            f"This program comes with ABSOLUTELY NO WARRANTY\n"
            f"This is free software, and you are welcome to redistribute it\n"
            f"under certain conditions; See the LICENSE file for details.\n\n"
            f"If you use Mantis for your research, please cite:\n\n"
            f"Wortmann, UG (2026). https://doi.org/10.5281/zenodo.24324141\n"
        )
        print(warranty_text)
