

# User facing functions and methods

This guide provides a concise yet context-rich reference for the primary user-facing functions, methods, and parameters in Mantis. It bridges the gap between high-level walkthrough tutorials and the raw API index, explaining what each parameter controls, typical values, default behaviors, and when or why you should adjust it.


## Model Interface


### `model.DiageneticModel`

The entry class for setting up, compiling, and executing a diagenetic reactive-transport simulation.

    from mantis import DiageneticModel
    
    model = DiageneticModel(
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        equations="equations.py",
        layout="plot_layout.py",
        experiment="my_run",
    )

-   `species` (str | Path, default: `"species.py"`):
    -   **Context**: Defines the chemical species, phases (`"liquid"`, `"solid"`, `"mixed"`), molecular diffusion coefficients, boundary conditions, and isotope companions.
    -   **When to set**: Point to a custom filename or shared definition if organizing multi-experiment directories.

-   `reactions` (str | Path | None, default: `"reactions.py"`):
    -   **Context**: Declares primary chemical reaction stoichiometries, Monod-style substrate limiters, and inhibition terms.
    -   **When to set**: Set to `None` if running a conservative or purely physical transport benchmark without diagenetic reactions.

-   `constants` (str | Path | None, default: `"reaction_constants.py"`):
    -   **Context**: Defines the rate constants, half-saturation constants, and equilibrium coefficients via `get_reaction_constants(pH, phi)`.
    -   **When to set**: Use when switching between alternative rate parameter sets (e.g., fast vs. slow organic matter degradation).

-   `equations` (str | Path | None, default: `None`):
    -   **Context**: Name of the pre-compiled Python equation file assembled by Mantis from declarative reactions.
    -   **When to set**: Leave as `None` or `"equations.py"` for automatic code generation and updates. Mantis inspects timestamps and regenerates equations when reaction definitions change.

-   `limiters` (str | Path | None, default: `None`):
    -   **Context**: Custom limitation and inhibition functions if overriding the standard Monod/hyperbolic forms.
    -   **When to set**: Only needed when using non-standard or user-written rate formulation expressions.

-   `layout` (str | Path, default: `"plot_layout.py"`):
    -   **Context**: Declarative configuration for live simulation monitoring and post-run summary plots.
    -   **When to set**: Specify a different layout file if generating specialized multi-panel figures for different sub-systems.

-   `experiment` (str | None, default: `None`):
    -   **Context**: Output prefix for generated artifacts (`<experiment>.pdf`, `<experiment>.csv`, `<experiment>_state.npz`, `<experiment>.mp4`).
    -   **When to set**: Defaults to the caller script&rsquo;s stem name (e.g., `run_velde_fast`). Set explicitly when looping over parameter sweeps or batch runs to avoid overwriting outputs.


### `model.configure`

Configures physical dimensions, numerical mesh, environmental conditions, transport dynamics, time-stepping, and solver tolerances. All physical quantities can be specified as unit strings (e.g., `"10 cm"`, `"2 kyr"`, `"0.2 cm/yr"`); Mantis handles automatic conversion into SI units.

    model.configure(
        grid_setup=[
            ["0 cm", "0.1 cm", "0.1 mm", "0.05 mm"],
            ["0.1 cm", "4.0 cm", "0.05 mm", "0.05 mm"],
            ["4.0 cm", "50 cm", "0.05 mm", "1.0 cm"],
        ],
        t_end="2 kyr",
        dt_max="1 year",
        w="0.2 cm/yr",
        phi=0.8,
        temp=[10.0, 10.1],
        salinity=35.0,
        pressure=1.013,
        bioturbation={"BT0": "4 cm^2/year", "depth": "6 cm", "attenuation": "2 cm"},
    )


#### Grid & Geometry

-   `grid_setup` (list of 4-element lists):
    -   **Format**: `[[start, stop, start_dz, stop_dz], ...]`
    -   **Context**: Defines piecewise grid domains with geometric or spline transitions.
    -   **When to set**: Critical for resolving thin, sharp reaction fronts (such as oxic/suboxic boundaries or the SMTZ) with sub-millimeter spacing while smoothly expanding cell size at depth to keep computation fast.
-   `max_depth` (str | float, optional):
    -   **Context**: Deprecated/ignored during `setup()`; unconditionally overwritten by `float(mesh.faceCoordinates[-1])` from `grid_setup` (whose default spans `0.5 m` via `[[0.0, 0.5, 0.0001, 0.01]]`). Use `grid_setup` to control domain depth.
-   `display_length` (str | float, optional):
    -   **Context**: Depth window shown in summary plots and videos.
    -   **When to set**: Set when the computational column extends to 5 m to capture deep boundary effects, but the geochemical action of interest is concentrated in the top 20 cm.


#### Time & Stepping

-   `t_end` (str | float, default: `"1 kyr"`):
    -   **Context**: Total physical time to integrate.
    -   **When to set**: Ensure `t_end` exceeds the transit time ($L/w$) or diffusive equilibration timescale ($L^2 / D$) if seeking steady-state profiles.
-   `dt_init` (str | float, default: `"1 day"`):
    -   **Context**: Initial time step size.
    -   **When to set**: Decrease if the simulation encounters convergence difficulties during early transients.
-   `dt_max` (str | float, default: `"1 year"`):
    -   **Context**: Maximum cap on time-step expansion.
    -   **When to set**: Set smaller for dynamic, rapidly changing systems; relax to larger values (e.g., `"10 year"`) when marching toward deep diagenetic steady state.
-   `max_steps` (int | None, default: `None`):
    -   **Context**: Optional hard upper limit on total adaptive time steps.
-   `dt_tolerance` / `steady_state_tolerance` (float, default: `1e-5`):
    -   **Context**: Aliases setting the `dt`-independent spatial-L2 RMS rate-of-change threshold in `"(mol/m^3)/yr"` used to declare steady state and trigger early completion (adaptive step-size growth is controlled by Newton iteration counts, not `dt_tolerance`).


#### Transport & Environment

-   `w` (str | float | callable, default: `"0.2 cm/yr"`):
    -   **Context**: Sediment burial accumulation rate (e.g., `"0.2 cm/yr"`) or time-dependent callable `w(t)` returning `m/s`. Advects solids downward and drives porewater advection.
    -   **When to set**: Always set for accumulating marine or lacustrine sediment columns.
-   `advection` (str | float, default: `0.0`):
    -   **Context**: Additional porewater fluid advection velocity (e.g., `"10 cm/yr"` upwards in methane seep or cold vent systems).
    -   **When to set**: Essential for cold vents, groundwater discharge, or compaction-driven upward advection.
-   `phi` (float | dict | callable | list | ndarray, default: `0.8`):
    -   **Context**: Sediment porosity. May be a constant float, a `dict` defining an exponential compaction profile (keys: `"top"`, `"bottom"` / `"inf"`, `"half_depth"` / `"z_half"` or `"decay"` / `"z_decay"`, plus optional `"compaction_mode"` in `{"steady", "prescribed", "age_coupled"}` and `"compaction_timescale"`; automatically calls [`compute_porosity_profile`](#org990f42f)), a callable `phi(z)` or time-dependent `phi(z, t)` accepting depth `z` [m] (and time `t` [s]), or a pre-computed `list` / `ndarray` matching the grid length. Note that passing a `list` or `ndarray` uses the values directly without calling `compute_porosity_profile`.
    -   **When to set**: Set based on core measurements. Porosity scales solute inventories and governs tortuosity corrections ($D_{\text{sed}} = D_0 / (1 - \ln \phi^2)$).
-   `temp` (float | list | ndarray, required):
    -   **Context**: Sediment temperature [°C]. Can be a constant, a two-element list `[T_top, T_bottom]` imposing a linear geothermal gradient, or a 1D array of length `grid_points`. Must be explicitly set via `model.configure(...)` (Mantis exits with an error if omitted).
    -   **When to set**: Required for every simulation; affects temperature-dependent molecular diffusion coefficients, seawater viscosity, and carbonate thermodynamics.
-   `salinity` (float | str, required):
    -   **Context**: Bottom-water practical salinity in PSU (accepts strings like `"34.5 psu"`; use `0.0` for freshwater). Must be explicitly set via `model.configure(...)` or inside `speciation["carbonate_system"]["salinity"]` (Mantis exits with an error if omitted; standalone `diff_lib` helpers default to `0.0` PSU). Precedence: `model.configure(...)` > `speciation["carbonate_system"]["salinity"]`.
-   `pressure` (float | str, required):
    -   **Context**: Total pressure at the sediment-water interface (SWI) in bar (accepts Pint unit strings such as `"50 bar"`, `"1 atm"`, `"500 dbar"`). Must be explicitly set via `model.configure(...)` or inside `speciation["carbonate_system"]["pressure"]` (Mantis exits with an error if omitted; standalone `diff_lib` helpers default to `1.0` bar). Combined with seawater density to form the hydrostatic pressure depth profile $P(z) = P<sub>0</sub> + &rho;<sub>\text{sw}</sub> g z &times; 10<sup>-5</sup>\\ \text{bar}$. Precedence: `model.configure(...)` > `speciation["carbonate_system"]["pressure"]`.
-   `pH` (float, default: `7.5`):
    -   **Context**: Fixed sediment pH when `carbonate_system` is not enabled (can also be set at module level as `pH = 7.5` in `species.py`). Passed to `get_reaction_constants` and used in acid-base speciation/solubility calculations.
-   `carbonate_equilibrium_chemistry` (dict, optional):
    -   **Keys**: `"bc_top"` (any two of `DIC`, `TA`, `pH`), `"bc_bot"`, `"salinity"`, `"pressure"`, `"ph_scale"` (`"free"` or `"total"`), `"adjust_omega"` (`bool`, default `False` — only adjusts boundary `TA~/~DIC~/~pH` to $\Omega_{\text{calcite}} = 1$ when explicitly set `True`, which requires `Ca2`), `"water_ionization"` (`bool`, default `True`), `"include_borate"` (`bool`, default `False`). Typically declared directly under `speciation["carbonate_system"]` in `species.py`.
-   `diffusive_boundary_layer` / `dbl` (str | float, default: `0.0`):
    -   **Context**: Stagnant boundary layer thickness above the sediment-water interface (e.g., `"1 mm"`). Free-water transport across the DBL uses molecular diffusion ($D_{\text{mol}} \cdot (1 - \ln \phi_0^2)$) only, without biodiffusion.
    -   **When to set**: Include when modeling micro-sensor benthic chamber experiments or low-energy deep-sea environments where DBL controls solute influx.
-   `bioturbation` (dict):
    -   **Keys**: `"BT0"` (biodiffusion coefficient, e.g., `"4 cm^2/yr"`), `"depth"` (mixed layer depth, e.g., `"6 cm"`), `"attenuation"` / `"decay"` (transition decay width, e.g., `"2 cm"`), `"profile"` (`"sigmoidal"` default or `"exponential"`), `"solutes"` (`bool`, default `True` — applies $D_b(z)$ to porewater solutes as well as solids per Meysman et al., 2005; set `False` for solid-only mixing).
    -   **When to set**: Set whenever benthic macrofaunal mixing of sediment grains and interstitial water is present in upper sediment layers.
-   `bioirrigation` (dict):
    -   **Keys**: `"BI0"` (irrigation rate constant, e.g., `"182.6 /year"`), `"depth"`, `"attenuation"`, `"profile"`.
    -   **When to set**: Set when burrow-ventilating infauna pump bottom water into pore fluids, enhancing solute exchange independently of particle mixing.
-   `species_resolved_diffusion` (bool, default: `True`):
    -   **Context**: Enables species-resolved differential diffusion for lumped acid-base pools (e.g., `DIC`, `TA`, `H2S_tot`). Set to `False` for legacy single-diffusivity lumped transport.
-   `isotopes` (bool, default: `True`):
    -   **Context**: Enables automatic synthesis and tracking of isotopic companions and fractionation matrices when defined in `species.py`.
-   `thermodynamics_file` (str | Path | None, default: `None`):
    -   **Context**: Optional path to a custom thermodynamic database module overriding or extending Amend & Shock (2001) for bioenergetic reactions.
-   `activity_model` (str, optional):
    -   **Context**: Aqueous ionic activity model (`"ideal"`, `"davies"`, or `"b_dot"`; defaults to `"ideal"` at `salinity == 0` and `"b_dot"` for `salinity > 0`).
-   `dG_atp` (float | str, optional):
    -   **Context**: Model-wide default ATP synthesis energy threshold [kJ/mol] for Jin&ndash;Bethke bioenergetic reactions.


#### Solver & Convergence

-   `solver` (str, default: `"monolithic"`):
    -   **Context**: Numerical solver engine. Mantis uses a monolithic coupled block Newton method.
-   `newton_tol` (float, default: `1e-3`):
    -   **Context**: Convergence tolerance for block Newton iterations.
-   `newton_norm` (str, default: `"linf"`):
    -   **Context**: Residual norm metric (`"linf"` for maximum cell error or `"wrms"` for weighted root-mean-square).
-   `use_numerical_jacobian` (bool, default: `False`):
    -   **Context**: Fallback to finite-difference numerical Jacobian if analytical Jacobian derivation is skipped or disabled.
-   `blas_threads` (int | None, default: `None`):
    -   **Context**: Maximum BLAS/LAPACK threads used during linear solves (`None` uses the automatic policy).
-   `check_reactant_coexistence` (bool, default: `True`):
    -   **Context**: Diagnostic check run after `model.run()` verifying mutual exclusivity of incompatible chemical species (e.g., dissolved $\ce{O2}$ and $\ce{H2S}$) and front resolution.
-   `grid_diagnostics` (bool, default: `False`):
    -   **Context**: Forces printing the post-simulation grid coarsening report from [`check_reactant_coexistence`](#org26d98a6) even when cell savings are <= 35%.
-   `save_report` (bool, default: `True`):
    -   **Context**: Automatically writes Org-mode, CSV, and text summary reports after `model.run()`.
-   `report_dir` (str | Path | None, default: `None`):
    -   **Context**: Output directory for automatically generated simulation reports (defaults to `<model_dir>/logs/`).


#### Live Video Recording

-   `video` / `video_dt` (str | float | None, default: `None`):
    -   **Context**: Frequency at which frames are rendered to an MP4 video (e.g., `"10 yr"`). Set to `None` to disable.
-   `video_dpi` (int, default: `120`):
    -   **Context**: Video resolution DPI.
-   `video_workers` (int | None, optional):
    -   **Context**: Worker process pool size for background video frame encoding.
-   `video_queue_size` (int, default: `100`):
    -   **Context**: Maximum number of buffered frames in the video queue.
-   `video_resume_threshold` (int, default: `50`):
    -   **Context**: Queue occupancy threshold at which consumer processes proactively wake waiting producers.


#### Server / Lock-Step Coupling Mode

-   `server_mode` (bool, default: `False`):
    -   **Context**: Enables persistent Unix domain socket (`AF_UNIX`) IPC coupling (see [`MantisClient`](#org0fada1d) and Tutorial 2).
-   `server_waits_for_steady_state` (bool, default: `False`):
    -   **Context**: Spins up the column to steady state before entering the IPC request loop.
-   `server_waits_for` (list of str, optional):
    -   **Context**: Ordered input parameter specifications expected on every step (e.g., `"species.POC.bc_top"`, `"w"`, `"phi"`).
-   `server_returns` (list of str | None, optional):
    -   **Context**: Ordered output metrics returned after each step (e.g., `"top.flux.O2"`, `"bottom.flux.FeS"`).
-   `server_socket` (str | None, optional):
    -   **Context**: Filesystem path for the Unix domain socket.
-   `server_timeout` (float | None, optional):
    -   **Context**: Optional socket timeout in seconds.


### `model.run`

Executes the simulation until `t_end` or steady-state convergence, returning a `DiageneticModelResult` object.

    result = model.run()
    # Optional: pass keyword overrides directly
    result = model.run(t_end="5 kyr", dt_max="0.5 year")

-   `plot_queue` (multiprocessing.Queue | None, optional):
    -   **Context**: Frame queue for live streaming during video generation. Handled automatically when `video_dt` is set.
-   `**override_kwargs`:
    -   **Context**: Any parameter accepted by `model.configure` can be passed directly to `model.run` as an override without modifying previous configuration calls.


### `model.DiageneticModelResult`

Container returned by `model.run()` holding simulation state, parameters, diagnostics, and export helpers.

-   **Attributes**:
    -   `mp` (`data_container`): Master model parameter container.
    -   `c` (`data_container`): Concentration state variables for each species.
    -   `k` (`data_container`): Reaction rate constants and half-saturation parameters.
    -   `species_list` (list of str): All model species (including diagnostic and speciated species).
    -   `z` (numpy.ndarray): Cell-center depth coordinates [m].
    -   `D_mol` (`data_container`): Molecular and bioturbation diffusion coefficient profiles [m<sup>2</sup>/s].
    -   `diagenetic_reactions` (callable): Compiled reaction rate evaluation function.
    -   `converged` (str): Completion indicator (`"Yes"` if `max_steps` was not reached, else `"No"`).
    -   `step` (int): Total adaptive time steps completed.
    -   `total_time` (float): Total simulated physical time [s].
    -   `df` (pandas.DataFrame | None): Saved results DataFrame (populated after `save_csv()`).
    -   `fqfn` (str | Path | None): Path to the saved CSV file.
    -   `cpu_time` (float): Elapsed CPU time [s].
    -   `wall_time` (float): Elapsed wall-clock time [s].


### `result.save_csv`

Exports full depth-resolved numerical simulation results to a CSV table.

    df, fqfn = result.save_csv()

-   **Returns**:
    -   `df` (pandas.DataFrame): DataFrame containing depth (`z`, in meters), porosity (`phi`), burial velocity (`w`), concentrations (`c_<species>` in $\text{mol/m}^3$), net and process-specific reaction rates (`f_<species>`, `f_<key>` in $\text{mol/(m}^3\cdot\text{s)}$), diffusion coefficients (`D_<species>`, `D_bio`, etc.), calculated isotopic delta values (e.g., `d34S_SO4`, `d_SO4` in mUr), and carbonate diagnostics when active (`pH`, `c_CO3`, `c_HCO3`, `c_CO2`, `Omega_calcite`).
    -   `fqfn` (Path): Fully qualified filesystem path to the saved CSV file (`<experiment>.csv`).
-   **When to use**: Call to export data for post-processing in external tools, plotting with Seaborn/Matplotlib, or archive generation.


### `result.save_state`

Saves the complete numerical state arrays to a compressed NumPy `.npz` archive.

    archive_path = result.save_state()  # saves to <experiment>_state.npz
    # Or specify explicit path:
    archive_path = result.save_state("checkpoints/spinup_state.npz")

-   `filepath` (str | Path | None, default: `None`):
    -   **Context**: Destination file path. If `None`, defaults to `<experiment>_state.npz` in the model script directory.
-   **When to use**: Essential for multi-stage spinups, restarting prolonged simulations, or performing scenario analyses where one steady-state provides the initial condition for transient pertubations.


### `result.save_report`

Generates simulation documentation reports and publication-ready tables by delegating to [`generate_simulation_report`](#org582e77a).

    report = result.save_report(
        output_dir=None,
        save_csv_tables=True,
        save_org_file=True,
        save_txt_summary=True,
    )

-   `output_dir` (str | Path | None, default: `None`): Output folder (defaults to `<model_dir>/logs/`).
-   `save_csv_tables` (bool, default: `True`): Export individual CSV tables.
-   `save_org_file` (bool, default: `True`): Export formatted Org-mode document with LaTeX equations.
-   `save_txt_summary` (bool, default: `True`): Export plaintext summary.
-   **Returns**: `dict` containing paths and DataFrames of the generated tables.


### `result.plot_summary()`

Renders a multi-panel publication-grade PDF plot based on the layout specification.

    pdf_path = result.plot_summary()
    # Or override layout / output name:
    pdf_path = result.plot_summary(layout_file="detailed_layout.py", outfile="final_figure.pdf")

-   `layout_file` (str | Path | None, default: `None`):
    -   **Context**: Layout script declaring the arrangement of panels, axis scalings, and units. If omitted, uses the layout passed to `DiageneticModel`.
-   `outfile` (str | None, default: `None`):
    -   **Context**: Destination PDF path. Defaults to `<experiment>.pdf`.
-   **When to use**: Call at the end of the driver script to immediately inspect the simulated profiles.


### `get_reaction_constants`

User-defined function placed in `kinetic_constants.py` that supplies rate constants and thresholds as unit-aware dictionaries.

    def get_reaction_constants(pH: float, phi: float) -> dict:
        return {
            "POC_fast": "10 1/year",
            "K_SO4": "0.9 umol/cm^3",
            "FeS_sp": "10**-3.5 mol/l",
        }

-   `pH` (float): Column pH passed from model configuration (`pH` in `species.py` or `model.configure`); allows calculation of pH-dependent mineral solubilities or kinetic constants (when dynamic carbonate chemistry is enabled, MANTIS automatically uses spatially resolved `c.Hplus` and depth-dependent `Ksp_calcite` / `Ksp_aragonite`).
-   `phi` (float | ndarray): Sediment porosity; enables porosity-dependent rate adjustments.
-   **When to modify**: Adjust this file whenever calibrating reaction rates against empirical concentration profiles, testing parameter sensitivities, or altering chemical equilibrium constants.


### `get_total_delta`

Calculates bulk, phase-weighted isotopic delta values (e.g., total buried sulfur $\delta^{34}\text{S}$) across combined liquid and solid pools.

    from mantis import get_total_delta
    
    d34S_burial = get_total_delta(
        result.c,
        result.mp,
        species="SO4, H2S_tot, FeS",
        isotope_standard="S",
        index=-1,
    )
    print(f"Total buried d34S: {d34S_burial:.2f} mUr")

-   `c`: Simulation concentration state container (`result.c`).
-   `mp`: Model parameters container (`result.mp`).
-   `species` (str | Sequence[str], default: `"SO4, H2S_tot, FeS"`): Comma-separated list or sequence of species to aggregate into the elemental isotope budget.
-   `isotope_standard` (str | float | None, default: `"S"`): Element standard name (e.g., `"S"` for VCDT, `"C"` for VPDB) looked up in `mp.isotope_standards` / `mp`, or direct reference ratio. If `None`, defaults to `"S"`.
-   `index` (int | None, default: `-1`): Spatial index where the budget is computed. `-1` evaluates burial at the bottom boundary; `0` evaluates influx at the surface; `None` computes across the entire depth column.
-   **When to use**: Use to verify column-wide isotopic mass conservation or compute net isotopic signatures of buried sediments.


## Plot Interface

Mantis uses a declarative plot system configured in `plot_layout.py`. Individual panels are created using specification dictionaries or convenience wrapper classes (`liquid_species`, `solid_species`, `reaction_rates`, `isotopes`), which are then arranged in a 2D grid matrix via `plot_panels`.

    # Arranging panels: 2 rows of subplots
    plot_panels = [
        [liquid_panel, solid_panel],   # Row 1: porewater solutes & solid minerals
        [rates_panel, isotopes_panel], # Row 2: reaction rates & isotope delta signatures
    ]

Global layout options include:

-   `colormap` (str, default: `"default"`): Color palette choice.
-   `colormap_override` (dict): Custom styling for individual species (e.g., `{"D_bio": {"color": "#bbbbbb", "lw": 2, "fill_only": True}}`).
-   `z_scale` (str, default: `"lin"` or `"log"`): Vertical depth axis scale.
-   `z_lim` (tuple, default: `(0, 1)`): Depth axis limits `(z_min, z_max)` in meters.


### `liquid_species`

Configures subplots displaying dissolved porewater solute concentrations.

    panel_solutes = liquid_species({
        "species": ["SO4", "H2S_tot", "O2", "Fe2_liq"],
        "units": "mmol/l",
        "scale": "lin",          # 'lin' or 'log'
        "lim": (0, 30),          # axis min and max in specified units
    })

-   `species` (list of str): List of dissolved species names corresponding to entries in `species.py`.
-   `units` (str, default: internal $\text{mol/m}^3$): Display units (e.g., `"mmol/l"`, `"umol/l"`, `"uM"`, `"mM"`). Mantis automatically performs unit conversion.
-   `scale` (str, default: `"linear"`): Axis scale: `"lin"` or `"log"`. Logarithmic scaling is ideal when trace species (e.g., nanomolar oxygen) coexist on the same panel as millimolar sulfate.
-   `lim` (tuple, optional): Explicit limits `(min, max)` in designated units.
-   `broken_axis` / `lim` with 4 elements (tuple, optional): Generates a split axis (e.g., `(0, 2, 20, 30)`) to display low and high concentrations without wasting space on empty intervals.


### `solid_species`

Configures subplots displaying particulate and solid mineral phases.

    panel_minerals = solid_species([
        {
            "species": ["POC"],
            "units": ["wt"],
            "relative_to": "C",
            "scale": "lin",
            "lim": (0, 3),
        },
        {
            "species": ["FeS", "Fe3"],
            "units": ["wt"],
            "relative_to": "Fe",
            "scale": "lin",
            "lim": (0, 1),
        },
    ])

-   `species` (list of str): Solid species names (e.g., `["POC"]`, `["FeS", "Fe3"]`).
-   `units` (str | list of str): Display units:
    -   `"wt"` or `"percent"`: Weight percent of dry sediment (standard for sediment geochemical records).
    -   `"umol/g"`: Micromoles per gram dry sediment.
    -   `"mmol/l"`: Concentrations per volume of sediment.
-   `relative_to` (str, optional): Target element for weight percent conversion (e.g., `"C"` for POC wt% carbon; `"Fe"` for iron mineral wt% iron).
-   `scale` (str, default: `"linear"`): `"lin"` or `"log"`.
-   `lim` (tuple, optional): Axis limits `(min, max)`.


### `reaction_rates`

Configures subplots displaying rates of chemical transformations.

    panel_rates = reaction_rates({
        "species": ["POC", "SO4", "H2S_tot", "FeS"],
        "units": "umol/(cm^3*yr)",  # optional display unit
        "scale": "symlog",           # standard for rates spanning orders of magnitude
        "lim": (-1e-2, 1e-2),
    })

-   `species` (list of str): Chemical species whose net production or consumption rates should be plotted, or individual reaction names. You can also include physical transport profiles such as `"D_bio"` (biodiffusion) or `"bioirrigation"` to visualize biological mixing alongside reaction kinetics.
-   `units` (str, optional): Unit for reaction rates (e.g., `"umol/(cm^3*yr)"`, `"mol/(m^3*s)"`). Defaults to $\text{mol}&sdot;\text{m}<sup>-3</sup>&sdot;\text{s}<sup>-1</sup>$.
-   `scale` (str, default: `"symlog"`): Symmetrical logarithmic scaling, accommodating both positive (net production) and negative (net consumption) rates with a smooth linear region around zero.


### `isotopes`

Configures subplots displaying isotopic compositions ($\delta$-values in mUr).

    panel_isotopes = isotopes({
        "species": ["d34S_SO4", "d34S_H2S_tot", "d34S_FeS"],
        "scale": "lin",
        "lim": (-45, -35, 15, 25),  # 4-element tuple creates broken axis
    })

-   `species` (list of str): Names of isotopic delta variables generated during simulation (e.g., `"d34S_SO4"`, `"d13C_DIC"`).
-   `lim` (tuple, optional):
    -   2 elements `(min, max)`: Standard continuous axis limits.
    -   4 elements `(min_lower, max_lower, min_upper, max_upper)`: Broken axis. In sulfur isotope systems where residual sulfate is enriched (+20 mUr) while biogenic sulfide and pyrite are depleted (-40 mUr), this cleanly excludes the large intermediate unpopulated zone.
-   Multiple isotope systems: If species belonging to multiple isotope systems (e.g., $\delta^{34}\text{S}$ and $\delta^{13}\text{C}$) are included in a single panel, Mantis automatically places the first group on the primary axis and the second group on a twin right axis.


## Utility Functions


### `compute_porosity_profile`

Computes an exponential sediment porosity profile with depth:

$$\phi(z) = \phi_{\text{bottom}} + (\phi_{\text{top}} - \phi_{\text{bottom}}) \exp\left(-\frac{z}{z_{\text{decay}}}\right)$$

    from mantis.diff_lib import compute_porosity_profile
    
    phi_profile = compute_porosity_profile(
        z,
        phi_top=0.9,
        phi_bottom=0.75,
        z_half="5 cm",
    )

-   `z` (array-like):
    -   **Context**: Sediment depth coordinates in meters.
-   `phi_top` (float):
    -   **Context**: Porosity at the sediment-water interface ($z = 0$).
-   `phi_bottom` (float):
    -   **Context**: Asymptotic porosity at depth ($z \to \infty$).
-   `z_half` (float | str | None, default: `None`):
    -   **Context**: Depth at which porosity has decreased halfway toward `phi_bottom` (accepts unit strings such as `"5 cm"` or meters as float). Related to `z_decay` by $z<sub>\text{decay}</sub> = z<sub>\text{half}</sub> / ln 2$.
-   `z_decay` (float | str | None, default: `None`):
    -   **Context**: $e$-folding attenuation depth ($1/\lambda$; accepts unit strings or meters as float). Either `z_half` or `z_decay` must be specified.
-   **Returns**:
    -   `np.ndarray`: Porosity profile evaluated at each depth coordinate in `z`.
-   **When to use**: Call directly when you want to construct, inspect, or customize an exponential porosity array before passing it to `model.configure(phi=...)`, or pass a configuration `dict` to `model.configure(phi={"top": 0.9, "bottom": 0.75, "half_depth": "5 cm"})` to have Mantis invoke it automatically.


### `compute_sediment_age`

Calculates the steady-state mean sediment age profile $A(z)$ [yr] by solving the 1D advective-diffusive aging equation for solid sediment particles:

$$\frac{d}{dz}\left[-(1 - \phi)\,D_b\,\frac{dA}{dz} + (1 - \phi)\,v_s\,A\right] = 1 - \phi$$

    from mantis.diff_lib import compute_sediment_age
    
    age_yr = compute_sediment_age(
        z,
        w=0.002,       # m/yr (consistent with z in m)
        phi=phi_arr,
        Db=Db_arr,     # m^2/yr
    )

-   `z` (array-like):
    -   **Context**: Sediment depth coordinates (e.g., in meters or centimeters). Units of `w` and `Db` must be consistent with `z`.
-   `w` (float | array-like):
    -   **Context**: Solid sediment burial velocity $v_s(z)$ in $\text{depth\_unit}/\text{yr}$.
-   `phi` (float | array-like | None, default: `None`):
    -   **Context**: Sediment porosity profile. Compaction is incorporated through the solid volume fraction $(1 - &phi;)$. If `None`, porosity is assumed uniform (no compaction).
-   `Db` (float | array-like | None, default: `None`):
    -   **Context**: Bioturbation biodiffusion coefficient profile in $\text{depth\_unit}<sup>2</sup>/\text{yr}$. If `None` or all zero, evaluates the pure unmixed advective burial integral. Bioirrigation affects only dissolved solutes and does not alter solid particle age.
-   **Returns**:
    -   `np.ndarray`: Mean sediment age profile $A(z)$ in years.
-   **When to use**: Use in post-processing or analysis scripts to convert sediment depth into mean depositional age, accounting for burial rate, compaction, and bioturbative mixing.


### `seawater_viscosity`

Calculates the dynamic viscosity of seawater $\mu(T, S, P)$ in centipoise ($\text{cP} = \text{mPa}\cdot\text{s}$) using the Kestin et al. (1981) / Boudreau (1997, Eq. 4.18) polynomial (matching R `marelac::viscosity` and `SedTrace.jl`).

    from mantis.diff_lib import seawater_viscosity
    
    mu_sw = seawater_viscosity(T=10.0, S=35.0, P=1.01)

-   `T` (float | array-like): Temperature in degrees Celsius.
-   `S` (float | array-like, default: `0.0`): Practical salinity in PSU (default `0.0`, freshwater).
-   `P` (float | array-like, default: `1.0`): Total pressure in bar.
-   **Returns**:
    -   `float | np.ndarray`: Dynamic viscosity in cP.


### `diff_coeff`

Calculates the viscosity- and tortuosity-corrected sediment molecular diffusion coefficient ($\text{m}^2/\text{s}$) from Boudreau (1997, Table 4.6):

$$D_{\text{sed}}(T, S, P, \phi) = (m_0 + m_1 T) \times 10^{-10} \cdot \frac{\mu(T, 0, 1.0)}{\mu(T, S, P)} \cdot \frac{1}{1 - \ln(\phi^2)}$$

    from mantis.diff_lib import diff_coeff
    
    D_so4 = diff_coeff(T=10.0, m0=4.99, m1=0.231, phi=0.8, S=35.0, P=1.01)

-   `T` (float | array-like): Temperature in degrees Celsius.
-   `m0`, `m1` (float): Linear regression parameters from Boudreau (1997, Table 4.6).
-   `phi` (float | array-like | CellVariable): Sediment porosity fraction in $(0, 1)$.
-   `S` (float | array-like, default: `0.0`): Practical salinity in PSU (default `0.0`, freshwater).
-   `P` (float | array-like, default: `1.0`): Total pressure in bar.
-   **Returns**:
    -   `float | np.ndarray`: Sediment molecular diffusion coefficient in $\text{m}<sup>2</sup>/\text{s}$.


### `boudreau_o2`

Calculates the temperature-, viscosity-, and tortuosity-corrected sediment molecular diffusion coefficient of dissolved $\text{O}_2$ ($\text{m}^2/\text{s}$, Boudreau 1997, Ch. 4):

$$D_{\text{O}_2}(T, S, P, \phi) = \left(0.2604 + \frac{0.006383\,(T + 273.15)}{\mu(T, S, P)}\right) \times 10^{-9} \cdot \frac{1}{1 - \ln(\phi^2)}$$

    from mantis.diff_lib import boudreau_o2
    
    D_o2 = boudreau_o2(T=10.0, phi=0.85, S=35.0, P=1.01)

-   `T` (float | array-like): Temperature in degrees Celsius.
-   `phi` (float | array-like | CellVariable): Sediment porosity fraction in $(0, 1)$.
-   `S` (float | array-like, default: `0.0`): Practical salinity in PSU (default `0.0`, freshwater).
-   `P` (float | array-like, default: `1.0`): Total pressure in bar.
-   **Returns**:
    -   `float | np.ndarray`: Sediment molecular diffusion coefficient of dissolved $\ce{O2}$ in $\text{m}^2/\text{s}$. Can be referenced directly via `"diff_coeff_function": "boudreau_o2"` in `species.py`.


### `get_flux`

Calculates the 1D vertical flux of a species (positive downward) at a specified depth or at the lower boundary, accounting for compaction velocities, mixed-phase partitioning, and species-resolved differential diffusion.

    from mantis import get_flux
    
    j_so4 = get_flux("SO4", depth="10 cm", result=result, units="mmol/(m^2*yr)")

-   `species` (str): Species name (e.g., `"SO4"`, `"Fe2_total"`, `"FeS"`).
-   `depth` (float | str | None, default: `None`): Depth in meters or as a unit string; `None` evaluates flux at the lower boundary.
-   `result` (`DiageneticModelResult` | None, optional): Convenience object supplying `mp`, `c`, `z`, `D_mol`, and `df`.
-   `c`, `mp`, `z`, `D_mol`, `df` (optional): Individual containers when `result` is not passed.
-   `units` (str | None, default: `None`): Optional output flux unit string (defaults to internal $\text{mol}/(\text{m}^2\cdot\text{s})$).
-   **Returns**: `float` vertical flux.


### `make_grid_from_sections`

Builds a contiguous 1D non-uniform finite-volume mesh (`Mesh1D`) from piecewise `[start, stop, initial_dz, final_dz]` sections. Backs `model.configure(grid_setup=...)`.

    from mantis import make_grid_from_sections
    
    mesh, z_centers = make_grid_from_sections(
        [["0 cm", "2 cm", "0.1 mm", "0.1 mm"], ["2 cm", "50 cm", "0.1 mm", "1 cm"]],
        smoothing="geometric",
        smooth_discontinuities=True,
        verbose=True,
    )

-   `sections` (list | tuple | ndarray): Contiguous `[start, stop, initial_dz, final_dz]` definitions (meters or unit strings).
-   `smoothing` (str, default: `"geometric"`): `"geometric"` progression per section or `"spline"` monotonic PCHIP interpolation.
-   `smooth_discontinuities` (bool, default: `True`): Smooths jumps where consecutive `final_dz != initial_dz`.
-   `verbose` (bool, default: `True`): Prints total cell count summary.
-   **Returns**: `(mesh, z_centers)` tuple.


### `check_reactant_coexistence`

Analyzes post-simulation concentration profiles for artificial numerical reactant co-existence and front resolution, and optionally prints grid coarsening recommendations via `recommend_grid_setup`.

    from mantis import check_reactant_coexistence
    
    fronts = check_reactant_coexistence(
        result.z,
        result.c,
        k=result.k,
        D_mol=result.D_mol,
        verbose=True,
        force_grid_report=False,
    )

-   `mesh_or_z`: `Mesh1D`, 1D depth array `z` [m], or `(z, dz)` tuple.
-   `c`: Concentration container or dict.
-   `reaction_pairs` (list of dict | None, optional): Custom pairs to inspect (defaults to standard redox/precipitation pairs such as `H2S_tot+O2`, `fe2+O2`, `fe2+H2S_tot`, `Fe3+H2S_tot`, `CH4+SO4`).
-   `k`, `D_mol` (optional): Rate constants and diffusion coefficient containers.
-   `threshold_rel` (float, default: `0.05`): Relative rate-proxy threshold defining the active front.
-   `min_cells_resolved` (int, default: `3`): Minimum cells required to span a front without warning.
-   `verbose` (bool, default: `True`): Print diagnostics and warnings.
-   `force_grid_report` (bool, default: `False`): Always invoke `recommend_grid_setup(..., force=True)` when active fronts are detected.
-   **Returns**: `list[dict]` diagnostic report per active reaction front.


### `generate_simulation_report`

Standalone report generator invoked by [`result.save_report`](#org2622d93). Exports machine-readable CSV tables, a formatted Org-mode document with LaTeX equations, and a plaintext summary.

    from mantis import generate_simulation_report
    
    report = generate_simulation_report(
        result,
        output_dir=None,
        save_csv_tables=True,
        save_org_file=True,
        save_txt_summary=True,
    )

-   `result` (`DiageneticModelResult`): Completed simulation result object.
-   `output_dir` (str | Path | None, default: `None`): Target directory (defaults to `<model_dir>/logs/`).
-   `save_csv_tables` (bool, default: `True`): Export CSV tables.
-   `save_org_file` (bool, default: `True`): Export Org-mode documentation report.
-   `save_txt_summary` (bool, default: `True`): Export plaintext summary.
-   **Returns**: `dict` mapping artifact names to generated paths and DataFrames.


### `MantisClient`

Minimal stdlib-only NDJSON client for lock-step IPC communication with a MANTIS server running over a Unix domain socket (`server_mode=True`).

    from mantis import MantisClient
    
    with MantisClient("/tmp/mantis_server.sock", timeout=30.0, wait_timeout=10.0) as client:
        info = client.handshake()
        resp = client.step("2 yr", values=[3000.0])
        state = client.get_state(species=["O2", "SO4"])
        client.save_state("checkpoint.npz")
        client.shutdown()

-   `socket_path` (str | Path, default: `"/tmp/mantis_server.sock"`): Unix domain socket path.
-   `timeout` (float | None, default: `None`): Per-operation socket timeout [s].
-   `wait_timeout` (float, default: `0.0`): Optional startup wait polling for the socket file to appear [s].
-   **Methods**: `connect()`, `handshake()`, `step(dt, values=(), *, raw_tuple=False)`, `get_state(species=None)`, `save_state(path=None)`, `shutdown()`, `close()`. Supports the Python context manager protocol (`with MantisClient(...) as client:`).


## Exception Hierarchy

All user-facing MANTIS exceptions inherit from `MantisError` and are exported directly from `mantis`. By default, uncaught `MantisError` instances print a clean banner message without a Python traceback (set `MANTIS_DEBUG=1` to force full tracebacks).

    from mantis import (
        MantisError,
        InputFileError,
        MissingDefinitionError,
        ValidationError,
        ReactionParseError,
        UnitParseError,
        FilePathError,
        SolverError,
    )

-   `MantisError`: Base exception class for all user-facing MANTIS errors.
-   `InputFileError` (inherits `MantisError, ValueError`): Invalid schema or malformed definitions in a user input file.
-   `ValidationError` (inherits `InputFileError`): Chemical reaction, speciation, or model specification failed validation.
-   `MissingDefinitionError` (inherits `ValidationError`): A referenced species, rate constant, limiter, or function is missing.
-   `ReactionParseError` (inherits `MantisError, ValueError`): Failed to parse a reaction equation string or stoichiometry.
-   `UnitParseError` (inherits `MantisError, ValueError`): Failed to parse or convert physical units.
-   `FilePathError` (inherits `MantisError, FileNotFoundError`): A required input or data file was not found.
-   `SolverError` (inherits `MantisError, RuntimeError`): The numerical solver failed to converge or hit an unrecoverable state.

