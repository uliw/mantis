# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.12.5] - 2026-12-27

### Added

- **Reversible Equilibrium Reaction Mechanism (`generate_equation_system.py`, `model.py`, `report_generator.py`, `docs/`, `tests/`)**:
  - Added the `reversible_equilibrium` reaction type with unified-phase basis functions, exact analytical Jacobian generation (including solid-phase species and isotope coupling), and validation for reaction equations, rate constant dictionaries, solid activity settings, and half-saturation constants.
  - Added simulation report formatting for `reversible_equilibrium` reactions (forward/backward vs. equilibrium constant parameter forms, limiting/inhibiting factors, and unified-phase basis notes).
  - Documented reversible equilibrium reactions in `docs/Tutorial_2.org` and `docs/Tutorial_2.md`, and added comprehensive tests in `tests/test_reversible_equilibrium.py` (including low solid concentration and isotope Jacobian checks).
- **Analytical Monod Limiter Derivatives (`generate_equation_system.py`, `model.py`, `tests/`)**:
  - Added `parse_monod_limiter` and `_resolve_limiter_def` to recognize differentiable Monod limiters (`1/(C + K)`) and include their analytical derivatives in generated Jacobians (for both implicit and explicit limiter forms).
  - Added tests for analytical limiter Jacobians and numerical Jacobian triggering conditions (`tests/test_analytical_limiter_jacobian.py`, `tests/test_jacobian_strategy_limiters.py`).
- **Automatic Analytical Jacobian Verification & Fallback (`monolithic_solver.py`)**:
  - Added automatic finite-difference verification of the analytical chemical Jacobian during solver stalls (tracking consecutive step cutbacks and slow Newton iterations).
  - When the relative Jacobian mismatch exceeds 15%, the solver automatically switches to a finite-difference chemical Jacobian for the remainder of the run unless `use_numerical_jacobian=False` was explicitly requested.
- **Bundled Agent Skill & CLI Tool (`src/mantis/data/skills/mantis-skills/`, `.agents/skills/mantis-skills/`, `copy_mantis_skill.py`, `pyproject.toml`, `tests/test_copy_mantis_skill.py`)**:
  - Added the `mantis-skills` model-setup skill (including references for configuration, diffusion/isotopes, paper-to-model workflows, and reversible kinetics) and the `copy_mantis_skill` / `copy-mantis-skill` CLI entry point to copy the bundled skill into a working directory.
- **Velde et al. (2016) Explicit Iron Sorption Example (`src/mantis/examples/velde_2016/fe2_explicit/`)**:
  - Added a new `velde_2016/fe2_explicit` example modeling explicit iron sorption and fast equilibrium instead of a bulk `Fe2_liq + Fe2_sorb` formulation.

### Fixed

- **Limiter Strategy Checks & Second-Order Reaction Warning (`model.py`)**:
  - Excluded `reversible_equilibrium` reactions from forced numerical Jacobian detection while triggering finite-difference Jacobians for external `limiters.py` files and non-Monod single-species limiters.
  - Added `_check_second_order_reactant_limiters` to warn when a genuinely second-order reaction uses a limiter dependent on its own reactant (which can cause dimensional mismatches and stiffness), and updated Jacobian strategy handling to respect explicit user configuration.
- **Rate Calculation Stability (`generate_equation_system.py`)**:
  - Removed redundant `np.where` guards checking `> 1e-12` where denominators already floor with `np.maximum(..., 1e-30)`.
- **Boundary Condition Cleanup (`species_parser.py`)**:
  - Simplified redundant conditional nesting when assigning default Neumann bottom boundary conditions.

## [0.12.4] - 2026-12-22

### Added

- **Documentation & Test Coverage (`docs/`, `tests/`)**:
  - Added a grid configuration guide (`grid_setup`, geometric grading, reaction-zone refinement, and `grid_diagnostics`) to `Tutorial_1`, added `dale_2008` and `velde_with_server` sections to `Tutorial_3`, and expanded the `Tutorial_4` API reference (`DiageneticModelResult`, `MantisClient`, server/lock-step coupling options, `get_flux`, `make_grid_from_sections`, `check_reactant_coexistence`, `generate_simulation_report`, and the exception hierarchy).
  - Added steady-state convergence tests (`tests/test_steady_state_convergence.py`) verifying time-step-independent steady-state detection and `mp.steady_state_reached` tracking across regular and server spin-up runs.

### Changed

- **Docstring Audit & Tutorial Synchronization (`src/mantis/`, `docs/`)**:
  - Audited and updated module, class, and function docstrings and type annotations across all `src/mantis/` modules, including clarifying the rate-based definition of `steady_state_tolerance` in `model.py` and refining `get_total_delta` return typing in `diff_lib.py`.
  - Synchronized `Tutorial_1`–`Tutorial_5` (`.org` and `.md`) with current CLI entry points (`mantis_create_examples`), example paths (`examples/velde_2016/`), surface-referenced compaction velocity equations, `mUr` isotope unit conventions, and math/chemical formula formatting.

### Fixed

- **Time-Step-Independent Steady-State Detection (`monolithic_solver.py`)**:
  - Converted the monolithic solver's spatial-L2 steady-state check from an absolute per-step concentration change to a `dt`-independent RMS rate of change in `(mol/m^3)/yr`, preventing premature or delayed steady-state termination under adaptive time stepping.
  - Initialized and updated `mp.steady_state_reached` consistently across both standard runs and `server_mode` spin-up, and updated convergence log messages to report rate units.
- **Plotting Defaults, CLI Help & Code Cleanup (`plot_data_new.py`, `diff_lib.py`, `model.py`, `reaction_translator.py`, `monolithic_solver.py`)**:
  - Standardized default isotope subplot y-axis units to `mUr` and updated `--layout` CLI help text to show the declarative `PLOT_LAYOUT` format in `plot_data_new.py`.
  - Removed unused parameters (`equilibrium_reactions` in `diff_lib.save_data`, `plot_queue` in `DiageneticModel.setup`, `arrow` in `reaction_translator.format_reaction_terms`) and unused imports (`save_final_pdf` in `monolithic_solver.py`), and applied minor exception-chaining and warning `stacklevel` cleanups.

## [0.12.3] - 2026-12-21

### Added

- **Disproportionation Isotope Branching (`diff_lib.py`, `generate_equation_system.py`, `tests/test_disproportionation.py`)**:
  - Added `calculate_disproportionation_branch_coeffs` to compute branch coefficients for disproportionation reactions with isotope fractionation, along with regression tests verifying isotope balance.
- **Reactant Coexistence & Grid Diagnostics (`diff_lib.py`, `model.py`, `__init__.py`)**:
  - Exported `check_reactant_coexistence` from `mantis` and added `recommend_grid_setup` to identify over-resolved reaction fronts and recommend coarsened grid configurations.
  - Added the `grid_diagnostics` model option (and `force_grid_report` parameter on `check_reactant_coexistence`) to always print the post-simulation grid coarsening report even when cell savings are ≤ 35%.
- **Public API & Reproducibility (`__init__.py`, `uv.lock`)**:
  - Exported `get_total_delta` from the top-level `mantis` package.
  - Added `uv.lock` for reproducible dependency resolution.
- **Documentation & Test Coverage (`docs/`, `tests/`)**:
  - Added a disproportionation reactions section with example and explanation to `docs/Tutorial_2.org` and `docs/Tutorial_2.md`, and updated `docs/Tutorial_4.md` and `docs/getting_help.md`.
  - Added tests for boundary condition unit strings and error handling (`tests/test_strict_schema_validation.py`), `ReactionSystemValidator` error cases (`tests/test_generate_equation_system.py`), and `get_total_delta` error handling (`tests/test_get_total_delta.py`).

### Fixed

- **Boundary Condition Unit Handling (`species_parser.py`, `model.py`)**:
  - Added explicit target-unit mappings by boundary condition type in `species_parser.py`, simplified conversion logic, removed redundant time-unit checks, and improved error messages with expected target units.
  - Standardized boundary condition value conversions in `DiageneticModel` (`mol/m^3` for concentration BCs and `mol/(m^2 * yr)` for Neumann BCs) across top/bottom BCs and overrides.
- **Constant & Isotope Fractionation Validation (`generate_equation_system.py`, `examples/velde_2016/`)**:
  - Improved `k_value_name` validation with constant value tracking and clearer error messages, added duplicate `reaction_name` detection, and enhanced isotope fractionation validation including disproportionation mass-balance checks and refactored branch-matching logic.
  - Corrected the isotope fractionation reaction mapping in `src/mantis/examples/velde_2016/with_isotopes_CaCO_dissolution/reactions.py` from `HS_S32 -> S0_S32` to `HS_S32 -> SO4_S32`.
- **Total Isotope Ratio Calculation (`diff_lib.py`)**:
  - Refactored `get_total_delta` to catch duplicate species, improve isotope matching and missing-companion handling, and raise detailed error messages for invalid or mismatched species.
- **Monolithic Solver Cleanup (`monolithic_solver.py`)**:
  - Removed redundant final state saving and PDF generation logic from the monolithic solver.

## [0.12.2] - 2026-12-19

### Added

- **Dale et al. (2008) Bioenergetic Example (`src/mantis/examples/dale_2008/`)**:
  - Added the Station S13 AOM/SMTZ example (`run_dale_2008_s13.py` and supporting configuration/data files) demonstrating Jin–Bethke bioenergetic-kinetic modeling, along with its tracked reference CSV (`.gitignore`).
- **Test Coverage (`tests/`)**:
  - Added a regression benchmark test for the Dale et al. (2008) simulation (`tests/test_dale_2008_simulation_benchmark.py`).
  - Added tests for fixed-pH acid-base speciation without `carbonate_system` (`tests/test_bioenergetic_reactions.py`) and upper-boundary-referenced compaction velocities and fluxes (`tests/test_dynamic_sedimentation_and_porosity.py`).

### Changed

- **Compaction-Referenced Examples & Reference Data (`src/mantis/examples/`)**:
  - Updated `SimpleFe/run_simplefe.py` to specify the surface sedimentation rate `w="0.2808 cm/yr"` (equivalent to `w_inf = 0.1404 cm/yr` with `phi_top = 0.90` and `phi_bottom = 0.80`).
  - Regenerated reference outputs for `SimpleFe` (`run_simplefe_reference.csv`, `run_simplefe.svg`) and `Luff_and_Wallmann_2003` (`run_luff_model_reference.csv`).

### Fixed

- **Compaction Velocity Boundary Convention (`diff_lib.py`)**:
  - Updated `compute_compaction_face_fluxes` and `compute_compaction_velocities` so that, when porosity varies with depth and `w` is uniform (with `dphi_dt is None`), `w` is interpreted as the surface sedimentation rate `w_0` at `z = 0` (`phi_top = phi[0]`) rather than the deep burial velocity `w_inf`, deriving `w_inf = w_0 * (1 - phi_top) / (1 - phi_inf)`, `w_solid(z) = w_0 * (1 - phi_top) / (1 - phi(z))`, and `w_pw(z) = (phi_inf * w_inf - advection * phi_top) / phi(z)`.
- **Acid-Base & Dynamic Speciation Under Fixed pH (`model.py`, `monolithic_solver.py`, `diff_lib.py`)**:
  - Extended `has_dynamic_speciation` detection to include `acid_base` systems (case-insensitively) and non-carbonate equilibrium/alias species with explicit `fraction` definitions, and evaluated `evaluate_acid_base_speciation` before initial solver snapshots as well as during monolithic solver rate evaluations and step synchronization.
  - Broadcast scalar `pH` values and scalar acid-base/complexation fractions to the model grid shape, and added missing-value guards when populating subspecies concentrations.
- **Generated Equation System Subspecies & Shape Handling (`generate_equation_system.py`)**:
  - Simplified subspecies lookup so any subspecies (`sp_tok != p_sp`) resolves `c.<sp_tok>` when present and otherwise falls back to its parent species multiplied by its speciation factor (not only carbonate subspecies under `DIC`).
  - Skipped scalar and 0-D entries when initializing `LHS`, `RHS`, `RATES`, and `CROSS` arrays.

## [0.12.1] - 2026-12-18

### Added

- **Jin–Bethke Bioenergetic-Kinetic Modeling (Preliminary) (`generate_equation_system.py`, `model.py`, `diff_lib.py`, `report_generator.py`)**:
  - Added preliminary bioenergetic reaction support with thermodynamic driving force terms, nonlinear solver integration, and cell abundance profiles.
  - Added bioenergetic rate law formatting in simulation reports.
  - Added a new tutorial (`Tutorial_5`) covering Jin–Bethke bioenergetic-kinetic modeling and updated `Tutorial_4` and `getting_help.md` links.
- **Thermodynamic Database & Aqueous Activity Models (`thermodynamics.py`, `activity.py`, `data/`, `pyproject.toml`)**:
  - Added Amend & Shock (2001) thermodynamic data and a thermodynamic database with temperature and pressure corrections.
  - Added aqueous activity coefficient models and molality conversions, and configured package distribution to include data files.
- **Multi-Pool Isotope Reaction Handling & Stoichiometry (`chemistry.py`, `diff_lib.py`, `monolithic_solver.py`, `live_plot_lib.py`)**:
  - Added element stoichiometry lookup and enhanced isotope reaction handling for multi-atom species and multi-pool reactions.
  - Added isotope exchange support in `diff_lib.py` and documented multi-atom species and multi-pool reactions in the tutorials.
- **Complexation & Topological Speciation Sorting (`diff_lib.py`, `generate_equation_system.py`, `model.py`)**:
  - Implemented topological sorting for equilibrium speciation and improved acid-base speciation support in equation system generation.
- **Flexible Figure Dimension Units (`plot_data_new.py`)**:
  - Added support for flexible figure dimension units in plotting utilities.
- **Examples & Test Coverage**:
  - Added a simplified client-server example.
  - Added comprehensive test suites for bioenergetic reactions (`tests/test_bioenergetic_reactions.py`), isotope reactions, and Cu complexation speciation.

### Changed

- **Example Directory Naming & Reference Data**:
  - Renamed `src/mantis/examples/velde_et_al_2016` to `src/mantis/examples/velde_2016` and updated `.gitignore` accordingly.
  - Updated the `SimpleFe` case to suppress FeS dissolution and updated its reference data.
- **Documentation & Cleanup**:
  - Added a list of Python reaction-transport projects to `README.md`, updated heading levels/code blocks in `Tutorial_1`, and removed old log files.
  - Standardized import ordering and path references in tests.

### Fixed

- **Speciation & Isotope Handling (`model.py`, `diff_lib.py`, `monolithic_solver.py`, `live_plot_lib.py`)**:
  - Improved speciation dependency checking, reactant coexistence checking, and isotope stoichiometry handling.
  - Replaced hardcoded stoichiometry in `live_plot_lib.py` and used element-specific stoichiometry in the monolithic solver.
- **Code Cleanup & Refactoring**:
  - Removed unused `validate_and_normalize_speciation` code, redundant `isinstance` check in `DiageneticModel`, empty function in `live_plot_lib.py`, duplicate import in `diff_lib.py`, unused `pass` statement in `chemistry.py`, and unnecessary f-string formatting; improved import formatting across `model.py` and `monolithic_solver.py`.

## [0.12.0] - 2026-12-09

### Added

- **Lock-Step IPC Server & Client Mode (`server.py`, `model.py`, `monolithic_solver.py`, `__init__.py`)**:
  - Added a Unix domain socket IPC server (`server_mode`) and public `MantisClient` API (NDJSON protocol) for lock-step coupling with external processes, supporting real-time updates to boundary conditions and sedimentation parameters, boundary flux/state queries, and optional steady-state spin-up.
  - Added a preliminary client-server example (`src/mantis/examples/velde_with_server/`).
- **Dynamic Sedimentation & Age-Coupled Compaction (`diff_lib.py`, `model.py`, `monolithic_solver.py`)**:
  - Added implicit age-coupled porosity evolution and transient compaction continuity (`dphi_dt`) for time-dependent sedimentation rates and dynamic porosity profiles.
  - Added callable `phi` support and compaction parameters (`z_decay`, `half_depth`, `z_half`, `compaction_timescale`), plus a new section in `Tutorial_2`.
- **Test Coverage**:
  - Added unit and integration tests for dynamic sedimentation/porosity (`tests/test_dynamic_sedimentation_and_porosity.py`) and server-mode coupling (`tests/test_server_mode.py`).

## [0.11.3] - 2026-12-07

Documentation cleanup. No functional changes

## [0.11.0] - 2026-12-04

### Added

- **Chemical Formula Parser & Reaction Translator (`chemistry.py`, `reaction_translator.py`)**:
  - Added recursive-descent chemical formula parsing with ionic charge notation, acid-base helpers, and LaTeX (`mhchem`) formatting.
  - Added canonical reaction parsing, strict elemental and charge balance validation, and automatic projection of biogeochemical reactions onto transport state variables (including `DIC` and `TA`).
- **Species-Resolved Diffusion (`diff_lib.py`, `model.py`, `monolithic_solver.py`, `solvers_numba.py`, `species_parser.py`)**:
  - Implemented species-resolved molecular diffusion with cross-diffusion terms in the monolithic solver, including full block-tridiagonal matrix packing with configurable bandwidth, `Hplus`/`OH` default diffusion coefficients, and per-species `diffusion`/`diff_coeff_function` metadata support.
- **Expanded Seawater Thermodynamics (`seawater_carbonate.py`, `diff_lib.py`)**:
  - Added total boron (`calc_total_boron`) and borate dissociation (`calc_borate_constant`) calculations, water ion product (`Kw`) with pressure corrections, aragonite solubility (`Ksp_aragonite`), and dissociation constants for sulfide, ammonium, phosphoric acid, and silicic acid.
  - Added water ionization (`Hplus`/`OH`) contributions to carbonate speciation, TA, and species-resolved flux calculations.
- **Schema Fingerprinting & Reporting (`generate_equation_system.py`, `report_generator.py`)**:
  - Added schema fingerprinting and carbonate chemistry override support in equation system generation.
  - Enhanced simulation reports with `mhchem` LaTeX reaction formatting and transport projection summaries.
- **Test Coverage**:
  - Added comprehensive unit and integration tests for species-resolved diffusion and multi-acid alkalinity (`tests/test_species_resolved_diffusion.py`), chemical formula/reaction parsing and translation (`tests/test_chemistry_and_translation.py`), and zeroth-order reaction rates (`tests/test_generate_equation_system.py`).

### Changed

- **Canonical Balanced Reactions & Species Charges (Breaking Change) (`reaction_translator.py`, `species_parser.py`, `generate_equation_system.py`)**:
  - Reaction equations must now be written as element- and charge-balanced canonical chemical equations (with explicit `H+`/`OH-` and ionic formulas/charges on species such as `SO4^2-`, `Fe^2+`, `HS-`), replacing manual `DIC`/`TA` stoichiometric terms in reaction strings.
- **Declarative Carbonate System Configuration (Breaking Change) (`species_parser.py`, `model.py`)**:
  - `speciation["carbonate_system"]` now auto-synthesizes carbonate system species (`DIC`, `TA`, `CO2`, `HCO3`, `CO3`, `Hplus`, `OH`, `pH`) from top boundary conditions (e.g., `bc_top: {"DIC": ..., "pH": ...}`), replacing manual `DIC`/`TA`/`Hplus` species entries and `primary`/`controls` keys.
  - Enhanced acid-base speciation definitions with preset and `pKa` expansion support and stricter validation.
- **Examples, Reference Outputs & Tutorials**:
  - Updated all bundled examples, reference CSVs/SVGs, and tutorials (`Tutorial_1`, `Tutorial_2`, `Tutorial_4`, `getting_help.md`) to use canonical reactions, declarative carbonate speciation, and species-resolved diffusion.
  - Removed the superseded `src/mantis/examples/velde_et_al_2016/fe2_explicit/` example and remaining tracked generated `*_equations.py` files; added `*.png` to `.gitignore`.

### Fixed

- **Zeroth-Order Reactions (`generate_equation_system.py`)**:
  - Fixed rate, master coefficient, and isotope fractionation calculations for `reaction_order=0` reactions so rates are independent of reactant concentrations.
- **Carbonate Speciation & Typing (`model.py`, `seawater_carbonate.py`, `diff_lib.py`, `monolithic_solver.py`, `errors.py`)**:
  - Improved Newton-Raphson stability in carbonate equilibrium adjustments, pH detection logic, and boundary condition consistency checks.
  - Fixed type annotations across boundary speciation, transport stencils, and `Sequence` imports, and cleaned up code style (`live_plot_lib.py`, `plot_data_new.py`, `parallel_video.py`).

## [0.10.0] - 2026-12-03

### Added

- **Seawater Viscosity & Built-in O2 Diffusivity (`diff_lib.py`)**:
  - Added `seawater_viscosity(T, S, P)` (Kestin et al., 1981 / Boudreau, 1997) and built-in `boudreau_o2(T, phi, S, P)`.
- **Solute Bioturbation Toggle (`model.py`, `diff_lib.py`, `monolithic_solver.py`)**:
  - Added `"solutes"` option (default `True`) to `bioturbation` configuration to optionally restrict biodiffusion to solid and sorbed phases.

### Changed

- **Required Environmental Parameters (Breaking Change) (`model.py`, `diff_lib.py`)**:
  - `DiageneticModel` now requires explicit `temp`, `salinity`, and `pressure` configuration via `model.configure()` (with `salinity` and `pressure` also accepted inside `speciation['carbonate_system']`), supporting pressure units (`bar`, `atm`, `dbar`, `MPa`) and computing hydrostatic pressure profiles `P(z)` for all models.
  - Standalone `diff_lib` functions now default to freshwater surface conditions (`S=0.0`, `P=1.0 bar`).
- **Viscosity-Corrected Diffusivity (`diff_lib.py`, `model.py`)**:
  - Updated `diff_coeff()` to accept `S` and `P` and apply Stokes–Einstein viscosity scaling (`mu(T, 0, 1.0) / mu(T, S, P)`); `DiageneticModel` passes salinity and hydrostatic pressure profiles automatically to diffusion functions.
- **Examples & Tutorials**:
  - Updated bundled examples and tutorials for explicit `salinity`/`pressure` configuration, and aligned the Van de Velde et al. (2016) benchmarks with the original model parameters.

### Fixed

- **DBL & Mixed-Phase SWI Transport (`monolithic_solver.py`)**:
  - Excluded bioturbation (`D_bio`) from free-water diffusive boundary layer (DBL) transport and prevented sorbed/solid phases in mixed species from diffusing across the sediment-water interface into overlying bottom water.

## [0.9.4] - 2026-12-02

### Added

- **Expanded Test Coverage**:
  - Added tests for analytical carbonate Jacobian evaluation with depth arrays (`tests/test_carbonate_chemistry.py`).
  - Added tests for scalar and depth-dependent temperature profiles, liquid-phase Peclet number warnings, and warranty text (`tests/test_diagenetic_model.py`).
  - Added tests for isotope fractionation without optional limiters (`tests/test_generate_equation_system.py`) and equilibrium speciation isotopes (`tests/test_equilibrium_speciation_isotopes.py`).

### Changed

- **Documentation & Terminology**:
  - Standardized Jacobian descriptions across `src/mantis/`, bundled examples, tests, and `Tutorial_4` (`docs/Tutorial_4.org`, `docs/Tutorial_4.md`) by removing redundant "SymPy" references.
  - Shortened and updated `README.md`.

### Fixed

- **Temperature Profile & Citation Handling (`model.py`)**:
  - Improved temperature profile handling to support scalars, 2-element sequences, and full depth arrays with clearer validation error messages.
  - Updated warranty/citation text from ESBMTK to Mantis.
- **Equation System Generation (`generate_equation_system.py`)**:
  - Improved isotope fractionation handling for `alpha` and optional `lim` parameters.
  - Hardened `K1`/`K2` carbonate constant handling with `None` checks and explicit array conversion.
- **Diffusion & Boundary Conditions (`diff_lib.py`)**:
  - Safely accessed `bc_map` properties and `advection` attributes with fallbacks, and enforced explicit array dtype conversion in diffusion calculations.
  - Adjusted isotope fractionation ratio clipping bounds from `[0.5, 1.5]` to `[0.0, 1.0]`.

## [0.9.3] - 2026-11-27

### Added

- **Vectorized Depth-Dependent Carbonate Thermodynamics (`seawater_carbonate.py`, `model.py`)**:
  - Extended carbonate chemistry functions in `src/mantis/seawater_carbonate.py` to accept 1D array inputs for temperature, salinity, and pressure, with `_maybe_scalar` handling consistent scalar and array outputs.
  - Added depth-dependent hydrostatic pressure, temperature, and carbonate constant profiles in `DiageneticModel` (`src/mantis/model.py`).
  - Added unit tests for vectorized depth-profile carbonate calculations in `tests/test_carbonate_chemistry.py`.
- **LAPACK Banded LU Solver & BLAS Thread Control (`monolithic_solver.py`, `solvers_numba.py`, `model.py`)**:
  - Replaced the block TDMA linear solver with LAPACK banded LU factorization (`scipy.linalg.lapack.dgbsv`).
  - Added configurable `blas_threads` parameter (and environment variable support) with automatic BLAS/LAPACK thread limiting to prevent thread oversubscription on large systems.
- **Structured Error Hierarchy (`errors.py`)**:
  - Added dedicated exception classes in `src/mantis/errors.py` providing tailored, formatted error messages (including full file paths) for missing species, input file issues, unit parsing errors, and invalid file names, integrated across `model.py`, `diff_lib.py`, `generate_equation_system.py`, `live_plot_lib.py`, and `monolithic_solver.py`.
- **Explicit Sorption Equilibrium Example**:
  - Added `src/mantis/examples/velde_et_al_2016/fe2_explicit/` demonstrating explicit Fe(II) sorption equilibrium.
- **Documentation & Tutorials**:
  - Added bioturbation and bio-irrigation sections to `Tutorial_2` (`docs/Tutorial_2.org`, `docs/Tutorial_2.md`) and noted that lumped species are optional.
  - Expanded `Tutorial_4` (`docs/Tutorial_4.org`, `docs/Tutorial_4.md`) with updated `phi` porosity profile documentation and utility function guides for `compute_porosity_profile` and `compute_sediment_age`.

### Changed

- **Renamed `TS2` to `H2S_tot` (Breaking Change)**:
  - Renamed total dissolved sulfide species identifier from `TS2` to `H2S_tot` throughout the codebase, bundled examples, reference outputs, tests, and documentation.
- **Generated Equation Files Default Directory**:
  - Moved default generated `equations.py` output paths from the working directory into `logs/` in `src/mantis/generate_equation_system.py` (while preserving backward compatibility for explicitly specified paths), removed tracked generated equation files from examples, and added `equations.py` / `*_equations.py` to `.gitignore`.
- **Dependencies**:
  - Updated `scipy` minimum version requirement to `>=1.18.1` in `requirements.txt` (matching `pyproject.toml`).

### Fixed

- **Carbonate Solubility Numerical Stability**:
  - Ensured `Ksp_calcite` is consistently converted to `numpy.float64` arrays across `diff_lib.py`, `generate_equation_system.py`, and `live_plot_lib.py`.
- **Test Isolation & Tooling**:
  - Refactored simulation and solver tests to use pytest's `tmp_path` fixture for isolated temporary directories, preventing test artifacts from polluting the source tree.
  - Improved `docs/export_tutorials.sh` to accept explicit file path arguments.
  - Re-ran and refreshed bundled example SVG plots.

## [0.9.2] - 2026-11-21

### Fixed

- Fixed the Read the Docs badge URL in `README.md`.
- Added missing chromatographic fractionation reference CSV files (`analytical_ogata_banks.csv`, `run_chromatographic_fractionation_reference.csv`) required by the CI test suite.

## [0.9.1] - 2026-11-21

### Added

- **Chromatographic Isotope Fractionation Example & Tutorial**:
  - Added `src/mantis/examples/chromatographic_fractionation/` demonstrating dynamic mixed-phase sorption and chromatographic isotope fractionation.
  - Added chromatographic isotope fractionation documentation and figure to `Tutorial_3` (`docs/Tutorial_3.org`, `docs/Tutorial_3.md`, `docs/run_chromatographic_fractionation.svg`).
- **Community & Governance Files**:
  - Added `CODE_OF_CONDUCT.md` and `CONTRIBUTING.md`, linked from `README.md`.
- **Mixed-Phase Transport & Benchmark Tests**:
  - Added `tests/test_dynamic_mixed_phase_transport.py` for dynamic mixed-phase species transport.
  - Added `tests/test_chromatographic_fractionation_benchmark.py` for chromatographic fractionation benchmarking.

### Changed

- **CI & Type Checking Enforcement**:
  - Updated `.github/workflows/tests.yml` and `noxfile.py` to enforce `mypy` static type checking before running `pytest`.
  - Updated GitHub Actions workflow dependencies (`.github/workflows/publish-pypi.yml`, `tests.yml`, `typecheck.yml`).

### Fixed

- **Dynamic Mixed-Phase Species Handling**:
  - Implemented dynamic mixed-phase species handling and partitioning in `src/mantis/diff_lib.py` and `src/mantis/monolithic_solver.py` (with supporting updates in `model.py`, `plot_data_new.py`, and `species_parser.py`).
- **Static Type Check Errors**:
  - Fixed `mypy` static type check errors across `diff_lib.py`, `monolithic_solver.py`, `model.py`, `generate_equation_system.py`, `plot_data_new.py`, and `species_parser.py`.
- **Documentation & Example Fixes**:
  - Fixed anchor links in `docs/getting_help.md` and updated isotope reaction documentation in `docs/Tutorial_2.org` / `docs/Tutorial_2.md`.
  - Updated `src/mantis/examples/SimpleFe/run_simplefe.svg` timestamp and styling.

## [0.9.0] - 2026-11-20

### Added

- **Isotope Fractionation Limiter Validation & Auto-Conversion (`generate_equation_system.py`)**:
  - Added validation in `ReactionSystemValidator.validate_reactions()` ensuring that all limiters referenced in `isotope_fractionation` entries are defined in `limiters` (matching either `<name>` or `<name>_explicit`), raising a clear fatal error otherwise.
  - Added automatic explicit conversion for isotope fractionation limiters in `EquationSystemGenerator`: limiters defined in standard implicit form (`1.0 / (C + K)`) and referenced in `isotope_fractionation` are automatically resolved to their explicit dimensionless form (`C / (C + K)`), removing the need for manual `_explicit` limiter definitions.
  - Added unit test `test_isotope_fractionation_auto_explicit_limiter` in `tests/test_generate_equation_system.py`.
- **Sphinx Documentation Sidebar & Packaging Extras**:
  - Added custom Sphinx sidebar template (`docs/_templates/layout.html`) displaying the current package version (`v{{ release }}`) and Read the Docs version/language switchers, and enabled displaying the project title alongside the logo in `docs/conf.py`.
  - Added `nox`, `uv`, and Sphinx documentation dependencies to `[project.optional-dependencies].dev` and included the `doc` dependency group plus `nox` and `uv` in `[dependency-groups].dev` in `pyproject.toml`.

### Changed

- **Unified Reaction & Kinetic Constants Syntax (Breaking Change)**:
  - Consolidated all stoichiometric ratios, isotope fractionation factors, and fractionation threshold constants into `kinetic_constants` (`kinetic_constants.py`) instead of separate `reaction_parameters` or `fractionation_factors` dictionaries in `reactions.py`.
  - Simplified `DiageneticModel` (`model.py`) parameter loading accordingly.
  - Updated all bundled examples (`Luff_and_Wallmann_2003` and all `velde_et_al_2016` variants), test fixtures, generated equation files, and example SVG plots to the new `kinetic_constants` and implicit fractionation limiter syntax.
- **Documentation & Tutorials**:
  - Updated `Tutorial_2` (`docs/Tutorial_2.org` and `docs/Tutorial_2.md`) to document defining isotope fractionation factors and thresholds in `kinetic_constants.py` and referencing implicit limiters in `isotope_fractionation`.
  - Added an `ffmpeg` installation note to `Tutorial_1` (`docs/Tutorial_1.org` and `docs/Tutorial_1.md`) clarifying that `ffmpeg` is an optional external dependency only required for the video backend.

### Fixed

- **Simulation Report Generator (`report_generator.py`)**:
  - Updated `generate_simulation_report()` to read isotope fractionation factors ($\alpha$) from `mp.k` instead of the removed `mp.reaction_parameters`.
- **Test & Docstring Fixes**:
  - Fixed `SimpleFe` example directory path resolution in `tests/test_carbonate_chemistry.py` (`src/mantis/examples/SimpleFe`).
  - Fixed reST literal block formatting (`::`) in the `diff_lib.get_flux()` docstring.

### Removed

- **Deprecated Reaction Parameter Dictionaries (Breaking Change)**:
  - Removed `reaction_parameters` and `fractionation_factors` support from `reactions.py` AST extraction, `make_null_reactions()` (`generate_equation_system.py`), and `DiageneticModel` (`model.py`).
- **Legacy Test Suite Cleanup**:
  - Removed 9 obsolete legacy test files (`test_direct_solver_numpy.py`, `test_equivalence.py`, `test_fes_flux_limited.py`, `test_fes_predictor_corrector.py`, `test_fes_smooth_transition.py`, `test_fes_symmetrical_picard.py`, `test_log_compression.py`, `test_monod_linearization.py`, and `test_s0_disproportionation.py`).

## [0.8.2] - 2026-11-19

### Added

- **Development Tooling & Workflow Configuration**:
  - Added pre-commit hooks configuration (`.pre-commit-config.yaml`) including Ruff (lint and format), mypy, standard hygiene hooks, and commit message checking.
  - Added `noxfile.py` with sessions for tests, linting, type-checking, formatting, docs building, and packaging verification.
  - Configured standard `[dependency-groups]` in `pyproject.toml` (`test`, `lint`, `doc`, `dev`).
  - Added GitHub Actions Dependabot configuration for automated GitHub Actions dependency updates (`.github/dependabot.yml`).
  - Added dedicated `docs/getting_help.md` troubleshooting guide with environment diagnosis commands.

### Changed

- **Tutorial & Documentation Modernization**:
  - Updated `Tutorial_1` with split installation instructions for `pip` and `conda` alongside example setup.
  - Updated tutorial kinetic constants documentation to demonstrate the simplified string-based unit format (e.g. `"0.001 1/year"`) instead of manual `pint` conversions.
- **Workflow Security Hardening & Concurrency**:
  - Added least-privilege `permissions` blocks and `persist-credentials: false` across CI workflows (`tests.yml`, `typecheck.yml`, `publish-pypi.yml`).
  - Added workflow concurrency controls (`cancel-in-progress: true`) to `tests.yml` and `typecheck.yml`.
- **Packaging & Tooling Configuration**:
  - Updated `pyproject.toml` configuration for `ruff`, `mypy`, and `pytest` (`addopts`, strict flags, warning handling).

### Fixed

- **Type Annotations & Logic Cleanup**:
  - Refined type annotations across `diff_lib.py`, `live_plot_lib.py`, `species_parser.py`, and `seawater_carbonate.py`.
  - Streamlined `reactions_file` path check and reactant coexistence grid validation in `model.py`.
  - Cleaned up redundant unreachable code in `diff_lib.make_grid_from_sections` and dead variables in `live_plot_lib.py`.

## [0.8.0] - 2026-11-19

### Added

- **Automated Simulation Report Generation (`report_generator.py`)**:
  - Implemented comprehensive simulation reporting generating both human-readable Org-mode documents (`.org`) and machine-readable summary files (`_info.txt` and `.csv`).
  - Reports fully document physical setup, geometry, sediment age, boundary conditions, chemical reactions with LaTeX/mhchem formatting, kinetic rate laws, Monod limiters, rate constants with SI conversions, and isotope fractionation factors.
  - Added `save_report` configuration option and `DiageneticModelResult.save_report()` method with automatic post-run generation.
- **Vertical Flux Calculation (`diff_lib.get_flux`)**:
  - Added `get_flux()` function (and `DiageneticModelResult.get_flux()` method) calculating 1D total, advective, and diffusive fluxes at arbitrary sediment depths or lower boundaries.
  - Accounts for phase porosity ($\phi$ vs. $1 - \phi$), dynamic mixed-phase sorption partitioning ($f_{\text{dis}}$), biomixing ($D_{\text{bio}}$), molecular diffusion ($D_{\text{mol}}$), and automatic unit conversions via `pint`.
- **Plotting & Documentation Additions**:
  - Added SVG export support to summary plots in example models (`run_simplefe.svg`, `velde_et_2016.svg`).
  - Added new tutorials `Tutorial_3` (Examples)  and `Tutorial_4` (user facing functions)
  - Added unit test suites in `tests/test_get_flux.py` and `tests/test_report_generator.py`.
- **Warranty & Citation Display (`DiageneticModel`)**:
  - Added warranty and citation display to `DiageneticModel`.
- **Packaging, Licensing & Distribution**:
  - Added Zenodo archive support and badge, plus `conda-forge` distribution support.
  - Added license disclaimers to all source files.

### Changed

- Moved the `examples` directory to the repository root and updated `.gitignore` (including `logs/`).
- Simplified kinetic constants documentation in tutorials and updated the README logo URL.

### Fixed

- Fixed broken y-axis scale initialization and transform in plotting.
- Excluded `examples` from `mypy` static type checking.

## [0.7.6] - 2026-11-12

### Changed

- Documentation improvements across README and tutorial guides for clarity and flow.

## [0.7.5] - 2026-11-11

### Added

- GitHub Actions workflow for automated `mypy` static type checking (`.github/workflows/typecheck.yml`).
- Added Mantis project icon assets and README badge updates.

## [0.7.4] - 2026-11-11

### Added

- Expanded type hints and mypy verification across the codebase.

## [0.7.3] - 2026-11-11

### Added

- Initial type hinting additions and mypy verification.

## [0.7.1] - 2026-11-10

### Added

- **Sphinx Documentation & Read the Docs Integration**:
  - Added full Sphinx documentation configuration (`docs/conf.py`), Read the Docs specification (`.readthedocs.yaml`), custom autosummary templates, and API reference index.
  - Updated documentation dependencies in `pyproject.toml` (`sphinx`, `sphinx-rtd-theme`, `myst-parser`, `sphinx-copybutton`).
- **Restructured Multi-Part Tutorial Guides**:
  - Restructured tutorial into modular guides: `Tutorial_1` (fundamentals, model configuration, and initial-boundary conditions) and `Tutorial_2` (advanced multi-element isotopes, carbonate chemistry, and calcite precipitation/dissolution).
  - Added automated tutorial export tooling (`docs/export_tutorials.sh`).
- **Coupled $^{13}\text{C}$ and $^{34}\text{S}$ Carbonate Dissolution Model**:
  - Added carbon isotope tracking ($^{13}\text{C}$) to the Velde et al. (2016) calcite dissolution benchmark (`with_isotopes_CaCO_dissolution`).
- **Codebase & CI Maintenance**:
  - Comprehensive docstring cleanups across `diff_lib`, `model`, `seawater_carbonate`, `plot_data_new`, and solvers.
  - Updated CI workflows to actions v6 (`actions/checkout@v6`, `actions/setup-python@v6`) and increased test suite simulation timeouts.
  - Added missing benchmark reference datasets and test coverage for the Luff & Wallmann (2003) model.

## [0.7.0] - 2026-11-05

### Added

- **Multi-Element Isotope Tracking & Grouping (`derive_isotope_species_maps`)**:
  - Implemented automatic element-based grouping for reactions involving multiple isotope systems simultaneously (e.g. tracking carbon $^{13}\text{C}$ and sulfur $^{34}\text{S}$ concurrently in combined diagenetic reactions).
  - Added element resolution helper `get_species_element()` to identify tracked elements from species definitions and standards.
  - Enhanced initial condition inheritance and rate coefficient evaluation with element-specific suffixes and group-matched fractionation limiters.
- **Vectorized Carbonate Speciation via Newton-Raphson (`compute_carbonate_speciation`)**:
  - Replaced iterative fixed-point speciation with a vectorized 1D Newton-Raphson solver in $\ln([\text{H}^+])$ across all sediment depth cells.
  - Significantly improves convergence rate, robustness, and numerical stability when tightly coupled with non-carbonate acid-base systems and total alkalinity.
- **Reaction Order Support in Equation Generator**:
  - Added explicit reaction order parsing supporting zero-, first-, and second-order reaction kinetics directly in declarative reaction networks.
- **Composite Species & Advanced Measured Data Styling in Plotting**:
  - Added support for composite species evaluation in declarative plot layouts (e.g., automatically summing $\text{Calcite} + \text{Aragonite}$ as $\text{CaCO}_3$ or $\text{POC}_{\text{fast}} + \text{POC}_{\text{slow}}$ as $\text{POC}$).
  - Introduced configurable styling for measured/external comparison data (`measured_data_as`) supporting markers (`*`, `o`, `.`, `D`, `s`, `^`), line styles, and custom keyword argument dictionaries globally and per-panel.
  - Added module aliasing and explicit `__all__` exports for `plot_data_new` in `mantis/__init__.py`.
- **New Benchmark Models & Python 3.15 Support**:
  - Added the **Luff & Wallmann (2003)** carbonate dissolution and precipitation benchmark model (`examples/Luff_and_Wallmann_2003/`) with comparison plotting and regression tests.
  - Added the **Velde et al. (2016)** variant with coupled carbon and sulfur isotopes during $\text{CaCO}_3$ dissolution (`with_isotopes_CaCO_dissolution`).
  - Added `scipy >= 1.18.1` as a core dependency for scientific computing and updated the CI matrix and package classifiers to support Python 3.15.

## [0.6.1] - 2026-10-31

- Updated changelog and release notes for the v0.6.0 release.

## [0.6.0] - 2026-10-31

### Added

- **Mixed-Phase Sorption Modeling & Dynamic Partitioning**:
  - Full support for mixed-phase chemical species across liquid, solid, and sorbed states with dynamic partitioning.
  - Updated transport stencil assembly in `monolithic_solver.py` and `model.py` to handle mixed-phase transport, dynamic dissolved fractions ($f_{\text{dis}}$), and mixed-phase bio-irrigation.
  - Added support for the `basis` keyword to specify concentration bases and units.
- **Sediment Age-Dependent Reaction Rates**:
  - Implemented functionality to scale reaction rate constants with depth-dependent sediment age profiles.
  - Added support and tests for age-dependent kinetic constant conversions.
- **Comprehensive Plot Unit Conversions & External Data Mapping (`plot_data_new.py`)**:
  - Added Pint-based unit conversions for concentration series, reaction rate series, and solid-phase quantities (converting $\text{mmol}/\text{L}_{\text{solid}}$ to $\text{wt}\%$ and $\mu\text{mol}/\text{g}_{\text{dry}}$).
  - Enhanced external measured data mapping syntax supporting `[column, from_unit, to_unit]` tuples with automatic unit scaling on secondary and primary axes.
  - Dynamically updated axis labels to reflect target conversion units.
- **Speciation & Carbonate System Enhancements**:
  - Added under-relaxation (factor 0.5) and increased iterations (up to 12) in carbonate speciation and $\text{TS}_2$ partitioning loops for enhanced numerical stability.
  - Accurate alkalinity coefficient calculation for precipitation/dissolution reactions using `include_in_TA` metadata.
  - Improved iron speciation detection (`enable_iron_speciation`) and exposed speciation constants to the model parameter namespace.
  - Added support for string-with-unit parsing for diffusive boundary layer (`diffusive_boundary_layer` / `dbl`) thickness.
- **Benchmark Models & Examples**:
  - Added the **SimpleFe** benchmark model (`examples/SimpleFe/`, based on Du et al. 2023) featuring Fe diagenesis, kinetic constants, declarative plot layout, and regression tests (`test_simplefe_simulation_benchmark.py`).
  - Added an irrigation benchmark variant (`examples/velde_et_al_2016/no_isotopes_with_irrigation/`).
  - Added `examples/00readme.md` detailing bundled example models and their source literature.
  - Added new comprehensive tutorial documentation in `docs/Tutorial_new.md` covering sorption, speciation, carbonate equilibrium, and comparison datasets.

## [0.5.1] - 2026-10-27

- Updated changelog and release notes for the v0.5.0 release.

## [0.5.0] - 2026-10-27

### Added

- **Automatic Isotope Species Mapping (`derive_isotope_species_map`)**:
  - Automatically derives reaction isotope species mappings from reaction stoichiometries and species metadata, eliminating the need to manually declare `isotope_species` dictionaries for each reaction in `reactions.py` while preserving backwards compatibility for explicit overrides.
- **Centralized Reaction Constant Unit Parsing (`convert_reaction_constants`)**:
  - Centralized rate constant unit conversion in `diff_lib.convert_reaction_constants`, utilizing `pint` to automatically parse string units and convert them to SI base units.
  - Simplified `kinetic_constants.py` templates by removing redundant manual conversion code, accompanied by clear error reporting with filenames and line numbers.
- **Diffusion-Only Simulation Support & Context-Aware pH Validation**:
  - Added support for purely physical transport models without reaction networks (`reactions=None` or empty lists) via `__DIFFUSION_ONLY__` mode, making `reactions` and `constants` arguments optional in `DiageneticModel`.
  - Context-aware pH verification: models without an explicit pH specification only warn or raise errors if active reactions or speciation actually require pH.
- **Equilibrium Isotope Fractionation in Speciation**:
  - Implemented equilibrium isotope fractionation support directly within declarative speciation blocks (`equilibrium_fractionation` / `isotope_fractionation`), dynamically updating companion isotope pools while preserving mass conservation.
- **CLI Utility `mantis_create_examples`**:
  - Added a new command-line tool `mantis_create_examples` (registered in `pyproject.toml`) to copy bundled MANTIS example models and templates into user working directories with overwrite protection (`--overwrite`).
- **Examples & Plotting Enhancements**:
  - Added a minimal `examples/basic_transport_and_reaction/` starter template illustrating fundamental transport and reaction cascades.
  - Enhanced `plot_data_new.py` to handle `None` values in `xlim` (substituting defaults for log/linear scales) and added `z_scale` / `z_lim` aliases for depth axis customization.
  - Rewritten and expanded tutorial documentation in `docs/Tutorial_new.org`.

## [0.4.1] - 2026-10-25

- Documentation and changelog update for the v0.4.0 release.

## [0.4.0] - 2026-10-25

### Added

- **Declarative Plotting Layout & Shared Palette System (`plot_data_new.py`)**:
  - Implemented a clean declarative layout schema (`panels` specification) with automated shared color palettes (`_build_layout_palette`), ensuring consistent colors across related species, equilibrium fractions, and isotopic delta profiles.
  - Added automatic unit conversion of solid-phase concentrations to dry weight percent ($\text{wt}\%$) with custom molecular weight mapping.
  - Added native multi-axis, top/bottom secondary axes, broken-axis scales with visual zig-zag indicators, and background shading for physical parameters (porosity, temperature, bio-diffusion).
- **Unified Speciation Framework & Schema Validation (`species_parser.py`)**:
  - Introduced a unified top-level `speciation` dictionary in `species.py` consolidating marine carbonate chemistry, acid-base equilibria, and phase partitioning into declarative blocks.
  - Added strict declarative schema parser (`src/mantis/species_parser.py`) validating species definitions, boundary condition formatting, and isotope standards.
  - Added `include_in_TA` attribute to control which weak-acid species contribute to Total Alkalinity (TA).
  - Automated companion isotope species synthesis from `isotope_standards` keyed by delta notation (e.g., `d34S`).
- **Multi-Section Spatial Grid Setup (`grid_setup`)**:
  - Implemented `make_grid_from_sections` and the `grid_setup` parameter in `DiageneticModel`, allowing users to define arbitrary contiguous sediment layers with individual resolution, boundaries, and expansion ratios.
- **Sediment Age & Physical Transport Calculations**:
  - Added steady-state mean sediment age profile computation (`compute_sediment_age()`) using 1D advective-diffusive transport equations.
  - Added support for exponential biodiffusion profiles (`compute_exponential_db()`) alongside sigmoidal and Gaussian models.
  - Added support for diffusive boundary layers (DBL) at the sediment-water interface.
  - Added explicit Free and Total pH scale support and conversions in `seawater_carbonate.py`.
- **Solver Stability & Convergence**:
  - Added fractional trust-region step-limiting and non-negativity safeguards during Newton-Raphson iterations.
  - Added backtracking line search with weighted residual norms (`wrms`) for robust convergence across stiff geochemical fronts.
  - Improved handling of array-valued kinetic rate constants.
- **Benchmarks & Modular Examples**:
  - Reorganized `examples/velde_et_al_2016` into modular `no_isotopes/` and `with_isotopes/` subdirectories with declarative plot layouts.
  - Added regression test suite and 1,000-year reference datasets (`test_velde_simulation_benchmark.py`).

### Changed

- Replaced legacy single-reaction-zone grid configuration parameters (`initial_spacing`, `reaction_zone_spacing`) with flexible multi-section `grid_setup`.
- Renamed default reactions configuration file in tests and examples to `reactions.py`.
- Updated tutorial documentation with declarative layouts, sectional grid generation, and DBL physics.

### Removed

- Removed legacy `docs/carbonate_chemistry.org` and `docs/org-file.org` in favor of updated tutorial and documentation.
- Removed deprecated legacy speciation syntax and obsolete plot layout scripts.

## [0.3.2] - 2026-10-19

- Fixed carbonate chemistry unit tests to reference tracked fixtures directory without modifying process working directory.

## [0.3.1] - 2026-10-19

- Added `__future__.annotations` and `Sequence` typing imports for Python 3.12 CI compatibility.

## [0.3.0] - 2026-10-19

### Added

- **Marine Carbonate Equilibrium Chemistry (`seawater_carbonate.py`)**:
  - Implemented consensus oceanographic equilibrium formulations (Lueker et al. 2000, Mucci 1983, Millero 1995, Ingle 1975, UNESCO 1981 density equation) to compute stoichiometric constants ($K_1^*, K_2^*, K_{\text{sp}}'$) and calcite saturation state ($\Omega$) as functions of in-situ temperature, salinity, and hydrostatic pressure.
  - Carbonate speciation routines calculating $[\text{CO}_2^*]$, $[\text{HCO}_3^-]$, and $[\text{CO}_3^{2-}]$ from any valid parameter pair: pH & DIC, pH & TA, or DIC & TA.
  - Boundary condition validation and automatic equilibrium adjustment (`adjust_omega=True`), preventing overdefinition of the carbonate system and initializing sediment porewater profiles in thermodynamic equilibrium with solid $\text{CaCO}_3$.
  - Gated all carbonate equilibrium speciation behind the `carbonate_equilibrium_chemistry` parameter dictionary in `model.configure()`, isolating non-carbonate models from side effects.
  - Added scientific documentation with thermodynamic derivations and literature citations in `docs/carbonate_chemistry.org`.
- **Species-Agnostic Equation System & SymPy Analytical Jacobian Generator**:
  - Completely generalized `generate_equation_system.py` to be species-agnostic, replacing hardcoded species checks (`HS`, `H2S`, `Fe2`, `FeS`, `TS2`, `VCDT`) with phase-permutation detection (`liquid_to_liquid`, `solid_to_liquid`, `liquid_to_solid`, `solid_transformation`) and reaction mechanism classification.
  - Automated analytical chemical Jacobian assembly via SymPy symbolic differentiation.
  - Dynamic derivation of speciation factors and equilibrium partitioning from `species.py` metadata (`fraction`, `equilibrium_of`, `alias_of`, `isotope_of`, `isotope_standards`).
  - Added generic helper functions `calculate_fractionated_rate_coeff` and `partition_equilibrium_isotope` in `diff_lib.py`.
- **Multi-Isotope Cross-Derivatives & Coupling**:
  - Populated analytical cross-derivatives for companion isotope species when differentiating with respect to non-isotope reactants, scaling rates by reactant isotope ratios to eliminate numerical front ratio divergence.
  - Generalized cross-derivative logic across all isotope systems (S, C, N, O), dynamically resolving standard ratios from species definitions.
  - Added `get_total_delta` function in `diff_lib.py` for multi-species pooled isotope delta calculations with test suite in `tests/test_get_total_delta.py`.
- **Calcite Reactions & Diagnostics**:
  - Added dedicated calcite precipitation and dissolution reaction handling with smooth transitions across saturation state ($\Omega$).
  - Coupled reversible saturation isotope reactions to Total Alkalinity (TA) and Dissolved Inorganic Carbon (DIC) in the analytical chemical Jacobian.
  - Added carbonate system diagnostics and live plotting support.
  - Added `prefill=True` keyword in `species.py` to allow initializing species profiles to boundary values instead of zeros.
- **Timestamp-Aware Automatic Equation Regeneration**:
  - The equation generator now inspects modification timestamps of all core Mantis source files to automatically rebuild equation systems when the library is updated.

### Fixed

- Corrected units in reversible saturation reactions: unified $[\text{H}^+]$ scaling in $\partial\Omega/\partial h$ for mineral reactions and ensured consistent units for $k_{H^+}$.
- Simplified dynamic $H^+$ parameter handling in generated equation systems.
- Added `__future__.annotations` and `Sequence` import in `diff_lib.py` to resolve Python 3.12 CI compatibility.
- Excluded non-carbonate TA from kinetic isotope rate expressions.

## [0.2.1] - 2026-10-15
- fixed github CI errors

## [0.2.0] - 2026-10-15

### Added

- **Generalized Isotope Modeling & Standards Framework**:
  - Dynamically handle all isotope companion species across `diff_lib.py` and `live_plot_lib.py` instead of relying on hardcoded mappings.
  - Added support for explicit isotope reference standards (e.g., `VCDT` for sulfur) with custom standard ratios and metadata-defined `delta_name`.
  - Added support for species without explicit stoichiometry (defaulting to 1.0) and maintained backwards compatibility for legacy `d_<base>` column names alongside `d34S_<species>`.
  - Updated isotope unit representations from per mil (`permil` / `‰`) to milli Urey (`mUr`) per IUPAC conventions across documentation, examples, and plot exports.
 
- **Equation System Generation & Dynamic Limiters**:
  - Dynamic extraction of Monod half-saturation constants from rate expressions with phase-aware (solid vs. fluid phase) scaling based on sediment porosity.
  - Implemented dynamic limiter inclusion based on actual reactant and inhibition usage, eliminating unused terms and redundant code in generated equation scripts.
  - Added `force_regen` and `rebuild_equations` options in `generate_equation_system` and added the `--force-regen` CLI argument to bypass cached equations and rebuild.
  - Added automatic equation regeneration checks comparing file modification timestamps of generator and reaction scripts.
- **Model Configuration & Video Controls**:
  - Added strict pH validation during `DiageneticModel` initialization with descriptive error guidance.
  - Enhanced `configure()` with generic Pint-based unit conversions for geometric, environmental, transport, and grid parameters.
- **CI/CD & Documentation**:
  - Added Python 3.14 to GitHub Actions test matrix across Linux environments.
  - Added status, PyPI version, Python versions (3.12–3.14), and AGPL license badges to `README.md`.
  - Expanded tutorial documentation (`docs/tutorial.md`) with isotope delta boundary condition examples, updated geochemical constants, and equation regeneration options.
  - Added comprehensive test coverage in `tests/test_diagenetic_model.py` for isotope standards, delta columns, and missing file diagnostics.

### Changed

- **Examples**:
  - Streamlined `examples/velde_et_al_2016/run_velde_fast.py` by removing unnecessary manual time stepping parameters (`dt_init`, `dt_min`, `dt_tolerance`).
  - Simplified limiter calculation logic in `velde_et_al_2016` by consolidating phase scaling into a unified block.
- **Plotting**:
  - Refactored `plot_data_new.py` to dynamically detect and plot isotope delta columns.

### Removed

- Removed obsolete `docs/tutorial.org` file.
- Removed deprecated default parameter assignments for `Fe2_diss`, `Fe2_sorb`, `hs_frac`, and `h2s_frac`.

## [0.1.2] - 2026-10-12

### Added

- **File Path Resolution & Diagnostic Error Handling**:
  - Enhanced file path resolution in `DiageneticModel` (`_resolve`), searching the current working directory, the model script directory (`base_dir`), and fallback naming patterns (such as `<experiment>_reactions.py`).
  - Implemented early file validation (`validate_simulation_files()`) during `DiageneticModel` initialization and setup to catch missing simulation files before simulation execution.
  - Added informative error diagnostics (`[MANTIS ERROR]`) detailing exact search locations and resolution guidance when species, reactions, constants, limiters, or plot layout files are missing.
  - Improved plot layout file resolution in `plot_data_new.load_layout_from_file` and `plot_summary` with clear error reporting and search path feedback.
  - Added unit test suite in `tests/test_diagenetic_model.py` testing missing file scenarios, exit behavior, and directory resolution from both CWD and model base directories.

## [0.1.1] - 2026-10-12

### Added

- **Steady-State Detection & Convergence**:
  - Implemented a grid-independent spatial $L_2$ steady-state convergence check in `run_non_steady_state_solver_monolithic`. Computes a volume-weighted root-mean-square (RMS) change across grid cells per species and checks against `steady_state_tolerance` (or falls back to `dt_tolerance` if set).
  - Added a minimum step requirement (step > 5) to prevent premature steady-state termination.
- **Model Parameters & Unit Conversions**:
  - Added support for grid spacing parameters with unit conversion in `DiageneticModel`: `initial_spacing`, `reaction_zone_spacing`, and `max_spacing`.
  - Added support for the `reaction_zone` tuple/list interval parameter with unit conversion.
  - Added support for `steady_state_tolerance` and `dt_tolerance` solver tolerance parameters.
  - Added `check_reactant_coexistence` boolean option and enabled the post-simulation reactant coexistence diagnostic by default.
- **Examples**:
  - Added fast and slow simulation setups for the Velde et al. (2016) sediment diagenesis benchmark:
    - `examples/velde_et_al_2016/run_velde_fast.py` & `kinetic_constants_fast.py`: fast configuration with pyrite precipitation.
    - `examples/velde_et_al_2016/run_velde_slow.py` & `kinetic_constants_slow.py`: slow configuration tracking sulfur isotopes.
- **CI/CD & Automation**:
  - Added GitHub Actions workflow `.github/workflows/tests.yml` to run automated test suites across Python 3.12, 3.13, and 3.14.
  - Added GitHub Actions workflow `.github/workflows/publish-pypi.yml` for automated PyPI package publishing upon GitHub releases.
- **Documentation**:
  - Added comprehensive documentation on physical units (`pint` integration) and non-uniform grid generation to `docs/tutorial.md` and `docs/tutorial.org`.

### Changed

- **Rate Laws & Equation System Generation**:
  - Simplified particulate organic carbon (POC) respiration rate equations by removing redundant coefficient calculations.
  - Simplified FeS precipitation and dissolution rate formulation by removing unnecessary Michaelis-Menten terms.
  - Adjusted default smoothing parameter `fes_smooth_epsilon` from `0.05` to `0.01` for sharper, smoother reaction transitions.
  - Dynamically extract and handle active POC species and kinetic parameter pairs instead of using hardcoded POC fast/slow loops.
- **Differential Operators Library (`diff_lib`)**:
  - Added type annotations across numerical and differential operator functions.
  - Improved formatting, line wrapping, indentation, and visual structure.
- **Project Packaging & Metadata**:
  - Updated package distribution name to `mantis-rtm` and enabled dynamic versioning using `setuptools_scm`.
  - Added `pint` as an explicit core dependency in `pyproject.toml` and `requirements.txt`.
  - Added AGPL-3.0-or-later license configuration and classifiers.
  - Configured project URLs (Homepage, Repository, Issues) and updated build ignore patterns in `.gitignore`.
- **Examples**:
  - Corrected FeS dissolution rate constant in `examples/velde_et_al_2016/kinetic_constants_slow.py`.
  - Adjusted broken axis limits in `examples/velde_et_al_2016/plot_layout.py` for clearer concentration profile visualization.

### Removed

- Removed obsolete `examples/velde_et_al_2016/run_velde_model.py` script.
- Removed legacy table of contents from tutorial documentation.

## [0.1.0] - 2026-10-11

- Initial tagged release with core MANTIS reactive transport solver and tutorial documentation.
