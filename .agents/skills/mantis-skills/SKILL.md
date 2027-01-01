---
name: mantis-skills
description: >-
  Guides agents in creating, configuring, validating, and running new MANTIS
  (mantis-rtm) 1-D reactive-transport diagenetic model projects, including
  translating scientific journal articles into Mantis models. Use when the
  user asks to replicate a paper in Mantis, create a new Mantis model, convert
  literature reaction rates or solid/liquid units, set up Jin-Bethke
  bioenergetic kinetics, choose grid_setup, or configure species, reactions,
  kinetic constants, boundary conditions, speciation, isotopes, or plot layouts.
---

# Creating a New MANTIS Model Project

MANTIS (`mantis-rtm`) uses a modular, declarative Python project layout per
model. Every model lives in its own directory containing five files:

```text
<model_dir>/
├── species.py             # Chemical species, phases, diffusion, BCs, speciation, isotopes
├── reactions.py           # Kinetic limiters and stoichiometric reaction network
├── kinetic_constants.py   # Rate constants, half-saturation constants, Ksp (unit-aware)
├── plot_layout.py         # Optional declarative summary plot panels & data comparison
└── run_model.py           # Entry script configuring DiageneticModel and running solver
```
Custom filenames (e.g., `kinetic_constants_fast.py`, `skagerrak.py`) are supported —
always check the arguments passed to `DiageneticModel(...)` in the run script.

For full field-by-field schemas, unit conversion notes, and `model.configure(...)`
options, see [configuration.md](./references/configuration.md).
When translating a model from a scientific journal article (rate extraction,
solid/liquid and `wt%` conversions, Jin-Bethke bioenergetic kinetics, and grid
design), read [paper_to_model.md](./references/paper_to_model.md) first.
For molecular diffusion lookups, custom diffusion functions, and kinetic or
equilibrium isotope fractionation, see [diffusion_and_isotopes.md](./references/diffusion_and_isotopes.md).

## Workflow

### 0. Draft an Implementation Plan & Identify Missing Parameters

Before writing or modifying model files, create a concise **implementation plan**
for the user covering:
- Model architecture (species & phases, reactions, kinetic approach, speciation,
  isotopes, boundary conditions, and `grid_setup`).
- Every **missing parameter or ambiguity** (missing kinetic/equilibrium/fractionation
  constants, diffusion parameters, BCs, stoichiometry, `T`/`S`/`P`, porosity/burial).

Give the user an explicit choice:
1. **Provide the missing values** directly, or
2. **Ask the agent to look them up** in the scientific literature.

When asked to look up values, follow the **Literature Lookup Protocol** in
[paper_to_model.md](./references/paper_to_model.md) (report source, exact table/equation,
**DOI**, and any unit/temperature conversion, and record them as inline comments).
Never silently substitute placeholder values without flagging them in the plan.

### 1. Extract & Normalize from the Paper (When Replicating Literature)

If building from a journal article, extract domain geometry, porosity/burial
(`w_0` vs. `w_∞`), boundary conditions, species phases, stoichiometry, rate
normalization (`ref_species`), and kinetic/thermodynamic constants using the
checklist and conversion tables in [paper_to_model.md](./references/paper_to_model.md).
Choose the matching kinetic approach:
- **Mass-action / Monod + inhibition** for standard redox diagenesis.
- **Reversible `<->` saturation kinetics** (`reversible_saturation`) for liquid–solid mineral precipitation/dissolution (e.g., `Fe2_liq + HS- <-> FeS + H+`, `Ca^2+ + CO3^2- <-> Calcite`).
- **Reversible `<->` equilibrium kinetics** (`reversible_equilibrium`) for coupled finite-pool equilibria (e.g., `HS- + S^0 <-> S2^2- + H+`) with unified porosity basis, unit solid activity switch, and eigenvalue-bounded relaxation rate.
- **Jin-Bethke bioenergetic kinetics** (`"bioenergetics": {"chi": ..., "dG_min": ...}` plus `thermodynamics_file` and `activity_model`) for energy-limited microbial networks.

### 2. Choose a Starting Point

If working inside the MANTIS source repo, copy from `src/mantis/examples/`. In a
standalone project directory, run `mantis-create-examples --target-dir <dir>` to
fetch the same templates:

- **From scratch (minimal template):** `start_here/basic_transport_and_reaction/`
- **Coupled redox + pH + speciation + solid/sorbed iron:** `src/mantis/examples/SimpleFe/`
- **Cold-vent advection + carbonate system + custom `init`/`bc_bot`:** `src/mantis/examples/Luff_and_Wallmann_2003/`
- **Jin-Bethke bioenergetic kinetics (e.g., AOM/SMTZ):** `src/mantis/examples/dale_2008/`
- **Kinetic + acid-base equilibrium isotopes (S, C, CaCO₃):** `src/mantis/examples/velde_2016/with_isotopes/` and `with_isotopes_CaCO_dissolution/`
- **Pure transport + chromatographic equilibrium isotope fractionation:** `src/mantis/examples/chromatographic_fractionation/`
- **Coupled socket server mode (`MantisClient`):** `src/mantis/examples/velde_with_server/`

### 3. Define Species (`species.py`)

Declare a top-level `species` dictionary. Each key is a species name with:
- `phase`: `"solid"`, `"liquid"`, or `"mixed"` (if `"mixed"`, also set `"basis": "porewater"`).
- `include`: `True` for transported PDE state variables.
- `formula`: Chemical formula string (e.g., `"SO4^2-"`, `"CH2O"`, `"FeOOH"`).
- `diffusion`: `None` for solids; `{"m0": ..., "m1": ...}` with `"diff_coeff_function": "diff_coeff"` for Boudreau (1997) solutes; or `"diff_coeff_function": "boudreau_o2"` with `"diffusion": None` for O₂. **Always add an inline comment citing the source** (author, year, table/equation, and any unit conversion) for every diffusion constant.
- `bc_top`: e.g., `{"Dirichlet": 28.0}`, `{"Dirichlet": 28.0, "dbl": "0.05 cm"}`, `{"Robin": "0.31 mmol/(cm^2 * yr)"}`, or `{"Neumann": 0.0}`.
- `prefill`: `True` to initialize the column from the top BC (optional; defaults to `False`).

Optional top-level dicts in `species.py`:
- `speciation`: Defines `"carbonate_system"`, `"complexation"`, `"acid_base"`, or `"partition"` equilibria (automatically creates non-transported diagnostic species such as `CO3`, `HCO3`, `HS`, `H2S`, `Fe2_liq`, `Fe2_dis`, `Fe2_sorbed`).
- `isotope_standards`: Defines reference ratios (with `"unit": "mUr"`). Pair with `"isotopes": {"<iso_name>": "<element>"}` and isotope delta values in `bc_top`.

### 4. Define Limiters & Reactions (`reactions.py`)

Declare `limiters` (dict) and `reactions` (list of dicts):
- Write base implicit limiters as `"NAME": "1.0 / (c.SPECIES + K_SPECIES)"`. MANTIS automatically derives Monod limitation (`C / (C + K)`) when referenced in `"limiters": ["NAME"]` and inhibition (`K / (C + K)`) when referenced in `"inhibitors": ["NAME"]`.
- Each reaction dict requires `"reaction_name"`, `"reaction"` (stoichiometric string using `->` for irreversible or `<->` for reversible), and `"k_value_name"`.
- For kinetic reactions, optionally specify `"ref_species"` (the species to which the rate constant is normalized).
- For reversible liquid–solid mineral precipitation/dissolution (`reversible_saturation`), pass a dict for `"k_value_name"` with keys `"precipitation"`, `"dissolution"`, and `"equilibrium"`.
- For general reversible equilibria (`reversible_equilibrium`, including heterogeneous `pK_x` equilibria such as `HS- + S^0 <-> S2^2- + H+`), pass a dict for `"k_value_name"` with `{"rate": ..., "pK_eq": ...}` (or `"K_eq"`), or `{"forward": ..., "backward": ...}`, plus optional `"solid_activity": "unit"` (default) and `"solid_half_sat"`. See [configuration.md](./references/configuration.md).
- For isotopic fractionation, add `"isotope_fractionation": {"<src> to <dst>": ["<alpha_name>", "<limiter_name>"]}` (limiter is optional: `["<alpha_name>"]` or `"<alpha_name>"` also works). See [diffusion_and_isotopes.md](./references/diffusion_and_isotopes.md) for the `alpha` sign convention, multi-reactant pools, and disproportionation branching.

Every species referenced in `reactions.py` must exist in `species.py` (or be produced by `speciation`), and every constant/K name in `reactions.py` and `limiters` must exist in `kinetic_constants.py`.

### 5. Define Constants (`kinetic_constants.py`)

Declare a top-level `kinetic_constants: dict` with Pint-compatible unit strings (MANTIS converts automatically to SI: m, s, mol). **Always add an inline comment with a citation** (author, year, table/equation, and any unit conversion or placeholder note) for every kinetic/equilibrium constant:

```python
kinetic_constants: dict = {
    "k_POC": "0.01 1/year",        # Du (2023), Table 6
    "K_SO4": "1.0 mol/m^3",        # Du (2023), Table 6: 1e-3 mmol/cm^3_pw
    "K_FeOOH": "3000.0 mol/m^3",   # Du (2023), Table 6: 3.0 mmol/cm^3_solid
    "FeS_sp": f"{1000.0 * 10.0 ** (-3.2)} mol/m^3",  # Du (2023), Table 6: 10^-3.2 (mmol/cm^3)^-1
    "FeS_isp": "520.0 mol/(m^3*year)",  # Du (2023), Table 6: 0.2 * ds_rho mmol/(cm^3*yr)
    "FeS_isd": "1e-6 1/year",      # Near-zero placeholder to mirror precipitation-only kinetics
}
```

You can quickly inspect SI-converted values by adding:

```python
if __name__ == "__main__":
    from mantis.diff_lib import convert_reaction_constants
    for k, v in convert_reaction_constants(kinetic_constants).items():
        print(f"{k} = {v:.2e}")
```

For age-dependent organic matter reactivity (`sed_age`, `AgeProfile`, `AgeScaledExpression`, and bioturbation's effect on `compute_sediment_age`), see [configuration.md](./references/configuration.md).

### 6. Create Plot Layout & Output (`plot_layout.py`, optional)

Define `liquid_species(...)`, `solid_species(...)`, and `reaction_rates(...)` panels and arrange them in `plot_panels = [[...], [...]]`. Optionally set `comparison_data` and `species_mapping` to overlay reference CSV measurements.

In `run_model.py`, save outputs with `result.save_csv()`, `result.save_state()`, and `result.plot_summary(outfile="run_model.svg")` (defaults to `<plot_name>.pdf`). For time-evolution **video generation** (requires `ffmpeg`), set `video_dt="10 yr"` in `model.configure(...)` or pass `--video "10 yr"` (plus optional `--video-dpi`, `--video-workers`, `--display-length`) on the CLI. See [configuration.md](./references/configuration.md) for all plot and video options.

### 7. Write Entry Script (`run_model.py`)

```python
from pathlib import Path
from mantis import DiageneticModel

def main():
    base_dir = Path(__file__).resolve().parent
    model = DiageneticModel(
        base_dir=base_dir,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants.py",
        layout="plot_layout.py",
    )
    model.configure(
        grid_setup=[
            ["0 cm", "5 cm", "50 um", "2 mm"],
            ["5 cm", "50 cm", "2 mm", "2.4 cm"],
        ],
        t_end="2 kyr",
        dt_max="10 yr",
        temp=[5.0, 5.0],
        salinity=35.0,
        pressure=50.0,
        w="0.2808 cm/yr",
        phi={"top": 0.9, "bottom": 0.8, "decay": "2 cm"},
        bioturbation={"BT0": "10 cm^2/year", "profile": "exponential", "attenuation": "3 cm"},
        bioirrigation={"BI0": "10 /year", "profile": "exponential", "attenuation": "2 cm"},
        isotopes=False,
    )
    model.parse_cli_args()
    result = model.run()
    result.save_csv()
    result.save_state()
    result.plot_summary(outfile="run_model.svg")

if __name__ == "__main__":
    main()
```

Note: `temp`, `salinity`, and `pressure` must always be explicitly configured (either in `model.configure(...)` or, for `salinity`/`pressure`, inside `speciation["carbonate_system"]`).

### 8. Validate & Verify

1. **Validate cross-references without generating output or running the solver:**
   ```bash
   generate-equation-system \
     -s <model_dir>/species.py \
     -r <model_dir>/reactions.py \
     -k <model_dir>/kinetic_constants.py \
     --validate-only -v
   ```
   (When `limiters` are defined inside `reactions.py`, the generator reads them directly. If `generate-equation-system` is not on `PATH`, run `python -m mantis.generate_equation_system ...` using the Python/conda/venv environment where `mantis-rtm` is installed.)
2. **Run a quick smoke test** (e.g., override `--t-end` or set a short `t_end` / `max_steps`) before running long simulations, then execute:
   ```bash
   python <model_dir>/run_model.py
   ```
3. **Check generated artifacts:** Verify the output CSV, saved `.npz` state file, summary plot (`.svg`/`.pdf`), and diagnostic files in `<model_dir>/logs/` (reactions, rate laws, kinetic constants, boundary conditions, and elemental mass balance CSVs).
4. **If adding a test or benchmark in this repo:** Check `tests/` (e.g., `test_simplefe_simulation_benchmark.py`) and run `pytest` on the relevant test file.

### Sanity Checks (Before & After Running)

- **No double-counted reactants in limiters:** On a **2nd-order** reaction (`A + B -> ...`), do **not** add a Monod `"limiters"` entry on `A` or `B` — both concentrations are already multiplied into the rate law, so a limiter on `A` creates an unintended `A² / (A + K_A)` dependence. (On a **1st-order** reaction with `"reaction_order": 1`, a Monod limiter on the *other* reactant `B` is valid and avoids double-counting.)
- **Implicit limiters only:** Every entry in `limiters` uses `1.0 / (c.<sp> + K_<name>)`, never `c.<sp> / (c.<sp> + K_<name>)`.
- **Explicit `ref_species`:** Set `"ref_species"` explicitly on any non-1:1 reaction so `scaling_factor = master_stoich / stoich_ref` matches the published rate constant.
- **Stoichiometry, charge & `H+`:** Every reaction balances elements and charge; remember `H+` on the LHS of an irreversible `->` reaction is balance-only (not multiplied into the rate law) unless `Hplus` has `include: True`.
- **Phase basis & `has_solid`:** Reactions with any `"solid"` or `"mixed"` reactant scale by `1 - phi` (liquid-only by `phi`). Confirm converted units match `logs/04_kinetic_rate_laws.csv` and `logs/06_kinetic_constants.csv`.
- **Reversible `<->` scope:** Use `<->` strictly for `solute(s) <-> solid mineral` saturation with `"precipitation"`, `"dissolution"`, and `"equilibrium"` keys. Use a forward/reverse `->` pair for non-mineral reversible reactions.
- **Isotope `alpha` sign & placement:** Verify `alpha = k_light / k_heavy` (`ε = (1 - alpha) * 1000` in `mUr`; `alpha > 1` depletes heavy isotope in product, `alpha < 1` enriches it). Confirm `"isotope_fractionation"` is only on irreversible `->` reactions (`<->` ignores it).
- **Citations & placeholders:** Every diffusion constant (`species.py`) and kinetic/equilibrium/fractionation constant (`kinetic_constants.py`) has a Pint unit string (or dimensionless note) and an inline citation + DOI comment (or explicit `# PLACEHOLDER`).
- **Jacobian check:** Confirm any `[MANTIS] Non-linear chemical coupling detected` message in the startup log is expected (not caused by an explicit limiter or unnecessary `reaction_order: 0`).
- **Post-run conservation:** Inspect `logs/07_elemental_mass_balance.csv`, `logs/05_boundary_conditions_and_fluxes.csv`, and (when `isotopes=True`) `get_total_delta(...)`.

## Common Pitfalls

- **Missing `temp`, `salinity`, or `pressure`:** `model.configure(...)` requires all three explicitly.
- **Mismatched names between files:** Every species in `reactions.py` must be defined in `species.py` (or created by `speciation`), and every rate constant / half-saturation constant / fractionation factor must be in `kinetic_constants.py`.
- **Unit mismatch:** MANTIS uses SI base units internally (`mol/m^3`, `m`, `s`). Note that `1 mmol/L = 1 mol/m^3` for solutes, whereas `1 mmol/cm^3 = 1000 mol/m^3` (common in SedTrace/literature tables).
- **Isotope units:** Always express delta units as `mUr` (milli Urey), never per-mil symbols.
- **Unbounded `FeOOH` or solid concentrations in limiters:** Wrap solid concentrations in `np.maximum(c.FeOOH, 0.0)` inside limiters when Newton steps can transiently overshoot near zero.
- **Explicit limiters & numerical Jacobian fallback:** Always write base limiters as `1.0 / (c.<sp> + K_<name>)`, never `c.<sp> / (c.<sp> + K_<name>)`. Check `logs/<name>_equations.py` and the startup log if runs slow down due to omitted analytical Jacobian terms (`"bioenergetics"`, `"reaction_order": 0`, limiter derivatives) or auto-fallback to the finite-difference Jacobian — see [configuration.md](./references/configuration.md) for rewrite patterns.
