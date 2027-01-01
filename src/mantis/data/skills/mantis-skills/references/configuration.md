# MANTIS Model Configuration Reference

This reference summarizes the declarative schemas used across a MANTIS model
project. Examples in this repository are the authoritative source:
- `src/mantis/examples/start_here/basic_transport_and_reaction/` (minimal)
- `src/mantis/examples/SimpleFe/` (solids, solutes, mixed pool, speciation, pH, comparison CSV)
- `src/mantis/examples/velde_2016/with_isotopes/` (sulfur isotopes and fractionation)

## 1. `species.py`

### `species` Dictionary

Each entry maps a unique species name to a configuration dict:

| Key | Required | Description |
| :--- | :---: | :--- |
| `phase` | Yes | `"solid"`, `"liquid"`, or `"mixed"`. |
| `basis` | For `"mixed"` | Usually `"porewater"`. |
| `include` | Yes | `True` for primary transported PDE variables; `False` for diagnostic/non-transported species. |
| `formula` | Yes | Chemical formula string (e.g., `"CH2O"`, `"FeOOH"`, `"SO4^2-"`, `"Fe^2+"`, `"H2S"`). |
| `diff_coeff_function` | Solutes/mixed | `"diff_coeff"` (Boudreau 1997) or `"boudreau_o2"` (for O₂). |
| `diffusion` | Solutes/mixed | `{"m0": float, "m1": float}` for `"diff_coeff"`, or `None` for solids and `"boudreau_o2"`. |
| `bc_top` | Usually | Boundary condition dict at the SWI (see below). |
| `bc_bot` | No | Canonical bottom BC dict (e.g., `{"Dirichlet": 68.0}`); defaults to zero-gradient Neumann. (`bc_bottom` is accepted as an alias.) |
| `init` | No | Initial profile: scalar (`0.0`) or callable (`lambda z: ...`). Overrides `prefill`. |
| `prefill` | No | `True` to initialize the full column from `bc_top` (default `False`). |
| `isotopes` | No | `{"<companion_name>": "<element>"}` (e.g., `{"SO4_S32": "S"}`). |

Common `bc_top` forms:
- `{"Dirichlet": 28.0}` — fixed concentration in `mol/m^3` (`mmol/L`).
- `{"Dirichlet": 28.0, "dbl": "0.05 cm"}` — Dirichlet with diffusive boundary layer.
- `{"Dirichlet": "5.4574e-5 mmol/l"}` — Pint unit string.
- `{"Dirichlet": 28.235728, "d34S": 21}` — Dirichlet with isotopic composition (in `mUr`).
- `{"Robin": "0.31 mmol/(cm^2 * yr)"}` — fixed surface flux (typical for solids).
- `{"Neumann": 0.0}` — zero-flux/gradient boundary.

### `speciation` Dictionary (Optional)

Declares algebraic equilibrium partitioning coupled to the primary species:

1. **Carbonate system** (`"type": "carbonate_system"`):
   ```python
   "carbonate_system": {
       "type": "carbonate_system",
       "bc_top": {"DIC": 2.345, "pH": 7.59},
       "pressure": 50.0,     # bar
       "salinity": 35.0,     # PSU
       "ph_scale": "free",
   }
   ```
2. **Mixed-phase complexation / adsorption** (`"type": "complexation"`):
   ```python
   "fe2_speciation": {
       "type": "complexation",
       "primary": "Fe2_total",
       "constants": {"KFe_ads": 0.001, "beta_Cl": 0.4292},
       "species": {
           "Fe2_dis": {
               "phase": "liquid",
               "formula": "Fe^2+",
               "fraction": "1.0 / (1.0 + KFe_ads * POC * dstopw)",
           },
           "Fe2_liq": {
               "phase": "liquid",
               "formula": "Fe^2+",
               "fraction": "1.0 / ((1.0 + KFe_ads * POC * dstopw) * (1.0 + beta_Cl))",
           },
       },
   }
   ```
3. **Acid-base speciation** (`"type": "acid_base"`):
   ```python
   "sulfide_acid_base": {
       "type": "acid_base",
       "primary": "H2S_tot",
       "constants": {"pKa1": 6.8912},
       "species": {
           "HS": {"formula": "HS-", "fraction": "Ka1 / (Hplus + Ka1)", "include_in_TA": 1.0},
           "H2S": {"formula": "H2S", "fraction": "Hplus / (Hplus + Ka1)"},
       },
   }
   ```

4. **Mixed-phase partitioning** (`"type": "partition"`):
   ```python
   "fe2_partitioning": {
       "type": "partition",
       "primary": "Fe2_total",
       "fractions": {
           "dissolved": "1.0 / (1.0 + ((1.0 - phi) / phi) * k.Fe2_p_eq)",
           "sorbed": "(((1.0 - phi) / phi) * k.Fe2_p_eq) / (1.0 + ((1.0 - phi) / phi) * k.Fe2_p_eq)",
       },
       "species": {
           "Fe2_liq": {"phase": "liquid", "alias_of": "Fe2_total.dissolved"},
           "Fe2_sorbed": {"phase": "solid", "alias_of": "Fe2_total.sorbed"},
       },
   }
   ```
   Tip: Inside speciation expressions (`"fraction"` or `"fractions"`):
   - Any key in `"constants"` starting with `"pK"` (e.g., `"pKa1"`, `"pKB"`, `"pKx"`) is **automatically converted** to `K* = 10.0 ** (-v)` (dropping the leading `"p"`).
   - `Hplus` is in **`mol/L`** (`10.0 ** (-pH)`), matching `K*` (note: this differs from `c.Hplus` / reversible `<->` `k_Hplus`, which are in `mol/m^3`).
   - Kinetic constants from `kinetic_constants.py` are available via `k.<name>` (e.g., `k.Fe2_p_eq`). `phi`, `dstopw`, `pH`, and live species concentrations are also available.

   **Choosing `speciation` vs. `reversible_equilibrium`:** All four `speciation` types (`carbonate_system`, `complexation`, `acid_base`, `partition`) partition a **single** primary pool (fractions sum to 1). They cannot gate formation on a second finite reactant (such as solid `SO`), deplete that second pool, or track multi-atom stoichiometry/isotopes from two distinct pools (e.g., `S_n = S2^2-` from `HS- + SO`). For coupled two-pool fast equilibria (including heterogeneous aqueous-solid `pK_x` equilibria), use the native **`"type": "reversible_equilibrium"`** reaction type instead of algebraic `speciation` or manual forward/reverse `->` pairs.

### `isotope_standards` Dictionary (Optional)

```python
isotope_standards: dict = {
    "d34S": {
        "element": "S",
        "standard": "VCDT",
        "ratio": 0.044162589,
        "unit": "mUr",
    },
}
```

## 2. `reactions.py`

### `limiters` Dictionary

Define base implicit limiters as `1.0 / (c.<species> + K_<name>)`:

```python
limiters = {
    "FeOOH": "1.0 / (np.maximum(c.FeOOH, 0.0) + K_FeOOH)",
    "SO4": "1.0 / (c.SO4 + K_SO4)",
}
```

MANTIS automatically derives:
- `<NAME>_implicit`: `1.0 / (C + K)`
- `<NAME>_explicit`: `C / (C + K)` (used by `"limiters": ["<NAME>"]` when not factored implicitly)
- `<NAME>_inhibit` / `<NAME>_inhib`: `K / (C + K)` (used by `"inhibitors": ["<NAME>"]`)

**Anti-pattern — never write explicit `c.<sp> / (c.<sp> + K)` limiters:** Always define base limiters in implicit form `1.0 / (c.<sp> + K_<name>)`. Writing `C / (C + K)` directly breaks automatic factoring against `master_species` (risking double-multiplication by `C` and weaker diagonal stiffness control) and produces incorrect inhibition terms if referenced in `"inhibitors"`.

### Analytical vs. Numerical Jacobian & Rewrite Patterns

`compute_chemical_jacobian` (in generated `logs/<name>_equations.py`) evaluates exact analytical derivatives, **but omits**:
- Bioenergetic (Jin-Bethke) reactions (`"bioenergetics"`),
- Zeroth-order kinetic reactions (`"reaction_order": 0`), and
- Limiter derivatives (`dL/dC`).

**Auto-fallback (`classify_jacobian_strategy` in `model.py`):** Unless `use_numerical_jacobian` is explicitly set by the user, MANTIS automatically switches to the vectorized finite-difference numerical Jacobian (`use_numerical_jacobian = True`) and prints `[MANTIS] Non-linear chemical coupling detected (...)` when any of the following are present:
- Procedural speciation hooks or dynamically coupled speciation fractions (including nonlinear self-sorption with reactions),
- Dynamic carbonate equilibrium coupled to mineral saturation states,
- Bioenergetic (Jin-Bethke) reactions,
- Reactions using `isotope_backflux`,
- Limiters/inhibitors coupling `>= 2` species, applying nonlinear math (`exp`, `log`, `where`, `tanh`, `erf`), or depending on species concentrations in `0`th-order reactions.

**Performance & convergence tradeoff:** The finite-difference Jacobian adds extra residual evaluations per Newton step scaling with transported species count `S` (noticeably slower when isotopes double `S`). Running with omitted terms in the analytical Jacobian slows Newton convergence and forces smaller `dt`.

**Approximation ladder to stay in the analytical Jacobian** (only simplify when physically justified):
1. **Keep Jin-Bethke / 0th-order double-Monod** when thermodynamic stalling near `ΔG_net ≈ 0` or saturation well above `K` materially changes the steady state.
2. **1st-order + single Monod** when `[A] << K_A` but `[B]` spans `K_B`: `k_eff = v_max / K_A`.
3. **Bimolecular mass-action** when `[A] << K_A` and `[B] << K_B`: `k_eff = v_max / (K_A * K_B)` (exact analytical Jacobian for both reactants; e.g., `AOM` without double-Monod stalling).

**Diagnostics:** If a run takes unexpectedly small timesteps or runs slowly, check the startup log for `[MANTIS] Non-linear chemical coupling detected` and inspect `logs/<name>_equations.py` (`compute_chemical_jacobian`) and `logs/04_kinetic_rate_laws.csv`.

### `reactions` List

| Key | Required | Description |
| :--- | :---: | :--- |
| `reaction_name` | Yes | Unique identifier for logging and reports. |
| `type` | No | Optional explicit mechanism: `"reversible_equilibrium"`, `"reversible_saturation"`, etc. (auto-detected from `k_value_name` keys for `<->` reactions). |
| `reaction` | Yes | Stoichiometric equation string (`->` or `<->`). |
| `k_value_name` | Yes | Constant name string, or dict: `{"precipitation", "dissolution", "equilibrium"}` for `<->` `reversible_saturation`, or `{"rate", "pK_eq" \| "K_eq"}` / `{"forward", "backward"}` for `<->` `reversible_equilibrium` (see below). |
| `solid_activity` | No | For `reversible_equilibrium`: `"unit"` (default; pure solid excluded from mass action, smooth Monod switch `C/(C+K)`) or `"mass_action"`. |
| `solid_half_sat` | No | For `reversible_equilibrium` with `"unit"` solid activity: positive float, constant name, or `{solid_species: float_or_const}` (default `1e-6 mol/m^3`). |
| `ref_species` | No | Species to which the kinetic rate constant is normalized. |
| `reaction_order` | No | Override inferred reaction order (alias: `order`, e.g., `0` for zeroth-order or `1`/`2`). |
| `limiters` | No | List (or dict) of limiter names from `limiters`. |
| `inhibitors` | No | List of inhibitor names from `inhibitors` / `limiters`. |
| `isotope_fractionation` | No | e.g., `{"SO4_S32 to H2S_tot_S32": ["msr_alpha", "SO4_alpha"]}` (limiter optional: `["alpha"]` or `"alpha"`). Applies to irreversible `->` and `reversible_equilibrium` reactions. |

**`H+` on the LHS of irreversible `->` reactions:** Unless `Hplus` is explicitly declared with `include: True`, water species (`H+`, `OH-`, `H2O`) are marked `is_balance_only = True` in `reaction_translator.py` and excluded from `kinetic_reactants`. Thus `H+` is used for H/charge/alkalinity balance only and is **not** multiplied into the kinetic rate law — so a reaction like `S_n + H+ -> HS- + SO` is pseudo-first-order in `S_n` (rate constant units `1/s` or `1/yr`, not `m^3/(mol*s)`).

### Reversible `<->` Reactions (`reversible_saturation` vs. `reversible_equilibrium`)

MANTIS supports two distinct `<->` (or `<=>`) reaction mechanisms, auto-selected by the keys in `k_value_name` (or set explicitly via `"type"`):

#### 1. `reversible_saturation` (Mineral Precipitation/Dissolution)
- `k_value_name` dict keys are strictly `"precipitation"`, `"dissolution"`, and `"equilibrium"` (not `"forward"` / `"backward"`).
- Saturation state is `omega = prod(reactant_pw ** coeff) / (k_Hplus ** h_denom_power * k_sp)`, where `h_denom_power = sum(prod H+) - sum(react H+)`. The product mineral is treated as a pure solid (activity = 1) and is **not** included in `omega`.
- **`H+` source:** Uses live `c.Hplus` if `TA`, `DIC`, and `Hplus` are all present; otherwise falls back to `k_val.Hplus` → `mp.Hplus` → `10**(-pH) * 1000.0` (`mol/m^3`).
- **Units:** `k_isp` in `mol/(m^3 * s)` (or `yr`), `k_isd` in `1/s` (or `yr`), `k_sp` matching `IAP / [H+]**h_denom_power`.

#### 2. `reversible_equilibrium` (Coupled Fast Equilibria, Including Heterogeneous `pK_x`)
Use for non-mineral reversible equilibria such as `HS + SO <-> S_n + H+`:
- **Mode A (Thermodynamic):** `"k_value_name": {"rate": "<k_eq>", "pK_eq": "<pK>"}` or `{"rate": "<k_eq>", "K_eq": "<K>"}`.
  - `"rate"` has units matching the forward rate constant: `1/s` (or a Pint string like `"10 /yr"`) for symmetric first-order aqueous reactions, or `(mol/m^3)^(1 - n_r) / s` for aqueous reactant order `n_r`.
  - `"pK_eq"` is expected as a **bare dimensionless float** in `kinetic_constants.py` (e.g., `9.0`, not a Pint unit string) in the `mol/L` standard state, and is automatically converted to SI porewater units: `K_eq_SI = 10**(-pK_eq) * 1000**delta_nu_aq` (including `H+`).
  - `"K_eq"` is in SI porewater units (`(mol/m^3)**delta_nu_aq`; use Pint unit strings like `"1e-9 mol/L"` in `kinetic_constants.py`).
  - When non-`H+` aqueous order is symmetric, MANTIS splits `k_eq` as `k_f = k_eq * K_eff / (1 + K_eff)` and `k_b = k_eq / (1 + K_eff)`, keeping `k_f / k_b = K_eff` exact and the relaxation eigenvalue bounded at `-k_eq` (no stiffness blowup).
  - **Rule of thumb for `"rate"`:** Set `rate` roughly 10–100× faster than competing sinks (e.g., pyritization, diffusion, burial).
- **Mode B (Explicit Kinetic Pair):** `"k_value_name": {"forward": "<k_f>", "backward": "<k_b>"}` (both in porewater units).
- **Unified phase basis (no `dstopw` mismatch):** Both directions evaluate in porewater units and share the same bulk porosity factor `phi` (or `1 - phi` only for all-solid reactions), so `phi(z)` cancels identically at equilibrium.
- **Solid activity (`"solid_activity"`):** Defaults to `"unit"` — pure solids are excluded from mass action and gate their direction with `theta_s = max(C_s, 0) / (max(C_s, 0) + K_s)` (controlled by `"solid_half_sat"`, default `1e-6 mol/m^3`). Use `"mass_action"` for explicit solid-concentration dependence.
- **Jacobian & Isotopes:** Includes an exact analytical Jacobian (including `solid_activity` switches, dynamic carbonate `TA`/`DIC` derivatives, and bidirectional multi-atom isotope exchange) and uses the analytical Jacobian by default.

## 3. `kinetic_constants.py`

All values in `kinetic_constants: dict` are converted to SI (`m`, `s`, `mol`) via Pint.
**Always add an inline comment with a citation** (author, year, table/equation, and any unit conversion; explicitly mark values as placeholder/assumed if no source exists) for every kinetic, half-saturation, equilibrium, and fractionation constant.

### Age-Dependent Reactivity (`sed_age`, `AgeProfile`, `AgeScaledExpression`)

Import `sed_age` from `mantis.diff_lib` to scale rate constants by steady-state sediment age `A(z)` [yr] (Middelburg power-law reactivity):

```python
from mantis.diff_lib import sed_age

age = sed_age(mode="relative", a0=1.0, a=0.21, b=1.22)

kinetic_constants: dict = {
    "k_POC": age * "0.01 1/year",  # AgeScaledExpression evaluated on model grid (z, w, phi, Db)
    # Or direct Middelburg rate [1/s]: a * (age + a0)**(-b) / (365.25 * 86400.0)
    # "k_POC": sed_age(mode="direct", a0=1.0, a=0.21, b=1.22),
}
```

- `sed_age(mode="relative", a0=1.0, a=0.21, b=1.22, z=None, w=None, phi=None, Db=None)` returns an `AgeProfile` proxy; `z`, `w`, `phi`, and `Db` are filled automatically from the model when omitted.
  - `mode="relative"`: dimensionless factor `((age + a0) / a0) ** (-b)` (equals `1.0` at `age = 0`).
  - `mode="direct"`: apparent rate in SI `[1/s]`: `a * (age + a0) ** (-b) / (365.25 * 86400.0)`.
- Multiplying an `AgeProfile` by a unit string or number (`age * "0.01 1/year"` or `"0.01 1/year" * age`) returns an `AgeScaledExpression` that converts the base factor via Pint and scales it element-wise by the evaluated `AgeProfile`.
- **Bioturbation effect on `compute_sediment_age(z, w, phi=None, Db=None)`:** Solves the solid-particle aging equation `d/dz [ -(1 - phi) * Db * dA/dz + (1 - phi) * vs * A ] = 1 - phi` for mean age `A(z)` [yr]. When `Db > 0`, bioturbation mixes older grains up to the surface, yielding a **non-zero mixed-layer age** even near `z = 0` (unlike pure burial where `A(0) = 0`). Account for this elevated surface age when calibrating `a0` and rate prefactors — run `compute_sediment_age(z, w, phi=phi, Db=Db)` directly to inspect `A(z)` first. Bioirrigation only affects solutes and does not change solid age.

Common unit conversions from literature / SedTrace:
- `1 yr` = `365.25 * 86400 s`
- `1 mmol/L` = `1 mol/m^3` = `1 mM`
- `1 mmol/cm^3` = `1000 mol/m^3`
- `1 mmol/(cm^2 * yr)` = `10 mol/(m^2 * yr)`
- `1 (mmol/cm^3)^-1 yr^-1` = `0.001 m^3/(mol * yr)`

## 4. `model.configure(...)` Key Options

From `src/mantis/model.py`:

- **Grid:** `grid_setup=[[start, stop, start_dz, stop_dz], ...]`, `display_length`
- **Time:** `t_end` (default `"1 kyr"`), `max_steps`, `dt_init` (`"1 day"`), `dt_min` (`"1 minute"`), `dt_max` (`"1 year"`), `steady_state_tolerance` / `dt_tolerance` (`1e-5` `(mol/m^3)/yr`)
- **Environment (required):** `temp` (scalar, `[T_top, T_bottom]`, or 1D array in °C), `salinity` (PSU), `pressure` (bar or unit string)
- **Transport:** `w` (burial velocity, default `"0.2 cm/yr"`), `advection`, `phi` (scalar, dict with `top`/`bottom`/`decay`/`half_depth`, or callable), `diffusive_boundary_layer` / `dbl`, `bioturbation` (dict: `BT0`, `profile`, `attenuation`/`depth`, `solutes`), `bioirrigation` (dict: `BI0`, `profile`, `attenuation`/`depth`), `species_resolved_diffusion` (`True`), `bc_overrides`
- **Chemistry & Solver:** `pH`, `carbonate_equilibrium_chemistry`, `isotopes` (`True`), `delta_threshold_liquid`, `delta_threshold_solid`, `thermodynamics_file`, `activity_model` (`"ideal"`, `"davies"`, `"b_dot"`), `dG_atp`, `state_data` (`.npz` restart path), `solver` (`"monolithic"`), `use_numerical_jacobian` (`False`), `newton_tol` (`1e-3`), `newton_norm` (`"linf"` or `"wrms"`), `max_newton_iters` (`12`), `newton_target_optimal` (`4`)

## 5. `plot_layout.py` & Plot Output

Available declarative panel helpers in the layout namespace:
- `liquid_species({...})` — options: `scale` (`"lin"`/`"log"`), `species` (list), `lim`, `units` (e.g., `"mmol/l"`, `"umol/l"`, `"nmol/l"`), `position` (`"left"`/`"right"`)
- `solid_species([...])` — list of dicts with `scale`, `units` (e.g., `"wt%"`), `relative_to` (e.g., `"Fe"`, `"C"`), `species`, `lim`
- `reaction_rates({"species": [...]})` — matches reactions consuming/producing the named species (primary PDE species are guaranteed; check generated `f_r_*` columns in CSV when plotting sub-species)
- `isotopes({"species": [...]})` (or dict `isotopes = {"species": [...]}`) — renders isotope delta profiles (in `mUr`) for species with companion isotopes (check generated CSV columns for speciation sub-species)
- `plot_panels = [[...], [...]]`
- Optional `z_scale` (`"lin"`/`"log"`), `z_lim`, `colormap`, `colormap_override`
- Optional reference overlay: `comparison_data = "data.csv"` and `species_mapping = {"mantis_col": ["csv_col", "src_unit", "display_unit"]}`

### Saving Outputs (`result` Methods)

- `df, fqfn = result.save_csv()` — writes concentrations, fluxes, reaction rates, diffusivities, `phi`, `w`, and `pH` (when active) to `<plot_name>.csv`.
- `result.save_state(filepath=None)` — writes full state arrays to `<plot_name>_state.npz` (usable for restarting via `state_data=...`). Species arrays (including updated dynamic equilibrium species when `mp` is passed) are stored as **flat top-level keys** matching species names (e.g., `np.load("run_model_state.npz")["SO4"]`). If the target file already exists, it is rotated to `<filename>-old`.
- `result.plot_summary(layout_file=None, outfile=None)` — renders the declarative layout to `<plot_name>.pdf` by default, or `.svg`/`.png` if specified in `outfile`.
- `display_length` in `model.configure(...)` (or `--display-length <length>`) sets the plotted column depth for both video frames and PDF summaries.

## 6. Video Generation

Requires `ffmpeg` to be installed and available on `PATH`.

Enable in `model.configure(...)` or via CLI flags (requires `model.parse_cli_args()`):

| Config Key | CLI Flag | Default | Description |
| :--- | :--- | :---: | :--- |
| `video` / `video_dt` | `--video <interval>` | `None` | Frame interval with units (e.g., `"10 yr"`, `"1 year"`, or `"none"` to disable). |
| `video_dpi` | `--video-dpi <int>` | `120` | Output resolution (DPI) for rendered video frames. |
| `video_workers` | `--video-workers <int>` | `None` | Background worker count for rendering frames. |
| `video_queue_size` | `--video-queue-size <int>` | `100` | Maximum buffered frames in the render queue. |
| `video_resume_threshold` | `--video-resume-threshold <int>` | `50` | Queue occupancy threshold at which producers resume. |
| `display_length` | `--display-length <length>` | full depth | Vertical column depth shown in video frames and PDF summaries. |

Example:
```bash
python run_model.py --video "10 year" --video-dpi 150
```
