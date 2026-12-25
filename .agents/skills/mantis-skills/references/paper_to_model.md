# Translating a Scientific Paper into a MANTIS Model

Use this guide when building a MANTIS model directly from a journal article,
table, or published code (e.g., SedTrace, HCh, STEADYSED, CANDI).

## 1. Paper Extraction Checklist

Extract these items from the text, tables, and supplement *before* writing files:

1. **Physical setting & domain:** Water depth / pressure (bar), salinity (PSU), temperature (°C), total column depth `z_max`, diffusive boundary layer (DBL) thickness `δ` if any.
2. **Porosity & burial:** `φ_top`, `φ_bottom`, decay length `z_decay` (or attenuation `attpor = 1 / z_decay`, or `half_depth = z_decay * ln(2)`), and whether the published burial velocity is at the surface (`w_0`) or deep/compacted (`w_∞`).
   - Solid mass conservation: `w_s(z) = w_0 * (1 - φ_top) / (1 - φ(z))`
   - Convert `w_∞` to MANTIS surface `w_0`: `w_0 = w_∞ * (1 - φ_bottom) / (1 - φ_top)`.
3. **Mixing:** Bioturbation `D_b0` and attenuation depth (and whether applied to solutes as well as solids); bioirrigation `α_0` (`BI0`) and attenuation depth (`depth = 1 / k_irr`).
4. **Species & phases:** Solid (`mol/m^3_solid`), dissolved porewater (`mol/m^3_pw`), or mixed/sorbed (`phase="mixed"`, `basis="porewater"`). Identify fast equilibria (carbonate, sulfide, complexation/adsorption) vs. transported primary pools.
5. **Boundary conditions:** Top BC type (`Dirichlet`, `Robin` flux, `Neumann`, optional `dbl`) and bottom BC (defaults to zero-gradient `Neumann`).
6. **Reaction network & stoichiometry:** Exact stoichiometric equations, reference species (`ref_species`), rate law type (kinetic, Monod + inhibition, reversible saturation, or Jin-Bethke bioenergetic), and kinetic/thermodynamic constants.
7. **Target data:** Published steady-state profiles, rates, integrated fluxes, or CSV outputs for validation (`comparison_data` + `species_mapping`).

## 2. Unit & Phase Basis Conversions

MANTIS uses **SI base units** internally: `m`, `s`, `mol`, and `mol/m^3` (concentration per **phase** volume: `mol/m^3_solid` for solids, `mol/m^3_pw` for solutes).

### Concentration & Flux Table

| Published Unit | MANTIS SI Equivalent | Conversion Factor |
| :--- | :--- | :--- |
| `1 mol/L` (`1 M`) | `1000 mol/m^3` | `× 1000` |
| `1 mmol/L` (`1 mM`) | `1 mol/m^3` | `× 1` |
| `1 μmol/L` (`1 μM`) | `1e-3 mol/m^3` | `× 1e-3` |
| `1 mmol/cm^3` (SedTrace) | `1000 mol/m^3` | `× 1000` |
| `1 μmol/cm^3` | `1 mol/m^3` | `× 1` |
| `1 mmol/(cm^2 * yr)` | `10 mol/(m^2 * yr)` | `× 10` |
| `1 (mmol/cm^3)^-1 yr^-1` | `0.001 m^3/(mol * yr)` | `× 1e-3` |
| `1 mol/(L_pw * yr)` | `1000 mol/(m^3 * yr)` | `× 1000` |
| `1 yr` | `365.25 * 86400 s` | `3.15576e7 s` |

Prefer Pint unit strings in `kinetic_constants.py` and `bc_top` (e.g., `"0.31 mmol/(cm^2 * yr)"`, `"0.01 1/year"`) so MANTIS performs the dimensional conversion automatically.

### Solid ↔ Liquid & Dry Weight (`wt%`) Conversions

- **Solid-to-porewater ratio:** `dstopw = (1 - φ) / φ`.
  - Bulk sediment volume → porewater volume: multiply by `1 / φ`.
  - Bulk sediment volume → solid volume: multiply by `1 / (1 - φ)`.
  - Solid concentration (`mol/m^3_solid`) → porewater basis (`mol/m^3_pw`): multiply by `dstopw`.
- **Dry weight percent (`wt%`) ↔ `mol/m^3_solid`:**
  - Given dry solid density `ρ_s` (e.g., `2.6 g/cm^3`) and molar mass `MW` (`g/mol`, e.g., `55.845` for Fe):
    - `C_solid [mol/m^3_solid] = wt% * 10 * ρ_s * 1000 / MW`
    - `wt% = C_solid [mol/m^3_solid] * MW / (10 * ρ_s * 1000)`
    - Note: From `mmol/cm^3_solid`: `wt% = C_solid [mmol/cm^3] * MW / (10 * ρ_s)`.
- **Mixed-phase (sorbed + dissolved) pools:**
  - When a paper specifies dissolved surface concentration `C_dis0` and linear sorption constant `K_ads` onto a solid (e.g., `POC`), convert the total lumped SWI Dirichlet BC:
    `C_tot0 = C_dis0 * (1 + K_ads * C_solid0 * dstopw_0)`.
  - In `speciation`, use `dstopw` directly in the `"fraction"` expression (MANTIS exposes `dstopw`, `phi`, `pH`, and live species fields). See `src/mantis/examples/SimpleFe/species.py`.

## 3. Interpreting & Normalizing Reaction Rates

Always verify **what species and volume basis** a published rate constant refers to:

1. **First-order decay (`k`, units `1/yr` or `1/s`):**
   - Rate is `k * C_ref`. Make sure `"ref_species"` in `reactions.py` matches the reactant to which `k` is normalized (e.g., `POC` vs. `SO4`).
2. **Bimolecular / second-order (`k`, units `m^3/(mol * yr)` or `L/(mol * s)`):**
   - Convert volume/mole units carefully (e.g., `4000 (mmol/cm^3)^-1 yr^-1` → `4.0 m^3/(mol * yr)`).
   - **MANTIS phase scaling (`has_solid`):** Inside `add_coupled_reaction(...)`, MANTIS checks `has_solid = any(phase in ("solid", "mixed") for reactant in reaction)` and multiplies the reaction rate by `fac = (1 - phi) if has_solid else phi`.
     - **Liquid–liquid** reactions scale by `phi`.
     - **Solid–solute** and **solid–solid** reactions both scale by `(1 - phi)` (not `(1 - phi)^2`).
     - If a paper expresses a solid–solute or solid–solid rate per porewater volume (`phi * R`), multiply `k` by `phi / (1 - phi)` to convert to MANTIS's solid-volume basis.
   - **Default `ref_species` when omitted:** If `"ref_species"` is not explicitly set in `reactions.py`, MANTIS selects the first kinetic reactant whose name (or parent name) appears as a substring of `k_value_name`; if none matches, it falls back to `master_parent`. The applied stoichiometric scaling factor is `master_stoich / stoich_ref`. Always set `"ref_species"` explicitly whenever stoichiometry is not 1:1.
3. **Maximum uptake rate (`v_max`, units `mol/(m^3 * yr)` or `mol/(L * yr)`):**
   - Common in Monod and Jin-Bethke models. Check the **stoichiometric basis**! For example, in `dale_2008`, Table 3 reports `vmax_ferm` on a 1-C (`CH2O`) basis; dividing by 6 converts it to `mol C6H12O6 / (m^3 * yr)` to match the written reaction.
4. **Reversible precipitation / dissolution (`Omega = IAP / Ksp`):**
   - Verify whether `Ksp` is written for precipitation or dissolution and its unit/scale (e.g., `10^(-3.2) (mmol/cm^3)^-1` → `1000 * 10^(-3.2) = 0.630957 mol/m^3`).
   - Pass `"k_value_name": {"precipitation": ..., "dissolution": ..., "equilibrium": ...}` in `reactions.py`.
   - For precipitation-only literature models, set dissolution constant near zero (e.g., `"1e-6 1/year"`) to avoid a hard discontinuity at `Ω = 1` (see `SimpleFe/kinetic_constants.py`).
5. **Reversible thermodynamic equilibria (`pK_x`, e.g., polysulfides `HS- + S^0 <-> S2^2- + H+`):**
   - Map directly to `"type": "reversible_equilibrium"` with `"k_value_name": {"rate": ..., "pK_eq": ...}` (or `"K_eq"` in SI / Pint units) — **do not** approximate with a manual pair of irreversible `->` reactions.
   - MANTIS automatically enforces a unified porosity basis (`phi` on both directions, eliminating `dstopw` offsets), unit solid activity with smooth depletion shutoff (`"solid_activity": "unit"`, `"solid_half_sat"`), eigenvalue-bounded splitting (`k_f + k_b = k_eq`), an analytical Jacobian (including carbonate `TA`/`DIC`), and bidirectional multi-atom isotope exchange.
   - Set `"rate"` roughly 10–100× faster than competing sinks (e.g., pyritization, diffusion, burial).
   - If the paper instead publishes explicit forward/reverse kinetic rate constants, use Mode B: `"k_value_name": {"forward": ..., "backward": ...}`.
6. **Temperature scaling:**
   - If the paper reports `k` at `T_ref` different from simulation `T`, apply its stated scaling (e.g., `Q10`: `k(T) = k_ref * Q10 ** ((T - T_ref) / 10.0)`) in `kinetic_constants.py`.
7. **Check for literature typos & conventions:**
   - Verify reaction balance (atoms, charge, alkalinity/H⁺).
   - Watch for flipped `pKsp` signs, missing `ρ_s` factors, or `w_0` vs `w_∞`.

## 4. Choosing the Kinetic Approach

| Process / Paper Formulation | MANTIS Approach | Reference Example |
| :--- | :--- | :--- |
| Primary organic matter decay & secondary redox (classic Berner/Boudreau) | Mass-action + Monod `"limiters"` + `"inhibitors"` | `start_here/`, `SimpleFe/`, `velde_2016/` |
| Mineral precipitation & dissolution (e.g., FeS, CaCO₃) | Reversible `<->` `reversible_saturation` with `k_value_name` dict (`precipitation`, `dissolution`, `equilibrium`) | `SimpleFe/`, `Luff_and_Wallmann_2003/` |
| Coupled finite-pool / heterogeneous `pK_x` equilibria (e.g., `HS- + S^0 <-> S2^2- + H+`) | Reversible `<->` `reversible_equilibrium` with `{"rate", "pK_eq" \| "K_eq"}` (or `{"forward", "backward"}`), default `"solid_activity": "unit"` | `docs/Tutorial_2.org` |
| Coupled porewater pH, alkalinity & ion complexation | `speciation` blocks (`carbonate_system`, `acid_base`, `complexation`) | `SimpleFe/`, `Luff_and_Wallmann_2003/` |
| Thermodynamic / energy-limited microbial pathways (**Jin-Bethke** kinetics: `R = v_max * F_K * F_T`) | Add `"bioenergetics": {"chi": ..., "dG_min": ...}` per reaction + `thermodynamics_file` + `activity_model` | `dale_2008/` |
| Kinetic / equilibrium stable isotope fractionation | `isotope_standards` + `"isotopes"` in `species.py` + `"isotope_fractionation"` in `reactions.py` | `velde_2016/with_isotopes/` |

### Jin-Bethke Bioenergetic Setup (`dale_2008`)

In MANTIS, Jin-Bethke kinetics multiply the forward kinetic rate `v_max * F_K` by the thermodynamic potential factor `F_T = 1 - exp((ΔG_r + ΔG_min) / (χ * R * T))` (clamped to `0` when net `ΔG_net >= 0`):

1. **In `reactions.py`:** Add `"bioenergetics"` to each microbial reaction dict:
   ```python
   {
       "reaction_name": "R4_hySR",
       "reaction": "1/2 H2 + 1/8 SO4^2- + 1/8 H+ -> 1/8 HS + 1/2 H2O",
       "k_value_name": "vmax_hySR",
       "limiters": ["H2_hySR", "SO4"],
       "bioenergetics": {"chi": 1.0, "dG_min": 3.0},  # dG_min in kJ/mol-reaction
   }
   ```
   Normalize stoichiometry consistently with the paper's `dG_min` and `chi` (e.g., per electron-equivalent or per mole of substrate).
2. **In `thermo_custom.py` (optional):** Extend `mantis.data.amend_shock_2001.THERMODYNAMIC_SPECIES` with any custom species (e.g., `Glucose(aq)` representing `LMW_DOC`) or activity/ion-pairing offsets:
   ```python
   from mantis.data.amend_shock_2001 import THERMODYNAMIC_SPECIES as _AS2001
   THERMODYNAMIC_SPECIES = {
       "Glucose(aq)": {
           "formula": "C6H12O6",
           "phase": "liquid",
           "dGf0_kJ_mol": -926.6,
           "V0_cm3_mol": 112.0,
           "aliases": ("LMW_DOC", "C6H12O6"),
       },
   }
   ```
3. **In `run_model.py`:** Pass `thermodynamics_file`, `activity_model` (`"ideal"`, `"davies"`, or `"b_dot"`), and `pH` (or carbonate system):
   ```python
   model.configure(
       temp=4.35,
       salinity=34.5,
       pressure=40.0,
       pH=7.38,
       activity_model="b_dot",
       thermodynamics_file=HERE / "thermo_dale.py",
       ...
   )
   ```

## 5. Choosing the Grid Setup (`grid_setup`)

MANTIS builds a non-uniform 1-D finite-volume mesh via `make_grid_from_sections`:

```python
grid_setup=[
    [start, stop, initial_dz, final_dz],
    ...
]
```

Each section uses a geometric progression (and smooths transitions between adjacent sections automatically).

### Practical Rules of Thumb

1. **Resolve the sharpest reaction zone and SWI / DBL:**
   - Thin oxic/redox zones or DBLs (mm scale): start at `50 um`–`200 um` near `z = 0`, grading to `1 mm`–`2 mm` over the top `2–5 cm`.
   - Deeper SMTZ / anoxic columns (decimeters to meters): start at `2 mm`–`5 mm` at the top, grading to `1–4 cm` at depth.
   - Example (`SimpleFe`, 50 cm column with 0.5 mm DBL):
     `[["0 cm", "5 cm", "50 um", "2 mm"], ["5 cm", "50 cm", "2 mm", "2.4 cm"]]`
   - Example (`dale_2008`, 2 m column with SMTZ):
     `[[0.0, 0.5, 0.005, 0.01], [0.5, 2.0, 0.01, 0.04]]`
   - Example (uniform starter grid):
     `[["0 cm", "100 cm", "2 mm", "2 mm"]]`
2. **Choose `z_max` so the bottom BC is valid:**
   - If the bottom BC is zero-gradient `Neumann`, `z_max` must be deep enough that reactive gradients have flattened out (or match the paper's stated domain depth).
3. **Balance accuracy vs. speed:**
   - Block-tridiagonal banded LU scales linearly in grid cell count `N`; keeping `N` under ~1500 cells keeps solves in seconds.
4. **Verify grid independence:**
   - If a steep front (e.g., FeS precipitation peak or AOM/SMTZ) looks noisy or shifts visibly, refine `initial_dz` / `final_dz` in that section by 2× and confirm the profile and integrated fluxes stabilize.

## 6. Validating Against Published Results

1. Run `generate-equation-system -s ... -r ... -k ... --validate-only -v` to catch missing species or constants before running the solver.
2. Inspect `logs/03_reactions.csv`, `logs/04_kinetic_rate_laws.csv`, `logs/06_kinetic_constants.csv`, and `logs/07_elemental_mass_balance.csv` after a run to verify MANTIS interpreted every rate law, unit, and stoichiometry as intended.
3. If the paper provides tabular data or digitized curves, save them as a CSV and configure `comparison_data` + `species_mapping` in `plot_layout.py` to visually overlay MANTIS output against the publication.

## 7. Literature Lookup Protocol (Missing Constants)

When the user asks you to look up missing constants (kinetic rates, half-saturation
constants, equilibrium `K`/`pK`, isotope fractionation factors `α`, or diffusion
parameters) in the scientific literature:

1. Search peer-reviewed literature (and note if a value comes from a review table,
   e.g., Boudreau 1997, Schulz 2000, Millero 1995, Rickard 2006).
2. Present a summary table to the user **before** or alongside editing model files,
   listing for each parameter:
   - Parameter name & value in published units
   - Converted value in MANTIS SI units (showing any `Q10`, porosity, or stoichiometric scaling)
   - Full citation (authors, year, journal, table/equation)
   - **DOI** (e.g., `https://doi.org/...`)
3. Record the citation, **DOI**, and unit conversion as an inline comment next to
   every constant in `species.py` and `kinetic_constants.py`.
4. If no defensible literature value can be found, mark the constant explicitly as
   `# PLACEHOLDER — needs literature/tuning` rather than presenting an estimate as cited.
