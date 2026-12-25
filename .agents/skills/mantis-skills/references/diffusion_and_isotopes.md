# Diffusion Parameters & Isotope Setup in MANTIS

## 1. Molecular Diffusion (`species.py` & `mantis.diff_lib`)

MANTIS computes sediment molecular diffusivities in **m²/s**.

### Built-in Diffusion Functions

1. **Boudreau (1997, Table 4.6) linear temperature model (`diff_coeff`):**
   ```python
   "SO4": {
       "phase": "liquid",
       "include": True,
       "formula": "SO4^2-",
       "diff_coeff_function": "diff_coeff",
       "diffusion": {"m0": 4.88, "m1": 0.232},
   }
   ```
   Internally computes:
   `D_sed = (m0 + m1 * T) * 1e-10 * (μ(T, 0, 1 bar) / μ(T, S, P)) / (1 - ln(φ²))`
   in `m²/s`, automatically applying seawater viscosity and tortuosity scaling.

2. **Oxygen (`boudreau_o2`):**
   ```python
   "O2": {
       "phase": "liquid",
       "include": True,
       "formula": "O2",
       "diff_coeff_function": "boudreau_o2",
       "diffusion": None,
   }
   ```

3. **Inherit another species' diffusivity (string reference):**
   ```python
   "TA": {
       "phase": "liquid",
       "include": True,
       "formula": "HCO3-",
       "diffusion": "DIC",
   }
   ```

4. **Species-resolved differential diffusion in `speciation`:**
   For lumped acid-base pools, specify `"diffusion"` on each sub-species inside `speciation` (see `src/mantis/examples/Luff_and_Wallmann_2003/species.py`):
   ```python
   "sulfide_acid_base": {
       "type": "acid_base",
       "primary": "H2S_tot",
       "constants": {"pKa1": 6.851},
       "species": {
           "HS": {"phase": "liquid", "formula": "HS-", "fraction": "Ka1 / (Hplus + Ka1)", "include_in_TA": 1.0, "diffusion": {"m0": 10.4, "m1": 0.273}},
           "H2S": {"phase": "liquid", "formula": "H2S", "fraction": "Hplus / (Hplus + Ka1)", "diffusion": {"m0": 8.74, "m1": 0.417}},
       },
   }
   ```

### Translating Published Diffusion Constants into `(m0, m1)`

**Always add an inline comment with a citation** (author, year, table/equation, and any unit conversion) next to every diffusion constant in `species.py` (e.g., `# Boudreau (1997), Table 4.6`).

- If a paper gives `m0` and `m1` in **10⁻⁶ cm²/s** (Boudreau 1997 / Schulz 2000), use them directly in `{"m0": m0, "m1": m1}` (since `1e-6 cm²/s = 1e-10 m²/s`).
- If a paper gives a constant pure-water `D_0` in **cm²/yr**:
  ```python
  _CM2_YR_TO_M0 = 1.0e6 / (365.25 * 86400.0)
  "diffusion": {"m0": D0_cm2_yr * _CM2_YR_TO_M0, "m1": 0.0}
  ```
  (See `src/mantis/examples/dale_2008/species.py`.)
- If a paper gives a constant pure-water `D_0` in **cm²/s**, multiply by `1e6` for `m0` and set `m1 = 0.0`.
- **Avoid double-counting:** Check whether the published value is pure-water infinite-dilution `D_0` or already corrected for seawater viscosity / tortuosity (`1 - ln(φ²)` or `φ^(m-1)`). If it already includes tortuosity or uses a non-Boudreau formula, write a custom diffusion function instead.

### Writing a Custom Diffusion Function

Define a function directly in `species.py` and set `"diff_coeff_function": "<fn_name>"` (and `"diffusion": None`, or pass `m0`/`m1` in a dict). MANTIS checks `species.py` **first**, then `mantis.diff_lib`, and automatically injects only the parameters present in the function's signature:
- `T`, `T_profile`, or `temp` (°C)
- `phi` (porosity)
- `S` or `salinity` (PSU)
- `P` or `pressure` (bar)
- `m0`, `m1` (when `"diffusion"` is a dict containing them)

Return the sediment molecular diffusivity in **m²/s**:

```python
import numpy as np

def custom_diff_archie(T, phi):
    """Example custom diffusivity in m^2/s with Archie tortuosity."""
    d0 = (4.88 + 0.232 * T) * 1e-10  # pure water m^2/s
    phi_val = np.asarray(getattr(phi, "value", phi), dtype=float)
    return d0 * phi_val**2
```

---

## 2. Isotope Setup & Fractionation

MANTIS tracks stable isotopes using a **bulk + light-companion** convention (`heavy/light` standard ratio), with all delta values expressed in **mUr** (milli Urey).

### Step A: Reference Standards (`species.py`)

```python
isotope_standards: dict = {
    "d34S": {
        "element": "S",
        "standard": "VCDT",
        "ratio": 0.044162589,  # 34S / 32S
        "unit": "mUr",
    },
    "d13C": {
        "element": "C",
        "standard": "VPDB",
        "ratio": 0.0112372,  # 13C / 12C
        "unit": "mUr",
    },
    "d56Fe": {
        "element": "Fe",
        "standard": "IRMM-014",
        "ratio": 15.68376068,  # 56Fe / 54Fe
        "unit": "mUr",
    },
}
```

### Step B: Companion Species & Boundary Conditions (`species.py`)

Attach `"isotopes"` to every participating species (including speciation sub-species). Include the delta value (in `mUr`) inside `bc_top` for non-zero inflow/Dirichlet boundary species (zero-concentration or zero-flux product species such as `FeS`, `FeS2`, `SO`, or `H2S_tot` may omit it):

```python
"SO4": {
    "phase": "liquid",
    "include": True,
    "formula": "SO4^2-",
    "diff_coeff_function": "diff_coeff",
    "diffusion": {"m0": 4.88, "m1": 0.232},
    "isotopes": {"SO4_S32": "S"},
    "bc_top": {"Dirichlet": 28.235728, "d34S": 21},
    "prefill": True,
},
```

### Step C: Kinetic Isotope Fractionation (`reactions.py` + `kinetic_constants.py`)

#### Sign / Direction Convention for `alpha`

MANTIS uses:

`alpha = k_light / k_heavy = R_reactant / R_product`

and reports enrichment as `ε = (1 - alpha) * 1000` in `mUr`:
- `alpha > 1` depletes the product in the heavy isotope (e.g., `msr_alpha = 1.07` → `-70 mUr`).
- `alpha < 1` enriches the product in the heavy isotope (e.g., `0.995` → `+5 mUr`).
- `alpha = 1.0` applies no kinetic fractionation.

#### Syntax (Limiter Is Optional)

Add `"isotope_fractionation"` to a reaction dict. Each entry value may be:
- `["<alpha_name>", "<limiter_name>"]` — applies `alpha` attenuated by an explicit transition limiter `C / (C + K)` defined in `limiters` (recommended for low-concentration cutoffs).
- `["<alpha_name>"]` or `"<alpha_name>"` — applies `alpha` directly with no limiter attenuation.

```python
# In reactions.py
limiters = {
    "SO4_alpha": "1.0 / (c.SO4 + K_SO4_alpha)",
}
reactions = [
    {
        "reaction_name": "sulfate_reduction_fast",
        "reaction": "2 POC_fast + SO4^2- + 2 H+ -> 2 CO2 + H2S_tot + 2 H2O",
        "k_value_name": "POC_fast",
        "limiters": ["SO4"],
        "inhibitors": ["O2", "Fe3_diss_red"],
        "isotope_fractionation": {
            "SO4_S32 to H2S_tot_S32": ["msr_alpha", "SO4_alpha"]
        },
    },
]
```

Define both `"msr_alpha": 1.07` and `"K_SO4_alpha": "1e-3 umol/cm^3"` in `kinetic_constants.py`.

#### Multi-Reactant Reactions (e.g., `FeS + SO -> FeS2`)

When multiple reactants carry isotopes of the same element into a product, MANTIS handles each reactant pool independently:
- You may specify multiple entries in `"isotope_fractionation"` (one per reactant pool, e.g., `"FeS_S32 to FeS2_S32"` and `"SO_S32 to FeS2_S32"`).
- Any reactant pool **not** matched in `"isotope_fractionation"` is propagated stoichiometrically with `alpha = 1.0` (unfractionated, conserved).
- Omitting `"isotope_fractionation"` entirely propagates all isotope-bearing reactant pools unfractionated.

#### Disproportionation / Branching Multi-Product Mass Balance

When a single isotope-bearing reactant splits into multiple products (e.g., `4 SO + 4 H2O -> 3 H2S_tot + SO4^2- + 2 H+`), MANTIS uses `calculate_disproportionation_branch_coeffs(...)`:
- The reactant pool is consumed unfractionated at `coeff_base`.
- If `M - 1` product branches are listed in `"isotope_fractionation"`, the omitted branch receives the exact complement `coeff_base - sum(other_branch_coeffs)` for exact light-isotope mass conservation.
- If all `M` branches are listed, MANTIS checks `|sum(w_j / alpha_j) - 1| <= rtol` (default `5e-4`) and still computes the final branch by exact complement to eliminate numerical drift.

#### Reversible `<->` & Multi-Reactant + Multi-Product Caveats

- **Reversible `<->` reactions:**
  - **`reversible_saturation` (mineral precipitation/dissolution):** Does **not** read `"isotope_fractionation"`. It propagates the reactant isotope into the solid mineral (using equilibrium acid-base partitioning via `partition_equilibrium_isotope` when the reactant is a speciation sub-species such as `HS-`). For kinetic fractionation on mineral precipitation/dissolution, write a pair of irreversible `->` reactions.
  - **`reversible_equilibrium` (coupled finite-pool / heterogeneous equilibria):** **Does** read `"isotope_fractionation"` per direction and reactant pool, and performs bidirectional multi-pool/multi-atom isotope exchange on a unified porosity basis (see [configuration.md](./configuration.md)).
- **Multi-reactant + multi-product reactions** (e.g., `FeS + S_n + H+ -> FeS2 + HS-`): Disproportionation branch fractionation (`calculate_disproportionation_branch_coeffs`) is only activated for a **single** isotope-bearing reactant splitting into `>= 2` products (`not multi_pool and len(prod_shares) >= 2`). When multiple isotope-bearing reactants of the same element are present (`multi_pool = True`), each reactant pool is routed across product shares without branching fractionation.

### Step D: Equilibrium Isotope Fractionation (`species.py` `speciation`)

Add `"equilibrium_fractionation"` inside an `"acid_base"` or `"partition"` speciation block (applies to **1:1 partitioning of a single primary pool**, not to multi-atom sub-species formed from two distinct pools such as `S2^2-` from `HS- + SO` — use `"type": "reversible_equilibrium"` for those):

1. **Acid-base equilibrium** (`src/mantis/examples/velde_2016/with_isotopes/species.py`):
   ```python
   "equilibrium_fractionation": {
       "standard": "d34S",
       "alpha": {"H2S_S32_to_HS_S32": 0.99991542},
   },
   ```
2. **Dissolved/sorbed partitioning** (`src/mantis/examples/chromatographic_fractionation/species.py`):
   ```python
   "type": "partition",
   "primary": "Fe2_total",
   "fractions": {"dissolved": "0.5", "sorbed": "0.5"},
   "equilibrium_fractionation": {
       "standard": "d56Fe",
       "alpha": {"Fe2_sorbed_54_to_Fe2_liq_54": 0.998},
   },
   "species": {
       "Fe2_liq": {"phase": "liquid", "alias_of": "Fe2_total.dissolved", "isotopes": {"Fe2_liq_54": "Fe"}},
       "Fe2_sorbed": {"phase": "solid", "alias_of": "Fe2_total.sorbed", "isotopes": {"Fe2_sorbed_54": "Fe"}},
   },
   ```

### Step E: Configure & Check Mass-Weighted Delta (`run_model.py`)

In `model.configure(...)`:
- `isotopes=True`
- Optionally set `delta_threshold_liquid` and `delta_threshold_solid` (e.g., `1e-4`) to suppress noisy deltas near zero concentration.
- Verify bulk isotope conservation after the run with:
  ```python
  from mantis.diff_lib import get_total_delta
  d34 = get_total_delta(result.c, result.mp, species="SO4, H2S_tot, FeS", isotope_standart="S")
  # Note: `isotope_standart` (with trailing 't') is the exact library parameter spelling (sic).
  ```
