# Advanced usage


## Bioturbation and Bio-irrigation

Macrofaunal reworking of bulk sediment (bioturbation) and burrow flushing of porewater (bio-irrigation) are represented as distinct physical processes in MANTIS.

Physical bioturbation transports bulk sediment parcels non-selectively—moving both solid sediment grains and the surrounding interstitial porewater (Meysman et al., 2005, Section 5.2). Using an intraphase Fickian biodiffusion formulation in which porosity weights sit outside the concentration gradient (preserving steady-state compaction without artificial porosity fluxes), bioturbative diffusive fluxes apply to both solid species ($1 - \phi$) and, by default (`"solutes": True`), dissolved porewater species ($\phi$):

\begin{equation}
J_{\text{bio}, s} = -(1 - \phi)\, D_b(z)\, \frac{\partial C_s}{\partial z}, \qquad
J_{\text{bio}, d} = -\phi\, D_b(z)\, \frac{\partial C_d}{\partial z}
\end{equation}

where $J_{\text{bio}, s}$ and $J_{\text{bio}, d}$ denote the bioturbative diffusive fluxes ($\text{mol} \cdot \text{m}^{-2} \cdot \text{s}^{-1}$), $\phi$ denotes sediment porosity, $D_b(z)$ denotes the depth-dependent biodiffusion coefficient ($\text{m}^2 \cdot \text{s}^{-1}$), $C_s$ denotes solid concentration ($\text{mol} \cdot \text{m}^{-3}_{\text{solid}}$), and $C_d$ denotes porewater concentration ($\text{mol} \cdot \text{m}^{-3}_{\text{pw}}$). Users wishing to restrict biodiffusion exclusively to solid and sorbed phases (e.g., to match legacy solid-only benchmarks such as SedTrace) can opt out with `"solutes": False` inside the `bioturbation` dictionary.

MANTIS supports two depth-dependent profiles for the biodiffusion coefficient $D<sub>b</sub>(z)$. By default, MANTIS uses the sigmoidal profile (van de Velde & Meysman, 2016):

\begin{equation}
D_b(z) = \frac{D_{b,0}}{1 + \exp\!\left(\dfrac{z - x_L}{0.25\, x_{\text{bm}}}\right)}
\end{equation}

where $D_{b,0}$ denotes the biodiffusivity at the sediment&ndash;water interface (SWI), $z$ denotes sediment depth, $x_L$ denotes the depth of the bioturbated mixed layer, and $x_{\text{bm}}$ denotes the attenuation length scale governing the width of the transition zone. Optionally, one can select an exponential profile:

\begin{equation}
D_b(z) = D_{b,0} \exp\!\left(-\frac{z}{x_{\text{bm}}}\right)
\end{equation}

where $D_{b,0}$ denotes the biodiffusivity at the SWI and $x_{\text{bm}}$ denotes the exponential attenuation depth scale. Under the default interphase mixing (`"solutes": True`), biodiffusion acts on solid species, dissolved solutes, and both phases of mixed-phase species (while at the SWI, solid particles do not diffuse directly into overlying water and transport across any Diffusive Boundary Layer uses molecular diffusion $D_{\text{mol}}$ only). With `"solutes": False`, bioturbation applies solely to solid species and the adsorbed fraction $(1 - f_{\text{dis}})$ of mixed-phase species.

Bio-irrigation is parameterized as a nonlocal exchange process (Boudreau, 1984; Emerson et al., 1984) that flushes porewater at depth $z$ directly with overlying bottom water at concentration $C_{s,0}$:

\begin{equation}
I_s(z) = \phi(z)\, \alpha(z)\, \left(C_{s,0} - C_{\text{dis}, s}(z)\right)
\end{equation}

where $I_s(z)$ denotes the nonlocal bio-irrigation exchange rate ($\text{mol} \cdot \text{m}^{-3}_{\text{bulk}} \cdot \text{s}^{-1}$), $\phi(z)$ denotes sediment porosity, $\alpha(z)$ denotes the depth-dependent bio-irrigation coefficient ($\text{s}^{-1}$), $C_{s,0}$ denotes the overlying bottom-water concentration at the SWI, and $C_{\text{dis}, s}(z)$ denotes the local dissolved concentration (equal to $f_{\text{dis}, s} C_{\text{total}, s}$ for mixed-phase species). The irrigation exchange rate $\alpha(z)$ decreases exponentially with sediment depth (van de Velde & Meysman, 2016):

\begin{equation}
\alpha(z) = \alpha_0 \exp\!\left(-\frac{z}{x_{\text{irr}}}\right)
\end{equation}

where $\alpha_0$ denotes the bio-irrigation coefficient at the SWI and $x_{\text{irr}}$ denotes the characteristic irrigation attenuation depth. Bio-irrigation acts exclusively on dissolved solutes and the dissolved fraction of mixed-phase species, leaving solid particulate transport unaffected.


### Configuring Bioturbation and Bio-irrigation

Both processes are configured via dictionaries passed to `model.configure(...)` (bio-irrigation defaults to zero if omitted). To choose between the two bioturbation depth profiles, set the `"profile"` key in the `bioturbation` dictionary:

-   `"sigmoidal"` (default): Uses both `"depth"` ($x_L$) and `"attenuation"` (or `"decay"`, $x_{\text{bm}}$) to produce a well-mixed upper layer of roughly constant $D_{b,0}$ down to $x_L$ followed by a smooth transition over width $x<sub>\text{bm}</sub>$.
-   `"exponential"`: Decays monotonically from $D_{b,0}$ at the SWI with e-folding length scale `"attenuation"` (or `"decay"`; falls back to `"depth"` if omitted).
-   `"solutes"` (`bool`, default `True`): When `True`, applies biodiffusion $D_b(z)$ to porewater solutes in addition to solids and sorbed phases; set to `False` for solid-only biodiffusion.

For `bioirrigation`, MANTIS always uses the exponential profile above, parameterized by `"BI0"` ($\alpha_0$) and `"attenuation"` (or `"decay"` / `"depth"`, $x_{\text{irr}}$).

```jupyter-python
model.configure(
    temp=[10.0, 10.1],
    salinity=35.0,
    pressure=1.013,
    # Default sigmoidal bioturbation profile (mixed layer + smooth transition):
    bioturbation={
        "BT0": "4 cm^2/year",
        "depth": "6 cm",
        "attenuation": "2 cm",
        "profile": "sigmoidal",  # optional; "sigmoidal" is the default
        "solutes": True,         # optional; True is default (False for solid-only mixing)
    },
    # Or, for an exponential bioturbation profile:
    # bioturbation={
    #     "BT0": "4 cm^2/year",
    #     "attenuation": "3 cm",
    #     "profile": "exponential",
    # },
    # Exponential bio-irrigation profile:
    bioirrigation={
        "BI0": "182.6 /year",
        "attenuation": "3.5 cm",
    },
)
```


## Kinetic Isotope Effects

To model isotope effects the main model script must set `isotopes=True`, the species file must define isotope species, and the reaction file must define isotope effects (you also need to update the plot file). A full example is available in the `examples/velde_et_al_2016/with_isotopes/` directory. The below snippets outline the basic steps.

In the species file we have to add basic information about the isotope system we are using, a boundary condition for the isotope ratio, and we need to define that sulfate will have $\ce{^{32}S}$ as isotope of the element S

```jupyter-python
isotope_standards: dict = {
    "d34S": {
        "element": "S",
        "standard": "VCDT",
        "ratio": 0.044162589,  # 34S / 32S
        "unit": "mUr",
    },
}
"SO4": {
      # in addition to the previous entries above 
      "isotopes": {"SO4_S32": "S"},
      "bc_top": {"Dirichlet": 28.2, "d34S": 21},
  },
```

Reactions without kinetic isotope effects do not need to be modified. If a reaction involves a kinetic isotope effect we add the fractionation factor (and any fractionation threshold constant) to the `kinetic_constants` dictionary in `kinetic_constants.py`, define the limiter in the standard implicit form `1.0 / (C + K)` in `limiters`, and specify which isotope and species are involved in `isotope_fractionation`. MANTIS automatically converts limiters referenced in `isotope_fractionation` into their explicit dimensionless form ($C / (C + K)$). Please note the dictionary key must follow the `species_isotope to species_isotope` pattern. Otherwise the parser will fail.

```jupyter-python
# In kinetic_constants.py:
kinetic_constants = {
    # ...
    "msr_alpha": 1.07,
    "K_SO4_alpha": "1e-3 umol/cm^3",
}

# In reactions.py:
limiters = {
    # ...
    "SO4_alpha": "1.0 / (c.SO4 + K_SO4_alpha)",
}
{
        "reaction_name": "sulfate_reduction",
        "reaction": "2 POC_fast + SO4 -> H2S_tot",
        "k_value_name": "POC_fast",
        "limiters": ["SO4"],
        "inhibitors": ["O2", "Fe3_diss_red"],
        "isotope_fractionation": {
            "SO4_S32 to H2S_tot_S32": ["msr_alpha", "SO4_alpha"]
        },
    },
```

Since a species can have more than one isotope system (e.g., sulfate has sulfur and oxygen), we must explicitly state which isotopes participate in a reaction, and, in case they involve a kinetic isotope effect, include that as well. The below example is from `examples/velde_et_al_2016/with_isotopes_CaCO_dissolution`

```jupyter-python
{
        "reaction_name": "sulfate_reduction_slow",
        "reaction": "2 POC_slow + SO4 -> H2S_tot + 2 DIC + 2 TA",
        "k_value_name": "POC_slow",
        "limiters": ["SO4"],
        "inhibitors": ["O2", "Fe3_diss_red"],
        "isotope_species": {
            "SO4": "SO4_S32",
            "H2S_tot": "H2S_tot_S32",
            "POC_slow": "POC_slow_C12",
            "DIC": "DIC_C12",
        },
        "isotope_fractionation": {
            "SO4_S32 to H2S_tot_S32": ["msr_alpha", "SO4_alpha"]
        },
```


## Sorption & Speciation

Many reactive chemical species in marine sediments undergo rapid, reversible adsorption and desorption onto solid surfaces (such as particulate organic carbon, iron and manganese oxihydroxides, or clay minerals). Common examples include ferrous iron ($\text{Fe}^{2+}$), manganese ($\text{Mn}^{2+}$), and ammonium ($\text{NH}_4^+$).

Because sorption reactions typically reach local chemical equilibrium on timescales of seconds to minutes—far faster than the transport timescales of burial and diffusion (years to millennia)—tracking dissolved and adsorbed pools as separate, stiff differential equations is both computationally expensive and numerically unstable. Instead, MANTIS allows you to model these pools as a single **lumped species** (also referred to as a **mixed-phase species**).


### The Three Physical Phases in MANTIS

When declaring a species in `species.py`, the `phase` attribute controls its physical compartment:

-   `"phase": "liquid"`: Pure porewater solutes (e.g., $\text{SO}_4^{2-}, \text{O}_2, \text{HS}^-$). The species inventory is scaled by porosity ($\phi$), and transport occurs via molecular diffusion, porewater bioturbation (when `bioturbation["solutes"]` is `True`, the default), porewater advection, and bio-irrigation.
-   `"phase": "solid"`: Pure solid minerals or particulates (e.g., $\text{POC}, \text{FeS}_2, \text{FeOOH}$). The species inventory is scaled by the solid fraction ($1 - \phi$), and transport occurs solely by sediment accumulation (burial) and particle bioturbation.
-   `"phase": "mixed"`: Lumped pools containing both a dissolved porewater fraction and a surface-adsorbed solid fraction (e.g., $\text{Fe}^{2+}_{\text{total}}$).


### The `basis` Keyword: Porewater vs. Solid Volume Units

Because a lumped pool resides partially in the pore fluid and partially in the solid sediment, you must specify which physical volume its concentration represents. This is controlled by the `basis` keyword in `species.py`:

-   `"basis": "porewater"` (or `"liquid"`): The lumped concentration is expressed per unit volume of porewater ($\text{mol} \cdot \text{m}^{-3}_{\text{pw}}$, equivalent to $\text{mmol/L}$ or $\text{mM}$). This is the standard convention when comparing model results directly to porewater geochemical data or benchmarks like Du (2023). MANTIS automatically uses the porewater porosity ($\phi_{\text{eff}} = \phi$) in the time-derivative and transport terms: $$C_{\text{total}} = C_{\text{dis}} + \frac{1 - \phi}{\phi} C_{\text{sorb}}$$

-   `"basis": "solid"` (default if omitted): The lumped concentration is expressed per unit volume of dry solid sediment ($\text{mol} \cdot \text{m}^{-3}_{\text{solid}}$). This convention is typically used when the species is predominantly solid-bound (e.g., in Velde et al., 2016, where $>99\%$ of ferrous iron is sorbed). MANTIS uses the solid volume fraction ($\phi_{\text{eff}} = 1 - \phi$): $$C_{\text{total, solid}} = C_{\text{sorb}} + \frac{\phi}{1 - \phi} C_{\text{dis}}$$


### How MANTIS Handles Mixed-Phase Transport and Bioturbation

In a lumped pool, the dissolved fraction and the adsorbed fraction experience different physical transport regimes:

1.  The ****dissolved fraction**** ($f_{\text{dis}}$) moves through pore fluids via molecular diffusion ($D_{\text{mol}}$), porewater biodiffusion ($D_{\text{bio}}$ when `"solutes": True`, the default), and porewater advection.
2.  The ****adsorbed fraction**** ($1 - f_{\text{dis}}$) is bound to solid particles and is mixed upwards and downwards by macrofaunal bioturbation ($D_{\text{bio}}$) and buried at the sediment accumulation rate ($w_{\text{sed}}$).

MANTIS automatically constructs a unified effective transport stencil that partitions transport according to the instantaneous local dissolved fraction $f<sub>\text{dis}</sub>(z)$. Under default interphase bioturbation (`"solutes": True`):

$$D_{\text{eff}}(z) = f_{\text{dis}}(z) \cdot \left[D_{\text{mol}}(z) + D_{\text{bio}}(z)\right] + \left[1.0 - f_{\text{dis}}(z)\right] \cdot D_{\text{bio}}(z) = f_{\text{dis}}(z) \cdot D_{\text{mol}}(z) + D_{\text{bio}}(z)$$

When solid-only bioturbation is selected via `bioturbation={"solutes": False, ...}`:

$$D_{\text{eff}}(z) = f_{\text{dis}}(z) \cdot D_{\text{mol}}(z) + \left[1.0 - f_{\text{dis}}(z)\right] \cdot D_{\text{bio}}(z)$$

This dynamic partitioning has crucial physical consequences:

-   At the sediment&ndash;water interface ($z = 0$), sorbed solid fractions cannot diffuse across the SWI into overlying bottom water via $D_{\text{bio}}$ ($d_{\text{in},s} = 0$), and any Diffusive Boundary Layer (DBL) resistance uses free-water molecular diffusion $D_{\text{mol}} \cdot (1 - \ln \phi_0^2)$ only.
-   In the surface bioturbated zone ($D_{\text{bio}} > 0$), solid mixing transports sorbed iron upwards toward the sediment-water interface, where it can desorb and diffuse into the overlying water column.
-   Neglecting bioturbation on the adsorbed fraction would artificially trap sorbed species in the sediment, leading to systematic over-prediction of authigenic mineral precipitation (e.g., $\text{FeS}$ burial).
-   When $f_{\text{dis}} \to 1$ (no sorption), the mixed-phase stencil seamlessly reduces to the pure liquid stencil ($D_{\text{eff}} = D_{\text{mol}} + D_{\text{bio}}$ by default, or $D_{\text{mol}}$ with `"solutes": False`). When $f_{\text{dis}} \to 0$ (completely sorbed), $D_{\text{eff}}$ reduces to solid particle biodiffusion.


### Declaring Lumped Species in `species.py`

The mantis solver handles fast sorption/desorption reactions natively (see, e.g., `examples/~velde_et_al_2016/fe2_explicit`, bit sometimes it can advantageous to declare a lumped species rather than explicitly modeling the instantaneous sorption/desorption reactions. Here is an example of defining a lumped ferrous iron pool ($\text{Fe}^{2+}_{\text{total}}$) on a porewater basis, along with its diagnostic dissolved and sorbed sub-species:

```jupyter-python
species = {
    # -------------------------------------------------------------------------
    # 1. Primary Lumped Transport Variable (Porewater Basis)
    # -------------------------------------------------------------------------
    "Fe2_total": {
        "phase": "mixed",
        "basis": "porewater",                   # Tracked in mol/m^3 porewater (mM)
        "include": True,                        # Primary PDE state variable
        "formula": "Fe2",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 3.31, "m1": 0.150}, # Molecular diffusion of dissolved Fe2+
        "bc_top": {"Dirichlet": "5.46e-5 mmol/l"},
        "prefill": True,
    },

    # -------------------------------------------------------------------------
    # 2. Diagnostic Equilibrium Sub-Species (Non-Transported)
    # -------------------------------------------------------------------------
    # Free dissolved Fe2+ that drives mineral precipitation (e.g., FeS precipitation)
    "Fe2_liq": {
        "phase": "liquid",
        "include": False,                       # Derived algebraically; not a primary PDE
        "formula": "Fe2",
        "alias_of": "Fe2_total.dissolved",
    },

    # Surface-adsorbed iron bound to solid particles
    "Fe2_ads": {
        "phase": "solid",
        "include": False,
        "formula": "Fe2",
        "alias_of": "Fe2_total.sorbed",
    },
}

# -----------------------------------------------------------------------------
# Speciation and Phase Partitioning Block
# -----------------------------------------------------------------------------
speciation = {
    "iron_sorption": {
        "type": "partition",
        "primary": "Fe2_total",
        "fractions": {
            # Fraction dissolved in porewater vs. adsorbed to solid POC:
            # f_dis = 1 / (1 + K_ads * [POC] * (1 - phi) / phi)
            "dissolved": "fe2_dis_frac",
            "sorbed": "1.0 - fe2_dis_frac",
        },
        "species": {
            "Fe2_liq": {"phase": "liquid", "fraction": "fe2_dis_frac"},
            "Fe2_ads": {"phase": "solid", "fraction": "1.0 - fe2_dis_frac"},
        },
    },
}
```

In reaction equations (in `reactions.py`), you can use the diagnostic species (e.g., `Fe2_liq + HS -> FeS`) so that precipitation rates respond specifically to the active free dissolved solute concentration, while MANTIS conserves mass across the total lumped pool. The model code in `examples/velde_et_al_2016/no_isotopes/` contains an example of how to use this in a model.


## Speciation and Equilibrium Isotope Effects

Some species, e.g., H<sub>2</sub>S exist in different forms depending on pH (\ce{H<sub>2</sub>S <-> HS- + H+}), which may also include an equilibrium isotope effect. The below example shows the pH dependent speciation of H<sub>2</sub>S and the associated fractionation. The full code is in the species file in `examples/velde_et_al_2016/with_isotopes/` . Note that in this model, H<sub>2</sub>S is called `H2S_tot`

```jupyter-python
speciation = {
    "sulfide_acid_base": {
        "type": "acid_base",
        "primary": "H2S_tot",
        "constants": {"pKa1": 7.0},
        "equilibrium_fractionation": {
            "standard": "d34S",
            "alpha": {"H2S_S32_to_HS_S32": 0.99991542},
        },
        "species": {
            "HS": {
                "phase": "liquid",
                "fraction": "Ka1 / (Hplus + Ka1)",
                "include_in_TA": 1.0,
                "isotopes": {"HS_S32": "S"},
            },
            "H2S": {
                "phase": "liquid",
                "fraction": "Hplus / (Hplus + Ka1)",
                "isotopes": {"H2S_S32": "S"},
            },
        },
    },
```

The example in `examples/chromatographic_fractionation` shows how to set up equilibrium fractionation effects between a sorbed and liquid phase like $\ce{Fe2+}$


## Dynamic pH and Carbonate Chemistry

Mantis computes pH as a function of DIC and TA as master variables, rather than solving the transport equations for \ce{H+}. As such, the reaction file needs to specify how each reaction affects DIC and TA. For dissimilatory iron reduction, we can write e.g.,

```jupyter-python
{
       "reaction_name": "iron_reduction_poc",
       "reaction": "POC + 4 FeOOH -> DIC + 4 Fe2_total + 8 TA",
       "k_value_name": "k_POC",
       "ref_species": "POC",
       "limiters": ["FeOOH"],
   },
```

Further, we need to supply species definitions for TA, DIC, \ce{H+} as well as $\ce{Ca^2+}$ - see the species files in `mantis/examples/SimpleFe/`. Next we must define the carbonate speciation, and associated parameters

```jupyter-python
# -------------------------------------------------------------------------
   # Marine Carbonate System Speciation (DIC + TA -> CO3, HCO3, Hplus, pH)
   # -------------------------------------------------------------------------
   "carbonate_system": {
       "type": "carbonate_system",
       "primary": {"dic": "DIC", "ta": "TA"},
       "species": ["Hplus", "CO3", "HCO3"],
       "pressure": 50.0,       # 500 m water depth (~50 bar hydrostatic pressure)
       "salinity": 35.0,       # 35 PSU bottom water salinity
       "adjust_omega": False,  # Retain exact boundary values without forcing calcite equilibrium
       "ph_scale": "free",
       "controls": ["DIC", "pH"],
   },
```

Note that any weak-acid species that contributes to total alkalinity (e.g., \ce{HS-} or \ce{B(OH)4-}) must declare its stoichiometric effect by setting `"include_in_TA": 1.0` (or the appropriate valence/sign for polyprotic species). MANTIS solves the generalized multi-acid alkalinity equilibrium iteratively across all declared `include_in_TA` contributors. Note also that water self-ionization (\ce{H+} and \ce{OH-} via $K_w$) is currently omitted from the `TA` definition and speciation solver—this approximation is accurate across typical marine porewaters ($\text{pH} \approx 6\text{--}9$), though it can become relevant under strongly acidic ($\text{pH} < 5.5$) or strongly alkaline ($\text{pH} > 9.5$) conditions.


### Species-Resolved Diffusive Fluxes

Although MANTIS transports conserved totals (`DIC`, `TA`, `H2S_tot`, `TBOH4`) rather than separate PDEs for every individual aqueous species, by default (`species_resolved_diffusion=True` in `model.configure()`) it evaluates the diffusive flux of every speciated component as the stoichiometric sum of its individual equilibrium sub-species fluxes: $$ J_{\text{diff}, X} = -\phi \sum_j \alpha_{X, j}\,(D_j + D_b)\,\frac{\partial C_j}{\partial z} $$ This prevents fast-diffusing weak-acid ions such as \ce{HS-} or \ce{CO2} from artificially stranding alkalinity or carbon inside lumped `TA` / `DIC` pools at $D<sub>\ce{HCO3-}</sub>$. For the carbonate system, MANTIS automatically assigns Boudreau (1997) molecular diffusivities to `CO2`, `HCO3`, and `CO3` unless explicitly overridden in `species.py`. For any `acid_base` system (sulfide, borate, phosphate, etc.), you can attach an optional `"diffusion"` recipe directly inside each sub-species definition (alongside `"include_in_TA"` where applicable):

```jupyter-python
"sulfide_acid_base": {
    "type": "acid_base",
    "primary": "H2S_tot",
    "constants": {"pKa1": 6.851},
    "species": {
        "HS": {
            "phase": "liquid",
            "fraction": "Ka1 / (Hplus + Ka1)",
            "include_in_TA": 1.0,
            "diffusion": {"m0": 10.4, "m1": 0.273},
        },
        "H2S": {
            "phase": "liquid",
            "fraction": "Hplus / (Hplus + Ka1)",
            "diffusion": {"m0": 8.74, "m1": 0.417},
        },
    },
},
"borate_acid_base": {
    "type": "acid_base",
    "primary": "TBOH4",
    "constants": {"pKB": 8.8160},
    "species": {
        "BOH4": {
            "phase": "liquid",
            "fraction": "KB / (Hplus + KB)",
            "include_in_TA": 1.0,
            "diffusion": {"m0": 5.04, "m1": 0.205},
        },
        "BOH3": {
            "phase": "liquid",
            "fraction": "Hplus / (Hplus + KB)",
            "diffusion": {"m0": 5.60, "m1": 0.228},
        },
    },
},
```

You can opt out and revert to legacy single-diffusivity lumped transport by passing `species_resolved_diffusion=False` to `model.configure()`. The Du 2023 `SimpleFe` model (`examples/SimpleFe/`) and `examples/Luff_and_Wallmann_2003/` show multi-acid `TA` coupling and iron speciation in practice.


## Adding CaCO<sub>3</sub> dissolution

In diagenetic models, authigenic calcium carbonate (\ce{CaCO3}, such as calcite or aragonite) undergoes reversible precipitation and dissolution depending on the porewater saturation state: $$ \Omega = \frac{[\ce{Ca^2+}][\ce{CO3^2-}]}{K'_{sp}} $$


### Why not a single reversible reaction arrow?

For simple minerals like iron monosulfide (\ce{FeS}), Mantis supports the compact reversible syntax:

```python
{
    "reaction_name": "FeS_precipitation_dissolution",
    "reaction": "Fe2_liq + HS -> FeS",
    "k_value_name": {
        "precipitation": "FeS_isp",
        "dissolution": "FeS_isd",
        "equilibrium": "FeS_sp",
    },
}
```

In that formulation, both reactants (\ce{Fe^2+} and \ce{HS-}) are direct linear fractions of single transport variables (\ce{Fe2_total} and \ce{H2S_tot}), and their product $[\ce{Fe^2+}][\ce{HS-}]$ directly forms the saturation state.

For \ce{CaCO3}, however:

1.  **Nonlinear speciation**: \ce{CO3^2-} is not a linear fraction of a single variable, but a nonlinear thermodynamic function of two master variables: \ce{DIC} and \ce{TA}.
2.  **Asymmetric kinetic rate laws**: Precipitation is typically independent of the mineral mass ($R_{precip} = k_{precip} \cdot \max(\Omega - 1, 0)$, i.e., zero-order in \ce{CaCO3}), whereas dissolution depends directly on the reactive surface area/abundance of the solid mineral phase ($R_{diss} = k_{diss} \cdot [\ce{CaCO3}] \cdot \max(1 - \Omega, 0)$, i.e., first-order in \ce{CaCO3}).
3.  **Mass-balance coupling**: Writing the reaction in terms of transport state variables requires coupling to \ce{Ca^2+}, \ce{DIC}, and $2 \times \ce{TA}$.


### How to implement CaCO<sub>3</sub> precipitation and dissolution

To correctly model both processes, define saturation limiters in the `limiters` dictionary, and separate the forward precipitation and dissolution reactions in `reactions.py`:

```jupyter-python
limiters = {
    # Precipitation occurs when Omega > 1 (zero-order in solid)
    "calcite_precip_limiter": "np.maximum((c.Ca2 * c.CO3) / (mp.Ksp_calcite + 1e-30) - 1.0, 0.0)",

    # Dissolution occurs when Omega < 1 (first-order in solid Calcite)
    "calcite_diss_limiter": "np.maximum(1.0 - (c.Ca2 * c.CO3) / (mp.Ksp_calcite + 1e-30), 0.0)",
}

reactions = [
    # Precipitation: Ca2+ + CO3^2- -> CaCO3
    # Net in transport variables: Ca2 + DIC + 2 TA -> Calcite
    {
        "reaction_name": "calcite_precipitation",
        "reaction": "Ca2 + DIC + 2 TA -> Calcite",
        "k_value_name": "k_calcite_precip",
        "limiters": ["calcite_precip_limiter"],
        "reaction_order": 0,  # Purely k * limiter(Omega - 1)
    },

    # Dissolution: CaCO3 -> Ca2+ + CO3^2-
    # Net in transport variables: Calcite -> Ca2 + DIC + 2 TA
    {
        "reaction_name": "calcite_dissolution",
        "reaction": "Calcite -> Ca2 + DIC + 2 TA",
        "k_value_name": "k_calcite_diss",
        "limiters": ["calcite_diss_limiter"],
        "reaction_order": 1,  # First-order in Calcite: k * [Calcite] * limiter(1 - Omega)
    },
]
```

This ensures that:

-   $\Omega$ evaluates using the exact thermodynamic speciation \ce{c.CO3} from the carbonate solver.
-   The Jacobian and Newton solver correctly couple \ce{Ca^2+}, \ce{DIC}, and \ce{TA} without nonphysical cross-multiplication of reactant concentrations.
-   Zero-order precipitation and first-order mineral dissolution remain numerically stable and physically accurate across both undersaturated and supersaturated regimes.

A working example of a model with carbonate dissolution/precipitation reactions is in the examples folder (`examples/Luff_and_Wallmann_2003`).
