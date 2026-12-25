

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


## Kinetic Isotope Effects

To model isotope effects the main model script must set `isotopes=True`, the species file must define isotope species, and the reaction file must define isotope effects (you also need to update the plot file). A full example is available in the `examples/velde_2016/with_isotopes/` directory. The below snippets outline the basic steps. 

In the species file we have to add basic information about the isotope system we are using, a boundary condition for the isotope ratio, and we need to define that sulfate will have $\ce{^{32}S}$ as isotope of the element S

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

Reactions without kinetic isotope effects do not need to be modified. If a reaction involves a kinetic isotope effect we add the fractionation factor (and any fractionation threshold constant) to the `kinetic_constants` dictionary in `kinetic_constants.py`, define the limiter in the standard implicit form `1.0 / (C + K)` in `limiters`, and specify which isotope and species are involved in `isotope_fractionation`. MANTIS automatically converts limiters referenced in `isotope_fractionation` into their explicit dimensionless form ($C / (C + K)$). Please note the dictionary key must follow the `species_isotope to species_isotope` pattern. Otherwise the parser will fail.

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
            "reaction": "2 POC_fast + SO4^2- + 2 H+ -> 2 CO2 + H2S_tot + 2 H2O",
            "k_value_name": "POC_fast",
            "limiters": ["SO4"],
            "inhibitors": ["O2", "Fe3_diss_red"],
            "isotope_fractionation": {
                "SO4_S32 to H2S_tot_S32": ["msr_alpha", "SO4_alpha"]
            },
        },

Since a species can have more than one isotope system (e.g., sulfate has sulfur and oxygen), we must explicitly state which isotopes participate in a reaction, and, in case they involve a kinetic isotope effect, include that as well. MANTIS automatically maps balanced carbonate products (`CO2`, `HCO3-`, `CO3^2-`) to `DIC` and derives their carbon isotope coupling (`"DIC": "DIC_C12"`). The below example is from `examples/velde_2016/with_isotopes_CaCO_dissolution`

    {
            "reaction_name": "sulfate_reduction_slow",
            "reaction": "2 POC_slow + SO4^2- -> 2 HCO3- + HS- + H+",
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


### Multi-Atom Species and Multi-Pool Isotope Reactions

MANTIS tracks every light-isotope companion per **atom** of the tracked element (e.g., $\text{mol }\ce{^{32}S} \cdot \text{m}^{-3}_{\text{phase}}$). For species containing multiple atoms of a tracked element per formula unit—such as pyrite ($\ce{FeS2}$, 2 sulfur atoms) or thiosulfate ($\ce{S2O3^{2-}}$, 2 sulfur atoms)—MANTIS automatically infers the per-element atom count $n_E$ from the species&rsquo; `"formula"` field when computing boundary conditions, initial conditions, $\delta$-values, and kinetic isotope fractionation. You can still override this explicitly via `"stoichiometry": 2.0` (or a per-element dict such as `"stoichiometry": {"S": 1.0, "O": 4.0}`) in `species.py` if needed.

When a single reaction combines multiple isotope-bearing reactant pools of the same element—for example, pyrite formation ($\ce{FeS + HS^- + H^+ -> FeS2 + H2}$)—MANTIS automatically decomposes the isotope transfer into independent per-reactant fluxes, each carrying its own isotopic composition into the product pool(s) weighted by atomic stoichiometry:

    # In species.py (each species declares only its own isotope companion):
    "FeS": {
        "phase": "solid",
        "include": True,
        "formula": "FeS",
        "isotopes": {"FeS_S32": "S"},
        "bc_top": {"Robin": 0.0},
    },
    "FeS2": {
        "phase": "solid",
        "include": True,
        "formula": "FeS2",          # n_S = 2 is inferred automatically
        "isotopes": {"FeS2_S32": "S"},
        "bc_top": {"Robin": 0.0},
    },
    
    # In reactions.py (isotope_species is derived automatically):
    {
        "reaction_name": "Pyrite_precipitation",
        "reaction": "FeS + HS- + H+ -> FeS2 + H2",
        "k_value_name": "FeS2_HS",
    },

In this reaction, $\ce{FeS}$ and $\ce{HS^-}$ each contribute 1 mole of sulfur atoms with their own $\delta^{34}\text{S}$ values (in $\text{mUr}$) to form 1 mole of $\ce{FeS2}$ (2 moles of S), preserving exact $\ce{^{32}S}$ mass balance and producing the exact 50/50 isotopic mix in newly formed pyrite.


### Disproportionation Reactions

In a disproportionation reaction, a single reactant pool splits into two or more product species containing the same element—for example, microbial elemental sulfur disproportionation:

<div class="org-center">
<p>
\(\ce{4 S^0 + 4 H2O -> 3 H2S + SO4^{2-} + 2 H^+}\)
</p>
</div>

Because the single reactant ($\ce{S^0}$) is consumed without a net isotope effect, you only need to specify the kinetic fractionation factor for **one** of the product branches (either $\ce{H2S}$ or $\ce{SO4^{2-}}$). MANTIS uses the standard fractionation convention $\alpha_j = k_{\text{light}, j} / k_{\text{heavy}, j} = R_{\text{reactant}} / R_{\text{product}, j}$: values of $\alpha_j > 1$ deplete product branch $j$ in the heavy isotope (e.g., $\alpha_{\text{H}_2\text{S}} = 1 / 0.993 \approx 1.00705$ for $\Delta^{34}\text{S} \approx -7.0\text{ mUr}$), whereas values of $\alpha_j < 1$ enrich it (e.g., $\alpha_{\text{SO}_4} = 1 / 1.021 \approx 0.97943$ for $\Delta^{34}\text{S} \approx +21.0\text{ mUr}$).

    # In kinetic_constants.py:
    kinetic_constants = {
        # ...
        "S0_dispro": "50 /year",
        "dispro_hs_alpha": 1.0070493,   # ~ -7.0 mUr for H2S_tot (1 / 0.993)
        # Alternatively, specify the sulfate branch instead:
        # "dispro_so4_alpha": 0.9794319, # ~ +21.0 mUr for SO4 (1 / 1.021)
    }
    
    # In reactions.py (specify either H2S_tot OR SO4; the other follows automatically):
    {
        "reaction_name": "elemental_sulfur_disproportionation",
        "reaction": "4 S0 + 4 H2O -> 3 H2S_tot + SO4 + 2 H+",
        "k_value_name": "S0_dispro",
        "isotope_fractionation": {
            "S0_S32 to H2S_tot_S32": ["dispro_hs_alpha"]
        },
        # Or equivalently:
        # "isotope_fractionation": {
        #     "S0_S32 to SO4_S32": ["dispro_so4_alpha"]
        # },
    },

MANTIS handles the stoichiometric split and isotopic balance in three steps:

1.  **Stoichiometric split ratio:** Product branch shares $w_j$ are derived directly from the balanced reaction stoichiometry $\nu_j$ and each product&rsquo;s per-element atom count $n_{E,j}$:
    $$w_j = \frac{\nu_j n_{E,j}}{\sum_k \nu_k n_{E,k}}, \qquad \sum_j w_j = 1$$
    For $\ce{4 S^0 + 4 H2O -> 3 H2S + SO4^{2-} + 2 H^+}$, this gives $w_{\text{H}_2\text{S}} = 3/4 = 0.75$ and $w_{\text{SO}_4} = 1/4 = 0.25$ (a 3:1 $\ce{H2S}:\ce{SO4^{2-}}$ split).

2.  **Isotope flux of the unspecified branch:** For the specified branch $i$, MANTIS computes its light-isotope rate coefficient from its stoichiometric share of the base rate coefficient $k_{\text{base}}$:
    $$k_{L,i} = k_{\text{base}} \cdot w_i \cdot \frac{\alpha_i}{1 + (\alpha_i - 1) f_L}$$
    where $f_L = C_L / (n_{E,\text{src}} C_{\text{tot}})$ is the light-isotope fraction of the reactant pool. The unspecified branch $j$ is then computed by exact light-isotope flux conservation:
    $$k_{L,j} = k_{\text{base}} - k_{L,i}$$
    This guarantees that total $\ce{S}$, $\ce{^{32}S}$, and $\ce{^{34}S}$ are conserved to machine precision, the reactant pool ($\ce{S^0}$) is consumed without fractionation, and the product enrichment factors satisfy the mass balance $\sum_j w_j / \alpha_j = 1$ (equivalently $\sum_j w_j \Delta_j = 0\text{ mUr}$ in the trace-isotope limit).

3.  **Validating both branches if explicitly provided:** You may optionally specify $\alpha$ values for **both** product branches in `isotope_fractionation`. In that case, MANTIS checks that
    $$\left|\sum_j \frac{w_j}{\alpha_j} - 1\right| \le 5 \times 10^{-4} \quad (0.5\text{ mUr})$$
    both during reaction validation and at runtime. If the two values violate isotope mass balance, MANTIS exits with an error reporting the branch shares, $\alpha$ values, and residual in $\text{mUr}$.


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

-   `"basis": "porewater"` (or `"liquid"`):
    The lumped concentration is expressed per unit volume of porewater ($\text{mol} \cdot \text{m}^{-3}_{\text{pw}}$, equivalent to $\text{mmol/L}$ or $\text{mM}$). This is the standard convention when comparing model results directly to porewater geochemical data or benchmarks like Du (2023). MANTIS automatically uses the porewater porosity ($\phi_{\text{eff}} = \phi$) in the time-derivative and transport terms:
    $$C_{\text{total}} = C_{\text{dis}} + \frac{1 - \phi}{\phi} C_{\text{sorb}}$$

-   `"basis": "solid"` (default if omitted):
    The lumped concentration is expressed per unit volume of dry solid sediment ($\text{mol} \cdot \text{m}^{-3}_{\text{solid}}$). This convention is typically used when the species is predominantly solid-bound (e.g., in Velde et al., 2016, where $>99\%$ of ferrous iron is sorbed). MANTIS uses the solid volume fraction ($\phi_{\text{eff}} = 1 - \phi$):
    $$C_{\text{total, solid}} = C_{\text{sorb}} + \frac{\phi}{1 - \phi} C_{\text{dis}}$$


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

The mantis solver handles fast sorption/desorption reactions natively, but sometimes it can be advantageous to declare a lumped species rather than explicitly modeling instantaneous sorption/desorption reactions. Here is an example of defining a lumped ferrous iron pool ($\text{Fe}^{2+}_{\text{total}}$) on a porewater basis, along with its diagnostic dissolved and sorbed sub-species:

    species = {
        # -------------------------------------------------------------------------
        # 1. Primary Lumped Transport Variable (Porewater Basis)
        # -------------------------------------------------------------------------
        "Fe2_total": {
            "phase": "mixed",
            "basis": "porewater",                   # Tracked in mol/m^3 porewater (mM)
            "include": True,                        # Primary PDE state variable
            "formula": "Fe^2+",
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
            "formula": "Fe^2+",
            "alias_of": "Fe2_total.dissolved",
        },
    
        # Surface-adsorbed iron bound to solid particles
        "Fe2_ads": {
            "phase": "solid",
            "include": False,
            "formula": "Fe^2+",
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

In reaction equations (in `reactions.py`), you can use the diagnostic species in canonical charge-balanced form (e.g., `Fe2_liq + HS- <-> FeS + H+`) so that precipitation and dissolution respond specifically to the active free dissolved solute concentrations, while MANTIS conserves mass across the total lumped pool and projects proton/alkalinity effects automatically. The model code in `examples/velde_2016/no_isotopes/` contains an example of how to use this in a model. 


## Speciation and Equilibrium Isotope Effects

Some species, e.g., H<sub>2</sub>S exist in different forms depending on pH ($\ce{H_{2}S <-> HS- + H+}$)  which may also include an equilibrium isotope effect. The below example shows the pH dependent speciation of H<sub>2</sub>S and the associated fractionation. The full code is in the species file in `examples/velde_2016/with_isotopes/` . Note that in this model, H<sub>2</sub>S is called `H2S_tot` 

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

The example in `examples/chromatographic_fractionation` shows how to set up equilibrium fractionation effects between a sorbed and liquid phase like $\ce{Fe2+}$ 


## Dynamic pH and Carbonate Chemistry

Mantis solves the transport equations for Dissolved Inorganic Carbon (`DIC`) and Total Alkalinity (`TA`) as conservative master state variables rather than transporting free $\ce{H+}$ directly, and computes porewater pH, $\ce{CO2}$, $\ce{HCO3-}$, $\ce{CO3^2-}$, $\ce{H+}$, and $\ce{OH-}$ (including water self-ionization $K_w$ by default) iteratively at every cell.

Crucially, **you never write `TA` or `DIC` in reaction equations**. Instead, every reaction is written in **canonical, element- and charge-balanced form**, and MANTIS automatically validates conservation and translates each reaction linearly into `DIC` and `TA` space:

    {
        "reaction_name": "iron_reduction_poc",
        # Validated & translated automatically -> POC + 4 FeOOH -> 4 Fe2_total + DIC + 8 TA
        "reaction": "POC + 4 FeOOH + 7 H+ -> 4 Fe2_total + HCO3- + 6 H2O",
        "k_value_name": "k_POC",
        "limiters": ["FeOOH"],
    }

Similarly, writing `2 POC + SO4^2- + 2 H+ -> 2 CO2 + H2S_tot + 2 H2O` or `2 POC + SO4^2- -> 2 HCO3- + HS- + H+` produces the exact same `+2 DIC, +2 TA` transport projection! Common balancing species (`H2O`, `H+`, `OH-`, `CO2`, `H2CO3`, `HCO3-`, `CO3^2-`, `N2`, `H2`, `S0`) are built in and do not need dummy `"include": False` declarations in `species.py`.


### Three Tiers of pH Configuration

MANTIS organizes pH and carbonate chemistry into three progressive setup tiers in `species.py`:

1.  **Fixed pH (Tier 1)**: Define a module-level constant `pH = 7.5` in `species.py` (no `Hplus` boilerplate or `carbonate_system` needed). All acid-base speciation and `H+`-dependent mineral equilibria use this fixed pH.
2.  **Dynamic pH without $\text{CaCO}_3$ minerals (Tier 2, e.g. `examples/SimpleFe/`)**: Declare `"carbonate_system"` inside `speciation` and provide boundary controls such as `"bc_top": {"DIC": 2.345, "pH": 7.59}`. MANTIS automatically synthesizes `DIC`, `TA`, `CO2`, `H2CO3`, `HCO3`, `CO3`, `Hplus`, and `OH` unless explicitly customized in `species`, and optionally enables seawater borate (`"include_borate": True`). Because `adjust_omega` defaults to `False`, `Ca2` is **not** required unless used in mineral reactions.
3.  **Full carbonate mineral diagenesis (Tier 3, e.g. `examples/Luff_and_Wallmann_2003/`)**: Add dissolved `Ca2` (`"formula": "Ca^2+"`) and mineral phases (`Calcite`, `Aragonite`, `CaCO3`), and optionally set `"adjust_omega": True` inside `carbonate_system` if you want overlying bottom-water chemistry adjusted to $\Omega_{\text{calcite}} = 1$:

    # Marine Carbonate System Speciation (DIC + TA -> CO2, HCO3, CO3, Hplus, OH, pH)
    "carbonate_system": {
        "type": "carbonate_system",
        "bc_top": {"DIC": 2.345, "pH": 7.59},  # Any two of DIC, TA, pH
        # "bc_bot": {"DIC": ..., "TA": ...},   # Optional; defaults to zero-gradient Neumann
        "pressure": 50.0,         # 500 m water depth (~50 bar hydrostatic pressure)
        "salinity": 35.0,         # 35 PSU bottom water salinity
        "adjust_omega": False,    # Default: False (retain exact boundary values unless opted in)
        "water_ionization": True, # Default: True (includes Kw, H+, and OH-)
        "include_borate": False,  # Set True to auto-synthesize seawater TBOH4
        "ph_scale": "free",
    },

MANTIS solves the generalized multi-acid alkalinity equilibrium iteratively across water ($K_w$), carbonate species, and any active `acid_base` contributors whose `include_in_TA` satisfies Dickson&rsquo;s zero-level-of-protons conservation rule ($\text{include\_in\_TA} + z = \text{const}$). Built-in thermodynamic `"preset"` (`"sulfide"`, `"borate"`, `"ammonium"`, `"phosphate"`, `"silicate"`) and `"pKa"` shorthands automatically compute salinity/temperature/pressure-dependent $pK$ constants and valid `include_in_TA` factors:

    "sulfide_acid_base": {
        "type": "acid_base",
        "primary": "H2S_tot",
        "preset": "sulfide",  # Auto-populates H2S/HS- formulas, fractions, include_in_TA=1.0, and diffusions
    },
    # Or explicitly with custom constants:
    "ammonium_acid_base": {
        "type": "acid_base",
        "primary": "NH4_tot",
        "preset": "ammonium",
        "pKa": 9.25,
    },


### Species-Resolved Diffusive Fluxes

Although MANTIS transports conserved totals (`DIC`, `TA`, `H2S_tot`, `TBOH4`) rather than separate PDEs for every individual aqueous species, by default (`species_resolved_diffusion=True` in `model.configure()`) it evaluates the diffusive flux of every speciated component as the stoichiometric sum of its individual equilibrium sub-species fluxes (including fast-diffusing $\ce{H+}$ and $\ce{OH-}$ when water ionization is active):

$$
J_{\text{diff}, X} = -\phi \sum_j \alpha_{X, j}\,(D_j + D_b)\,\frac{\partial C_j}{\partial z}
$$

This prevents fast-diffusing ions such as $\ce{HS-}$, $\ce{OH-}$, or $\ce{CO2}$ from artificially stranding alkalinity or carbon inside lumped `TA` / `DIC` pools at $D<sub>HCO3-</sub>$. For the carbonate system, MANTIS automatically assigns Boudreau (1997) molecular diffusivities to `CO2`, `HCO3`, `CO3`, `Hplus`, and `OH` unless explicitly overridden in `species.py`. For any custom `acid_base` system, you can attach an optional `"diffusion"` recipe directly inside each sub-species definition alongside `"formula"` and `"include_in_TA"`:

    "borate_acid_base": {
        "type": "acid_base",
        "primary": "TBOH4",
        "constants": {"pKB": 8.8160},
        "species": {
            "BOH4": {
                "phase": "liquid",
                "formula": "B(OH)4-",
                "fraction": "KB / (Hplus + KB)",
                "include_in_TA": 1.0,
                "diffusion": {"m0": 5.04, "m1": 0.205},
            },
            "BOH3": {
                "phase": "liquid",
                "formula": "B(OH)3",
                "fraction": "Hplus / (Hplus + KB)",
                "diffusion": {"m0": 5.60, "m1": 0.228},
            },
        },
    },

You can opt out and revert to legacy single-diffusivity lumped transport by passing `species_resolved_diffusion=False` to `model.configure()`. The Du (2023) `SimpleFe` model (`examples/SimpleFe/`) and `examples/Luff_and_Wallmann_2003/` show multi-acid `TA` coupling and iron speciation in practice.


## Adding CaCO<sub>3</sub> and Reversible Mineral Equilibria

In diagenetic models, authigenic minerals such as iron monosulfide ($\ce{FeS}$) and calcium carbonate ($\ce{CaCO3}$, e.g. calcite or aragonite) undergo reversible precipitation and dissolution governed by the porewater saturation state:
$$ \Omega = \frac{\text{IAP}}{K'_{sp}} \qquad \left(\text{e.g., } \Omega_{\text{calcite}} = \frac{[\ce{Ca^2+}][\ce{CO3^2-}]}{K'_{sp,\text{calcite}}}\right) $$


### Single-Line Reversible Saturation Syntax (`<->`)

MANTIS supports a unified single-line reversible syntax (`<->` or `<=>`) for mineral equilibria, automatically handling:

1.  Saturation-state evaluation (including coupled nonlinear $\ce{CO3^2-}$ dependence via $\ce{DIC}$ and $\ce{TA}$ in the chemical Jacobian, as well as depth-dependent `Ksp_calcite`, `Ksp_aragonite`, or custom `K_sp` constants).
2.  Asymmetric rate laws: precipitation is zero-order in mineral mass ($R_{\text{prec}} = k_{\text{prec}} \max(\Omega - 1, 0)$) while dissolution is first-order in the solid mineral ($R_{\text{diss}} = k_{\text{diss}} [\text{Mineral}] \max(1 - \Omega, 0)$).
3.  Canonical projection onto transport variables (e.g., `Ca^2+ + CO3^2- <-> Calcite` automatically projects to `Ca2 + DIC + 2 TA <-> Calcite`).

    reactions = [
        # FeS equilibrium: Fe2_liq + HS- <-> FeS + H+ (with C1 smoothing around Omega = 1)
        {
            "reaction_name": "FeS_precipitation_dissolution",
            "reaction": "Fe2_liq + HS- <-> FeS + H+",
            "k_value_name": {
                "precipitation": "FeS_isp",
                "dissolution": "FeS_isd",
                "equilibrium": "FeS_sp",
            },
        },
    
        # Calcite equilibrium: sharp Omega = 1 transition (smooth_epsilon=0.0) using built-in Ksp_calcite
        {
            "reaction_name": "calcite_precipitation_dissolution",
            "reaction": "Ca^2+ + CO3^2- <-> Calcite",
            "k_value_name": {
                "precipitation": "k_calcite_precip",
                "dissolution": "k_calcite_diss",
                "equilibrium": "Ksp_calcite",   # Or "Ksp_aragonite" for aragonite
            },
            "smooth_epsilon": 0.0,
        },
    ]

If a model requires custom nonlinear saturation exponents or separate limiters (such as a specific inhibition factor or zero-order dissolution kinetics), you can still split precipitation and dissolution into two directional `->` reactions with `reaction_order: 0` or `1`:

    limiters = {
        "calcite_precip_limiter": "np.maximum((c.Ca2 * c.CO3) / (mp.Ksp_calcite + 1e-30) - 1.0, 0.0)",
        "calcite_diss_limiter": "np.maximum(1.0 - (c.Ca2 * c.CO3) / (mp.Ksp_calcite + 1e-30), 0.0)",
    }
    
    reactions = [
        {
            "reaction_name": "calcite_precipitation",
            "reaction": "Ca^2+ + CO3^2- -> Calcite",
            "k_value_name": "k_calcite_precip",
            "limiters": ["calcite_precip_limiter"],
            "reaction_order": 0,  # Zero-order in Calcite
        },
        {
            "reaction_name": "calcite_dissolution",
            "reaction": "Calcite -> Ca^2+ + CO3^2-",
            "k_value_name": "k_calcite_diss",
            "limiters": ["calcite_diss_limiter"],
            "reaction_order": 1,  # First-order in Calcite
        },
    ]

A working example of full carbonate mineral diagenesis using canonical single-line `<->` equilibria is in `examples/Luff_and_Wallmann_2003` (and with C/S isotopes in `examples/velde_2016/with_isotopes_CaCO_dissolution`).


# Time-Dependent Sedimentation Rates and Dynamic Compaction

In marine and lacustrine sediments, the burial rate $\omega(t)$ often varies over time (for example, across glacial-interglacial cycles, storm or flood deposition pulses, or land-use shifts). Because MANTIS uses an Eulerian depth coordinate $z$ measured downward from the sediment-water interface (SWI), any change in $\omega(t)$ immediately changes the downward velocity of buried horizons relative to the moving SWI.

MANTIS supports time-dependent sedimentation rates in two ways:

1.  Passing a Python callable `w=lambda t: ...` (in $\text{m/s}$, where `t` is simulation time in seconds) directly to `model.configure(...)`.
2.  Updating `"w"` dynamically at runtime through MANTIS&rsquo;s server mode (see the next section).


## Compaction Modes (`compaction_mode`)

When $\omega(t)$ changes, the porosity profile $\phi(z, t)$ can be treated under three different physical regimes controlled by `phi["compaction_mode"]`:

-   `"steady"` **(default)**: Assumes steady-state mechanical compaction ($\partial \phi / \partial t = 0$) in the SWI reference frame—appropriate when porewater drains freely and porosity is controlled primarily by overburden stress. Interpreting $\omega(t)$ as the upper-boundary sedimentation rate at $z = 0$ ($\phi_0 = \phi[0]$), solid and porewater burial velocities adjust instantaneously throughout the column to conserve mass:

$$ w_\infty = \omega(t) \frac{1 - \phi_0}{1 - \phi_\infty}, \qquad w_{\text{solid}}(z, t) = \omega(t) \frac{1 - \phi_0}{1 - \phi(z)}, \qquad w_{\text{pw}}(z, t) = \frac{\phi_\infty w_\infty - v_{\text{adv}}\phi_0}{\phi(z)} $$

-   `"prescribed"`: Accepts a time-varying porosity callable `phi=lambda z, t: ...` (or live profile updates via server mode), computing $\partial \phi / \partial t = (\phi^{n+1} - \phi^n) / \Delta t$ at each step.
-   `"age_coupled"`: Tracks transient mean sediment particle age $\tau(z, t)$ via an implicit advection-diffusion aging equation (including bioturbation $D_b$) and couples it to exponential compaction:

$$ \phi(z, t) = \phi_\infty + (\phi_0 - \phi_\infty) \exp\!\left(-\frac{\tau(z, t)}{\tau_{\text{comp}}}\right) $$
If `"compaction_timescale"` is omitted, MANTIS automatically calibrates $\tau_{\text{comp}}$ from `decay` (or `half_depth`) and the initial sedimentation rate so the spin-up begins at self-consistent steady state. Doubling $\omega$ then advects younger, higher-porosity sediment downward into the column.

In both `"prescribed"` and `"age_coupled"` modes, MANTIS uses the conservative storage term $(\phi_{\text{eff}}^{n+1} V C^{n+1} - \phi_{\text{eff}}^n V C^n)/\Delta t$ and integrates the full fluid and solid continuity equations upward from $z = L$ to obtain exact face fluxes:
$$ F_{s, i-1/2} = F_{s, i+1/2} - \frac{\partial \phi_i}{\partial t} \Delta x_i, \qquad F_{p, i-1/2} = F_{p, i+1/2} + \frac{\partial \phi_i}{\partial t} \Delta x_i $$
Porosity-dependent tortuosity and molecular diffusivities are refreshed automatically whenever $\phi(z, t)$ changes.

    SEC_PER_YR = 365.25 * 86400.0
    w_init = 0.001 / SEC_PER_YR   # 0.1 cm/yr
    w_fast = 0.002 / SEC_PER_YR   # 0.2 cm/yr
    
    model.configure(
        w=lambda t: w_init if t < 100.0 * SEC_PER_YR else w_fast,
        phi={
            "top": 0.88,
            "bottom": 0.74,
            "decay": "3 cm",
            "compaction_mode": "age_coupled",
            "compaction_timescale": "30 yr",  # Optional; auto-calibrated if omitted
        },
    )


# Running Mantis as a Server (External Process Coupling)

For coupled Earth-system, water-column, or biogeochemical box models—whether written in Python or another language (C, Fortran, Julia, R)—MANTIS can run as a persistent server over a Linux Unix domain socket (`AF_UNIX`). After an optional spin-up to steady state, MANTIS pauses and exchanges lock-step updates and fluxes with the external driver process.


## Configuring Server Mode

Add the server keywords to `model.configure(...)`:

    model.configure(
        server_mode=True,
        server_waits_for_steady_state=True,  # Spin up to steady state before listening
        server_waits_for=["species.POC_fast.bc_top", "species.POC_slow.bc_top"],
        server_returns=["top.flux.O2", "top.flux.SO4", "top.flux.Fe2_total", "bottom.flux.FeS"],
        server_socket="/tmp/mantis_velde_server.sock",
    )

-   `server_waits_for`: Ordered list of parameters MANTIS expects on every step from the driver, such as `"species.<SP>.bc_top"` (or `"top.bc.<SP>"`), `"species.<SP>.bc_bot"`, isotope deltas (`"species.<SP>.bc_top.d34S"`), `"w"`, or `"phi"`.
-   `server_returns`: Ordered list of outputs returned after each step — `"top.flux.<SP>"` (positive downward into sediment across the SWI, including DBL and bioirrigation exchange), `"bottom.flux.<SP>"` (burial flux leaving $z = L$), `"top.conc.<SP>"`, or `"bottom.conc.<SP>"` (in SI units: $\text{mol}/(\text{m}^2 \cdot \text{s})$ for fluxes and $\text{mol}/\text{m}^3$ for concentrations). Set to `None` when no return values are needed.
-   `server_socket`: Unix socket path (can also be set at launch via `--socket <path>` or `MANTIS_SERVER_SOCKET`).


## What the External Driver Process Needs to Do

The driver communicates using newline-delimited JSON (NDJSON, one UTF-8 JSON message per `\n`-terminated line) over the Unix domain socket. A complete coupled cycle consists of four stages:

1.  ****Connect and Handshake****: Open the `AF_UNIX` stream socket (MANTIS binds and listens before spin-up so the driver can connect immediately without racing startup) and send `{"cmd": "handshake"}\n`. MANTIS replies once spin-up finishes with protocol metadata, active species, grid depths `z`, and current simulation time.
2.  ****Lock-Step Coupling Loop with `dt` Synchronization****: On each coupling interval, the driver sends a JSON array `[dt, val_0, val_1, ...]\n` (or `{"cmd": "step", "dt": dt, "values": [...]}\n`) matching the exact order of `server_waits_for`. Passing `dt` (in seconds or as a unit string such as `"2 yr"`) on every step ensures that MANTIS stays synchronized even if the driver uses a variable timestep or drops `dt` after a coarse-timestep spin-up: MANTIS clamps its internal adaptive substepping to finish at exact $t + \Delta t$ and returns `{"status": "ok", "time": ..., "dt_achieved": ..., "substeps": ..., "newton_iters": ..., "values": [...]}\n` containing the substep-averaged fluxes (e.g. $\ce{O2}$, $\ce{SO4^2-}$, $\ce{Fe^2+}$, $\ce{FeS}$) for that interval.
3.  ****Optional State Queries / Checkpoints****: The driver may send `{"cmd": "get_state", "species": [...]}\n` or `{"cmd": "save_state", "path": "..."}\n` without advancing time.
4.  ****Clean Shutdown****: When finished, the driver sends `{"cmd": "shutdown"}\n` so MANTIS exits the server loop, writes final CSV/state outputs, and removes the socket file.

For Python drivers, MANTIS provides the lightweight `MantisClient` helper (`from mantis import MantisClient`). A full two-terminal working example (driving $\ce{CH2O}$ delivery with a 1000-year sinusoidal cycle at $\Delta t = 2\text{ yr}$) is provided in `examples/velde_with_server/`.


# Reversible Equilibrium Reactions (`reversible_equilibrium`)

MANTIS provides three distinct ways to model fast chemical equilibria. Choose the one that matches your stoichiometry:

-   **Algebraic `speciation`** (in `species.py`): Best for partitioning a **single** primary pool whose sub-species fractions sum to 1 (e.g., carbonate system, sulfide $\ce{H2S}/\ce{HS-}$, linear sorption/complexation). It cannot gate formation on a second finite reactant or track isotopes across two distinct pools.
-   **Mineral `reversible_saturation`** (in `reactions.py`, using `{"precipitation", "dissolution", "equilibrium"}`): Built strictly for mineral precipitation/dissolution ($\ce{solute(s) <-> solid\ mineral}$) driven by saturation state $\Omega = \text{IAP} / K_{sp}$.
-   **General `reversible_equilibrium`** (in `reactions.py`): Built for coupled, finite-pool reversible equilibria—including heterogeneous aqueous-solid equilibria such as polysulfide formation ($\ce{HS- + S^0 <-> S2^{2-} + H+}$)—that previously required fragile, hand-tuned forward/reverse `->` pairs.


## Why `reversible_equilibrium` Solves the Three Pitfalls of Manual Pairs

1.  **Unified phase basis (no `dstopw` mismatch):** In a manual forward/reverse pair where only one side contains a solid (e.g., forward $\ce{HS- + S^0 -> S2^{2-} + H+}$ with `has_solid=True` vs. reverse $\ce{S2^{2-} + H+ -> HS- + S^0}$ with `has_solid=False`), MANTIS multiplies the forward rate by $(1 - \phi)$ and the reverse rate by $\phi$, shifting the equilibrium ratio by $(1 - \phi)/\phi$. A `reversible_equilibrium` reaction evaluates both directions in porewater units and applies the same bulk porosity factor $\phi$ (or $1 - \phi$ only for all-solid reactions), so $\phi(z)$ cancels identically at equilibrium at every depth.
2.  **Unit solid activity with smooth depletion shutoff:** With the default `"solid_activity": "unit"`, pure solids are excluded from mass-action concentration products and instead gate their direction with a smooth Monod switch:

$$ \theta_s = \frac{\max(C_s, 0)}{\max(C_s, 0) + K_s} $$
When $C_s \gg K_s$, $\theta_s \approx 1$ so equilibrium depends only on the aqueous activities (e.g., $[\ce{S2^{2-}}]/[\ce{HS-}] = 10^{\text{pH} - \text{p}K_x}$, independent of $[\ce{S^0}]$). As $C_s \to 0$, the forward rate shuts off smoothly to prevent negative solid concentrations while the reverse direction remains active. Set `"solid_activity": "mass_action"` if you want explicit solid-concentration dependence.

1.  **Eigenvalue-bounded relaxation rate (no stiffness spikes):** In Mode A, you provide a single relaxation rate constant $k_{\text{eq}}$ alongside the thermodynamic constant ($\text{p}K_{\text{eq}}$ or $K_{\text{eq}}$). When the non-$\ce{H+}$ aqueous order is symmetric, MANTIS splits $k_{\text{eq}}$ as:

$$ k_f = k_{\text{eq}} \frac{K_{\text{eff}}}{1 + K_{\text{eff}}}, \qquad k_b = k_{\text{eq}} \frac{1}{1 + K_{\text{eff}}} $$
guaranteeing $k_f / k_b = K_{\text{eff}}$ exactly while keeping the relaxation eigenvalue bounded at $-(k_f + k_b) = -k_{\text{eq}}$ across all pH values.


## Mode A (Thermodynamic `pK_eq` or `K_eq`) vs. Mode B (`forward` / `backward`)

-   **Mode A** (`{"rate": ..., "pK_eq": ...}` or `{"rate": ..., "K_eq": ...}`): Recommended for published thermodynamic equilibria.
    -   `"pK_eq"` is dimensionless in the molarity ($\text{mol/L}$) standard state. MANTIS converts it automatically to SI porewater units ($\text{mol/m}^3$) using $K_{\text{eq,SI}} = 10^{-\text{p}K_{\text{eq}}} \cdot 1000^{\Delta \nu_{\text{aq}}}$ (including $\ce{H+}$ in $\Delta \nu_{\text{aq}}$).
    -   `"K_eq"` is expected directly in SI porewater units ($(\text{mol/m}^3)^{\Delta \nu_{\text{aq}}}$); use a Pint unit string in `kinetic_constants.py` (e.g., `"1e-9 mol/L"`) for automatic conversion.
    -   Choose `"rate"` roughly 10–100× faster than competing sinks (e.g., pyritization, diffusion, burial) to maintain pseudo-equilibrium without excessive Jacobian stiffness.
-   **Mode B** (`{"forward": ..., "backward": ...}`): Use when you have published forward and reverse kinetic rate constants and still want unified porosity scaling, optional unit solid activity, an exact analytical Jacobian, and bidirectional isotope coupling.


## Worked Example: Polysulfide Equilibrium with Sulfur Isotopes

In `kinetic_constants.py`:

    kinetic_constants = {
        "k_ps_eq": "10 /yr",          # Relaxation rate (~10-100x faster than competing sinks)
        "pKx_ps": 9.0,                # pK in mol/L standard state (HS- + S0 <-> S2^2- + H+)
        "K_SO_eq": "1e-3 mol/m^3",    # Smooth depletion switch threshold for solid S0
    }

In `reactions.py`:

    reactions = [
        {
            "reaction_name": "polysulfide_equilibrium",
            "type": "reversible_equilibrium",
            "reaction": "HS + SO <-> S_n + H+",
            "k_value_name": {"rate": "k_ps_eq", "pK_eq": "pKx_ps"},
            "solid_activity": "unit",             # Default; or "mass_action"
            "solid_half_sat": {"SO": "K_SO_eq"},  # Optional; defaults to 1e-6 mol/m^3
            # Optional symmetric limiters / inhibitors applied to both directions:
            # "limiters": [...],
            # "inhibitors": [...],
        },
    ]

Notes:

-   **Automatic classification:** Any `<->` (or `<=>`) reaction whose `k_value_name` dict uses keys from `{"rate", "pK_eq", "K_eq", "forward", "backward"}` is automatically classified as `reversible_equilibrium` even if `"type"` is omitted.
-   **Dynamic pH coupling:** When the carbonate system is active, `reversible_equilibrium` reads live porewater `c.Hplus` (in $\text{mol/m}^3$) and includes the analytical $\text{TA}/\text{DIC}$ derivatives in ~compute<sub>chemical</sub><sub>jacobian</sub>~—so it uses the fast analytical Jacobian by default rather than falling back to numerical differencing.
-   **Bidirectional isotope exchange:** Forward and reverse fluxes are emitted separately on the same $\phi$ basis, so multi-pool reactants ($\ce{HS- + S^0 -> S2^{2-}}$) and multi-atom reverse splits ($\ce{S2^{2-} -> HS- + S^0}$, 50/50 per S atom) conserve both total $\ce{S}$ and $\ce{^{32}S}$ identically (with isotope deltas reported in `mUr`).

