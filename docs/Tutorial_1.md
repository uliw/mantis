

# Installation

Note: The video backend requires a working ffmpeg installation but ffmpeg will not be installed by the installation scripts. Further, the ffmpeg integration has only been tested under Linux. Using this with Windows or MacOS may, or may not work.  However, Mantis works just fine if ffmpeg is not installed. 


## pip

    pip install mantis-rtm


## conda

Currently waiting on conda-forge


## Installing the examples

    mantis_create_examples


# Running your first model

After creating the example directory, go to `./examples/start_here/basic_transport_and_reaction`


## Model structure

A typical MANTIS project directory contains five primary configuration
files, alongside the master run script:

    ./basic_transport_and_reaction/
    ├── species.py           <- Who lives in the sediment? (chemical species, phases, diffusion, BCs)
    ├── reactions.py         <- What reactions happen? (stoichiometry, kinetics, limiters)
    ├── kinetic_constants.py <- How fast do reactions happen? (rate constants, half-saturation values)
    ├── plot_layout.py       <- How should the profiles look? (panels, colors, geochemist units like wt%)
    └── run_model.py         <- Master driver script (sediment accumulation rate, depth, duration)

When you execute `python run_model.py`, MANTIS automatically detects these files, ensures the underlying equation system is up to date, solves the time evolution of the sediment column, and produces your outputs:

-   `<model_name>.pdf`: A multi-panel summary plot of porewater and solid-phase profiles.
-   `<model_name>.csv`: A tabular export of concentrations, reaction rates, and isotope ratios across depth.
-   `<model_name>_state.npz`: The complete numerical state of the simulation for restarting or continuing runs.
-   `<model_name>.mp4` (optional): An animated video showing the transient evolution


### The main model file

The model definition is straightforward, importing the libraries an wrapping an `if __name__ == "__main__":` block, and then defining some basic parameters:

    from mantis import DiageneticModel
    
    if __name__ == "__main__":
        model = DiageneticModel(
            reactions="reactions.py",
            equations="equations.py",
            constants="kinetic_constants.py",
            layout="plot_layout.py",
        )
    
        # 2. Configure environmental and run parameters
        model.configure(
            grid_setup=[  # start, stop, start_dz, stop_dz
                ["0 cm", "100 cm", "2 mm", "2 mm"],
            ],
            t_end="2 kyr", # max run time 
            dt_max="1 year", # max dt 
            temp=[10.0, 10.1], # temperature field (required)
            salinity=35.0, # bottom-water salinity in PSU (required; 0.0 for freshwater)
            pressure=1.013, # SWI total pressure in bar (required)
            w="0.2 cm/yr", # sedimentation rate 
            phi=0.8, # porosity 
        )
    
        # Allow CLI argument overrides (e.g. --video, --solver-tol)
        model.parse_cli_args()
    
        # 3. Run simulation
        result = model.run()
    
        # 4. Save results & render summary plot
        df, fqfn = result.save_csv()
        # result.save_state() optional 
    
        result.plot_summary()


### Setting up a grid

MANTIS constructs its 1D finite-volume mesh via `make_grid_from_sections` using the `grid_setup` list passed to `model.configure(...)`. Each entry specifies a contiguous depth interval as `[start, stop, start_dz, stop_dz]` (accepting floats in meters or unit strings such as `"10 cm"` or `"0.05 mm"`):

-   **Uniform grid**: Provide a single section where `start_dz == stop_dz` (e.g., `[["0 cm", "100 cm", "2 mm", "2 mm"]]`).
-   **Single graded grid**: Set `stop_dz > start_dz` to keep fine spacing near the sediment-water interface and expand geometrically at depth (e.g., `[["0 cm", "50 cm", "0.1 mm", "1 cm"]]`).
-   **Reaction-zone refinement**: Chain multiple contiguous sections to place fine uniform resolution across steep redox or precipitation fronts (e.g., oxic/anoxic transition or SMTZ) and coarsen above/below:
    
        grid_setup=[
            ["0 cm", "0.1 cm", "0.1 mm", "0.05 mm"],
            ["0.1 cm", "4.0 cm", "0.05 mm", "0.05 mm"],
            ["4.0 cm", "50 cm", "0.05 mm", "1.0 cm"],
        ]
-   **Resolution, accuracy, and time stepping**: Fine spacing reduces numerical dispersion and artificial reactant co-existence across sharp fronts, while excessive resolution increases cell count and can tighten adaptive time steps (`dt`). Use `check_reactant_coexistence` (enabled by default after `model.run()`) or `grid_diagnostics=True` to inspect front resolution and obtain automated coarsening recommendations.


### Defining the species that participate in the model

The species file contains all the information we need to know about a species. This includes the type (solid, liquid, or mixed), diffusion coefficients, boundary conditions, the chemical formula (including ionic charges such as `"SO4^2-"`, `"Fe^2+"`, `"Ca^2+"` for dissolved ions), as well as a field that decides whether a species is part of the transport reactions. Most dissolved species use the built-in `diff_coeff` function with the `m0, m1` parameters listed in Table 4.6 of Boudreau (1997), automatically applying seawater viscosity scaling (from `seawater_viscosity` at the configured `salinity` and hydrostatic `pressure` profile) and the tortuosity factor $1 - ln(&phi;<sup>2</sup>)$. Note that `temp`, `salinity`, and `pressure` must be explicitly configured via `model.configure(...)` (while standalone calls to `diff_coeff` and `boudreau_o2` default to freshwater `S=0.0` PSU and `P=1.0` bar). For dissolved $\text{O}_2$, MANTIS also provides the viscosity-corrected built-in `boudreau_o2` function (`"diff_coeff_function": "boudreau_o2"`). Note that diffusion coefficients are only needed for species that are part of the reaction-transport matrix (i.e., where `include = True`). As before, all properties are defined in a dictionary. Unless a lower boundary condition is specified, it defaults to a zero gradient Neumann condition. The `prefill` parameter determines if the initial species concentration across the modeling domain is set to the upper boundary condition or to zero.

**Built-in balancing species:** Common reaction-balancing species—water (`H2O`), protons/hydroxide (`H+`, `OH-`), carbonate species (`CO2`, `H2CO3`, `HCO3-`, `CO3^2-`), and inert end-products (`N2`, `H2`, `S0`)—are built into MANTIS. You **do not** need to add dummy `"include": False` entries for them in `species.py` simply to make your chemical equations balance (and `H2O` itself is optional when a reaction balances modulo water, though writing it explicitly is good practice).

    
    species = {
        # Solid species
        "POC": {
            "phase": "solid",
            "include": True,
            "formula": "CH2O",
            "diffusion": None,
            "bc_top": {"Robin": "3065 umol/(cm^2 * yr)"},
        },
        # -------------------------------------------------------------------------
        # Dissolved Liquid Species
        # -------------------------------------------------------------------------
        "SO4": {
            "phase": "liquid",
            "include": True,
            "formula": "SO4^2-",
            "diff_coeff_function": "diff_coeff",
            "diffusion": {"m0": 4.88, "m1": 0.232},
            "bc_top": {"Dirichlet": 28.2},
            "prefill": True,
        },
        "H2S_tot": {
            "phase": "liquid",
            "include": True,
            "formula": "H2S",
            "diff_coeff_function": "diff_coeff",
            "diffusion": {"m0": 10.4, "m1": 0.273},
            "bc_top": {"Dirichlet": 0.0},
        },
    }


### Defining kinetic constants

Kinetic constants are defined in a `kinetic_constants` dictionary, where each value is a string specifying the magnitude and unit (e.g., `"0.001 1/year"`). MANTIS automatically converts these into internal SI units (meters, moles, seconds).

In diagenesis, we typically distinguish: 

1.  **Rate Constants ($k$)**: The maximum rate of a reaction under substrate-saturated
    conditions (e.g., $k_{\text{POC}}$ in $\text{yr}^{-1}$ or $\text{s}^{-1}$, or mineral precipitation rates $k_{\text{prec}}$).
2.  **Half-Saturation Constants ($K_m$)**: The concentration of an electron acceptor at which the microbial degradation rate reaches $50\%$ of its maximum. Lower $K_m$ means the microbe is efficient at scavenging low concentrations, e.g., $\frac{1}{C+K_m}$ (see notes in the reaction section).
3.  **Inhibition Constants**: The threshold concentration of a more energetically favorable oxidant that shuts down a less favorable pathway (e.g., $O_2$ inhibiting iron reduction or sulfate reduction), e.g., $1 - \frac{1}{C + K_m}$ (see notes in the reaction section).

**Naming convention:** Kinetic parameter names are \*arbitrary\*—the equation parser does not infer which species a constant belongs to from its name (species are determined from the reaction stoichiometry in `reactions.py`). However, every key in `kinetic_constants` must match the `k_value_name` (or limiter constant) referenced in `reactions.py`. As a best practice for readability, name rate constants after the primary species or reaction (e.g., `k_POC` or `POC`) and half-saturation or inhibition constants as `K_<species>` (e.g., `K_SO4`).

    kinetic_constants: dict = {
        # Rate constant for organic matter degradation
        "POC": "0.001 1/year",
    
        # Monod half-saturation for microbial sulfate reduction
        "K_SO4": "0.9 umol/cm^3",
    }


### Age-dependent reaction rates

Organic matter reactivity decreases with depth as sediment ages and labile compounds are degraded. In MANTIS, age-dependent reaction rate constants can be defined using the built-in `sed_age` function from `mantis.diff_lib`:

    from mantis.diff_lib import sed_age
    
    # Configure sediment aging profile (Middelburg power law: a0=1.0 yr, a=0.21 yr^-1, b=1.22)
    age = sed_age(mode="relative", a0=1.0, a=0.21, b=1.22)
    
    kinetic_constants: dict = {
        # 'relative' mode scales the initial rate constant by ((age + a0) / a0)^(-b):
        "k_POC": "age * 0.01 1/year",
    
        # Monod half-saturation for microbial sulfate reduction
        "K_SO4": "0.9 umol/cm^3",
    }

Two scaling modes are supported:

-   `mode="relative"` (default): Evaluates a dimensionless attenuation factor $((A(z) + a_0) / a_0)^{-b}$ with surface value $1.0$. The reaction constant is specified as `"age * <initial_rate>"` (e.g. `"age * 0.01 1/year"`).
-   `mode="direct"`: Directly computes the Middelburg apparent rate constant $k(z) = a \cdot (A(z) + a_0)^{-b}$ (in $[1/\text{yr}]$ converted to SI $[1/\text{s}]$), specified simply as `"age"` or `"1.0 * age"`.

The sediment age profile $A(z)$ is computed automatically from 1D advective-diffusive transport accounting for burial velocity ($w$), porosity compaction ($\phi$), and bioturbation mixing ($D_b$).


### Setting up reactions

Microbial sulfate reduction rates are sensitive to sulfate concentrations, so in the reactions file, we first define a limiter for `SO4`. This is followed by a list of dictionaries that define the reactions of the model. The reaction name is arbitrary, and chemical equations are written in **canonical, element- and charge-balanced form** (using declared species names from `species.py`, ionic formula shorthands such as `SO4^2-`, `HCO3-`, `CO3^2-`, `H+`, or built-in balancing species like `CO2` and `H2O`). Stoichiometric coefficients may be integers, decimals, or simple fractions (e.g., `1/2 O2`). Legacy explicit `TA` and `DIC` tokens are not used in reaction strings—MANTIS automatically validates elemental, charge, and redox conservation and projects canonical stoichiometry onto `DIC` and `TA` when carbonate chemistry is active. The kinetic constant name must exist in the kinetic constants file, and the limiters parameter will only accept values that are defined in the `limiters` dictionary.
A note on limiters. The canonical form of writing a limiter is 

\begin{equation}
\frac{[SO_4]}{[SO_4]+ K}
\end{equation}

However, mantis exclusively uses implicit limiters:

\begin{equation}
\frac{1}{[SO_4]+ K}
\end{equation}

    # Monod type reaction rate limiters 
    limiters = {
        # Base implicit limiters: L_imp = 1.0 / (C + K)
        # The parser automatically derives explicit (C * L_imp) and inhibition (K * L_imp = 1 - C * L_imp)
        "SO4": "1.0 / (c.SO4 + K_SO4)", # where c.SO4 = sulfate concentration 
    }
    
    reactions = [
        # -------------------------------------------------------------------------
        # Organic Carbon Primary Respiration
        # -------------------------------------------------------------------------
        {
            "reaction_name": "sulfate_reduction_slow",
            "reaction": "2 POC + SO4^2- + 2 H+ -> 2 CO2 + H2S_tot + 2 H2O",
            "k_value_name": "POC",
            "limiters": ["SO4"],
            "inhibitors": None,
        },
    ]


### How Mantis determines reaction order

By default, Mantis assigns reaction order based on the number of active tracked reactants in the reaction stoichiometry (built-in balancing species such as `H+` and `H2O` do not inflate kinetic reaction order):

-   **Single-reactant reactions** (e.g. `POC + O2 -> CO2 + H2O` with fixed oxidant or `POC -> CH4 + CO2` / single tracked reactant) are treated as **first-order**:
    $$ R = k \cdot [A] \cdot \prod \text{limiters} \cdot \prod \text{inhibitors} $$
-   **Multiple-reactant reactions** (e.g. `CH4 + SO4^2- -> HCO3- + HS- + H2O`) follow **second-order** mass-action kinetics:
    $$ R = k \cdot [A] \cdot [B] \cdot \prod \text{limiters} \cdot \prod \text{inhibitors} $$

You can explicitly override this default for any reaction by specifying the `reaction_order` property (values: `0`, `1`, or `2`):

-   `"reaction_order": 0`: Zero-order in reactant concentrations ($R = k \cdot \prod \text{limiters} \cdot \prod \text{inhibitors}$). This is essential for mineral precipitation or dissolution governed purely by saturation state ($\Omega - 1$), where the reaction stoichiometry determines PDE mass balance and phase coupling, but the kinetic rate law must not multiply reactant concentrations (for single-line reversible equilibrium/saturation with `<->`, see Tutorial 2):
    
        {
            "reaction_name": "calcite_precipitation",
            "reaction": "Ca^2+ + CO3^2- -> CaCO3",
            "k_value_name": "k_calcite_precip",
            "limiters": ["calcite_precip_limiter"],
            "reaction_order": 0,  # Rate is purely k * limiter(Omega - 1)
        }
-   `"reaction_order": 1`: First-order in the primary reactant only ($R = k \cdot [A] \cdot \prod \text{limiters}$), preventing secondary stoichiometric reactants from being multiplied into the rate.
-   `"reaction_order": 2`: Explicit second-order mass action ($R = k \cdot [A] \cdot [B] \cdot \prod \text{limiters}$).


## Defining the plot output

Mantis provides a default plot output that can be adapted to a variety of layouts. Its basic structure requires that you define the x-axis scale,  as well as one or more panels. For each panel, you can create a one or more `liquid_species` objects, none or more  `solid_species` objects which allow for the mapping into weight percent, none or more `reaction_rates` objects that allow for the continuous display of negative and positive rates on a logarithmic scale, and isotope object, that allows for broken scales. These objects are then grouped into one or more vertical panels.

    #  ---- z-axis (Depth) Scale and Limits ----
    z_scale = "lin"  # Or "linear" / "lin" (default: "log")
    z_lim = (0, 1)  # (z_min, z_max) in meters (default for log: (1e-4, display_length))
    
    # optional overrides 
    # fig_width = "6 in"
    # fig_height = "4 in"
    
    # ----  concentration data panel  --- #
    liquid_species_1 = liquid_species({
        "scale": "lin",
        "species": ["SO4", "H2S_tot"],
        "lim": (0, 30),
        "units": "mmol/l",
    })
    
    solid_species_1 = solid_species([
        {
            "scale": "lin",
            "units": ["wt"],
            "relative_to": "C",
            "species": ["POC"],
            # "lim": (0, 1),
        }
    ])
    
    # ----  reaction rate data panel  --- #
    reaction_rates_1 = reaction_rates({"species": ["POC"]})
    
    # ---- create final panel arrangement ------ #
    plot_panels = [
        [liquid_species_1, solid_species_1],
        [reaction_rates_1],
    ]


### A note on Units

Under the hood, MANTIS standardizes all transport and reaction PDEs into SI-derived volumetric units: $$\text{Internal Concentration Unit} = \mathbf{mol/m^3} \quad (\equiv 1\ \text{mmol/L} \equiv 1\ \text{mM} \equiv 1000\ \mu\text{mol/L} \equiv 1\ \mu\text{mol/cm}^3)$$

Crucially, concentrations are defined **per unit volume of their respective phase**:

-   **Liquid Solutes**: Expressed per volume of porewater ($\text{mol / m}^3_{\text{liquid}} = \text{mmol / L}_{\text{porewater}}$). The bulk sediment inventory is $\phi \cdot C_{\text{liquid}}$.
-   **Solid Minerals**: Expressed per volume of pure solid sediment ($\text{mol / m}^3_{\text{solid}} = \text{mmol / L}_{\text{solid}}$). The bulk sediment inventory is $(1 - \phi) \cdot C_{\text{solid}}$.
-   **Phase Transfer & Reactions**: Whenever a reaction couples a solid phase and a liquid phase (for example, $\text{Fe}^{2+} + \text{HS}^- \to \text{FeS}$), MANTIS scales the source and sink terms with the appropriate phase ratio ($(1-\phi)/\phi$ or $\phi/(1-\phi)$) so that mass is strictly conserved.
-   **Reaction Rates**: Solved internally in $\text{mol} / (\text{m}^3_{\text{phase}} \cdot \text{s})$.
-   **Depths and Transport**: Depth $z$ is in meters ($\text{m}$), time $t$ in seconds ($\text{s}$), and diffusion coefficients in $\text{m}^2/\text{s}$.


### Output Units

When the simulation completes or exports data (`<model_name>.csv`): 

-   `c_<species>`: Reported directly in **$\text{mmol/L}$** (numerically equivalent to $\text{mol/m}^3$):
-   Solutes (e.g., `c_SO4`, `c_O2`, `c_H2S_tot`) are in **$\text{mmol / L of porewater}$**.
-   Solids (e.g., `c_FeS`, `c_Fe3`, `c_POC_slow`) are in **$\text{mmol / L of pure solid}$**.
-   `f_<species>`: Net production/consumption reaction rates in **$\text{mol} / (\text{m}^3 \cdot \text{s})$**.
-   `d_<species>` and `d34S_<species>`: Isotope delta values (e.g., `d_SO4`, `d34S_SO4`, `d34S_FeS2`) in **$\text{milli Urey}$** ($\text{mUr}$, relative to reference standards such as VCDT or VPDB).
-   `z`: Depth below sediment-water interface in **meters** ($\text{m}$).
-   `phi` and `w`: Porosity (fraction, dimensionless) and burial velocity ($\text{m/s}$).
    
    Converting to $\mu\text{mol / g}$ (micromoles per gram of dry sediment)

To convert a solid concentration $C_{\text{solid}}$ ($\text{mmol/L of solid} = \mu\text{mol/cm}^3_{\text{solid}}$) to $\mu\text{mol/g}$ of dry sediment, divide by the mineral grain density $\rho_{\text{sed}}$ (typically $2.6\ \text{g/cm}^3$ for siliciclastic sediments): $$C_{\mu\text{mol/g}} = \frac{C_{\text{solid}}}{\rho_{\text{sed}}}$$

    from mantis.diff_lib import solid_conc_to_umol_per_g
    
    # df.c_FeS is in mmol/L of solid; density in g/cm^3
    c_fes_umol_g = solid_conc_to_umol_per_g(df.c_FeS, d=2.6)


### B. Converting to Dry Weight Percent ($\text{wt}\%$)

To convert $C_{\text{solid}}$ to weight percent of dry sediment matrix given molecular weight $M_w$ ($\text{g/mol}$): $$\text{wt}\% = \frac{C_{\text{solid}} \cdot M_w}{\rho_{\text{sed}} \cdot 10^4}$$

In Python:

    from mantis.diff_lib import solid_conc_to_wt_percent
    
    # Example: FeS (Mw = 87.91 g/mol, density = 2.6 g/cm^3)
    fes_wt_pct = solid_conc_to_wt_percent(df.c_FeS, mw=87.91, d=2.6, phi=df.phi)


### Adding measured data

The plot file can specify a second csv file that contains data to compare against. For this to work you need to add the name of the csv file, as well as a mapping table at the beginning of the `plot_layout` file

    # ----  optional comparison against existing data --- #
    comparison_data = "SimpleFe_Du_2023.csv"
    
    # Mapping uses the following scheme:
    # Mantis Name : [name, units, display units]
    species_mapping = { 
        "z": ["depth_in_cm", "cm", "m"],
        "SO4": ["SO4", "mmol/cm^3_pw", "mmol/L"],
        "Fe2_dis": ["TFe", "mmol/cm^3_pw", "umol/L"],
        "Fe2_liq": ["Fe_aq", "mmol/cm^3_pw", "nmol/L"],
        "FeS": ["FeS", "mmol/cm^3_solid", "wt%"],
        "pH": ["pH", "pH", "pH"],
    }

