

# Examples

Mantis comes with several example models. To install the example models, execute  `mantis_create_examples` which will create the examples directory in your current working directory. 


## Start here

This directory contains a bare-bones example with the main objective to be a simple as possible to demonstrate the Mantis structure and setup. 


## Velde et al. 2016 Iron and Sulfur cycling

The `no_isotopes` directory contains various models that are based on the Velde et al. 2016 paper &ldquo;The Influence of Bioturbation on Iron and Sulphur Cycling in Marine Sediments: A Model Analysis&rdquo; <http://dx.doi.org/10.1007/s10498-016-9301-7>. Their paper describes a model with a huge gamut of reaction rates, steep spatial gradients, and extremely rapid iron-mono-sulfide precipitation. The Mantis results show small differences to the original solution. A closer analysis shows that in order to prevent negative concentrations during explicit ODE integration, Van de Velde & Meysman (2016) multiply kinetic rates by a steep sigmoidal shutoff function:

$$\text{FSAT}(C, K, 5) = \frac{(C/K)^5}{(C/K)^5 + 1}, \qquad C_{\text{lim}} = 10^{-3}\ \text{mmol/L}$$

with `K = 10^-3 mM` on aerobic respiration (`AR`), iron oxidation (`FIO`, `SIO`), and FeS oxidation (`ISO`), and `K = C.lim / 100 = 10^-5 mM` on sulfide oxidation (`CSO`). MANTIS omits `FSAT` and retains unmodified second-order kinetics, leading to small differences only below `~10^-5 mM`:

-   **Dissolved $\text{O}_2$ below the oxic zone (`z >= 0.2 cm`):** Van de Velde&rsquo;s `FSAT(O2, 1e-3, 5)` shuts off `AR`, `CSO`, `FIO`, `SIO`, and `ISO` once $\text{O}_2$ drops below `10^-3 mM`, leaving a trace $\text{O}_2$ tail of `3.6e-4 -> 6.1e-7 mM` down to `10 cm`. Without `FSAT`, MANTIS consumes $\text{O}_2$ cleanly to numerical zero below `~0.3 cm`.
-   **$\text{HS}^-$ and $\text{Fe}^{2+}$ in the oxic surface layer (`z < 0.08 cm`):** Van de Velde&rsquo;s `FSAT` suppresses `CSO` below `10^-5 mM` and `SIO` below `10^-3 mM`, raising surface `HS^-` by `5--7× (=9.9e-7= vs. =1.4e-7 mM= at =0.005 cm=; =6.7e-6= vs. =1.3e-6 mM= at =0.05 cm=) and surface =Fe2_liq= (=4.5e-7= vs. =8.5e-9 mM= at =0.005 cm=), producing a small SWI diffusive efflux (=0.04 umol/(cm^2*yr)= for =HS^-=). Without =FSAT=, MANTIS still predicts a faint =~1e-7–1e-6 mM= surface =HS^-= tail driven physically by the Monod inhibition tail of sulfate reduction at ~O2 = 0.28 mM` (`K_O2 = 1e-3 mM`) and `FeOOH = 301 mM` (`K_FeOOH = 520 umol/cm^3`).

![img](./velde_et_2016.svg "Comparison of the original Velde et al. 2016 model results with the mantis implementation.  The small differences to the original solution that likely a function of the different strategies in the respective solver backends. The original Velde concentration data was kindly supplied by C. Velde (pers. comm. 2026).")

The remaining sub-directories contain derived models that demonstrate several extensions, i.e., how to add irrigation, isotope effects, and carbonate system equations. 


## Du 2023, Iron Speciation

This model shows the Mantis implementation of the iron-speciation model described by Du 2023,  &ldquo;Sedtrace 1.0: a Julia-Based Framework for Generating and Running Reactive-Transport Models of Marine Sediment Diagenesis Specializing in Trace Elements and Isotopes&rdquo; <http://dx.doi.org/10.5194/gmd-16-5865-2023>. This model shows how to implement pH-sensitive reactions without adding the full carbonate system. 

![img](./run_simplefe.svg "Comparison of the Du 2023 iron speciation model results with the Mantis implementation.  Mantis does not explicitly model $\ce{H+}$ and the various carbon species. Rather it uses total alkalinity and dissolved inorganic carbon as state variables and derives pH as a function of TA and DIC. This results in small differences to the $\ce{H+}$ concentration and thus to the concentrations of the pH dependend iron species.")


## Chromatographic Isotope Fractionation

Note: As of Nov. 21<sup>st</sup> 2026, this section and the below example are AI generated and have not yet been reviewed.

The `chromatographic_fractionation` directory demonstrates chromatographic isotope separation during 1D advective-dispersive transport with equilibrium solid-liquid sorption. It models the invasion of dissolved ferrous iron ($\ce{Fe^2+}$, $C_{\text{top}} = 1.0\text{ mmol/L}$, $\delta^{56}\text{Fe} = 0.0\text{ mUr}$ relative to IRMM-014) into a 20 cm iron-free sediment column ($\phi = 0.8$, downward porewater advection $u = 5.0\text{ cm/yr}$, $T = 10^\circ\text{C}$, $t = 0.5\text{ yr}$) undergoing linear equilibrium sorption ($\ce{Fe^2+_{liq} <-> Fe^2+_{sorbed}}$, $f_{\text{dis}} = 0.5$) with an equilibrium fractionation factor $\alpha_{\text{eq}} = 0.998$ for the light companion $\ce{^{54}Fe}$ (corresponding to preferential sorption of $\ce{^{56}Fe}$). Mantis computes the companion dissolved fraction as $f_{\text{dis,54}} = f_{\text{dis}} / (f_{\text{dis}} + \alpha_{\text{eq}}(1 - f_{\text{dis}})) \approx 0.5005 > f_{\text{dis}}$, giving $\ce{^{54}Fe}$ lower retardation ($R_{54} < R_{\text{bulk}}$) in both advection and molecular diffusion. Consequently, $\ce{^{54}Fe}$ outpaces $\ce{^{56}Fe}$ along the invading front: the front midpoint ($C_{\text{total}} = 0.5\text{ mmol/L}$) advances to $z = 5.55\text{ cm}$, a constant equilibrium offset ($\delta^{56}\text{Fe}_{\text{liq}} \approx -1.07\text{ mUr}$, $\delta^{56}\text{Fe}_{\text{sorbed}} \approx +1.06\text{ mUr}$ near $z = 0$) is maintained between phases, and $\delta^{56}\text{Fe}_{\text{total}}$ drops progressively to $-4.28\text{ mUr}$ ($\delta^{56}\text{Fe}_{\text{liq}} = -5.34\text{ mUr}$) toward the leading edge ($z = 19.95\text{ cm}$), agreeing within 0.16% (concentrations) and 0.36%&ndash;0.59% ($\delta^{56}\text{Fe}$) with the analytical Ogata-Banks retarded advection-dispersion solution.

![img](./run_chromatographic_fractionation.svg "Comparison of the Mantis chromatographic isotope fractionation simulation (solid/dashed lines) against the analytical Ogata-Banks retarded advection-dispersion solution (dotted lines) after 0.5 yr. Top: Total, dissolved, and sorbed $\ce{Fe^2+}$ concentration profiles across the 20 cm column. Bottom: $\delta^{56}\text{Fe}$ (mUr IRMM-014) of total, dissolved, and sorbed iron, showing the constant equilibrium offset between dissolved and sorbed phases and the progressive negative chromatographic excursion toward the leading edge of the invading front.")


## Luff  and Wallmann 2003   Carbonate Precipitation

This directory contains the Mantis implementation of the carbonate dissolution/precipitation model by Luff and Wallman 2003, &ldquo;Fluid Flow, Methane Fluxes, Carbonate Precipitation and Biogeochemical Turnover in Gas Hydrate-Bearing Sediments At Hydrate Ridge, Cascadia Margin: Numerical Modeling and Mass Balances&rdquo;,  <http://dx.doi.org/10.1016/S0016-7037(03)00127-3>. Implementing this model proved difficult, as Luff et al. did not publish data tables with their model results. Further, their results  represent a transient stage, rather than a steady state solution. We thus plotted the Mantis results against the measured interstitial water data as published by Luff and Wallmann. Visual comparison with Fig 2 in Luff and Wallman suggests, however, a good match for the $\ce{Ca^2+}$, $\ce{NH_4+}$ , $\ce{PO4}$, and $\ce{SO4^2-}$ concentration profiles.   

![img](./luff_measured_vs_modeled.svg "Comparison of the interstitial water data reported by Luff and Wallmann 2003, and the Mantis results. Visual comparison with Fig. 2 in  Luff and Wallmann 2003 suggests that the Mantis matches the original modeled data quite well. Note that the interstitial water data is not in equilibrium and that the model represents an transient stage. See discussion in Luff and Wallmann 2003.")


## Dale et al. (2008) Bioenergetic Model

The `dale_2008` directory demonstrates MANTIS&rsquo;s native Jin&ndash;Bethke bioenergetic-kinetic reaction framework (see Tutorial 5), modeling coupled thermodynamic potential factors ($F_T$), activity corrections, and microbial energy thresholds in marine sediments.


## Velde Server Mode (External Process Coupling)

The `velde_with_server` directory provides a two-terminal lock-step coupling example using MANTIS&rsquo;s Unix domain socket IPC server and `MantisClient` (see Tutorial 2), driving time-varying organic carbon boundary fluxes and returning substep-averaged interfacial fluxes.

