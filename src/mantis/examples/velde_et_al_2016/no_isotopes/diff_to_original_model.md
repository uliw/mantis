# Differences Between MANTIS `no_isotopes` and Van de Velde & Meysman (2016)

With matching domain length (`L = 10 cm`), solid-only bioturbation (`"solutes": False`), `Fe2_total` porewater-basis partitioning (`K.FIS = 696.8`), sulfide speciation (`100% HS^-`), and kinetic/stoichiometric parameters (`04_info.txt`), MANTIS reproduces the Van de Velde & Meysman (2016) reference output (`velde_bt04_d6.csv`, simulation `04 CSFe Steady Db~xL=6 KFIS=696`) to **< 0.2% depth-weighted NME** for every redox and iron/sulfur species. Only two minor differences remain:

## 1. Sub-micromolar tails (`< 10^-5 mM`): Van de Velde `FSAT` numerical shutoff

To prevent negative concentrations during explicit ODE integration, Van de Velde & Meysman (2016) multiply kinetic rates by a steep sigmoidal shutoff function:

$$\text{FSAT}(C, K, 5) = \frac{(C/K)^5}{(C/K)^5 + 1}, \qquad C_{\text{lim}} = 10^{-3}\ \text{mmol/L}$$

with `K = 10^-3 mM` on aerobic respiration (`AR`), iron oxidation (`FIO`, `SIO`), and FeS oxidation (`ISO`), and `K = C.lim / 100 = 10^-5 mM` on sulfide oxidation (`CSO`). MANTIS omits `FSAT` and retains unmodified second-order kinetics, leading to small differences only below `~10^-5 mM`:

- **Dissolved $\text{O}_2$ below the oxic zone (`z >= 0.2 cm`):** Van de Velde's `FSAT(O2, 1e-3, 5)` shuts off `AR`, `CSO`, `FIO`, `SIO`, and `ISO` once $\text{O}_2$ drops below `10^-3 mM`, leaving a trace $\text{O}_2$ tail of `3.6e-4 -> 6.1e-7 mM` down to `10 cm`. Without `FSAT`, MANTIS consumes $\text{O}_2$ cleanly to numerical zero below `~0.3 cm`.
- **$\text{HS}^-$ and $\text{Fe}^{2+}$ in the oxic surface layer (`z < 0.08 cm`):** Van de Velde's `FSAT` suppresses `CSO` below `10^-5 mM` and `SIO` below `10^-3 mM`, raising surface `HS^-` by ~5–7× (`9.9e-7` vs. `1.4e-7 mM` at `0.005 cm`; `6.7e-6` vs. `1.3e-6 mM` at `0.05 cm`) and surface `Fe2_liq` (`4.5e-7` vs. `8.5e-9 mM` at `0.005 cm`), producing a small SWI diffusive efflux (`0.04 umol/(cm^2*yr)` for `HS^-`). Without `FSAT`, MANTIS still predicts a faint `~1e-7–1e-6 mM` surface `HS^-` tail driven physically by the Monod inhibition tail of sulfate reduction at `O2 = 0.28 mM` (`K_O2 = 1e-3 mM`) and `FeOOH = 301 mM` (`K_FeOOH = 520 umol/cm^3`).

## 2. `POC_slow` concentration (`1.84%` NME; `457.7` vs. `446.6 umol/cm^3` at `9.9 cm`)

Van de Velde & Meysman (2016) normalize their three organic-matter mineralization fractions (`a.f + f.f + s.f = 1`) so 100% of `Cmin = (1 - phi)*(k_f*POC_f + k_s*POC_s)` is degraded at every depth. MANTIS uses standard unnormalized sequential Monod inhibition (`L_O2 + I_O2*L_Fe3 + I_O2*I_Fe3*L_SO4`) with `K_SO4 = 0.9 mM` and no methanogenesis sink, leaving `1 - SO4/(SO4 + 0.9) ≈ 3.5%` of total mineralization unconsumed in the sulfate-reduction zone (`SO4 = 25–28 mM`). Because `POC_slow` is imposed via a constant top Robin flux, this slightly elevates `POC_slow` uniformly (+10 to +26 `umol/cm^3`) while having negligible effect on major porewater and mineral profiles.

## Summary Comparison (`run_velde_fast.csv` vs. `velde_bt04_d6.csv`, 0–10 cm)

| Species | Depth-Weighted NME | Max Abs. Diff | Reference Max |
| :--- | :---: | :---: | :---: |
| `O2` | 0.013% | `3.05e-3` | `0.275 mmol/L` |
| `SO4` | 0.005% | `4.76e-3` | `28.24 mmol/L` |
| `HS` | 0.052% | `1.27e-3` | `0.647 mmol/L` |
| `Fe2_liq` | 0.165% | `1.11e-3` | `0.119 mmol/L` |
| `Fe3` (`FeOOH`) | 0.026% | `0.506` | `300.7 umol/cm^3` |
| `FeS` | 0.113% | `0.702` | `299.6 umol/cm^3` |
| `POC_fast` | 0.127% | `2.08` | `283.1 umol/cm^3` |
| `POC_slow` | 1.836% | `26.34` | `1322.1 umol/cm^3` |
