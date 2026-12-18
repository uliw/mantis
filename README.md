# <img src="https://raw.githubusercontent.com/uliw/mantis/main/mantis.svg" alt="MANTIS Logo" width="20%" style="vertical-align: middle; max-width: 200px; display: inline-block; margin-right: 10px;" align="left" />  A Python framework to solve stiff reaction-transport systems in seconds using a *M*onolithic *A*ssembly of *N*onlinear *T*ransport *I*nteractions *S*olver (MANTIS)

[![Build Status](https://github.com/uliw/mantis/actions/workflows/tests.yml/badge.svg)](https://github.com/uliw/mantis/actions/workflows/tests.yml)
[![Type Checking](https://github.com/uliw/mantis/actions/workflows/typecheck.yml/badge.svg)](https://github.com/uliw/mantis/actions/workflows/typecheck.yml)
[![Documentation Status](https://img.shields.io/readthedocs/mantis-rtm)](https://mantis-rtm.readthedocs.io/en/latest/?badge=latest)
[![PyPI Version](https://img.shields.io/pypi/v/mantis-rtm.svg)](https://pypi.org/project/mantis-rtm/)
[![Conda Version](https://img.shields.io/conda/vn/conda-forge/mantis-rtm.svg)](https://anaconda.org/conda-forge/mantis-rtm)
[![Python Versions](https://img.shields.io/badge/python-3.13%20%7C%203.14%20%7C%203.15-blue.svg)](https://pypi.org/project/mantis-rtm/)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/License-AGPL_3.0--or--later-blue.svg)](https://github.com/uliw/mantis/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24324141.svg)](https://doi.org/10.5281/zenodo.24324141)

Reaction-transport systems involving fast precipitation/dissolution reactions are often extremely stiff. This poses a particular challenge in the marine geosciences, where transport across the spatial extent of the reaction zone often requires centuries to millennia to reach steady state, whereas the reactions often proceed on timescales of seconds. Here I present a  Monolithic Assembly of Nonlinear Transport Interactions Solver (MANTIS), an open-source Python framework that combines an easy-to-read declarative, unit-aware interface for species, reactions, aqueous speciation, and kinetic/equilibrium isotope effects that facilitate rapid model deployment. Unlike general-purpose porous-media reactive-transport codes that assume an immobile solid matrix, MANTIS natively couples mobile solid-phase and solute transport, including bioturbation, non-local bioirrigation, compaction, mixed-phase sorption, and seawater carbonate speciation, within a single declarative, unit-aware interface. While fully coupled (monolithic) diagenetic solvers exist in other programming languages an easy-to-use, isotope-capable Python framework tailored to marine sediment diagenesis has been lacking. MANTIS  assembles the 1-D block-tridiagonal Jacobian directly selecting automatically between a rule-based analytical chemical Jacobian and a vectorized finite-difference chemical Jacobian when nonlinear speciation coupling is present. The governing equations are discretized in space using the finite-volume method and in time with the fully implicit backward Euler method. Each time step is solved with a damped Newton–Raphson scheme using LAPACK's banded LU factorization.  MANTIS uses  pseudo-transient continuation (PTC) that reaches steady state via adaptive time-stepping (allowing Δ𝑡 to grow large as the solution relaxes) until the spatial RMS change falls below a set steady state tolerance. MANTIS solves  reaction networks with less than 20 species and grids smaller than 1500 cells in seconds, with startup times of less than a second. Furthermore, since implicit Newton schemes converge quadratically, steps near steady state typically converge in a single iteration. Using similar grid dimensions and species numbers, MANTIS can advance slowly evolving boundary-forced states, e.g., as sediment module coupled to an ocean biogeochemical model, in milliseconds per update. 

## Current Limitations
While MANTIS provides robust and unconditionally stable solutions for stiff reactive transport, the current release has the following limitations:

1. **Time-Invariant Spatial Mesh**:
   - The spatial grid $z$ is static throughout the simulation. Dynamic grid adaptation, moving boundaries, or expanding domains (e.g., physical sediment column growth over time) are not currently supported.
3. **Time-Invariant Temperature**:
   - The temperature profile of $T(z)$ is steady-state. Dynamic thermal evolution and time-dependent diffusion coefficients or rate constants driven by non-isothermal thermal transients are not currently supported.


## Installation & Documentation 
```
pip install mantis-rtm
mantis_create_examples.py
```

Note that the optional video generation backend requires a working ffmpeg installation, and has not been tested on MacOS or Windows.

Please refer to https://mantis-rtm.readthedocs.io/en/latest for detailed usage instructions.

## Other Python reaction-transport projects 
- https://github.com/usnistgov/fipy
- https://github.com/FiniteVolumeTransportPhenomena/PyFVTool
- https://github.com/pmgbergen/porepy
- https://github.com/stefanmeili/fastfd



## Contributing
Please see [Contribution Guide](CONTRIBUTING.md).

## License
This project is licensed under the AGPL-3.0 License. See the [LICENSE](LICENSE) file for details.

