#!/usr/bin/env python
"""run_velde_server.py

Van de Velde et al. (2016) Sediment Diagenesis Model in Mantis Server Mode.

Runs the model to steady state, then listens on a Unix domain socket for
lock-step updates to organic matter delivery (`POC_fast` and `POC_slow` top
boundary fluxes) and returns benthic/burial fluxes (`O2`, `SO4`, `Fe2_total`, `FeS`).

Usage:
------
    python run_velde_server.py
    python run_velde_server.py --socket /tmp/mantis_velde_server.sock

Copyright (C), 2026 - Ulrich G. Wortmann (GPLv3+)
"""

from mantis import DiageneticModel

if __name__ == "__main__":
    model = DiageneticModel(
        reactions="reactions.py",
        constants="kinetic_constants_fast.py",
        layout="plot_layout.py",
    )

    model.configure(
        grid_setup=[
            ["0 cm", "0.1 cm", "0.05 mm", "0.05 mm"],
            ["0.1 cm", "4.0 cm", "0.05 mm", "0.05 mm"],
            ["4.0 cm", "100 cm", "0.05 mm", "1 cm"],
        ],
        t_end="2 kyr",
        dt_max=" 1 yr",
        # video_dt="2 yrs",
        temp=[10.0, 10.0],
        salinity=35.0,
        pressure=1.013,
        w="0.2 cm/yr",
        phi=0.8,
        isotopes=False,
        bioturbation={
            "BT0": "4 cm^2/year",
            "depth": "7.6 cm",
            "attenuation": "2 cm",
            "solutes": False,
        },
        save_report=False,
        server_mode=True,
        server_waits_for_steady_state=True,
        server_waits_for=["species.POC_fast.bc_top", "species.POC_slow.bc_top"],
        server_returns=[
            "top.flux.O2",
            "top.flux.SO4",
            "top.flux.Fe2_total",
            "bottom.flux.FeS",
        ],
        server_socket="/tmp/mantis_velde_server.sock",
    )

    model.parse_cli_args()
    result = model.run()

    result.save_csv()
    result.save_state()
    result.plot_summary(outfile="velde_with_server.svg")
