#!/usr/bin/env python3
"""Run Dale et al. (2008) Station S13 bioenergetic AOM/SMTZ reaction-transport model."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from mantis import DiageneticModel

HERE = Path(__file__).resolve().parent


def run_dale_2008():
    """Configure and run the Dale et al. (2008) Station S13 simulation."""
    model = DiageneticModel(
        species=HERE / "species.py",
        reactions=HERE / "reactions.py",
        constants=HERE / "kinetic_constants.py",
        # equations=HERE / "equations.py",
        layout=HERE / "plot_layout.py",
    )
    model.configure(
        temp=4.35,             # 277.5 K
        salinity=34.5,         # PSU
        pressure=40.0,         # ~391 m Skagerrak water depth at Station S13 (bar)
        pH=7.38,               # Constant biologically neutral pH (Dale et al., 2008, Sec. 3.2)
        activity_model="b_dot",
        thermodynamics_file=HERE / "thermo_dale.py",
        w="0.5 cm/yr",         # Surface sedimentation rate v_0 at z = 0 (Dale et al., 2008, Table 2c)
        phi={
            "top": 0.50,
            "bottom": 0.39,
            "decay": 1.0 / 0.9,  # attpor = 0.009 cm^-1 -> 0.9 m^-1 -> z_decay = 1.111 m
        },
        bioirrigation={
            "BI0": "4.0 /yr",
            "depth": 1.0 / 6.8,  # kirr = 0.068 cm^-1 -> 6.8 m^-1
            "profile": "exponential",
        },
        bioturbation=0.0,
        max_depth="2.0 m",
        grid_setup=[
            [0.0, 0.5, 0.005, 0.01],
            [0.5, 2.0, 0.01, 0.04],
        ],
        t_end="2 kyr",
        dt_init="0.01 yr",
        dt_max="10 yr",
        use_live_plot=False,
        generate_report=True,
    )
    res = model.run()
    res.save_csv()
    res.save_state()
    res.plot_summary(outfile=str(HERE / "dale_2008_s13.png"))
    so4 = np.asarray(res.c["SO4"].value)
    ch4 = np.asarray(res.c["CH4"].value)
    h2s = np.asarray(res.c["H2S_tot"].value)
    print(f"Dale 2008 S13 completed: z_max={res.z[-1]:.2f} m, "
          f"SO4_bot={so4[-1]:.3f} mM, CH4_top={ch4[0] * 1e3:.3f} uM, H2S_max={h2s.max():.3f} mM")
    return res


if __name__ == "__main__":
    run_dale_2008()
