#!/usr/bin/env python
"""drive_velde_server_minimal.py

Minimal client demonstrating how to connect to a running Mantis server,
send updated boundary conditions, receive the resulting benthic fluxes,
and shut down cleanly.

Run `python run_velde_server.py` in Terminal 1, then run this script in Terminal 2:
    python drive_velde_server_minimal.py
"""

from __future__ import annotations

from mantis import MantisClient

SOCKET_PATH = "/tmp/mantis_velde_server.sock"

SEC_PER_YR = 365.25 * 86400.0
DT_SEC = 1.0 * SEC_PER_YR  # 1-year coupling step
POC_FAST_BASE = (365.25 * 1e-2) / SEC_PER_YR   # mol / (m^2 * s)
POC_SLOW_BASE = (182.625 * 1e-2) / SEC_PER_YR  # mol / (m^2 * s)


def main() -> None:
    # 1. Connect to the Mantis server and perform the initial handshake
    with MantisClient(SOCKET_PATH, timeout=120.0, wait_timeout=30.0) as client:
        hs = client.handshake()
        print("Connected to:", hs["experiment"])
        print("Expects:", hs["waits_for"])
        print("Returns:", hs["returns"])

        # 2. Send a few steps with modified POC fluxes and receive boundary fluxes
        for step_idx, factor in enumerate([1.0, 1.2, 1.5, 1.2, 1.0], start=1):
            resp = client.step(
                DT_SEC,
                [POC_FAST_BASE * factor, POC_SLOW_BASE * factor],
                raw_tuple=True,
            )
            flux_o2, flux_so4, flux_fe2, flux_fes = resp["values"]
            print(
                f"step {step_idx} (factor={factor:.1f}): "
                f"O2={flux_o2:.3e}, SO4={flux_so4:.3e}, "
                f"Fe2={flux_fe2:.3e}, FeS_bot={flux_fes:.3e} mol/(m^2*s)"
            )

        # 3. Shut down the server cleanly
        client.shutdown()


if __name__ == "__main__":
    main()
