# Van de Velde et al. (2016) with Mantis Server Mode

This example demonstrates coupling an external process to Mantis using the
`velde_et_al_2016/no_isotopes` sediment diagenesis model.

- **`run_velde_server.py`**: Declarative Mantis configuration with
  `server_mode=True` and `server_waits_for_steady_state=True`. Runs to steady
  state, then waits for lock-step updates to `POC_fast` and `POC_slow` top
  fluxes and returns fluxes for `O2`, `SO4`, `Fe2_total`, and `FeS`.
- **`drive_velde_server.py`**: External driver script using `MantisClient`
  that applies a 1000-year sinusoidal ($\pm 50\%$) organic matter delivery cycle
  followed by 100 years at baseline delivery (`dt = 2 yr`, 550 steps total),
  logs per-step update times, and saves `velde_server_timeseries.csv`.

## Running in Two Terminals

Terminal 1 (start the Mantis model server):

```bash
cd src/mantis/examples/velde_with_server
python run_velde_server.py
```

Terminal 2 (start the external driver):

```bash
cd src/mantis/examples/velde_with_server
python drive_velde_server.py
```

You can override the Unix socket path on the model side via `--socket <path>`
(or `--server-socket <path>`, or `MANTIS_SERVER_SOCKET`).
