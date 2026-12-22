# Mantis-RTM: A Python library for reaction-transport modeling
#
# Copyright (C), 2026 - Ulrich G. Wortmann
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or (at
# your option) any later version.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Real-time plotting and bounded asynchronous video frame queue utilities."""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import queue
import signal
import sys
import time
from multiprocessing.process import BaseProcess
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    pass


def parse_time_to_seconds(val: Any) -> float | None:
    """Parse a time expression into seconds (float).

    Supports Pint Quantity, string expressions (e.g. '1 year', '10 days'),
    numeric seconds (int, float), or None.
    """
    if val is None:
        return None
    if isinstance(val, str) and val.strip().lower() in ("none", "false", ""):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if hasattr(val, "to") and hasattr(val, "magnitude"):
        try:
            return float(val.to("seconds").magnitude)
        except Exception as exc:
            from mantis.errors import UnitParseError

            raise UnitParseError(
                f"Invalid time unit in '{val}' (expected time unit, e.g. 's', 'yr', 'kyr'): {exc}",
                context="video_dt",
            ) from exc
    if isinstance(val, str):
        import pint
        ureg = pint.UnitRegistry()
        try:
            return float(ureg.Quantity(val).to("seconds").magnitude)
        except Exception as exc:
            from mantis.errors import UnitParseError

            raise UnitParseError(
                f"Invalid time unit in '{val}' (expected time unit, e.g. 's', 'yr', 'kyr'): {exc}",
                context="video_dt",
            ) from exc
    return float(val)


class BoundedVideoQueue:
    """Process-safe bounded queue with backpressure for video encoding.

    Capacity defaults to ``maxsize=20``. When full (``count >= maxsize``),
    :meth:`put` blocks in a condition wait (waking at least every 0.2 s) and
    resumes as soon as occupancy drops below ``maxsize``. Consumers call
    ``notify_all()`` proactively once occupancy drops to ``<= resume_threshold``
    (defaults to 10).
    """

    def __init__(
        self,
        maxsize: int = 20,
        resume_threshold: int = 10,
        ctx: mp.context.BaseContext | None = None,
    ):
        if ctx is None:
            ctx = mp.get_context("spawn")
        self.ctx = ctx
        self.maxsize = maxsize
        self.resume_threshold = resume_threshold
        self._queue = ctx.Queue()
        self._lock = ctx.Lock()
        self._cond = ctx.Condition(self._lock)
        self._count = ctx.Value("i", 0)
        self._stop_event = ctx.Event()

    def put(self, item: Any, block: bool = True, timeout: float | None = None) -> bool:
        """Put an item into the queue with bounded backpressure.

        When the queue is full (``count >= maxsize``), blocks using a condition
        wait (polling every 0.2 s) and enqueues as soon as occupancy drops below
        ``maxsize`` (or immediately when notified at ``<= resume_threshold``).
        Sentinel item ``None`` bypasses the occupancy check so shutdown never
        deadlocks.
        """
        if item is None:
            self._queue.put(None)
            return True

        start_time = time.time()
        with self._cond:
            while self._count.value >= self.maxsize:
                if self._stop_event.is_set():
                    return False
                if not block:
                    raise queue.Full
                if timeout is not None:
                    remaining = timeout - (time.time() - start_time)
                    if remaining <= 0:
                        raise queue.Full
                    wait_time = min(0.2, remaining)
                else:
                    wait_time = 0.2
                self._cond.wait(timeout=wait_time)
                if self._stop_event.is_set():
                    return False

            self._queue.put(item)
            self._count.value += 1
            return True

    def put_nowait(self, item: Any) -> bool:
        """Put an item into the queue without blocking."""
        return self.put(item, block=False)

    def get(self, block: bool = True, timeout: float | None = None) -> Any:
        """Get an item from the queue and decrement occupancy.

        If occupancy drops to ``<= resume_threshold``, wakes waiting producers.
        """
        item = self._queue.get(block=block, timeout=timeout)
        if item is not None:
            with self._cond:
                self._count.value = max(0, self._count.value - 1)
                if self._count.value <= self.resume_threshold:
                    self._cond.notify_all()
        return item

    def get_nowait(self) -> Any:
        """Get an item from the queue without blocking."""
        return self.get(block=False)

    def qsize(self) -> int:
        """Return the approximate number of queued items."""
        with self._lock:
            return self._count.value

    def empty(self) -> bool:
        """Return ``True`` if the queue contains no items."""
        with self._lock:
            return self._count.value == 0

    def full(self) -> bool:
        """Return ``True`` if occupancy is at or above ``maxsize``."""
        with self._lock:
            return self._count.value >= self.maxsize

    def stop(self) -> None:
        """Signal queue to unblock any waiting producers."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()

    def cancel_join_thread(self) -> None:
        """Cancel joining the underlying queue's background feeder thread."""
        with contextlib.suppress(Exception):
            self._queue.cancel_join_thread()

    def close(self) -> None:
        """Stop waiting producers and close the underlying queue."""
        self.stop()
        try:
            self._queue.cancel_join_thread()
            self._queue.close()
        except Exception:
            pass


class LivePlotter:
    """Manage real-time plotting or parallel video rendering in background processes.

    When ``video_path`` is provided with ``gui=False``, delegates frame
    rendering and encoding to :class:`~mantis.parallel_video.ParallelVideoManager`;
    otherwise spawns a single background plotting process fed by a bounded queue.
    """

    def __init__(
        self,
        layout_path: str,
        display_length: float,
        measured_data_path: str | None = None,
        output_path: str | None = None,
        video_path: str | None = None,
        fps: int = 15,
        title: str | None = None,
        gui: bool = False,
        report_step: int = 1,
        max_queue_size: int = 100,
        resume_threshold: int = 50,
        video_dpi: int = 120,
        video_workers: int | None = None,
    ):
        self.layout_path = layout_path
        self.display_length = display_length
        self.measured_data_path = measured_data_path
        self.output_path = output_path
        self.video_path = video_path
        self.fps = fps
        self.codec = "libopenh264"
        self.gui = gui
        self.report_step = report_step
        self.max_queue_size = max_queue_size
        self.resume_threshold = resume_threshold
        self.video_dpi = video_dpi
        self.video_workers = video_workers
        self.title = title

        if self.video_path and not self.gui:
            from mantis.parallel_video import ParallelVideoManager

            self._backend: ParallelVideoManager | None = ParallelVideoManager(
                layout_path=self.layout_path,
                display_length=self.display_length,
                video_path=self.video_path,
                measured_data_path=self.measured_data_path,
                fps=self.fps,
                video_dpi=self.video_dpi,
                video_workers=self.video_workers,
                max_queue_size=self.max_queue_size,
                resume_threshold=self.resume_threshold,
            )
            self._queue = None
            self._ctx = None
        else:
            self._backend = None
            # Use 'spawn' to avoid inheriting PETSc/MPI signal handlers and state
            self._ctx = mp.get_context("spawn")
            self._queue = BoundedVideoQueue(
                maxsize=max_queue_size,
                resume_threshold=resume_threshold,
                ctx=self._ctx,
            )
        self._process: BaseProcess | None = None

    @property
    def queue(self) -> Any:
        """Queue used by the solver to submit plot or video frame snapshots."""
        if self._backend is not None:
            return self._backend.queue
        return self._queue

    def start(self) -> None:
        """Launch the background plotting process / parallel video pipeline."""
        if self._backend is not None:
            self._backend.start()
        elif self._ctx is not None:
            self._process = self._ctx.Process(target=self._run_plot_loop, daemon=False)
            self._process.start()

    def stop(self) -> None:
        """Stop the background plotting process / parallel video pipeline."""
        if self._backend is not None:
            self._backend.stop()
            if (
                self.output_path
                and hasattr(self._backend.queue, "last_snapshot")
                and self._backend.queue.last_snapshot
            ):
                try:
                    import mantis.plot_data_new as plot_data_new

                    data, title = self._backend.queue.last_snapshot
                    df = pd.DataFrame(data)
                    plt_desc = plot_data_new.load_layout_from_file(
                        df, self.layout_path, self.measured_data_path
                    )
                    print(f"[LivePlotter] Saving final plot to {self.output_path}", flush=True)
                    plot_data_new.plot(
                        df,
                        self.display_length,
                        outfile=self.output_path,
                        show=False,
                        plot_description=plt_desc,
                        measured_data_path=self.measured_data_path,
                        keep_open=False,
                        title=title or self.title,
                    )
                except Exception as e:
                    print(f"[LivePlotter] Failed to save final plot: {e}", flush=True)
            return

        if self._process and self._process.is_alive():
            if self._queue is not None:
                import contextlib

                with contextlib.suppress(Exception):
                    self._queue.put(None, timeout=2)  # Sentinel for exit
            self._process.join(timeout=15)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=2)
        # Prevent Python atexit from hanging on queue flush thread
        if self._queue is not None:
            try:
                self._queue.cancel_join_thread()
                self._queue.close()
            except Exception:
                pass

    def _run_plot_loop(self) -> None:
        """Run the event loop inside the background plotting process."""
        import os

        # Cache parent PID so we can detect if parent process dies
        parent_pid = os.getppid()

        # Establish a new process group for the child process.
        # This prevents Ctrl-C (SIGINT) sent to the parent's terminal process group
        # from propagating to the child process and its spawned ffmpeg subprocess.
        try:
            os.setpgrp()
        except OSError as e:
            print(f"[LivePlotter] Failed to set process group: {e}", flush=True)

        # Ignore SIGINT (Ctrl-C) in child process to allow clean parent-initiated shutdown
        if hasattr(signal, "SIGINT"):
            signal.signal(signal.SIGINT, signal.SIG_IGN)

        # Handle SIGTERM cleanly to avoid PETSc signal handler dumping MPI_Abort
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))

        # Reset signal handlers to default to avoid PETSc's SIGPIPE handling
        if hasattr(signal, "SIGPIPE"):
            signal.signal(signal.SIGPIPE, signal.SIG_DFL)

        import matplotlib

        if self.gui:
            matplotlib.use("TkAgg")
        else:
            matplotlib.use("Agg")
        from matplotlib.animation import FFMpegWriter

        import mantis.plot_data_new as plot_data_new

        # Re-assert clean SIGTERM handler after imports in case libraries modified it
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))

        print(
            f"[LivePlotter] Child process starting. video_path={self.video_path}",
            flush=True,
        )

        fig: Any = None
        ax_objects: Any = None
        last_df: Any = None
        plt_desc: Any = None
        writer: Any = None
        last_title: str | None = None

        print(
            f"[LivePlotter] Background process started (Animation: {self.video_path is not None})."
        )

        try:

            def process_data_item(data_item) -> bool:
                """Process a single data item and return True if the loop should stop."""
                nonlocal fig, ax_objects, last_df, plt_desc, writer, last_title
                if data_item is None:
                    print("[LivePlotter] Termination signal received.")
                    if fig and last_df is not None and self.output_path:
                        print(f"[LivePlotter] Saving final plot to {self.output_path}")
                        plot_data_new.plot(
                            last_df,
                            self.display_length,
                            outfile=self.output_path,
                            show=False,
                            fig_handle=fig,
                            plot_description=plt_desc,
                            measured_data_path=self.measured_data_path,
                            keep_open=True,
                            title=last_title or self.title,
                        )
                    return True

                data, title = data_item
                last_title = title
                df = pd.DataFrame(data)
                last_df = df

                try:
                    plt_desc = plot_data_new.load_layout_from_file(df, self.layout_path, self.measured_data_path)
                    outfile_path = None
                    if fig is None:
                        fig, ax_objects = plot_data_new.plot(
                            df,
                            self.display_length,
                            outfile=outfile_path,
                            show=False,
                            plot_description=plt_desc,
                            measured_data_path=self.measured_data_path,
                            keep_open=True,
                            title=title or self.title,
                        )
                    else:
                        plot_data_new.plot(
                            df,
                            self.display_length,
                            outfile=outfile_path,
                            show=False,
                            fig_handle=fig,
                            plot_description=plt_desc,
                            measured_data_path=self.measured_data_path,
                            keep_open=True,
                            title=title or self.title,
                        )
                except Exception as e:
                    if "invalid command name" not in str(e):
                        print(f"[LivePlotter] Plot update error: {e}")
                    fig = None

                if fig:
                    if writer is None and self.video_path:
                        print(
                            f"[LivePlotter] Initializing FFMpegWriter for {self.video_path}...",
                            flush=True,
                        )
                        try:
                            writer = FFMpegWriter(
                                fps=self.fps,
                                metadata=dict(artist="LivePlotter"),
                            )
                        except Exception as e:
                            print(
                                f"[LivePlotter] Failed to initialize FFMpegWriter: {e}. Falling back to GUI.",
                                flush=True,
                            )
                            writer = None

                    if writer and self.video_path:
                        if not hasattr(writer, "_saving"):
                            print(
                                f"[LivePlotter] Setting up writer for {self.video_path}...",
                                flush=True,
                            )
                            writer.setup(fig, str(self.video_path), dpi=300)
                            writer._saving = True
                        try:
                            writer.grab_frame()
                        except Exception as ge:
                            print(f"[LivePlotter] Grab frame error: {ge}", flush=True)

                    if self.gui:
                        try:
                            # Only setup GUI if not in video mode
                            plt.ion()
                            fig.canvas.draw()
                            fig.canvas.flush_events()
                        except Exception as e:
                            print(f"[LivePlotter] Draw error: {e}")
                            fig = None
                        plt.pause(0.01)
                return False

            while True:
                if self._queue is None:
                    break
                try:
                    data_item = self._queue.get(timeout=0.1)
                    if process_data_item(data_item):
                        break
                except queue.Empty:
                    if fig and not writer:
                        plt.pause(0.01)
                    # Check if parent process has died
                    if os.getppid() != parent_pid:
                        print("[LivePlotter] Parent process died. Exiting.")
                        break
                    continue
                except Exception as e:
                    print(f"[LivePlotter] Loop error: {e}")
                    break

        except KeyboardInterrupt:
            pass
        finally:
            if writer and hasattr(writer, "_saving"):
                print("[LivePlotter] Finishing writer...", flush=True)
                writer.finish()
                print("[LivePlotter] Writer finished.", flush=True)
            if not self.video_path:
                plt.ioff()
            plt.close("all")
            print("[LivePlotter] Background process exiting.")


def capture_state(
    mp_params: Any,
    c: Any,
    k: Any,
    species_list: list[str],
    z: Any,
    D_mol: Any,
    diagenetic_reactions: Any,
    equilibrium_reactions: Any,
    current_dt: float,
) -> dict[str, np.ndarray]:
    """Capture the current state of the model as a dictionary of numpy arrays."""
    from . import diff_lib

    # 1. Capture current rates in the main thread (thread-safe snap)
    diff_lib.update_all_species(c, mp_params)

    c_numpy = diff_lib.data_container(
        {s: diff_lib.ArrayProxy(val.value if hasattr(val, "value") else val) for s, val in c.items()}
    )
    mp_numpy = diff_lib.data_container(mp_params)
    phi_val = mp_params.phi.value if hasattr(mp_params.phi, "value") else mp_params.phi
    mp_numpy.phi = diff_lib.ArrayProxy(phi_val)
    f_final, RATES = diagenetic_reactions(mp_numpy, c_numpy, k, diff_lib.data_container())
    f_final, RATES = equilibrium_reactions(mp_params, c, k, f_final, RATES, current_dt)

    # 2. Snapshot values (numpy arrays)
    def snap(obj):
        if hasattr(obj, "value"):
            return obj.value.copy()
        if hasattr(obj, "copy"):
            return obj.copy()
        return obj

    data = {"z": z.copy()}

    species_defs = getattr(mp_params, "species_defs", None) or getattr(mp_params, "species", None)
    if isinstance(species_defs, dict):
        all_species = list(species_defs.keys())
    else:
        all_species = list(species_list)

    # Collect concentrations and rates across all defined species
    for species_name in all_species:
        if hasattr(c, species_name):
            data[f"c_{species_name}"] = snap(getattr(c, species_name))
        res_tuple = getattr(f_final, species_name, None)
        if res_tuple is not None and hasattr(res_tuple, "__len__") and len(res_tuple) > 2 and res_tuple[2] is not None:
            data[f"f_{species_name}"] = snap(res_tuple[2])
        elif f"c_{species_name}" in data:
            data[f"f_{species_name}"] = np.zeros(len(z))

    # Capture process-specific rates dynamically
    for key in f_final:
        if key not in all_species:
            res_tuple = getattr(f_final, key)
            if res_tuple is not None and hasattr(res_tuple, "__len__") and len(res_tuple) > 2:
                data[f"f_{key}"] = snap(res_tuple[2])

    # Diffusion coefficients
    for d_name, d_val in D_mol.items():
        key = f"D_{d_name}" if (d_name in all_species or d_name in species_list) else d_name
        data[key] = snap(d_val)

    # Isotopes: dynamically calculate delta values for all companions
    phi_val = data.get("phi", getattr(mp_params, "phi", None))
    species_defs = getattr(mp_params, "species_defs", None) or getattr(mp_params, "species", None)
    iso_stds = getattr(mp_params, "isotope_standards", {})

    if isinstance(species_defs, dict):
        from mantis.chemistry import get_element_stoichiometry

        for base, meta in species_defs.items():
            iso_dict = meta.get("isotopes")
            if not iso_dict or not isinstance(iso_dict, dict):
                continue

            if f"c_{base}" not in data:
                continue

            for iso, iso_ref in iso_dict.items():
                if f"c_{iso}" not in data:
                    continue
                c_iso = data[f"c_{iso}"]

                # Resolve standard key
                std_key = iso_ref if iso_ref in iso_stds else None
                if not std_key:
                    for k_std, v_std in iso_stds.items():
                        if isinstance(v_std, dict) and v_std.get("element") == iso_ref:
                            std_key = k_std
                            break
                if not std_key or std_key not in iso_stds or "ratio" not in iso_stds[std_key]:
                    raise ValueError(
                        f"[MANTIS ERROR] Standard '{iso_ref}' with a valid 'ratio' is not defined in isotope_standards in species.py."
                    )
                std_ratio = float(iso_stds[std_key]["ratio"])
                std_elem = iso_stds[std_key].get("element") if isinstance(iso_stds[std_key], dict) else None
                stoich = get_element_stoichiometry(meta, std_elem or (iso_ref if isinstance(iso_ref, str) else None))
                tot = data[f"c_{base}"] * stoich
                thresh = diff_lib.get_species_delta_threshold(base, mp=mp_params, phi=phi_val)
                delta_val = diff_lib.get_delta(tot, c_iso, std_ratio, threshold=thresh)

                col_name = f"{std_key}_{base}"
                data[col_name] = delta_val
                data[f"d_{base}"] = delta_val
                if "delta_name" in meta:
                    data[meta["delta_name"]] = delta_val
    else:
        for base in species_list:
            for iso in [f"{base}_32", f"{base}_iso"]:
                if f"c_{base}" in data and f"c_{iso}" in data:
                    tot = data[f"c_{base}"]
                    c_iso = data[f"c_{iso}"]
                    thresh = diff_lib.get_species_delta_threshold(base, mp=mp_params, phi=phi_val)
                    if (
                        hasattr(mp_params, "isotope_standards")
                        and "S" in mp_params.isotope_standards
                        and isinstance(mp_params.isotope_standards["S"], dict)
                        and "ratio" in mp_params.isotope_standards["S"]
                    ):
                        r_std = float(mp_params.isotope_standards["S"]["ratio"])
                    elif hasattr(mp_params, "VCDT"):
                        r_std = float(mp_params.VCDT)
                    else:
                        raise ValueError(
                            "[MANTIS ERROR] Standard ratio for 'S' is not defined in isotope_standards or mp.VCDT."
                        )
                    delta_val = diff_lib.get_delta(tot, c_iso, r_std, threshold=thresh)
                    data[f"d_{base}"] = delta_val
                    data[f"d34S_{base}"] = delta_val

    # 4. Carbonate system speciation diagnostics
    if hasattr(c, "TA") and hasattr(c, "DIC"):
        diff_lib.compute_carbonate_speciation(c, mp_params)

        def _gv(x: Any) -> Any:
            return x.value if hasattr(x, "value") else x
        data["pH"] = _gv(c.pH)
        data["c_CO3"] = _gv(c.CO3)
        data["c_HCO3"] = _gv(c.HCO3)
        data["c_CO2"] = _gv(c.CO2)
        if "c_Ca2" in data and hasattr(mp_params, "Ksp_calcite"):
            ksp_val = np.asarray(mp_params.Ksp_calcite, dtype=np.float64)
            data["Omega_calcite"] = (data["c_Ca2"] * data["c_CO3"]) / (ksp_val + 1e-30)

    # 5. Composite solids (e.g. Total CaCO3 = Calcite + Aragonite)
    if "c_Calcite" in data and "c_Aragonite" in data:
        data["c_CaCO3"] = data["c_Calcite"] + data["c_Aragonite"]
        if "f_Calcite" in data and "f_Aragonite" in data:
            data["f_CaCO3"] = data["f_Calcite"] + data["f_Aragonite"]

    phi_raw = mp_params.phi.value if hasattr(mp_params.phi, "value") else mp_params.phi
    phi_arr = np.asarray(phi_raw, dtype=np.float64)
    data["phi"] = phi_arr if phi_arr.ndim > 0 and len(phi_arr) == len(z) else np.full(len(z), float(phi_arr))

    w_raw = mp_params.w.value if hasattr(mp_params.w, "value") else mp_params.w
    w_arr = np.asarray(w_raw, dtype=np.float64)
    data["w"] = w_arr if w_arr.ndim > 0 and len(w_arr) == len(z) else np.full(len(z), float(w_arr))

    return data


def write_to_queue_async(
    plot_queue: Any,
    mp_params: Any,
    c: Any,
    k: Any,
    species_list: list[str],
    z: Any,
    D_mol: Any,
    diagenetic_reactions: Any,
    equilibrium_reactions: Any,
    current_dt: float,
    title: str,
) -> None:
    """Capture model state and enqueue a frame snapshot onto ``plot_queue``.

    If ``plot_queue`` is a :class:`BoundedVideoQueue` and full, ``put()`` waits
    (polling at most every 0.2 s) until occupancy drops below ``maxsize`` (or is
    notified at ``<= resume_threshold``). Exceptions raised by ``plot_queue.put``
    are suppressed.
    """
    data = capture_state(
        mp_params, c, k, species_list, z, D_mol, diagenetic_reactions, equilibrium_reactions, current_dt
    )

    with contextlib.suppress(Exception):
        plot_queue.put((data, title))


def save_final_pdf(
    mp: Any,
    c: Any,
    k: Any,
    species_list_full: list[str],
    z: np.ndarray,
    D_mol: Any,
    diagenetic_reactions: Any,
    equilibrium_reactions: Any,
    outfile: str | None = None,
) -> str | None:
    """Produce a static final PDF plot of the model state."""
    import mantis.plot_data_new as plot_data_new

    if outfile is None:
        outfile = f"{mp.plot_name}.pdf"

    layout_file = getattr(mp, "layout_file", "plot_layout.py")
    display_length = getattr(mp, "display_length", 2)
    measured_data_path = getattr(mp, "measured_data_path", None)

    try:
        final_data = capture_state(
            mp,
            c,
            k,
            species_list_full,
            z,
            D_mol,
            diagenetic_reactions,
            equilibrium_reactions,
            current_dt=0.0,
        )
        final_df = pd.DataFrame(final_data)
        plt_desc = plot_data_new.load_layout_from_file(final_df, layout_file, measured_data_path)
        plot_data_new.plot(
            final_df,
            display_length,
            outfile=outfile,
            show=False,
            plot_description=plt_desc,
            measured_data_path=measured_data_path,
        )
        print(f"[Parent] Saved final PDF plot: {outfile}", flush=True)
        return outfile
    except Exception as e:
        print(f"[Parent] Warning: Could not save final PDF plot ({outfile}): {e}", flush=True)
        return None
