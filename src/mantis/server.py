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

"""IPC server and client for lock-step coupling of Mantis with external processes."""

from __future__ import annotations

import contextlib
import json
import math
import socket
import stat
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import InputFileError, UnitParseError
from .live_plot_lib import parse_time_to_seconds

_UREG = None


def _get_ureg():
    global _UREG
    if _UREG is None:
        import pint

        _UREG = pint.UnitRegistry()
    return _UREG


class ServerValidationError(ValueError):
    """Non-fatal validation error raised when an external client sends invalid input."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class ServerInputSpec:
    """Validated specification of one dynamic input parameter in ``server_waits_for``."""

    raw: str
    kind: str  # "bc_top" | "bc_bot" | "bc_top_delta" | "bc_bot_delta" | "param"
    species: str | None = None
    param: str | None = None
    delta_key: str | None = None
    bc_side: str | None = None  # "top" | "bot"


@dataclass(frozen=True)
class ServerReturnSpec:
    """Validated specification of one output value in ``server_returns``."""

    raw: str
    kind: str  # "top_flux" | "bottom_flux" | "top_conc" | "bottom_conc"
    species: str


def _resolve_species_name(token: str, available_species: Sequence[str], *, context: str) -> str:
    """Resolve a species name exactly, or case-insensitively when unique."""
    if token in available_species:
        return token
    matches = [s for s in available_species if s.lower() == token.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise InputFileError(
            f"Ambiguous species name '{token}' in {context}; matches {matches}.",
            context=context,
        )
    raise InputFileError(
        f"Unknown species '{token}' in {context}. Available transported species: {list(available_species)}.",
        context=context,
    )


def _resolve_delta_key(token: str, iso_stds: dict[str, Any] | None, *, context: str) -> str:
    """Resolve an isotope delta key (e.g. 'd34S') against configured isotope standards."""
    stds = iso_stds or {}
    if token in stds:
        return token
    matches = [k for k in stds if k.lower() == token.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise InputFileError(
            f"Ambiguous isotope delta key '{token}' in {context}; matches {matches}.",
            context=context,
        )
    raise InputFileError(
        f"Unknown isotope delta key '{token}' in {context}. Available isotope standards: {list(stds.keys())}.",
        context=context,
    )


def _validate_delta_companion(
    species: str,
    delta_key: str,
    species_defs: dict[str, Any] | None,
    species_transport: Sequence[str],
    *,
    raw: str,
) -> None:
    """Ensure ``species`` has an active transported isotope companion for ``delta_key``."""
    s_defs = species_defs or {}
    for comp_name, comp_meta in s_defs.items():
        if (
            isinstance(comp_meta, dict)
            and comp_meta.get("isotope_of") == species
            and comp_meta.get("isotope_standard") == delta_key
            and comp_name in species_transport
        ):
            return
    raise InputFileError(
        f"Selector '{raw}' requires an active transported isotope companion of '{species}' "
        f"using standard '{delta_key}'.",
        context="server_waits_for",
    )


def parse_server_waits_for(
    waits_for: Sequence[str] | None,
    species_transport: Sequence[str],
    bc_map: dict[str, Any],
    species_defs: dict[str, Any] | None = None,
    iso_stds: dict[str, Any] | None = None,
) -> list[ServerInputSpec]:
    """Parse and validate ``server_waits_for`` selector strings."""
    if waits_for is None:
        return []
    if not isinstance(waits_for, (list, tuple)):
        raise InputFileError(
            f"'server_waits_for' must be a list or tuple of selector strings. Got: {type(waits_for).__name__}.",
            context="server_waits_for",
        )

    specs: list[ServerInputSpec] = []
    for item in waits_for:
        if not isinstance(item, str) or not item.strip():
            raise InputFileError(
                f"Each entry in 'server_waits_for' must be a non-empty string. Got: {item!r}.",
                context="server_waits_for",
            )
        raw = item.strip()
        parts = [p.strip() for p in raw.split(".")]
        low_parts = [p.lower() for p in parts]

        spec: ServerInputSpec | None = None
        if low_parts in (["w"], ["model", "w"], ["configure", "w"], ["model", "configure", "w"]):
            spec = ServerInputSpec(raw=raw, kind="param", param="w")
        elif low_parts in (["phi"], ["model", "phi"], ["configure", "phi"], ["model", "configure", "phi"]):
            spec = ServerInputSpec(raw=raw, kind="param", param="phi")
        elif low_parts[0] == "species" and len(parts) in (3, 4):
            sp_name = _resolve_species_name(parts[1], species_transport, context="server_waits_for")
            side_tok = low_parts[2]
            if side_tok == "bc_top":
                bc_side = "top"
            elif side_tok in ("bc_bot", "bc_bottom"):
                bc_side = "bot"
            else:
                raise InputFileError(
                    f"Invalid boundary selector '{parts[2]}' in '{raw}'. Expected 'bc_top' or 'bc_bot'.",
                    context="server_waits_for",
                )
            if len(parts) == 3:
                spec = ServerInputSpec(
                    raw=raw,
                    kind=f"bc_{bc_side}",
                    species=sp_name,
                    bc_side=bc_side,
                )
            else:
                delta_key = _resolve_delta_key(parts[3], iso_stds, context="server_waits_for")
                _validate_delta_companion(sp_name, delta_key, species_defs, species_transport, raw=raw)
                spec = ServerInputSpec(
                    raw=raw,
                    kind=f"bc_{bc_side}_delta",
                    species=sp_name,
                    delta_key=delta_key,
                    bc_side=bc_side,
                )
        elif low_parts[0] in ("top", "bottom", "bot") and len(parts) in (3, 4) and low_parts[1] == "bc":
            bc_side = "top" if low_parts[0] == "top" else "bot"
            sp_name = _resolve_species_name(parts[2], species_transport, context="server_waits_for")
            if len(parts) == 3:
                spec = ServerInputSpec(
                    raw=raw,
                    kind=f"bc_{bc_side}",
                    species=sp_name,
                    bc_side=bc_side,
                )
            else:
                delta_key = _resolve_delta_key(parts[3], iso_stds, context="server_waits_for")
                _validate_delta_companion(sp_name, delta_key, species_defs, species_transport, raw=raw)
                spec = ServerInputSpec(
                    raw=raw,
                    kind=f"bc_{bc_side}_delta",
                    species=sp_name,
                    delta_key=delta_key,
                    bc_side=bc_side,
                )
        else:
            raise InputFileError(
                f"Unrecognized 'server_waits_for' selector '{raw}'. Supported forms: "
                "'species.<SP>.bc_top', 'species.<SP>.bc_bot', 'top.bc.<SP>', 'bottom.bc.<SP>', "
                "or '<...>.<delta_key>'.",
                context="server_waits_for",
            )

        if spec.species is not None and spec.species not in bc_map:
            raise InputFileError(
                f"Species '{spec.species}' referenced by '{raw}' has no boundary condition entry in bc_map.",
                context="server_waits_for",
            )
        specs.append(spec)

    return specs


def parse_server_returns(
    returns: Sequence[str] | None,
    species_transport: Sequence[str],
) -> list[ServerReturnSpec]:
    """Parse and validate ``server_returns`` selector strings."""
    if returns is None:
        return []
    if not isinstance(returns, (list, tuple)):
        raise InputFileError(
            f"'server_returns' must be None or a list/tuple of selector strings. Got: {type(returns).__name__}.",
            context="server_returns",
        )

    specs: list[ServerReturnSpec] = []
    for item in returns:
        if not isinstance(item, str) or not item.strip():
            raise InputFileError(
                f"Each entry in 'server_returns' must be a non-empty string. Got: {item!r}.",
                context="server_returns",
            )
        raw = item.strip()
        parts = [p.strip() for p in raw.split(".")]
        low_parts = [p.lower() for p in parts]

        if len(parts) != 3 or low_parts[0] not in ("top", "bottom", "bot") or low_parts[1] not in ("flux", "conc"):
            raise InputFileError(
                f"Invalid 'server_returns' selector '{raw}'. Expected 'top.flux.<SP>', "
                "'bottom.flux.<SP>', 'top.conc.<SP>', or 'bottom.conc.<SP>'.",
                context="server_returns",
            )

        side = "top" if low_parts[0] == "top" else "bottom"
        metric = low_parts[1]
        sp_name = _resolve_species_name(parts[2], species_transport, context="server_returns")
        specs.append(ServerReturnSpec(raw=raw, kind=f"{side}_{metric}", species=sp_name))

    return specs


def _parse_bc_scalar_value(raw_val: Any, bc_type: str, spec: ServerInputSpec) -> float:
    """Parse and validate one incoming value according to its boundary condition type."""
    if isinstance(raw_val, bool) or raw_val is None:
        raise ServerValidationError(
            "invalid_value",
            f"Value for '{spec.raw}' must be a finite number or unit string, got {raw_val!r}.",
        )

    val: float
    if isinstance(raw_val, (int, float)):
        val = float(raw_val)
    elif isinstance(raw_val, str):
        s_val = raw_val.strip()
        if not s_val:
            raise ServerValidationError("invalid_value", f"Empty string value for '{spec.raw}'.")
        try:
            val = float(s_val)
        except ValueError:
            ureg = _get_ureg()
            try:
                q_val = ureg.Quantity(s_val)
                if bc_type in ("Dirichlet", "dissolved"):
                    val = float(q_val.to("mol/m^3").magnitude)
                elif bc_type in ("Robin", "particulate"):
                    val = float(q_val.to("mol/(m^2 * second)").magnitude)
                elif bc_type == "Neumann":
                    val = float(q_val.to("mol/m^4").magnitude)
                elif bc_type == "delta":
                    val = float(q_val.to("dimensionless").magnitude) * 1000.0 if "permil" in s_val.lower() else float(q_val.to("dimensionless").magnitude)
                else:
                    raise ServerValidationError("invalid_bc_type", f"Unsupported BC type '{bc_type}' for '{spec.raw}'.")
            except ServerValidationError:
                raise
            except Exception as exc:
                raise ServerValidationError(
                    "invalid_unit",
                    f"Failed to parse value '{raw_val}' for '{spec.raw}' ({bc_type}): {exc}",
                ) from exc
    else:
        raise ServerValidationError(
            "invalid_value",
            f"Value for '{spec.raw}' must be a number or string, got {type(raw_val).__name__}.",
        )

    if not math.isfinite(val):
        raise ServerValidationError(
            "non_finite_value",
            f"Value for '{spec.raw}' must be finite, got {val}.",
        )

    if bc_type in ("Dirichlet", "dissolved") and val < 0.0:
        raise ServerValidationError(
            "negative_concentration",
            f"Dirichlet boundary value for '{spec.raw}' cannot be negative (got {val}).",
        )

    return val


def _parse_param_value(raw_val: Any, spec: ServerInputSpec, *, num_cells: int | None = None) -> Any:
    """Parse and validate a model parameter update (e.g. ``w`` or ``phi``)."""
    if spec.param == "w":
        if isinstance(raw_val, bool) or raw_val is None:
            raise ServerValidationError(
                "invalid_value",
                f"Value for '{spec.raw}' must be a finite velocity or unit string, got {raw_val!r}.",
            )
        if isinstance(raw_val, (int, float)):
            val = float(raw_val)
        elif isinstance(raw_val, str):
            s_val = raw_val.strip()
            if not s_val:
                raise ServerValidationError("invalid_value", f"Empty string value for '{spec.raw}'.")
            try:
                val = float(s_val)
            except ValueError:
                ureg = _get_ureg()
                try:
                    val = float(ureg.Quantity(s_val).to("m/s").magnitude)
                except Exception as exc:
                    raise ServerValidationError(
                        "invalid_unit",
                        f"Failed to parse velocity '{raw_val}' for '{spec.raw}': {exc}",
                    ) from exc
        else:
            raise ServerValidationError(
                "invalid_value",
                f"Value for '{spec.raw}' must be numeric or unit string, got {type(raw_val).__name__}.",
            )
        if not math.isfinite(val) or val < 0.0:
            raise ServerValidationError(
                "invalid_sedimentation_rate",
                f"Sedimentation rate '{spec.raw}' must be finite and >= 0, got {val}.",
            )
        return val

    if spec.param == "phi":
        if not isinstance(raw_val, (list, tuple)) or len(raw_val) == 0:
            raise ServerValidationError(
                "invalid_phi",
                f"Porosity '{spec.raw}' must be a non-empty list of floats in (0, 1).",
            )
        if num_cells is not None and len(raw_val) != num_cells:
            raise ServerValidationError(
                "invalid_phi",
                f"Porosity '{spec.raw}' length {len(raw_val)} does not match grid size ({num_cells}).",
            )
        phi_list: list[float] = []
        for idx, elem in enumerate(raw_val):
            if isinstance(elem, bool) or not isinstance(elem, (int, float)):
                raise ServerValidationError(
                    "invalid_phi",
                    f"Porosity '{spec.raw}[{idx}]' must be numeric, got {elem!r}.",
                )
            f_elem = float(elem)
            if not math.isfinite(f_elem) or f_elem <= 0.0 or f_elem >= 1.0:
                raise ServerValidationError(
                    "invalid_phi",
                    f"Porosity '{spec.raw}[{idx}]' must lie strictly in (0, 1), got {f_elem}.",
                )
            phi_list.append(f_elem)
        return phi_list

    raise ServerValidationError("unsupported_input", f"Unsupported parameter '{spec.param}' for '{spec.raw}'.")


def validate_step_payload(
    payload: Any,
    input_specs: Sequence[ServerInputSpec],
    bc_map: dict[str, Any],
    *,
    num_cells: int | None = None,
) -> tuple[float, list[Any]]:
    """Validate an incoming step message (tuple/list or dict) and convert units to SI."""
    if isinstance(payload, (list, tuple)):
        if len(payload) != 1 + len(input_specs):
            raise ServerValidationError(
                "invalid_arity",
                f"Expected {1 + len(input_specs)} items [dt, ...] matching server_waits_for={len(input_specs)}, "
                f"got {len(payload)}.",
            )
        raw_dt = payload[0]
        raw_values = list(payload[1:])
    elif isinstance(payload, dict):
        if "dt" not in payload:
            raise ServerValidationError("missing_dt", "Step request is missing required field 'dt'.")
        raw_dt = payload["dt"]
        raw_values = payload.get("values", [])
        if not isinstance(raw_values, (list, tuple)):
            raise ServerValidationError(
                "invalid_values",
                f"Step field 'values' must be a list, got {type(raw_values).__name__}.",
            )
        if len(raw_values) != len(input_specs):
            raise ServerValidationError(
                "invalid_arity",
                f"Expected {len(input_specs)} update values matching server_waits_for, got {len(raw_values)}.",
            )
    else:
        raise ServerValidationError(
            "invalid_payload",
            f"Step request must be a JSON array [dt, ...] or object, got {type(payload).__name__}.",
        )

    if isinstance(raw_dt, bool) or raw_dt is None:
        raise ServerValidationError("invalid_dt", f"'dt' must be a positive number or time string, got {raw_dt!r}.")
    if isinstance(raw_dt, (int, float)):
        dt_sec = float(raw_dt)
    elif isinstance(raw_dt, str):
        try:
            parsed_dt = parse_time_to_seconds(raw_dt)
        except UnitParseError as exc:
            raise ServerValidationError("invalid_dt", str(exc)) from exc
        if parsed_dt is None:
            raise ServerValidationError("invalid_dt", f"'dt' cannot be None/empty (got {raw_dt!r}).")
        dt_sec = float(parsed_dt)
    else:
        raise ServerValidationError(
            "invalid_dt",
            f"'dt' must be a positive number or time string, got {type(raw_dt).__name__}.",
        )

    if not math.isfinite(dt_sec) or dt_sec <= 0.0:
        raise ServerValidationError("invalid_dt", f"'dt' must be finite and > 0, got {dt_sec}.")

    parsed_values: list[Any] = []
    for spec, raw_val in zip(input_specs, raw_values, strict=False):
        if spec.kind == "param":
            parsed_values.append(_parse_param_value(raw_val, spec, num_cells=num_cells))
            continue
        if spec.species is None:
            raise ServerValidationError("invalid_spec", f"Missing species for '{spec.raw}'.")
        if spec.kind == "bc_top":
            bc_type = str(bc_map[spec.species].get("type", "Dirichlet"))
        elif spec.kind == "bc_bot":
            bc_type = str(bc_map[spec.species].get("bot_type", "Neumann"))
        elif spec.kind in ("bc_top_delta", "bc_bot_delta"):
            bc_type = "delta"
        else:
            raise ServerValidationError("unsupported_input", f"Unsupported input kind '{spec.kind}' for '{spec.raw}'.")

        parsed_values.append(_parse_bc_scalar_value(raw_val, bc_type, spec))

    return dt_sec, parsed_values


class MantisServer:
    """Line-delimited JSON server over a Linux Unix domain stream socket."""

    def __init__(self, socket_path: str | Path, timeout: float | None = None) -> None:
        self.socket_path = Path(socket_path)
        self.timeout = timeout
        self._listen_sock: socket.socket | None = None
        self._conn: socket.socket | None = None
        self._rfile: Any = None
        self._wfile: Any = None

    def start(self) -> None:
        """Bind and start listening on the Unix domain socket."""
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.is_symlink():
            self.socket_path.unlink()
        elif self.socket_path.exists():
            mode = self.socket_path.lstat().st_mode
            if stat.S_ISSOCK(mode):
                self.socket_path.unlink()
            else:
                raise OSError(f"Refusing to overwrite non-socket file at {self.socket_path}")

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(str(self.socket_path))
            sock.listen(1)
        except Exception:
            sock.close()
            raise
        self._listen_sock = sock

    def accept(self) -> None:
        """Block until a single external client connects."""
        if self._listen_sock is None:
            raise RuntimeError("Server socket is not started.")
        conn, _ = self._listen_sock.accept()
        if self.timeout is not None:
            conn.settimeout(self.timeout)
        self._conn = conn
        self._rfile = conn.makefile("r", encoding="utf-8", newline="\n")
        self._wfile = conn.makefile("w", encoding="utf-8", newline="\n")

    def recv_request(self) -> Any | None:
        """Read one NDJSON request from the connected client. Returns None on EOF."""
        if self._rfile is None:
            return None
        while True:
            line = self._rfile.readline()
            if line == "":
                return None
            stripped = line.strip()
            if not stripped:
                continue
            try:
                return json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ServerValidationError("invalid_json", f"Malformed JSON request: {exc}") from exc

    def send_response(self, obj: dict[str, Any]) -> None:
        """Write one NDJSON response line and flush immediately."""
        if self._wfile is None:
            raise RuntimeError("No connected client stream.")
        self._wfile.write(json.dumps(obj) + "\n")
        self._wfile.flush()

    def close(self) -> None:
        """Close streams/sockets and remove the Unix socket file."""
        for handle in (self._wfile, self._rfile, self._conn, self._listen_sock):
            if handle is not None:
                with contextlib.suppress(OSError):
                    handle.close()
        self._wfile = None
        self._rfile = None
        self._conn = None
        self._listen_sock = None

        try:
            if self.socket_path.is_symlink() or (
                self.socket_path.exists() and stat.S_ISSOCK(self.socket_path.lstat().st_mode)
            ):
                self.socket_path.unlink()
        except OSError:
            pass


class MantisClient:
    """Minimal stdlib-only NDJSON client for communicating with a Mantis server."""

    def __init__(
        self,
        socket_path: str | Path = "/tmp/mantis_server.sock",
        timeout: float | None = None,
        wait_timeout: float = 0.0,
    ) -> None:
        self.socket_path = Path(socket_path)
        self.timeout = timeout
        self.wait_timeout = float(wait_timeout)
        self._sock: socket.socket | None = None
        self._rfile: Any = None
        self._wfile: Any = None

    def connect(self) -> MantisClient:
        """Connect to the Mantis Unix domain socket (polling up to ``wait_timeout`` if > 0)."""
        if self.wait_timeout > 0.0:
            deadline = time.perf_counter() + self.wait_timeout
            while not self.socket_path.exists():
                if time.perf_counter() >= deadline:
                    raise TimeoutError(
                        f"Timed out after {self.wait_timeout:.1f}s waiting for Mantis socket: {self.socket_path}"
                    )
                time.sleep(0.02)

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            if self.timeout is not None:
                sock.settimeout(self.timeout)
            sock.connect(str(self.socket_path))
        except Exception:
            sock.close()
            raise
        self._sock = sock
        self._rfile = sock.makefile("r", encoding="utf-8", newline="\n")
        self._wfile = sock.makefile("w", encoding="utf-8", newline="\n")
        return self

    def __enter__(self) -> MantisClient:
        """Connect to the Mantis server socket and return ``self``."""
        return self.connect()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Close the client socket connection on context exit."""
        self.close()

    def _request(self, payload: Any) -> dict[str, Any]:
        if self._wfile is None or self._rfile is None:
            raise RuntimeError("MantisClient is not connected.")
        self._wfile.write(json.dumps(payload) + "\n")
        self._wfile.flush()
        line = self._rfile.readline()
        if not line:
            raise ConnectionError("Mantis server closed the connection unexpectedly.")
        return json.loads(line)

    def handshake(self) -> dict[str, Any]:
        """Request server metadata and verify protocol readiness."""
        return self._request({"cmd": "handshake"})

    def step(
        self,
        dt: float | str,
        values: Sequence[float | str] = (),
        *,
        raw_tuple: bool = False,
    ) -> dict[str, Any]:
        """Advance Mantis by ``dt`` with updated parameter values and return requested outputs."""
        if raw_tuple:
            return self._request([dt, *values])
        return self._request({"cmd": "step", "dt": dt, "values": list(values)})

    def get_state(self, species: Sequence[str] | None = None) -> dict[str, Any]:
        """Query current return metrics and optional species depth profiles without advancing time."""
        req: dict[str, Any] = {"cmd": "get_state"}
        if species is not None:
            req["species"] = list(species)
        return self._request(req)

    def save_state(self, path: str | Path | None = None) -> dict[str, Any]:
        """Ask the server to save a state checkpoint ``.npz`` file."""
        req: dict[str, Any] = {"cmd": "save_state"}
        if path is not None:
            req["path"] = str(path)
        return self._request(req)

    def shutdown(self) -> dict[str, Any]:
        """Request clean server shutdown and close the client connection."""
        resp = self._request({"cmd": "shutdown"})
        self.close()
        return resp

    def close(self) -> None:
        """Close open socket streams."""
        for handle in (self._wfile, self._rfile, self._sock):
            if handle is not None:
                with contextlib.suppress(OSError):
                    handle.close()
        self._wfile = None
        self._rfile = None
        self._sock = None


__all__ = [
    "MantisClient",
    "MantisServer",
    "ServerInputSpec",
    "ServerReturnSpec",
    "ServerValidationError",
    "parse_server_returns",
    "parse_server_waits_for",
    "validate_step_payload",
]
