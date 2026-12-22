# Mantis-RTM: A Python library for reaction-transport modeling.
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
#
# Thermodynamic database, T/P interpolation, and reaction Delta G_r^0 calculation.

"""Bioenergetic reaction thermodynamics and Gibbs free energy calculations."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator

from mantis.chemistry import ChemicalFormula, parse_formula
from mantis.data.amend_shock_2001 import TEMPERATURES_C, THERMODYNAMIC_SPECIES
from mantis.errors import FilePathError, InputFileError, MissingDefinitionError

# Universal gas constant in kJ / (mol * K)
R_GAS_KJ = 8.31446261815324e-3


def p_sat_bar(temp_c: float | np.ndarray) -> float | np.ndarray:
    """Return H2O liquid-vapor saturation pressure P_SAT in bar for T in Celsius.

    For T <= 100 C, returns 1.01325 bar (1 atm). For 100 < T <= 220 C, uses an
    Antoine-type fit matching Amend & Shock (2001) (1.70 bar at 115 C, 4.76 bar
    at 150 C, 15.54 bar at 200 C).
    """
    t = np.asarray(temp_c, dtype=np.float64)
    # Antoine equation for water (100-200 C): log10(P_mmHg) = 8.14019 - 1810.94 / (244.485 + T)
    p_mmhg = 10.0 ** (8.14019 - 1810.94 / (244.485 + t))
    p_bar_ant = p_mmhg * (1.01325 / 760.0)
    res = np.where(t <= 100.0, 1.01325, p_bar_ant)
    return float(res) if np.ndim(temp_c) == 0 else res


def _formula_key(chem: ChemicalFormula, phase: str) -> tuple[tuple[tuple[str, float], ...], float, str]:
    elems = tuple(sorted((el, round(cnt, 9)) for el, cnt in chem.elements.items() if abs(cnt) > 1e-12))
    norm_phase = "liquid" if phase in ("liquid", "aqueous", "aq") else phase
    return elems, round(chem.charge, 9), norm_phase


@dataclass
class ThermoEntry:
    """Thermodynamic data entry for a single chemical species."""

    name: str
    formula: str
    phase: str
    temps_c: tuple[float, ...]
    dGf0_kJ_mol: tuple[float, ...]
    V0_cm3_mol: float = 0.0
    aliases: tuple[str, ...] = ()
    _interp: PchipInterpolator | None = None

    def eval_dGf0(self, temp_c: float | np.ndarray, pressure_bar: float | np.ndarray = 1.01325) -> float | np.ndarray:
        """Evaluate apparent standard molal Gibbs free energy of formation (kJ/mol) at (T, P)."""
        t_arr = np.asarray(temp_c, dtype=np.float64)
        if len(self.dGf0_kJ_mol) == 1:
            g_sat = np.full_like(t_arr, float(self.dGf0_kJ_mol[0]), dtype=np.float64)
        else:
            if self._interp is None:
                self._interp = PchipInterpolator(
                    np.asarray(self.temps_c, dtype=np.float64),
                    np.asarray(self.dGf0_kJ_mol, dtype=np.float64),
                    extrapolate=False,
                )
            t_min, t_max = self.temps_c[0], self.temps_c[-1]
            # Clamp/linearly extrapolate slightly below t_min (e.g. 0 C marine sediments)
            g_sat = self._interp(np.clip(t_arr, t_min, t_max))
            if np.any(t_arr < t_min):
                slope_low = (self.dGf0_kJ_mol[1] - self.dGf0_kJ_mol[0]) / (self.temps_c[1] - self.temps_c[0])
                g_sat = np.where(t_arr < t_min, self.dGf0_kJ_mol[0] + slope_low * (t_arr - t_min), g_sat)
            if np.any(t_arr > t_max):
                slope_high = (self.dGf0_kJ_mol[-1] - self.dGf0_kJ_mol[-2]) / (self.temps_c[-1] - self.temps_c[-2])
                g_sat = np.where(t_arr > t_max, self.dGf0_kJ_mol[-1] + slope_high * (t_arr - t_max), g_sat)

        # Pressure correction: 1 cm^3 * bar / mol = 1e-4 kJ / mol
        if abs(self.V0_cm3_mol) > 1e-12:
            p_arr = np.asarray(pressure_bar, dtype=np.float64)
            psat = p_sat_bar(t_arr)
            dp = np.maximum(p_arr - psat, 0.0) if np.all(t_arr <= 100.0) else (p_arr - psat)
            g_tp = g_sat + 1.0e-4 * self.V0_cm3_mol * dp
        else:
            g_tp = g_sat

        return float(g_tp) if np.ndim(temp_c) == 0 and np.ndim(pressure_bar) == 0 else g_tp


def _load_user_thermo_dict(path: Path) -> tuple[tuple[float, ...], dict[str, dict[str, Any]]]:
    """Load a user-provided thermodynamic file (.py dict or .json)."""
    p = Path(path)
    if not p.exists():
        raise FilePathError(f"Thermodynamics file not found: {p}", file_path=p)

    if p.suffix.lower() == ".py":
        spec = importlib.util.spec_from_file_location("user_thermo_mod", p)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load thermodynamics module from {p}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        temps = tuple(float(t) for t in getattr(mod, "TEMPERATURES_C", TEMPERATURES_C))
        for attr in ("THERMODYNAMIC_SPECIES", "thermodynamic_data", "dGf0", "species_thermo"):
            if hasattr(mod, attr) and isinstance(getattr(mod, attr), dict):
                return temps, dict(getattr(mod, attr))
        raise InputFileError(
            f"Thermodynamics Python file {p} must define a 'THERMODYNAMIC_SPECIES' or 'thermodynamic_data' dict.",
            file_path=p,
        )
    elif p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise InputFileError(f"Thermodynamics JSON file {p} must be a JSON object.", file_path=p)
        temps = tuple(float(t) for t in data.get("TEMPERATURES_C", TEMPERATURES_C))
        sp_dict = data.get("THERMODYNAMIC_SPECIES") or data.get("species") or data
        if not isinstance(sp_dict, dict):
            raise InputFileError(f"Thermodynamics JSON file {p} must map species names to entries.", file_path=p)
        return temps, dict(sp_dict)
    else:
        raise InputFileError(
            f"Unsupported thermodynamics file format '{p.suffix}'. Expected .py or .json.",
            file_path=p,
        )


class ThermodynamicDatabase:
    """Registry of species standard Gibbs free energies of formation with T and P support."""

    def __init__(self, user_file: str | Path | None = None) -> None:
        self.entries: dict[str, ThermoEntry] = {}
        self._alias_map: dict[str, str] = {}
        self._formula_map: dict[tuple[tuple[tuple[str, float], ...], float, str], str] = {}

        self._register_dict(TEMPERATURES_C, THERMODYNAMIC_SPECIES)
        if user_file is not None:
            u_temps, u_dict = _load_user_thermo_dict(Path(user_file))
            self._register_dict(u_temps, u_dict)

    def _register_dict(self, default_temps: tuple[float, ...], raw_dict: dict[str, Any]) -> None:
        for name, meta in raw_dict.items():
            if isinstance(meta, (int, float)):
                # Shorthand: {"MySpecies": -123.4} -> constant dGf0 at all T
                entry = ThermoEntry(
                    name=name,
                    formula=name,
                    phase="liquid",
                    temps_c=(25.0,),
                    dGf0_kJ_mol=(float(meta),),
                )
            elif isinstance(meta, dict):
                vals = meta.get("dGf0_kJ_mol", meta.get("dGf0"))
                if vals is None:
                    raise InputFileError(f"Thermodynamic entry '{name}' missing 'dGf0_kJ_mol' / 'dGf0'.")
                temps: tuple[float, ...]
                d_vals: tuple[float, ...]
                if isinstance(vals, (int, float)):
                    temps = (25.0,)
                    d_vals = (float(vals),)
                elif isinstance(vals, dict):
                    pairs = sorted((float(t), float(g)) for t, g in vals.items())
                    temps = tuple(t for t, _ in pairs)
                    d_vals = tuple(g for _, g in pairs)
                else:
                    d_vals = tuple(float(x) for x in vals)
                    temps = tuple(float(t) for t in meta.get("temperatures_c", default_temps))
                    if len(temps) != len(d_vals):
                        raise InputFileError(
                            f"Thermodynamic entry '{name}' has {len(d_vals)} dGf0 values but {len(temps)} temperatures."
                        )

                formula = str(meta.get("formula", name))
                phase = str(meta.get("phase", "liquid"))
                v0_raw = meta.get("V0_cm3_mol", meta.get("V0", 0.0))
                v0 = float(v0_raw) if v0_raw is not None else 0.0
                aliases = tuple(str(a) for a in meta.get("aliases", ()))
                entry = ThermoEntry(
                    name=name,
                    formula=formula,
                    phase=phase,
                    temps_c=temps,
                    dGf0_kJ_mol=d_vals,
                    V0_cm3_mol=v0,
                    aliases=aliases,
                )
            else:
                raise InputFileError(f"Invalid thermodynamic entry for '{name}': {type(meta).__name__}.")

            self.entries[name] = entry
            self._alias_map[name] = name
            self._alias_map[name.lower()] = name
            for al in entry.aliases:
                self._alias_map[al] = name
                self._alias_map[al.lower()] = name

            try:
                chem = parse_formula(entry.formula)
                fkey = _formula_key(chem, entry.phase)
                self._formula_map[fkey] = name
            except Exception:
                pass

    def resolve_species(
        self,
        sp_name: str,
        species_defs: dict[str, Any] | None = None,
    ) -> ThermoEntry:
        """Resolve a Mantis species name or formula to a ThermoEntry."""
        sp_meta = (species_defs or {}).get(sp_name, {})
        if isinstance(sp_meta, dict):
            # 1. Explicit inline dGf0 on species definition
            if "dGf0" in sp_meta or "dGf0_kJ_mol" in sp_meta:
                val = sp_meta.get("dGf0_kJ_mol", sp_meta.get("dGf0"))
                phase = str(sp_meta.get("phase", "liquid"))
                formula = str(sp_meta.get("formula", sp_name))
                v0_raw = sp_meta.get("V0_cm3_mol", sp_meta.get("V0", 0.0))
                v0 = float(v0_raw) if v0_raw is not None else 0.0
                if isinstance(val, (int, float)):
                    return ThermoEntry(sp_name, formula, phase, (25.0,), (float(val),), v0)
                if isinstance(val, dict):
                    pairs = sorted((float(t), float(g)) for t, g in val.items())
                    return ThermoEntry(sp_name, formula, phase, tuple(t for t, _ in pairs), tuple(g for _, g in pairs), v0)
                if val is None:
                    raise InputFileError(f"Species '{sp_name}' has None for dGf0.")
                d_vals = tuple(float(x) for x in val)
                return ThermoEntry(sp_name, formula, phase, TEMPERATURES_C[: len(d_vals)], d_vals, v0)

            # 2. Explicit thermodynamic_species mapping (e.g. POC_fast -> Acetate-)
            if "thermodynamic_species" in sp_meta:
                target = str(sp_meta["thermodynamic_species"])
                return self.resolve_species(target, species_defs=None)

        # 3. Direct name or alias match
        if sp_name in self._alias_map:
            return self.entries[self._alias_map[sp_name]]
        if sp_name.lower() in self._alias_map:
            return self.entries[self._alias_map[sp_name.lower()]]

        # 4. Formula + phase match from species_defs or sp_name itself
        phase = str(sp_meta.get("phase", "liquid")) if isinstance(sp_meta, dict) else "liquid"
        formula_candidate = str(sp_meta.get("formula", sp_name)) if isinstance(sp_meta, dict) else sp_name
        try:
            chem = parse_formula(formula_candidate)
            fkey = _formula_key(chem, phase)
            if fkey in self._formula_map:
                return self.entries[self._formula_map[fkey]]
        except Exception:
            pass

        raise MissingDefinitionError(
            f"Species '{sp_name}' has no thermodynamic data in the built-in Amend & Shock (2001) "
            f"database or user thermodynamics file. Add 'thermodynamic_species' or 'dGf0' to its "
            f"definition in species.py, provide a custom thermodynamics_file, or specify 'dGr0' in "
            f"the reaction's 'bioenergetics' dict."
        )

    def get_dGf0(
        self,
        sp_name: str,
        temp_c: float | np.ndarray,
        pressure_bar: float | np.ndarray = 1.01325,
        species_defs: dict[str, Any] | None = None,
    ) -> float | np.ndarray:
        """Return apparent standard molal Gibbs free energy of formation (kJ/mol) at (T, P)."""
        entry = self.resolve_species(sp_name, species_defs=species_defs)
        return entry.eval_dGf0(temp_c, pressure_bar=pressure_bar)

    def compute_reaction_dGr0(
        self,
        reactants: list[tuple[float, str]],
        products: list[tuple[float, str]],
        temp_c: float | np.ndarray,
        pressure_bar: float | np.ndarray = 1.01325,
        species_defs: dict[str, Any] | None = None,
        implied_h2o: float | None = None,
    ) -> float | np.ndarray:
        """Compute standard reaction Gibbs free energy Delta_G_r^0(T, P) in kJ/mol."""
        total: float | np.ndarray = 0.0
        has_explicit_h2o = False
        for coeff, sp in products:
            if sp in ("H2O", "H2O(l)"):
                has_explicit_h2o = True
            total = total + float(coeff) * self.get_dGf0(sp, temp_c, pressure_bar, species_defs)
        for coeff, sp in reactants:
            if sp in ("H2O", "H2O(l)"):
                has_explicit_h2o = True
            total = total - float(coeff) * self.get_dGf0(sp, temp_c, pressure_bar, species_defs)

        if implied_h2o is not None and abs(implied_h2o) > 1e-12 and not has_explicit_h2o:
            total = total + float(implied_h2o) * self.get_dGf0("H2O(l)", temp_c, pressure_bar, species_defs)

        return total
