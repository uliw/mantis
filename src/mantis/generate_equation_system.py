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

"""Declarative parser and code generator for MANTIS reaction transport models.

Translates declarative reaction specifications into a fully assembled Python equation module
with exact validation of species definitions, reaction constants, and limiters.

Examples
--------
::

    python -m mantis.generate_equation_system -i chemical_equations_new.py -o equations.py
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

from mantis.chemistry import get_element_stoichiometry
from mantis.errors import (
    FilePathError,
    InputFileError,
    MissingDefinitionError,
    ReactionParseError,
    ValidationError,
)
from mantis.reaction_translator import (
    SpeciesChemicalTable,
    TranslatedReaction,
    parse_reaction_string,
    print_translation_audit,
    translate_and_validate_reaction,
)

SCHEMA_VERSION = "canonical_v2"


def parse_monod_limiter(expr: Any) -> dict[str, Any] | None:
    """Parse a canonical implicit Monod limiter expression into structured metadata.

    Recognizes expressions of the form ``1.0 / (var_part + k_part)`` (or reversed
    addition order) where ``var_part`` is either ``c.<sp>`` or
    ``np.maximum(c.<sp>, 0.0)`` (either argument order) and ``k_part`` contains
    no ``c.<...>`` species attribute references.

    Returns ``{"species": str, "has_max_zero": bool, "k_expr": str, "var_expr": str}``
    or ``None`` if the expression does not match the differentiable Monod form.
    """
    if not isinstance(expr, str):
        return None
    clean_expr = expr.strip().strip("'\"")
    if not clean_expr:
        return None
    try:
        tree = ast.parse(clean_expr, mode="eval").body
    except SyntaxError:
        return None

    # Must be 1 / (a + b) or 1.0 / (a + b)
    if not isinstance(tree, ast.BinOp) or not isinstance(tree.op, ast.Div):
        return None
    num = tree.left
    if not (
        isinstance(num, ast.Constant)
        and isinstance(num.value, (int, float))
        and not isinstance(num.value, bool)
        and float(num.value) == 1.0
    ):
        return None

    denom = tree.right
    if not isinstance(denom, ast.BinOp) or not isinstance(denom.op, ast.Add):
        return None

    def _has_c_attr(node: ast.AST) -> bool:
        return any(
            isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id == "c"
            for n in ast.walk(node)
        )

    def _is_zero_const(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
            and float(node.value) == 0.0
        )

    def _parse_var_node(node: ast.AST) -> tuple[str, bool] | None:
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "c"
        ):
            return node.attr, False
        if isinstance(node, ast.Call) and len(node.args) == 2 and not node.keywords:
            fn = node.func
            is_max = (isinstance(fn, ast.Name) and fn.id == "maximum") or (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "np"
                and fn.attr == "maximum"
            )
            if is_max:
                a0, a1 = node.args
                if (
                    isinstance(a0, ast.Attribute)
                    and isinstance(a0.value, ast.Name)
                    and a0.value.id == "c"
                    and _is_zero_const(a1)
                ):
                    return a0.attr, True
                if (
                    isinstance(a1, ast.Attribute)
                    and isinstance(a1.value, ast.Name)
                    and a1.value.id == "c"
                    and _is_zero_const(a0)
                ):
                    return a1.attr, True
        return None

    for var_node, k_node in ((denom.left, denom.right), (denom.right, denom.left)):
        parsed_var = _parse_var_node(var_node)
        if parsed_var is not None and not _has_c_attr(k_node):
            sp, has_max_zero = parsed_var
            return {
                "species": sp,
                "has_max_zero": has_max_zero,
                "k_expr": ast.unparse(k_node),
                "var_expr": ast.unparse(var_node),
            }
    return None


def _resolve_limiter_def(
    limiters_defs: dict[str, Any], name: str
) -> tuple[str, str] | None:
    """Resolve a limiter reference name to ``(base_key, raw_expr)`` if defined."""
    if name in limiters_defs and isinstance(limiters_defs[name], str):
        base_key = name[:-9] if name.endswith("_implicit") else name
        return base_key, limiters_defs[name]
    for suffix in ("_implicit", "_explicit", "_inhibit", "_inhib"):
        if name.endswith(suffix):
            cand = name[: -len(suffix)]
            if cand in limiters_defs and isinstance(limiters_defs[cand], str):
                base_key = cand[:-9] if cand.endswith("_implicit") else cand
                return base_key, limiters_defs[cand]
    return None


def compute_schema_fingerprint(
    is_carbonate: bool,
    carbonate_override: Any = None,
) -> str:
    """Compute a deterministic short hash representing the active chemical translation mode."""
    payload = json.dumps(
        {
            "version": SCHEMA_VERSION,
            "is_carbonate": bool(is_carbonate),
            "carbonate_override": carbonate_override,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _read_schema_fingerprint(equations_path: Path) -> str | None:
    """Extract the ``# schema_fingerprint: <hex>`` tag from an existing generated module."""
    try:
        head = equations_path.read_text(encoding="utf-8", errors="ignore")[:2048]
    except Exception:
        return None
    m = re.search(r"^#\s*schema_fingerprint:\s*([0-9a-fA-F]+)", head, re.MULTILINE)
    return m.group(1) if m else None


def _find_reaction_line_numbers(reactions_path: Path | None) -> tuple[dict[str, int], dict[int, int]]:
    """Return ``(by_name, by_index)`` line-number maps for entries in ``reactions = [...]``."""
    by_name: dict[str, int] = {}
    by_index: dict[int, int] = {}
    if reactions_path is None or not reactions_path.exists() or reactions_path.suffix.lower() != ".py":
        return by_name, by_index
    try:
        source = reactions_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(reactions_path))
    except Exception:
        return by_name, by_index

    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "reactions" in targets and isinstance(node.value, ast.List):
                for idx, elt in enumerate(node.value.elts):
                    if not isinstance(elt, ast.Dict):
                        continue
                    line_no = elt.lineno
                    rxn_name = None
                    for k_node, v_node in zip(elt.keys, elt.values, strict=False):
                        if isinstance(k_node, ast.Constant) and k_node.value == "reaction_name":
                            if isinstance(v_node, ast.Constant) and isinstance(v_node.value, str):
                                rxn_name = v_node.value
                        elif isinstance(k_node, ast.Constant) and k_node.value == "reaction":
                            line_no = k_node.lineno
                    by_index[idx] = line_no
                    if rxn_name:
                        by_name[rxn_name] = line_no
    return by_name, by_index


def make_null_reactions():
    """Construct a null reaction module for purely diffusive / reaction-free models."""
    import types

    from .diff_lib import data_container

    null_mod = types.ModuleType("null_reactions")

    def diagenetic_reactions(mp, c, k, f=None, lim=None, dt=None):
        if f is None:
            f = data_container()
        return f, data_container()

    def compute_chemical_jacobian(c, mp, k, species_names):
        first_sp = species_names[0]
        c_val = c[first_sp]
        N = len(c_val.value if hasattr(c_val, "value") else c_val)
        S = len(species_names)
        import numpy as np
        return np.zeros((N, S, S), dtype=np.float64)

    def get_limiters(c, mp):
        return {}

    diagenetic_reactions.compute_chemical_jacobian = compute_chemical_jacobian
    null_mod.diagenetic_reactions = diagenetic_reactions
    null_mod.compute_chemical_jacobian = compute_chemical_jacobian
    null_mod.get_limiters = get_limiters
    null_mod.reactions = []
    return null_mod


class ReactionSystemValidator:
    """Validates chemical reaction specifications against model definitions."""

    def __init__(
        self,
        species_path: Path,
        constants_path: Path,
        limiters_path: Path | None = None,
        reactions_path: Path | None = None,
        carbonate_override: dict[str, Any] | None = None,
        is_carbonate_override: bool | None = None,
    ):
        """Initialize the validator and parse species, constants, limiters, and reactions."""
        self.species_path = Path(species_path)
        self.constants_path = Path(constants_path)
        self.limiters_path = Path(limiters_path) if limiters_path is not None else None
        self.reactions_path = Path(reactions_path) if reactions_path is not None else None
        self.carbonate_override = carbonate_override
        self.is_carbonate_override = is_carbonate_override

        self.valid_species: set[str] = set()
        self.valid_constants: set[str] = set()
        self.constant_values: dict[str, float] = {}
        self.valid_limiters: set[str] = set()
        self.is_carbonate: bool = False
        self.schema_fingerprint: str = compute_schema_fingerprint(False, None)
        self._translation_cache: dict[tuple[str, str, str], TranslatedReaction] = {}

        self._load_definitions()

    def _load_definitions(self) -> None:
        """Load and extract defined species, constants, and limiters."""
        # 1. Species
        if not self.species_path.exists():
            raise FilePathError(f"Species file not found: {self.species_path}", file_path=self.species_path)
        spec_species = importlib.util.spec_from_file_location("species_mod", self.species_path)
        if spec_species is None or spec_species.loader is None:
            raise ImportError(f"Could not load module from {self.species_path}")
        mod_species = importlib.util.module_from_spec(spec_species)
        spec_species.loader.exec_module(mod_species)
        if hasattr(mod_species, "species") and isinstance(mod_species.species, dict):
            raw_species = mod_species.species
            raw_stds = getattr(mod_species, "isotope_standards", {})
            raw_speciation = getattr(mod_species, "speciation", None)
            module_ph = getattr(mod_species, "pH", None)
            from mantis.species_parser import (
                parse_and_validate_species_dict,
                validate_and_normalize_speciation,
            )
            self.species_defs, self.bc_map, self.isotope_standards = parse_and_validate_species_dict(raw_species, raw_stds)
            self.speciation_defs = validate_and_normalize_speciation(
                raw_speciation,
                self.species_defs,
                bc_map=self.bc_map,
                carbonate_override=self.carbonate_override,
                module_ph=module_ph,
                isotope_standards=self.isotope_standards,
            )
            spec_carb = any(
                v.get("type") in ("carbonate_system", "carbonate")
                for v in self.speciation_defs.values()
            )
            if self.is_carbonate_override is not None:
                self.is_carbonate = bool(self.is_carbonate_override)
            else:
                self.is_carbonate = spec_carb or (self.carbonate_override is not None)
            self.schema_fingerprint = compute_schema_fingerprint(
                self.is_carbonate, self.carbonate_override
            )
            self.chem_table = SpeciesChemicalTable(
                self.species_defs, self.speciation_defs, is_carbonate=self.is_carbonate
            )

            self.valid_species = set(self.species_defs.keys())
            # Also register dynamic/alias species if defined with equilibrium_of or alias_of
            for sp_k, sp_meta in self.species_defs.items():
                if isinstance(sp_meta, dict) and (
                    "equilibrium_of" in sp_meta or "alias_of" in sp_meta or "fraction" in sp_meta
                ):
                    self.valid_species.add(sp_k)
        else:
            raise InputFileError(f"No 'species' dictionary found in {self.species_path}", file_path=self.species_path)

        # 2. Reaction constants
        if not self.constants_path.exists():
            raise FilePathError(f"Reaction constants file not found: {self.constants_path}", file_path=self.constants_path)
        spec_constants = importlib.util.spec_from_file_location("rc_mod", self.constants_path)
        if spec_constants is None or spec_constants.loader is None:
            raise ImportError(f"Could not load module from {self.constants_path}")
        mod_constants = importlib.util.module_from_spec(spec_constants)
        spec_constants.loader.exec_module(mod_constants)

        # Attempt extraction from kinetic_constants dict or get_reaction_constants
        self.valid_constants = set()
        self.constant_values = {}

        def _record_const_values(const_dict: dict[str, Any]) -> None:
            for c_key, c_val in const_dict.items():
                if isinstance(c_val, bool):
                    continue
                if isinstance(c_val, (int, float)):
                    self.constant_values[str(c_key)] = float(c_val)
                elif (
                    isinstance(c_val, (list, tuple))
                    and len(c_val) >= 1
                    and not isinstance(c_val[0], bool)
                    and isinstance(c_val[0], (int, float))
                ):
                    self.constant_values[str(c_key)] = float(c_val[0])

        if hasattr(mod_constants, "kinetic_constants") and isinstance(mod_constants.kinetic_constants, dict):
            self.valid_constants.update(mod_constants.kinetic_constants.keys())
            _record_const_values(mod_constants.kinetic_constants)
        elif hasattr(mod_constants, "get_reaction_constants"):
            try:
                res = mod_constants.get_reaction_constants(7.5, 0.8)
                if isinstance(res, tuple) and len(res) == 2:
                    _velde, k_vals = res
                    if isinstance(k_vals, dict):
                        self.valid_constants.update(k_vals.keys())
                        _record_const_values(k_vals)
                    if isinstance(_velde, dict):
                        self.valid_constants.update(_velde.keys())
                        _record_const_values(_velde)
                elif isinstance(res, dict):
                    self.valid_constants.update(res.keys())
                    _record_const_values(res)
            except Exception:
                pass

        # Static AST fallback to capture constants in velde dict or module variables
        try:
            rc_tree = ast.parse(self.constants_path.read_text(encoding="utf-8"))
            for node in ast.walk(rc_tree):
                if isinstance(node, ast.Dict):
                    for key in node.keys:
                        if isinstance(key, ast.Constant) and isinstance(key.value, str):
                            self.valid_constants.add(key.value)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            self.valid_constants.add(target.id)
        except Exception:
            pass

        if self.is_carbonate:
            self.valid_constants.update({"Ksp_calcite", "Ksp_aragonite"})

        # 3. Limiters (from limiters_path or reactions_path)
        self.valid_limiters = set()
        self.limiters_defs: dict[str, str] = {}

        def _extract_limiters_from_ast(tree: ast.AST):
            extracted = {}
            for node in ast.walk(tree):
                val_node: ast.expr | None = None
                targets: list[ast.expr] = []
                if isinstance(node, ast.Assign):
                    targets = node.targets
                    val_node = node.value
                elif isinstance(node, ast.AnnAssign):
                    targets = [node.target]
                    val_node = node.value
                else:
                    continue

                for target in targets:
                    if isinstance(target, ast.Subscript):
                        if (
                            isinstance(target.value, ast.Name)
                            and target.value.id == "limiters"
                            and isinstance(target.slice, ast.Constant)
                            and isinstance(target.slice.value, str)
                        ):
                            expr_code = ast.unparse(val_node) if hasattr(ast, "unparse") and val_node is not None else ""
                            extracted[target.slice.value] = expr_code
                    elif isinstance(target, ast.Name) and target.id == "limiters" and isinstance(val_node, ast.Dict):
                        for k_node, v_node in zip(val_node.keys, val_node.values, strict=False):
                            if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                                expr_code = ast.unparse(v_node) if hasattr(ast, "unparse") else ""
                                extracted[k_node.value] = expr_code
            return extracted

        raw_limiters: dict[str, str] = {}
        # 1. First check if limiters are defined in reactions_path (modern declarative standard)
        if self.reactions_path is not None and self.reactions_path.exists():
            try:
                rxn_tree = ast.parse(self.reactions_path.read_text(encoding="utf-8"))
                raw_limiters.update(_extract_limiters_from_ast(rxn_tree))
            except Exception:
                pass

        # 2. If not defined in reactions_path, fall back to limiters_path
        if not raw_limiters and self.limiters_path is not None and self.limiters_path.exists():
            try:
                lim_tree = ast.parse(self.limiters_path.read_text(encoding="utf-8"))
                raw_limiters.update(_extract_limiters_from_ast(lim_tree))
            except Exception as e:
                raise ValueError(f"Could not parse limiters file {self.limiters_path}: {e}") from e

        # Expand limiters:
        # Base implicit limiter L_imp = 1 / (C + K) -> derive _implicit, _explicit, _inhibit
        for lim_name, expr in raw_limiters.items():
            self.limiters_defs[lim_name] = expr
            self.valid_limiters.add(lim_name)

            # If defined as base form (e.g. 'O2' or 'SO4' or 'Fe3') or ending in '_implicit'
            base_key = lim_name[:-9] if lim_name.endswith("_implicit") else lim_name

            # Add implicit form
            self.valid_limiters.add(f"{base_key}_implicit")
            self.valid_limiters.add(f"{base_key}_explicit")
            self.valid_limiters.add(f"{base_key}_inhibit")
            self.valid_limiters.add(f"{base_key}_inhib")

            if "_" in base_key:
                main_k, sub_k = base_key.split("_", 1)
                self.valid_limiters.add(f"{main_k}_implicit_{sub_k}")
                self.valid_limiters.add(f"{main_k}_explicit_{sub_k}")
                self.valid_limiters.add(f"{main_k}_inhibit_{sub_k}")
                self.valid_limiters.add(f"{main_k}_inhib_{sub_k}")

    @staticmethod
    def parse_reaction_species(reaction_str: str) -> tuple[list[tuple[float, str]], list[tuple[float, str]]]:
        """Parse a chemical reaction equation string into ``(reactants, products)``."""
        parsed = parse_reaction_string(reaction_str)
        return parsed.reactants, parsed.products

    def get_translated_reaction(self, rxn_dict: dict[str, Any]) -> TranslatedReaction:
        """Translate and validate a single canonical reaction (cached by reaction definition)."""
        dyn_vars = rxn_dict.get("dynamic_variables") or {}
        cache_key = (
            str(rxn_dict.get("reaction_name", "")),
            str(rxn_dict.get("reaction", "")),
            json.dumps(dyn_vars, sort_keys=True, default=str),
        )
        cached = self._translation_cache.get(cache_key)
        if cached is not None:
            return cached
        tr = translate_and_validate_reaction(rxn_dict, self.chem_table)
        self._translation_cache[cache_key] = tr
        return tr

    def get_species_phase(self, sp: str) -> str:
        """Return 'liquid', 'solid', or 'mixed' for the given species.

        Resolves aliases, isotopes, and equilibrium species back to their parent phase.
        """
        meta = getattr(self, "species_defs", {}).get(sp)
        if not meta or not isinstance(meta, dict):
            parent = self.get_parent_species(sp)
            if parent != sp and parent in getattr(self, "species_defs", {}):
                return self.get_species_phase(parent)
            return "liquid"

        if "phase" in meta:
            return meta["phase"]
        if "alias_of" in meta:
            parent = meta["alias_of"].split(".")[0]
            return self.get_species_phase(parent)
        if "equilibrium_of" in meta:
            return self.get_species_phase(meta["equilibrium_of"])
        if "isotope_of" in meta:
            return self.get_species_phase(meta["isotope_of"])
        return "liquid"

    def get_parent_species(self, sp: str) -> str:
        """Return the primary transport state variable name for a given species.

        E.g. HS -> H2S_tot, Fe2_liq -> Fe2_total, SO4 -> SO4.
        """
        meta = getattr(self, "species_defs", {}).get(sp)
        if isinstance(meta, dict):
            if "equilibrium_of" in meta:
                return meta["equilibrium_of"]
            if "alias_of" in meta:
                return meta["alias_of"].split(".")[0]
            if "isotope_of" in meta and not meta.get("include", True):
                return meta["isotope_of"]
        return sp

    def get_speciation_factor_expr(self, sp: str) -> str | None:
        """Return a Python expression for the parent speciation fraction, or ``None``.

        Derives the fraction expression dynamically from ``species_defs``:

        - If ``'fraction'`` is defined, returns ``f"mp.{sp.lower()}_frac"``.
        - If ``'alias_of'`` is defined as ``'<parent>.<subphase>'`` (defaulting
          ``<subphase>`` to ``'dissolved'`` when omitted) and the parent defines
          ``'partition'`` or has ``phase == 'mixed'`` with subphase in
          ``('dissolved', 'sorbed')``, returns
          ``f"getattr(mp, '{parent_name}_{subphase}', getattr(mp, '{sp}', 1.0))"``.
        - If ``'isotope_of'`` is defined, inherits the base species' expression.
        """
        meta = getattr(self, "species_defs", {}).get(sp)
        if isinstance(meta, dict):
            # 1. Direct equilibrium speciation fraction
            if "fraction" in meta:
                return f"mp.{sp.lower()}_frac"

            # 2. Subphase alias of partitioned parent (e.g. Fe2_total.dissolved -> mp.Fe2_total_dissolved)
            if "alias_of" in meta and isinstance(meta["alias_of"], str):
                parts = meta["alias_of"].split(".", 1)
                parent_name = parts[0]
                subphase = parts[1] if len(parts) > 1 else "dissolved"
                parent_meta = getattr(self, "species_defs", {}).get(parent_name, {})
                if isinstance(parent_meta, dict) and (
                    "partition" in parent_meta
                    or (parent_meta.get("phase") == "mixed" and subphase in ("dissolved", "sorbed"))
                ):
                    return f"getattr(mp, '{parent_name}_{subphase}', getattr(mp, '{sp}', 1.0))"

            # 3. Isotopic companion inheriting base species speciation factor
            if "isotope_of" in meta and isinstance(meta["isotope_of"], str):
                base_sp = meta["isotope_of"]
                base_spec = self.get_speciation_factor_expr(base_sp)
                if base_spec:
                    return base_spec

        return None

    def is_transport_species(self, sp: str) -> bool:
        """Return True if the species is an active transport PDE variable (include: True)."""
        meta = getattr(self, "species_defs", {}).get(sp)
        if isinstance(meta, dict):
            return bool(meta.get("include", True))
        return sp in self.valid_species

    def get_isotope_standard_info(self, iso_sp: str, parent_sp: str | None = None) -> tuple[str, str, float]:
        """Resolve (std_key, standard_name, ratio) for an isotope companion or parent species."""
        meta = getattr(self, "species_defs", {}).get(iso_sp, {})
        std_name = meta.get("isotope_standard")
        if not std_name and parent_sp:
            std_name = getattr(self, "species_defs", {}).get(parent_sp, {}).get("isotope_standard")

        stds = getattr(self, "isotope_standards", {})
        if std_name and std_name in stds:
            info = stds[std_name]
            return std_name, info.get("standard", "VCDT"), float(info["ratio"])

        elem = meta.get("element", "S")
        for k, v in stds.items():
            if isinstance(v, dict) and v.get("element") == elem:
                return k, v.get("standard", "VCDT"), float(v["ratio"])

        if stds:
            k = next(iter(stds))
            v = stds[k]
            return k, v.get("standard", "VCDT"), float(v["ratio"])

        raise ValueError(f"[MANTIS ERROR] No isotope standard found for species '{iso_sp}'.")

    def get_species_element(self, sp: str) -> str | None:
        """Resolve the element tracked by an isotope species or parent species."""
        species_defs = getattr(self, "species_defs", {})
        meta = species_defs.get(sp, {})
        if "element" in meta:
            return meta["element"]
        if "isotopes" in meta and isinstance(meta["isotopes"], dict):
            first_iso = next(iter(meta["isotopes"].values()))
            return species_defs.get(first_iso, {}).get("element", first_iso)
        std_key = meta.get("isotope_standard")
        if std_key:
            stds = getattr(self, "isotope_standards", {})
            if std_key in stds and "element" in stds[std_key]:
                return stds[std_key]["element"]
        parent = self.get_parent_species(sp)
        if parent and parent != sp:
            return self.get_species_element(parent)
        return None

    def derive_isotope_species_maps(self, r: dict[str, Any]) -> list[dict[str, str]]:
        """Derive or retrieve isotope species mappings grouped by element for a reaction."""
        raw_map = self.derive_isotope_species_map(r)
        if not raw_map:
            return []

        # Group isotope species by element
        groups: dict[str, dict[str, str]] = {}
        for p_sp, i_sp in raw_map.items():
            elem = self.get_species_element(i_sp) or self.get_species_element(p_sp) or "default"
            groups.setdefault(elem, {})[p_sp] = i_sp

        return list(groups.values())

    def derive_isotope_species_map(self, r: dict[str, Any]) -> dict[str, str]:
        """Derive or retrieve the isotope species mapping for a reaction.

        If 'isotope_species' is explicitly provided in the reaction dictionary, it is used.
        Otherwise, it is automatically derived from the species involved in the reaction
        (reactants and products) and their parent species defined with 'isotopes' in species.py.
        """
        explicit_map = r.get("isotope_species")
        if isinstance(explicit_map, dict) and explicit_map:
            return dict(explicit_map)

        rxn_str = r.get("reaction", "")
        if not rxn_str or not any(arr in rxn_str for arr in ("->", "<->", "<=>")):
            return {}

        try:
            reactants, products = self.parse_reaction_species(rxn_str)
        except Exception:
            return {}

        species_defs = getattr(self, "species_defs", {})
        if not species_defs:
            return {}

        dyn_vars = r.get("dynamic_variables") or {}
        involved_species: set[str] = set()
        for _, raw_sp in reactants + products:
            sp = raw_sp
            if hasattr(self, "chem_table"):
                try:
                    info = self.chem_table.resolve_token(raw_sp, dyn_vars=dyn_vars)
                    sp = info.name
                    if info.transport_parent:
                        involved_species.add(info.transport_parent)
                except Exception:
                    pass
            involved_species.add(sp)
            parent = self.get_parent_species(sp)
            if parent:
                involved_species.add(parent)

        derived_map: dict[str, str] = {}
        for sp in involved_species:
            meta = species_defs.get(sp, {})
            isotopes = meta.get("isotopes")
            if isinstance(isotopes, dict):
                for iso_sp in isotopes:
                    derived_map[sp] = iso_sp
            parent = self.get_parent_species(sp)
            if parent and parent != sp:
                p_meta = species_defs.get(parent, {})
                p_isotopes = p_meta.get("isotopes")
                if isinstance(p_isotopes, dict):
                    for iso_sp in p_isotopes:
                        derived_map[parent] = iso_sp

        return derived_map

    def validate_reaction(self, rxn_dict: dict[str, Any]) -> list[str]:
        """Validate a single reaction dictionary and return a list of error messages."""
        errors = []
        rxn_name = rxn_dict.get("reaction_name", "<unnamed_reaction>")
        rxn_str = rxn_dict.get("reaction", "")
        dyn_vars = rxn_dict.get("dynamic_variables", {}) or {}
        iso_map = rxn_dict.get("isotope_species", {}) or {}
        k_val = rxn_dict.get("k_value_name")
        limiters = rxn_dict.get("limiters")

        known_local_species = self.valid_species.union(dyn_vars.keys())

        # 1. Validate canonical reaction syntax, stoichiometry, charge, redox, and (DIC, TA) projection
        if not rxn_str:
            errors.append(f"[{rxn_name}] Reaction equation string is empty or missing.")
        else:
            try:
                self.get_translated_reaction(rxn_dict)
            except (MissingDefinitionError, ValidationError, ReactionParseError) as e:
                errors.append(str(e))
            except Exception as e:
                errors.append(f"[{rxn_name}] Failed to parse reaction equation '{rxn_str}': {e}")

        # 2. Validate kinetic constant(s)
        _rev_eq_keys = ("rate", "pK_eq", "K_eq", "forward", "backward")
        is_rev_eq = rxn_dict.get("type") == "reversible_equilibrium" or (
            isinstance(k_val, dict) and any(k in k_val for k in _rev_eq_keys)
        )
        if k_val is None or (isinstance(k_val, str) and not k_val.strip()) or (isinstance(k_val, dict) and not k_val):
            errors.append(
                f"[{rxn_name}] Missing or empty 'k_value_name' in reaction definition."
            )
        elif isinstance(k_val, str):
            if is_rev_eq:
                errors.append(
                    f"[{rxn_name}] 'reversible_equilibrium' requires 'k_value_name' to be a dict with either "
                    f"{{'rate', 'pK_eq' | 'K_eq'}} or {{'forward', 'backward'}}."
                )
            elif k_val not in self.valid_constants:
                errors.append(
                    f"[{rxn_name}] Rate constant '{k_val}' not found in reaction_constants.py."
                )
        elif isinstance(k_val, dict):
            for branch, k_sub in k_val.items():
                if not isinstance(k_sub, str) or k_sub not in self.valid_constants:
                    errors.append(
                        f"[{rxn_name}] Rate constant '{k_sub}' (branch '{branch}') not found in reaction_constants.py."
                    )
        else:
            errors.append(f"[{rxn_name}] Invalid k_value_name type: {type(k_val)}.")

        # 3. Validate limiters & inhibitors
        def _resolve_target(sp_tok: str) -> bool:
            if sp_tok in known_local_species or sp_tok == "global":
                return True
            try:
                self.chem_table.resolve_token(sp_tok, dyn_vars=dyn_vars)
                return True
            except Exception:
                return False

        def _check_lim_constants(lim_name: str) -> None:
            resolved = _resolve_limiter_def(self.limiters_defs, lim_name)
            if resolved is None:
                return
            _resolved_key, expr = resolved
            for m in re.finditer(r"\b(K(?:m|in)?_[A-Za-z0-9_]+)\b", str(expr)):
                k_const = m.group(1)
                if k_const not in self.valid_constants:
                    errors.append(
                        f"[{rxn_name}] Constant '{k_const}' referenced in limiter '{lim_name}' not found in kinetic_constants."
                    )

        def _check_lim_entry(key_label: str, val: Any):
            if val is None:
                return
            if isinstance(val, dict):
                for target_sp, lim_items in val.items():
                    if not _resolve_target(str(target_sp)):
                        errors.append(
                            f"[{rxn_name}] {key_label} target species '{target_sp}' not defined in species.py or dynamic_variables."
                        )
                    item_list = [lim_items] if isinstance(lim_items, str) else lim_items
                    for lim_name in item_list:
                        # Check bare name, _implicit, _inhibit, etc.
                        if not any(
                            cand in self.valid_limiters
                            for cand in (lim_name, f"{lim_name}_implicit", f"{lim_name}_inhibit", f"{lim_name}_inhib")
                        ):
                            errors.append(
                                f"[{rxn_name}] Fatal Error: {key_label} '{lim_name}' is not defined in the limiters specification or reactions file."
                            )
                        else:
                            _check_lim_constants(lim_name)
            elif isinstance(val, (list, tuple)):
                for lim_name in val:
                    if not any(
                        cand in self.valid_limiters
                        for cand in (lim_name, f"{lim_name}_implicit", f"{lim_name}_inhibit", f"{lim_name}_inhib")
                    ):
                        errors.append(
                            f"[{rxn_name}] Fatal Error: {key_label} '{lim_name}' is not defined in the limiters specification or reactions file."
                        )
                    else:
                        _check_lim_constants(lim_name)
            elif isinstance(val, str):
                if not any(
                    cand in self.valid_limiters
                    for cand in (val, f"{val}_implicit", f"{val}_inhibit", f"{val}_inhib")
                ):
                    errors.append(
                        f"[{rxn_name}] Fatal Error: {key_label} '{val}' is not defined in the limiters specification or reactions file."
                    )
                else:
                    _check_lim_constants(val)
            else:
                errors.append(f"[{rxn_name}] Invalid {key_label} format: {type(val)}.")

        _check_lim_entry("Limiter", limiters)
        inhibitors = rxn_dict.get("inhibitors")
        _check_lim_entry("Inhibitor", inhibitors)

        iso_frac = rxn_dict.get("isotope_fractionation")
        if isinstance(iso_frac, dict):
            known_iso_tokens: set[str] = set(self.valid_species) | set(self.species_defs.keys()) | known_local_species
            if isinstance(iso_map, dict):
                known_iso_tokens.update(str(k) for k in iso_map)
                known_iso_tokens.update(str(v) for v in iso_map.values())
            for _frac_key, frac_val in iso_frac.items():
                if isinstance(_frac_key, str) and " to " in _frac_key:
                    src_tok, dst_tok = (part.strip() for part in _frac_key.split(" to ", 1))
                    for tok in (src_tok, dst_tok):
                        if tok and tok not in known_iso_tokens and not _resolve_target(tok):
                            errors.append(
                                f"[{rxn_name}] Fatal Error: Unknown species '{tok}' in isotope_fractionation key '{_frac_key}'."
                            )
                alpha_ref_check: Any = (
                    frac_val[0]
                    if isinstance(frac_val, (list, tuple)) and len(frac_val) >= 1
                    else frac_val
                )
                if isinstance(alpha_ref_check, str) and alpha_ref_check not in self.valid_constants:
                    errors.append(
                        f"[{rxn_name}] Isotope fractionation factor '{alpha_ref_check}' not found in reaction_constants.py."
                    )
                if isinstance(frac_val, (list, tuple)) and len(frac_val) >= 2 and isinstance(frac_val[1], str):
                    lim_name = frac_val[1]
                    if not any(
                        cand in self.valid_limiters
                        for cand in (lim_name, f"{lim_name}_explicit")
                    ):
                        errors.append(
                            f"[{rxn_name}] Fatal Error: Isotope fractionation limiter '{lim_name}' is not defined in the limiters specification or reactions file."
                        )
                    else:
                        _check_lim_constants(lim_name)

            # Validate disproportionation branch isotope mass balance when all branches are specified
            try:
                tr_iso = self.get_translated_reaction(rxn_dict)
                kinetic_iso_r = tr_iso.kinetic_reactants or tr_iso.canonical_reactants
                iso_maps_val = self.derive_isotope_species_maps(rxn_dict)
                for iso_sp_map in iso_maps_val:
                    seen_r: set[str] = set()
                    r_cands: list[tuple[str, str]] = []
                    for _coeff, sp in kinetic_iso_r:
                        parent_sp = self.get_parent_species(sp)
                        if parent_sp in iso_sp_map and parent_sp not in seen_r:
                            seen_r.add(parent_sp)
                            r_cands.append((parent_sp, iso_sp_map[parent_sp]))
                    if len(r_cands) != 1:
                        continue
                    pool_parent, pool_iso = r_cands[0]
                    iso_elem = self.get_species_element(pool_iso) or ""
                    prod_atoms: dict[str, float] = {}
                    for p_sp, t_coeff in tr_iso.transport_products.items():
                        if p_sp in iso_sp_map:
                            n_e = get_element_stoichiometry(self.species_defs.get(p_sp), iso_elem or None)
                            prod_atoms[iso_sp_map[p_sp]] = float(t_coeff) * n_e
                    tot_atoms = sum(prod_atoms.values())
                    if len(prod_atoms) < 2 or tot_atoms <= 1e-30:
                        continue
                    prod_shares = {iso_p: atoms / tot_atoms for iso_p, atoms in prod_atoms.items()}
                    iso_to_base = {i_sp: b_sp for b_sp, i_sp in iso_sp_map.items()}
                    matched_alphas: dict[str, float] = {}
                    all_numeric = True
                    matched_count = 0
                    for f_key, f_val in iso_frac.items():
                        if not isinstance(f_key, str) or " to " not in f_key:
                            continue
                        f_src, f_dst = (part.strip() for part in f_key.split(" to ", 1))
                        if not (f_src in (pool_parent, pool_iso) or self.get_parent_species(f_src) == pool_parent):
                            continue
                        target_prod_iso: str | None = None
                        for prod_iso in prod_shares:
                            base_p = iso_to_base.get(prod_iso, "")
                            if f_dst in (prod_iso, base_p) or (base_p and self.get_parent_species(f_dst) == base_p):
                                target_prod_iso = prod_iso
                                break
                        if target_prod_iso is None:
                            continue
                        matched_count += 1
                        alpha_ref: Any = f_val[0] if isinstance(f_val, (list, tuple)) and len(f_val) >= 1 else f_val
                        if isinstance(alpha_ref, (int, float)) and not isinstance(alpha_ref, bool):
                            matched_alphas[target_prod_iso] = float(alpha_ref)
                        elif isinstance(alpha_ref, str) and alpha_ref in self.constant_values:
                            matched_alphas[target_prod_iso] = self.constant_values[alpha_ref]
                        else:
                            all_numeric = False
                    if matched_count == len(prod_shares) and all_numeric and len(matched_alphas) == len(prod_shares):
                        bad_sign = [p for p, a in matched_alphas.items() if a <= 0.0]
                        if bad_sign:
                            errors.append(
                                f"[{rxn_name}] Fatal Error: Non-positive disproportionation fractionation factor(s) for branch(es): {bad_sign}."
                            )
                        else:
                            weighted_inv = sum(prod_shares[p] / matched_alphas[p] for p in prod_shares)
                            err = abs(weighted_inv - 1.0)
                            if err > 5e-4:
                                summary = ", ".join(
                                    f"{p}: share={prod_shares[p]:.4g}, alpha={matched_alphas[p]:.6f}"
                                    for p in prod_shares
                                )
                                errors.append(
                                    f"[{rxn_name}] Fatal Error: Disproportionation isotope mass imbalance: "
                                    f"sum(w_j / alpha_j) deviates from 1.0 by {err * 1000.0:.3f} mUr "
                                    f"(tolerance 0.500 mUr). Branches: {summary}."
                                )
            except Exception:
                pass

        # 4. Validate isotope mapping
        if iso_map:
            if not isinstance(iso_map, dict):
                errors.append(f"[{rxn_name}] isotope_species must be a dictionary.")
            else:
                for base_sp, iso_sp in iso_map.items():
                    if not _resolve_target(str(base_sp)):
                        errors.append(
                            f"[{rxn_name}] Base isotope species '{base_sp}' not defined in species.py or dynamic_variables."
                        )
                    if not _resolve_target(str(iso_sp)):
                        errors.append(
                            f"[{rxn_name}] Isotope species '{iso_sp}' not defined in species.py or dynamic_variables."
                        )

        # 5. Validate dynamic variables expressions (ensure valid Python syntax)
        for var_name, expr in dyn_vars.items():
            expr_src = expr.get("expr", "") if isinstance(expr, dict) else str(expr)
            try:
                ast.parse(expr_src)
            except SyntaxError as se:
                errors.append(
                    f"[{rxn_name}] Invalid Python syntax in dynamic variable '{var_name}': '{expr_src}' ({se})."
                )

        # 6. Validate optional biomass species
        biomass_sp = rxn_dict.get("biomass")
        if biomass_sp is not None and (not isinstance(biomass_sp, str) or biomass_sp not in self.valid_species):
            errors.append(
                f"[{rxn_name}] Biomass species '{biomass_sp}' is not defined in species.py."
            )

        # 7. Validate optional bioenergetics block (Jin-Bethke)
        bio_cfg = rxn_dict.get("bioenergetics")
        if bio_cfg is not None:
            if not isinstance(bio_cfg, dict):
                errors.append(f"[{rxn_name}] 'bioenergetics' must be a dictionary.")
            else:
                chi_val = bio_cfg.get("chi", 1.0)
                try:
                    if float(chi_val) <= 0.0:
                        errors.append(f"[{rxn_name}] bioenergetics['chi'] must be > 0, got {chi_val}.")
                except (TypeError, ValueError):
                    errors.append(f"[{rxn_name}] bioenergetics['chi'] must be numeric, got {chi_val!r}.")
                for num_key in ("m_atp", "dG_atp", "dG_min", "dGr0"):
                    if num_key in bio_cfg and bio_cfg[num_key] is not None:
                        try:
                            float(bio_cfg[num_key])
                        except (TypeError, ValueError):
                            errors.append(
                                f"[{rxn_name}] bioenergetics['{num_key}'] must be numeric, got {bio_cfg[num_key]!r}."
                            )

        # 8. Validate optional isotope_backflux block
        bf_cfg = rxn_dict.get("isotope_backflux")
        if bf_cfg is not None:
            bf_list = bf_cfg if isinstance(bf_cfg, list) else [bf_cfg]
            for bf in bf_list:
                if not isinstance(bf, dict):
                    errors.append(f"[{rxn_name}] 'isotope_backflux' entries must be dictionaries.")
                    continue
                mode = str(bf.get("mode", "")).lower().strip()
                if mode not in ("reversible", "reservoir_exchange"):
                    errors.append(
                        f"[{rxn_name}] isotope_backflux['mode'] must be 'reversible' or 'reservoir_exchange', got {mode!r}."
                    )
                elif mode == "reversible" and "alpha_eq" not in bf:
                    errors.append(f"[{rxn_name}] reversible isotope_backflux requires 'alpha_eq'.")
                elif mode == "reservoir_exchange":
                    for req_k in ("bulk_species", "iso_species", "kappa"):
                        if req_k not in bf:
                            errors.append(f"[{rxn_name}] reservoir_exchange isotope_backflux requires '{req_k}'.")

        # 9. Validate reversible_equilibrium configuration
        if is_rev_eq:
            if rxn_str:
                try:
                    tr_rev_eq = self.get_translated_reaction(rxn_dict)
                    if not tr_rev_eq.is_reversible:
                        errors.append(
                            f"[{rxn_name}] 'reversible_equilibrium' requires a reversible arrow ('<->' or '<=>') in '{rxn_str}'."
                        )
                except Exception:
                    tr_rev_eq = None
            else:
                tr_rev_eq = None

            if isinstance(k_val, dict):
                allowed_rev_eq = set(_rev_eq_keys)
                unknown_keys = sorted(set(k_val.keys()) - allowed_rev_eq)
                if unknown_keys:
                    errors.append(
                        f"[{rxn_name}] Unknown key(s) in reversible_equilibrium 'k_value_name': {unknown_keys}. "
                        f"Allowed: {{'rate', 'pK_eq' | 'K_eq'}} or {{'forward', 'backward'}}."
                    )
                has_mode_a = any(k in k_val for k in ("rate", "pK_eq", "K_eq"))
                has_mode_b = any(k in k_val for k in ("forward", "backward"))
                if has_mode_a and has_mode_b:
                    errors.append(
                        f"[{rxn_name}] reversible_equilibrium 'k_value_name' cannot mix "
                        f"{{'rate', 'pK_eq'/'K_eq'}} with {{'forward', 'backward'}}."
                    )
                elif has_mode_a:
                    if "rate" not in k_val:
                        errors.append(
                            f"[{rxn_name}] reversible_equilibrium Mode A requires 'rate' alongside 'pK_eq' or 'K_eq'."
                        )
                    if ("pK_eq" in k_val) == ("K_eq" in k_val):
                        errors.append(
                            f"[{rxn_name}] reversible_equilibrium Mode A requires exactly one of 'pK_eq' or 'K_eq'."
                        )
                elif has_mode_b and not ("forward" in k_val and "backward" in k_val):
                    errors.append(
                        f"[{rxn_name}] reversible_equilibrium Mode B requires both 'forward' and 'backward'."
                    )

            solid_activity = rxn_dict.get("solid_activity", "unit")
            if solid_activity not in ("unit", "mass_action"):
                errors.append(
                    f"[{rxn_name}] reversible_equilibrium 'solid_activity' must be 'unit' or 'mass_action', got {solid_activity!r}."
                )

            solid_half_sat = rxn_dict.get("solid_half_sat")
            if solid_half_sat is not None:
                rxn_solids: set[str] = set()
                if tr_rev_eq is not None:
                    for _, sp_tok in tr_rev_eq.canonical_reactants + tr_rev_eq.canonical_products:
                        p_sp = self.get_parent_species(sp_tok)
                        if self.get_species_phase(sp_tok) == "solid" or self.get_species_phase(p_sp) == "solid":
                            rxn_solids.add(sp_tok)
                            rxn_solids.add(p_sp)

                def _validate_hs_val(val: Any, label: str) -> None:
                    if isinstance(val, bool):
                        errors.append(f"[{rxn_name}] {label} must be a positive number or constant name, got {val!r}.")
                    elif isinstance(val, (int, float)):
                        if float(val) <= 0.0:
                            errors.append(f"[{rxn_name}] {label} must be > 0, got {val!r}.")
                    elif isinstance(val, str):
                        if val not in self.valid_constants:
                            errors.append(f"[{rxn_name}] {label} constant '{val}' not found in reaction_constants.py.")
                    else:
                        errors.append(f"[{rxn_name}] {label} must be a positive number or constant name, got {type(val).__name__}.")

                if isinstance(solid_half_sat, dict):
                    for sp_key, hs_val in solid_half_sat.items():
                        if tr_rev_eq is not None and sp_key not in rxn_solids:
                            errors.append(
                                f"[{rxn_name}] solid_half_sat species '{sp_key}' is not a solid species in reaction '{rxn_str}'."
                            )
                        _validate_hs_val(hs_val, f"solid_half_sat['{sp_key}']")
                else:
                    _validate_hs_val(solid_half_sat, "solid_half_sat")

        return errors

    def validate_reactions(self, reactions: list[dict[str, Any]]) -> list[str]:
        """Validate all reactions in the specification list."""
        by_name, by_index = _find_reaction_line_numbers(self.reactions_path)
        rxn_file = self.reactions_path.name if self.reactions_path is not None else None
        all_errors = list(getattr(self.chem_table, "validation_errors", []))
        seen_names: dict[str, int] = {}
        for idx, rxn_dict in enumerate(reactions):
            rxn_name = rxn_dict.get("reaction_name", "<unnamed_reaction>")
            line_no = by_name.get(rxn_name, by_index.get(idx))
            if rxn_name in seen_names:
                loc_parts = [f"[{rxn_name}] reaction"]
                if line_no is not None:
                    loc_parts.append(f"line {line_no}")
                if rxn_file is not None:
                    loc_parts.append(f"in {rxn_file}")
                header = " ".join(loc_parts)
                all_errors.append(
                    f"{header}:\nDuplicate reaction_name '{rxn_name}' (first defined at index {seen_names[rxn_name]})."
                )
            else:
                seen_names[rxn_name] = idx
            errs = self.validate_reaction(rxn_dict)
            for err in errs:
                prefix = f"[{rxn_name}] "
                body = err[len(prefix):] if err.startswith(prefix) else err
                loc_parts = [f"[{rxn_name}] reaction"]
                if line_no is not None:
                    loc_parts.append(f"line {line_no}")
                if rxn_file is not None:
                    loc_parts.append(f"in {rxn_file}")
                header = " ".join(loc_parts)
                all_errors.append(f"{header}:\n{body}")
        return all_errors


def load_reactions_from_file(input_path: Path) -> list[dict[str, Any]]:
    """Load the reactions list from a chemical equations Python or JSON file."""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FilePathError(f"Input equations file not found: {input_path}", file_path=input_path)

    if input_path.suffix == ".py":
        spec = importlib.util.spec_from_file_location("chem_eq_mod", input_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load module from {input_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "reactions") or not isinstance(mod.reactions, list):
            raise InputFileError(f"Input file {input_path} must define a 'reactions' list.", file_path=input_path)
        return mod.reactions
    elif input_path.suffix == ".json":
        import json
        with open(input_path, encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            elif isinstance(data, dict) and "reactions" in data:
                return data["reactions"]
            raise InputFileError(
                f"JSON input file {input_path} must be a list of reactions or contain a 'reactions' key.",
                file_path=input_path,
            )
    else:
        raise InputFileError(
            f"Unsupported input file format '{input_path.suffix}'. Expected .py or .json.",
            file_path=input_path,
        )


class MantisArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass ensuring backward compatibility aliases on parsed arguments."""

    def parse_args(self, args=None, namespace=None):
        """Parse CLI arguments and populate backward-compatibility aliases.

        Ensures ``input``, ``output``, and ``constants`` attributes exist on
        the returned namespace, defaulting to ``reactions``, ``equations``, and
        ``kinetic_constants`` respectively.
        """
        ns = super().parse_args(args=args, namespace=namespace)
        if not hasattr(ns, "input") or ns.input is None:
            ns.input = getattr(ns, "reactions", None)
        if not hasattr(ns, "output") or ns.output is None:
            ns.output = getattr(ns, "equations", None)
        if not hasattr(ns, "constants") or ns.constants is None:
            ns.constants = getattr(ns, "kinetic_constants", None)
        return ns


# Alias for backward compatibility
FiPyriteArgumentParser = MantisArgumentParser


def build_arg_parser() -> argparse.ArgumentParser:
    """Build and return the command line argument parser with full help descriptions."""
    parser = MantisArgumentParser(
        prog="generate_equation_system",
        description=(
            "MANTIS Declarative Equation System Generator:\n"
            "Validates declarative chemical reaction specifications (e.g. chemical_equations_new.py) "
            "against model species, reaction constants, and limiters, and generates an assembled "
            "reaction equations module (e.g. equations.py)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "-r", "--reactions", "-i", "--input",
        dest="reactions",
        type=Path,
        default=Path("nbk/experiments/chemical_equations_new.py"),
        help="Path to declarative reaction definitions file (default: nbk/experiments/chemical_equations_new.py)",
    )
    parser.add_argument(
        "-e", "--equations", "-o", "--output",
        dest="equations",
        type=Path,
        default=Path("nbk/experiments/equations.py"),
        help="Path to output generated equations module (default: nbk/experiments/equations.py)",
    )
    parser.add_argument(
        "-s", "--species",
        type=Path,
        default=Path("nbk/experiments/species.py"),
        help="Path to model species definitions file (default: nbk/experiments/species.py)",
    )
    parser.add_argument(
        "-k", "--kinetic-constants", "--constants",
        dest="kinetic_constants",
        type=Path,
        default=Path("nbk/experiments/reaction_constants.py"),
        help="Path to reaction constants file (default: nbk/experiments/reaction_constants.py)",
    )
    parser.add_argument(
        "-l", "--limiters",
        type=Path,
        default=Path("nbk/experiments/limiters.py"),
        help="Path to limiters definition file (default: nbk/experiments/limiters.py)",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Perform cross-reference validation of species, constants, and limiters without writing output.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable detailed validation and parsing diagnostic output.",
    )

    return parser


def generate_equations(
    reactions_path: str | Path,
    equations_path: str | Path,
    kinetic_constants_path: str | Path = Path("nbk/experiments/reaction_constants.py"),
    limiters_path: str | Path | None = Path("nbk/experiments/limiters.py"),
    species_path: str | Path = Path("nbk/experiments/species.py"),
    verbose: bool = False,
    validate_only: bool = False,
    carbonate_override: dict[str, Any] | None = None,
    is_carbonate_override: bool | None = None,
) -> Path:
    """Validate and compile declarative reactions into an assembled equations module.

    Parameters
    ----------
    reactions_path : str | Path
        Path to declarative reactions definitions file.
    equations_path : str | Path
        Path where the generated equations module will be written.
    kinetic_constants_path : str | Path
        Path to reaction constants definitions file.
    limiters_path : str | Path | None, optional
        Path to limiters definition file. If None or not found, limiters will be read from reactions_path.
    species_path : str | Path
        Path to model species definitions file.
    verbose : bool
        If True, prints diagnostic output.
    validate_only : bool
        If True, performs cross-validation without writing output.
    carbonate_override : dict[str, Any] or None, optional
        Optional carbonate system override configuration forwarded to
        :class:`ReactionSystemValidator`.
    is_carbonate_override : bool or None, optional
        Explicit flag overriding carbonate-system auto-detection in
        :class:`ReactionSystemValidator`.

    Returns
    -------
    Path
        Path to the output equations module.

    """
    def _find_path(p_in: str | Path) -> Path:
        p = Path(p_in)
        if p.exists():
            return p.resolve()
        if (Path.cwd() / p).exists():
            return (Path.cwd() / p).resolve()
        if (Path.cwd() / p.name).exists():
            return (Path.cwd() / p.name).resolve()
        return p.resolve()

    reactions_p = _find_path(reactions_path)
    equations_p = Path(equations_path).resolve()
    constants_p = _find_path(kinetic_constants_path)
    limiters_p = _find_path(limiters_path) if limiters_path is not None else None
    species_p = _find_path(species_path)

    if verbose:
        print(f"[MANTIS] Loading reactions from: {reactions_p}")
        print(f"[MANTIS] Using species definitions: {species_p}")
        print(f"[MANTIS] Using reaction constants:   {constants_p}")
        if limiters_p and limiters_p.exists():
            print(f"[MANTIS] Using limiters definitions: {limiters_p}")
        else:
            print("[MANTIS] Using limiters definitions from reactions file")

    # 1. Load validator
    validator = ReactionSystemValidator(
        species_path=species_p,
        constants_path=constants_p,
        limiters_path=limiters_p if (limiters_p and limiters_p.exists()) else None,
        reactions_path=reactions_p,
        carbonate_override=carbonate_override,
        is_carbonate_override=is_carbonate_override,
    )

    # 2. Load input reactions
    reactions = load_reactions_from_file(reactions_p)

    # 3. Validate
    errors = validator.validate_reactions(reactions)
    if errors:
        is_missing_def = any(
            ("not found in" in e or "not defined in" in e) for e in errors
        )
        err_cls = MissingDefinitionError if is_missing_def else ValidationError
        raise err_cls(
            f"Validation failed for {reactions_p} with {len(errors)} error(s)",
            file_path=reactions_p,
            details=errors,
        )

    translated_list = [validator.get_translated_reaction(r) for r in reactions]
    if not validate_only:
        print_translation_audit(translated_list, validator.is_carbonate)

    if verbose:
        print(f"[MANTIS] All {len(reactions)} reactions validated successfully!")

    if validate_only:
        return equations_p

    # 4. Code Generation
    generator = EquationSystemGenerator(reactions=reactions, validator=validator)
    generated_code = generator.generate_code()

    equations_p.parent.mkdir(parents=True, exist_ok=True)
    with open(equations_p, "w", encoding="utf-8") as f:
        f.write(generated_code)

    if verbose:
        print(f"[MANTIS] Successfully wrote equations module to: {equations_p}")

    return equations_p


def resolve_and_prepare_equations(
    p_dict: dict[str, Any],
    experiment_name: str | None = None,
    base_dir: Path | None = None,
) -> tuple[Any, Path | None, Path | None]:
    """Resolve reaction and equation files from ``p_dict``, regenerate if outdated, and import.

    If ``p_dict.get("reactions") == "__DIFFUSION_ONLY__"``, short-circuits file
    resolution and returns ``(null_mod, None, None)``.

    Resolution scheme:
      - ``reactions``: defaults to ``f"{experiment}_reactions.py"``
      - ``equations``: defaults to ``f"logs/{experiment}_equations.py"`` (bare filenames are placed in ``logs/``)
      - ``kinetic_constants``: defaults to ``"reaction_constants.py"``
      - ``species``: defaults to ``"species.py"``
      - ``limiters``: defaults to ``"limiters.py"`` if present in ``base_dir`` or ``cwd``, else ``None``

    Regeneration is also triggered by ``force_regen`` / ``rebuild_equations``,
    a missing ``def diagenetic_reactions``, a missing or changed
    ``schema_fingerprint``, or any ``mantis/*.py`` file being newer than
    ``equations_path``.

    Mutates ``p_dict`` in place (setting ``reactions_module``, ``reactions_path``,
    ``equations_path``, and ``reaction_constants`` if not already callable),
    inserts resolved directories into ``sys.path``, and registers the loaded
    module in ``sys.modules``.

    Parameters
    ----------
    p_dict : dict
        Parameter dictionary passed to the simulation.
    experiment_name : str, optional
        Fallback experiment stem used when ``p_dict.get("experiment")`` is
        missing or falsy (defaults to ``"pyrite"`` if both are unset).
    base_dir : Path, optional
        Base directory to search for experiment files. Defaults to cwd or experiment file parent.

    Returns
    -------
    tuple[Any, Path | None, Path | None]
        ``(loaded_equations_module, resolved_reactions_path, resolved_equations_path)``;
        both paths are ``None`` in ``"__DIFFUSION_ONLY__"`` mode.

    """
    exp = p_dict.get("experiment") or experiment_name or "pyrite"

    if base_dir is None:
        if "__file__" in p_dict and p_dict["__file__"]:
            base_dir = Path(p_dict["__file__"]).resolve().parent
        else:
            base_dir = Path.cwd()

    def _resolve(val: Any, default_name: str) -> Path:
        filename = default_name if (val is None or val == "file_name") else str(val)
        p = Path(filename)
        if p.is_absolute() and p.exists():
            return p.resolve()
        # Check relative to cwd
        if (Path.cwd() / p).exists():
            return (Path.cwd() / p).resolve()
        # Check relative to base_dir
        if (base_dir / p).exists():
            return (base_dir / p).resolve()
        return (base_dir / p).resolve()

    # Apply defaults if not specified or None
    rxn_val = p_dict.get("reactions")
    eq_val = p_dict.get("equations")
    kc_val = p_dict.get("kinetic_constants")
    lim_val = p_dict.get("limiters")
    sp_val = p_dict.get("species")

    def _resolve_equations(val: Any, default_name: str) -> Path:
        filename = default_name if (val is None or val == "file_name") else str(val)
        p = Path(filename)
        if p.is_absolute():
            return p.resolve()
        # Bare filenames (e.g. "equations.py" or default) are stored under base_dir/logs/
        if p.parent == Path("."):
            return (base_dir / "logs" / p.name).resolve()
        return (base_dir / p).resolve()

    reactions_path = _resolve(rxn_val, f"{exp}_reactions.py")
    equations_path = _resolve_equations(eq_val, f"{exp}_equations.py")
    constants_path = _resolve(kc_val, "reaction_constants.py")
    species_path = _resolve(sp_val, "species.py")

    # If reactions is explicitly configured as diffusion-only (__DIFFUSION_ONLY__), return null reaction module
    if rxn_val == "__DIFFUSION_ONLY__":
        null_mod = make_null_reactions()
        p_dict["reactions_module"] = null_mod
        p_dict["reactions_path"] = None
        return null_mod, None, None

    # If limiters not explicitly specified in p_dict, check if base_dir or cwd has limiters.py
    if lim_val is not None:
        limiters_path = _resolve(lim_val, "limiters.py")
    elif (base_dir / "limiters.py").exists():
        limiters_path = (base_dir / "limiters.py").resolve()
    elif (Path.cwd() / "limiters.py").exists():
        limiters_path = (Path.cwd() / "limiters.py").resolve()
    else:
        limiters_path = None

    if not reactions_path.exists():
        raise FilePathError(
            f"Declarative reactions file not found: '{reactions_path}'. "
            f"Please specify a valid 'reactions' file in p_dict or create '{exp}_reactions.py'.",
            file_path=reactions_path,
        )

    # Determine whether regeneration is needed based on schema fingerprint and mtime timestamps
    needs_regen = False
    reason = ""
    force_regen = bool(p_dict.get("force_regen", False) or p_dict.get("rebuild_equations", False))
    carb_ov = p_dict.get("carbonate_override", p_dict.get("carbonate_equilibrium_chemistry"))
    is_carb_ov = p_dict.get("is_carbonate")

    if force_regen:
        needs_regen = True
        reason = "forced regeneration requested"
    elif not equations_path.exists():
        needs_regen = True
        reason = f"{equations_path.name} does not exist"
    elif "def diagenetic_reactions" not in equations_path.read_text(encoding="utf-8", errors="ignore"):
        needs_regen = True
        reason = f"{equations_path.name} is missing diagenetic_reactions function"
    elif _read_schema_fingerprint(equations_path) is None:
        needs_regen = True
        reason = f"{equations_path.name} uses legacy schema without fingerprint"
    elif is_carb_ov is not None and _read_schema_fingerprint(equations_path) != compute_schema_fingerprint(bool(is_carb_ov), carb_ov):
        needs_regen = True
        reason = f"carbonate/translator schema changed for {equations_path.name}"
    elif reactions_path.stat().st_mtime > equations_path.stat().st_mtime:
        needs_regen = True
        reason = f"{reactions_path.name} is newer than {equations_path.name}"
    elif constants_path.exists() and constants_path.stat().st_mtime > equations_path.stat().st_mtime:
        needs_regen = True
        reason = f"{constants_path.name} is newer than {equations_path.name}"
    elif limiters_path is not None and limiters_path.exists() and limiters_path.stat().st_mtime > equations_path.stat().st_mtime:
        needs_regen = True
        reason = f"{limiters_path.name} is newer than {equations_path.name}"
    elif species_path.exists() and species_path.stat().st_mtime > equations_path.stat().st_mtime:
        needs_regen = True
        reason = f"{species_path.name} is newer than {equations_path.name}"
    elif any(
        m_file.exists() and m_file.stat().st_mtime > equations_path.stat().st_mtime
        for m_file in Path(__file__).resolve().parent.glob("*.py")
    ):
        mantis_dir = Path(__file__).resolve().parent
        newer_files = [
            m.name for m in mantis_dir.glob("*.py")
            if m.stat().st_mtime > equations_path.stat().st_mtime
        ]
        needs_regen = True
        reason = f"mantis codebase updated ({', '.join(newer_files[:3])}{'...' if len(newer_files) > 3 else ''})"

    if needs_regen:
        print(f"[MANTIS] Regenerating {equations_path.name} ({reason})...")
        generate_equations(
            reactions_path=reactions_path,
            equations_path=equations_path,
            kinetic_constants_path=constants_path,
            limiters_path=limiters_path,
            species_path=species_path,
            verbose=False,
            carbonate_override=carb_ov if isinstance(carb_ov, dict) else None,
            is_carbonate_override=bool(is_carb_ov) if is_carb_ov is not None else None,
        )
        importlib.invalidate_caches()

    # Ensure parent directories of equations and limiters are on sys.path for import resolution
    import_dirs = [str(equations_path.parent)]
    if limiters_path is not None:
        import_dirs.append(str(limiters_path.parent))
    for p_dir in import_dirs:
        if p_dir not in sys.path:
            sys.path.insert(0, p_dir)

    # Dynamically load the generated equations module
    mod_name = equations_path.stem
    spec = importlib.util.spec_from_file_location(mod_name, equations_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load equations module from {equations_path}")
    eq_mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = eq_mod
    spec.loader.exec_module(eq_mod)

    # Dynamically load reaction constants function if reaction_constants is not already a callable
    if not callable(p_dict.get("reaction_constants")) and constants_path.exists():
        c_spec = importlib.util.spec_from_file_location(constants_path.stem, constants_path)
        if c_spec and c_spec.loader:
            c_mod = importlib.util.module_from_spec(c_spec)
            c_spec.loader.exec_module(c_mod)
            if hasattr(c_mod, "kinetic_constants") and isinstance(c_mod.kinetic_constants, dict):
                p_dict["reaction_constants"] = c_mod.kinetic_constants
            elif hasattr(c_mod, "get_reaction_constants"):
                p_dict["reaction_constants"] = c_mod.get_reaction_constants

    # Record loaded module and paths in p_dict
    p_dict["reactions_module"] = eq_mod
    p_dict["reactions_path"] = reactions_path
    p_dict["equations_path"] = equations_path

    return eq_mod, reactions_path, equations_path


class ReactionCategory(str):
    """Encapsulates classification metadata for a reaction while acting as a string for backward compatibility."""

    mechanism: str
    phase_archetype: str
    has_solid_reactant: bool
    has_solid_product: bool
    reactants: list[tuple[float, str]]
    products: list[tuple[float, str]]
    canonical_name: str

    def __new__(
        cls,
        value: str,
        *,
        mechanism: str = "general_kinetic",
        phase_archetype: str = "liquid_to_liquid",
        has_solid_reactant: bool = False,
        has_solid_product: bool = False,
        reactants: list[tuple[float, str]] | None = None,
        products: list[tuple[float, str]] | None = None,
        canonical_name: str = "",
    ):
        """Create a reaction category string carrying phase and mechanism metadata."""
        obj = super().__new__(cls, value)
        obj.mechanism = mechanism
        obj.phase_archetype = phase_archetype
        obj.has_solid_reactant = has_solid_reactant
        obj.has_solid_product = has_solid_product
        obj.reactants = reactants or []
        obj.products = products or []
        obj.canonical_name = canonical_name or value
        return obj


class EquationSystemGenerator:
    """Generates an assembled equations.py module with an analytical chemical Jacobian."""

    def __init__(self, reactions: list[dict[str, Any]], validator: ReactionSystemValidator):
        """Initialize the code generator with reaction definitions and a validator."""
        self.reactions = reactions
        self.validator = validator

    @classmethod
    def classify_reaction(cls, r: dict[str, Any], validator: ReactionSystemValidator | None = None) -> ReactionCategory:
        """Classifies a chemical reaction based on reactant/product phases and mechanism type."""
        r_str = r.get("reaction", "")
        if validator is not None and hasattr(validator, "get_translated_reaction"):
            tr = validator.get_translated_reaction(r)
            reactants = tr.canonical_reactants
            products = tr.canonical_products
            kinetic_r = tr.kinetic_reactants
            is_rev = tr.is_reversible
        else:
            parsed = parse_reaction_string(r_str)
            reactants = parsed.reactants
            products = parsed.products
            kinetic_r = reactants
            is_rev = parsed.is_reversible

        k_val = r.get("k_value_name")

        # 1. Mechanism detection
        _rev_eq_keys = ("rate", "pK_eq", "K_eq", "forward", "backward")
        if r.get("bioenergetics") is not None:
            mechanism = "bioenergetic"
        elif r.get("type") == "reversible_equilibrium" or (
            is_rev and isinstance(k_val, dict) and any(k in k_val for k in _rev_eq_keys)
        ):
            mechanism = "reversible_equilibrium"
        elif (
            is_rev
            or r.get("type") == "reversible_saturation"
            or (isinstance(k_val, dict) and any(k in k_val for k in ("precipitation", "dissolution", "equilibrium")))
        ):
            mechanism = "reversible_saturation"
        elif len(kinetic_r) == 1 and len(products) >= 2:
            mechanism = "disproportionation"
        else:
            mechanism = "general_kinetic"

        # 2. Reactant and product phase detection (ignore balance-only species like H+, H2O, N2, S0)
        if validator is not None:
            r_phases = [validator.get_species_phase(sp) for _, sp in kinetic_r]
            p_phases = [
                validator.get_species_phase(sp)
                for _, sp in products
                if not getattr(getattr(validator, "chem_table", None), "entries", {}).get(sp, object()).__dict__.get("is_balance_only", False)
            ]
        else:
            r_phases = ["liquid" for _ in kinetic_r]
            p_phases = ["liquid" for _ in products]

        has_solid_r = any(p in ("solid", "mixed") for p in r_phases)
        has_solid_p = any(p in ("solid", "mixed") for p in p_phases)

        # 3. Phase archetype assignment
        if not has_solid_r and not has_solid_p:
            phase_archetype = "liquid_to_liquid"
        elif has_solid_r and not has_solid_p:
            phase_archetype = "solid_to_liquid"
        elif not has_solid_r and has_solid_p:
            phase_archetype = "liquid_to_solid"
        else:
            phase_archetype = "solid_transformation"

        # 4. Canonical name is simply the reaction name or phase_mechanism
        r_name = r.get("reaction_name", "")
        canonical_name = r_name or f"{phase_archetype}_{mechanism}"

        return ReactionCategory(
            canonical_name,
            mechanism=mechanism,
            phase_archetype=phase_archetype,
            has_solid_reactant=has_solid_r,
            has_solid_product=has_solid_p,
            reactants=reactants,
            products=products,
            canonical_name=canonical_name,
        )

    def _deduplicate_iso_reactants(
        self,
        kinetic_r: list[tuple[float, str]],
        iso_sp_map: dict[str, str],
    ) -> list[tuple[float, str, str]]:
        """Collect unique isotope-tracked kinetic reactants as ``(coeff, orig_sp, parent_sp)``."""
        seen: set[str] = set()
        cands: list[tuple[float, str, str]] = []
        for coeff, sp in kinetic_r:
            parent_sp = self.validator.get_parent_species(sp)
            if parent_sp in iso_sp_map and parent_sp not in seen:
                seen.add(parent_sp)
                cands.append((coeff, sp, parent_sp))
        return cands

    def _compute_isotope_shares_for_terms(
        self,
        transport_terms: dict[str, float],
        iso_sp_map: dict[str, str],
        iso_elem: str,
    ) -> dict[str, float]:
        """Return atomic flux shares ``{iso_sp: w_j}`` summing to 1.0 across isotope-tracked terms."""
        species_defs = getattr(self.validator, "species_defs", {})
        atoms_map: dict[str, float] = {}
        for sp, t_coeff in transport_terms.items():
            if sp in iso_sp_map:
                n_e = get_element_stoichiometry(species_defs.get(sp), iso_elem or None)
                atoms_map[iso_sp_map[sp]] = float(t_coeff) * n_e
        total_atoms = sum(atoms_map.values())
        if total_atoms <= 1e-30:
            return {}
        return {iso_p: atoms / total_atoms for iso_p, atoms in atoms_map.items()}

    def _compute_isotope_product_shares(
        self,
        tr: TranslatedReaction,
        iso_sp_map: dict[str, str],
        iso_elem: str,
    ) -> dict[str, float]:
        """Return atomic flux shares ``{prod_iso_sp: w_j}`` summing to 1.0 across isotope products."""
        return self._compute_isotope_shares_for_terms(tr.transport_products, iso_sp_map, iso_elem)

    def _get_acid_base_h_deriv_expr(self, sp_tok: str, h_var: str = "_h") -> str | None:
        """Return an analytical Python expression for ``d(spec_frac)/d(Hplus[mol/L])`` if monoprotic acid_base."""
        spec_defs = getattr(self.validator, "speciation_defs", {}) or {}
        for _sys_name, sys_cfg in spec_defs.items():
            if not isinstance(sys_cfg, dict) or sys_cfg.get("type") != "acid_base":
                continue
            sub_sp = sys_cfg.get("species", {})
            if sp_tok not in sub_sp:
                continue
            frac_raw = str(sub_sp[sp_tok].get("fraction", "")).strip()
            consts = sys_cfg.get("constants", {}) or {}
            # Match simple monoprotic forms: "Ka / (Hplus + Ka)" or "Hplus / (Hplus + Ka)"
            m_base = re.fullmatch(r"([A-Za-z0-9_]+)\s*/\s*\(\s*Hplus\s*\+\s*([A-Za-z0-9_]+)\s*\)", frac_raw)
            m_acid = re.fullmatch(r"Hplus\s*/\s*\(\s*Hplus\s*\+\s*([A-Za-z0-9_]+)\s*\)", frac_raw)
            if m_base and m_base.group(1) == m_base.group(2):
                k_sym = m_base.group(1)
                pk_sym = f"p{k_sym}"
                if pk_sym in consts:
                    k_val = 10.0 ** (-float(consts[pk_sym]))
                    return f"(-({k_val!r}) / (({h_var} + ({k_val!r})) ** 2))"
                if k_sym in consts:
                    k_val = float(consts[k_sym])
                    return f"(-({k_val!r}) / (({h_var} + ({k_val!r})) ** 2))"
            elif m_acid:
                k_sym = m_acid.group(1)
                pk_sym = f"p{k_sym}"
                if pk_sym in consts:
                    k_val = 10.0 ** (-float(consts[pk_sym]))
                    return f"(({k_val!r}) / (({h_var} + ({k_val!r})) ** 2))"
                if k_sym in consts:
                    k_val = float(consts[k_sym])
                    return f"(({k_val!r}) / (({h_var} + ({k_val!r})) ** 2))"
        return None

    def _match_pool_fractionation(
        self,
        iso_frac: dict[str, Any] | None,
        iso_sp_map: dict[str, str],
        pool_parent: str,
        pool_iso: str,
        allow_any_in_map: bool = False,
    ) -> tuple[str | None, str | None, str]:
        """Match an ``isotope_fractionation`` entry for a specific reactant pool.

        Returns ``(alpha_name, lim_name, matched_src_parent)``.
        """
        if not iso_frac or not isinstance(iso_frac, dict):
            return None, None, pool_parent

        matched_entry: tuple[str, Any] | None = None
        for f_key, f_val in iso_frac.items():
            f_src = f_key.split(" ")[0]
            f_src_parent = self.validator.get_parent_species(f_src)
            if f_src in (pool_parent, pool_iso) or f_src_parent == pool_parent:
                matched_entry = (f_key, f_val)
                break

        if matched_entry is None and allow_any_in_map:
            for f_key, f_val in iso_frac.items():
                f_src = f_key.split(" ")[0]
                for b_sp, i_sp in iso_sp_map.items():
                    if f_src in (b_sp, i_sp):
                        matched_entry = (f_key, f_val)
                        break
                if matched_entry is not None:
                    break

        if matched_entry is None:
            return None, None, pool_parent

        frac_key, frac_val = matched_entry
        alpha_name: str | None = None
        lim_name: str | None = None
        if isinstance(frac_val, (list, tuple)):
            if len(frac_val) >= 1:
                alpha_name = str(frac_val[0])
                lim_name = str(frac_val[1]) if len(frac_val) >= 2 and frac_val[1] else None
        elif frac_val is not None:
            alpha_name = str(frac_val)

        raw_src = frac_key.split(" ")[0]
        src_sp = raw_src
        for b_sp, i_sp in iso_sp_map.items():
            if raw_src in (b_sp, i_sp):
                src_sp = b_sp
                break
        src_sp = self.validator.get_parent_species(src_sp)
        return alpha_name, lim_name, src_sp

    def _match_branch_fractionations(
        self,
        iso_frac: dict[str, Any] | None,
        iso_sp_map: dict[str, str],
        pool_parent: str,
        pool_iso: str,
        prod_shares: dict[str, float],
    ) -> dict[str, tuple[str, str | None]]:
        """Match product-branch ``isotope_fractionation`` entries for a disproportionation reaction.

        Parses ``"<src> to <dst>"`` keys and returns ``{prod_iso: (alpha_name, lim_name)}``
        for each product branch matching ``prod_shares``.
        """
        if not iso_frac or len(prod_shares) < 2:
            return {}

        iso_to_base = {i_sp: b_sp for b_sp, i_sp in iso_sp_map.items()}
        matched: dict[str, tuple[str, str | None]] = {}
        for f_key, f_val in iso_frac.items():
            if " to " not in f_key:
                continue
            f_src, f_dst = (part.strip() for part in f_key.split(" to ", 1))
            if not (f_src in (pool_parent, pool_iso) or self.validator.get_parent_species(f_src) == pool_parent):
                continue

            target_prod_iso: str | None = None
            for prod_iso in prod_shares:
                base_p = iso_to_base.get(prod_iso, "")
                if f_dst in (prod_iso, base_p) or (base_p and self.validator.get_parent_species(f_dst) == base_p):
                    target_prod_iso = prod_iso
                    break
            if target_prod_iso is None:
                continue

            alpha_name: str | None = None
            lim_name: str | None = None
            if isinstance(f_val, (list, tuple)):
                if len(f_val) >= 1 and f_val[0] is not None:
                    alpha_name = str(f_val[0])
                    lim_name = str(f_val[1]) if len(f_val) >= 2 and f_val[1] else None
            elif f_val is not None:
                alpha_name = str(f_val)

            if alpha_name is not None:
                matched[target_prod_iso] = (alpha_name, lim_name)

        return matched

    def _generate_kinetic_reaction_fn(self, r: dict[str, Any], cat: ReactionCategory) -> list[str]:
        r_name = r.get("reaction_name", "rxn")
        fn_name = f"rxn_{r_name}"
        tr = self.validator.get_translated_reaction(r)
        kinetic_r = tr.kinetic_reactants or tr.canonical_reactants
        has_solid = cat.has_solid_reactant
        k_name = r.get("k_value_name")

        # Select master reactant from transport-backed kinetic reactants (prefer solid/mixed)
        candidates = [
            (coeff, sp) for coeff, sp in kinetic_r
            if self.validator.is_transport_species(self.validator.get_parent_species(sp))
        ]
        if not candidates:
            candidates = kinetic_r

        master_coeff, master_sp = candidates[0]
        for coeff, sp in candidates:
            if self.validator.get_species_phase(sp) in ("solid", "mixed"):
                master_coeff, master_sp = coeff, sp
                break

        master_parent = self.validator.get_parent_species(master_sp)
        # Ensure master_coeff matches stoichiometric coefficient of master_parent in transport_reactants
        if master_parent in tr.transport_reactants:
            master_coeff = float(tr.transport_reactants[master_parent])

        ref_sp = r.get("ref_species")
        ref_coeff = float(r.get("stoich_ref", 1.0))
        if ref_sp:
            if "stoich_ref" not in r:
                if ref_sp in tr.transport_reactants:
                    ref_coeff = float(tr.transport_reactants[ref_sp])
                else:
                    for coeff, sp in kinetic_r:
                        if self.validator.get_parent_species(sp) == ref_sp or sp == ref_sp:
                            ref_coeff = float(coeff)
                            break
        else:
            for coeff, sp in kinetic_r:
                p_sp = self.validator.get_parent_species(sp)
                if isinstance(k_name, str) and (p_sp in k_name or sp in k_name):
                    ref_sp = p_sp
                    ref_coeff = float(tr.transport_reactants.get(p_sp, coeff))
                    break
            if not ref_sp:
                ref_sp = master_parent
                ref_coeff = float(master_coeff)

        other_reactants_entries = []
        for p_sp, t_coeff in tr.transport_reactants.items():
            if p_sp != master_parent:
                if p_sp == "O2" and "POC" in master_parent:
                    other_reactants_entries.append(f'"{p_sp}": getattr(mp, "POC_O2_ratio", {t_coeff})')
                else:
                    other_reactants_entries.append(f'"{p_sp}": {t_coeff}')
        other_reactants_str = "{" + ", ".join(other_reactants_entries) + "}"

        transport_products = dict(tr.transport_products)

        doc_line = f'    """Reaction: {r.get("reaction", "")}'
        if abs(tr.delta_dic) > 1e-12 or abs(tr.delta_ta) > 1e-12:
            doc_line += f' -> transport: {tr.transport_reaction_str}'
        doc_line += '"""'

        lines = [
            f'def {fn_name}(c, k_val, lim, LHS, RHS, RATES, CROSS, mp):',
            doc_line,
            f'    has_solid = {has_solid}',
            f'    k_num = mp.k["{k_name}"] if hasattr(mp, "k") else getattr(k_val, "{k_name}")',
        ]

        def _kinetic_conc_term(sp_tok: str) -> str:
            sp_entry = self.validator.chem_table.entries.get(sp_tok)
            p_sp = sp_entry.transport_parent if sp_entry is not None else self.validator.get_parent_species(sp_tok)
            if sp_tok in ("CO2", "HCO3", "CO3") and p_sp not in self.validator.valid_species and "DIC" in self.validator.valid_species:
                p_sp = "DIC"
            if sp_tok != p_sp:
                spec = self.validator.get_speciation_factor_expr(sp_tok)
                if spec:
                    return f'(getattr(c, "{sp_tok}") if hasattr(c, "{sp_tok}") else (getattr(c, "{p_sp}") * {spec}))'
                return f'(getattr(c, "{sp_tok}") if hasattr(c, "{sp_tok}") else getattr(c, "{p_sp}"))'
            spec = self.validator.get_speciation_factor_expr(sp_tok)
            return f'getattr(c, "{p_sp}")' if not spec else f'(getattr(c, "{p_sp}") * {spec})'

        coeff_expr = 'k_num'
        master_entry = self.validator.chem_table.entries.get(master_sp)
        if master_entry is not None and master_entry.is_carbonate_subspecies and master_parent == "DIC":
            coeff_expr += f' * (getattr(c, "{master_sp}") / np.maximum(getattr(c, "{master_parent}"), 1e-30))'
        else:
            master_spec = self.validator.get_speciation_factor_expr(master_sp)
            if master_spec:
                coeff_expr += f' * {master_spec}'

        rxn_order = r.get("reaction_order", r.get("order"))
        if rxn_order is not None:
            rxn_order = int(rxn_order)
        elif "reactants_in_rate" in r:
            rxn_order = 2 if r["reactants_in_rate"] else 0
        elif "order_from_reactants" in r:
            rxn_order = 2 if r["order_from_reactants"] else 0
        else:
            rxn_order = 1 if len(kinetic_r) == 1 else 2

        if rxn_order == 2:
            for _coeff, sp in kinetic_r:
                p_sp = self.validator.get_parent_species(sp)
                if p_sp == master_parent:
                    continue
                coeff_expr += f' * {_kinetic_conc_term(sp)}'

        for l_name in (r.get("limiters") or []):
            lines.append(f'    _lim_{l_name} = lim["{l_name}_implicit"] if "{l_name}_implicit" in lim else lim["{l_name}"]')
            coeff_expr += f' * _lim_{l_name}'
        for i_name in (r.get("inhibitors") or []):
            lines.append(f'    _inh_{i_name} = lim["{i_name}_inhibit"] if "{i_name}_inhibit" in lim else lim["{i_name}_inhib"]')
            coeff_expr += f' * _inh_{i_name}'

        if rxn_order == 0:
            lines.extend([
                f'    rate_master = {coeff_expr}',
                f'    coeff_master = rate_master / np.maximum(getattr(c, "{master_parent}"), 1e-30)',
            ])
        else:
            lines.extend([
                f'    coeff_master = {coeff_expr}',
                f'    rate_master = coeff_master * getattr(c, "{master_parent}")',
            ])
        lines.extend([
            '    add_coupled_reaction(',
            '        CROSS=CROSS, LHS=LHS, RATES=RATES, mp=mp,',
            f'        master_species={{"{master_parent}": {master_coeff}}},',
            f'        reactants={other_reactants_str},',
            f'        products={transport_products},',
            '        coeff_master=coeff_master, rate_master=rate_master,',
            f'        has_solid=has_solid, reaction_name="{r_name}",',
            f'        ref_species="{ref_sp}", stoich_ref={ref_coeff},',
            '    )',
        ])

        iso_sp_maps = self.validator.derive_isotope_species_maps(r)
        active_iso_maps = [
            (iso_sp_map, self._deduplicate_iso_reactants(kinetic_r, iso_sp_map))
            for iso_sp_map in iso_sp_maps
        ]
        active_iso_maps = [(m, cands) for m, cands in active_iso_maps if cands]
        if active_iso_maps:
            lines.append('    if getattr(mp, "isotopes", False):')
            species_defs = getattr(self.validator, "species_defs", {})
            iso_frac = r.get("isotope_fractionation")
            for iso_idx, (iso_sp_map, iso_r_candidates) in enumerate(active_iso_maps):
                first_iso = iso_sp_map[iso_r_candidates[0][2]]
                iso_elem = self.validator.get_species_element(first_iso) or ""
                iso_suffix = f"_{iso_elem}" if len(iso_sp_maps) > 1 and iso_elem else ""
                prod_shares = self._compute_isotope_product_shares(tr, iso_sp_map, iso_elem)
                multi_pool = len(iso_r_candidates) > 1

                for pool_idx, (cand_coeff, iso_orig_sp, iso_master_parent) in enumerate(iso_r_candidates):
                    iso_master_coeff = float(tr.transport_reactants.get(iso_master_parent, cand_coeff))
                    iso_master = iso_sp_map[iso_master_parent]
                    tag = f"{iso_idx}_{pool_idx}" if multi_pool else f"{iso_idx}"

                    # Build rate coefficient for this isotope pool w.r.t iso_master_parent
                    if rxn_order == 2:
                        iso_coeff_expr = 'k_num'
                        iso_orig_entry = self.validator.chem_table.entries.get(iso_orig_sp)
                        if (
                            iso_orig_entry is not None
                            and iso_orig_entry.is_carbonate_subspecies
                            and iso_master_parent == "DIC"
                        ):
                            iso_coeff_expr += f' * (getattr(c, "{iso_orig_sp}") / np.maximum(getattr(c, "{iso_master_parent}"), 1e-30))'
                        else:
                            iso_spec = self.validator.get_speciation_factor_expr(iso_orig_sp)
                            if iso_spec:
                                iso_coeff_expr += f' * {iso_spec}'
                        for _coeff, sp in kinetic_r:
                            p_sp = self.validator.get_parent_species(sp)
                            if p_sp != iso_master_parent:
                                iso_coeff_expr += f' * {_kinetic_conc_term(sp)}'
                        for l_name in (r.get("limiters") or []):
                            iso_coeff_expr += f' * _lim_{l_name}'
                        for i_name in (r.get("inhibitors") or []):
                            iso_coeff_expr += f' * _inh_{i_name}'
                    elif rxn_order == 1 and iso_master_parent == master_parent:
                        iso_coeff_expr = 'coeff_master'
                    else:
                        iso_coeff_expr = f'rate_master / np.maximum(getattr(c, "{iso_master_parent}"), 1e-30)'

                    branch_fracs = (
                        self._match_branch_fractionations(
                            iso_frac,
                            iso_sp_map,
                            iso_master_parent,
                            iso_master,
                            prod_shares,
                        )
                        if (not multi_pool and len(prod_shares) >= 2)
                        else {}
                    )

                    pool_suffix = f"_{iso_master_parent}" if multi_pool else ""
                    iso_rxn_name = f"{r_name}_iso{iso_suffix}{pool_suffix}"

                    if branch_fracs:
                        src_stoich = get_element_stoichiometry(
                            species_defs.get(iso_master_parent), iso_elem or None
                        )
                        stoich_arg = f", stoich={src_stoich}" if abs(src_stoich - 1.0) > 1e-9 else ""
                        lines.append(f'        _coeff_base_iso_{tag} = {iso_coeff_expr}')
                        alpha_map_entries: list[str] = []
                        for b_idx, (b_prod_iso, (b_alpha_name, b_lim_name)) in enumerate(branch_fracs.items()):
                            b_alpha_expr = (
                                f'1.0 + (getattr(mp, "{b_alpha_name}") - 1.0) * (lim["{b_lim_name}_explicit"] if "{b_lim_name}_explicit" in lim else lim["{b_lim_name}"])'
                                if b_lim_name is not None
                                else f'getattr(mp, "{b_alpha_name}")'
                            )
                            lines.append(f'        _alpha_{tag}_{b_idx} = {b_alpha_expr}')
                            alpha_map_entries.append(f'"{b_prod_iso}": _alpha_{tag}_{b_idx}')
                        alpha_map_str = "{" + ", ".join(alpha_map_entries) + "}"
                        lines.extend([
                            f'        _branch_coeffs_{tag} = calculate_disproportionation_branch_coeffs(',
                            f'            _coeff_base_iso_{tag},',
                            f'            getattr(c, "{iso_master_parent}"),',
                            f'            getattr(c, "{iso_master}"),',
                            f'            {prod_shares},',
                            f'            {alpha_map_str},',
                            f'            eps=1e-30{stoich_arg},',
                            f'            reaction_name="{r_name}",',
                            '        )',
                        ])
                        for prod_iso in prod_shares:
                            lines.extend([
                                '        add_coupled_reaction(',
                                '            CROSS=CROSS, LHS=LHS, RATES=RATES, mp=mp,',
                                f'            master_species={{"{iso_master}": {iso_master_coeff}}},',
                                '            reactants={},',
                                f'            products={{"{prod_iso}": {iso_master_coeff}}},',
                                f'            coeff_master=_branch_coeffs_{tag}["{prod_iso}"],',
                                f'            rate_master=_branch_coeffs_{tag}["{prod_iso}"] * getattr(c, "{iso_master}"),',
                                f'            has_solid=has_solid, reaction_name="{iso_rxn_name}_{prod_iso}",',
                                f'            ref_species="{ref_sp}", stoich_ref={ref_coeff},',
                                '        )',
                            ])
                        continue

                    alpha_name, lim_name, src_sp = self._match_pool_fractionation(
                        iso_frac,
                        iso_sp_map,
                        iso_master_parent,
                        iso_master,
                        allow_any_in_map=not multi_pool,
                    )

                    if alpha_name is not None:
                        src_iso_sp = iso_sp_map.get(src_sp, iso_master)
                        src_stoich = get_element_stoichiometry(
                            species_defs.get(src_sp), iso_elem or None
                        )
                        alpha_expr = (
                            f'1.0 + (getattr(mp, "{alpha_name}", 1.0) - 1.0) * lim.get("{lim_name}_explicit", lim.get("{lim_name}", 1.0))'
                            if lim_name is not None
                            else f'getattr(mp, "{alpha_name}", 1.0)'
                        )
                        stoich_arg = f", stoich={src_stoich}" if abs(src_stoich - 1.0) > 1e-9 else ""
                        lines.extend([
                            f'        _coeff_base_iso_{tag} = {iso_coeff_expr}',
                            f'        _alpha_{tag} = {alpha_expr}',
                            f'        coeff_master_iso_{tag} = calculate_fractionated_rate_coeff(',
                            f'            _coeff_base_iso_{tag}, getattr(c, "{src_sp}"), getattr(c, "{src_iso_sp}"), _alpha_{tag}, eps=1e-30{stoich_arg}',
                            '        )',
                        ])
                        coeff_var_name = f'coeff_master_iso_{tag}'
                    else:
                        lines.append(f'        coeff_master_iso_{tag} = {iso_coeff_expr}')
                        coeff_var_name = f'coeff_master_iso_{tag}'

                    iso_products = {
                        prod_iso: iso_master_coeff * share
                        for prod_iso, share in prod_shares.items()
                    }
                    lines.extend([
                        '        add_coupled_reaction(',
                        '            CROSS=CROSS, LHS=LHS, RATES=RATES, mp=mp,',
                        f'            master_species={{"{iso_master}": {iso_master_coeff}}},',
                        '            reactants={},',
                        f'            products={iso_products},',
                        f'            coeff_master={coeff_var_name}, rate_master={coeff_var_name} * getattr(c, "{iso_master}"),',
                        f'            has_solid=has_solid, reaction_name="{iso_rxn_name}",',
                        f'            ref_species="{ref_sp}", stoich_ref={ref_coeff},',
                        '        )',
                    ])

        if r_name != fn_name:
            lines.append(f'{r_name} = {fn_name}')
        lines.append('')
        return lines

    def _generate_bioenergetic_reaction_fn(self, r: dict[str, Any], cat: ReactionCategory) -> list[str]:
        """Generate a Jin-Bethke bioenergetic-kinetic reaction function: R = V_max * [X] * F_K * F_T."""
        r_name = r.get("reaction_name", "rxn")
        fn_name = f"rxn_{r_name}"
        tr = self.validator.get_translated_reaction(r)
        kinetic_r = tr.kinetic_reactants or tr.canonical_reactants
        has_solid = cat.has_solid_reactant
        k_name = r.get("k_value_name")
        bio_cfg = r.get("bioenergetics") or {}

        # Select master reactant from transport-backed kinetic reactants (prefer solid/mixed)
        candidates = [
            (coeff, sp) for coeff, sp in kinetic_r
            if self.validator.is_transport_species(self.validator.get_parent_species(sp))
        ]
        if not candidates:
            candidates = kinetic_r

        master_coeff, master_sp = candidates[0]
        for coeff, sp in candidates:
            if self.validator.get_species_phase(sp) in ("solid", "mixed"):
                master_coeff, master_sp = coeff, sp
                break

        master_parent = self.validator.get_parent_species(master_sp)
        if master_parent in tr.transport_reactants:
            master_coeff = float(tr.transport_reactants[master_parent])

        ref_sp = r.get("ref_species")
        ref_coeff = float(r.get("stoich_ref", 1.0))
        if ref_sp:
            if "stoich_ref" not in r:
                if ref_sp in tr.transport_reactants:
                    ref_coeff = float(tr.transport_reactants[ref_sp])
                else:
                    for coeff, sp in kinetic_r:
                        if self.validator.get_parent_species(sp) == ref_sp or sp == ref_sp:
                            ref_coeff = float(coeff)
                            break
        else:
            ref_sp = master_parent
            ref_coeff = float(master_coeff)

        other_reactants_entries = []
        for p_sp, t_coeff in tr.transport_reactants.items():
            if p_sp != master_parent:
                other_reactants_entries.append(f'"{p_sp}": {t_coeff}')
        other_reactants_str = "{" + ", ".join(other_reactants_entries) + "}"
        transport_products = dict(tr.transport_products)

        doc_line = f'    """Bioenergetic Reaction (Jin-Bethke): {r.get("reaction", "")}'
        if abs(tr.delta_dic) > 1e-12 or abs(tr.delta_ta) > 1e-12:
            doc_line += f' -> transport: {tr.transport_reaction_str}'
        doc_line += '"""'

        lines = [
            f'def {fn_name}(c, k_val, lim, LHS, RHS, RATES, CROSS, mp):',
            doc_line,
            f'    has_solid = {has_solid}',
            f'    k_num = mp.k["{k_name}"] if hasattr(mp, "k") else getattr(k_val, "{k_name}")',
        ]

        def _kinetic_conc_term(sp_tok: str) -> str:
            sp_entry = self.validator.chem_table.entries.get(sp_tok)
            p_sp = sp_entry.transport_parent if sp_entry is not None else self.validator.get_parent_species(sp_tok)
            if sp_tok in ("CO2", "HCO3", "CO3") and p_sp not in self.validator.valid_species and "DIC" in self.validator.valid_species:
                p_sp = "DIC"
            if sp_tok != p_sp:
                spec = self.validator.get_speciation_factor_expr(sp_tok)
                if spec:
                    return f'(getattr(c, "{sp_tok}") if hasattr(c, "{sp_tok}") else (getattr(c, "{p_sp}") * {spec}))'
                return f'(getattr(c, "{sp_tok}") if hasattr(c, "{sp_tok}") else getattr(c, "{p_sp}"))'
            spec = self.validator.get_speciation_factor_expr(sp_tok)
            return f'getattr(c, "{p_sp}")' if not spec else f'(getattr(c, "{p_sp}") * {spec})'

        # Kinetic factor F_K (and optional biomass [X])
        biomass_sp = r.get("biomass")
        fk_terms: list[str] = ["k_num"]
        if biomass_sp:
            fk_terms.append(f'np.maximum(getattr(c, "{biomass_sp}"), 0.0)')

        # Check if one limiter can be factored implicitly with master_parent
        limiters_defs = getattr(self.validator, "limiters_defs", {})
        master_factored = False
        fk_master_terms: list[str] = list(fk_terms)

        for l_name in (r.get("limiters") or []):
            raw_lim_expr = limiters_defs.get(l_name, "")
            is_implicit_master = (
                not master_factored
                and isinstance(raw_lim_expr, str)
                and "1.0 /" in raw_lim_expr
                and f"c.{master_parent}" in raw_lim_expr
            )
            if is_implicit_master:
                lines.append(f'    _lim_{l_name}_imp = lim["{l_name}_implicit"] if "{l_name}_implicit" in lim else lim["{l_name}"]')
                lines.append(f'    _lim_{l_name}_exp = lim.get("{l_name}_explicit", lim.get("{l_name}", 1.0))')
                fk_master_terms.append(f'_lim_{l_name}_imp')
                fk_terms.append(f'_lim_{l_name}_exp')
                master_factored = True
            else:
                lines.append(f'    _lim_{l_name} = lim.get("{l_name}_explicit", lim.get("{l_name}", 1.0))')
                fk_master_terms.append(f'_lim_{l_name}')
                fk_terms.append(f'_lim_{l_name}')

        for i_name in (r.get("inhibitors") or []):
            lines.append(f'    _inh_{i_name} = lim.get("{i_name}_inhibit", lim.get("{i_name}_inhib", 1.0))')
            fk_master_terms.append(f'_inh_{i_name}')
            fk_terms.append(f'_inh_{i_name}')

        lines.append(f'    _rate_fwd = {" * ".join(fk_terms)}')

        # Thermodynamic factor F_T = max(0, 1 - exp((dGr + m * dG_ATP) / (chi * R * T)))
        chi = float(bio_cfg.get("chi", 1.0))
        m_atp = float(bio_cfg.get("m_atp", 1.0))
        lines.append('    _T_K = np.asarray(getattr(mp, "temp", 25.0), dtype=np.float64) + 273.15')
        lines.append('    _RT = 8.31446261815324e-3 * _T_K')
        if "dGr0" in bio_cfg and bio_cfg["dGr0"] is not None:
            lines.append(f'    _dGr0 = {float(bio_cfg["dGr0"])}')
        else:
            lines.append(f'    _dGr0 = getattr(mp, "bio_dGr0", {{}}).get("{r_name}", 0.0)')

        if "dG_min" in bio_cfg and bio_cfg["dG_min"] is not None:
            lines.append(f'    _dG_thresh = {float(bio_cfg["dG_min"])}')
        elif "dG_atp" in bio_cfg and bio_cfg["dG_atp"] is not None:
            lines.append(f'    _dG_thresh = {m_atp} * {float(bio_cfg["dG_atp"])}')
        else:
            lines.append(f'    _dG_thresh = {m_atp} * float(getattr(mp, "dG_atp", 45.0))')

        # Build ln(Q) from canonical reactants, products, and implied_h2o
        lines.append('    _act_map = getattr(mp, "bio_activity_factors", {})')
        lines.append('    _lnQ = np.zeros_like(_T_K, dtype=np.float64) if np.ndim(_T_K) > 0 else 0.0')

        def _append_ln_activity(coeff: float, sp_tok: str, sign: float) -> None:
            sp_entry = self.validator.chem_table.entries.get(sp_tok)
            sp_phase = sp_entry.phase if sp_entry is not None else self.validator.get_species_phase(sp_tok)
            if sp_phase == "solid":
                return  # Pure solid activity = 1 -> ln(a) = 0
            if sp_tok in ("H2O", "H2O(l)"):
                lines.append(
                    '    _aw = np.maximum(np.asarray(getattr(mp, "water_activity", 1.0), dtype=np.float64), 1e-30)'
                )
                lines.append(f'    _lnQ = _lnQ + ({sign * float(coeff)}) * np.log(_aw)')
                return
            if sp_tok in ("Hplus", "H+", "H^+"):
                lines.append(
                    '    _a_H = np.maximum(getattr(c, "Hplus"), 1e-30) if hasattr(c, "Hplus") '
                    'else (10.0 ** (-np.asarray(getattr(mp, "pH", 7.5), dtype=np.float64)))'
                )
                lines.append(f'    _lnQ = _lnQ + ({sign * float(coeff)}) * np.log(_a_H)')
                return
            conc_expr = _kinetic_conc_term(sp_tok)
            lines.append(
                f'    _af_{sp_tok} = _act_map.get("{sp_tok}", 1.0e-3)'
            )
            lines.append(
                f'    _a_{sp_tok} = np.maximum(np.asarray({conc_expr}, dtype=np.float64) * _af_{sp_tok}, 1.0e-30)'
            )
            lines.append(f'    _lnQ = _lnQ + ({sign * float(coeff)}) * np.log(_a_{sp_tok})')

        has_explicit_h2o = False
        for coeff, sp in tr.canonical_reactants:
            if sp in ("H2O", "H2O(l)"):
                has_explicit_h2o = True
            _append_ln_activity(coeff, sp, -1.0)
        for coeff, sp in tr.canonical_products:
            if sp in ("H2O", "H2O(l)"):
                has_explicit_h2o = True
            _append_ln_activity(coeff, sp, +1.0)
        if tr.implied_h2o is not None and abs(tr.implied_h2o) > 1e-12 and not has_explicit_h2o:
            _append_ln_activity(tr.implied_h2o, "H2O", +1.0)

        lines.extend([
            '    _dGr = _dGr0 + _RT * _lnQ',
            '    _dG_net = _dGr + _dG_thresh',
            f'    _exp_arg = np.minimum(_dG_net / ({chi} * _RT), 0.0)',
            '    _F_T = np.where(_dG_net < 0.0, 1.0 - np.exp(_exp_arg), 0.0)',
            '    if isinstance(lim, dict):',
            f'        lim["F_T_{r_name}"] = _F_T',
            '    if not getattr(mp, "in_solver", False):',
            f'        RATES["dGr_{r_name}"] = _dGr',
            f'        RATES["F_T_{r_name}"] = _F_T',
            '    _rate_net = _rate_fwd * _F_T',
        ])

        if master_factored:
            lines.extend([
                f'    coeff_master = ({" * ".join(fk_master_terms)}) * _F_T',
                '    rate_master = _rate_net',
            ])
        else:
            lines.extend([
                '    rate_master = _rate_net',
                f'    coeff_master = rate_master / np.maximum(getattr(c, "{master_parent}"), 1e-30)',
            ])

        lines.extend([
            '    add_coupled_reaction(',
            '        CROSS=CROSS, LHS=LHS, RATES=RATES, mp=mp,',
            f'        master_species={{"{master_parent}": {master_coeff}}},',
            f'        reactants={other_reactants_str},',
            f'        products={transport_products},',
            '        coeff_master=coeff_master, rate_master=rate_master,',
            f'        has_solid=has_solid, reaction_name="{r_name}",',
            f'        ref_species="{ref_sp}", stoich_ref={ref_coeff},',
            '    )',
        ])

        # Isotope handling (standard unidirectional OR opt-in back-flux modes)
        bf_raw = r.get("isotope_backflux")
        bf_list = bf_raw if isinstance(bf_raw, list) else ([bf_raw] if isinstance(bf_raw, dict) else [])
        rev_bf = [b for b in bf_list if str(b.get("mode", "")).lower().strip() == "reversible"]
        res_bf = [b for b in bf_list if str(b.get("mode", "")).lower().strip() == "reservoir_exchange"]

        iso_sp_maps = self.validator.derive_isotope_species_maps(r)
        active_iso_maps = [
            (iso_sp_map, self._deduplicate_iso_reactants(kinetic_r, iso_sp_map))
            for iso_sp_map in iso_sp_maps
        ]
        active_iso_maps = [(m, cands) for m, cands in active_iso_maps if cands]
        if active_iso_maps:
            lines.append('    if getattr(mp, "isotopes", False):')
            species_defs = getattr(self.validator, "species_defs", {})
            iso_frac = r.get("isotope_fractionation")
            for iso_idx, (iso_sp_map, iso_r_candidates) in enumerate(active_iso_maps):
                iso_master_coeff, _iso_orig_sp, iso_master_parent = iso_r_candidates[0]
                if iso_master_parent in tr.transport_reactants:
                    iso_master_coeff = float(tr.transport_reactants[iso_master_parent])
                iso_master = iso_sp_map[iso_master_parent]
                iso_elem = self.validator.get_species_element(iso_master) or ""
                iso_suffix = f"_{iso_elem}" if len(iso_sp_maps) > 1 and iso_elem else ""
                prod_shares = self._compute_isotope_product_shares(tr, iso_sp_map, iso_elem)
                multi_pool = len(iso_r_candidates) > 1

                # Check if reversible backflux applies to this isotope element/pair
                matched_rev = None
                for rb in rev_bf:
                    rb_elem = rb.get("element")
                    if rb_elem is None or rb_elem == iso_elem or rb.get("reactant") in iso_sp_map:
                        matched_rev = rb
                        break

                if matched_rev is not None:
                    # Holler et al. (2011) / Eckert et al. (2011) reversible forward + backward isotope fluxes
                    alpha_name, lim_name, _src_sp = self._match_pool_fractionation(
                        iso_frac, iso_sp_map, iso_master_parent, iso_master, allow_any_in_map=True
                    )
                    iso_other_reactants: dict[str, float] = {}
                    for p_sp, t_coeff in tr.transport_reactants.items():
                        if p_sp != iso_master_parent and p_sp in iso_sp_map:
                            iso_other_reactants[iso_sp_map[p_sp]] = t_coeff
                    iso_products = {
                        prod_iso: iso_master_coeff * share
                        for prod_iso, share in prod_shares.items()
                    }
                    iso_rxn_name = f"{r_name}_iso{iso_suffix}"
                    lines.append(
                        f'        _iso_fwd_base_{iso_idx} = _rate_fwd / np.maximum(getattr(c, "{iso_master_parent}"), 1e-30)'
                    )
                    if alpha_name is not None:
                        alpha_fwd_expr = (
                            f'1.0 + (getattr(mp, "{alpha_name}", 1.0) - 1.0) * lim.get("{lim_name}_explicit", lim.get("{lim_name}", 1.0))'
                            if lim_name is not None
                            else f'getattr(mp, "{alpha_name}", 1.0)'
                        )
                    elif "alpha_fwd" in matched_rev:
                        af = matched_rev["alpha_fwd"]
                        alpha_fwd_expr = f'getattr(mp, "{af}", 1.0)' if isinstance(af, str) else str(float(af))
                    else:
                        alpha_fwd_expr = "1.0"

                    aeq = matched_rev["alpha_eq"]
                    alpha_eq_expr = f'getattr(mp, "{aeq}", 1.0)' if isinstance(aeq, str) else str(float(aeq))
                    src_stoich = get_element_stoichiometry(
                        species_defs.get(iso_master_parent), iso_elem or None
                    )
                    src_stoich_arg = f", stoich={src_stoich}" if abs(src_stoich - 1.0) > 1e-9 else ""

                    lines.extend([
                        f'        _alpha_fwd_{iso_idx} = {alpha_fwd_expr}',
                        f'        _alpha_eq_{iso_idx} = {alpha_eq_expr}',
                        f'        _alpha_rev_{iso_idx} = _alpha_fwd_{iso_idx} / np.maximum(_alpha_eq_{iso_idx}, 1e-30)',
                        f'        _coeff_fwd_iso_{iso_idx} = calculate_fractionated_rate_coeff(',
                        f'            _iso_fwd_base_{iso_idx}, getattr(c, "{iso_master_parent}"), getattr(c, "{iso_master}"), _alpha_fwd_{iso_idx}, eps=1e-30{src_stoich_arg}',
                        '        )',
                        '        add_coupled_reaction(',
                        '            CROSS=CROSS, LHS=LHS, RATES=RATES, mp=mp,',
                        f'            master_species={{"{iso_master}": {iso_master_coeff}}},',
                        f'            reactants={iso_other_reactants},',
                        f'            products={iso_products},',
                        f'            coeff_master=_coeff_fwd_iso_{iso_idx}, rate_master=_coeff_fwd_iso_{iso_idx} * getattr(c, "{iso_master}"),',
                        f'            has_solid=has_solid, reaction_name="{iso_rxn_name}_fwd",',
                        f'            ref_species="{ref_sp}", stoich_ref={ref_coeff},',
                        '        )',
                    ])
                    # Reverse flux from product -> reactant
                    if iso_products:
                        prod_iso_sp, prod_iso_coeff = next(iter(iso_products.items()))
                        prod_bulk_sp = next(
                            (b for b, i in iso_sp_map.items() if i == prod_iso_sp), prod_iso_sp
                        )
                        prod_stoich = get_element_stoichiometry(
                            species_defs.get(prod_bulk_sp), iso_elem or None
                        )
                        prod_stoich_arg = f", stoich={prod_stoich}" if abs(prod_stoich - 1.0) > 1e-9 else ""
                        rev_products = {iso_master: iso_master_coeff}
                        rev_products.update(iso_other_reactants)
                        rev_other_reactants = {
                            k_p: v_p for k_p, v_p in iso_products.items() if k_p != prod_iso_sp
                        }
                        lines.extend([
                            f'        _rate_rev_bulk_{iso_idx} = _rate_fwd * (1.0 - _F_T)',
                            f'        _iso_rev_base_{iso_idx} = (_rate_rev_bulk_{iso_idx} * ({prod_iso_coeff} / {ref_coeff})) / np.maximum(getattr(c, "{prod_bulk_sp}"), 1e-30)',
                            f'        _coeff_rev_iso_{iso_idx} = calculate_fractionated_rate_coeff(',
                            f'            _iso_rev_base_{iso_idx}, getattr(c, "{prod_bulk_sp}"), getattr(c, "{prod_iso_sp}"), _alpha_rev_{iso_idx}, eps=1e-30{prod_stoich_arg}',
                            '        )',
                            '        add_coupled_reaction(',
                            '            CROSS=CROSS, LHS=LHS, RATES=RATES, mp=mp,',
                            f'            master_species={{"{prod_iso_sp}": {prod_iso_coeff}}},',
                            f'            reactants={rev_other_reactants},',
                            f'            products={rev_products},',
                            f'            coeff_master=_coeff_rev_iso_{iso_idx}, rate_master=_coeff_rev_iso_{iso_idx} * getattr(c, "{prod_iso_sp}"),',
                            f'            has_solid=has_solid, reaction_name="{iso_rxn_name}_rev",',
                            f'            ref_species="{prod_bulk_sp}", stoich_ref={prod_iso_coeff},',
                            '        )',
                        ])
                else:
                    # Standard unidirectional kinetic isotope fractionation gated by F_T (supports multi-pool)
                    for pool_idx, (cand_coeff, _orig_sp, pool_parent) in enumerate(iso_r_candidates):
                        pool_coeff = float(tr.transport_reactants.get(pool_parent, cand_coeff))
                        pool_iso = iso_sp_map[pool_parent]
                        tag = f"{iso_idx}_{pool_idx}" if multi_pool else f"{iso_idx}"
                        lines.append(
                            f'        _iso_base_{tag} = _rate_net / np.maximum(getattr(c, "{pool_parent}"), 1e-30)'
                        )
                        alpha_name, lim_name, src_sp = self._match_pool_fractionation(
                            iso_frac,
                            iso_sp_map,
                            pool_parent,
                            pool_iso,
                            allow_any_in_map=not multi_pool,
                        )
                        if alpha_name is not None:
                            src_iso_sp = iso_sp_map.get(src_sp, pool_iso)
                            src_stoich = get_element_stoichiometry(
                                species_defs.get(src_sp), iso_elem or None
                            )
                            stoich_arg = f", stoich={src_stoich}" if abs(src_stoich - 1.0) > 1e-9 else ""
                            alpha_expr = (
                                f'1.0 + (getattr(mp, "{alpha_name}", 1.0) - 1.0) * lim.get("{lim_name}_explicit", lim.get("{lim_name}", 1.0))'
                                if lim_name is not None
                                else f'getattr(mp, "{alpha_name}", 1.0)'
                            )
                            lines.extend([
                                f'        _alpha_{tag} = {alpha_expr}',
                                f'        coeff_master_iso_{tag} = calculate_fractionated_rate_coeff(',
                                f'            _iso_base_{tag}, getattr(c, "{src_sp}"), getattr(c, "{src_iso_sp}"), _alpha_{tag}, eps=1e-30{stoich_arg}',
                                '        )',
                            ])
                            coeff_var_name = f'coeff_master_iso_{tag}'
                        else:
                            lines.append(f'        coeff_master_iso_{tag} = _iso_base_{tag}')
                            coeff_var_name = f'coeff_master_iso_{tag}'

                        pool_products = {
                            prod_iso: pool_coeff * share
                            for prod_iso, share in prod_shares.items()
                        }
                        pool_suffix = f"_{pool_parent}" if multi_pool else ""
                        iso_rxn_name = f"{r_name}_iso{iso_suffix}{pool_suffix}"
                        lines.extend([
                            '        add_coupled_reaction(',
                            '            CROSS=CROSS, LHS=LHS, RATES=RATES, mp=mp,',
                            f'            master_species={{"{pool_iso}": {pool_coeff}}},',
                            '            reactants={},',
                            f'            products={pool_products},',
                            f'            coeff_master={coeff_var_name}, rate_master={coeff_var_name} * getattr(c, "{pool_iso}"),',
                            f'            has_solid=has_solid, reaction_name="{iso_rxn_name}",',
                            f'            ref_species="{ref_sp}", stoich_ref={ref_coeff},',
                            '        )',
                        ])

            # Reservoir exchange backfluxes (e.g. Wortmann et al. 2007 SO4 <-> H2O oxygen isotope exchange)
            for ex_idx, ex in enumerate(res_bf):
                b_sp = str(ex["bulk_species"])
                i_sp = str(ex["iso_species"])
                kappa = ex["kappa"]
                kappa_expr = f'getattr(mp, "{kappa}", 0.0)' if isinstance(kappa, str) else str(float(kappa))
                basis = str(ex.get("basis", "gross")).lower().strip()
                rate_basis_var = "_rate_fwd" if basis == "gross" else "_rate_net"
                if "f_eq_iso" in ex:
                    feq = ex["f_eq_iso"]
                    feq_expr = f'getattr(mp, "{feq}", 0.5)' if isinstance(feq, str) else str(float(feq))
                    lines.append(f'        _feq_{ex_idx} = {feq_expr}')
                else:
                    # Compute equilibrium fraction from standard_ratio, reservoir_delta, and epsilon_eq / alpha_eq
                    std_r = ex.get("standard_ratio", 2.0052e-3)
                    std_r_expr = f'getattr(mp, "{std_r}", 2.0052e-3)' if isinstance(std_r, str) else str(float(std_r))
                    res_d = ex.get("reservoir_delta", 0.0)
                    res_d_expr = f'getattr(mp, "{res_d}", 0.0)' if isinstance(res_d, str) else str(float(res_d))
                    if "alpha_eq" in ex:
                        aeq = ex["alpha_eq"]
                        aeq_expr = f'getattr(mp, "{aeq}", 1.0)' if isinstance(aeq, str) else str(float(aeq))
                    else:
                        eps_eq = ex.get("epsilon_eq", 25.0)
                        eps_expr = f'getattr(mp, "{eps_eq}", 25.0)' if isinstance(eps_eq, str) else str(float(eps_eq))
                        aeq_expr = f'(1.0 + ({eps_expr}) / 1000.0)'
                    track_heavy = bool(ex.get("track_heavy", False))
                    lines.extend([
                        f'        _r_res_{ex_idx} = ({std_r_expr}) * (1.0 + ({res_d_expr}) / 1000.0)',
                        f'        _r_eq_{ex_idx} = _r_res_{ex_idx} * ({aeq_expr})',
                        f'        _feq_{ex_idx} = (_r_eq_{ex_idx} / (1.0 + _r_eq_{ex_idx}))' if track_heavy else f'        _feq_{ex_idx} = (1.0 / (1.0 + _r_eq_{ex_idx}))',
                    ])

                stoich_b = tr.transport_reactants.get(b_sp, tr.transport_products.get(b_sp, 1.0))
                ex_has_solid = self.validator.get_species_phase(b_sp) in ("solid", "mixed")
                lines.extend([
                    f'        _b_ex_{ex_idx} = ({kappa_expr}) * ({rate_basis_var}) * ({stoich_b} / {ref_coeff})',
                    '        apply_reservoir_isotope_exchange(',
                    '            LHS=LHS, RATES=RATES, mp=mp,',
                    f'            bulk_species="{b_sp}", iso_species="{i_sp}",',
                    f'            c_bulk=getattr(c, "{b_sp}"), c_iso=getattr(c, "{i_sp}"),',
                    f'            exchange_flux=_b_ex_{ex_idx}, f_eq_iso=_feq_{ex_idx},',
                    f'            has_solid={ex_has_solid}, reaction_name="{r_name}_ex_{ex_idx}",',
                    '        )',
                ])

        if r_name != fn_name:
            lines.append(f'{r_name} = {fn_name}')
        lines.append('')
        return lines

    def _partition_rev_eq_species(
        self,
        tr: TranslatedReaction,
    ) -> tuple[
        list[tuple[float, str, str, str | None, bool]],
        list[tuple[float, str, str]],
        list[tuple[float, str, str, str | None, bool]],
        list[tuple[float, str, str]],
        float,
    ]:
        """Partition canonical reactants and products into aqueous and pure-solid lists."""
        r_aq: list[tuple[float, str, str, str | None, bool]] = []
        r_solids: list[tuple[float, str, str]] = []
        p_aq: list[tuple[float, str, str, str | None, bool]] = []
        p_solids: list[tuple[float, str, str]] = []

        for terms, aq_out, sol_out in (
            (tr.canonical_reactants, r_aq, r_solids),
            (tr.canonical_products, p_aq, p_solids),
        ):
            for coeff, sp in terms:
                entry = self.validator.chem_table.entries.get(sp)
                if entry is not None and entry.is_balance_only:
                    continue
                p_sp = self.validator.get_parent_species(sp)
                phase = self.validator.get_species_phase(sp)
                if phase == "solid":
                    sol_out.append((float(coeff), sp, p_sp))
                else:
                    spec = self.validator.get_speciation_factor_expr(sp)
                    is_carb_sub = bool(entry is not None and entry.is_carbonate_subspecies and p_sp == "DIC")
                    aq_out.append((float(coeff), sp, p_sp, spec, is_carb_sub))

        delta_nu_h = (
            sum(c for c, n in tr.canonical_products if n == "Hplus")
            - sum(c for c, n in tr.canonical_reactants if n == "Hplus")
        )
        return r_aq, r_solids, p_aq, p_solids, float(delta_nu_h)

    def _solid_half_sat_expr(
        self,
        solid_half_sat: Any,
        sp: str,
        p_sp: str,
        k_obj: str = "k_val",
    ) -> str:
        """Return a Python expression for a solid activity switch half-saturation constant."""
        val: Any = None
        if isinstance(solid_half_sat, dict):
            if sp in solid_half_sat:
                val = solid_half_sat[sp]
            elif p_sp in solid_half_sat:
                val = solid_half_sat[p_sp]
        elif solid_half_sat is not None:
            val = solid_half_sat

        if val is None:
            return "1e-6"
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return repr(float(val))
        return f'float(mp.k.get("{val}") if hasattr(mp, "k") and mp.k.get("{val}") is not None else getattr({k_obj}, "{val}", getattr(mp, "{val}", 1e-6)))'

    def _generate_reversible_equilibrium_fn(self, r: dict[str, Any], cat: ReactionCategory) -> list[str]:
        """Generate a unified-phase-basis reversible equilibrium reaction function."""
        r_name = r.get("reaction_name", "reversible_eq")
        fn_name = f"rxn_{r_name}"
        tr = self.validator.get_translated_reaction(r)
        k_name = r.get("k_value_name", {})
        if not isinstance(k_name, dict):
            k_name = {}
        solid_activity = r.get("solid_activity", "unit")
        solid_half_sat = r.get("solid_half_sat")

        r_aq, r_solids, p_aq, p_solids, delta_nu_h = self._partition_rev_eq_species(tr)
        has_any_liquid = bool(r_aq or p_aq or abs(delta_nu_h) > 1e-9)
        has_solid_basis = not has_any_liquid

        is_mode_b = "forward" in k_name and "backward" in k_name
        delta_nu_aq_non_h = sum(c for c, *_ in p_aq) - sum(c for c, *_ in r_aq)
        delta_nu_aq = delta_nu_aq_non_h + delta_nu_h
        use_bounded_split = abs(delta_nu_aq_non_h) < 1e-9

        doc_line = f'    """Reversible equilibrium ({solid_activity} solid activity): {r.get("reaction", "")}'
        if abs(tr.delta_dic) > 1e-12 or abs(tr.delta_ta) > 1e-12:
            doc_line += f' -> transport: {tr.transport_reaction_str}'
        doc_line += '"""'

        lines = [
            f'def {fn_name}(c, k_val, lim, LHS, RHS, RATES, CROSS, mp):',
            doc_line,
            f'    has_solid = {has_solid_basis}',
            '    phi = mp.phi',
        ]

        # 1. Rate constants k_f and k_b (in porewater / unified basis)
        if is_mode_b:
            kf_name = k_name["forward"]
            kb_name = k_name["backward"]
            lines.extend([
                f'    _kf_base = mp.k["{kf_name}"] if hasattr(mp, "k") and "{kf_name}" in mp.k else (getattr(k_val, "{kf_name}") if hasattr(k_val, "{kf_name}") else getattr(mp, "{kf_name}"))',
                f'    _kb_base = mp.k["{kb_name}"] if hasattr(mp, "k") and "{kb_name}" in mp.k else (getattr(k_val, "{kb_name}") if hasattr(k_val, "{kb_name}") else getattr(mp, "{kb_name}"))',
            ])
        else:
            rate_key = k_name["rate"]
            lines.append(
                f'    _k_eq = mp.k["{rate_key}"] if hasattr(mp, "k") and "{rate_key}" in mp.k else (getattr(k_val, "{rate_key}") if hasattr(k_val, "{rate_key}") else getattr(mp, "{rate_key}"))'
            )
            if "pK_eq" in k_name:
                pk_key = k_name["pK_eq"]
                lines.append(
                    f'    _pK_eq = mp.k["{pk_key}"] if hasattr(mp, "k") and "{pk_key}" in mp.k else (getattr(k_val, "{pk_key}") if hasattr(k_val, "{pk_key}") else getattr(mp, "{pk_key}"))'
                )
                if abs(delta_nu_aq) > 1e-12:
                    lines.append(f'    _K_eq_si = (10.0 ** (-_pK_eq)) * (1000.0 ** ({delta_nu_aq}))')
                else:
                    lines.append('    _K_eq_si = 10.0 ** (-_pK_eq)')
            else:
                keq_key = k_name["K_eq"]
                lines.append(
                    f'    _K_eq_si = mp.k["{keq_key}"] if hasattr(mp, "k") and "{keq_key}" in mp.k else (getattr(k_val, "{keq_key}") if hasattr(k_val, "{keq_key}") else getattr(mp, "{keq_key}"))'
                )

            if abs(delta_nu_h) > 1e-9:
                lines.append(
                    '    _k_Hplus = np.asarray(getattr(c, "Hplus")) if hasattr(c, "TA") and hasattr(c, "DIC") and hasattr(c, "Hplus") else getattr(k_val, "Hplus", getattr(mp, "Hplus", 10.0 ** (-float(getattr(mp, "pH", 7.5))) * 1000.0))'
                )
                if abs(delta_nu_h - 1.0) < 1e-9:
                    lines.append('    _K_eff = _K_eq_si / np.maximum(_k_Hplus, 1e-30)')
                else:
                    lines.append(f'    _K_eff = _K_eq_si / (np.maximum(_k_Hplus, 1e-30) ** ({delta_nu_h}))')
            else:
                lines.append('    _K_eff = _K_eq_si')

            if use_bounded_split:
                lines.extend([
                    '    _kf_base = _k_eq * (_K_eff / (1.0 + _K_eff))',
                    '    _kb_base = _k_eq * (1.0 / (1.0 + _K_eff))',
                ])
            else:
                lines.extend([
                    '    _kf_base = _k_eq',
                    '    _kb_base = _k_eq / np.maximum(_K_eff, 1e-30)',
                ])

        # 2. Symmetric limiters and inhibitors (explicit form preserves equilibrium)
        sym_factors: list[str] = []
        for l_name in (r.get("limiters") or []):
            lines.append(f'    _lim_{l_name} = lim["{l_name}_explicit"] if "{l_name}_explicit" in lim else lim["{l_name}"]')
            sym_factors.append(f'_lim_{l_name}')
        for i_name in (r.get("inhibitors") or []):
            lines.append(f'    _inh_{i_name} = lim["{i_name}_inhibit"] if "{i_name}_inhibit" in lim else lim["{i_name}_inhib"]')
            sym_factors.append(f'_inh_{i_name}')

        if sym_factors:
            sym_str = " * ".join(sym_factors)
            lines.extend([
                f'    _kf = _kf_base * {sym_str}',
                f'    _kb = _kb_base * {sym_str}',
            ])
        else:
            lines.extend([
                '    _kf = _kf_base',
                '    _kb = _kb_base',
            ])

        # Helper to emit concentration terms & add_coupled_reaction for one direction
        def _emit_direction(
            tag: str,
            aq_list: list[tuple[float, str, str, str | None, bool]],
            sol_list: list[tuple[float, str, str]],
            src_transport: dict[str, float],
            dst_transport: dict[str, float],
            k_var: str,
            rxn_label: str,
        ) -> str:
            aq_vars: list[tuple[float, str, str, str]] = []
            for idx, (coeff, sp, p_sp, spec, is_carb_sub) in enumerate(aq_list):
                v_c = f"_c_{tag}_aq_{idx}"
                if is_carb_sub:
                    lines.append(f'    {v_c} = np.maximum(np.asarray(getattr(c, "{sp}")), 0.0)')
                elif spec:
                    lines.append(f'    {v_c} = np.maximum(np.asarray(getattr(c, "{p_sp}")), 0.0) * ({spec})')
                else:
                    lines.append(f'    {v_c} = np.maximum(np.asarray(getattr(c, "{p_sp}")), 0.0)')
                aq_vars.append((coeff, sp, p_sp, v_c))

            sol_vars: list[tuple[float, str, str, str, str | None]] = []
            for idx, (coeff, sp, p_sp) in enumerate(sol_list):
                v_raw = f"_c_{tag}_sol_{idx}"
                v_fac = f"_s_{tag}_{idx}"
                lines.append(f'    {v_raw} = np.maximum(np.asarray(getattr(c, "{p_sp}")), 0.0)')
                if solid_activity == "unit":
                    k_hs_expr = self._solid_half_sat_expr(solid_half_sat, sp, p_sp)
                    v_k = f"_K_{tag}_sol_{idx}"
                    lines.append(f'    {v_k} = {k_hs_expr}')
                    lines.append(f'    {v_fac} = {v_raw} / ({v_raw} + {v_k})')
                    sol_vars.append((coeff, sp, p_sp, v_raw, v_k))
                else:
                    sol_vars.append((coeff, sp, p_sp, v_raw, None))

            # Determine master species (prefer transport-backed aqueous species to avoid 0/0)
            master_is_aq = False
            master_idx = 0
            master_parent = ""
            master_coeff = 1.0
            for idx, (coeff, _sp, p_sp, _vc) in enumerate(aq_vars):
                if self.validator.is_transport_species(p_sp):
                    master_is_aq = True
                    master_idx = idx
                    master_parent = p_sp
                    master_coeff = float(src_transport.get(p_sp, coeff))
                    break
            if not master_is_aq:
                for idx, (coeff, _sp, p_sp, _vr, _vk) in enumerate(sol_vars):
                    if self.validator.is_transport_species(p_sp):
                        master_idx = idx
                        master_parent = p_sp
                        master_coeff = float(src_transport.get(p_sp, coeff))
                        break
                if not master_parent and src_transport:
                    master_parent, master_coeff = next(iter(src_transport.items()))

            # Build coeff_master (factored cleanly without dividing by master_parent)
            coeff_terms: list[str] = [k_var]
            if master_is_aq:
                m_c, m_s, m_p, m_vc = aq_vars[master_idx]
                m_entry = self.validator.chem_table.entries.get(m_s)
                if m_entry is not None and m_entry.is_carbonate_subspecies and m_p == "DIC":
                    coeff_terms.append(f'({m_vc} / np.maximum(np.asarray(getattr(c, "{m_p}")), 1e-30))')
                else:
                    m_spec = self.validator.get_speciation_factor_expr(m_s)
                    if m_spec:
                        coeff_terms.append(f'({m_spec})')
                if abs(m_c - 1.0) > 1e-9:
                    coeff_terms.append(f'({m_vc} ** {m_c - 1.0})')
            elif sol_vars:
                m_c, m_s, m_p, m_vr, m_vk = sol_vars[master_idx]
                if solid_activity == "unit" and m_vk is not None:
                    coeff_terms.append(f'np.where({m_vr} > 0.0, 1.0 / ({m_vr} + {m_vk}), 0.0)')
                elif abs(m_c - 1.0) > 1e-9:
                    coeff_terms.append(f'({m_vr} ** {m_c - 1.0})')

            for idx, (coeff, _sp, _p_sp, v_c) in enumerate(aq_vars):
                if master_is_aq and idx == master_idx:
                    continue
                coeff_terms.append(v_c if abs(coeff - 1.0) < 1e-9 else f'({v_c} ** {coeff})')

            for idx, (coeff, _sp, _p_sp, v_raw, v_k_opt) in enumerate(sol_vars):
                if (not master_is_aq) and idx == master_idx:
                    continue
                if solid_activity == "unit" and v_k_opt is not None:
                    coeff_terms.append(f'_s_{tag}_{idx}')
                else:
                    coeff_terms.append(v_raw if abs(coeff - 1.0) < 1e-9 else f'({v_raw} ** {coeff})')

            lines.append(f'    _coeff_{tag} = {" * ".join(coeff_terms)}')
            lines.append(f'    _rate_{tag} = _coeff_{tag} * np.maximum(np.asarray(getattr(c, "{master_parent}")), 0.0)')

            other_src = {k: v for k, v in src_transport.items() if k != master_parent}
            lines.extend([
                '    add_coupled_reaction(',
                '        CROSS=CROSS, LHS=LHS, RATES=RATES, mp=mp,',
                f'        master_species={{"{master_parent}": {master_coeff}}},',
                f'        reactants={other_src},',
                f'        products={dst_transport},',
                f'        coeff_master=_coeff_{tag}, rate_master=_rate_{tag},',
                f'        has_solid=has_solid, reaction_name="{rxn_label}",',
                f'        ref_species="{master_parent}", stoich_ref=1.0,',
                '    )',
            ])
            return f'_rate_{tag}'

        r_fwd_var = _emit_direction(
            "fwd", r_aq, r_solids, dict(tr.transport_reactants), dict(tr.transport_products), "_kf", f"{r_name}_fwd"
        )
        r_rev_var = _emit_direction(
            "rev", p_aq, p_solids, dict(tr.transport_products), dict(tr.transport_reactants), "_kb", f"{r_name}_rev"
        )

        fac_str = "(1.0 - phi)" if has_solid_basis else "phi"
        lines.extend([
            '    if not getattr(mp, "in_solver", False):',
            f'        RATES["r_{r_name}_net"] = {fac_str} * ({r_fwd_var} - {r_rev_var})',
        ])

        # 3. Bidirectional isotope coupling
        iso_sp_maps = self.validator.derive_isotope_species_maps(r)
        r_kinetic = tr.kinetic_reactants or tr.canonical_reactants
        p_kinetic = [
            (coeff, sp) for coeff, sp in tr.canonical_products
            if not getattr(self.validator.chem_table.entries.get(sp, object()), "is_balance_only", False)
        ]

        active_iso_blocks: list[tuple[dict[str, str], list[tuple[float, str, str]], list[tuple[float, str, str]]]] = []
        for iso_sp_map in iso_sp_maps:
            fwd_cands = self._deduplicate_iso_reactants(r_kinetic, iso_sp_map)
            rev_cands = self._deduplicate_iso_reactants(p_kinetic, iso_sp_map)
            if fwd_cands or rev_cands:
                active_iso_blocks.append((iso_sp_map, fwd_cands, rev_cands))

        if active_iso_blocks:
            lines.append('    if getattr(mp, "isotopes", False):')
            species_defs = getattr(self.validator, "species_defs", {})
            iso_frac = r.get("isotope_fractionation")
            for iso_idx, (iso_sp_map, fwd_cands, rev_cands) in enumerate(active_iso_blocks):
                sample_parent = (fwd_cands[0][2] if fwd_cands else rev_cands[0][2])
                iso_elem = self.validator.get_species_element(iso_sp_map[sample_parent]) or ""
                iso_suffix = f"_{iso_elem}" if len(iso_sp_maps) > 1 and iso_elem else ""

                for dir_tag, cands, src_t, dst_t, rate_var in (
                    ("fwd", fwd_cands, tr.transport_reactants, tr.transport_products, r_fwd_var),
                    ("rev", rev_cands, tr.transport_products, tr.transport_reactants, r_rev_var),
                ):
                    if not cands:
                        continue
                    dst_shares = self._compute_isotope_shares_for_terms(dst_t, iso_sp_map, iso_elem)
                    if not dst_shares:
                        continue
                    multi_pool = len(cands) > 1
                    for pool_idx, (cand_coeff, _orig_sp, pool_parent) in enumerate(cands):
                        pool_coeff = float(src_t.get(pool_parent, cand_coeff))
                        pool_iso = iso_sp_map[pool_parent]
                        tag = f"{dir_tag}_{iso_idx}_{pool_idx}" if multi_pool else f"{dir_tag}_{iso_idx}"
                        pool_suffix = f"_{pool_parent}" if multi_pool else ""
                        iso_rxn_name = f"{r_name}_{dir_tag}_iso{iso_suffix}{pool_suffix}"

                        lines.append(
                            f'        _iso_base_{tag} = {rate_var} / np.maximum(np.asarray(getattr(c, "{pool_parent}")), 1e-30)'
                        )
                        alpha_name, lim_name, src_sp = self._match_pool_fractionation(
                            iso_frac, iso_sp_map, pool_parent, pool_iso, allow_any_in_map=False
                        )
                        if alpha_name is not None:
                            src_iso_sp = iso_sp_map.get(src_sp, pool_iso)
                            src_stoich = get_element_stoichiometry(species_defs.get(src_sp), iso_elem or None)
                            alpha_expr = (
                                f'1.0 + (getattr(mp, "{alpha_name}", 1.0) - 1.0) * lim.get("{lim_name}_explicit", lim.get("{lim_name}", 1.0))'
                                if lim_name is not None
                                else f'getattr(mp, "{alpha_name}", 1.0)'
                            )
                            stoich_arg = f", stoich={src_stoich}" if abs(src_stoich - 1.0) > 1e-9 else ""
                            lines.extend([
                                f'        _alpha_{tag} = {alpha_expr}',
                                f'        _coeff_iso_{tag} = calculate_fractionated_rate_coeff(',
                                f'            _iso_base_{tag}, getattr(c, "{src_sp}"), getattr(c, "{src_iso_sp}"), _alpha_{tag}, eps=1e-30{stoich_arg}',
                                '        )',
                            ])
                        else:
                            lines.append(f'        _coeff_iso_{tag} = _iso_base_{tag}')

                        iso_products = {
                            p_iso: pool_coeff * share for p_iso, share in dst_shares.items()
                        }
                        lines.extend([
                            '        add_coupled_reaction(',
                            '            CROSS=CROSS, LHS=LHS, RATES=RATES, mp=mp,',
                            f'            master_species={{"{pool_iso}": {pool_coeff}}},',
                            '            reactants={},',
                            f'            products={iso_products},',
                            f'            coeff_master=_coeff_iso_{tag}, rate_master=_coeff_iso_{tag} * np.maximum(np.asarray(getattr(c, "{pool_iso}")), 0.0),',
                            f'            has_solid=has_solid, reaction_name="{iso_rxn_name}",',
                            f'            ref_species="{pool_parent}", stoich_ref=1.0,',
                            '        )',
                        ])

        if r_name != fn_name:
            lines.append(f'{r_name} = {fn_name}')
        lines.append('')
        return lines

    def _generate_reversible_equilibrium_jacobian(self, r: dict[str, Any], cat: ReactionCategory) -> list[str]:
        """Generate exact analytical Jacobian entries for a reversible_equilibrium reaction."""
        r_name = r.get("reaction_name", "reversible_eq")
        tr = self.validator.get_translated_reaction(r)
        k_name = r.get("k_value_name", {})
        if not isinstance(k_name, dict):
            k_name = {}
        solid_activity = r.get("solid_activity", "unit")
        solid_half_sat = r.get("solid_half_sat")

        r_aq, r_solids, p_aq, p_solids, delta_nu_h = self._partition_rev_eq_species(tr)
        has_any_liquid = bool(r_aq or p_aq or abs(delta_nu_h) > 1e-9)
        has_solid_basis = not has_any_liquid
        fac_var = "solid_fac" if has_solid_basis else "diss_fac"

        is_mode_b = "forward" in k_name and "backward" in k_name
        delta_nu_aq_non_h = sum(c for c, *_ in p_aq) - sum(c for c, *_ in r_aq)
        delta_nu_aq = delta_nu_aq_non_h + delta_nu_h
        use_bounded_split = abs(delta_nu_aq_non_h) < 1e-9

        all_parents = list(
            dict.fromkeys(
                [p for _, _, p, _, _ in r_aq]
                + [p for _, _, p in r_solids]
                + [p for _, _, p, _, _ in p_aq]
                + [p for _, _, p in p_solids]
                + list(tr.transport_reactants.keys())
                + list(tr.transport_products.keys())
            )
        )
        conds = [f'"{p}" in idx' for p in all_parents]
        lines = [
            f'    # Reversible Equilibrium: {r_name} ({r.get("reaction", "")})',
            f'    if {" and ".join(conds)}:',
        ]

        # Extract concentrations
        for p in all_parents:
            lines.append(
                f'        _c_{p} = np.maximum(np.asarray(c["{p}"].value if hasattr(c["{p}"], "value") else c["{p}"], dtype=np.float64), 0.0)'
            )

        # Rate constants k_f, k_b and pH derivatives
        if is_mode_b:
            kf_name = k_name["forward"]
            kb_name = k_name["backward"]
            lines.extend([
                f'        _kf_base = np.asarray(mp.k.get("{kf_name}") if hasattr(mp, "k") and mp.k.get("{kf_name}") is not None else getattr(k, "{kf_name}", getattr(mp, "{kf_name}", 0.0)), dtype=np.float64)',
                f'        _kb_base = np.asarray(mp.k.get("{kb_name}") if hasattr(mp, "k") and mp.k.get("{kb_name}") is not None else getattr(k, "{kb_name}", getattr(mp, "{kb_name}", 0.0)), dtype=np.float64)',
            ])
        else:
            rate_key = k_name["rate"]
            lines.append(
                f'        _k_eq = np.asarray(mp.k.get("{rate_key}") if hasattr(mp, "k") and mp.k.get("{rate_key}") is not None else getattr(k, "{rate_key}", getattr(mp, "{rate_key}", 0.0)), dtype=np.float64)'
            )
            if "pK_eq" in k_name:
                pk_key = k_name["pK_eq"]
                lines.append(
                    f'        _pK_eq = np.asarray(mp.k.get("{pk_key}") if hasattr(mp, "k") and mp.k.get("{pk_key}") is not None else getattr(k, "{pk_key}", getattr(mp, "{pk_key}", 0.0)), dtype=np.float64)'
                )
                if abs(delta_nu_aq) > 1e-12:
                    lines.append(f'        _K_eq_si = (10.0 ** (-_pK_eq)) * (1000.0 ** ({delta_nu_aq}))')
                else:
                    lines.append('        _K_eq_si = 10.0 ** (-_pK_eq)')
            else:
                keq_key = k_name["K_eq"]
                lines.append(
                    f'        _K_eq_si = np.asarray(mp.k.get("{keq_key}") if hasattr(mp, "k") and mp.k.get("{keq_key}") is not None else getattr(k, "{keq_key}", getattr(mp, "{keq_key}", 1.0)), dtype=np.float64)'
                )
            if abs(delta_nu_h) > 1e-9:
                lines.append(
                    '        _h_mol_m3 = (np.asarray(c["Hplus"].value if hasattr(c["Hplus"], "value") else c["Hplus"], dtype=np.float64) if (has_carb and isinstance(c, dict) and "Hplus" in c) else (np.asarray(getattr(c, "Hplus"), dtype=np.float64) if (has_carb and hasattr(c, "Hplus")) else (_h * 1000.0 if has_carb else float(getattr(k, "Hplus", getattr(mp, "Hplus", 10.0 ** (-float(getattr(mp, "pH", 7.5))) * 1000.0))))))'
                )
                if abs(delta_nu_h - 1.0) < 1e-9:
                    lines.append('        _K_eff = _K_eq_si / np.maximum(_h_mol_m3, 1e-30)')
                else:
                    lines.append(f'        _K_eff = _K_eq_si / (np.maximum(_h_mol_m3, 1e-30) ** ({delta_nu_h}))')
            else:
                lines.append('        _K_eff = _K_eq_si')

            if use_bounded_split:
                lines.extend([
                    '        _kf_base = _k_eq * (_K_eff / (1.0 + _K_eff))',
                    '        _kb_base = _k_eq * (1.0 / (1.0 + _K_eff))',
                ])
            else:
                lines.extend([
                    '        _kf_base = _k_eq',
                    '        _kb_base = _k_eq / np.maximum(_K_eff, 1e-30)',
                ])

        sym_factors: list[str] = []
        sym_factor_meta: list[tuple[str, str, str, dict[str, Any] | None]] = []
        for l_name in (r.get("limiters") or []):
            var_l = f'_lim_{l_name}'
            lines.append(f'        {var_l} = lim.get("{l_name}_explicit", lim.get("{l_name}", 1.0))')
            sym_factors.append(var_l)
            resolved_l = _resolve_limiter_def(self.validator.limiters_defs, l_name)
            meta_l = parse_monod_limiter(resolved_l[1]) if resolved_l is not None else None
            d_key_l = f"{resolved_l[0]}_d_explicit" if resolved_l is not None else ""
            sym_factor_meta.append((var_l, l_name, d_key_l, meta_l))
        for i_name in (r.get("inhibitors") or []):
            var_i = f'_inh_{i_name}'
            lines.append(f'        {var_i} = lim["{i_name}_inhibit"] if "{i_name}_inhibit" in lim else lim["{i_name}_inhib"]')
            sym_factors.append(var_i)
            resolved_i = _resolve_limiter_def(self.validator.limiters_defs, i_name)
            meta_i = parse_monod_limiter(resolved_i[1]) if resolved_i is not None else None
            d_key_i = f"{resolved_i[0]}_d_inhibit" if resolved_i is not None else ""
            sym_factor_meta.append((var_i, i_name, d_key_i, meta_i))

        if sym_factors:
            sym_str = " * ".join(sym_factors)
            lines.extend([
                f'        _sym_{r_name} = {sym_str}',
                f'        _kf = _kf_base * _sym_{r_name}',
                f'        _kb = _kb_base * _sym_{r_name}',
            ])
        else:
            lines.extend([
                f'        _sym_{r_name} = 1.0',
                '        _kf = _kf_base',
                '        _kb = _kb_base',
            ])

        # Build species factor arrays and their derivatives for each direction
        def _build_dir_factors(
            tag: str,
            aq_list: list[tuple[float, str, str, str | None, bool]],
            sol_list: list[tuple[float, str, str]],
            k_var: str,
        ) -> tuple[
            list[str],
            dict[str, list[tuple[str, str]]],
            list[tuple[str, str]],
            list[tuple[str, str]],
            list[tuple[str, str]],
        ]:
            all_factor_vars: list[str] = []
            by_parent: dict[str, list[tuple[str, str]]] = {}
            carb_h_terms_ta: list[tuple[str, str]] = []
            carb_h_terms_dic: list[tuple[str, str]] = []
            ab_h_terms: list[tuple[str, str]] = []

            for idx, (coeff, sp, p_sp, spec, is_carb_sub) in enumerate(aq_list):
                f_var = f"_fac_{tag}_aq_{idx}"
                df_var = f"_dfac_{tag}_aq_{idx}"
                if is_carb_sub:
                    lines.append(
                        f'        _v_{tag}_aq_{idx} = np.maximum(_{sp.lower()} if has_carb else np.asarray(c["{sp}"].value if hasattr(c["{sp}"], "value") else c["{sp}"], dtype=np.float64), 0.0)'
                    )
                    if abs(coeff - 1.0) < 1e-9:
                        lines.append(f'        {f_var} = _v_{tag}_aq_{idx}')
                        lines.append(f'        {df_var} = _d{sp.lower()}_ddic if has_carb else np.ones_like(_v_{tag}_aq_{idx})')
                    else:
                        lines.append(f'        {f_var} = _v_{tag}_aq_{idx} ** {coeff}')
                        lines.append(f'        {df_var} = {coeff} * (np.maximum(_v_{tag}_aq_{idx}, 1e-30) ** {coeff - 1.0}) * (_d{sp.lower()}_ddic if has_carb else 1.0)')
                    carb_h_terms_ta.append((f_var, f'({coeff} * (np.maximum(_v_{tag}_aq_{idx}, 1e-30) ** {coeff - 1.0}) * _d{sp.lower()}_dta)' if abs(coeff - 1.0) >= 1e-9 else f'_d{sp.lower()}_dta'))
                    # _dco3_ddic is already accounted for via by_parent["DIC"]
                elif spec:
                    lines.append(f'        _spec_{tag}_aq_{idx} = ({spec})')
                    if abs(coeff - 1.0) < 1e-9:
                        lines.append(f'        {f_var} = _c_{p_sp} * _spec_{tag}_aq_{idx}')
                        lines.append(f'        {df_var} = _spec_{tag}_aq_{idx}')
                    else:
                        lines.append(f'        {f_var} = (_c_{p_sp} * _spec_{tag}_aq_{idx}) ** {coeff}')
                        lines.append(f'        {df_var} = {coeff} * (np.maximum(_c_{p_sp} * _spec_{tag}_aq_{idx}, 1e-30) ** {coeff - 1.0}) * _spec_{tag}_aq_{idx}')
                    dh_spec_expr = self._get_acid_base_h_deriv_expr(sp, h_var="_h")
                    if dh_spec_expr is not None:
                        ab_h_terms.append((f_var, f'_c_{p_sp} * {dh_spec_expr}' if abs(coeff - 1.0) < 1e-9 else f'{coeff} * (np.maximum(_c_{p_sp} * _spec_{tag}_aq_{idx}, 1e-30) ** {coeff - 1.0}) * _c_{p_sp} * {dh_spec_expr}'))
                else:
                    if abs(coeff - 1.0) < 1e-9:
                        lines.append(f'        {f_var} = _c_{p_sp}')
                        lines.append(f'        {df_var} = np.ones_like(_c_{p_sp})')
                    else:
                        lines.append(f'        {f_var} = _c_{p_sp} ** {coeff}')
                        lines.append(f'        {df_var} = {coeff} * (np.maximum(_c_{p_sp}, 1e-30) ** {coeff - 1.0})')

                all_factor_vars.append(f_var)
                by_parent.setdefault(p_sp, []).append((f_var, df_var))

            for idx, (coeff, sp, p_sp) in enumerate(sol_list):
                f_var = f"_fac_{tag}_sol_{idx}"
                df_var = f"_dfac_{tag}_sol_{idx}"
                if solid_activity == "unit":
                    k_hs_expr = self._solid_half_sat_expr(solid_half_sat, sp, p_sp, k_obj="k")
                    lines.append(f'        _K_{tag}_sol_{idx} = {k_hs_expr}')
                    lines.append(f'        {f_var} = _c_{p_sp} / (_c_{p_sp} + _K_{tag}_sol_{idx})')
                    lines.append(f'        {df_var} = _K_{tag}_sol_{idx} / ((_c_{p_sp} + _K_{tag}_sol_{idx}) ** 2)')
                else:
                    if abs(coeff - 1.0) < 1e-9:
                        lines.append(f'        {f_var} = _c_{p_sp}')
                        lines.append(f'        {df_var} = np.ones_like(_c_{p_sp})')
                    else:
                        lines.append(f'        {f_var} = _c_{p_sp} ** {coeff}')
                        lines.append(f'        {df_var} = {coeff} * (np.maximum(_c_{p_sp}, 1e-30) ** {coeff - 1.0})')

                all_factor_vars.append(f_var)
                by_parent.setdefault(p_sp, []).append((f_var, df_var))

            prod_expr = " * ".join(all_factor_vars) if all_factor_vars else "1.0"
            lines.append(f'        _prod_{tag} = {prod_expr}')
            lines.append(f'        _rate_{tag} = {k_var} * _prod_{tag}')
            return all_factor_vars, by_parent, carb_h_terms_ta, carb_h_terms_dic, ab_h_terms

        f_vars, f_by_parent, f_carb_ta, _f_carb_dic, f_ab_h = _build_dir_factors("fwd", r_aq, r_solids, "_kf")
        b_vars, b_by_parent, b_carb_ta, _b_carb_dic, b_ab_h = _build_dir_factors("rev", p_aq, p_solids, "_kb")

        def _emit_dR_by_parent(tag: str, k_var: str, all_vars: list[str], by_parent: dict[str, list[tuple[str, str]]]) -> dict[str, str]:
            dR_map: dict[str, str] = {}
            for p_sp, entries in by_parent.items():
                terms = []
                for f_v, df_v in entries:
                    others = [v for v in all_vars if v != f_v]
                    t = " * ".join([k_var, df_v] + others)
                    terms.append(t)
                d_var = f"_dR_{tag}_d_{p_sp}"
                lines.append(f'        {d_var} = {" + ".join(terms)}')
                dR_map[p_sp] = d_var
            return dR_map

        dRf_map = _emit_dR_by_parent("fwd", "_kf", f_vars, f_by_parent)
        dRb_map = _emit_dR_by_parent("rev", "_kb", b_vars, b_by_parent)

        # Update bulk Jacobian for all species derivatives
        net_stoich: dict[str, float] = {}
        for sp, nu in tr.transport_reactants.items():
            net_stoich[sp] = net_stoich.get(sp, 0.0) - float(nu)
        for sp, nu in tr.transport_products.items():
            net_stoich[sp] = net_stoich.get(sp, 0.0) + float(nu)

        dep_parents = list(dict.fromkeys(list(dRf_map.keys()) + list(dRb_map.keys())))
        for p_m in dep_parents:
            df_part = dRf_map.get(p_m)
            db_part = dRb_map.get(p_m)
            if df_part and db_part:
                expr = f'({df_part} - {db_part})'
            elif df_part:
                expr = df_part
            else:
                expr = f'(-{db_part})'
            lines.append(f'        _dnet_d_{p_m} = {fac_var} * {expr}')
            for s_tgt, nu_net in net_stoich.items():
                if abs(nu_net) > 1e-12:
                    lines.append(f'        J[:, idx["{s_tgt}"], idx["{p_m}"]] += ({nu_net}) * _dnet_d_{p_m}')

        # Carbonate pH coupling (dK_eff/dTA, dK_eff/dDIC, d(spec)/dH, d(carb_sub)/dTA)
        needs_carb_h = (
            (not is_mode_b and abs(delta_nu_h) > 1e-9)
            or bool(f_carb_ta)
            or bool(b_carb_ta)
            or bool(f_ab_h)
            or bool(b_ab_h)
        )
        if needs_carb_h:
            lines.append('        if has_carb:')
            lines.append('            _dnet_dTA_c = np.zeros_like(_rate_fwd)')
            lines.append('            _dnet_dDIC_c = np.zeros_like(_rate_fwd)')
            if not is_mode_b and abs(delta_nu_h) > 1e-9:
                lines.append(f'            _dKeff_dh = (-({delta_nu_h})) * _K_eff / np.maximum(_h_mol_m3, 1e-30)')
                if use_bounded_split:
                    lines.extend([
                        '            _dkf_dKeff = _k_eq / ((1.0 + _K_eff) ** 2)',
                        '            _dkb_dKeff = -_k_eq / ((1.0 + _K_eff) ** 2)',
                    ])
                else:
                    lines.extend([
                        '            _dkf_dKeff = 0.0',
                        '            _dkb_dKeff = -_k_eq / (np.maximum(_K_eff, 1e-30) ** 2)',
                    ])
                lines.extend([
                    f'            _dRnet_dh_mol_m3 = _sym_{r_name} * (_dkf_dKeff * _prod_fwd - _dkb_dKeff * _prod_rev) * _dKeff_dh',
                    '            _dnet_dTA_c = _dnet_dTA_c + _dRnet_dh_mol_m3 * (_dh_dta * 1000.0)',
                    '            _dnet_dDIC_c = _dnet_dDIC_c + _dRnet_dh_mol_m3 * (_dh_ddic * 1000.0)',
                ])
            for _tag, k_var, all_vars, sign_str, ab_list, carb_ta_list in (
                ("fwd", "_kf", f_vars, "+", f_ab_h, f_carb_ta),
                ("rev", "_kb", b_vars, "-", b_ab_h, b_carb_ta),
            ):
                for f_v, dfh_expr in ab_list:
                    others = [v for v in all_vars if v != f_v]
                    d_term = " * ".join([k_var, f"({dfh_expr})"] + others)
                    lines.append(f'            _dnet_dTA_c = _dnet_dTA_c {sign_str} ({d_term}) * _dh_dta')
                    lines.append(f'            _dnet_dDIC_c = _dnet_dDIC_c {sign_str} ({d_term}) * _dh_ddic')
                for f_v, dfta_expr in carb_ta_list:
                    others = [v for v in all_vars if v != f_v]
                    d_term = " * ".join([k_var, f"({dfta_expr})"] + others)
                    lines.append(f'            _dnet_dTA_c = _dnet_dTA_c {sign_str} ({d_term})')
            lines.append(f'            _dnet_dTA_c = {fac_var} * _dnet_dTA_c')
            lines.append(f'            _dnet_dDIC_c = {fac_var} * _dnet_dDIC_c')
            for s_tgt, nu_net in net_stoich.items():
                if abs(nu_net) > 1e-12:
                    lines.append(f'            J[:, idx["{s_tgt}"], idx["TA"]] += ({nu_net}) * _dnet_dTA_c')
                    lines.append(f'            J[:, idx["{s_tgt}"], idx["DIC"]] += ({nu_net}) * _dnet_dDIC_c')

        # Isotope Jacobian entries (bidirectional)
        iso_sp_maps = self.validator.derive_isotope_species_maps(r)
        r_kinetic = tr.kinetic_reactants or tr.canonical_reactants
        p_kinetic = [
            (coeff, sp) for coeff, sp in tr.canonical_products
            if not getattr(self.validator.chem_table.entries.get(sp, object()), "is_balance_only", False)
        ]
        species_defs_j = getattr(self.validator, "species_defs", {})
        for iso_sp_map in iso_sp_maps:
            fwd_cands = self._deduplicate_iso_reactants(r_kinetic, iso_sp_map)
            rev_cands = self._deduplicate_iso_reactants(p_kinetic, iso_sp_map)
            if not (fwd_cands or rev_cands):
                continue
            sample_parent = fwd_cands[0][2] if fwd_cands else rev_cands[0][2]
            iso_elem = self.validator.get_species_element(iso_sp_map[sample_parent]) or ""
            for dir_tag, cands, src_t, dst_t, dR_dir_map, rate_dir_var in (
                ("fwd", fwd_cands, tr.transport_reactants, tr.transport_products, dRf_map, "_rate_fwd"),
                ("rev", rev_cands, tr.transport_products, tr.transport_reactants, dRb_map, "_rate_rev"),
            ):
                if not cands:
                    continue
                dst_shares = self._compute_isotope_shares_for_terms(dst_t, iso_sp_map, iso_elem)
                if not dst_shares:
                    continue
                for cand_coeff, _orig_sp, pool_parent in cands:
                    pool_coeff = float(src_t.get(pool_parent, cand_coeff))
                    pool_iso = iso_sp_map[pool_parent]
                    _std_n, _std_k, std_ratio = self.validator.get_isotope_standard_info(pool_iso, pool_parent)
                    pool_stoich = get_element_stoichiometry(species_defs_j.get(pool_parent), iso_elem or None)
                    f_iso_default = float(pool_stoich / (1.0 + std_ratio))
                    clip_lo = float(0.5 * pool_stoich)
                    clip_hi = float(1.5 * pool_stoich)

                    lines.append(f'        if "{pool_iso}" in idx and getattr(mp, "isotopes", False):')
                    lines.append(
                        f'            _c_i_{dir_tag}_{pool_iso} = np.maximum(np.asarray(c["{pool_iso}"].value if hasattr(c["{pool_iso}"], "value") else c["{pool_iso}"], dtype=np.float64), 0.0)'
                    )
                    lines.append(
                        f'            _r_over_{dir_tag}_{pool_parent} = np.where(_c_{pool_parent} > 1e-30, {rate_dir_var} / np.maximum(_c_{pool_parent}, 1e-30), 0.0)'
                    )
                    lines.append(
                        f'            _f_iso_{dir_tag}_{pool_iso} = np.clip(np.where(_c_{pool_parent} > 1e-30, _c_i_{dir_tag}_{pool_iso} / np.maximum(_c_{pool_parent}, 1e-30), {f_iso_default}), {clip_lo}, {clip_hi})'
                    )
                    # Derivative w.r.t. pool_iso
                    lines.append(
                        f'            _diso_self_{dir_tag}_{pool_iso} = {fac_var} * {pool_coeff} * _r_over_{dir_tag}_{pool_parent}'
                    )
                    lines.append(f'            J[:, idx["{pool_iso}"], idx["{pool_iso}"]] -= _diso_self_{dir_tag}_{pool_iso}')
                    for p_tgt_iso, share in dst_shares.items():
                        lines.append(f'            if "{p_tgt_iso}" in idx:')
                        lines.append(
                            f'                J[:, idx["{p_tgt_iso}"], idx["{pool_iso}"]] += ({share}) * _diso_self_{dir_tag}_{pool_iso}'
                        )
                    # Derivatives w.r.t. bulk species (including -R/c_pool on pool_parent)
                    for p_m, dR_m_var in dR_dir_map.items():
                        if p_m == pool_parent:
                            lines.append(
                                f'            _diso_m = {fac_var} * {pool_coeff} * ({dR_m_var} - _r_over_{dir_tag}_{pool_parent}) * _f_iso_{dir_tag}_{pool_iso}'
                            )
                        else:
                            lines.append(
                                f'            _diso_m = {fac_var} * {pool_coeff} * {dR_m_var} * _f_iso_{dir_tag}_{pool_iso}'
                            )
                        lines.append(f'            J[:, idx["{pool_iso}"], idx["{p_m}"]] -= _diso_m')
                        for p_tgt_iso, share in dst_shares.items():
                            lines.append(f'            if "{p_tgt_iso}" in idx:')
                            lines.append(
                                f'                J[:, idx["{p_tgt_iso}"], idx["{p_m}"]] += ({share}) * _diso_m'
                            )

        # Limiter & inhibitor derivatives for reversible equilibrium reactions
        if sym_factor_meta:
            for f_idx, (_f_var, _f_name, d_key, meta) in enumerate(sym_factor_meta):
                if meta is None:
                    continue
                lim_sp = self.validator.get_parent_species(meta["species"])
                if not self.validator.is_transport_species(lim_sp):
                    lim_sp = meta["species"]
                other_syms = [v for j, v in enumerate(sym_factors) if j != f_idx]
                other_sym_expr = " * ".join(other_syms) if other_syms else "1.0"
                dsym_var = f"_dsym_{f_idx}_{r_name}"
                dnet_var = f"_dnet_sym_{f_idx}_{r_name}"
                lines.append(f'        if "{lim_sp}" in idx:')
                lines.append(f'            {dsym_var} = {other_sym_expr} * lim.get("{d_key}", 0.0)')
                lines.append(
                    f'            {dnet_var} = {fac_var} * {dsym_var} * (_kf_base * _prod_fwd - _kb_base * _prod_rev)'
                )
                for s_tgt, nu_net in net_stoich.items():
                    if abs(nu_net) > 1e-12:
                        lines.append(f'            J[:, idx["{s_tgt}"], idx["{lim_sp}"]] += ({nu_net}) * {dnet_var}')
                for iso_sp_map in iso_sp_maps:
                    fwd_cands_l = self._deduplicate_iso_reactants(r_kinetic, iso_sp_map)
                    rev_cands_l = self._deduplicate_iso_reactants(p_kinetic, iso_sp_map)
                    if not (fwd_cands_l or rev_cands_l):
                        continue
                    sample_parent_l = fwd_cands_l[0][2] if fwd_cands_l else rev_cands_l[0][2]
                    iso_elem_l = self.validator.get_species_element(iso_sp_map[sample_parent_l]) or ""
                    for dir_tag, cands, src_t, dst_t, k_base_var, prod_dir_var in (
                        ("fwd", fwd_cands_l, tr.transport_reactants, tr.transport_products, "_kf_base", "_prod_fwd"),
                        ("rev", rev_cands_l, tr.transport_products, tr.transport_reactants, "_kb_base", "_prod_rev"),
                    ):
                        if not cands:
                            continue
                        dst_shares_l = self._compute_isotope_shares_for_terms(dst_t, iso_sp_map, iso_elem_l)
                        if not dst_shares_l:
                            continue
                        for cand_coeff, _orig_sp, pool_parent in cands:
                            pool_coeff = float(src_t.get(pool_parent, cand_coeff))
                            pool_iso = iso_sp_map[pool_parent]
                            lines.append(f'            if "{pool_iso}" in idx and getattr(mp, "isotopes", False):')
                            lines.append(
                                f'                _diso_sym = {fac_var} * {pool_coeff} * ({dsym_var} * {k_base_var} * {prod_dir_var}) * _f_iso_{dir_tag}_{pool_iso}'
                            )
                            lines.append(f'                J[:, idx["{pool_iso}"], idx["{lim_sp}"]] -= _diso_sym')
                            for p_tgt_iso, share in dst_shares_l.items():
                                lines.append(f'                if "{p_tgt_iso}" in idx:')
                                lines.append(
                                    f'                    J[:, idx["{p_tgt_iso}"], idx["{lim_sp}"]] += ({share}) * _diso_sym'
                                )

        lines.append('')
        return lines

    def _generate_reversible_saturation_fn(self, r: dict[str, Any], cat: ReactionCategory) -> list[str]:
        r_name = r.get("reaction_name", "mineral_saturation")
        fn_name = f"rxn_{r_name}"
        tr = self.validator.get_translated_reaction(r)
        k_name = r.get("k_value_name", {})
        if isinstance(k_name, dict):
            k_prec_name = k_name.get("precipitation", f"{r_name}_isp")
            k_diss_name = k_name.get("dissolution", f"{r_name}_isd")
            k_sp_name = k_name.get("equilibrium", f"{r_name}_sp")
        else:
            k_prec_name = f"{k_name}_isp"
            k_diss_name = f"{k_name}_isd"
            k_sp_name = f"{k_name}_sp"

        # Identify mineral product (solid) and dissolved reactants from canonical reaction
        mineral_candidates = [
            (coeff, sp) for coeff, sp in tr.canonical_products
            if self.validator.get_species_phase(sp) == "solid"
        ]
        if not mineral_candidates:
            mineral_coeff, mineral_sp = tr.canonical_products[0]
        else:
            mineral_coeff, mineral_sp = mineral_candidates[0]
        mineral_parent = self.validator.get_parent_species(mineral_sp)

        reactants_info: list[tuple[float, str, str, str | None, bool]] = []
        for coeff, sp in tr.kinetic_reactants:
            p_sp = self.validator.get_parent_species(sp)
            spec = self.validator.get_speciation_factor_expr(sp)
            sp_entry = self.validator.chem_table.entries.get(sp)
            is_carb_sub = bool(sp_entry is not None and sp_entry.is_carbonate_subspecies and p_sp == "DIC")
            reactants_info.append((coeff, sp, p_sp, spec, is_carb_sub))

        h_denom_power = (
            sum(c for c, n in tr.canonical_products if n == "Hplus")
            - sum(c for c, n in tr.canonical_reactants if n == "Hplus")
        )

        lines = [
            f'def {fn_name}(c, k_val, lim, LHS, RHS, RATES, CROSS, mp):',
            f'    """Reaction: {r.get("reaction", "")} (reversible saturation -> {tr.transport_reaction_str})"""',
            '    phi = mp.phi',
        ]

        # Extract reactant concentration variables
        omega_num_terms = []
        c_val_names = []
        seen_parents: set[str] = set()
        for coeff, sp, p_sp, spec, is_carb_sub in reactants_info:
            v_name = f"{p_sp}_val"
            pw_name = f"{sp}_pw"
            if p_sp not in seen_parents:
                lines.append(f'    {v_name} = np.maximum(np.asarray(c.{p_sp}.value if hasattr(c.{p_sp}, "value") else c.{p_sp}), 1e-20)')
                seen_parents.add(p_sp)
            if is_carb_sub:
                lines.append(f'    {pw_name} = np.maximum(np.asarray(c.{sp}.value if hasattr(c.{sp}, "value") else c.{sp}), 1e-20)')
            elif spec:
                lines.append(f'    {pw_name} = {v_name} * {spec}')
            else:
                lines.append(f'    {pw_name} = {v_name}')
            term = pw_name if coeff == 1.0 else f"({pw_name}**{coeff})"
            omega_num_terms.append(term)
            c_val_names.append((p_sp, v_name, coeff / max(mineral_coeff, 1e-30)))

        # Mineral solid concentration
        lines.append(f'    {mineral_parent}_val = np.maximum(np.asarray(c.{mineral_parent}.value if hasattr(c.{mineral_parent}, "value") else c.{mineral_parent}), 1e-20)')

        # Equilibrium constants and saturation state omega
        eps_expr = (
            repr(float(r["smooth_epsilon"]))
            if "smooth_epsilon" in r
            else 'float(getattr(mp, "fes_smooth_epsilon", getattr(mp, "saturation_smooth_epsilon", 0.01)))'
        )
        lines.extend([
            f'    k_sp = getattr(k_val, "{k_sp_name}") if hasattr(k_val, "{k_sp_name}") else getattr(mp, "{k_sp_name}")',
            f'    k_isp = getattr(k_val, "{k_prec_name}") if hasattr(k_val, "{k_prec_name}") else getattr(mp, "{k_prec_name}")',
            f'    k_isd = getattr(k_val, "{k_diss_name}") if hasattr(k_val, "{k_diss_name}") else getattr(mp, "{k_diss_name}")',
        ])
        if abs(h_denom_power) > 1e-9:
            lines.append(
                '    k_Hplus = np.asarray(getattr(c, "Hplus")) if hasattr(c, "TA") and hasattr(c, "DIC") and hasattr(c, "Hplus") else getattr(k_val, "Hplus", getattr(mp, "Hplus", 10.0 ** (-float(getattr(mp, "pH", 7.5))) * 1000.0))'
            )
            if abs(h_denom_power - 1.0) < 1e-9:
                lines.append('    omega_den = k_Hplus * k_sp + 1e-30')
            else:
                lines.append(f'    omega_den = (k_Hplus ** ({h_denom_power})) * k_sp + 1e-30')
        else:
            lines.append('    omega_den = k_sp + 1e-30')
        lines.extend([
            f'    omega = ({" * ".join(omega_num_terms)}) / omega_den',
            '    is_prec = np.where(omega >= 1.0, 1.0, 0.0)',
            '    is_diss = np.where(omega < 1.0, 1.0, 0.0)',
            f'    epsilon = {eps_expr}',
            '    k_prec_eff = k_isp * is_prec',
            '    df = np.maximum(omega - 1.0, 0.0)',
            '    if epsilon > 0.0:',
            '        u_prec = np.minimum(df / epsilon, 1.0)',
            '        smooth_ramp_prec = (3.0 * u_prec**2 - 2.0 * u_prec**3)',
            '    else:',
            '        smooth_ramp_prec = 1.0',
            '    R_prec = k_prec_eff * df * smooth_ramp_prec',
        ])

        # Dynamic symmetric weighting for precipitation across reactants
        if len(c_val_names) == 2:
            p1, v1, sr1 = c_val_names[0]
            p2, v2, sr2 = c_val_names[1]
            lines.extend([
                f'    w_{p1} = {v2}**2 / ({v1}**2 + {v2}**2 + 1e-30)',
                f'    w_{p2} = 1.0 - w_{p1}',
                f'    prec_coeff_{p1} = (w_{p1} * R_prec) / {v1}',
                f'    prec_rate_{p1} = prec_coeff_{p1} * {v1}',
                f'    prec_coeff_{p2} = (w_{p2} * R_prec) / {v2}',
                f'    prec_rate_{p2} = prec_coeff_{p2} * {v2}',
            ])
            for p_curr, _v_curr, sr_curr in [(p1, v1, sr1), (p2, v2, sr2)]:
                lines.extend([
                    '    add_implicit_coupling_new(',
                    f'        CROSS, RATES, LHS, target_species="{mineral_parent}", source_species="{p_curr}",',
                    f'        coeff=prec_coeff_{p_curr}, rate=prec_rate_{p_curr}, mp=mp, has_solid=False,',
                    f'        add_lhs_sink=False, stoich_ratio={1.0 / sr_curr},',
                    '    )',
                ])
            lines.extend([
                f'    add_implicit_sink(LHS, RATES, "{p1}", prec_coeff_{p1} * {sr1}, prec_rate_{p1} * {sr1}, mp=mp, has_solid=False)',
                f'    add_implicit_sink(LHS, RATES, "{p2}", prec_coeff_{p2} * {sr2}, prec_rate_{p2} * {sr2}, mp=mp, has_solid=False)',
                f'    CROSS["{p1}"].append(("{p2}", -prec_coeff_{p2} * {sr1} * phi))',
                f'    RATES["{p1}"] -= prec_rate_{p2} * {sr1} * phi',
                f'    CROSS["{p2}"].append(("{p1}", -prec_coeff_{p1} * {sr2} * phi))',
                f'    RATES["{p2}"] -= prec_rate_{p1} * {sr2} * phi',
            ])
        else:
            p1, v1, sr1 = c_val_names[0]
            lines.extend([
                f'    prec_coeff_{p1} = R_prec / {v1}',
                f'    prec_rate_{p1} = prec_coeff_{p1} * {v1}',
                '    add_implicit_coupling_new(',
                f'        CROSS, RATES, LHS, target_species="{mineral_parent}", source_species="{p1}",',
                f'        coeff=prec_coeff_{p1}, rate=prec_rate_{p1}, mp=mp, has_solid=False,',
                f'        add_lhs_sink=False, stoich_ratio={1.0 / sr1},',
                '    )',
                f'    add_implicit_sink(LHS, RATES, "{p1}", prec_coeff_{p1} * {sr1}, prec_rate_{p1} * {sr1}, mp=mp, has_solid=False)',
            ])

        # Exact translated alkalinity coupling in forward precipitation direction
        if abs(tr.delta_ta) > 1e-12 and "TA" in getattr(self.validator, "species_defs", {}):
            ta_scale = tr.delta_ta / max(mineral_coeff, 1e-30)
            lines.extend([
                '    if "TA" in RATES:',
                f'        RATES["TA"] += ({ta_scale}) * R_prec * phi',
            ])

        # Dissolution of solid mineral
        lines.extend([
            '    k_diss_eff = k_isd * is_diss',
            '    us = np.maximum(1.0 - omega, 0.0)',
            '    if epsilon > 0.0:',
            '        u_diss = np.minimum(us / epsilon, 1.0)',
            '        smooth_ramp_diss = (3.0 * u_diss**2 - 2.0 * u_diss**3)',
            '    else:',
            '        smooth_ramp_diss = 1.0',
            f'    diss_coeff_{mineral_parent} = k_diss_eff * us * smooth_ramp_diss',
            f'    diss_rate_{mineral_parent} = diss_coeff_{mineral_parent} * {mineral_parent}_val',
        ])
        for idx, (p_curr, _v_curr, sr_curr) in enumerate(c_val_names):
            lines.extend([
                '    add_implicit_coupling_new(',
                f'        CROSS, RATES, LHS, target_species="{p_curr}", source_species="{mineral_parent}",',
                f'        coeff=diss_coeff_{mineral_parent}, rate=diss_rate_{mineral_parent}, mp=mp, has_solid=True,',
                f'        add_lhs_sink={idx == 0}, stoich_ratio={sr_curr},',
                '    )',
            ])

        if abs(tr.delta_ta) > 1e-12 and "TA" in getattr(self.validator, "species_defs", {}):
            ta_scale = tr.delta_ta / max(mineral_coeff, 1e-30)
            lines.extend([
                '    if "TA" in RATES:',
                f'        RATES["TA"] -= ({ta_scale}) * diss_rate_{mineral_parent} * (1.0 - phi)',
            ])

        # Isotope handling for reversible saturation (supports both fractionated HS and bulk CO3->DIC)
        iso_sp_maps = self.validator.derive_isotope_species_maps(r)
        for iso_sp_map in iso_sp_maps:
            iso_r = [
                (coeff, sp, p_sp) for coeff, sp, p_sp, _, _ in reactants_info
                if p_sp in iso_sp_map
            ]
            if iso_r and mineral_parent in iso_sp_map:
                _r_coeff, r_sp, r_parent = iso_r[0]
                r_iso = iso_sp_map[r_parent]
                m_iso = iso_sp_map[mineral_parent]

                std_name, std_key, std_ratio = self.validator.get_isotope_standard_info(r_iso, r_parent)

                lines.extend([
                    '    if getattr(mp, "isotopes", False):',
                    f'        std_ratio = getattr(mp, "{std_key}", getattr(mp, "{std_name}_ratio", {std_ratio}))',
                    '        f_iso_default = 1.0 / (1.0 + float(std_ratio))',
                ])
                r_spec = self.validator.get_speciation_factor_expr(r_sp)
                if r_spec:
                    other_eq_species = [
                        s for s, m in getattr(self.validator, "species_defs", {}).items()
                        if isinstance(m, dict) and m.get("equilibrium_of") == r_parent and s != r_sp and not m.get("isotope_of")
                    ]
                    if other_eq_species:
                        other_sp = other_eq_species[0]
                        other_frac = self.validator.get_speciation_factor_expr(other_sp) or f"mp.{other_sp.lower()}_frac"
                        alpha_var = f"{other_sp.lower()}_{r_sp.lower()}_alpha"
                    else:
                        other_frac = f"(1.0 - {r_spec})"
                        alpha_var = f"{r_sp.lower()}_alpha"

                    lines.extend([
                        f'        eq_alpha = getattr(mp, "{alpha_var}", getattr(mp, "h2s_hs_alpha", 1.0))',
                        f'        {r_sp}_iso = partition_equilibrium_isotope(',
                        f'            c.{r_iso}, {r_spec}, {other_frac}, eq_alpha',
                        '        )',
                        f'        {r_sp}_val_np = np.asarray({r_sp}_pw)',
                        f'        {r_sp}_iso_val = np.asarray({r_sp}_iso)',
                        f'        {r_parent}_val_np = np.asarray(c.{r_parent}.value if hasattr(c.{r_parent}, "value") else c.{r_parent})',
                        f'        {r_parent}_iso_val = np.asarray(c.{r_iso}.value if hasattr(c.{r_iso}, "value") else c.{r_iso})',
                        f'        f_iso_{r_sp} = np.where({r_sp}_val_np > 1e-6, {r_sp}_iso_val / ({r_sp}_val_np + 1e-30), f_iso_default)',
                        f'        f_iso_{r_sp} = np.clip(f_iso_{r_sp}, 0.5, 1.5)',
                        f'        f_iso_{r_parent} = np.where({r_parent}_val_np > 1e-6, {r_parent}_iso_val / ({r_parent}_val_np + 1e-30), f_iso_default)',
                        f'        f_iso_{r_parent} = np.clip(f_iso_{r_parent}, 0.5, 1.5)',
                        f'        ratio_iso = np.where(f_iso_{r_parent} > 1e-10, f_iso_{r_sp} / f_iso_{r_parent}, 1.0)',
                        f'        prec_coeff_{r_parent}_iso = prec_coeff_{r_parent} * ratio_iso',
                    ])
                    f_iso_r = f"f_iso_{r_sp}"
                else:
                    lines.extend([
                        f'        {r_parent}_val_np = np.asarray(c.{r_parent}.value if hasattr(c.{r_parent}, "value") else c.{r_parent})',
                        f'        {r_parent}_iso_val = np.asarray(c.{r_iso}.value if hasattr(c.{r_iso}, "value") else c.{r_iso})',
                        f'        f_iso_{r_parent} = np.where({r_parent}_val_np > 1e-6, {r_parent}_iso_val / ({r_parent}_val_np + 1e-30), f_iso_default)',
                        f'        f_iso_{r_parent} = np.clip(f_iso_{r_parent}, 0.5, 1.5)',
                        f'        prec_coeff_{r_parent}_iso = prec_coeff_{r_parent}',
                    ])
                    f_iso_r = f"f_iso_{r_parent}"

                # Couple isotope precipitation
                lines.extend([
                    '        add_implicit_coupling_new(',
                    f'            CROSS, RATES, LHS, target_species="{m_iso}", source_species="{r_iso}",',
                    f'            coeff=prec_coeff_{r_parent}_iso, rate=prec_rate_{r_parent} * {f_iso_r}, mp=mp, has_solid=False,',
                    '            add_lhs_sink=False, stoich_ratio=1.0,',
                    '        )',
                ])
                for p_curr, _, _ in c_val_names:
                    if p_curr != r_parent:
                        lines.extend([
                            '        add_implicit_coupling_new(',
                            f'            CROSS, RATES, LHS, target_species="{m_iso}", source_species="{p_curr}",',
                            f'            coeff=prec_coeff_{p_curr} * {f_iso_r}, rate=prec_rate_{p_curr} * {f_iso_r}, mp=mp, has_solid=False,',
                            '            add_lhs_sink=False, stoich_ratio=1.0,',
                            '        )',
                            f'        CROSS["{r_iso}"].append(("{p_curr}", -prec_coeff_{p_curr} * {f_iso_r} * phi))',
                            f'        RATES["{r_iso}"] -= prec_rate_{p_curr} * {f_iso_r} * phi',
                        ])

                lines.append(f'        add_implicit_sink(LHS, RATES, "{r_iso}", prec_coeff_{r_parent}_iso, prec_rate_{r_parent} * {f_iso_r}, mp=mp, has_solid=False)')

                # Couple isotope dissolution ONLY into tracked isotope species r_iso (not bulk p_curr)
                lines.extend([
                    f'        {mineral_parent}_val_np = np.asarray(c.{mineral_parent}.value if hasattr(c.{mineral_parent}, "value") else c.{mineral_parent})',
                    f'        {m_iso}_val = np.asarray(c.{m_iso}.value if hasattr(c.{m_iso}, "value") else c.{m_iso})',
                    f'        f_iso_{mineral_parent} = np.where({mineral_parent}_val_np > 1e-3, {m_iso}_val / ({mineral_parent}_val_np + 1e-30), {f_iso_r})',
                    f'        f_iso_{mineral_parent} = np.clip(f_iso_{mineral_parent}, 0.5, 1.5)',
                    '        add_implicit_coupling_new(',
                    f'            CROSS, RATES, LHS, target_species="{r_iso}", source_species="{m_iso}",',
                    f'            coeff=diss_coeff_{mineral_parent}, rate=diss_rate_{mineral_parent} * f_iso_{mineral_parent}, mp=mp, has_solid=True,',
                    '            add_lhs_sink=True, stoich_ratio=1.0,',
                    '        )',
                ])

        if r_name != fn_name:
            lines.append(f'{r_name} = {fn_name}')
        lines.append('')
        return lines

    def _generate_reversible_saturation_jacobian(self, r: dict[str, Any], cat: ReactionCategory) -> list[str]:
        r_name = r.get("reaction_name", "mineral_saturation")
        tr = self.validator.get_translated_reaction(r)
        k_name = r.get("k_value_name", {})
        if isinstance(k_name, dict):
            k_prec_name = k_name.get("precipitation", f"{r_name}_isp")
            k_diss_name = k_name.get("dissolution", f"{r_name}_isd")
            k_sp_name = k_name.get("equilibrium", f"{r_name}_sp")
        else:
            k_prec_name = f"{k_name}_isp"
            k_diss_name = f"{k_name}_isd"
            k_sp_name = f"{k_name}_sp"

        mineral_candidates = [
            (coeff, sp) for coeff, sp in tr.canonical_products
            if self.validator.get_species_phase(sp) == "solid"
        ]
        mineral_coeff, mineral_sp = mineral_candidates[0] if mineral_candidates else tr.canonical_products[0]
        mineral_parent = self.validator.get_parent_species(mineral_sp)

        reactants_info: list[tuple[float, str, str, str | None, bool]] = []
        for coeff, sp in tr.kinetic_reactants:
            p_sp = self.validator.get_parent_species(sp)
            spec = self.validator.get_speciation_factor_expr(sp)
            sp_entry = self.validator.chem_table.entries.get(sp)
            is_carb_sub = bool(sp_entry is not None and sp_entry.is_carbonate_subspecies and p_sp == "DIC")
            reactants_info.append((coeff, sp, p_sp, spec, is_carb_sub))

        h_denom_power = (
            sum(c for c, n in tr.canonical_products if n == "Hplus")
            - sum(c for c, n in tr.canonical_reactants if n == "Hplus")
        )
        all_species_needed = list(dict.fromkeys([p for _, _, p, _, _ in reactants_info] + [mineral_parent]))
        conds = [f'"{p}" in idx' for p in all_species_needed]

        lines = [
            f'    # Reversible Saturation: {r_name}',
            f'    if {" and ".join(conds)}:',
        ]
        for p in all_species_needed:
            lines.append(f'        i_{p.lower()} = idx["{p}"]')

        seen_p: set[str] = set()
        for _, sp, p_sp, spec, is_carb_sub in reactants_info:
            v_name = f"{p_sp}_val"
            pw_name = f"{sp}_pw"
            if p_sp not in seen_p:
                lines.append(f'        {v_name} = np.maximum(c["{p_sp}"].value if hasattr(c["{p_sp}"], "value") else c["{p_sp}"], 1e-20)')
                seen_p.add(p_sp)
            if is_carb_sub:
                lines.append(
                    f'        {pw_name} = np.maximum(_{sp.lower()} if has_carb else np.asarray(c["{sp}"].value if hasattr(c["{sp}"], "value") else c["{sp}"]), 1e-20)'
                )
            elif spec:
                lines.append(f'        {pw_name} = {v_name} * ({spec})')
            else:
                lines.append(f'        {pw_name} = {v_name}')

        lines.append(f'        {mineral_parent}_val = np.maximum(c["{mineral_parent}"].value if hasattr(c["{mineral_parent}"], "value") else c["{mineral_parent}"], 1e-20)')

        omega_num = " * ".join([
            (f"{sp}_pw" if coeff == 1.0 else f"({sp}_pw**{coeff})")
            for coeff, sp, _, _, _ in reactants_info
        ])
        eps_expr = (
            repr(float(r["smooth_epsilon"]))
            if "smooth_epsilon" in r
            else 'float(getattr(mp, "fes_smooth_epsilon", getattr(mp, "saturation_smooth_epsilon", 0.01)))'
        )
        lines.extend([
            f'        k_min_sp = np.asarray(getattr(k, "{k_sp_name}") if hasattr(k, "{k_sp_name}") else getattr(mp, "{k_sp_name}"), dtype=np.float64)',
            f'        k_min_isp = float(getattr(k, "{k_prec_name}") if hasattr(k, "{k_prec_name}") else getattr(mp, "{k_prec_name}"))',
            f'        k_min_isd = float(getattr(k, "{k_diss_name}") if hasattr(k, "{k_diss_name}") else getattr(mp, "{k_diss_name}"))',
        ])
        if abs(h_denom_power) > 1e-9:
            lines.append(
                '        k_Hplus = np.asarray(getattr(c, "Hplus")) if has_carb and hasattr(c, "Hplus") else float(getattr(k, "Hplus", getattr(mp, "Hplus", 10.0 ** (-float(getattr(mp, "pH", 7.5))) * 1000.0)))'
            )
            den_str = "(k_Hplus * k_min_sp + 1e-30)" if abs(h_denom_power - 1.0) < 1e-9 else f"((k_Hplus ** ({h_denom_power})) * k_min_sp + 1e-30)"
        else:
            den_str = "(k_min_sp + 1e-30)"
        lines.append(f'        omega = ({omega_num}) / {den_str}')

        # Derivatives of omega w.r.t reactants
        for coeff_i, sp_i, p_i, spec_i, is_carb_sub_i in reactants_info:
            other_pw = [
                (f"{sp}_pw" if coeff_o == 1.0 else f"({sp}_pw**{coeff_o})")
                for coeff_o, sp, p_other, _, _ in reactants_info
                if p_other != p_i
            ]
            if is_carb_sub_i:
                fac_i = f"_d{sp_i.lower()}_ddic" if abs(coeff_i - 1.0) < 1e-9 else f"({coeff_i} * ({sp_i}_pw**{coeff_i - 1.0}) * _d{sp_i.lower()}_ddic)"
            elif spec_i:
                fac_i = f"({spec_i})" if abs(coeff_i - 1.0) < 1e-9 else f"({coeff_i} * ({sp_i}_pw**{coeff_i - 1.0}) * ({spec_i}))"
            else:
                fac_i = "1.0" if abs(coeff_i - 1.0) < 1e-9 else f"({coeff_i} * ({p_i}_val**{coeff_i - 1.0}))"
            term_num = f"{fac_i} * " + " * ".join(other_pw) if other_pw else fac_i
            lines.append(f'        d_omega_d{p_i} = ({term_num}) / {den_str}')

        lines.extend([
            f'        eps_sm = {eps_expr}',
            '        is_prec = omega >= 1.0',
            '        df_p = np.maximum(omega - 1.0, 0.0)',
            '        if eps_sm > 0.0:',
            '            u_p = np.clip(df_p / eps_sm, 0.0, 1.0)',
            '            S_p = 3.0 * u_p**2 - 2.0 * u_p**3',
            '            dS_du = np.where((u_p > 0.0) & (u_p < 1.0), 6.0 * u_p * (1.0 - u_p), 0.0)',
            '            dS_p_domega = dS_du / eps_sm',
            '        else:',
            '            S_p = np.ones_like(omega)',
            '            dS_p_domega = np.zeros_like(omega)',
            '        dR_prec_domega = k_min_isp * (S_p + df_p * dS_p_domega) * is_prec',
            '        R_prec = k_min_isp * df_p * S_p * is_prec',
        ])

        for _, _, p_i, _, _ in reactants_info:
            lines.append(f'        dRp_d{p_i} = diss_fac * dR_prec_domega * d_omega_d{p_i}')

        lines.extend([
            '        is_diss = omega < 1.0',
            '        us_d = np.maximum(1.0 - omega, 0.0)',
            '        if eps_sm > 0.0:',
            '            u_d = np.clip(us_d / eps_sm, 0.0, 1.0)',
            '            S_d = 3.0 * u_d**2 - 2.0 * u_d**3',
            '            dS_d_du = np.where((u_d > 0.0) & (u_d < 1.0), 6.0 * u_d * (1.0 - u_d), 0.0)',
            '            dS_d_domega = dS_d_du / eps_sm',
            '        else:',
            '            S_d = np.ones_like(omega)',
            '            dS_d_domega = np.zeros_like(omega)',
            f'        dR_diss_domega = -k_min_isd * (S_d + us_d * dS_d_domega) * {mineral_parent}_val * is_diss',
            f'        dR_diss_d{mineral_parent} = k_min_isd * us_d * S_d * is_diss',
            f'        R_diss = k_min_isd * us_d * S_d * {mineral_parent}_val * is_diss',
        ])

        for _, _, p_i, _, _ in reactants_info:
            lines.append(f'        dRd_d{p_i} = solid_fac * dR_diss_domega * d_omega_d{p_i}')
        lines.append(f'        dRd_d{mineral_parent} = solid_fac * dR_diss_d{mineral_parent}')

        for _, _, p_i, _, _ in reactants_info:
            lines.append(f'        d_net_d{p_i} = dRp_d{p_i} - dRd_d{p_i}')
        lines.append(f'        d_net_d{mineral_parent} = -dRd_d{mineral_parent}')

        m_idx = f"i_{mineral_parent.lower()}"
        for _, _, p_i, _, _ in reactants_info:
            p_idx = f"i_{p_i.lower()}"
            lines.append(f'        J[:, {m_idx}, {p_idx}] += d_net_d{p_i}')
            for coeff_t, _, p_target, _, _ in reactants_info:
                p_tgt_idx = f"i_{p_target.lower()}"
                lines.append(f'        J[:, {p_tgt_idx}, {p_idx}] -= ({coeff_t}) * d_net_d{p_i}')

        lines.append(f'        J[:, {m_idx}, {m_idx}] += d_net_d{mineral_parent}')
        for coeff_t, _, p_target, _, _ in reactants_info:
            p_tgt_idx = f"i_{p_target.lower()}"
            lines.append(f'        J[:, {p_tgt_idx}, {m_idx}] -= ({coeff_t}) * d_net_d{mineral_parent}')

        # Handle indirect carbonate coupling (domega/dTA, domega/dDIC, and d(TA)/d(...))
        has_carb_sub_r = any(ic for _, _, _, _, ic in reactants_info)
        if abs(h_denom_power) > 1e-9:
            lines.extend([
                '        if has_carb:',
                '            _Ka1_h2s = 10.0 ** (-float(getattr(mp, "pKa1_H2S", 7.0))) if hasattr(mp, "pKa1_H2S") else float(getattr(mp, "K_a1_h2s", 10.0 ** (-7.0)))',
                '            _domega_dh = -omega * (1.0 / (_h + 1e-30) + 1.0 / (_h + _Ka1_h2s + 1e-30))',
                '            _d_net_dTA = (dR_prec_domega * diss_fac - dR_diss_domega * solid_fac) * _domega_dh * _dh_dta',
                '            _d_net_dDIC = (dR_prec_domega * diss_fac - dR_diss_domega * solid_fac) * _domega_dh * _dh_ddic',
                f'            J[:, {m_idx}, idx["TA"]] += _d_net_dTA',
                f'            J[:, {m_idx}, idx["DIC"]] += _d_net_dDIC',
            ])
            for coeff_t, _, p_target, _, _ in reactants_info:
                p_tgt_idx = f"i_{p_target.lower()}"
                lines.extend([
                    f'            J[:, {p_tgt_idx}, idx["TA"]] -= ({coeff_t}) * _d_net_dTA',
                    f'            J[:, {p_tgt_idx}, idx["DIC"]] -= ({coeff_t}) * _d_net_dDIC',
                ])
        elif has_carb_sub_r:
            # e.g. CO3^2- depends on TA via _dco3_dta
            carb_sub_items = [c_info for c_info in reactants_info if c_info[4]]
            _, c_sp, _, _, _ = carb_sub_items[0]
            other_pw = [
                (f"{sp}_pw" if coeff_o == 1.0 else f"({sp}_pw**{coeff_o})")
                for coeff_o, sp, _, _, is_cs in reactants_info
                if not is_cs
            ]
            num_ta = (f"_d{c_sp.lower()}_dta * " + " * ".join(other_pw)) if other_pw else f"_d{c_sp.lower()}_dta"
            lines.extend([
                '        if has_carb:',
                f'            _domega_dta = ({num_ta}) / {den_str}',
                '            _d_net_dTA = (dR_prec_domega * diss_fac - dR_diss_domega * solid_fac) * _domega_dta',
                f'            J[:, {m_idx}, idx["TA"]] += _d_net_dTA',
            ])
            for coeff_t, _, p_target, _, _ in reactants_info:
                p_tgt_idx = f"i_{p_target.lower()}"
                lines.append(f'            J[:, {p_tgt_idx}, idx["TA"]] -= ({coeff_t}) * _d_net_dTA')

        if abs(tr.delta_ta) > 1e-12 and "TA" in getattr(self.validator, "species_defs", {}):
            ta_scale = tr.delta_ta / max(mineral_coeff, 1e-30)
            lines.append('        if "TA" in idx:')
            for _, _, p_i, _, _ in reactants_info:
                p_idx = f"i_{p_i.lower()}"
                lines.append(f'            J[:, idx["TA"], {p_idx}] += ({ta_scale}) * d_net_d{p_i}')
            lines.append(f'            J[:, idx["TA"], {m_idx}] += ({ta_scale}) * d_net_d{mineral_parent}')
            if abs(h_denom_power) > 1e-9:
                lines.extend([
                    '            if has_carb:',
                    f'                J[:, idx["TA"], idx["TA"]] += ({ta_scale}) * _d_net_dTA',
                    f'                J[:, idx["TA"], idx["DIC"]] += ({ta_scale}) * _d_net_dDIC',
                ])
            elif has_carb_sub_r:
                lines.extend([
                    '            if has_carb:',
                    f'                J[:, idx["TA"], idx["TA"]] += ({ta_scale}) * _d_net_dTA',
                ])

        # Isotope Jacobian entries
        iso_sp_maps = self.validator.derive_isotope_species_maps(r)
        for iso_sp_map in iso_sp_maps:
            iso_r = [
                (coeff, sp, p_sp) for coeff, sp, p_sp, _, _ in reactants_info
                if p_sp in iso_sp_map
            ]
            if iso_r and mineral_parent in iso_sp_map:
                _r_coeff, r_sp, r_parent = iso_r[0]
                r_iso = iso_sp_map[r_parent]
                m_iso = iso_sp_map[mineral_parent]
                std_name, std_key, std_ratio = self.validator.get_isotope_standard_info(r_iso, r_parent)

                r_spec = self.validator.get_speciation_factor_expr(r_sp)
                lines.append(f'        if "{m_iso}" in idx and "{r_iso}" in idx and getattr(mp, "isotopes", False):')
                lines.extend([
                    f'            i_{m_iso.lower()} = idx["{m_iso}"]',
                    f'            i_{r_iso.lower()} = idx["{r_iso}"]',
                    f'            std_ratio = getattr(mp, "{std_key}", getattr(mp, "{std_name}_ratio", {std_ratio}))',
                    '            f_iso_default = 1.0 / (1.0 + float(std_ratio))',
                ])
                if r_spec:
                    other_eq_species = [
                        s for s, m in getattr(self.validator, "species_defs", {}).items()
                        if isinstance(m, dict) and m.get("equilibrium_of") == r_parent and s != r_sp and not m.get("isotope_of")
                    ]
                    if other_eq_species:
                        other_sp = other_eq_species[0]
                        other_frac = self.validator.get_speciation_factor_expr(other_sp) or f"mp.{other_sp.lower()}_frac"
                        alpha_var = f"{other_sp.lower()}_{r_sp.lower()}_alpha"
                    else:
                        other_frac = f"(1.0 - {r_spec})"
                        alpha_var = f"{r_sp.lower()}_alpha"
                    lines.extend([
                        f'            eq_alpha = getattr(mp, "{alpha_var}", getattr(mp, "h2s_hs_alpha", 1.0))',
                        f'            {r_sp}_iso = partition_equilibrium_isotope(',
                        f'                c["{r_iso}"].value if hasattr(c["{r_iso}"], "value") else c["{r_iso}"],',
                        f'                {r_spec}, {other_frac}, eq_alpha,',
                        '            )',
                        f'            mask_r = {r_sp}_pw > 1e-6',
                        f'            f_iso_r = np.where(mask_r, np.asarray({r_sp}_iso) / ({r_sp}_pw + 1e-30), f_iso_default)',
                        '            f_iso_r = np.clip(f_iso_r, 0.5, 1.5)',
                    ])
                else:
                    lines.extend([
                        f'            mask_r = {r_parent}_val > 1e-6',
                        f'            {r_iso}_val_j = np.asarray(c["{r_iso}"].value if hasattr(c["{r_iso}"], "value") else c["{r_iso}"])',
                        f'            f_iso_r = np.where(mask_r, {r_iso}_val_j / ({r_parent}_val + 1e-30), f_iso_default)',
                        '            f_iso_r = np.clip(f_iso_r, 0.5, 1.5)',
                    ])

                lines.append('            R_prec_bulk = diss_fac * R_prec')
                for _, _, p_i, _, _ in reactants_info:
                    if p_i == r_parent:
                        lines.extend([
                            f'            dRp_iso_d{p_i} = dRp_d{p_i} * f_iso_r - np.where(mask_r, (R_prec_bulk / {p_i}_val) * f_iso_r, 0.0)',
                            f'            dRp_iso_d{r_iso} = np.where(is_prec & mask_r, R_prec_bulk / {p_i}_val, 0.0)',
                        ])
                    else:
                        lines.append(f'            dRp_iso_d{p_i} = dRp_d{p_i} * f_iso_r')

                lines.extend([
                    '            R_diss_bulk = solid_fac * R_diss',
                    f'            mask_m = {mineral_parent}_val > 1e-3',
                    f'            {m_iso}_val = np.asarray(c["{m_iso}"].value if hasattr(c["{m_iso}"], "value") else c["{m_iso}"])',
                    f'            f_iso_m = np.where(mask_m, {m_iso}_val / ({mineral_parent}_val + 1e-30), f_iso_r)',
                    '            f_iso_m = np.clip(f_iso_m, 0.5, 1.5)',
                ])
                for _, _, p_i, _, _ in reactants_info:
                    lines.append(f'            dRd_iso_d{p_i} = dRd_d{p_i} * f_iso_m')
                lines.extend([
                    f'            dRd_iso_d{mineral_parent} = np.where(~mask_m, dRd_d{mineral_parent} * f_iso_r, 0.0)',
                    f'            dRd_iso_d{m_iso} = np.where(is_diss & mask_m, R_diss_bulk / {mineral_parent}_val, 0.0)',
                ])

                m_iso_idx = f"i_{m_iso.lower()}"
                r_iso_idx = f"i_{r_iso.lower()}"
                for _, _, p_i, _, _ in reactants_info:
                    p_idx = f"i_{p_i.lower()}"
                    lines.extend([
                        f'            J[:, {m_iso_idx}, {p_idx}] += (dRp_iso_d{p_i} - dRd_iso_d{p_i})',
                        f'            J[:, {r_iso_idx}, {p_idx}] -= (dRp_iso_d{p_i} - dRd_iso_d{p_i})',
                    ])
                lines.extend([
                    f'            J[:, {m_iso_idx}, i_{mineral_parent.lower()}] -= dRd_iso_d{mineral_parent}',
                    f'            J[:, {m_iso_idx}, {r_iso_idx}] += dRp_iso_d{r_iso}',
                    f'            J[:, {m_iso_idx}, {m_iso_idx}] -= dRd_iso_d{m_iso}',
                    f'            J[:, {r_iso_idx}, i_{mineral_parent.lower()}] += dRd_iso_d{mineral_parent}',
                    f'            J[:, {r_iso_idx}, {r_iso_idx}] -= dRp_iso_d{r_iso}',
                    f'            J[:, {r_iso_idx}, {m_iso_idx}] += dRd_iso_d{m_iso}',
                ])
                if abs(h_denom_power) > 1e-9:
                    lines.extend([
                        '            if has_carb:',
                        '                _d_net_dTA_iso = (dR_prec_domega * diss_fac * f_iso_r - dR_diss_domega * solid_fac * f_iso_m) * _domega_dh * _dh_dta',
                        '                _d_net_dDIC_iso = (dR_prec_domega * diss_fac * f_iso_r - dR_diss_domega * solid_fac * f_iso_m) * _domega_dh * _dh_ddic',
                        f'                J[:, {m_iso_idx}, idx["TA"]] += _d_net_dTA_iso',
                        f'                J[:, {m_iso_idx}, idx["DIC"]] += _d_net_dDIC_iso',
                        f'                J[:, {r_iso_idx}, idx["TA"]] -= _d_net_dTA_iso',
                        f'                J[:, {r_iso_idx}, idx["DIC"]] -= _d_net_dDIC_iso',
                    ])

        lines.append('')
        return lines

    def _generate_kinetic_reaction_jacobian(self, r: dict[str, Any], cat: ReactionCategory) -> list[str]:
        r_name = r.get("reaction_name", "rxn")
        k_name = r.get("k_value_name")
        tr = self.validator.get_translated_reaction(r)
        kinetic_r = tr.kinetic_reactants or tr.canonical_reactants
        has_solid = cat.has_solid_reactant
        fac_var = "solid_fac" if has_solid else "diss_fac"

        r_parents = [(coeff, sp, self.validator.get_parent_species(sp)) for coeff, sp in kinetic_r]
        transport_r_list = list(tr.transport_reactants.items())
        transport_p_list = list(tr.transport_products.items())

        ref_sp = r.get("ref_species")
        ref_coeff = float(r.get("stoich_ref", 1.0))
        if ref_sp:
            if "stoich_ref" not in r:
                if ref_sp in tr.transport_reactants:
                    ref_coeff = float(tr.transport_reactants[ref_sp])
                else:
                    for coeff, sp in kinetic_r:
                        if self.validator.get_parent_species(sp) == ref_sp or sp == ref_sp:
                            ref_coeff = float(coeff)
                            break
        else:
            for coeff, sp in kinetic_r:
                p_sp = self.validator.get_parent_species(sp)
                if isinstance(k_name, str) and (p_sp in k_name or sp in k_name):
                    ref_sp = p_sp
                    ref_coeff = float(tr.transport_reactants.get(p_sp, coeff))
                    break
            if not ref_sp:
                ref_sp = r_parents[0][2]
                ref_coeff = float(tr.transport_reactants.get(ref_sp, r_parents[0][0]))

        all_needed_parents = set([p for _, _, p in r_parents] + [p for p, _ in transport_r_list] + [p for p, _ in transport_p_list])
        conds = [f'"{p}" in idx' for p in sorted(all_needed_parents)]
        lines = [
            f'    # Reaction: {r_name} ({r.get("reaction", "")})',
            f'    if {" and ".join(conds)}:',
            f'        _raw_k_{r_name} = mp.k["{k_name}"] if hasattr(mp, "k") else getattr(k, "{k_name}")',
            f'        k_num_{r_name} = np.asarray(_raw_k_{r_name}, dtype=np.float64) if np.ndim(_raw_k_{r_name}) > 0 else float(_raw_k_{r_name})',
        ]
        for p in sorted(all_needed_parents):
            lines.append(f'        c_{p} = np.asarray(c["{p}"].value if hasattr(c["{p}"], "value") else c["{p}"])')

        # Limiters & Inhibitors terms
        lim_terms = []
        lim_meta_entries: list[tuple[str, str, str, dict[str, Any] | None]] = []
        for l_name in (r.get("limiters") or []):
            var_l = f'_lim_{l_name}'
            lines.append(f'        {var_l} = lim["{l_name}_implicit"] if "{l_name}_implicit" in lim else lim["{l_name}"]')
            lim_terms.append(var_l)
            resolved_l = _resolve_limiter_def(self.validator.limiters_defs, l_name)
            meta_l = parse_monod_limiter(resolved_l[1]) if resolved_l is not None else None
            d_key_l = f"{resolved_l[0]}_d_implicit" if resolved_l is not None else ""
            lim_meta_entries.append((var_l, l_name, d_key_l, meta_l))

        for i_name in (r.get("inhibitors") or []):
            var_i = f'_inh_{i_name}'
            lines.append(f'        {var_i} = lim["{i_name}_inhibit"] if "{i_name}_inhibit" in lim else lim["{i_name}_inhib"]')
            lim_terms.append(var_i)
            resolved_i = _resolve_limiter_def(self.validator.limiters_defs, i_name)
            meta_i = parse_monod_limiter(resolved_i[1]) if resolved_i is not None else None
            d_key_i = f"{resolved_i[0]}_d_inhibit" if resolved_i is not None else ""
            lim_meta_entries.append((var_i, i_name, d_key_i, meta_i))

        rxn_order = r.get("reaction_order", r.get("order"))
        if rxn_order is not None:
            rxn_order = int(rxn_order)
        elif "reactants_in_rate" in r:
            rxn_order = 2 if r["reactants_in_rate"] else 0
        elif "order_from_reactants" in r:
            rxn_order = 2 if r["order_from_reactants"] else 0
        else:
            rxn_order = 1 if len(r_parents) == 1 else 2

        if rxn_order == 0:
            lines.append('')
            return lines

        has_poc_reactant = any("POC" in p for _, _, p in r_parents)
        iso_sp_maps = self.validator.derive_isotope_species_maps(r)
        species_defs_j = getattr(self.validator, "species_defs", {})

        def _reactant_conc_expr(sp: str, p: str) -> str:
            sp_e = self.validator.chem_table.entries.get(sp)
            if sp_e is not None and sp_e.is_carbonate_subspecies and p == "DIC":
                return f'_{sp.lower()}'
            spec = self.validator.get_speciation_factor_expr(sp)
            return f'c_{p}' if not spec else f'(c_{p} * ({spec}))'

        def _emit_kinetic_scatter(
            col_sp: str,
            d_var: str,
            indent: str,
            allow_iso_self: bool,
        ) -> None:
            for r_tgt, coeff_r in transport_r_list:
                if r_tgt == "O2" and has_poc_reactant:
                    ratio_str = 'float(getattr(mp, "POC_O2_ratio", 1.0))'
                    lines.append(f'{indent}J[:, idx["{r_tgt}"], idx["{col_sp}"]] -= {ratio_str} * {d_var}')
                else:
                    lines.append(f'{indent}J[:, idx["{r_tgt}"], idx["{col_sp}"]] -= {coeff_r} * {d_var}')
            for p_tgt, coeff_p in transport_p_list:
                lines.append(f'{indent}J[:, idx["{p_tgt}"], idx["{col_sp}"]] += {coeff_p} * {d_var}')

            # Companion isotopes (e.g. 32S, 13C, 15N) — supports multi-pool and multi-atom species
            for iso_sp_map in iso_sp_maps:
                iso_r_candidates = self._deduplicate_iso_reactants(kinetic_r, iso_sp_map)
                if not iso_r_candidates:
                    continue
                first_iso = iso_sp_map[iso_r_candidates[0][2]]
                iso_elem = self.validator.get_species_element(first_iso) or ""
                prod_shares = self._compute_isotope_product_shares(tr, iso_sp_map, iso_elem)

                for cand_coeff, _orig_sp, pool_parent in iso_r_candidates:
                    pool_coeff = float(tr.transport_reactants.get(pool_parent, cand_coeff))
                    pool_iso = iso_sp_map[pool_parent]
                    _std_name, _std_key, std_ratio = self.validator.get_isotope_standard_info(
                        pool_iso, pool_parent
                    )
                    pool_stoich = get_element_stoichiometry(
                        species_defs_j.get(pool_parent), iso_elem or None
                    )
                    f_iso_default = float(pool_stoich / (1.0 + std_ratio))
                    clip_lo = float(0.5 * pool_stoich)
                    clip_hi = float(1.5 * pool_stoich)

                    if allow_iso_self and col_sp == pool_parent:
                        lines.append(f'{indent}if "{pool_iso}" in idx and getattr(mp, "isotopes", False):')
                        lines.append(f'{indent}    J[:, idx["{pool_iso}"], idx["{pool_iso}"]] -= {pool_coeff} * {d_var}')
                        for p_tgt_iso, share in prod_shares.items():
                            lines.append(f'{indent}    if "{p_tgt_iso}" in idx:')
                            lines.append(
                                f'{indent}        J[:, idx["{p_tgt_iso}"], idx["{pool_iso}"]] += {pool_coeff * share} * {d_var}'
                            )
                    else:
                        lines.append(f'{indent}if "{pool_iso}" in idx and getattr(mp, "isotopes", False):')
                        lines.append(
                            f'{indent}    _c_{pool_iso} = np.asarray(c["{pool_iso}"].value if hasattr(c["{pool_iso}"], "value") else c["{pool_iso}"])'
                        )
                        lines.append(
                            f'{indent}    _f_iso_{pool_iso} = np.clip(np.where(c_{pool_parent} > 1e-12, _c_{pool_iso} / (c_{pool_parent} + 1e-30), {f_iso_default}), {clip_lo}, {clip_hi})'
                        )
                        lines.append(
                            f'{indent}    J[:, idx["{pool_iso}"], idx["{col_sp}"]] -= {pool_coeff} * {d_var} * _f_iso_{pool_iso}'
                        )
                        for p_tgt_iso, share in prod_shares.items():
                            lines.append(f'{indent}    if "{p_tgt_iso}" in idx:')
                            lines.append(
                                f'{indent}        J[:, idx["{p_tgt_iso}"], idx["{col_sp}"]] += {pool_coeff * share} * {d_var} * _f_iso_{pool_iso}'
                            )

        for _coeff_diff, orig_sp_diff, diff_p in r_parents:
            if rxn_order == 1 and diff_p != ref_sp:
                continue
            other_r = [
                (c, sp, p) for c, sp, p in r_parents if p != diff_p
            ]
            other_terms = [_reactant_conc_expr(sp, p) for _c, sp, p in other_r]

            diff_spec = self.validator.get_speciation_factor_expr(orig_sp_diff)
            spec_factor = f' * ({diff_spec})' if diff_spec else ''

            all_prod = " * ".join(other_terms + lim_terms) if (other_terms or lim_terms) else "1.0"
            d_var = f"d_{diff_p}_{r_name}"
            lines.append(f'        {d_var} = {fac_var} * (k_num_{r_name} / {ref_coeff}){spec_factor} * {all_prod}')
            _emit_kinetic_scatter(diff_p, d_var, indent="        ", allow_iso_self=True)

        # Limiter & inhibitor derivatives (product rule for differentiable Monod terms)
        if lim_meta_entries:
            if rxn_order == 1:
                full_r_terms = [
                    _reactant_conc_expr(sp, p) for _c, sp, p in r_parents if p == ref_sp
                ]
            else:
                full_r_terms = [_reactant_conc_expr(sp, p) for _c, sp, p in r_parents]
            for l_idx, (_l_var, l_name, d_key, meta) in enumerate(lim_meta_entries):
                if meta is None:
                    continue
                lim_sp = self.validator.get_parent_species(meta["species"])
                if not self.validator.is_transport_species(lim_sp):
                    lim_sp = meta["species"]
                other_lim_terms = [t for j, t in enumerate(lim_terms) if j != l_idx]
                dlim_var = f"_dlim_{l_idx}_{l_name}_{r_name}"
                d_var = f"d_lim_{l_idx}_{l_name}_{r_name}"
                prod_terms = full_r_terms + other_lim_terms + [dlim_var]
                lines.append(f'        if "{lim_sp}" in idx:')
                lines.append(f'            {dlim_var} = lim.get("{d_key}", 0.0)')
                lines.append(
                    f'            {d_var} = {fac_var} * (k_num_{r_name} / {ref_coeff}) * {" * ".join(prod_terms)}'
                )
                _emit_kinetic_scatter(lim_sp, d_var, indent="            ", allow_iso_self=False)

        lines.append('')
        return lines

    def generate_code(self) -> str:
        """Generate complete Python source for equations.py."""
        code = []
        code.extend([
            '# -----------------------------------------------------------------------------',
            '# Individual Reaction Functions',
            '# -----------------------------------------------------------------------------',
            '',
        ])

        for r in self.reactions:
            cat = self.classify_reaction(r, self.validator)
            if cat.mechanism == "reversible_equilibrium":
                code.extend(self._generate_reversible_equilibrium_fn(r, cat))
            elif cat.mechanism == "reversible_saturation":
                code.extend(self._generate_reversible_saturation_fn(r, cat))
            elif cat.mechanism == "bioenergetic":
                code.extend(self._generate_bioenergetic_reaction_fn(r, cat))
            else:
                code.extend(self._generate_kinetic_reaction_fn(r, cat))

        code.extend([
            '# -----------------------------------------------------------------------------',
            '# Main Diagenetic Reactions Dispatcher',
            '# -----------------------------------------------------------------------------',
            '',
            'DEFAULT_DIAGENETIC_REACTIONS = [',
        ])
        for r in self.reactions:
            r_name = r.get("reaction_name", "rxn")
            fn_name = f"rxn_{r_name}"
            code.append(f'    [{fn_name}, None],')

        code.extend([
            ']',
            '',
            'DIAGENETIC_REACTIONS = DEFAULT_DIAGENETIC_REACTIONS',
            '',
            'def diagenetic_reactions(mp, c, k, f=None, lim=None, dt=None):',
            '    """Evaluates all registered diagenetic reactions for the model column."""',
            '    LHS = {}',
            '    RHS = {}',
            '    RATES = {}',
            '    CROSS = {}',
            '    for sp in getattr(mp, "species_list", list(c.keys())):',
            '        _sp_val = c[sp]',
            '        if hasattr(_sp_val, "shape"):',
            '            if len(_sp_val.shape) == 0:',
            '                continue',
            '            shape = _sp_val.shape',
            '        elif hasattr(_sp_val, "__len__"):',
            '            shape = (len(_sp_val),)',
            '        else:',
            '            continue',
            '        LHS[sp] = np.zeros(shape, dtype=np.float64)',
            '        RHS[sp] = np.zeros(shape, dtype=np.float64)',
            '        RATES[sp] = np.zeros(shape, dtype=np.float64)',
            '        CROSS[sp] = []',
            '    if lim is not None:',
            '        limiters = lim',
            '    elif get_limiters is not None:',
            '        limiters = get_limiters(c, mp)',
            '    elif hasattr(mp, "get_limiters") and callable(mp.get_limiters):',
            '        limiters = mp.get_limiters(c, mp)',
            '    else:',
            '        limiters = getattr(mp, "limiters", {})',
            '    rxns = getattr(mp, "diagenetic_reactions", None)',
            '    if rxns is None:',
            '        rxns = DEFAULT_DIAGENETIC_REACTIONS',
            '    for r_entry in rxns:',
            '        fn = r_entry[0]',
            '        fn_k = r_entry[1] if (len(r_entry) > 1 and r_entry[1] is not None) else k',
            '        fn(c, fn_k, limiters, LHS, RHS, RATES, CROSS, mp)',
            '    if f is not None:',
            '        sp_list = getattr(mp, "species_list", list(c.keys()))',
            '        for s in sp_list:',
            '            setattr(f, s, (LHS.get(s, 0.0), RHS.get(s, 0.0), RATES.get(s, 0.0), None))',
            '        if not getattr(mp, "in_solver", False):',
            '            for key, val in RATES.items():',
            '                if key not in sp_list:',
            '                    setattr(f, key, (None, None, val, None))',
            '        object.__setattr__(f, "raw_LHS", LHS)',
            '        object.__setattr__(f, "raw_CROSS", CROSS)',
            '        object.__setattr__(f, "raw_RHS", RHS)',
            '        object.__setattr__(f, "raw_RATES", RATES)',
            '    return f, RATES',
            '',
            '',
            '# -----------------------------------------------------------------------------',
            '# Analytical Chemical Jacobian',
            '# -----------------------------------------------------------------------------',
            '',
            'def compute_chemical_jacobian(c, mp, k, species_names):',
            '    """Evaluate the N x S x S analytical chemical Jacobian J[i, s, m] = dR_s / dC_m.',
            '    Omits bioenergetic reactions, 0th-order kinetic reactions, and non-Monod custom limiter derivatives.',
            '    """',
            '    N = len(c[species_names[0]])',
            '    S = len(species_names)',
            '    J = np.zeros((N, S, S), dtype=np.float64)',
            '    idx = {name: i for i, name in enumerate(species_names)}',
            '    phi = np.asarray(mp.phi.value if hasattr(mp.phi, "value") else mp.phi)',
            '    solid_fac = 1.0 - phi',
            '    diss_fac = phi',
            '    if get_limiters is not None:',
            '        lim = get_limiters(c, mp)',
            '    elif hasattr(mp, "get_limiters") and callable(mp.get_limiters):',
            '        lim = mp.get_limiters(c, mp)',
            '    else:',
            '        lim = getattr(mp, "limiters", {})',
            '    has_carb = "TA" in idx and "DIC" in idx',
            '    if has_carb:',
            '        _ta_val = np.maximum(np.asarray(c["TA"].value if hasattr(c["TA"], "value") else c["TA"]), 1e-12)',
            '        _dic_val = np.maximum(np.asarray(c["DIC"].value if hasattr(c["DIC"], "value") else c["DIC"]), 1e-12)',
            '        _ta_carb = _ta_val',
            '        if hasattr(c, "ta_carb"):',
            '            _ta_carb = np.maximum(np.asarray(c["ta_carb"].value if hasattr(c["ta_carb"], "value") else c["ta_carb"]), 1e-12)',
            '        _K1_raw = getattr(mp, "K1_carb", None)',
            '        _K1 = np.asarray(_K1_raw, dtype=np.float64) if _K1_raw is not None else 10.0 ** (-np.asarray(getattr(mp, "pK1_carb", 5.86), dtype=np.float64))',
            '        _K2_raw = getattr(mp, "K2_carb", None)',
            '        _K2 = np.asarray(_K2_raw, dtype=np.float64) if _K2_raw is not None else 10.0 ** (-np.asarray(getattr(mp, "pK2_carb", 8.92), dtype=np.float64))',
            '        _b = _K1 * (_ta_carb - _dic_val)',
            '        _c_term = _K1 * _K2 * (_ta_carb - 2.0 * _dic_val)',
            '        _disc = np.maximum(_b**2 - 4.0 * _ta_carb * _c_term, 0.0)',
            '        _h = (-_b + np.sqrt(_disc)) / (2.0 * _ta_carb)',
            '        _h = np.maximum(_h, 1e-14)',
            '        _denom = _h**2 + _K1 * _h + _K1 * _K2',
            '        _co3 = _dic_val * (_K1 * _K2) / _denom',
            '        _hco3 = _dic_val * (_K1 * _h) / _denom',
            '        _co2 = _dic_val * (_h**2) / _denom',
            '        _dF_dh = 2.0 * _ta_carb * _h + _b',
            '        _dF_dta = _h**2 + _K1 * _h + _K1 * _K2',
            '        _dF_ddic = -(_K1 * _h + 2.0 * _K1 * _K2)',
            '        _dh_dta = -_dF_dta / (_dF_dh + 1e-30)',
            '        _dh_ddic = -_dF_ddic / (_dF_dh + 1e-30)',
            '        _dD_dh = 2.0 * _h + _K1',
            '        _dco3_dta = - (_dic_val * _K1 * _K2 / _denom**2) * _dD_dh * _dh_dta',
            '        _dco3_ddic = (_K1 * _K2 / _denom) - (_dic_val * _K1 * _K2 / _denom**2) * _dD_dh * _dh_ddic',
            '',
        ])

        for r in self.reactions:
            cat = self.classify_reaction(r, self.validator)
            if cat.mechanism == "reversible_equilibrium":
                code.extend(self._generate_reversible_equilibrium_jacobian(r, cat))
            elif cat.mechanism == "reversible_saturation":
                code.extend(self._generate_reversible_saturation_jacobian(r, cat))
            elif cat.mechanism != "bioenergetic":
                code.extend(self._generate_kinetic_reaction_jacobian(r, cat))

        code.extend([
            '    return J',
            '',
            'diagenetic_reactions.compute_chemical_jacobian = compute_chemical_jacobian',
        ])

        # Collect all referenced limiters across reactions and Jacobian
        full_body = "\n".join(code)
        used_limiters = set(re.findall(r'lim(?:iters)?\["([^"]+)"\]', full_body))
        used_limiters.update(re.findall(r'lim(?:iters)?\.get\("([^"]+)"', full_body))

        fp = getattr(self.validator, "schema_fingerprint", compute_schema_fingerprint(False, None))
        header_code = [
            '"""equations.py',
            '',
            'Auto-generated reaction equations system module for MANTIS.',
            'Generated by generate_equation_system.py with analytical Jacobian support.',
            '"""',
            f'# schema_fingerprint: {fp}',
            '',
            'from __future__ import annotations',
            'import numpy as np',
            'from mantis.diff_lib import (',
            '    add_coupled_reaction,',
            '    add_implicit_sink,',
            '    add_implicit_coupling_new,',
            '    calculate_fractionated_rate_coeff,',
            '    calculate_fractionated_coeff_32,',
            '    calculate_disproportionation_branch_coeffs,',
            '    partition_equilibrium_isotope,',
            '    partition_equilibrium_isotope_32,',
            '    apply_reservoir_isotope_exchange,',
            '    compute_carbonate_speciation,',
            '    evaluate_acid_base_speciation,',
            '    data_container,',
            ')',
            'try:',
            '    from limiters import get_limiters as _external_get_limiters',
            'except ImportError:',
            '    _external_get_limiters = None',
            '',
            'def get_limiters(c, mp):',
            '    """Evaluate dynamic Monod/inhibition limiters and update active speciation."""',
            '    if _external_get_limiters is not None:',
            '        return _external_get_limiters(c, mp)',
            '    if hasattr(c, "TA") and hasattr(c, "DIC"):',
            '        compute_carbonate_speciation(c, mp)',
            '    elif getattr(mp, "has_dynamic_speciation", False):',
            '        evaluate_acid_base_speciation(c, mp)',
            '    phi = np.asarray(mp.phi.value if hasattr(mp.phi, "value") else mp.phi)',
            '    solid_phi = 1.0 - phi',
            '    limiters = {}',
        ]

        # Scan limiter expressions to identify all half-saturation constants (K_*, Km_*, Kin_*)
        # Only extract constants that are actually defined in valid_constants
        detected_k_constants = set()
        for _lim_name, expr in self.validator.limiters_defs.items():
            for m in re.finditer(r'\b(K(?:m|in)?_[A-Za-z0-9_]+)\b', expr):
                k_cand = m.group(1)
                if k_cand in self.validator.valid_constants:
                    detected_k_constants.add(k_cand)

        # Dynamically extract half-saturation constants without erroneous phase scaling (constants are in native phase units)
        k_extract_lines = []
        for k_name in sorted(detected_k_constants):
            k_extract_lines.append(f'    {k_name} = getattr(mp, "{k_name}")')

        if k_extract_lines:
            header_code.append('    # Dynamically extract half-saturation constants in species native phase units')
            header_code.extend(k_extract_lines)

        # Dynamically emit only limiters actually referenced in reactions or Jacobian
        for lim_name, expr in self.validator.limiters_defs.items():
            base_key = lim_name[:-9] if lim_name.endswith("_implicit") else lim_name
            clean_expr = expr.strip("'\"")
            var_name = f"_l_{lim_name.replace('.', '_')}"

            possible_keys = {lim_name, f"{base_key}_implicit"}
            if "_" in base_key:
                main_k, sub_k = base_key.split("_", 1)
                possible_keys.update([f"{main_k}_implicit_{sub_k}", f"{main_k}_{sub_k}_implicit"])

            monod_meta = parse_monod_limiter(clean_expr)
            has_denom = "1.0 /" in clean_expr
            if has_denom:
                possible_keys.update([f"{base_key}_explicit", f"{base_key}_inhibit", f"{base_key}_inhib"])
                if "_" in base_key:
                    main_k, sub_k = base_key.split("_", 1)
                    possible_keys.update([
                        f"{main_k}_explicit_{sub_k}",
                        f"{main_k}_inhibit_{sub_k}",
                        f"{main_k}_inhib_{sub_k}",
                    ])
            if monod_meta is not None:
                possible_keys.update([
                    f"{base_key}_d_implicit",
                    f"{base_key}_d_explicit",
                    f"{base_key}_d_inhibit",
                ])

            needed_keys = possible_keys.intersection(used_limiters)
            if not needed_keys:
                continue

            header_code.append(f'    {var_name} = {clean_expr}')
            if lim_name in needed_keys:
                header_code.append(f'    limiters["{lim_name}"] = {var_name}')
            if f"{base_key}_implicit" in needed_keys and f"{base_key}_implicit" != lim_name:
                header_code.append(f'    limiters["{base_key}_implicit"] = {var_name}')
            if "_" in base_key:
                main_k, sub_k = base_key.split("_", 1)
                if f"{main_k}_implicit_{sub_k}" in needed_keys and f"{main_k}_implicit_{sub_k}" != lim_name:
                    header_code.append(f'    limiters["{main_k}_implicit_{sub_k}"] = {var_name}')
                if f"{main_k}_{sub_k}_implicit" in needed_keys and f"{main_k}_{sub_k}_implicit" not in (lim_name, f"{main_k}_implicit_{sub_k}"):
                    header_code.append(f'    limiters["{main_k}_{sub_k}_implicit"] = {var_name}')

            if has_denom:
                denom = clean_expr.split("1.0 /", 1)[1].strip()
                if denom.startswith("(") and denom.endswith(")"):
                    inner = denom[1:-1].strip()
                    parts = inner.split("+", 1)
                    if len(parts) == 2:
                        var_part = parts[0].strip()
                        k_part = parts[1].strip()

                        if f"{base_key}_explicit" in needed_keys:
                            header_code.append(f'    limiters["{base_key}_explicit"] = ({var_part}) * {var_name}')
                        if "_" in base_key:
                            main_k, sub_k = base_key.split("_", 1)
                            if f"{main_k}_explicit_{sub_k}" in needed_keys and f"{main_k}_explicit_{sub_k}" != f"{base_key}_explicit":
                                header_code.append(f'    limiters["{main_k}_explicit_{sub_k}"] = ({var_part}) * {var_name}')

                        inhibit_val = f'({k_part}) * {var_name}'
                        inhibit_computed = False
                        if f"{base_key}_inhibit" in needed_keys:
                            header_code.append(f'    limiters["{base_key}_inhibit"] = {inhibit_val}')
                            inhibit_computed = True
                        if f"{base_key}_inhib" in needed_keys:
                            header_code.append(f'    limiters["{base_key}_inhib"] = limiters["{base_key}_inhibit"]' if inhibit_computed else f'    limiters["{base_key}_inhib"] = {inhibit_val}')
                            inhibit_computed = True
                        if "_" in base_key:
                            main_k, sub_k = base_key.split("_", 1)
                            if f"{main_k}_inhibit_{sub_k}" in needed_keys and f"{main_k}_inhibit_{sub_k}" != f"{base_key}_inhibit":
                                header_code.append(f'    limiters["{main_k}_inhibit_{sub_k}"] = {inhibit_val}')
                            if f"{main_k}_inhib_{sub_k}" in needed_keys and f"{main_k}_inhib_{sub_k}" not in (f"{base_key}_inhib", f"{main_k}_inhibit_{sub_k}"):
                                header_code.append(f'    limiters["{main_k}_inhib_{sub_k}"] = {inhibit_val}')

            if monod_meta is not None:
                m_sp = monod_meta["species"]
                m_k = monod_meta["k_expr"]
                g_prime = (
                    f'np.where(np.asarray(c.{m_sp}.value if hasattr(c.{m_sp}, "value") else c.{m_sp}) > 0.0, 1.0, 0.0)'
                    if monod_meta["has_max_zero"]
                    else '1.0'
                )
                sq_var = f'({var_name} ** 2)'
                if f"{base_key}_d_implicit" in needed_keys:
                    header_code.append(f'    limiters["{base_key}_d_implicit"] = -({g_prime}) * {sq_var}')
                if f"{base_key}_d_explicit" in needed_keys:
                    header_code.append(f'    limiters["{base_key}_d_explicit"] = ({g_prime}) * ({m_k}) * {sq_var}')
                if f"{base_key}_d_inhibit" in needed_keys:
                    header_code.append(f'    limiters["{base_key}_d_inhibit"] = -({g_prime}) * ({m_k}) * {sq_var}')

        header_code.extend([
            '    return limiters',
            '',
        ])
        return "\n".join(header_code + code)


def main(args_list: list[str] | None = None) -> int:
    """CLI entrypoint for generate_equation_system."""
    parser = build_arg_parser()
    args = parser.parse_args(args_list)

    # Maintain attribute compatibility with legacy flag names
    if not hasattr(args, "input"):
        args.input = args.reactions
    if not hasattr(args, "output"):
        args.output = args.equations
    if not hasattr(args, "constants"):
        args.constants = args.kinetic_constants

    try:
        generate_equations(
            reactions_path=args.reactions,
            equations_path=args.equations,
            kinetic_constants_path=args.kinetic_constants,
            limiters_path=args.limiters,
            species_path=args.species,
            verbose=args.verbose,
            validate_only=args.validate_only,
        )
        if not args.validate_only:
            print(f"Successfully generated equations module saved to: {args.equations}")
        return 0
    except ValidationError as ve:
        print("\n" + "=" * 60, file=sys.stderr)
        print(f"VALIDATION FAILED:\n{ve}", file=sys.stderr)
        print("=" * 60 + "\n", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
