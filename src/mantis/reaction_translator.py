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

"""Canonical reaction parser, stoichiometric validator, and (DIC, TA) basis translator."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from mantis.chemistry import (
    BUILTIN_CARBONATE_SPECIES,
    BUILTIN_INERT_PRODUCTS,
    BUILTIN_WATER_SPECIES,
    KNOWN_SUBSPECIES_FORMULAS,
    ChemicalFormula,
    parse_formula,
    validate_acid_base_family_ta,
)
from mantis.errors import MissingDefinitionError, ReactionParseError, ValidationError

_TERM_COEFF_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)(?:\s+|(?=[A-Za-z(]))(.+?)\s*$"
)
_UNSPACED_PLUS_RE = re.compile(r"(?<!\^)(?<!\[)\+[A-Za-z0-9(]")
_TOL = 1e-6


@dataclass(frozen=True)
class ParsedReactionString:
    """Result of splitting a reaction equation string into reactants, products, and arrow type."""

    raw: str
    reactants: list[tuple[float, str]]
    products: list[tuple[float, str]]
    is_reversible: bool


def _parse_coeff_value(raw_coeff: str, reaction_str: str) -> float:
    """Parse an integer, decimal, or simple fraction stoichiometric coefficient."""
    if "/" in raw_coeff:
        num_s, den_s = raw_coeff.split("/", 1)
        den = float(den_s)
        if den <= 0.0:
            raise ReactionParseError(
                f"Invalid zero denominator in coefficient '{raw_coeff}' of reaction '{reaction_str}'."
            )
        val = float(num_s) / den
    else:
        val = float(raw_coeff)
    if val <= 0.0:
        raise ReactionParseError(
            f"Stoichiometric coefficient must be positive, got '{raw_coeff}' in '{reaction_str}'."
        )
    return val


def parse_reaction_string(reaction_str: str) -> ParsedReactionString:
    """Parse a reaction equation string into a ``ParsedReactionString``.

    Supports both ``->`` and reversible ``<->`` / ``<=>`` arrows, optional whitespace
    between coefficient and species (e.g. ``2 POC`` or ``2POC``), simple fractions
    (``1/2 O2``), and ionic charges (``SO4^2-``, ``H+``, ``HCO3-``, ``Fe2+``).

    Returns
    -------
    ParsedReactionString
        Dataclass with fields ``raw``, ``reactants``, ``products``, and
        ``is_reversible``.
    """
    raw = reaction_str.strip()
    if "<->" in raw:
        arrow = "<->"
        is_rev = True
    elif "<=>" in raw:
        arrow = "<=>"
        is_rev = True
    elif "->" in raw:
        arrow = "->"
        is_rev = False
    else:
        raise ReactionParseError(
            f"Reaction string missing '->' delimiter (expected '->' or '<->'): '{reaction_str}'"
        )

    parts = raw.split(arrow)
    if len(parts) != 2 or any(a in parts[0] or a in parts[1] for a in ("->", "<->", "<=>")):
        raise ReactionParseError(
            f"Reaction string must contain exactly one arrow ('->' or '<->'): '{reaction_str}'"
        )

    left_str, right_str = parts[0].strip(), parts[1].strip()
    if not left_str or not right_str:
        raise ReactionParseError(
            f"Reaction equation must have non-empty reactants and products: '{reaction_str}'"
        )

    def _parse_side(side_str: str) -> list[tuple[float, str]]:
        terms = re.split(r"\s+\+\s+", side_str.strip())
        parsed: list[tuple[float, str]] = []
        for term in terms:
            t = term.strip()
            if not t:
                continue
            if _UNSPACED_PLUS_RE.search(t):
                raise ReactionParseError(
                    f"Put spaces around '+' between reacting species in term '{t}' of '{reaction_str}'."
                )
            m = _TERM_COEFF_RE.match(t)
            if m:
                coeff = _parse_coeff_value(m.group(1), reaction_str)
                sp = m.group(2).strip()
            else:
                coeff = 1.0
                sp = t
            if not sp:
                raise ReactionParseError(
                    f"Missing species name in term '{t}' of reaction '{reaction_str}'."
                )
            parsed.append((coeff, sp))
        if not parsed:
            raise ReactionParseError(f"Empty reaction side in '{reaction_str}'.")
        return parsed

    return ParsedReactionString(
        raw=reaction_str,
        reactants=_parse_side(left_str),
        products=_parse_side(right_str),
        is_reversible=is_rev,
    )


@dataclass
class SpeciesChemicalInfo:
    """Chemical identity, alkalinity contribution, and transport projection for one species."""

    name: str
    formula_str: str | None
    formula: ChemicalFormula | None
    formula_error: str | None
    phase: str
    is_transport: bool
    transport_parent: str
    dic_coeff: float
    ta_coeff: float
    is_balance_only: bool
    is_builtin_inert: bool = False
    is_carbonate_subspecies: bool = False
    lumped_pool_error: str | None = None


@dataclass
class TranslatedReaction:
    """Validated canonical reaction along with its linear projection onto transport state variables."""

    reaction_name: str
    raw_reaction: str
    is_reversible: bool
    canonical_reactants: list[tuple[float, str]]
    canonical_products: list[tuple[float, str]]
    kinetic_reactants: list[tuple[float, str]]
    transport_reactants: dict[str, float]
    transport_products: dict[str, float]
    delta_dic: float
    delta_ta: float
    implied_h2o: float | None
    untracked_products: list[str]
    transport_reaction_str: str


def _canonical_formula_key(
    chem: ChemicalFormula,
) -> tuple[tuple[tuple[str, float], ...], float]:
    """Return a hashable canonical key of rounded elemental counts and charge."""
    elems = tuple(
        sorted((el, round(cnt, 9)) for el, cnt in chem.elements.items() if abs(cnt) > 1e-12)
    )
    return elems, round(chem.charge, 9)


def _format_coeff(val: float) -> str:
    """Format a stoichiometric coefficient cleanly for diagnostic strings."""
    rounded = round(val)
    if abs(val - rounded) < 1e-9:
        return str(int(rounded))
    return f"{val:.6g}"


def format_reaction_terms(terms: list[tuple[float, str]]) -> str:
    """Format one side's ``(coeff, species)`` pairs into a ``" + "``-joined string."""
    parts = []
    for coeff, sp in terms:
        if abs(coeff - 1.0) < 1e-9:
            parts.append(sp)
        else:
            parts.append(f"{_format_coeff(coeff)} {sp}")
    return " + ".join(parts)


class SpeciesChemicalTable:
    """Registry resolving species names and ionic formula aliases to chemical metadata."""

    def __init__(
        self,
        species_defs: dict[str, Any],
        speciation_defs: dict[str, Any] | None = None,
        is_carbonate: bool = False,
    ) -> None:
        """Initialize the chemical lookup table from species and speciation definitions.

        Parameters
        ----------
        species_defs : dict[str, Any]
            Normalized species definition mapping.
        speciation_defs : dict[str, Any] or None, optional
            Normalized speciation blocks used to register sub-species and aliases.
        is_carbonate : bool, optional
            If ``True``, enables built-in seawater carbonate species metadata.
        """
        self.species_defs = species_defs
        self.speciation_defs = speciation_defs or {}
        self.is_carbonate = is_carbonate
        self.entries: dict[str, SpeciesChemicalInfo] = {}
        self._alias_map: dict[str, str] = {}
        self._formula_index: dict[tuple[tuple[tuple[str, float], ...], float], list[str]] = {}
        self._acid_base_subspecies: set[str] = set()
        self.validation_errors: list[str] = []

        self._build()

    def _resolve_phase(self, sp_name: str) -> str:
        meta = self.species_defs.get(sp_name)
        if not isinstance(meta, dict):
            return "liquid"
        if "phase" in meta:
            return str(meta["phase"])
        if "alias_of" in meta and isinstance(meta["alias_of"], str):
            return self._resolve_phase(meta["alias_of"].split(".", 1)[0])
        if "equilibrium_of" in meta and isinstance(meta["equilibrium_of"], str):
            return self._resolve_phase(meta["equilibrium_of"])
        if "isotope_of" in meta and isinstance(meta["isotope_of"], str):
            return self._resolve_phase(meta["isotope_of"])
        return "liquid"

    def _resolve_transport_parent(self, sp_name: str) -> str:
        meta = self.species_defs.get(sp_name)
        if isinstance(meta, dict):
            if "equilibrium_of" in meta and isinstance(meta["equilibrium_of"], str):
                return meta["equilibrium_of"]
            if "alias_of" in meta and isinstance(meta["alias_of"], str):
                return meta["alias_of"].split(".", 1)[0]
            if "isotope_of" in meta and not meta.get("include", True):
                return str(meta["isotope_of"])
        return sp_name

    def _is_transport_species(self, sp_name: str) -> bool:
        meta = self.species_defs.get(sp_name)
        if isinstance(meta, dict):
            return bool(meta.get("include", True))
        return False

    def _register_entry(
        self,
        info: SpeciesChemicalInfo,
        aliases: tuple[str, ...] = (),
        index_formula: bool = True,
    ) -> None:
        self.entries[info.name] = info
        self._alias_map[info.name] = info.name
        for al in aliases:
            self._alias_map.setdefault(al, info.name)
        if index_formula and info.formula is not None:
            fkey = _canonical_formula_key(info.formula)
            lst = self._formula_index.setdefault(fkey, [])
            if info.name not in lst:
                lst.append(info.name)

    def _build(self) -> None:
        # 1. Inspect acid_base families first (validate TA consistency and identify zero-level species)
        acid_base_zero_sp: dict[str, str] = {}
        acid_base_sub_to_sys: dict[str, str] = {}
        parsed_cache: dict[str, ChemicalFormula | None] = {}
        parse_err_cache: dict[str, str | None] = {}

        def _try_parse_species_formula(sp_name: str, meta: dict[str, Any]) -> tuple[str | None, ChemicalFormula | None, str | None]:
            raw_f = meta.get("formula")
            if raw_f is None and "alias_of" in meta and isinstance(meta["alias_of"], str):
                parent = meta["alias_of"].split(".", 1)[0]
                parent_meta = self.species_defs.get(parent, {})
                if isinstance(parent_meta, dict):
                    raw_f = parent_meta.get("formula")
            if (
                raw_f is None
                and "equilibrium_of" in meta
                and isinstance(meta["equilibrium_of"], str)
                and sp_name in KNOWN_SUBSPECIES_FORMULAS
            ):
                raw_f = KNOWN_SUBSPECIES_FORMULAS[sp_name]
            if raw_f is None and sp_name in KNOWN_SUBSPECIES_FORMULAS:
                raw_f = KNOWN_SUBSPECIES_FORMULAS[sp_name]
            if raw_f is None:
                raw_f = sp_name
            raw_f_str = str(raw_f).strip()
            chg = meta.get("charge")
            try:
                chem = parse_formula(raw_f_str, charge=float(chg) if chg is not None else None)
                return raw_f_str, chem, None
            except Exception as exc:
                return raw_f_str, None, str(exc)

        for sp_name, meta in self.species_defs.items():
            if not isinstance(meta, dict):
                continue
            _, chem, err = _try_parse_species_formula(sp_name, meta)
            parsed_cache[sp_name] = chem
            parse_err_cache[sp_name] = err

        for sys_name, sys_cfg in self.speciation_defs.items():
            if not isinstance(sys_cfg, dict) or sys_cfg.get("type") != "acid_base":
                continue
            sub_sp = sys_cfg.get("species", {})
            if not isinstance(sub_sp, dict) or not sub_sp:
                continue
            primary = sys_cfg.get("primary") or sys_cfg.get("parent")
            has_any_ta = any(
                isinstance(sm, dict) and sm.get("include_in_TA", sm.get("include_in_ta")) is not None
                for sm in sub_sp.values()
            )
            sub_formulas: dict[str, ChemicalFormula] = {}
            sub_meta_merged: dict[str, dict[str, Any]] = {}
            for s_name, s_meta in sub_sp.items():
                if not isinstance(s_meta, dict):
                    continue
                merged = dict(self.species_defs.get(s_name, {}))
                merged.update(s_meta)
                sub_meta_merged[s_name] = merged
                chem_s = parsed_cache.get(s_name)
                if chem_s is not None:
                    sub_formulas[s_name] = chem_s
                acid_base_sub_to_sys[s_name] = sys_name
                self._acid_base_subspecies.add(s_name)

            if len(sub_formulas) == len(sub_meta_merged) and sub_meta_merged:
                try:
                    _, zero_sp = validate_acid_base_family_ta(
                        sys_name,
                        sub_meta_merged,
                        sub_formulas,
                        require_consistency=(self.is_carbonate or has_any_ta),
                    )
                    if isinstance(primary, str) and zero_sp:
                        acid_base_zero_sp[primary] = zero_sp
                except ValidationError as ve:
                    self.validation_errors.append(str(ve))

        # 2. Register all species in species_defs
        dic_active = self.is_carbonate and self._is_transport_species("DIC")
        ta_active = self.is_carbonate and self._is_transport_species("TA")

        for sp_name, meta in self.species_defs.items():
            if not isinstance(meta, dict):
                continue
            raw_f_str, chem, err = _try_parse_species_formula(sp_name, meta)
            phase = self._resolve_phase(sp_name)
            is_transport = bool(meta.get("include", True))
            parent = self._resolve_transport_parent(sp_name)

            # Determine DIC / TA projection coefficients
            dic_coeff = 0.0
            ta_coeff = 0.0
            is_balance_only = False
            is_carb_sub = False
            lumped_err: str | None = None

            if sp_name in BUILTIN_CARBONATE_SPECIES:
                b_info = BUILTIN_CARBONATE_SPECIES[sp_name]
                dic_coeff = float(b_info["dic_coeff"])
                ta_coeff = float(b_info["ta_coeff"])
                if dic_active or ta_active:
                    is_carb_sub = True
                    parent = "DIC"
                elif not is_transport:
                    is_carb_sub = True
                    is_balance_only = True
                else:
                    # Explicitly transported species (e.g. CO2 with include=True) in non-carbonate model
                    is_carb_sub = False
                    is_balance_only = False
                    parent = sp_name
            elif sp_name in BUILTIN_WATER_SPECIES:
                b_info = BUILTIN_WATER_SPECIES[sp_name]
                ta_coeff = float(b_info["ta_coeff"])
                if not is_transport:
                    is_balance_only = True
            else:
                inc_ta = meta.get("include_in_TA", meta.get("include_in_ta"))
                if inc_ta is not None:
                    ta_coeff = float(inc_ta)

            # Check lumped acid_base primary pool formula compatibility
            if sp_name in acid_base_zero_sp:
                z_sp = acid_base_zero_sp[sp_name]
                z_chem = parsed_cache.get(z_sp)
                if (
                    chem is not None
                    and z_chem is not None
                    and _canonical_formula_key(chem) != _canonical_formula_key(z_chem)
                ):
                    sub_names = sorted(
                        s for s, sys_n in acid_base_sub_to_sys.items()
                        if self.speciation_defs.get(sys_n, {}).get("primary") == sp_name
                    )
                    lumped_err = (
                        f"Lumped acid-base pool '{sp_name}' (formula '{raw_f_str}') differs from its "
                        f"zero-alkalinity species '{z_sp}' (formula '{z_chem.raw}'). "
                        f"Write one of the explicit protonation forms {sub_names} in the canonical reaction."
                    )

            aliases: tuple[str, ...] = ()
            if sp_name in BUILTIN_WATER_SPECIES:
                aliases = tuple(BUILTIN_WATER_SPECIES[sp_name]["aliases"])
            elif sp_name in BUILTIN_CARBONATE_SPECIES:
                aliases = tuple(BUILTIN_CARBONATE_SPECIES[sp_name]["aliases"])

            self._register_entry(
                SpeciesChemicalInfo(
                    name=sp_name,
                    formula_str=raw_f_str,
                    formula=chem,
                    formula_error=err,
                    phase=phase,
                    is_transport=is_transport,
                    transport_parent=parent,
                    dic_coeff=dic_coeff,
                    ta_coeff=ta_coeff,
                    is_balance_only=is_balance_only,
                    is_carbonate_subspecies=is_carb_sub,
                    lumped_pool_error=lumped_err,
                ),
                aliases=aliases,
                index_formula=not ("isotope_of" in meta or sp_name in ("DIC", "TA", "pH")),
            )

        # 3. Register built-in universal water/carbonate/inert species if not overridden
        for b_name, b_meta in BUILTIN_WATER_SPECIES.items():
            if b_name not in self.entries:
                chem = parse_formula(str(b_meta["formula"]))
                self._register_entry(
                    SpeciesChemicalInfo(
                        name=b_name,
                        formula_str=str(b_meta["formula"]),
                        formula=chem,
                        formula_error=None,
                        phase=str(b_meta["phase"]),
                        is_transport=False,
                        transport_parent=b_name,
                        dic_coeff=float(b_meta["dic_coeff"]),
                        ta_coeff=float(b_meta["ta_coeff"]),
                        is_balance_only=True,
                    ),
                    aliases=tuple(b_meta["aliases"]),
                )

        for b_name, b_meta in BUILTIN_CARBONATE_SPECIES.items():
            if b_name not in self.entries:
                chem = parse_formula(str(b_meta["formula"]))
                self._register_entry(
                    SpeciesChemicalInfo(
                        name=b_name,
                        formula_str=str(b_meta["formula"]),
                        formula=chem,
                        formula_error=None,
                        phase=str(b_meta["phase"]),
                        is_transport=False,
                        transport_parent="DIC" if (dic_active or ta_active) else b_name,
                        dic_coeff=float(b_meta["dic_coeff"]),
                        ta_coeff=float(b_meta["ta_coeff"]),
                        is_balance_only=not (dic_active or ta_active),
                        is_carbonate_subspecies=True,
                    ),
                    aliases=tuple(b_meta["aliases"]),
                )

        for b_name, b_meta in BUILTIN_INERT_PRODUCTS.items():
            if b_name not in self.entries:
                chem = parse_formula(str(b_meta["formula"]))
                self._register_entry(
                    SpeciesChemicalInfo(
                        name=b_name,
                        formula_str=str(b_meta["formula"]),
                        formula=chem,
                        formula_error=None,
                        phase=str(b_meta["phase"]),
                        is_transport=False,
                        transport_parent=b_name,
                        dic_coeff=0.0,
                        ta_coeff=0.0,
                        is_balance_only=True,
                        is_builtin_inert=True,
                    ),
                    aliases=tuple(b_meta["aliases"]),
                )

    def resolve_token(
        self,
        token: str,
        dyn_vars: dict[str, Any] | None = None,
    ) -> SpeciesChemicalInfo:
        """Resolve a reaction token (species name or ionic formula shorthand) to its metadata."""
        t = token.strip()

        # 1. Exact species name or built-in alias match
        if t in self._alias_map:
            return self.entries[self._alias_map[t]]

        # 2. Dynamic variables declared on the reaction dict
        if dyn_vars and t in dyn_vars:
            dyn_val = dyn_vars[t]
            raw_f: str | None = None
            dyn_ta: float | None = None
            dyn_dic: float | None = None
            if isinstance(dyn_val, dict):
                raw_f = dyn_val.get("formula")
                expr = str(dyn_val.get("expr", ""))
                inc_ta_raw = dyn_val.get("include_in_TA", dyn_val.get("include_in_ta"))
                if inc_ta_raw is not None:
                    dyn_ta = float(inc_ta_raw)
                if dyn_val.get("dic_coeff") is not None:
                    dyn_dic = float(dyn_val["dic_coeff"])
            else:
                expr = str(dyn_val)
            base_tok = t.split("_", 1)[0]
            # Infer formula from known prefix or c.<species> reference when formula omitted
            if raw_f is None:
                if base_tok in KNOWN_SUBSPECIES_FORMULAS:
                    raw_f = KNOWN_SUBSPECIES_FORMULAS[base_tok]
                elif base_tok in self.entries and self.entries[base_tok].formula_str:
                    raw_f = self.entries[base_tok].formula_str
                else:
                    m_c = re.search(r"\bc\.([A-Za-z0-9_]+)\b", expr)
                    if m_c and m_c.group(1) in self.entries:
                        raw_f = self.entries[m_c.group(1)].formula_str
            chem = parse_formula(raw_f) if raw_f else None
            parent = t
            m_c = re.search(r"\bc\.([A-Za-z0-9_]+)\b", expr)
            if m_c and m_c.group(1) in self.entries:
                parent = m_c.group(1)
            if dyn_ta is None:
                if base_tok in self.entries:
                    dyn_ta = self.entries[base_tok].ta_coeff
                elif parent in self.entries:
                    dyn_ta = self.entries[parent].ta_coeff
                else:
                    dyn_ta = 0.0
            if dyn_dic is None:
                if base_tok in self.entries:
                    dyn_dic = self.entries[base_tok].dic_coeff
                elif parent in self.entries:
                    dyn_dic = self.entries[parent].dic_coeff
                else:
                    dyn_dic = 0.0
            return SpeciesChemicalInfo(
                name=t,
                formula_str=raw_f,
                formula=chem,
                formula_error=None if chem is not None else f"Dynamic variable '{t}' has no chemical formula.",
                phase=self._resolve_phase(parent) if parent in self.species_defs else "liquid",
                is_transport=False,
                transport_parent=parent,
                dic_coeff=dyn_dic,
                ta_coeff=dyn_ta,
                is_balance_only=False,
            )

        # 3. Formula shorthand lookup (e.g. 'SO4^2-' -> 'SO4', 'Ca^2+' -> 'Ca2')
        try:
            tok_chem = parse_formula(t)
        except Exception as exc:
            raise MissingDefinitionError(
                f"Species '{t}' not found in species.py or dynamic_variables (and could not parse as formula: {exc})."
            ) from exc

        fkey = _canonical_formula_key(tok_chem)
        matches = self._formula_index.get(fkey, [])
        if len(matches) == 1:
            return self.entries[matches[0]]
        if len(matches) == 2:
            e0, e1 = self.entries[matches[0]], self.entries[matches[1]]
            for sub_e, prim_e in ((e0, e1), (e1, e0)):
                if (
                    sub_e.name in self._acid_base_subspecies
                    and prim_e.is_transport
                    and prim_e.transport_parent == prim_e.name
                    and sub_e.transport_parent == prim_e.name
                    and math.isclose(sub_e.ta_coeff, prim_e.ta_coeff, abs_tol=1e-9)
                ):
                    return sub_e

        if len(matches) > 1:
            # Prefer non-transport sub-species if exactly one sub-species matches alongside its primary,
            # EXCEPT when both are distinct user choices (e.g. Fe2_total vs Fe2_liq vs Fe2_sorbed).
            raise ValidationError(
                f"Formula token '{t}' is ambiguous and matches multiple species: {matches}. "
                f"Please specify the exact species name from species.py."
            )

        raise MissingDefinitionError(
            f"Species '{t}' not found in species.py or dynamic_variables."
        )


def _charge_balance_hint(
    r_infos: list[tuple[float, SpeciesChemicalInfo]],
    p_infos: list[tuple[float, SpeciesChemicalInfo]],
    delta_elems: dict[str, float],
    delta_charge: float,
) -> str:
    """Produce actionable diagnostic hints when stoichiometry or charge balance fails."""
    hints: list[str] = []
    # 1. Check if H+ appears on the wrong side (delta_charge == delta_H == +/- 2*k)
    dh = delta_elems.get("H", 0.0)
    if abs(delta_charge - dh) < 1e-6 and abs(delta_charge) > 1e-6:
        k = delta_charge / 2.0
        has_h_prod = any(inf.name == "Hplus" for _, inf in p_infos)
        has_h_react = any(inf.name == "Hplus" for _, inf in r_infos)
        if k > 0 and has_h_prod:
            hints.append(
                f"Hint: Moving {_format_coeff(k)} H+ from products to reactants fixes both H and charge balance."
            )
        elif k < 0 and has_h_react:
            hints.append(
                f"Hint: Moving {_format_coeff(-k)} H+ from reactants to products fixes both H and charge balance."
            )
        elif k > 0:
            hints.append(f"Hint: Add {_format_coeff(delta_charge)} H+ to reactants (or check ionic charges).")
        else:
            hints.append(f"Hint: Add {_format_coeff(-delta_charge)} H+ to products (or check ionic charges).")

    # 2. Check for species whose formula lacks explicit ionic charge (e.g. 'SO4', 'Fe2', 'Ca')
    uncharged_suspects: list[str] = []
    for _, inf in r_infos + p_infos:
        if (
            inf.formula is not None
            and not inf.formula.has_explicit_charge
            and inf.formula_str in ("SO4", "Fe2", "Ca", "HCO3", "CO3", "HS", "NO3", "NH4", "Fe", "Ca2")
        ):
            uncharged_suspects.append(f"{inf.name} (formula='{inf.formula_str}', charge=0)")
    if uncharged_suspects:
        hints.append(
            "Hint: The following species have uncharged formulas: "
            + ", ".join(sorted(set(uncharged_suspects)))
            + ". Use ionic shorthand such as 'SO4^2-', 'Fe^2+', 'Ca^2+', 'HCO3-', 'HS-'."
        )
    return " ".join(hints)


def translate_and_validate_reaction(
    rxn_dict: dict[str, Any],
    chem_table: SpeciesChemicalTable,
) -> TranslatedReaction:
    """Validate elemental, charge, and redox stoichiometry and project onto transport space."""
    rxn_name = str(rxn_dict.get("reaction_name", "<unnamed_reaction>"))
    rxn_str = str(rxn_dict.get("reaction", ""))
    dyn_vars = rxn_dict.get("dynamic_variables", {}) or {}

    parsed = parse_reaction_string(rxn_str)

    # 1. Clean break: reject explicit TA or DIC tokens in reaction strings
    all_raw_tokens = [sp for _, sp in parsed.reactants + parsed.products]
    if any(tok.strip() in ("TA", "DIC") for tok in all_raw_tokens):
        raise ValidationError(
            f"[{rxn_name}] Legacy explicit 'TA'/'DIC' tokens are not allowed in reaction equations: '{rxn_str}'.\n"
            "Write the canonical charge-balanced chemical equation using carbonate and proton species "
            "('CO2', 'HCO3-', 'CO3^2-', 'H+', 'OH-', 'H2O') instead.\n"
            "Example: 'POC_slow + 4 Fe3 + 7 H+ -> 4 Fe2_total + HCO3- + 6 H2O' "
            "or '2 POC_fast + SO4^2- -> 2 HCO3- + HS- + H+'."
        )

    # 2. Resolve every reactant and product token
    r_infos: list[tuple[float, SpeciesChemicalInfo]] = []
    p_infos: list[tuple[float, SpeciesChemicalInfo]] = []
    errors: list[str] = []

    for coeff, tok in parsed.reactants:
        try:
            inf = chem_table.resolve_token(tok, dyn_vars=dyn_vars)
            if inf.is_builtin_inert:
                errors.append(
                    f"[{rxn_name}] Untracked balance species '{inf.name}' cannot appear as a reactant "
                    "without being declared in species.py."
                )
            elif inf.is_carbonate_subspecies and not chem_table.is_carbonate and inf.name not in chem_table.species_defs:
                errors.append(
                    f"[{rxn_name}] Carbonate species '{tok}' appears as a reactant, which requires "
                    "enabling 'carbonate_system' in speciation (or declaring it in species.py)."
                )
            r_infos.append((coeff, inf))
        except (MissingDefinitionError, ValidationError, ReactionParseError) as exc:
            errors.append(f"[{rxn_name}] {exc}")

    for coeff, tok in parsed.products:
        try:
            inf = chem_table.resolve_token(tok, dyn_vars=dyn_vars)
            p_infos.append((coeff, inf))
        except (MissingDefinitionError, ValidationError, ReactionParseError) as exc:
            errors.append(f"[{rxn_name}] {exc}")

    if errors:
        raise ValidationError("\n".join(errors))

    # 3. Ensure every participating species has a valid chemical formula and unambiguous pool role
    for _, inf in r_infos + p_infos:
        if inf.lumped_pool_error:
            errors.append(f"[{rxn_name}] {inf.lumped_pool_error}")
        if inf.formula is None:
            errors.append(
                f"[{rxn_name}] Species '{inf.name}' lacks a valid chemical formula "
                f"(got '{inf.formula_str}': {inf.formula_error})."
            )
    if errors:
        raise ValidationError("\n".join(errors))

    # 4. Compute exact elemental and charge balances (products positive, reactants negative)
    delta_elems: dict[str, float] = {}
    delta_charge = 0.0
    has_explicit_h2o = False

    for sign, side_infos in ((-1.0, r_infos), (1.0, p_infos)):
        for coeff, inf in side_infos:
            assert inf.formula is not None
            if inf.name == "H2O":
                has_explicit_h2o = True
            for el, cnt in inf.formula.elements.items():
                delta_elems[el] = delta_elems.get(el, 0.0) + sign * coeff * cnt
            delta_charge += sign * coeff * inf.formula.charge

    # 4a. Non-H, non-O element conservation
    non_ho_imbalances: list[str] = []
    for el in sorted(delta_elems):
        if el in ("H", "O"):
            continue
        diff = delta_elems[el]
        if abs(diff) > _TOL:
            non_ho_imbalances.append(f"{el}: {diff:+g}")
    if non_ho_imbalances:
        errors.append(
            f"[{rxn_name}] Elemental mass imbalance in '{rxn_str}': "
            + ", ".join(non_ho_imbalances)
        )

    # 4b. Charge conservation
    if abs(delta_charge) > _TOL:
        hint = _charge_balance_hint(r_infos, p_infos, delta_elems, delta_charge)
        msg = f"[{rxn_name}] Charge imbalance in '{rxn_str}': net dCharge = {delta_charge:+g}."
        if hint:
            msg += f"\n  {hint}"
        errors.append(msg)

    # 4c. Water / redox balance
    dh = delta_elems.get("H", 0.0)
    do = delta_elems.get("O", 0.0)
    implied_h2o: float | None = None
    if has_explicit_h2o:
        if abs(dh) > _TOL or abs(do) > _TOL:
            hint_w = ""
            if abs(dh - 2.0 * do) <= _TOL and abs(do) > _TOL:
                side = "products" if do < 0 else "reactants"
                hint_w = f" Hint: adjust H2O by {_format_coeff(abs(do))} on {side}."
            errors.append(
                f"[{rxn_name}] H/O imbalance with explicit H2O in '{rxn_str}': dH = {dh:+g}, dO = {do:+g}.{hint_w}"
            )
    else:
        redox_imbalance = dh - 2.0 * do
        if abs(redox_imbalance) > _TOL:
            errors.append(
                f"[{rxn_name}] Redox / H-O imbalance in '{rxn_str}': dH - 2*dO = {redox_imbalance:+g} "
                f"(dH={dh:+g}, dO={do:+g}; cannot be balanced by H2O alone)."
            )
        else:
            implied_h2o = -do if abs(do) > _TOL else 0.0

    # 5. Linear projection onto (DIC, TA, transport parents)
    delta_dic = 0.0
    delta_ta = 0.0
    net_transport: dict[str, float] = {}
    untracked_products: list[str] = []

    for sign, side_infos in ((-1.0, r_infos), (1.0, p_infos)):
        for coeff, inf in side_infos:
            delta_dic += sign * coeff * inf.dic_coeff
            delta_ta += sign * coeff * inf.ta_coeff

            if inf.is_balance_only or inf.is_carbonate_subspecies:
                if sign > 0 and inf.is_builtin_inert and inf.name not in untracked_products:
                    untracked_products.append(inf.name)
                continue

            parent = inf.transport_parent
            if chem_table._is_transport_species(parent):
                net_transport[parent] = net_transport.get(parent, 0.0) + sign * coeff
            elif sign > 0 and inf.name not in untracked_products:
                untracked_products.append(inf.name)

    dic_active = chem_table.is_carbonate and chem_table._is_transport_species("DIC")
    ta_active = chem_table.is_carbonate and chem_table._is_transport_species("TA")
    if dic_active and abs(delta_dic) > 1e-12:
        net_transport["DIC"] = net_transport.get("DIC", 0.0) + delta_dic
    if ta_active and abs(delta_ta) > 1e-12:
        net_transport["TA"] = net_transport.get("TA", 0.0) + delta_ta

    # 6. Dual equivalence check: dTA_explicit == dTA_charge (across active acid-base families + DIC + water)
    if chem_table.is_carbonate and not errors:
        # Check residual sum of (ta_coeff + charge) for every species; if all families satisfy ta_coeff + charge = z0,
        # delta_ta_charge is well-defined and must equal delta_ta_explicit.
        # Compute z0 contributions via transport pools (and water/H/OH/carbonate have z0 = 0).
        ta_check_err = 0.0
        for sign, side_infos in ((-1.0, r_infos), (1.0, p_infos)):
            for coeff, inf in side_infos:
                assert inf.formula is not None
                ta_check_err += sign * coeff * (inf.ta_coeff + inf.formula.charge)
        # Note: non-acid-base conservative ions (like Fe^2+, SO4^2-, Ca^2+) cancel out ONLY against their charges:
        # delta_ta_explicit = sum(nu_i * ta_coeff_i) = sum(nu_i * (ta_coeff_i + z_i)) - sum(nu_i * z_i)
        # Since sum(nu_i * z_i) == 0, sum(nu_i * ta_coeff_i) == sum(nu_i * (ta_coeff_i + z_i)) identically!
        if abs(ta_check_err - delta_ta) > _TOL:
            errors.append(
                f"[{rxn_name}] Internal alkalinity projection mismatch: "
                f"dTA_explicit={delta_ta:+g} vs dTA_charge={ta_check_err:+g}."
            )

    if errors:
        raise ValidationError("\n".join(errors))

    transport_reactants: dict[str, float] = {}
    transport_products: dict[str, float] = {}
    for sp_p, net_nu in net_transport.items():
        if net_nu < -1e-12:
            transport_reactants[sp_p] = -net_nu
        elif net_nu > 1e-12:
            transport_products[sp_p] = net_nu

    canonical_reactants = [(coeff, inf.name) for coeff, inf in r_infos]
    canonical_products = [(coeff, inf.name) for coeff, inf in p_infos]
    kinetic_reactants = [
        (coeff, inf.name) for coeff, inf in r_infos if not inf.is_balance_only
    ]

    t_lhs = format_reaction_terms([(v, k) for k, v in transport_reactants.items()])
    t_rhs = format_reaction_terms([(v, k) for k, v in transport_products.items()])
    arrow_s = "<->" if parsed.is_reversible else "->"
    transport_str = f"{t_lhs or '0'} {arrow_s} {t_rhs or '0'}"

    return TranslatedReaction(
        reaction_name=rxn_name,
        raw_reaction=rxn_str,
        is_reversible=parsed.is_reversible,
        canonical_reactants=canonical_reactants,
        canonical_products=canonical_products,
        kinetic_reactants=kinetic_reactants,
        transport_reactants=transport_reactants,
        transport_products=transport_products,
        delta_dic=delta_dic,
        delta_ta=delta_ta,
        implied_h2o=implied_h2o,
        untracked_products=untracked_products,
        transport_reaction_str=transport_str,
    )


def translate_and_validate_reactions(
    reactions: list[dict[str, Any]],
    chem_table: SpeciesChemicalTable,
) -> list[TranslatedReaction]:
    """Validate and translate all reactions against ``chem_table``."""
    results: list[TranslatedReaction] = []
    all_errors: list[str] = list(chem_table.validation_errors)
    for rxn in reactions:
        try:
            results.append(translate_and_validate_reaction(rxn, chem_table))
        except (ValidationError, ReactionParseError) as exc:
            all_errors.append(str(exc))
    if all_errors:
        raise ValidationError(
            f"Chemical reaction validation failed with {len(all_errors)} error(s)",
            details=all_errors,
        )
    return results


def print_translation_audit(
    translated: list[TranslatedReaction],
    is_carbonate: bool,
) -> None:
    """Print an explicit audit log of canonical-to-transport translations and untracked products."""
    if not translated:
        return
    projected = [
        tr for tr in translated
        if (is_carbonate and (abs(tr.delta_dic) > 1e-12 or abs(tr.delta_ta) > 1e-12))
        or tr.untracked_products
    ]
    if not projected:
        return
    print("[MANTIS] Validated & translated canonical reactions:")
    for tr in projected:
        arrow_note = []
        if is_carbonate and (abs(tr.delta_dic) > 1e-12 or abs(tr.delta_ta) > 1e-12):
            arrow_note.append(f"dDIC={tr.delta_dic:+g}, dTA={tr.delta_ta:+g}")
        if tr.untracked_products:
            arrow_note.append(f"untracked_products={tr.untracked_products}")
        meta = f"  [{', '.join(arrow_note)}]" if arrow_note else ""
        print(f"  {tr.reaction_name}: {tr.raw_reaction}{meta}")
        if is_carbonate and (abs(tr.delta_dic) > 1e-12 or abs(tr.delta_ta) > 1e-12):
            print(f"    -> transport: {tr.transport_reaction_str}")
