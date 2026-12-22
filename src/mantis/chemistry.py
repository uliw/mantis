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

"""Chemical formula parser, ionic charge parser, and acid-base projection helpers."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from mantis.errors import ReactionParseError, ValidationError

# Complete IUPAC periodic table (elements 1-118)
ELEMENTS: frozenset[str] = frozenset({
    "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt",
    "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
})

# Common monatomic ions where unseparated trailing <n>[+-] means charge +/-n (e.g. Fe2+, Ca2+, S2-)
MONATOMIC_SHORTHAND_ELEMENTS: frozenset[str] = frozenset({
    "Fe", "Ca", "Mg", "Mn", "Al", "Zn", "Cu", "Ba", "Sr", "Cd",
    "Pb", "Co", "Ni", "Cr", "Hg", "Ag", "Au", "S",
})

# Ambiguous multi-atom formulas where digits before +/- combine subscript and charge (e.g. CO32-, SO42-)
_AMBIGUOUS_POLYATOMIC_RE = re.compile(
    r"^(CO3|SO4|SO3|PO4|HPO4|CrO4|Cr2O7|S2O3|S2O8|C2O4|SiO3|SiO4|SeO4|MoO4|WO4|AsO4|VO4|BO3)[234][+-]$"
)


@dataclass(frozen=True)
class ChemicalFormula:
    """Parsed chemical formula with elemental composition and net ionic charge."""

    raw: str
    elements: dict[str, float]
    charge: float
    has_explicit_charge: bool = False


def _merge_counts(target: dict[str, float], src: dict[str, float], scale: float) -> None:
    """Accumulate scaled element counts from ``src`` into ``target``."""
    for elem, cnt in src.items():
        new_val = target.get(elem, 0.0) + cnt * scale
        if abs(new_val) > 1e-15:
            target[elem] = new_val
        elif elem in target:
            del target[elem]


class _FormulaBodyParser:
    """Recursive-descent parser for neutral chemical formula bodies."""

    def __init__(self, body: str, full_raw: str) -> None:
        self.body = body
        self.full_raw = full_raw
        self.pos = 0
        self.n = len(body)

    def parse(self) -> dict[str, float]:
        """Parse the complete formula body and return element counts."""
        if self.n == 0:
            raise ReactionParseError(f"Empty chemical formula body in '{self.full_raw}'.")
        counts = self._parse_group(stop_char=None)
        if self.pos != self.n:
            raise ReactionParseError(
                f"Unexpected trailing character '{self.body[self.pos]}' in formula '{self.full_raw}'."
            )
        if not counts:
            raise ReactionParseError(f"No elements found in formula '{self.full_raw}'.")
        return counts

    def _parse_group(self, stop_char: str | None) -> dict[str, float]:
        counts: dict[str, float] = {}
        while self.pos < self.n:
            ch = self.body[self.pos]
            if stop_char is not None and ch == stop_char:
                self.pos += 1
                return counts
            if ch in ")]":
                raise ReactionParseError(
                    f"Unmatched closing delimiter '{ch}' in formula '{self.full_raw}'."
                )
            if ch in "([":
                closer = ")" if ch == "(" else "]"
                self.pos += 1
                sub_counts = self._parse_group(stop_char=closer)
                mult = self._parse_optional_number()
                _merge_counts(counts, sub_counts, mult)
            elif ch.isupper():
                elem = self._parse_element()
                mult = self._parse_optional_number()
                counts[elem] = counts.get(elem, 0.0) + mult
            else:
                raise ReactionParseError(
                    f"Invalid token starting at '{self.body[self.pos:]}' in formula '{self.full_raw}'."
                )
        if stop_char is not None:
            raise ReactionParseError(
                f"Unclosed group expected '{stop_char}' in formula '{self.full_raw}'."
            )
        return counts

    def _parse_element(self) -> str:
        start = self.pos
        self.pos += 1
        if self.pos < self.n and self.body[self.pos].islower():
            two = self.body[start : self.pos + 1]
            if two in ELEMENTS:
                self.pos += 1
                return two
        one = self.body[start : start + 1]
        if one in ELEMENTS:
            return one
        bad_sym = self.body[start : min(self.n, start + 2)]
        raise ReactionParseError(
            f"Unknown chemical element '{bad_sym}' in formula '{self.full_raw}'."
        )

    def _parse_optional_number(self) -> float:
        m = re.match(r"(\d+(?:\.\d+)?|\.\d+)", self.body[self.pos :])
        if not m:
            return 1.0
        self.pos += len(m.group(1))
        return float(m.group(1))


def _strip_charge_suffix(formula_str: str) -> tuple[str, float, bool]:
    """Extract trailing ionic charge notation from a chemical formula string."""
    s = formula_str.strip()
    if not s:
        raise ReactionParseError("Chemical formula cannot be empty.")

    # Special elemental sulfur oxidation-state shorthand: S0 or S^0
    if s in ("S0", "S^0"):
        return "S", 0.0, True

    # Explicit zero-charge caret notation: X^0
    if s.endswith("^0") and len(s) > 2:
        return s[:-2], 0.0, True

    # Reject ambiguous unseparated multi-atom ionic strings like CO32-, SO42-, PO43-
    if _AMBIGUOUS_POLYATOMIC_RE.match(s):
        base_guess = s[:-2]
        chg_guess = s[-2:]
        raise ReactionParseError(
            f"Ambiguous ionic formula '{formula_str}'. "
            f"Use caret notation like '{base_guess}^{chg_guess}' instead."
        )

    # 1. Caret charge suffix: ^2-, ^2+, ^-, ^+, ^-2, ^+2
    m_caret = re.search(r"\^(?:(\d+)([+-])|([+-])(\d*))$", s)
    if m_caret:
        body = s[: m_caret.start()]
        if m_caret.group(1) is not None:
            mag = int(m_caret.group(1))
            sign = 1.0 if m_caret.group(2) == "+" else -1.0
        else:
            sign = 1.0 if m_caret.group(3) == "+" else -1.0
            mag = int(m_caret.group(4)) if m_caret.group(4) else 1
        return body, sign * float(mag), True

    # 2. Bracket charge suffix: [2-], [2+], [-], [+], [-2], [+2]
    m_brack = re.search(r"\[(?:(\d+)([+-])|([+-])(\d*))\]$", s)
    if m_brack:
        body = s[: m_brack.start()]
        if m_brack.group(1) is not None:
            mag = int(m_brack.group(1))
            sign = 1.0 if m_brack.group(2) == "+" else -1.0
        else:
            sign = 1.0 if m_brack.group(3) == "+" else -1.0
            mag = int(m_brack.group(4)) if m_brack.group(4) else 1
        return body, sign * float(mag), True

    # 3. Repeated trailing signs: --, ++, ---, +++
    m_rep = re.search(r"([+-])\1+$", s)
    if m_rep:
        body = s[: m_rep.start()]
        sign = 1.0 if m_rep.group(1) == "+" else -1.0
        mag = len(m_rep.group(0))
        return body, sign * float(mag), True

    # 4. Single trailing + or -
    if s[-1] in ("+", "-"):
        sign = 1.0 if s[-1] == "+" else -1.0
        before = s[:-1]
        # Monatomic ion shorthand like Fe2+, Fe3+, Ca2+, Mg2+, S2-
        m_mono = re.match(r"^([A-Z][a-z]?)(\d+)$", before)
        if m_mono and m_mono.group(1) in MONATOMIC_SHORTHAND_ELEMENTS:
            elem = m_mono.group(1)
            mag = int(m_mono.group(2))
            if mag >= 1:
                return elem, sign * float(mag), True
        return before, sign * 1.0, True

    return s, 0.0, False


def parse_formula(formula: str, charge: float | None = None) -> ChemicalFormula:
    """Parse a chemical formula (with optional ionic charge) into elements and charge.

    Supports nested parentheses, integer/decimal subscripts, and ionic charges
    written as ``SO4^2-``, ``Fe^2+``, ``Fe2+``, ``SO4--``, ``SO4[2-]``, ``HCO3-``,
    ``H+``, ``OH-``, ``B(OH)4-``, or ``S0``.
    """
    raw = str(formula).strip()
    body, parsed_charge, has_explicit = _strip_charge_suffix(raw)
    elements = _FormulaBodyParser(body, raw).parse()

    if charge is not None:
        explicit_chg = float(charge)
        if has_explicit and not math.isclose(parsed_charge, explicit_chg, abs_tol=1e-9):
            raise ValidationError(
                f"Conflicting charge for formula '{raw}': formula specifies {parsed_charge:g}, "
                f"but 'charge' attribute specifies {explicit_chg:g}."
            )
        return ChemicalFormula(
            raw=raw,
            elements=elements,
            charge=explicit_chg,
            has_explicit_charge=True,
        )

    return ChemicalFormula(
        raw=raw,
        elements=elements,
        charge=parsed_charge,
        has_explicit_charge=has_explicit,
    )


def strip_charge_to_identifier(token: str) -> str:
    """Convert an ionic formula string (e.g. ``B(OH)4-``, ``HPO4^2-``) to a safe Python identifier."""
    body, _, _ = _strip_charge_suffix(token)
    ident = re.sub(r"[^A-Za-z0-9_]", "", body)
    return ident or "species"


def formula_to_mhchem(formula_str: str) -> str:
    """Convert a Mantis ionic formula (e.g. ``SO4^2-``, ``Fe^2+``, ``HCO3-``) to mhchem LaTeX."""
    raw = str(formula_str).strip()
    if raw in ("S0", "S^0"):
        return "S^0"
    if raw == "Hplus":
        return "H^+"
    body, chg, has_chg = _strip_charge_suffix(raw)
    if not has_chg or abs(chg) < 1e-12:
        return body
    mag = int(round(abs(chg))) if abs(chg - round(chg)) < 1e-9 else abs(chg)
    sign = "+" if chg > 0 else "-"
    if mag == 1:
        return f"{body}^{sign}"
    return f"{body}^{{{mag}{sign}}}"


# Built-in universal water/proton balance species (never require declaration in species.py)
BUILTIN_WATER_SPECIES: dict[str, dict[str, Any]] = {
    "H2O": {
        "canonical_name": "H2O",
        "formula": "H2O",
        "aliases": ("H2O",),
        "dic_coeff": 0.0,
        "ta_coeff": 0.0,
        "balance_only": True,
        "phase": "liquid",
    },
    "Hplus": {
        "canonical_name": "Hplus",
        "formula": "H+",
        "aliases": ("Hplus", "H+", "H^+"),
        "dic_coeff": 0.0,
        "ta_coeff": -1.0,
        "balance_only": True,
        "phase": "liquid",
    },
    "OH": {
        "canonical_name": "OH",
        "formula": "OH-",
        "aliases": ("OH", "OH-", "OH^-", "OHminus"),
        "dic_coeff": 0.0,
        "ta_coeff": 1.0,
        "balance_only": True,
        "phase": "liquid",
    },
}

# Built-in carbonate sub-species (mapped to DIC and TA when carbonate_system is active)
BUILTIN_CARBONATE_SPECIES: dict[str, dict[str, Any]] = {
    "CO2": {
        "canonical_name": "CO2",
        "formula": "CO2",
        "aliases": ("CO2", "CO2*"),
        "dic_coeff": 1.0,
        "ta_coeff": 0.0,
        "phase": "liquid",
    },
    "H2CO3": {
        "canonical_name": "H2CO3",
        "formula": "H2CO3",
        "aliases": ("H2CO3",),
        "dic_coeff": 1.0,
        "ta_coeff": 0.0,
        "phase": "liquid",
    },
    "HCO3": {
        "canonical_name": "HCO3",
        "formula": "HCO3-",
        "aliases": ("HCO3", "HCO3-", "HCO3^-"),
        "dic_coeff": 1.0,
        "ta_coeff": 1.0,
        "phase": "liquid",
    },
    "CO3": {
        "canonical_name": "CO3",
        "formula": "CO3^2-",
        "aliases": ("CO3", "CO3^2-", "CO3--"),
        "dic_coeff": 1.0,
        "ta_coeff": 2.0,
        "phase": "liquid",
    },
}

# Built-in inert / untracked product-only balance species (if omitted from species.py)
BUILTIN_INERT_PRODUCTS: dict[str, dict[str, Any]] = {
    "N2": {"canonical_name": "N2", "formula": "N2", "aliases": ("N2",), "phase": "liquid"},
    "H2": {"canonical_name": "H2", "formula": "H2", "aliases": ("H2",), "phase": "liquid"},
    "S0": {"canonical_name": "S0", "formula": "S0", "aliases": ("S0", "S^0"), "phase": "solid"},
}

# Default Boudreau (1997) Tables 4.5 & 4.6 diffusivity parameters: D0 = (m0 + m1 * T_c) * 1e-10 m^2/s
DEFAULT_SPECIATED_DIFFUSION_PARAMS: dict[str, dict[str, float]] = {
    "CO2": {"m0": 9.39, "m1": 0.388},
    "HCO3": {"m0": 5.06, "m1": 0.275},
    "CO3": {"m0": 4.33, "m1": 0.199},
    "Hplus": {"m0": 54.4, "m1": 1.555},
    "OH": {"m0": 25.9, "m1": 1.094},
    "H2S": {"m0": 8.74, "m1": 0.417},
    "HS": {"m0": 10.4, "m1": 0.273},
    "BOH3": {"m0": 5.60, "m1": 0.228},
    "BOH4": {"m0": 5.04, "m1": 0.205},
    "NH4": {"m0": 9.50, "m1": 0.413},
    "NH3": {"m0": 10.7, "m1": 0.365},
    "H3PO4": {"m0": 3.54, "m1": 0.187},
    "H2PO4": {"m0": 3.54, "m1": 0.187},
    "HPO4": {"m0": 3.54, "m1": 0.187},
    "PO4": {"m0": 2.62, "m1": 0.143},
}

# Acid-base thermodynamic presets for concise species.py declarations
ACID_BASE_PRESETS: dict[str, dict[str, Any]] = {
    "sulfide": {
        "species_formulas": ["H2S", "HS-"],
        "species_names": ["H2S", "HS"],
        "const_names": ["Ka1"],
        "default_pka": [7.0],
        "calc_fn": "calc_sulfide_constant",
    },
    "borate": {
        "species_formulas": ["B(OH)3", "B(OH)4-"],
        "species_names": ["BOH3", "BOH4"],
        "const_names": ["KB"],
        "default_pka": [8.8],
        "calc_fn": "calc_borate_constant",
    },
    "ammonium": {
        "species_formulas": ["NH4+", "NH3"],
        "species_names": ["NH4", "NH3"],
        "const_names": ["Ka1"],
        "default_pka": [9.25],
        "calc_fn": "calc_ammonium_constant",
    },
    "phosphate": {
        "species_formulas": ["H3PO4", "H2PO4-", "HPO4^2-", "PO4^3-"],
        "species_names": ["H3PO4", "H2PO4", "HPO4", "PO4"],
        "const_names": ["Kp1", "Kp2", "Kp3"],
        "default_pka": [2.1, 6.1, 9.3],
        "calc_fn": "calc_phosphate_constants",
    },
    "silicate": {
        "species_formulas": ["H4SiO4", "H3SiO4-"],
        "species_names": ["H4SiO4", "H3SiO4"],
        "const_names": ["KSi"],
        "default_pka": [9.5],
        "calc_fn": "calc_silicate_constant",
    },
}

# Standard formula hints for common sub-species when user omits explicit formula
KNOWN_SUBSPECIES_FORMULAS: dict[str, str] = {
    "H2S": "H2S",
    "HS": "HS-",
    "S2": "S^2-",
    "BOH3": "B(OH)3",
    "BOH4": "B(OH)4-",
    "NH4": "NH4+",
    "NH3": "NH3",
    "H3PO4": "H3PO4",
    "H2PO4": "H2PO4-",
    "HPO4": "HPO4^2-",
    "PO4": "PO4^3-",
    "H4SiO4": "H4SiO4",
    "H3SiO4": "H3SiO4-",
    "CO2": "CO2",
    "H2CO3": "H2CO3",
    "HCO3": "HCO3-",
    "CO3": "CO3^2-",
    "Hplus": "H+",
    "OH": "OH-",
}


def build_polyprotic_speciation(
    species_list: list[str],
    pka_values: list[float],
    zlp_pka_threshold: float = 4.5,
    const_names: list[str] | None = None,
    species_names: list[str] | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Generate exact Henderson-Hasselbalch fractions and Dickson ZLP ``include_in_TA`` values.

    Parameters
    ----------
    species_list : list of str
        Protonation sequence from most-protonated to least-protonated, e.g.
        ``["H2S", "HS-"]`` or ``["H3PO4", "H2PO4-", "HPO4^2-", "PO4^3-"]``.
    pka_values : list of float
        Successive pKa values (length must equal ``len(species_list) - 1``).
    zlp_pka_threshold : float, optional
        Dickson (1981) zero-level-of-protons pKa cutoff (default: 4.5).
    const_names : list of str, optional
        Constant names (e.g. ``["Ka1"]`` or ``["Kp1", "Kp2", "Kp3"]``).
    species_names : list of str, optional
        Override Python identifiers for each sub-species.

    Returns
    -------
    tuple of (constants_dict, species_meta_dict)
    """
    n = len(species_list) - 1
    if n < 1:
        raise ValidationError(
            f"acid_base system requires at least 2 protonation states; got {species_list}."
        )
    if len(pka_values) != n:
        raise ValidationError(
            f"acid_base system with {len(species_list)} species requires {n} pKa values; "
            f"got {len(pka_values)} ({pka_values})."
        )

    parsed = [parse_formula(s) for s in species_list]
    for idx in range(n):
        prev_f = parsed[idx]
        curr_f = parsed[idx + 1]
        h_diff = prev_f.elements.get("H", 0.0) - curr_f.elements.get("H", 0.0)
        o_diff = prev_f.elements.get("O", 0.0) - curr_f.elements.get("O", 0.0)
        z_diff = prev_f.charge - curr_f.charge
        # Allow either direct deprotonation (HA -> A- + H+; dH=+1, dO=0, dz=+1)
        # or hydrolysis (B(OH)3 + H2O -> B(OH)4- + H+; dH=-1, dO=-1, dz=+1 -> dH - 2*dO = +1).
        valid_prot = (
            math.isclose(z_diff, 1.0, abs_tol=1e-9)
            and math.isclose(h_diff - 2.0 * o_diff, 1.0, abs_tol=1e-9)
            and (
                (math.isclose(h_diff, 1.0, abs_tol=1e-9) and math.isclose(o_diff, 0.0, abs_tol=1e-9))
                or (math.isclose(h_diff, -1.0, abs_tol=1e-9) and math.isclose(o_diff, -1.0, abs_tol=1e-9))
            )
        )
        if not valid_prot:
            raise ValidationError(
                f"acid_base protonation sequence must lose 1 H+ (or gain 1 OH-) per step: "
                f"'{species_list[idx]}' -> '{species_list[idx + 1]}' has dH={h_diff:g}, dO={o_diff:g}, dz={z_diff:g}."
            )

    if const_names is None:
        k_names = [f"Ka{i + 1}" for i in range(n)]
    else:
        if len(const_names) != n:
            raise ValidationError(
                f"Expected {n} constant names for {n} pKa values; got {const_names}."
            )
        k_names = list(const_names)

    constants_dict: dict[str, float] = {
        f"p{k_names[i]}": float(pka_values[i]) for i in range(n)
    }

    # Dickson (1981) zero-level of protons: number of strong-acid steps with pKa <= 4.5
    r_zlp = sum(1 for pka in pka_values if float(pka) <= zlp_pka_threshold)

    # Denominator polynomial: Hplus^n + K1*Hplus^(n-1) + K1*K2*Hplus^(n-2) + ...
    denom_terms: list[str] = []
    num_terms: list[str] = []
    for k in range(n + 1):
        h_pow = n - k
        k_prod = " * ".join(k_names[:k]) if k > 0 else ""
        if h_pow == 0:
            h_part = ""
        elif h_pow == 1:
            h_part = "Hplus"
        else:
            h_part = f"(Hplus**{h_pow})"

        if k_prod and h_part:
            term = f"{k_prod} * {h_part}"
        elif k_prod:
            term = k_prod
        else:
            term = h_part
        denom_terms.append(term)
        num_terms.append(term)

    denom_str = "(" + " + ".join(denom_terms) + ")"

    sub_species_meta: dict[str, dict[str, Any]] = {}
    for k, raw_formula in enumerate(species_list):
        if species_names is not None:
            sp_name = species_names[k]
        else:
            sp_name = strip_charge_to_identifier(raw_formula)
        inc_ta = float(k - r_zlp)
        meta: dict[str, Any] = {
            "phase": "liquid",
            "formula": raw_formula,
            "fraction": f"({num_terms[k]}) / {denom_str}",
        }
        if inc_ta != 0.0:
            meta["include_in_TA"] = inc_ta
        if sp_name in DEFAULT_SPECIATED_DIFFUSION_PARAMS:
            meta["diffusion"] = dict(DEFAULT_SPECIATED_DIFFUSION_PARAMS[sp_name])
        sub_species_meta[sp_name] = meta

    return constants_dict, sub_species_meta


def validate_acid_base_family_ta(
    sys_name: str,
    sub_species: dict[str, Any],
    species_formulas: dict[str, ChemicalFormula],
    require_consistency: bool = True,
) -> tuple[float, str]:
    """Verify ``include_in_TA + charge == const`` across all sub-species of an ``acid_base`` system.

    Returns
    -------
    tuple of (z_ref, zero_level_species_name)
    """
    z_ref_vals: list[tuple[str, float, float, float]] = []
    zero_sp: str | None = None

    for sp_name, sp_meta in sub_species.items():
        if not isinstance(sp_meta, dict):
            continue
        chem = species_formulas.get(sp_name)
        if chem is None:
            raw_f = sp_meta.get("formula") or KNOWN_SUBSPECIES_FORMULAS.get(sp_name, sp_name)
            chem = parse_formula(str(raw_f), charge=sp_meta.get("charge"))
        inc_val = sp_meta.get("include_in_TA", sp_meta.get("include_in_ta", 0.0))
        a_ta = float(inc_val) if inc_val is not None else 0.0
        z_ref = a_ta + chem.charge
        z_ref_vals.append((sp_name, a_ta, chem.charge, z_ref))
        if abs(a_ta) < 1e-12 and zero_sp is None:
            zero_sp = sp_name

    if not z_ref_vals:
        return 0.0, ""

    first_sp, _, _, first_z_ref = z_ref_vals[0]
    if require_consistency:
        for sp_name, a_ta, z_val, z_ref in z_ref_vals[1:]:
            if not math.isclose(z_ref, first_z_ref, abs_tol=1e-6):
                raise ValidationError(
                    f"Inconsistent alkalinity definition in acid_base system '{sys_name}':\n"
                    f"  '{first_sp}' has charge={first_z_ref - float(sub_species[first_sp].get('include_in_TA', 0.0)):+g} "
                    f"and include_in_TA={float(sub_species[first_sp].get('include_in_TA', 0.0)):+g} "
                    f"(sum = {first_z_ref:+g}),\n"
                    f"  but '{sp_name}' has charge={z_val:+g} and include_in_TA={a_ta:+g} "
                    f"(sum = {z_ref:+g}).\n"
                    f"All conjugate species in an acid-base family must satisfy (include_in_TA + charge == const). "
                    f"Did you forget 'include_in_TA': {first_z_ref - z_val:g} on '{sp_name}'?"
                )

    return first_z_ref, (zero_sp or first_sp)


def get_element_stoichiometry(
    meta: dict[str, Any] | None,
    element: str | None = None,
) -> float:
    """Resolve the number of atoms of ``element`` per formula unit of a species.

    Priority:
    1. Explicit ``meta["stoichiometry"]`` (scalar float or per-element dict).
    2. Parsed count of ``element`` from ``meta["formula"]`` (e.g. ``FeS2`` + ``"S"`` -> ``2.0``).
    3. Fallback ``1.0``.
    """
    if not isinstance(meta, dict):
        return 1.0

    explicit = meta.get("stoichiometry")
    if isinstance(explicit, dict):
        if element and element in explicit and explicit[element] is not None:
            return float(explicit[element])
    elif explicit is not None:
        return float(explicit)

    raw_formula = meta.get("formula")
    if element and isinstance(raw_formula, str) and raw_formula.strip():
        try:
            chem = parse_formula(raw_formula)
            cnt = chem.elements.get(element)
            if cnt is not None and cnt > 0.0:
                return float(cnt)
        except Exception:
            pass

    return 1.0
