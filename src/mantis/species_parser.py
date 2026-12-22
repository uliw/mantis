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

"""Parser and validator for MANTIS species definitions and isotope standards.

Enforces the modern declarative schema without legacy backwards compatibility:
- isotope_standards must be keyed by delta notation (e.g. 'd34S', 'd18O')
- Boundary conditions must use 'bc_top' and canonical types ('Dirichlet', 'Neumann', 'Robin')
- Companion isotope species are declared via 'isotopes' and automatically synthesized.
"""

import ast
import copy
import inspect
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pint

_default_ureg = pint.UnitRegistry()


CANONICAL_BC_TYPES = {"Dirichlet", "Neumann", "Robin"}
_BC_TARGET_UNITS = {
    "Dirichlet": "mol/m^3",
    "Robin": "mol/(m^2 * second)",
    "Neumann": "mol/m^4",
}


def _find_definition_location(var_name: str = "isotope_standards", key: str | None = None) -> str | None:
    """Find the source file name and line number where var_name (and optionally key) was defined."""
    frame = inspect.currentframe()
    candidate_path: Path | None = None
    fallback_loc: str | None = None

    while frame:
        if "self" in frame.f_locals:
            s = frame.f_locals["self"]
            sp = getattr(s, "species_file", None) or getattr(s, "species_path", None)
            if sp:
                candidate_path = Path(sp)
                break
        for mod_name in ("mod_species", "_species_mod", "species_mod"):
            if mod_name in frame.f_locals:
                m = frame.f_locals[mod_name]
                if hasattr(m, "__file__") and m.__file__:
                    candidate_path = Path(m.__file__)
                    break
        if candidate_path:
            break
        fn = frame.f_code.co_filename
        if "species_parser.py" not in fn and fallback_loc is None:
            fallback_loc = f"{fn}:{frame.f_lineno}"
        frame = frame.f_back

    if candidate_path and candidate_path.exists():
        try:
            tree = ast.parse(candidate_path.read_text(encoding="utf-8", errors="ignore"), filename=str(candidate_path))
            for node in ast.walk(tree):
                target_name = None
                if isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            target_name = t.id
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    target_name = node.target.id

                node_val = getattr(node, "value", None)
                if target_name == var_name and isinstance(node_val, ast.Dict):
                    if key is not None:
                        for k in node_val.keys:
                            if isinstance(k, ast.Constant) and k.value == key:
                                return f"{candidate_path}:{k.lineno}"
                    return f"{candidate_path}:{getattr(node, 'lineno', 1)}"
        except Exception:
            pass
        return str(candidate_path)

    return fallback_loc


def validate_isotope_standards(isotope_standards: Any) -> dict[str, dict[str, Any]]:
    """Strictly validates the isotope_standards dictionary."""
    if not isinstance(isotope_standards, dict):
        loc = _find_definition_location("isotope_standards")
        loc_str = f" in {loc}" if loc else ""
        print(
            f"\n[MANTIS ERROR]{loc_str} 'isotope_standards' must be a dictionary. Got: {type(isotope_standards)}.\n",
            file=sys.stderr,
        )
        sys.exit(1)

    validated = {}
    for std_key, std_meta in isotope_standards.items():
        if not isinstance(std_meta, dict):
            loc = _find_definition_location("isotope_standards", std_key)
            loc_str = f" at {loc}" if loc else ""
            print(
                f"\n[MANTIS ERROR]{loc_str} Isotope standard definition for '{std_key}' must be a dictionary. Got: {type(std_meta)}.\n",
                file=sys.stderr,
            )
            sys.exit(1)

        # Reject legacy single-element key without element attribute
        if std_key in ("S", "C", "N", "O") and "element" not in std_meta:
            loc = _find_definition_location("isotope_standards", std_key)
            loc_str = f" at {loc}" if loc else ""
            print(
                f"\n[MANTIS ERROR]{loc_str} Legacy isotope standard key '{std_key}' detected in isotope_standards.\n"
                f"Mantis requires isotope standards to be keyed by delta notation (e.g. 'd34S', 'd18O')\n"
                f"and include 'standard', 'ratio', 'unit', and 'element'.\n",
                file=sys.stderr,
            )
            sys.exit(1)

        required_fields = ["standard", "ratio", "unit", "element"]
        missing = [f for f in required_fields if f not in std_meta]
        if missing:
            loc = _find_definition_location("isotope_standards", std_key)
            loc_str = f" at {loc}" if loc else ""
            print(
                f"\n[MANTIS ERROR]{loc_str} Isotope standard '{std_key}' is missing required fields: {missing}.\n"
                f"Expected 'standard', 'ratio', 'unit', and 'element'. Got: {std_meta}\n",
                file=sys.stderr,
            )
            sys.exit(1)

        try:
            ratio_val = float(std_meta["ratio"])
        except (ValueError, TypeError):
            loc = _find_definition_location("isotope_standards", std_key)
            loc_str = f" at {loc}" if loc else ""
            print(
                f"\n[MANTIS ERROR]{loc_str} Isotope standard '{std_key}' has invalid 'ratio': {std_meta.get('ratio')}.\n",
                file=sys.stderr,
            )
            sys.exit(1)

        validated[std_key] = {
            "standard": str(std_meta["standard"]),
            "ratio": ratio_val,
            "unit": str(std_meta["unit"]),
            "element": str(std_meta["element"]),
        }

    return validated


def resolve_isotope_standard(
    ref: str, isotope_standards: dict[str, dict[str, Any]]
) -> tuple[str, dict[str, Any]]:
    """Resolve an isotope standard by its delta key (e.g. 'd34S') or element (e.g. 'S')."""
    if ref in isotope_standards:
        return ref, isotope_standards[ref]

    # Match by element
    matched = [
        (k, v) for k, v in isotope_standards.items() if v.get("element") == ref
    ]
    if len(matched) == 1:
        return matched[0]
    elif len(matched) > 1:
        keys = [m[0] for m in matched]
        print(
            f"\n[MANTIS ERROR] Ambiguous isotope reference '{ref}'. Multiple isotope standards match element '{ref}': {keys}.\n"
            f"Please specify the explicit delta standard key (e.g. {keys}) instead of just the element symbol.\n",
            file=sys.stderr,
        )
        sys.exit(1)

    print(
        f"\n[MANTIS ERROR] Isotope reference '{ref}' not found in isotope_standards.\n"
        f"Available standards: {list(isotope_standards.keys())}.\n",
        file=sys.stderr,
    )
    sys.exit(1)


def parse_boundary_condition(
    bc_dict: Any,
    sp_name: str,
    location: str,
    ureg: Any = None,
) -> tuple[str, float | None, dict[str, Any]]:
    """Parse and strictly validate a boundary condition dictionary ('bc_top' or 'bc_bot').
    
    Returns
    -------
        (bc_type, parsed_value, extra_properties)

    """
    if not isinstance(bc_dict, dict):
        print(
            f"\n[MANTIS ERROR] Boundary condition '{location}' for species '{sp_name}' must be a dictionary.\n"
            f"Got: {type(bc_dict)} ({bc_dict}).\n",
            file=sys.stderr,
        )
        sys.exit(1)

    # Reject legacy type specifiers
    if "type" in bc_dict or any(
        isinstance(v, str) and v.lower() in ("dissolved", "particulate")
        for v in bc_dict.values()
    ):
        print(
            f"\n[MANTIS ERROR] Species '{sp_name}' uses legacy boundary type syntax in '{location}'.\n"
            f"Legacy 'type': 'dissolved' / 'particulate' is deprecated and unsupported.\n"
            f"Please use canonical types as keys: 'Dirichlet', 'Neumann', or 'Robin'.\n"
            f"Example: '{location}': {{'Dirichlet': 28.2}}\n",
            file=sys.stderr,
        )
        sys.exit(1)

    canonical_keys = [k for k in bc_dict if k in CANONICAL_BC_TYPES]
    if len(canonical_keys) != 1:
        print(
            f"\n[MANTIS ERROR] Species '{sp_name}' '{location}' must specify exactly one canonical boundary condition type "
            f"('Dirichlet', 'Neumann', or 'Robin'). Got: {list(bc_dict.keys())}.\n",
            file=sys.stderr,
        )
        sys.exit(1)

    bc_type = canonical_keys[0]
    raw_val = bc_dict[bc_type]

    # Convert units if string with Pint
    if raw_val is None:
        val = None
    elif isinstance(raw_val, str):
        if ureg is None:
            ureg = _default_ureg
        target_unit = _BC_TARGET_UNITS[bc_type]
        try:
            q_val = ureg(raw_val)
            val = float(q_val.to(target_unit).magnitude)
        except Exception as e:
            print(
                f"\n[MANTIS ERROR] Failed to parse unit string '{raw_val}' for {bc_type} in '{location}' "
                f"for '{sp_name}' (expected units compatible with '{target_unit}'): {e}\n",
                file=sys.stderr,
            )
            sys.exit(1)
    else:
        try:
            val = float(raw_val)
        except (ValueError, TypeError):
            print(
                f"\n[MANTIS ERROR] Value for {bc_type} in '{location}' for species '{sp_name}' must be numeric or a unit string. Got: {raw_val}\n",
                file=sys.stderr,
            )
            sys.exit(1)

    extras = {k: v for k, v in bc_dict.items() if k != bc_type}
    return bc_type, val, extras


def get_l_mass(bulk: float, delta: float, standard_ratio: float) -> float:
    """Compute light isotope mass from bulk mass, delta (mUr), and standard ratio."""
    r_val = (delta / 1000.0 + 1.0) * standard_ratio
    return bulk / (1.0 + r_val)


def parse_and_validate_species_dict(
    raw_species: object,
    isotope_standards: dict[str, Any],
    ureg: Any = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    """Strictly parses species definitions, validates boundary conditions, and synthesizes companion species.
    
    Returns
    -------
        (species_defs, bc_map, validated_isotope_standards)

    """
    if not isinstance(raw_species, dict):
        print(
            f"\n[MANTIS ERROR] 'species' must be a dictionary. Got: {type(raw_species)}.\n",
            file=sys.stderr,
        )
        sys.exit(1)

    val_stds = validate_isotope_standards(isotope_standards)

    # 1. First pass: check for deprecated legacy keys
    for sp_name, meta in raw_species.items():
        if not isinstance(meta, dict):
            print(
                f"\n[MANTIS ERROR] Species definition for '{sp_name}' must be a dictionary. Got: {type(meta)}.\n",
                file=sys.stderr,
            )
            sys.exit(1)

        if "bc" in meta:
            print(
                f"\n[MANTIS ERROR] Species '{sp_name}' uses legacy 'bc' syntax.\n"
                f"Please update to 'bc_top': {{'Dirichlet'|'Neumann'|'Robin': value, ...}}.\n",
                file=sys.stderr,
            )
            sys.exit(1)

        legacy_iso_keys = [k for k in ("isotope", "delta_name", "isotope_of") if k in meta]
        if legacy_iso_keys:
            print(
                f"\n[MANTIS ERROR] Species '{sp_name}' defines deprecated legacy isotope keys: {legacy_iso_keys}.\n"
                f"Isotope companions must now be declared inside the parent species via 'isotopes': {{'<companion_name>': '<element_or_delta_key>'}}.\n",
                file=sys.stderr,
            )
            sys.exit(1)

        legacy_spec_keys = [k for k in ("partition", "equilibrium_of", "alias_of") if k in meta]
        if legacy_spec_keys:
            print(
                f"\n[MANTIS ERROR] Species '{sp_name}' declares legacy speciation keys: {legacy_spec_keys}.\n"
                f"Speciation must now be declared in the top-level 'speciation' dictionary in species.py.\n",
                file=sys.stderr,
            )
            sys.exit(1)

        inc_ta = meta.get("include_in_TA", meta.get("include_in_ta"))
        if inc_ta is not None and not isinstance(inc_ta, (int, float, np.number)):
            print(
                f"\n[MANTIS ERROR] Species '{sp_name}' has invalid 'include_in_TA': {inc_ta}.\n"
                f"Expected a numerical factor (e.g., 1.0, 2.0, -1.0).\n",
                file=sys.stderr,
            )
            sys.exit(1)

        chg_val = meta.get("charge")
        if chg_val is not None and not isinstance(chg_val, (int, float, np.number)):
            print(
                f"\n[MANTIS ERROR] Species '{sp_name}' has invalid 'charge': {chg_val}.\n"
                f"Expected a numerical charge (e.g., -2, -1, 0, 1, 2).\n",
                file=sys.stderr,
            )
            sys.exit(1)

    # 2. Build full species dictionary with synthesized companions
    species_defs = copy.deepcopy(raw_species)
    synthesized_companions: dict[str, dict[str, Any]] = {}

    for sp_name, meta in raw_species.items():
        iso_dict = meta.get("isotopes")
        if not iso_dict:
            continue

        if not isinstance(iso_dict, dict):
            print(
                f"\n[MANTIS ERROR] 'isotopes' in species '{sp_name}' must be a dictionary mapping companion name to element or standard key.\n"
                f"Got: {type(iso_dict)} ({iso_dict}).\n",
                file=sys.stderr,
            )
            sys.exit(1)

        for comp_name, iso_ref in iso_dict.items():
            std_key, std_meta = resolve_isotope_standard(iso_ref, val_stds)

            # Synthesize full companion species definition
            comp_entry: dict[str, Any] = {
                "phase": meta.get("phase", "liquid"),
                "include": meta.get("include", True),
                "formula": meta.get("formula", sp_name),
                "diffusion": meta.get("diffusion"),
                "diff_coeff_function": meta.get("diff_coeff_function"),
                "isotope_of": sp_name,
                "isotope_standard": std_key,
                "element": std_meta["element"],
                "prefill": meta.get("prefill", False),
            }

            # Inherit equilibrium relation if parent is an equilibrium species
            if "equilibrium_of" in meta:
                parent_base = meta["equilibrium_of"]
                parent_meta = raw_species.get(parent_base, {})
                parent_iso_dict = parent_meta.get("isotopes", {})
                # Find parent companion tracking the same standard
                parent_comp = None
                for p_comp, p_ref in parent_iso_dict.items():
                    p_std, _ = resolve_isotope_standard(p_ref, val_stds)
                    if p_std == std_key:
                        parent_comp = p_comp
                        break
                if parent_comp:
                    comp_entry["equilibrium_of"] = parent_comp
                else:
                    comp_entry["equilibrium_of"] = parent_base
                comp_entry["fraction"] = meta.get("fraction")
                if "constants" in meta:
                    comp_entry["constants"] = meta["constants"]

            synthesized_companions[comp_name] = comp_entry

    species_defs.update(synthesized_companions)

    # 3. Parse and construct boundary condition map (bc_map)
    bc_map: dict[str, dict[str, Any]] = {}

    for sp_name, meta in species_defs.items():
        is_transported = meta.get("include", True)
        is_companion = "isotope_of" in meta

        # Process top boundary condition
        if "bc_top" in meta:
            bc_type, top_val, extras = parse_boundary_condition(
                meta["bc_top"], sp_name, "bc_top", ureg=ureg
            )
            if is_transported and top_val is None:
                print(
                    f"\n[MANTIS ERROR] Transported species '{sp_name}' must have a numerical boundary value in 'bc_top'. Got: None.\n",
                    file=sys.stderr,
                )
                sys.exit(1)
            bc_entry: dict[str, Any] = {
                "type": bc_type,
                "top": top_val,
                "phase": meta.get("phase", "liquid"),
            }
            if "basis" in meta:
                bc_entry["basis"] = meta["basis"]
            # Check for diffusive boundary layer (DBL)
            for k_dbl in ("dbl", "diffusive_boundary_layer", "dbl_thickness"):
                if k_dbl in extras:
                    v_dbl = extras[k_dbl]
                    if isinstance(v_dbl, str):
                        from pint import UnitRegistry
                        _u = ureg if ureg is not None else UnitRegistry()
                        bc_entry["dbl"] = float(_u(v_dbl).to("m").magnitude)
                    else:
                        bc_entry["dbl"] = float(v_dbl)
            # Preserve delta values for isotope companions
            for k_extra, v_extra in extras.items():
                if k_extra in val_stds:
                    bc_entry[k_extra] = float(v_extra)

            bc_map[sp_name] = bc_entry
        elif is_transported and not is_companion and sp_name not in ("DIC", "TA"):
            print(
                f"\n[MANTIS ERROR] Species '{sp_name}' has include=True but is missing 'bc_top'.\n",
                file=sys.stderr,
            )
            sys.exit(1)

        # Process bottom boundary condition (defaults to Neumann 0.0 if omitted)
        if "bc_bot" in meta or "bc_bottom" in meta:
            bot_dict = meta.get("bc_bot", meta.get("bc_bottom"))
            bot_type, bot_val, _ = parse_boundary_condition(
                bot_dict, sp_name, "bc_bot", ureg=ureg
            )
            if sp_name in bc_map:
                bc_map[sp_name]["bot_type"] = bot_type
                bc_map[sp_name]["bot"] = bot_val
        elif is_transported and not is_companion:
            if sp_name in bc_map:
                bc_map[sp_name]["bot_type"] = "Neumann"
                bc_map[sp_name]["bot"] = 0.0

    # 4. Synthesize boundary conditions for isotope companion species
    for comp_name, comp_entry in synthesized_companions.items():
        parent_name = comp_entry["isotope_of"]
        parent_bc = bc_map.get(parent_name)
        if not parent_bc:
            continue

        std_key = comp_entry["isotope_standard"]
        std_ratio = val_stds[std_key]["ratio"]
        parent_meta = raw_species.get(parent_name, {})
        from mantis.chemistry import get_element_stoichiometry
        stoich = get_element_stoichiometry(parent_meta, comp_entry.get("element"))

        # Extract delta value from parent bc_top or default 0.0
        delta_val = float(parent_bc.get(std_key, 0.0))
        top_val_bulk = parent_bc.get("top", 0.0)
        if top_val_bulk is None:
            top_val_bulk = 0.0

        top_val_comp = get_l_mass(top_val_bulk * stoich, delta_val, std_ratio)

        # Inherit and scale initial condition if parent specifies 'init' and companion does not
        if "init" in parent_meta and parent_meta["init"] is not None and comp_entry.get("init") is None:
            p_init = parent_meta["init"]
            iso_frac = 1.0 / (1.0 + std_ratio * (1.0 + delta_val / 1000.0))
            if callable(p_init):
                def _scaled_init(z, _fn=p_init, _fac=iso_frac * stoich):
                    return np.asarray(_fn(z), dtype=np.float64) * _fac
                comp_entry["init"] = _scaled_init
            elif isinstance(p_init, (int, float)):
                comp_entry["init"] = float(p_init) * iso_frac * stoich
            elif isinstance(p_init, str):
                if any(k in p_init for k in ("z", "np.", "lambda")):
                    def _expr_init(z, _expr=p_init, _fac=iso_frac * stoich):
                        return np.asarray(eval(_expr, {"z": z, "np": np}), dtype=np.float64) * _fac
                    comp_entry["init"] = _expr_init
                else:
                    try:
                        val_mag = ureg(p_init).to("mol/m^3").magnitude if ureg else float(p_init)
                        comp_entry["init"] = float(val_mag) * iso_frac * stoich
                    except Exception:
                        comp_entry["init"] = p_init

        comp_bc_entry: dict[str, Any] = {
            "type": parent_bc["type"],
            "top": top_val_comp,
            "phase": comp_entry.get("phase", "liquid"),
            "bot_type": parent_bc.get("bot_type", "Neumann"),
            "bot": parent_bc.get("bot", 0.0),
        }
        if "basis" in parent_bc:
            comp_bc_entry["basis"] = parent_bc["basis"]
        if "dbl" in parent_bc:
            comp_bc_entry["dbl"] = parent_bc["dbl"]

        bc_map[comp_name] = comp_bc_entry

    return species_defs, bc_map, val_stds


VALID_SPECIATION_TYPES = {
    "carbonate_system",
    "carbonate",
    "acid_base",
    "partition",
    "complexation",
    "custom",
}


def _coerce_conc_val(raw_val: Any, ureg: Any = None) -> float | None:
    """Convert numeric or Pint concentration string to mol/m^3 float."""
    if raw_val is None:
        return None
    if isinstance(raw_val, str):
        u = ureg if ureg is not None else _default_ureg
        return float(u(raw_val).to("mol/m^3").magnitude)
    return float(raw_val)


def _extract_dirichlet_val(meta: dict[str, Any], ureg: Any = None) -> float | None:
    """Extract numeric Dirichlet top value from a species dictionary if present."""
    bc_top = meta.get("bc_top")
    if isinstance(bc_top, dict) and "Dirichlet" in bc_top:
        return _coerce_conc_val(bc_top["Dirichlet"], ureg=ureg)
    return None


def validate_and_normalize_speciation(
    raw_speciation: object,
    species_defs: dict[str, Any],
    ureg: Any = None,
    bc_map: dict[str, Any] | None = None,
    carbonate_override: dict[str, Any] | None = None,
    module_ph: float | None = None,
    isotope_standards: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate explicit speciation blocks, normalize presets/pKa lists, and synthesize species.

    Supports unified declarative speciation blocks:
      - ``'carbonate_system'`` (alias ``'carbonate'``): thermodynamic seawater
        carbonate speciation (DIC + TA -> CO2, HCO3, CO3, Hplus, OH, pH)
      - ``'acid_base'``: acid-base conjugate systems (explicit dict, ``preset``,
        or ``pKa`` + ``species`` list)
      - ``'partition'``: solid-liquid phase partitioning of lumped pools
        (e.g. Fe2_total -> dissolved, sorbed)
      - ``'complexation'``: aqueous ligand complexation and free ion fractions
        (e.g. Fe2_liq, FeHS+)
      - ``'custom'``: user-supplied speciation expressions

    Mutates ``species_defs`` and ``bc_map`` in place to synthesize implied
    sub-species, carbonate master variables, and isotope companions.

    Raises
    ------
    ValidationError
        On conflicting pH/carbonate boundary definitions, invalid presets, or
        invalid pKa specifications.
    SystemExit
        With exit code 1 on schema validation errors.
    """
    from mantis.chemistry import (
        ACID_BASE_PRESETS,
        DEFAULT_SPECIATED_DIFFUSION_PARAMS,
        KNOWN_SUBSPECIES_FORMULAS,
        build_polyprotic_speciation,
    )
    from mantis.errors import ValidationError

    speciation_defs: dict[str, dict[str, Any]] = {}

    if raw_speciation is not None and not isinstance(raw_speciation, dict):
        print(
            f"\n[MANTIS ERROR] 'speciation' must be a dictionary. Got: {type(raw_speciation)}.\n",
            file=sys.stderr,
        )
        sys.exit(1)

    working_raw: dict[str, Any] = copy.deepcopy(raw_speciation) if isinstance(raw_speciation, dict) else {}

    # Track whether a runtime carbonate_equilibrium_chemistry override exists
    has_carb_in_raw = any(
        isinstance(v, dict) and v.get("type") in ("carbonate_system", "carbonate")
        for v in working_raw.values()
    )
    if isinstance(carbonate_override, dict) and not has_carb_in_raw:
        carb_synth = copy.deepcopy(carbonate_override)
        carb_synth["type"] = "carbonate_system"
        carb_synth["_from_override"] = True
        working_raw["carbonate_system"] = carb_synth

    # Check module-level pH vs Hplus['bc_top'] conflict
    if module_ph is not None and "Hplus" in species_defs and isinstance(species_defs["Hplus"], dict):
        h_sp_ph = _extract_dirichlet_val(species_defs["Hplus"])
        if h_sp_ph is not None and abs(float(module_ph) - float(h_sp_ph)) > 1e-9:
            raise ValidationError(
                f"Conflicting pH definitions in species.py: module-level pH={module_ph} vs "
                f"Hplus['bc_top']['Dirichlet']={h_sp_ph}. Specify pH in one place only."
            )

    extra_systems: dict[str, dict[str, Any]] = {}

    for sys_name, sys_cfg in working_raw.items():
        if not isinstance(sys_cfg, dict):
            print(
                f"\n[MANTIS ERROR] Speciation system '{sys_name}' must be a dictionary. Got: {type(sys_cfg)}.\n",
                file=sys.stderr,
            )
            sys.exit(1)

        stype = sys_cfg.get("type", "acid_base")
        if stype not in VALID_SPECIATION_TYPES:
            print(
                f"\n[MANTIS ERROR] Speciation system '{sys_name}' has invalid type '{stype}'.\n"
                f"Valid types: {sorted(VALID_SPECIATION_TYPES)}.\n",
                file=sys.stderr,
            )
            sys.exit(1)

        if stype == "carbonate":
            stype = "carbonate_system"

        norm_sys = copy.deepcopy(sys_cfg)
        norm_sys["type"] = stype
        is_override_sys = bool(norm_sys.pop("_from_override", False))

        # -----------------------------------------------------------------
        # Acid-base preset / concise pKa + species-list expansion
        # -----------------------------------------------------------------
        if stype == "acid_base":
            preset_name = norm_sys.get("preset")
            if preset_name is not None:
                p_key = str(preset_name).lower().strip()
                if p_key not in ACID_BASE_PRESETS:
                    raise ValidationError(
                        f"Unknown acid_base preset '{preset_name}' in speciation['{sys_name}']. "
                        f"Supported presets: {sorted(ACID_BASE_PRESETS)}."
                    )
                p_info = ACID_BASE_PRESETS[p_key]
                raw_pka = norm_sys.get("pKa", norm_sys.get("pka"))
                explicit_consts = norm_sys.get("constants")
                if raw_pka is not None:
                    pka_list = [float(raw_pka)] if isinstance(raw_pka, (int, float, np.number)) else [float(x) for x in raw_pka]
                elif isinstance(explicit_consts, dict) and explicit_consts:
                    pka_list = [float(v) for v in explicit_consts.values()]
                else:
                    pka_list = list(p_info["default_pka"])
                    norm_sys["_thermodynamic_preset"] = p_key

                consts_gen, sp_gen = build_polyprotic_speciation(
                    species_list=list(p_info["species_formulas"]),
                    pka_values=pka_list,
                    const_names=list(p_info["const_names"]),
                    species_names=list(p_info["species_names"]),
                )
                if not isinstance(explicit_consts, dict) or not explicit_consts:
                    norm_sys["constants"] = consts_gen

                # Merge user sub-species overrides (e.g. isotopes, custom diffusion)
                user_sub = norm_sys.get("species")
                if isinstance(user_sub, dict):
                    for sp_k, sp_ov in user_sub.items():
                        if sp_k in sp_gen and isinstance(sp_ov, dict):
                            sp_gen[sp_k].update(copy.deepcopy(sp_ov))
                        elif isinstance(sp_ov, dict):
                            sp_gen[sp_k] = copy.deepcopy(sp_ov)
                norm_sys["species"] = sp_gen

            elif isinstance(norm_sys.get("species"), (list, tuple)) and (
                "pKa" in norm_sys or "pka" in norm_sys
            ):
                raw_pka = norm_sys.get("pKa", norm_sys.get("pka"))
                if raw_pka is None:
                    raise ValidationError(
                        f"Speciation system '{sys_name}' specified 'pKa'/'pka' with value None."
                    )
                pka_list = (
                    [float(raw_pka)]
                    if isinstance(raw_pka, (int, float, np.number))
                    else [float(x) for x in raw_pka]
                )
                sp_list = [str(s) for s in norm_sys["species"]]
                consts_gen, sp_gen = build_polyprotic_speciation(
                    species_list=sp_list,
                    pka_values=pka_list,
                )
                if "constants" not in norm_sys or not isinstance(norm_sys["constants"], dict):
                    norm_sys["constants"] = consts_gen
                norm_sys["species"] = sp_gen

        # -----------------------------------------------------------------
        # Carbonate system auto-synthesis & conflict checking
        # -----------------------------------------------------------------
        if stype == "carbonate_system":
            prim = norm_sys.get("primary")
            if isinstance(prim, dict):
                dic_name = str(prim.get("dic") or prim.get("DIC") or "DIC")
                ta_name = str(prim.get("ta") or prim.get("TA") or "TA")
            else:
                dic_name, ta_name = "DIC", "TA"
                norm_sys["primary"] = {"dic": dic_name, "ta": ta_name}

            bc_top_blk = norm_sys.get("bc_top")
            bc_bot_blk = norm_sys.get("bc_bot")

            def _pick_carb_bc(key_names: tuple[str, ...], blk: Any, flat_src: dict[str, Any] | None = None) -> float | None:
                if isinstance(blk, dict):
                    for k in key_names:
                        if k in blk and blk[k] is not None:
                            return _coerce_conc_val(blk[k], ureg=ureg) if k != "pH" else float(blk[k])
                if flat_src is not None:
                    for k in key_names:
                        if k in flat_src and flat_src[k] is not None:
                            return _coerce_conc_val(flat_src[k], ureg=ureg) if k != "pH" else float(flat_src[k])
                return None

            cs_dic = _pick_carb_bc(("DIC", "dic", dic_name), bc_top_blk, norm_sys)
            cs_ta = _pick_carb_bc(("TA", "ta", ta_name), bc_top_blk, norm_sys)
            cs_ph = _pick_carb_bc(("pH", "ph", "Hplus"), bc_top_blk, norm_sys)

            # Check conflict with species dict unless overridden at runtime by model.configure
            if not is_override_sys and not isinstance(carbonate_override, dict):
                for sp_chk, cs_val, label in (
                    (dic_name, cs_dic, dic_name),
                    (ta_name, cs_ta, ta_name),
                    ("Hplus", cs_ph, "pH"),
                ):
                    if cs_val is not None and sp_chk in species_defs and isinstance(species_defs[sp_chk], dict):
                        sp_val = _extract_dirichlet_val(species_defs[sp_chk], ureg=ureg)
                        if sp_val is not None and abs(float(sp_val) - float(cs_val)) > 1e-6:
                            raise ValidationError(
                                f"Conflicting top boundary values for '{label}': species['{sp_chk}'] sets {sp_val}, "
                                f"while speciation['{sys_name}'] sets {cs_val}. Specify it in one place only."
                            )
                if cs_ph is not None and module_ph is not None and abs(float(module_ph) - float(cs_ph)) > 1e-6:
                    raise ValidationError(
                        f"Conflicting pH values: module-level pH={module_ph} vs "
                        f"speciation['{sys_name}'] pH={cs_ph}. Specify pH in one place only."
                    )

            # Store extracted bc_top / bc_bot dicts for model.py
            if cs_dic is not None:
                norm_sys.setdefault("DIC", cs_dic)
            if cs_ta is not None:
                norm_sys.setdefault("TA", cs_ta)
            if cs_ph is not None:
                norm_sys.setdefault("pH", cs_ph)

            # Auto-synthesize DIC and TA transport species (or fill defaults on user-declared dicts)
            dic_defaults: dict[str, Any] = {
                "phase": "liquid",
                "include": True,
                "formula": "CO2",
                "diff_coeff_function": "diff_coeff",
                "diffusion": dict(DEFAULT_SPECIATED_DIFFUSION_PARAMS["HCO3"]),
                "prefill": True,
            }
            ta_defaults: dict[str, Any] = {
                "phase": "liquid",
                "include": True,
                "formula": "HCO3-",
                "diff_coeff_function": "diff_coeff",
                "diffusion": dict(DEFAULT_SPECIATED_DIFFUSION_PARAMS["HCO3"]),
                "prefill": True,
            }
            for pool_name, pool_defs in ((dic_name, dic_defaults), (ta_name, ta_defaults)):
                if pool_name not in species_defs:
                    species_defs[pool_name] = dict(pool_defs)
                elif isinstance(species_defs[pool_name], dict):
                    for dk, dv in pool_defs.items():
                        species_defs[pool_name].setdefault(dk, copy.deepcopy(dv))

            # Auto-register DIC isotopes if declared on carbonate_system
            carb_isos = norm_sys.get("isotopes")
            if isinstance(carb_isos, dict) and carb_isos:
                dic_iso_map = carb_isos.get(dic_name) if isinstance(carb_isos.get(dic_name), dict) else carb_isos
                if isinstance(dic_iso_map, dict):
                    species_defs[dic_name].setdefault("isotopes", {})
                    for comp_name, iso_ref in dic_iso_map.items():
                        if isinstance(iso_ref, str):
                            species_defs[dic_name]["isotopes"][comp_name] = iso_ref
                            if comp_name not in species_defs:
                                std_key = iso_ref
                                elem = iso_ref
                                if isotope_standards:
                                    std_key, std_meta = resolve_isotope_standard(iso_ref, isotope_standards)
                                    elem = std_meta["element"]
                                species_defs[comp_name] = {
                                    "phase": "liquid",
                                    "include": species_defs[dic_name].get("include", True),
                                    "formula": species_defs[dic_name].get("formula", "CO2"),
                                    "diffusion": species_defs[dic_name].get("diffusion"),
                                    "diff_coeff_function": species_defs[dic_name].get("diff_coeff_function"),
                                    "isotope_of": dic_name,
                                    "isotope_standard": std_key,
                                    "element": elem,
                                    "prefill": species_defs[dic_name].get("prefill", True),
                                }

            # Populate bc_map entries for auto-synthesized DIC / TA if bc_map is provided
            if bc_map is not None:
                bot_dic = _pick_carb_bc(("DIC", "dic", dic_name), bc_bot_blk)
                bot_ta = _pick_carb_bc(("TA", "ta", ta_name), bc_bot_blk)
                for pool_name, top_v, bot_v in (
                    (dic_name, cs_dic, bot_dic),
                    (ta_name, cs_ta, bot_ta),
                ):
                    if pool_name not in bc_map:
                        bc_entry_p: dict[str, Any] = {
                            "type": "Dirichlet",
                            "top": float(top_v) if top_v is not None else 0.0,
                            "phase": "liquid",
                            "bot_type": "Dirichlet" if bot_v is not None else "Neumann",
                            "bot": float(bot_v) if bot_v is not None else 0.0,
                        }
                        if isinstance(bc_top_blk, dict) and isotope_standards:
                            for std_k in isotope_standards:
                                if std_k in bc_top_blk:
                                    bc_entry_p[std_k] = float(bc_top_blk[std_k])
                        bc_map[pool_name] = bc_entry_p
                    elif bot_v is not None:
                        bc_map[pool_name]["bot_type"] = "Dirichlet"
                        bc_map[pool_name]["bot"] = float(bot_v)

                # Synthesize bc_map for DIC isotope companions added via carbonate_system or deferred DIC bc_top
                if isotope_standards:
                    for comp_name, c_meta in list(species_defs.items()):
                        if isinstance(c_meta, dict) and c_meta.get("isotope_of") == dic_name and comp_name not in bc_map:
                            p_bc = bc_map.get(dic_name, {})
                            std_k = c_meta.get("isotope_standard", "")
                            if std_k in isotope_standards:
                                ratio_s = float(isotope_standards[std_k]["ratio"])
                                d_val = float(p_bc.get(std_k, 0.0))
                                top_bulk = float(p_bc.get("top") or 0.0)
                                bot_bulk = float(p_bc.get("bot") or 0.0)
                                comp_bc: dict[str, Any] = {
                                    "type": p_bc.get("type", "Dirichlet"),
                                    "top": get_l_mass(top_bulk, d_val, ratio_s),
                                    "phase": "liquid",
                                    "bot_type": p_bc.get("bot_type", "Neumann"),
                                    "bot": (
                                        get_l_mass(bot_bulk, d_val, ratio_s)
                                        if p_bc.get("bot_type") == "Dirichlet"
                                        else bot_bulk
                                    ),
                                }
                                bc_map[comp_name] = comp_bc

            # Auto-register all carbonate equilibrium sub-species (CO2, HCO3, CO3) and Hplus, OH, pH
            carb_sub_defs: dict[str, dict[str, Any]] = {
                "CO2": {"phase": "liquid", "include": False, "formula": "CO2", "equilibrium_of": dic_name, "include_in_TA": 0.0, "_auto_synthesized": True},
                "HCO3": {"phase": "liquid", "include": False, "formula": "HCO3-", "equilibrium_of": dic_name, "include_in_TA": 1.0, "_auto_synthesized": True},
                "CO3": {"phase": "liquid", "include": False, "formula": "CO3^2-", "equilibrium_of": dic_name, "include_in_TA": 2.0, "_auto_synthesized": True},
                "Hplus": {"phase": "liquid", "include": False, "formula": "H+", "_auto_synthesized": True},
                "OH": {"phase": "liquid", "include": False, "formula": "OH-", "_auto_synthesized": True},
                "pH": {"phase": "liquid", "include": False, "formula": "H+", "_auto_synthesized": True},
            }
            for sub_name, sub_defaults in carb_sub_defs.items():
                if sub_name not in species_defs:
                    species_defs[sub_name] = dict(sub_defaults)
                elif isinstance(species_defs[sub_name], dict):
                    for dk, dv in sub_defaults.items():
                        species_defs[sub_name].setdefault(dk, dv)

            # Optional automatic seawater borate system
            if norm_sys.get("include_borate", False):
                if "TBOH4" not in species_defs:
                    species_defs["TBOH4"] = {
                        "phase": "liquid",
                        "include": True,
                        "formula": "B(OH)3",
                        "diff_coeff_function": "diff_coeff",
                        "diffusion": dict(DEFAULT_SPECIATED_DIFFUSION_PARAMS["BOH3"]),
                        "prefill": True,
                        "_auto_boron": True,
                    }
                if bc_map is not None and "TBOH4" not in bc_map:
                    bc_map["TBOH4"] = {
                        "type": "Dirichlet",
                        "top": 0.0,
                        "phase": "liquid",
                        "bot_type": "Neumann",
                        "bot": 0.0,
                        "_auto_boron": True,
                    }
                if not any(
                    isinstance(v, dict) and v.get("primary") == "TBOH4"
                    for v in list(working_raw.values()) + list(extra_systems.values())
                ):
                    extra_systems["borate_acid_base"] = {
                        "type": "acid_base",
                        "primary": "TBOH4",
                        "preset": "borate",
                    }

        # If partition fractions are declared, propagate to primary species if not already set
        fractions = norm_sys.get("fractions", {})
        if isinstance(fractions, dict):
            primary_sp = norm_sys.get("primary") or norm_sys.get("parent")
            if isinstance(primary_sp, str) and primary_sp in species_defs and "partition" not in species_defs[primary_sp]:
                species_defs[primary_sp]["partition"] = copy.deepcopy(fractions)

        # Register any sub-species declared in this speciation block into species_defs
        sub_sp = norm_sys.get("species", {})
        primary_val = norm_sys.get("primary", norm_sys.get("parent"))
        eq_parent = primary_val if isinstance(primary_val, str) else (
            primary_val.get("dic", primary_val.get("DIC")) if isinstance(primary_val, dict) else None
        )

        # Support equilibrium_fractionation (preferred) or isotope_fractionation (alias)
        eq_frac_cfg = norm_sys.get("equilibrium_fractionation", norm_sys.get("isotope_fractionation"))

        if isinstance(sub_sp, dict):
            stype_norm = norm_sys.get("type", "")
            parent_formula = species_defs.get(eq_parent, {}).get("formula") if eq_parent else None
            for sp_name, sp_meta in sub_sp.items():
                if isinstance(sp_meta, dict):
                    default_formula = (
                        sp_meta.get("formula")
                        or KNOWN_SUBSPECIES_FORMULAS.get(sp_name)
                        or (
                            parent_formula
                            if (parent_formula and (stype_norm in ("partition", "complexation") or "alias_of" in sp_meta))
                            else sp_name
                        )
                    )
                    if sp_name not in species_defs:
                        species_defs[sp_name] = {
                            "phase": sp_meta.get("phase", "liquid"),
                            "include": False,
                            "formula": default_formula,
                            "equilibrium_of": eq_parent,
                        }
                    else:
                        species_defs[sp_name].setdefault("formula", default_formula)
                    if "fraction" in sp_meta and sp_meta["fraction"] is not None:
                        species_defs[sp_name]["fraction"] = sp_meta["fraction"]
                    if "phase" in sp_meta:
                        species_defs[sp_name]["phase"] = sp_meta["phase"]
                    if "alias_of" in sp_meta:
                        species_defs[sp_name]["alias_of"] = sp_meta["alias_of"]
                    elif norm_sys.get("type") == "partition" and eq_parent:
                        if "diss" in sp_name.lower() or "liq" in sp_name.lower():
                            species_defs[sp_name].setdefault("alias_of", f"{eq_parent}.dissolved")
                        elif "sorb" in sp_name.lower():
                            species_defs[sp_name].setdefault("alias_of", f"{eq_parent}.sorbed")
                    if "include_in_TA" in sp_meta:
                        species_defs[sp_name]["include_in_TA"] = float(sp_meta["include_in_TA"])
                    if "diffusion" in sp_meta and sp_meta["diffusion"] is not None:
                        species_defs[sp_name]["diffusion"] = copy.deepcopy(sp_meta["diffusion"])
                    if "diff_coeff_function" in sp_meta and sp_meta["diff_coeff_function"] is not None:
                        species_defs[sp_name]["diff_coeff_function"] = sp_meta["diff_coeff_function"]
                    if "equilibrium_of" not in species_defs[sp_name] and eq_parent:
                        species_defs[sp_name]["equilibrium_of"] = eq_parent
                    if "constants" in norm_sys and "constants" not in species_defs[sp_name]:
                        species_defs[sp_name]["constants"] = copy.deepcopy(norm_sys["constants"])
                    if eq_frac_cfg and "equilibrium_fractionation" not in species_defs[sp_name]:
                        species_defs[sp_name]["equilibrium_fractionation"] = copy.deepcopy(eq_frac_cfg)
                    if "isotopes" in sp_meta and isinstance(sp_meta["isotopes"], dict):
                        species_defs[sp_name]["isotopes"] = copy.deepcopy(sp_meta["isotopes"])
                        for iso_sp_name, iso_ref in sp_meta["isotopes"].items():
                            if iso_sp_name not in species_defs:
                                parent_base = eq_parent
                                parent_meta = species_defs.get(parent_base, {}) if parent_base else {}
                                parent_iso_dict = parent_meta.get("isotopes", {})
                                parent_comp = None
                                for p_comp, p_ref in parent_iso_dict.items():
                                    if p_ref == iso_ref:
                                        parent_comp = p_comp
                                        break
                                species_defs[iso_sp_name] = {
                                    "phase": sp_meta.get("phase", "liquid"),
                                    "include": False,
                                    "formula": default_formula,
                                    "isotope_of": sp_name,
                                    "equilibrium_of": parent_comp or parent_base,
                                    "fraction": sp_meta.get("fraction"),
                                }
                                if "constants" in norm_sys:
                                    species_defs[iso_sp_name]["constants"] = copy.deepcopy(norm_sys["constants"])
                                if eq_frac_cfg:
                                    species_defs[iso_sp_name]["equilibrium_fractionation"] = copy.deepcopy(eq_frac_cfg)
        elif isinstance(sub_sp, (list, tuple)):
            for sp_name in sub_sp:
                if sp_name not in species_defs:
                    default_formula = KNOWN_SUBSPECIES_FORMULAS.get(sp_name, sp_name)
                    sp_entry: dict[str, Any] = {
                        "phase": "liquid",
                        "include": False,
                        "formula": default_formula,
                    }
                    if eq_parent and stype != "carbonate_system":
                        sp_entry["equilibrium_of"] = eq_parent
                    elif sp_name in ("CO2", "HCO3", "CO3"):
                        sp_entry["equilibrium_of"] = eq_parent or "DIC"
                    species_defs[sp_name] = sp_entry

        # Validate equilibrium_fractionation species keys if specified as a dict
        if eq_frac_cfg is not None:
            alpha_val = eq_frac_cfg.get("alpha") if isinstance(eq_frac_cfg, dict) else eq_frac_cfg
            if isinstance(alpha_val, dict):
                for a_key in alpha_val:
                    clean_k = str(a_key).strip()
                    tokens = None
                    if "_to_" in clean_k:
                        tokens = clean_k.split("_to_")
                    elif " / " in clean_k:
                        tokens = clean_k.split(" / ")
                    elif "/" in clean_k:
                        tokens = clean_k.split("/")

                    if tokens and len(tokens) == 2:
                        s1, s2 = tokens[0].strip(), tokens[1].strip()
                        for s in (s1, s2):
                            if s not in species_defs:
                                loc_str = f" in speciation system '{sys_name}'"
                                print(
                                    f"\n[MANTIS ERROR]{loc_str} 'equilibrium_fractionation' references unknown species or isotope companion '{s}'.\n"
                                    f"Key '{clean_k}' must refer to recognized species declared in the model (e.g. 'H2S_S32_to_HS_S32').\n"
                                    f"Available species: {sorted(list(species_defs.keys()))}.\n",
                                    file=sys.stderr,
                                )
                                sys.exit(1)

        speciation_defs[sys_name] = norm_sys

    # Expand any extra systems added automatically (e.g. include_borate=True)
    if extra_systems:
        extra_norm = validate_and_normalize_speciation(
            extra_systems,
            species_defs,
            ureg=ureg,
            bc_map=bc_map,
            isotope_standards=isotope_standards,
        )
        speciation_defs.update(extra_norm)

    return speciation_defs
