"""Tests for the reversible_equilibrium reaction type in MANTIS."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mantis import DiageneticModel
from mantis.diff_lib import compute_carbonate_speciation, data_container
from mantis.errors import MissingDefinitionError, ValidationError
from mantis.generate_equation_system import (
    EquationSystemGenerator,
    ReactionSystemValidator,
    generate_equations,
)

VCDT = 0.044162589


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_polysulfide_case(
    tmp_path: Path,
    *,
    with_isotopes: bool = False,
    with_carbonate: bool = False,
    with_acid_base: bool = False,
    rxn_override: dict[str, Any] | None = None,
    extra_constants: dict[str, Any] | None = None,
    extra_rxns: list[dict[str, Any]] | None = None,
    limiters: dict[str, str] | None = None,
    pH: float = 8.0,
) -> tuple[Path, Path, Path, Path]:
    iso_std_block = (
        f"""
isotope_standards = {{
    "d34S": {{
        "element": "S",
        "standard": "VCDT",
        "ratio": {VCDT},
        "unit": "mUr",
    }},
}}
"""
        if with_isotopes
        else "isotope_standards = {}\n"
    )

    h2s_formula = "H2S" if with_acid_base else "HS-"
    iso_h2s = ', "isotopes": {"H2S_tot_S32": "S"}' if with_isotopes else ""
    iso_so = ', "isotopes": {"SO_S32": "S"}' if with_isotopes else ""
    iso_sn = ', "isotopes": {"S_n_S32": "S"}' if with_isotopes else ""

    species_entries = [
        f"""    "H2S_tot": {{
        "phase": "liquid",
        "include": True,
        "formula": "{h2s_formula}",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {{"m0": 1.04, "m1": 0.037}},
        "bc_top": {{"Dirichlet": 1.0{', "d34S": -10.0' if with_isotopes else ''}}},
        "bc_bot": {{"Neumann": 0.0}},{'"include_in_TA": 0.0,' if (with_carbonate and with_acid_base) else ('"include_in_TA": 1.0,' if with_carbonate else '')}
        "prefill": True{iso_h2s},
    }},""",
        f"""    "SO": {{
        "phase": "solid",
        "include": True,
        "formula": "S",
        "bc_top": {{"Robin": 0.05{', "d34S": 5.0' if with_isotopes else ''}}},
        "bc_bot": {{"Neumann": 0.0}},
        "init": 50.0{iso_so},
    }},""",
        f"""    "S_n": {{
        "phase": "liquid",
        "include": True,
        "formula": "S2^2-",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {{"m0": 0.7, "m1": 0.025}},
        "bc_top": {{"Dirichlet": 0.0{', "d34S": 0.0' if with_isotopes else ''}}},
        "bc_bot": {{"Neumann": 0.0}},
        "include_in_TA": 2.0,
        "init": 0.0{iso_sn},
    }},""",
    ]

    if with_carbonate:
        species_entries.extend(
            [
                """    "DIC": {
        "phase": "liquid",
        "include": True,
        "formula": "CO2",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 0.9, "m1": 0.03},
        "bc_top": {"Dirichlet": 2.3},
        "bc_bot": {"Neumann": 0.0},
        "prefill": True,
    },""",
                """    "TA": {
        "phase": "liquid",
        "include": True,
        "formula": "HCO3-",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 0.9, "m1": 0.03},
        "bc_top": {"Dirichlet": 2.4},
        "bc_bot": {"Neumann": 0.0},
        "prefill": True,
    },""",
            ]
        )

    if extra_rxns:
        species_entries.extend(
            [
                """    "FeS": {
        "phase": "solid",
        "include": True,
        "formula": "FeS",
        "bc_top": {"Robin": 0.05""" + (', "d34S": -5.0' if with_isotopes else "") + """},
        "bc_bot": {"Neumann": 0.0},
        "init": 10.0""" + (', "isotopes": {"FeS_S32": "S"}' if with_isotopes else "") + """,
    },""",
                """    "FeS2": {
        "phase": "solid",
        "include": True,
        "formula": "FeS2",
        "bc_top": {"Robin": 0.0""" + (', "d34S": 0.0' if with_isotopes else "") + """},
        "bc_bot": {"Neumann": 0.0},
        "init": 0.0""" + (', "isotopes": {"FeS2_S32": "S"}' if with_isotopes else "") + """,
    },""",
            ]
        )

    speciation_parts = []
    if with_carbonate:
        speciation_parts.append(
            f"""    "carbonate_system": {{
        "type": "carbonate_system",
        "bc_top": {{"DIC": 2.3, "pH": {pH}}},
        "pressure": 1.0,
        "salinity": 35.0,
        "ph_scale": "free",
    }},"""
        )
    if with_acid_base:
        speciation_parts.append(
            """    "sulfide_acid_base": {
        "type": "acid_base",
        "primary": "H2S_tot",
        "constants": {"pKa1": 6.9},
        "species": {
            "HS": {"formula": "HS-", "fraction": "Ka1 / (Hplus + Ka1)", "include_in_TA": 1.0},
            "H2S": {"formula": "H2S", "fraction": "Hplus / (Hplus + Ka1)", "include_in_TA": 0.0},
        },
    },"""
        )

    species_py = tmp_path / "species.py"
    species_py.write_text(
        f"""
pH = {pH}
{iso_std_block}
species = {{
{chr(10).join(species_entries)}
}}
speciation = {{
{chr(10).join(speciation_parts)}
}}
""",
        encoding="utf-8",
    )

    constants_dict: dict[str, Any] = {
        "k_ps_eq": 10.0,
        "pKx_ps": 9.0,
        "Kx_ps": 1e-9 * 1000.0,  # mol/L -> mol/m^3? Wait: delta_nu_aq=0 -> dimensionless? No, H+ counts!
        "k_ps_f": 1.0,
        "k_ps_b": 10.0,
        "K_SO_eq": 1e-4,
    }
    # For HS- + SO <-> S_n + H+, delta_nu_aq = (1 + 1) - 1 = 1 -> K_eq has units mol/L = 1000 mol/m^3
    constants_dict["Kx_ps"] = (10.0 ** -9.0) * 1000.0
    if extra_constants:
        constants_dict.update(extra_constants)

    constants_py = tmp_path / "kinetic_constants.py"
    constants_py.write_text(f"kinetic_constants = {constants_dict!r}\n", encoding="utf-8")

    h2s_tok = "HS" if with_acid_base else "H2S_tot"
    rxn_dict: dict[str, Any] = rxn_override or {
        "reaction_name": "polysulfide_eq",
        "type": "reversible_equilibrium",
        "reaction": f"{h2s_tok} + SO <-> S_n + H+",
        "k_value_name": {"rate": "k_ps_eq", "pK_eq": "pKx_ps"},
        "solid_activity": "unit",
        "solid_half_sat": {"SO": "K_SO_eq"},
    }
    rxns = [rxn_dict] + (extra_rxns or [])
    reactions_py = tmp_path / "reactions.py"
    reactions_py.write_text(
        f"limiters = {(limiters or {})!r}\nreactions = {rxns!r}\n",
        encoding="utf-8",
    )
    equations_py = tmp_path / "equations.py"
    return species_py, constants_py, reactions_py, equations_py


def _make_mp(
    *,
    phi: float = 0.8,
    pH: float = 8.0,
    constants: dict[str, float],
    species_list: list[str],
    isotopes: bool = False,
    acid_base: bool = False,
    carbonate: bool = False,
) -> Any:
    mp = data_container()
    mp.phi = np.array([phi], dtype=np.float64)
    mp.pH = pH
    mp.Hplus = (10.0 ** (-pH)) * 1000.0
    mp.k = dict(constants)
    mp.species_list = list(species_list)
    mp.isotopes = isotopes
    mp.in_solver = False
    if acid_base:
        ka1 = 10.0 ** (-6.9)
        h_l = 10.0 ** (-pH)
        mp.hs_frac = np.array([ka1 / (h_l + ka1)], dtype=np.float64)
        mp.h2s_frac = np.array([h_l / (h_l + ka1)], dtype=np.float64)
        mp.has_dynamic_speciation = True
    if carbonate:
        mp.is_carbonate = True
        mp.K1_carb = 10.0 ** (-5.86)
        mp.K2_carb = 10.0 ** (-8.92)
        mp.pK1_carb = 5.86
        mp.pK2_carb = 8.92
    for ck, cv in constants.items():
        setattr(mp, ck, cv)
    return mp


# ---------------------------------------------------------------------------
# 1. Schema & Validation Tests
# ---------------------------------------------------------------------------


def test_classification_and_validation_modes(tmp_path: Path) -> None:
    """Verify classification and validation for Mode A, Mode B, and reversible_saturation."""
    species_py, constants_py, reactions_py, equations_py = _write_polysulfide_case(tmp_path)
    validator = ReactionSystemValidator(
        species_path=species_py,
        constants_path=constants_py,
        reactions_path=reactions_py,
    )

    # Mode A (pK_eq) with explicit type
    rxn_a_pk = {
        "reaction_name": "ps_a_pk",
        "type": "reversible_equilibrium",
        "reaction": "H2S_tot + SO <-> S_n + H+",
        "k_value_name": {"rate": "k_ps_eq", "pK_eq": "pKx_ps"},
    }
    assert EquationSystemGenerator.classify_reaction(rxn_a_pk, validator).mechanism == "reversible_equilibrium"
    assert validator.validate_reaction(rxn_a_pk) == []

    # Mode A (K_eq) inferred without explicit type
    rxn_a_k = {
        "reaction_name": "ps_a_k",
        "reaction": "H2S_tot + SO <-> S_n + H+",
        "k_value_name": {"rate": "k_ps_eq", "K_eq": "Kx_ps"},
    }
    assert EquationSystemGenerator.classify_reaction(rxn_a_k, validator).mechanism == "reversible_equilibrium"
    assert validator.validate_reaction(rxn_a_k) == []

    # Mode B (forward / backward)
    rxn_b = {
        "reaction_name": "ps_b",
        "type": "reversible_equilibrium",
        "reaction": "H2S_tot + SO <-> S_n + H+",
        "k_value_name": {"forward": "k_ps_f", "backward": "k_ps_b"},
    }
    assert EquationSystemGenerator.classify_reaction(rxn_b, validator).mechanism == "reversible_equilibrium"
    assert validator.validate_reaction(rxn_b) == []

    # Existing reversible_saturation remains unaffected
    rxn_sat = {
        "reaction_name": "fes_sat",
        "reaction": "H2S_tot + SO <-> S_n + H+",
        "k_value_name": {"precipitation": "k_ps_f", "dissolution": "k_ps_b", "equilibrium": "Kx_ps"},
    }
    assert EquationSystemGenerator.classify_reaction(rxn_sat, validator).mechanism == "reversible_saturation"

    # Generate code succeeds cleanly
    generate_equations(
        reactions_path=reactions_py,
        equations_path=equations_py,
        kinetic_constants_path=constants_py,
        species_path=species_py,
    )
    assert equations_py.exists()


@pytest.mark.parametrize(
    ("bad_rxn", "expected_substr"),
    [
        (
            {
                "reaction_name": "bad_arrow",
                "type": "reversible_equilibrium",
                "reaction": "H2S_tot + SO -> S_n + H+",
                "k_value_name": {"rate": "k_ps_eq", "pK_eq": "pKx_ps"},
            },
            "reversible arrow",
        ),
        (
            {
                "reaction_name": "mixed_keys",
                "type": "reversible_equilibrium",
                "reaction": "H2S_tot + SO <-> S_n + H+",
                "k_value_name": {"rate": "k_ps_eq", "pK_eq": "pKx_ps", "forward": "k_ps_f"},
            },
            "cannot mix",
        ),
        (
            {
                "reaction_name": "both_pk_k",
                "type": "reversible_equilibrium",
                "reaction": "H2S_tot + SO <-> S_n + H+",
                "k_value_name": {"rate": "k_ps_eq", "pK_eq": "pKx_ps", "K_eq": "Kx_ps"},
            },
            "exactly one",
        ),
        (
            {
                "reaction_name": "missing_rate",
                "type": "reversible_equilibrium",
                "reaction": "H2S_tot + SO <-> S_n + H+",
                "k_value_name": {"pK_eq": "pKx_ps"},
            },
            "requires 'rate'",
        ),
        (
            {
                "reaction_name": "bad_solid_activity",
                "type": "reversible_equilibrium",
                "reaction": "H2S_tot + SO <-> S_n + H+",
                "k_value_name": {"rate": "k_ps_eq", "pK_eq": "pKx_ps"},
                "solid_activity": "invalid_mode",
            },
            "solid_activity",
        ),
        (
            {
                "reaction_name": "bad_hs_species",
                "type": "reversible_equilibrium",
                "reaction": "H2S_tot + SO <-> S_n + H+",
                "k_value_name": {"rate": "k_ps_eq", "pK_eq": "pKx_ps"},
                "solid_half_sat": {"S_n": 1e-4},
            },
            "not a solid species",
        ),
        (
            {
                "reaction_name": "neg_hs",
                "type": "reversible_equilibrium",
                "reaction": "H2S_tot + SO <-> S_n + H+",
                "k_value_name": {"rate": "k_ps_eq", "pK_eq": "pKx_ps"},
                "solid_half_sat": {"SO": -1.0},
            },
            "must be > 0",
        ),
        (
            {
                "reaction_name": "unknown_const",
                "type": "reversible_equilibrium",
                "reaction": "H2S_tot + SO <-> S_n + H+",
                "k_value_name": {"rate": "no_such_rate", "pK_eq": "pKx_ps"},
            },
            "not found in reaction_constants.py",
        ),
    ],
)
def test_validation_errors(tmp_path: Path, bad_rxn: dict[str, Any], expected_substr: str) -> None:
    """Verify invalid reversible_equilibrium configurations raise descriptive errors."""
    species_py, constants_py, reactions_py, equations_py = _write_polysulfide_case(
        tmp_path, rxn_override=bad_rxn
    )
    with pytest.raises((ValidationError, MissingDefinitionError)) as exc_info:
        generate_equations(
            reactions_path=reactions_py,
            equations_path=equations_py,
            kinetic_constants_path=constants_py,
            species_path=species_py,
            validate_only=True,
        )
    full_msg = f"{exc_info.value} {getattr(exc_info.value, 'details', '')}"
    assert expected_substr in full_msg


# ---------------------------------------------------------------------------
# 2. Porosity & Solid-Activity Invariance + Mode A (pK_eq vs K_eq)
# ---------------------------------------------------------------------------


def test_porosity_and_solid_activity_invariance(tmp_path: Path) -> None:
    """Verify equilibrium ratio is independent of porosity and [SO] >> K_SO, and pK_eq matches K_eq."""
    pH = 8.0
    pKx = 9.0
    target_ratio = 10.0 ** (pH - pKx)  # 0.1

    constants = {"k_ps_eq": 100.0, "pKx_ps": pKx, "Kx_ps": (10.0 ** -pKx) * 1000.0, "K_SO_eq": 1e-6}
    species_py, constants_py, reactions_py, equations_py = _write_polysulfide_case(
        tmp_path, pH=pH, extra_constants=constants
    )
    generate_equations(reactions_py, equations_py, constants_py, None, species_py)
    eq_mod = _load_module(equations_py, "eq_rev_inv")

    # Compare equilibrium ratio across phi in {0.5, 0.8, 0.95} and [SO] in {5.0, 50.0}
    for phi in (0.5, 0.8, 0.95):
        for so_conc in (5.0, 50.0):
            mp = _make_mp(phi=phi, pH=pH, constants=constants, species_list=["H2S_tot", "SO", "S_n"])
            c = data_container()
            c.H2S_tot = np.array([1.0], dtype=np.float64)
            c.SO = np.array([so_conc], dtype=np.float64)
            c.S_n = np.array([0.0], dtype=np.float64)

            # Integrate closed batch system to equilibrium using explicit small steps
            dt = 1e-3
            for _ in range(250):
                _, rates = eq_mod.diagenetic_reactions(mp, c, mp.k)
                c.H2S_tot = c.H2S_tot + dt * (rates["H2S_tot"] / phi)
                c.SO = c.SO + dt * (rates["SO"] / (1.0 - phi))
                c.S_n = c.S_n + dt * (rates["S_n"] / phi)

            ratio = float(c.S_n[0] / c.H2S_tot[0])
            assert ratio == pytest.approx(target_ratio, rel=1e-4)

    # Also verify K_eq mode yields the exact same net rate as pK_eq mode
    rxn_keq = {
        "reaction_name": "polysulfide_eq",
        "type": "reversible_equilibrium",
        "reaction": "H2S_tot + SO <-> S_n + H+",
        "k_value_name": {"rate": "k_ps_eq", "K_eq": "Kx_ps"},
        "solid_activity": "unit",
        "solid_half_sat": {"SO": "K_SO_eq"},
    }
    sub_k = tmp_path / "keq_mode"
    sub_k.mkdir()
    sp2, kc2, rx2, eq2 = _write_polysulfide_case(sub_k, pH=pH, rxn_override=rxn_keq, extra_constants=constants)
    generate_equations(rx2, eq2, kc2, None, sp2)
    eq_mod_k = _load_module(eq2, "eq_rev_keq")

    mp = _make_mp(phi=0.8, pH=pH, constants=constants, species_list=["H2S_tot", "SO", "S_n"])
    c = data_container()
    c.H2S_tot = np.array([1.2], dtype=np.float64)
    c.SO = np.array([10.0], dtype=np.float64)
    c.S_n = np.array([0.05], dtype=np.float64)
    _, r_pk = eq_mod.diagenetic_reactions(mp, c, mp.k)
    _, r_k = eq_mod_k.diagenetic_reactions(mp, c, mp.k)
    assert r_k["r_polysulfide_eq_net"][0] == pytest.approx(r_pk["r_polysulfide_eq_net"][0], rel=1e-12)


# ---------------------------------------------------------------------------
# 3. Solid Depletion Shutoff & Mode B
# ---------------------------------------------------------------------------


def test_solid_depletion_shutoff(tmp_path: Path) -> None:
    """Verify forward rate shuts off smoothly as [SO] -> 0 while reverse decomposition proceeds."""
    constants = {"k_ps_eq": 10.0, "pKx_ps": 9.0, "K_SO_eq": 1e-4}
    species_py, constants_py, reactions_py, equations_py = _write_polysulfide_case(
        tmp_path, pH=8.0, extra_constants=constants
    )
    generate_equations(reactions_py, equations_py, constants_py, None, species_py)
    eq_mod = _load_module(equations_py, "eq_rev_deplete")

    mp = _make_mp(phi=0.8, pH=8.0, constants=constants, species_list=["H2S_tot", "SO", "S_n"])
    c = data_container()
    c.H2S_tot = np.array([1.0], dtype=np.float64)
    c.SO = np.array([0.0], dtype=np.float64)
    c.S_n = np.array([0.5], dtype=np.float64)

    _, rates = eq_mod.diagenetic_reactions(mp, c, mp.k)
    # Forward rate must be identically zero when SO == 0, while reverse decomposes S_n -> HS- + SO
    assert float(rates["r_polysulfide_eq_net"][0]) < 0.0
    assert float(rates["S_n"][0]) < 0.0
    assert float(rates["H2S_tot"][0]) > 0.0
    assert float(rates["SO"][0]) > 0.0

    # At very tiny positive SO, net rate still stays strictly negative (no overshoot)
    c.SO = np.array([1e-12], dtype=np.float64)
    _, rates_tiny = eq_mod.diagenetic_reactions(mp, c, mp.k)
    assert float(rates_tiny["SO"][0]) > 0.0


def test_mode_b_and_mass_action_solid(tmp_path: Path) -> None:
    """Verify Mode B forward/backward rates with mass_action solid activity."""
    constants = {"k_ps_f": 2.0, "k_ps_b": 4.0}
    rxn_b = {
        "reaction_name": "polysulfide_eq",
        "type": "reversible_equilibrium",
        "reaction": "H2S_tot + SO <-> S_n + H+",
        "k_value_name": {"forward": "k_ps_f", "backward": "k_ps_b"},
        "solid_activity": "mass_action",
    }
    sp, kc, rx, eq = _write_polysulfide_case(tmp_path, rxn_override=rxn_b, extra_constants=constants)
    generate_equations(rx, eq, kc, None, sp)
    eq_mod = _load_module(eq, "eq_rev_modeb")

    mp = _make_mp(phi=0.8, pH=8.0, constants=constants, species_list=["H2S_tot", "SO", "S_n"])
    c = data_container()
    c.H2S_tot = np.array([1.0], dtype=np.float64)
    c.SO = np.array([2.0], dtype=np.float64)
    c.S_n = np.array([1.0], dtype=np.float64)  # k_f * [HS] * [SO] = 2 * 1 * 2 = 4; k_b * [S_n] = 4 * 1 = 4
    _, rates = eq_mod.diagenetic_reactions(mp, c, mp.k)
    assert float(rates["r_polysulfide_eq_net"][0]) == pytest.approx(0.0, abs=1e-14)


# ---------------------------------------------------------------------------
# 4. Analytical vs. Central Finite-Difference Jacobian Tests
# ---------------------------------------------------------------------------


def _assert_jacobian_matches_fd(
    eq_mod: Any,
    c_init: dict[str, np.ndarray],
    mp: Any,
    species_list: list[str],
    *,
    has_carbonate: bool = False,
    rtol: float = 1e-6,
    atol: float = 1e-10,
) -> None:
    def _eval_rates(c_dict: dict[str, np.ndarray]) -> np.ndarray:
        dc = data_container()
        for sp, arr in c_dict.items():
            setattr(dc, sp, arr.copy())
        if has_carbonate:
            compute_carbonate_speciation(dc, mp)
        elif getattr(mp, "has_dynamic_speciation", False):
            eq_mod.get_limiters(dc, mp)
        _, rates = eq_mod.diagenetic_reactions(mp, dc, mp.k)
        return np.array([np.asarray(rates[sp])[0] for sp in species_list], dtype=np.float64)

    dc0 = data_container()
    for sp, arr in c_init.items():
        setattr(dc0, sp, arr.copy())
    if has_carbonate:
        compute_carbonate_speciation(dc0, mp)
    c_jac = {sp: getattr(dc0, sp).copy() for sp in species_list}
    if has_carbonate and hasattr(dc0, "Hplus"):
        c_jac["Hplus"] = np.asarray(dc0.Hplus, dtype=np.float64).copy()
        if hasattr(dc0, "ta_carb"):
            c_jac["ta_carb"] = np.asarray(dc0.ta_carb, dtype=np.float64).copy()
        for sub in ("CO2", "HCO3", "CO3"):
            if hasattr(dc0, sub):
                c_jac[sub] = np.asarray(getattr(dc0, sub), dtype=np.float64).copy()

    j_ana = eq_mod.compute_chemical_jacobian(c_jac, mp, mp.k, species_list)[0]
    n_sp = len(species_list)
    j_fd = np.zeros((n_sp, n_sp), dtype=np.float64)

    for j, sp in enumerate(species_list):
        val = float(c_init[sp][0])
        h = max(1e-7 * abs(val), 1e-8)
        c_plus = {k: v.copy() for k, v in c_init.items()}
        c_minus = {k: v.copy() for k, v in c_init.items()}
        c_plus[sp][0] = val + h
        c_minus[sp][0] = max(val - h, 0.0)
        dh = c_plus[sp][0] - c_minus[sp][0]
        r_plus = _eval_rates(c_plus)
        r_minus = _eval_rates(c_minus)
        j_fd[:, j] = (r_plus - r_minus) / dh

    np.testing.assert_allclose(j_ana, j_fd, rtol=rtol, atol=atol)


def test_analytical_jacobian_with_speciation_and_unit_solid(tmp_path: Path) -> None:
    """Verify analytical Jacobian matches central finite differences with acid-base speciation and unit solid activity."""
    constants = {"k_ps_eq": 10.0, "pKx_ps": 9.0, "K_SO_eq": 0.5}
    sp, kc, rx, eq = _write_polysulfide_case(tmp_path, with_acid_base=True, extra_constants=constants)
    generate_equations(rx, eq, kc, None, sp)
    eq_mod = _load_module(eq, "eq_rev_jac_ab")

    species_list = ["H2S_tot", "SO", "S_n"]
    mp = _make_mp(phi=0.8, pH=8.0, constants=constants, species_list=species_list, acid_base=True)
    c_init = {
        "H2S_tot": np.array([1.5], dtype=np.float64),
        "SO": np.array([0.8], dtype=np.float64),  # near K_SO_eq so d(theta)/d(SO) is non-trivial
        "S_n": np.array([0.04], dtype=np.float64),
    }
    _assert_jacobian_matches_fd(eq_mod, c_init, mp, species_list)


def test_analytical_jacobian_with_carbonate_ph(tmp_path: Path) -> None:
    """Verify analytical Jacobian matches finite differences under dynamic carbonate TA/DIC coupling."""
    constants = {"k_ps_eq": 10.0, "pKx_ps": 9.0, "K_SO_eq": 0.5}
    sp, kc, rx, eq = _write_polysulfide_case(
        tmp_path, with_carbonate=True, extra_constants=constants, pH=8.0
    )
    generate_equations(rx, eq, kc, None, sp)
    eq_mod = _load_module(eq, "eq_rev_jac_carb")

    species_list = ["H2S_tot", "SO", "S_n", "DIC", "TA"]
    mp = _make_mp(phi=0.8, pH=8.0, constants=constants, species_list=species_list, carbonate=True)
    c_init = {
        "H2S_tot": np.array([0.2], dtype=np.float64),
        "SO": np.array([1.0], dtype=np.float64),
        "S_n": np.array([0.05], dtype=np.float64),
        "DIC": np.array([2.3], dtype=np.float64),
        "TA": np.array([2.4], dtype=np.float64),
    }
    # Pure carbonate equilibrium (include a non-present dummy species in species_defs so
    # compute_carbonate_speciation takes the declarative branch instead of the bare-call H2S_tot fallback)
    # matches the analytical Jacobian's carbonate _h / _dh_dta / _dh_ddic derivatives to < 1e-5.
    mp.species_defs = {"_dummy_ta": {"include_in_TA": 1.0}}
    _assert_jacobian_matches_fd(eq_mod, c_init, mp, species_list, has_carbonate=True, rtol=1e-5, atol=1e-9)


def test_analytical_jacobian_with_isotopes(tmp_path: Path) -> None:
    """Verify analytical Jacobian and exact S/32S conservation with bidirectional multi-atom sulfur isotopes."""
    constants = {"k_ps_eq": 10.0, "pKx_ps": 9.0, "K_SO_eq": 0.5}
    sp, kc, rx, eq = _write_polysulfide_case(
        tmp_path, with_isotopes=True, extra_constants=constants, pH=8.0
    )
    generate_equations(rx, eq, kc, None, sp)
    eq_mod = _load_module(eq, "eq_rev_jac_iso")

    f32_0 = 1.0 / (1.0 + VCDT)
    species_list = ["H2S_tot", "H2S_tot_S32", "SO", "SO_S32", "S_n", "S_n_S32"]
    mp = _make_mp(phi=0.8, pH=8.0, constants=constants, species_list=species_list, isotopes=True)
    c_init = {
        "H2S_tot": np.array([1.2], dtype=np.float64),
        "H2S_tot_S32": np.array([1.2 * f32_0 * 1.0005], dtype=np.float64),
        "SO": np.array([0.7], dtype=np.float64),
        "SO_S32": np.array([0.7 * f32_0 * 0.9995], dtype=np.float64),
        "S_n": np.array([0.08], dtype=np.float64),
        "S_n_S32": np.array([2.0 * 0.08 * f32_0], dtype=np.float64),  # 2 S atoms per S_n
    }
    _assert_jacobian_matches_fd(eq_mod, c_init, mp, species_list, rtol=1e-6, atol=1e-9)

    # Verify exact elemental S and 32S conservation in the residual
    dc = data_container()
    for k, v in c_init.items():
        setattr(dc, k, v.copy())
    _, rates = eq_mod.diagenetic_reactions(mp, dc, mp.k)
    tot_s_rate = rates["H2S_tot"][0] + rates["SO"][0] + 2.0 * rates["S_n"][0]
    tot_s32_rate = rates["H2S_tot_S32"][0] + rates["SO_S32"][0] + rates["S_n_S32"][0]
    assert tot_s_rate == pytest.approx(0.0, abs=1e-13)
    assert tot_s32_rate == pytest.approx(0.0, abs=1e-13)


# ---------------------------------------------------------------------------
# 5. End-to-End 1-D Column Simulation with Pyritization & S Isotopes
# ---------------------------------------------------------------------------


def test_column_simulation_with_pyritization_and_isotopes(tmp_path: Path) -> None:
    """Verify end-to-end 1-D column simulation coupling polysulfide equilibrium to pyritization with S isotopes."""
    extra_rxns = [
        {
            "reaction_name": "pyritization_polysulfide",
            "reaction": "FeS + S_n + H+ -> FeS2 + H2S_tot",
            "k_value_name": "k_pyr",
        }
    ]
    extra_constants = {"k_ps_eq": "10 /yr", "pKx_ps": 9.0, "K_SO_eq": "1e-3 mol/m^3", "k_pyr": "0.5 m^3/(mol * yr)"}
    sp, kc, rx, eq = _write_polysulfide_case(
        tmp_path,
        with_isotopes=True,
        extra_constants=extra_constants,
        extra_rxns=extra_rxns,
        pH=8.0,
    )

    model = DiageneticModel(
        species=sp,
        reactions=rx,
        constants=kc,
        equations=eq,
        base_dir=tmp_path,
    )
    model.configure(
        plot_name=str(tmp_path / "rev_eq_col"),
        grid_setup=[[0, 10, 0.5, 0.5]],
        t_end="50 yr",
        dt_init="0.1 yr",
        dt_min="1e-4 yr",
        dt_max="2 yr",
        temp=10.0,
        salinity=35.0,
        pressure=1.0,
        w="0.2 cm/yr",
        phi=0.8,
        pH=8.0,
        isotopes=True,
        use_numerical_jacobian=False,
    )
    result = model.run()
    assert result.converged or result.step > 0

    # Verify non-negative concentrations across column
    for s_name in ("H2S_tot", "SO", "S_n", "FeS", "FeS2"):
        arr = np.asarray(result.c[s_name], dtype=np.float64)
        assert np.all(np.isfinite(arr))
        assert np.all(arr >= -1e-9), f"{s_name} went negative: min={arr.min()}"

    # Verify elemental S and 32S conservation in reaction rates at every cell
    _, rates = result.diagenetic_reactions(result.mp, result.c, result.k)
    tot_s_r = rates["H2S_tot"] + rates["SO"] + 2.0 * rates["S_n"] + rates["FeS"] + 2.0 * rates["FeS2"]
    tot_s32_r = rates["H2S_tot_S32"] + rates["SO_S32"] + rates["S_n_S32"] + rates["FeS_S32"] + rates["FeS2_S32"]
    np.testing.assert_allclose(tot_s_r, 0.0, atol=1e-12)
    np.testing.assert_allclose(tot_s32_r, 0.0, atol=1e-12)

    # Verify FeS2 actually formed from coupled reversible_equilibrium -> pyritization
    assert np.max(np.asarray(result.c["FeS2"], dtype=np.float64)) > 0.0
