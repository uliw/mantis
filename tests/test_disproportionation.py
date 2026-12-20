"""Regression tests for elemental sulfur disproportionation and isotope mass balance."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mantis.diff_lib import calculate_disproportionation_branch_coeffs, data_container
from mantis.errors import ValidationError
from mantis.generate_equation_system import (
    ReactionSystemValidator,
    generate_equations,
)

VCDT = 0.044162589


def _write_dispro_case(
    tmp_path: Path,
    iso_frac_cfg: dict[str, Any] | None = None,
    extra_constants: dict[str, Any] | None = None,
) -> tuple[Path, Path, Path, Path]:
    species_py = tmp_path / "species.py"
    species_py.write_text(
        f"""
isotope_standards = {{
    "d34S": {{
        "element": "S",
        "standard": "VCDT",
        "ratio": {VCDT},
        "unit": "mUr",
    }},
}}

species = {{
    "S0": {{
        "phase": "solid",
        "include": True,
        "formula": "S",
        "isotopes": {{"S0_S32": "S"}},
        "bc_top": {{"Robin": 0.0}},
    }},
    "SO4": {{
        "phase": "liquid",
        "include": True,
        "formula": "SO4^2-",
        "isotopes": {{"SO4_S32": "S"}},
        "bc_top": {{"Dirichlet": 28.0, "d34S": 21.0}},
    }},
    "H2S_tot": {{
        "phase": "liquid",
        "include": True,
        "formula": "H2S",
        "isotopes": {{"H2S_tot_S32": "S"}},
        "bc_top": {{"Dirichlet": 0.1, "d34S": 0.0}},
    }},
}}
""",
        encoding="utf-8",
    )

    constants_dict: dict[str, Any] = {
        "S0_dispro": "50 /year",
        "dispro_hs_alpha": 1.0 / 0.993,
        "dispro_so4_alpha": 1.0 / 1.021,
    }
    if extra_constants:
        constants_dict.update(extra_constants)

    constants_py = tmp_path / "kinetic_constants.py"
    constants_py.write_text(f"kinetic_constants = {constants_dict!r}\n", encoding="utf-8")

    rxn_dict: dict[str, Any] = {
        "reaction_name": "elemental_sulfur_disproportionation",
        "reaction": "4 S0 + 4 H2O -> 3 H2S_tot + SO4 + 2 H+",
        "k_value_name": "S0_dispro",
    }
    if iso_frac_cfg is not None:
        rxn_dict["isotope_fractionation"] = iso_frac_cfg

    reactions_py = tmp_path / "reactions.py"
    reactions_py.write_text(
        f"limiters = {{}}\nreactions = [{rxn_dict!r}]\n",
        encoding="utf-8",
    )
    equations_py = tmp_path / "equations.py"
    return species_py, constants_py, reactions_py, equations_py


def _load_equations_module(equations_py: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, equations_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _eval_dispro(
    eq_mod: Any,
    *,
    isotopes: bool,
    extra_mp: dict[str, Any] | None = None,
) -> tuple[data_container, dict[str, np.ndarray]]:
    s0_tot = np.array([10.0, 5.0, 1.0])
    so4_tot = np.array([28.0, 20.0, 10.0])
    h2s_tot = np.array([0.1, 0.5, 1.0])
    c = data_container(
        {
            "S0": s0_tot,
            "S0_S32": s0_tot / (1.0 + VCDT),
            "SO4": so4_tot,
            "SO4_S32": so4_tot / (1.0 + VCDT),
            "H2S_tot": h2s_tot,
            "H2S_tot_S32": h2s_tot / (1.0 + VCDT),
        }
    )
    k = data_container({"S0_dispro": 1.0e-4})
    lim: dict[str, np.ndarray] = {}
    mp_vals: dict[str, Any] = {
        "phi": np.array([0.8, 0.75, 0.7]),
        "isotopes": isotopes,
        "dispro_hs_alpha": 1.0 / 0.993,
        "dispro_so4_alpha": 1.0 / 1.021,
    }
    if extra_mp:
        mp_vals.update(extra_mp)
    mp = data_container(mp_vals)

    sp_list = ["S0", "S0_S32", "SO4", "SO4_S32", "H2S_tot", "H2S_tot_S32"]
    lhs = {s: np.zeros(3) for s in sp_list}
    rhs = {s: np.zeros(3) for s in sp_list}
    rates = {s: np.zeros(3) for s in sp_list}
    cross: dict[str, list[Any]] = {s: [] for s in sp_list}

    eq_mod.rxn_elemental_sulfur_disproportionation(c, k, lim, lhs, rhs, rates, cross, mp)
    return c, rates


def _assert_dispro_mass_and_isotope_balance(c: data_container, rates: dict[str, np.ndarray]) -> None:
    rate_s0 = -rates["S0"]
    rate_h2s = rates["H2S_tot"]
    rate_so4 = rates["SO4"]
    assert np.all(rate_s0 > 0.0)
    np.testing.assert_allclose(rate_s0, rate_h2s + rate_so4, rtol=1e-12)
    np.testing.assert_allclose(rate_h2s / rate_s0, 0.75, rtol=1e-12)
    np.testing.assert_allclose(rate_so4 / rate_s0, 0.25, rtol=1e-12)

    rate_s0_32 = -rates["S0_S32"]
    rate_h2s_32 = rates["H2S_tot_S32"]
    rate_so4_32 = rates["SO4_S32"]
    assert np.all(rate_s0_32 > 0.0)
    np.testing.assert_allclose(rate_s0_32, rate_h2s_32 + rate_so4_32, rtol=1e-12)
    # S0 consumption itself must be unfractionated
    np.testing.assert_allclose(rate_s0_32, rate_s0 * (c.S0_S32 / c.S0), rtol=1e-12)

    rate_s0_34 = rate_s0 - rate_s0_32
    rate_h2s_34 = rate_h2s - rate_h2s_32
    rate_so4_34 = rate_so4 - rate_so4_32
    np.testing.assert_allclose(rate_s0_34, rate_h2s_34 + rate_so4_34, rtol=1e-12)

    r_s0 = (c.S0 - c.S0_S32) / c.S0_S32
    r_h2s = rate_h2s_34 / rate_h2s_32
    r_so4 = rate_so4_34 / rate_so4_32
    delta_h2s = 1000.0 * (r_h2s / r_s0 - 1.0)
    delta_so4 = 1000.0 * (r_so4 / r_s0 - 1.0)

    np.testing.assert_allclose(delta_h2s, -7.0, atol=0.05)
    np.testing.assert_allclose(delta_so4, 21.025, atol=0.05)
    np.testing.assert_allclose(0.75 * delta_h2s + 0.25 * delta_so4, 0.0, atol=0.02)


def test_disproportionation_without_isotopes(tmp_path: Path) -> None:
    """Disproportionation without isotopes conserves S with an exact 3:1 H2S:SO4 split."""
    species_py, constants_py, reactions_py, equations_py = _write_dispro_case(tmp_path)
    generate_equations(
        reactions_path=reactions_py,
        equations_path=equations_py,
        kinetic_constants_path=constants_py,
        limiters_path=None,
        species_path=species_py,
        verbose=False,
    )
    eq_mod = _load_equations_module(equations_py, "eq_dispro_no_iso")
    _c, rates = _eval_dispro(eq_mod, isotopes=False)

    rate_s0 = -rates["S0"]
    assert np.all(rate_s0 > 0.0)
    np.testing.assert_allclose(rate_s0, rates["H2S_tot"] + rates["SO4"], rtol=1e-12)
    np.testing.assert_allclose(rates["H2S_tot"] / rate_s0, 0.75, rtol=1e-12)
    np.testing.assert_allclose(rates["SO4"] / rate_s0, 0.25, rtol=1e-12)
    np.testing.assert_allclose(rates["S0_S32"], 0.0, atol=1e-30)
    np.testing.assert_allclose(rates["H2S_tot_S32"], 0.0, atol=1e-30)
    np.testing.assert_allclose(rates["SO4_S32"], 0.0, atol=1e-30)


def test_disproportionation_isotopes_h2s_alpha(tmp_path: Path) -> None:
    """Specifying alpha only for H2S_tot derives SO4 by exact mass conservation."""
    species_py, constants_py, reactions_py, equations_py = _write_dispro_case(
        tmp_path,
        iso_frac_cfg={"S0_S32 to H2S_tot_S32": ["dispro_hs_alpha"]},
    )
    generate_equations(
        reactions_path=reactions_py,
        equations_path=equations_py,
        kinetic_constants_path=constants_py,
        limiters_path=None,
        species_path=species_py,
        verbose=False,
    )
    eq_mod = _load_equations_module(equations_py, "eq_dispro_h2s_iso")
    c, rates = _eval_dispro(eq_mod, isotopes=True)
    _assert_dispro_mass_and_isotope_balance(c, rates)


def test_disproportionation_isotopes_so4_alpha(tmp_path: Path) -> None:
    """Specifying alpha only for SO4 derives H2S_tot symmetrically by exact conservation."""
    species_py, constants_py, reactions_py, equations_py = _write_dispro_case(
        tmp_path,
        iso_frac_cfg={"S0_S32 to SO4_S32": ["dispro_so4_alpha"]},
    )
    generate_equations(
        reactions_path=reactions_py,
        equations_path=equations_py,
        kinetic_constants_path=constants_py,
        limiters_path=None,
        species_path=species_py,
        verbose=False,
    )
    eq_mod = _load_equations_module(equations_py, "eq_dispro_so4_iso")
    c, rates = _eval_dispro(eq_mod, isotopes=True)
    _assert_dispro_mass_and_isotope_balance(c, rates)


def test_disproportionation_both_alphas_consistent(tmp_path: Path) -> None:
    """Consistent alphas on both branches pass validation and conserve isotopes."""
    species_py, constants_py, reactions_py, equations_py = _write_dispro_case(
        tmp_path,
        iso_frac_cfg={
            "S0_S32 to H2S_tot_S32": ["dispro_hs_alpha"],
            "S0_S32 to SO4_S32": ["dispro_so4_alpha"],
        },
    )
    generate_equations(
        reactions_path=reactions_py,
        equations_path=equations_py,
        kinetic_constants_path=constants_py,
        limiters_path=None,
        species_path=species_py,
        verbose=False,
    )
    eq_mod = _load_equations_module(equations_py, "eq_dispro_both_iso")
    c, rates = _eval_dispro(eq_mod, isotopes=True)
    _assert_dispro_mass_and_isotope_balance(c, rates)


def test_disproportionation_both_alphas_imbalanced_validation_error(tmp_path: Path) -> None:
    """Inconsistent alphas on both branches fail validation with a mass-balance error."""
    species_py, constants_py, reactions_py, equations_py = _write_dispro_case(
        tmp_path,
        iso_frac_cfg={
            "S0_S32 to H2S_tot_S32": ["dispro_hs_alpha"],
            "S0_S32 to SO4_S32": ["dispro_so4_alpha"],
        },
        extra_constants={
            "dispro_hs_alpha": 1.007,
            "dispro_so4_alpha": 1.007,
        },
    )
    with pytest.raises(ValidationError) as exc_info:
        generate_equations(
            reactions_path=reactions_py,
            equations_path=equations_py,
            kinetic_constants_path=constants_py,
            limiters_path=None,
            species_path=species_py,
            verbose=False,
        )
    full_msg = f"{exc_info.value} {getattr(exc_info.value, 'details', '')}"
    assert "mass imbalance" in full_msg.lower()
    assert "mUr" in full_msg


def test_disproportionation_both_alphas_imbalanced_runtime_error() -> None:
    """Runtime override with imbalanced branch alphas raises ValueError."""
    s0 = np.array([10.0])
    s0_32 = s0 / (1.0 + VCDT)
    with pytest.raises(ValueError, match="mass imbalance"):
        calculate_disproportionation_branch_coeffs(
            coeff_base=np.array([1.0e-4]),
            c_total=s0,
            c_iso=s0_32,
            branch_shares={"H2S_tot_S32": 0.75, "SO4_S32": 0.25},
            branch_alphas={"H2S_tot_S32": 1.007, "SO4_S32": 0.990},
            reaction_name="elemental_sulfur_disproportionation",
        )


def test_isotope_fractionation_unknown_species_typo_caught(tmp_path: Path) -> None:
    """A typo like SO_S32 (letter O) instead of S0_S32 fails validation."""
    species_py, constants_py, reactions_py, _equations_py = _write_dispro_case(
        tmp_path,
        iso_frac_cfg={"SO_S32 to H2S_tot_S32": ["dispro_hs_alpha"]},
    )
    validator = ReactionSystemValidator(
        species_path=species_py,
        constants_path=constants_py,
        reactions_path=reactions_py,
    )
    rxn = {
        "reaction_name": "elemental_sulfur_disproportionation",
        "reaction": "4 S0 + 4 H2O -> 3 H2S_tot + SO4 + 2 H+",
        "k_value_name": "S0_dispro",
        "isotope_fractionation": {"SO_S32 to H2S_tot_S32": ["dispro_hs_alpha"]},
    }
    errors = validator.validate_reaction(rxn)
    assert any("SO_S32" in e for e in errors)
