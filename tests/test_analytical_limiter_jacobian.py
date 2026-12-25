"""Tests for analytical Monod limiter/inhibitor Jacobian derivatives, warnings, and fallback."""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from mantis import DiageneticModel
from mantis.diff_lib import VariableArray, data_container
from mantis.generate_equation_system import (
    EquationSystemGenerator,
    ReactionSystemValidator,
    load_reactions_from_file,
    parse_monod_limiter,
)


def _generate_and_load_module(
    tmp_path: Path,
    name: str,
    species_src: str,
    constants_src: str,
    reactions_src: str,
) -> Any:
    sub = tmp_path / name
    sub.mkdir(parents=True, exist_ok=True)
    sp_path = sub / "species.py"
    kc_path = sub / "kinetic_constants.py"
    rx_path = sub / "reactions.py"
    sp_path.write_text(species_src, encoding="utf-8")
    kc_path.write_text(constants_src, encoding="utf-8")
    rx_path.write_text(reactions_src, encoding="utf-8")
    validator = ReactionSystemValidator(
        species_path=sp_path,
        constants_path=kc_path,
        reactions_path=rx_path,
    )
    reactions = load_reactions_from_file(rx_path)
    errors = validator.validate_reactions(reactions)
    assert not errors, errors
    gen = EquationSystemGenerator(reactions=reactions, validator=validator)
    eq_path = sub / f"{name}_equations.py"
    eq_path.write_text(gen.generate_code(), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, eq_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _compute_fd_jacobian(
    mod: Any,
    c: data_container,
    mp: data_container,
    k: data_container,
    species_names: list[str],
    eps_rel: float = 1e-7,
) -> np.ndarray:
    N = len(c[species_names[0]])
    S = len(species_names)
    J_num = np.zeros((N, S, S), dtype=np.float64)

    def _eval_rates() -> np.ndarray:
        _, rates = mod.diagenetic_reactions(mp, c, k)
        return np.column_stack([np.asarray(rates[s], dtype=np.float64) for s in species_names])

    for m_idx, sp in enumerate(species_names):
        orig = np.asarray(c[sp].value, dtype=np.float64).copy()
        eps = 1e-6 * np.maximum(np.abs(orig), 1e-2)
        c[sp].value[:] = orig + eps
        Rp = _eval_rates()
        c[sp].value[:] = orig - eps
        Rm = _eval_rates()
        c[sp].value[:] = orig
        J_num[:, :, m_idx] = (Rp - Rm) / (2.0 * eps[:, None])
    _eval_rates()
    return J_num


def test_parse_monod_limiter_variants():
    """Verify parse_monod_limiter accepts standard Monod forms and rejects non-Monod expressions."""
    assert parse_monod_limiter("1.0 / (c.O2 + K_O2)") == {
        "species": "O2",
        "has_max_zero": False,
        "k_expr": "K_O2",
        "var_expr": "c.O2",
    }
    assert parse_monod_limiter("1 / (K_SO4 + c.SO4)") == {
        "species": "SO4",
        "has_max_zero": False,
        "k_expr": "K_SO4",
        "var_expr": "c.SO4",
    }
    assert parse_monod_limiter("1.0 / (np.maximum(c.Fe3, 0.0) + K_Fe3_diss_red)") == {
        "species": "Fe3",
        "has_max_zero": True,
        "k_expr": "K_Fe3_diss_red",
        "var_expr": "np.maximum(c.Fe3, 0.0)",
    }
    assert parse_monod_limiter("1.0 / (np.maximum(0.0, c.Fe3) + K_Fe3)") == {
        "species": "Fe3",
        "has_max_zero": True,
        "k_expr": "K_Fe3",
        "var_expr": "np.maximum(0.0, c.Fe3)",
    }
    assert parse_monod_limiter("1.0 / (c.O2**2 + K_O2)") is None
    assert parse_monod_limiter("np.exp(-c.O2 / K_O2)") is None
    assert parse_monod_limiter("1.0 / (c.O2 + c.SO4 + K_O2)") is None
    assert parse_monod_limiter("c.O2 / (c.O2 + K_O2)") is None


def test_analytical_jacobian_matches_fd_with_limiters_inhibitors_and_isotopes(tmp_path: Path):
    """Verify analytical Jacobian matches central FD across Monod limiters, inhibitors, and isotopes."""
    species_src = """
isotope_standards = {
    "d34S": {"element": "S", "standard": "VCDT", "ratio": 0.044162589, "unit": "mUr"},
}
species = {
    "POC": {"phase": "solid", "include": True, "formula": "CH2O", "bc_top": {"Robin": 0.0}},
    "O2": {"phase": "liquid", "include": True, "formula": "O2", "bc_top": {"Dirichlet": 0.25}},
    "Fe3": {"phase": "solid", "include": True, "formula": "FeOOH", "bc_top": {"Robin": 0.0}},
    "Fe2": {"phase": "liquid", "include": True, "formula": "Fe^2+", "bc_top": {"Dirichlet": 0.0}},
    "SO4": {
        "phase": "liquid",
        "include": True,
        "formula": "SO4^2-",
        "bc_top": {"Dirichlet": 28.0, "d34S": 21.0},
        "isotopes": {"SO4_S32": "S"},
    },
    "H2S_tot": {
        "phase": "liquid",
        "include": True,
        "formula": "H2S",
        "bc_top": {"Dirichlet": 0.0},
        "isotopes": {"H2S_tot_S32": "S"},
    },
}
"""
    constants_src = """
kinetic_constants = {
    "k_poc": "1.0 1/year",
    "k_hsox": "1e6 cm^3/(umol*year)",
    "K_O2": "1e-3 mol/m^3",
    "K_O2_H2S": "1e-3 mol/m^3",
    "K_Fe3": "1.0 mol/m^3",
    "K_SO4": "0.9 mol/m^3",
}
"""
    reactions_src = """
limiters = {
    "O2": "1.0 / (c.O2 + K_O2)",
    "O2_H2S": "1.0 / (c.O2 + K_O2_H2S)",
    "Fe3_max": "1.0 / (np.maximum(c.Fe3, 0.0) + K_Fe3)",
    "SO4": "1.0 / (c.SO4 + K_SO4)",
}
reactions = [
    {
        "reaction_name": "aerobic_respiration",
        "reaction": "POC + O2 -> CO2 + H2O",
        "k_value_name": "k_poc",
        "limiters": ["O2"],
    },
    {
        "reaction_name": "hs_oxidation",
        "reaction": "H2S_tot + 2 O2 -> SO4^2- + 2 H+",
        "k_value_name": "k_hsox",
        "limiters": ["O2_H2S"],
    },
    {
        "reaction_name": "iron_reduction",
        "reaction": "POC + 4 Fe3 + 8 H+ -> 4 Fe2 + CO2 + 7 H2O",
        "k_value_name": "k_poc",
        "limiters": ["Fe3_max"],
        "inhibitors": ["O2"],
    },
    {
        "reaction_name": "sulfate_reduction",
        "reaction": "2 POC + SO4^2- + 2 H+ -> 2 CO2 + H2S_tot + 2 H2O",
        "k_value_name": "k_poc",
        "limiters": ["SO4"],
        "inhibitors": ["O2", "Fe3_max"],
    },
]
"""
    mod = _generate_and_load_module(tmp_path, "eq_lim_jac_test", species_src, constants_src, reactions_src)

    species_names = ["POC", "O2", "Fe3", "Fe2", "SO4", "H2S_tot", "SO4_S32", "H2S_tot_S32"]
    N = 4
    c = data_container()
    vals = {
        "POC": np.array([10.0, 5.0, 2.0, 1.0]),
        "O2": np.array([0.25, 0.002, 1e-4, 0.0]),
        "Fe3": np.array([3.0, 0.5, 1e-3, -0.2]),  # covers both > 0 and < 0 branches of np.maximum
        "Fe2": np.array([0.1, 0.2, 0.3, 0.4]),
        "SO4": np.array([28.0, 10.0, 0.8, 0.05]),
        "H2S_tot": np.array([0.05, 0.5, 2.0, 5.0]),
        "SO4_S32": np.array([26.8, 9.5, 0.76, 0.048]),
        "H2S_tot_S32": np.array([0.048, 0.48, 1.92, 4.8]),
    }
    for sp in species_names:
        c[sp] = VariableArray(vals[sp].copy())

    k_dict = {"k_poc": 1e-7, "k_hsox": 1e-1}
    mp = data_container()
    mp.update(
        {
            "phi": np.full(N, 0.8),
            "species_list": species_names,
            "isotopes": True,
            "k": k_dict,
            "K_O2": 1e-3,
            "K_O2_H2S": 1e-3,
            "K_Fe3": 1.0,
            "K_SO4": 0.9,
            "POC_O2_ratio": 1.3,
        }
    )
    k = data_container()
    k.update(k_dict)

    J_ana = mod.compute_chemical_jacobian(c, mp, k, species_names)
    J_num = _compute_fd_jacobian(mod, c, mp, k, species_names)

    np.testing.assert_allclose(J_ana, J_num, rtol=1e-5, atol=1e-9)


def test_analytical_jacobian_reversible_equilibrium_with_limiter(tmp_path: Path):
    """Verify analytical Jacobian matches FD for reversible equilibrium with limiter and inhibitor."""
    species_src = """
species = {
    "H2S_tot": {"phase": "liquid", "include": True, "formula": "H2S", "bc_top": {"Dirichlet": 0.0}},
    "SO": {"phase": "solid", "include": True, "formula": "S", "bc_top": {"Dirichlet": 0.0}},
    "S_n": {"phase": "liquid", "include": True, "formula": "S2^2-", "bc_top": {"Dirichlet": 0.0}},
    "O2": {"phase": "liquid", "include": True, "formula": "O2", "bc_top": {"Dirichlet": 0.0}},
}
"""
    constants_src = """
kinetic_constants = {
    "k_eq": "100 1/year",
    "pK_eq": 9.0,
    "K_SO_poly": "1e-3 mol/m^3",
    "K_O2": "1e-3 mol/m^3",
    "K_SO_lim": "0.5 mol/m^3",
}
"""
    reactions_src = """
limiters = {
    "O2": "1.0 / (c.O2 + K_O2)",
    "SO_lim": "1.0 / (c.SO + K_SO_lim)",
}
reactions = [
    {
        "reaction_name": "poly_eq",
        "type": "reversible_equilibrium",
        "reaction": "H2S_tot + SO <-> S_n + 2 H+",
        "k_value_name": {"rate": "k_eq", "pK_eq": "pK_eq"},
        "solid_activity": "unit",
        "solid_half_sat": "K_SO_poly",
        "limiters": ["SO_lim"],
        "inhibitors": ["O2"],
    }
]
"""
    mod = _generate_and_load_module(tmp_path, "eq_rev_lim_jac_test", species_src, constants_src, reactions_src)

    species_names = ["H2S_tot", "SO", "S_n", "O2"]
    N = 3
    c = data_container()
    c["H2S_tot"] = VariableArray(np.array([0.5, 2.0, 5.0]))
    c["SO"] = VariableArray(np.array([0.1, 1.0, 3.0]))
    c["S_n"] = VariableArray(np.array([0.01, 0.05, 0.2]))
    c["O2"] = VariableArray(np.array([0.0, 1e-3, 0.02]))
    k_dict = {"k_eq": 1e-4, "pK_eq": 9.0, "K_SO_poly": 1e-3}
    mp = data_container()
    mp.update(
        {
            "phi": np.full(N, 0.8),
            "species_list": species_names,
            "isotopes": False,
            "pH": 7.5,
            "k": k_dict,
            "K_O2": 1e-3,
            "K_SO_lim": 0.5,
        }
    )
    k = data_container()
    k.update(k_dict)

    J_ana = mod.compute_chemical_jacobian(c, mp, k, species_names)
    J_num = _compute_fd_jacobian(mod, c, mp, k, species_names)

    np.testing.assert_allclose(J_ana, J_num, rtol=1e-5, atol=1e-10)


def test_second_order_reactant_limiter_warning():
    """Verify bimolecular or explicit 2nd-order reactions warn on reactant-based limiters."""
    m = object.__new__(DiageneticModel)
    m.p_dict = {}
    m.mp = SimpleNamespace(
        species_defs={
            "O2": {"include": True, "phase": "liquid", "formula": "O2"},
            "H2S_tot": {"include": True, "phase": "liquid", "formula": "H2S"},
            "SO4": {"include": True, "phase": "liquid", "formula": "SO4^2-"},
            "POC_fast": {"include": True, "phase": "solid", "formula": "CH2O"},
        },
        speciation={
            "sulfide": {
                "type": "acid_base",
                "primary": "H2S_tot",
                "species": {"HS": {"phase": "liquid", "formula": "HS-", "fraction": "1.0"}},
            }
        },
        limiters={
            "O2": "1.0 / (c.O2 + K_O2)",
            "O2_H2S": "1.0 / (c.O2 + K_O2_H2S)",
        },
        is_carbonate=False,
    )
    m._raw_reactions = [
        {
            "reaction_name": "aerobic_respiration_fast",
            "reaction": "POC_fast + O2 -> CO2 + H2O",
            "k_value_name": "POC_fast",
            "limiters": ["O2"],
        },
        {
            "reaction_name": "hs_oxidation",
            "reaction": "HS- + 2 O2 -> SO4^2- + H+",
            "k_value_name": "H2S_tot_O2",
            "limiters": ["O2_H2S"],
        },
        {
            "reaction_name": "explicit_order2_rxn",
            "reaction": "POC_fast + O2 -> CO2 + H2O",
            "k_value_name": "POC_fast",
            "reaction_order": 2,
            "limiters": ["O2"],
        },
    ]
    raw_rc_dict = {
        "POC_fast": "10 1/year",
        "H2S_tot_O2": "1e7 cm^3/(umol*year)",
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m._check_second_order_reactant_limiters(raw_rc_dict)

    msgs = [str(w.message) for w in caught]
    assert len(msgs) == 2
    assert any("hs_oxidation" in msg and "O2_H2S" in msg for msg in msgs)
    assert any("explicit_order2_rxn" in msg and "O2" in msg for msg in msgs)
    assert not any("aerobic_respiration_fast" in msg for msg in msgs)


def test_runtime_jacobian_mismatch_auto_fallback(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """Verify stalled solver detects a mismatched Jacobian and falls back to finite differences."""
    (tmp_path / "species.py").write_text(
        """
species = {
    "A": {
        "phase": "liquid",
        "include": True,
        "formula": "O2",
        "diffusion": {"type": "boudreau_o2"},
        "bc_top": {"Dirichlet": 1.0},
    },
    "B": {
        "phase": "liquid",
        "include": True,
        "formula": "H2S",
        "diffusion": {"m0": 5.0, "m1": 0.2},
        "bc_top": {"Dirichlet": 0.0},
        "bc_bottom": {"Dirichlet": 1.0},
    },
    "C": {
        "phase": "liquid",
        "include": True,
        "formula": "SO4^2-",
        "diffusion": {"m0": 4.88, "m1": 0.232},
        "bc_top": {"Dirichlet": 0.0},
    },
}
""",
        encoding="utf-8",
    )
    (tmp_path / "reactions.py").write_text(
        """
limiters = {"A_lim": "1.0 / (c.A + K_A)"}
reactions = [
    {
        "reaction_name": "A_plus_B",
        "reaction": "B + 2 A -> C + 2 H+",
        "k_value_name": "k_ab",
        "limiters": ["A_lim"],
    }
]
""",
        encoding="utf-8",
    )
    (tmp_path / "kinetic_constants.py").write_text(
        """
kinetic_constants = {
    "k_ab": "1e3 m^3/(mol*year)",
    "K_A": "1e-2 mol/m^3",
}
""",
        encoding="utf-8",
    )

    def broken_jac(c: Any, mp: Any, k: Any, species_names: list[str]) -> np.ndarray:
        N = len(c[species_names[0]])
        S = len(species_names)
        # Deliberately wrong sign and huge magnitude to force Newton stall and trigger self-check
        J = np.zeros((N, S, S), dtype=np.float64)
        J[:, 0, 0] = 1e-2
        J[:, 1, 1] = 1e-2
        return J

    model = DiageneticModel(
        species=str(tmp_path / "species.py"),
        reactions=str(tmp_path / "reactions.py"),
        constants=str(tmp_path / "kinetic_constants.py"),
        experiment="test_fb",
    )
    model.configure(
        grid_setup=[[0.0, 0.05, 0.002, 0.005]],
        t_end="10 day",
        dt_max="2 day",
        temp=[10.0, 10.0],
        salinity=35.0,
        pressure=1.013,
        w="0.1 cm/yr",
        phi=0.8,
        isotopes=False,
        grid_diagnostics=False,
        jacobian_fn=broken_jac,
    )
    # Mark Jacobian as auto-selected (not explicitly forced by user)
    model._user_configured_keys.discard("use_numerical_jacobian")

    with pytest.warns(UserWarning, match="Second-order reaction 'A_plus_B'"):
        result = model.run()
    out = capsys.readouterr().out
    assert "Analytical chemical Jacobian mismatch detected" in out
    assert "Automatically switching to finite-difference chemical Jacobian" in out
    assert result is not None


def test_analytical_jacobian_reversible_equilibrium_low_solid_and_isotopes(tmp_path: Path):
    """Verify unit-activity reversible equilibrium Jacobian matches FD at low and zero solid concentration."""
    species_src = """
isotope_standards = {
    "d34S": {"element": "S", "standard": "VCDT", "ratio": 0.044162589, "unit": "mUr"},
}
species = {
    "H2S_tot": {
        "phase": "liquid",
        "include": True,
        "formula": "H2S",
        "bc_top": {"Dirichlet": 0.0},
        "isotopes": {"H2S_tot_S32": "S"},
    },
    "SO": {
        "phase": "solid",
        "include": True,
        "formula": "S",
        "bc_top": {"Dirichlet": 0.0},
        "isotopes": {"SO_S32": "S"},
    },
    "S_n": {
        "phase": "liquid",
        "include": True,
        "formula": "S2^2-",
        "bc_top": {"Dirichlet": 0.0},
        "isotopes": {"S_n_S32": "S"},
    },
}
"""
    constants_src = """
kinetic_constants = {
    "Sn_k_eq": "1000 1/year",
    "Sn_pK_eq": 9.0,
    "K_SO_poly": "1e-6 mol/m^3",
}
"""
    reactions_src = """
reactions = [
    {
        "reaction_name": "polysulfide_formation",
        "type": "reversible_equilibrium",
        "reaction": "H2S_tot + SO <-> S_n + 2 H+",
        "k_value_name": {"rate": "Sn_k_eq", "pK_eq": "Sn_pK_eq"},
        "solid_activity": "unit",
        "solid_half_sat": "K_SO_poly",
    }
]
"""
    mod = _generate_and_load_module(
        tmp_path, "eq_rev_low_so_iso_test", species_src, constants_src, reactions_src
    )

    species_names = ["H2S_tot", "SO", "S_n", "H2S_tot_S32", "SO_S32", "S_n_S32"]
    N = 3
    so_vals = np.array([1e-3, 1e-13, 0.0])
    h2s_vals = np.array([10.0, 10.0, 10.0])
    sn_vals = np.array([0.01, 1e-6, 0.0])
    f_iso = 1.0 / (1.0 + 0.044162589)

    c = data_container()
    c["H2S_tot"] = VariableArray(h2s_vals.copy())
    c["SO"] = VariableArray(so_vals.copy())
    c["S_n"] = VariableArray(sn_vals.copy())
    c["H2S_tot_S32"] = VariableArray(h2s_vals * f_iso)
    c["SO_S32"] = VariableArray(so_vals * f_iso)
    c["S_n_S32"] = VariableArray(sn_vals * 2.0 * f_iso)

    k_eq = 1000.0 / (365.25 * 24.0 * 3600.0)
    k_dict = {"Sn_k_eq": k_eq, "Sn_pK_eq": 9.0, "K_SO_poly": 1e-6}
    mp = data_container()
    mp.update(
        {
            "phi": np.full(N, 0.8),
            "species_list": species_names,
            "isotopes": True,
            "pH": 7.5,
            "k": k_dict,
        }
    )
    k = data_container()
    k.update(k_dict)

    J_ana = mod.compute_chemical_jacobian(c, mp, k, species_names)

    # Forward finite difference matching solver perturbation scale
    J_fd = np.zeros_like(J_ana)

    def _eval_rates() -> np.ndarray:
        _, rates = mod.diagenetic_reactions(mp, c, k)
        return np.column_stack([np.asarray(rates[s], dtype=np.float64) for s in species_names])

    R0 = _eval_rates()
    for m_idx, sp in enumerate(species_names):
        orig = np.asarray(c[sp].value, dtype=np.float64).copy()
        eps = 1e-7 * np.maximum(np.abs(orig), 1e-6)
        c[sp].value[:] = orig + eps
        Rp = _eval_rates()
        c[sp].value[:] = orig
        J_fd[:, :, m_idx] = (Rp - R0) / eps[:, None]
    _eval_rates()

    # Check exact parity at SO = 1e-3 (forward FD) and SO = 1e-13 (central FD scaled to SO)
    np.testing.assert_allclose(J_ana[0], J_fd[0], rtol=1e-3, atol=1e-9)
    # Central finite difference at SO = 1e-13 (eps scaled to local concentration)
    J_fd_low = np.zeros_like(J_ana)
    for m_idx, sp in enumerate(species_names):
        orig = np.asarray(c[sp].value, dtype=np.float64).copy()
        eps = np.where(np.abs(orig) > 0.0, 1e-6 * np.abs(orig), 1e-12)
        c[sp].value[:] = orig + eps
        Rp = _eval_rates()
        c[sp].value[:] = orig - eps
        Rm = _eval_rates()
        c[sp].value[:] = orig
        J_fd_low[:, :, m_idx] = (Rp - Rm) / (2.0 * eps[:, None])
    _eval_rates()
    np.testing.assert_allclose(J_ana[1], J_fd_low[1], rtol=5e-3, atol=1e-9)
    idx = {s: i for i, s in enumerate(species_names)}
    assert J_ana[1, idx["S_n_S32"], idx["SO"]] > 0.0
    assert J_ana[1, idx["SO_S32"], idx["SO"]] > 0.0
    # At SO = 0.0, dR_S_n/dC_SO and dR_SO/dC_SO equal +/- phi * kf * HS / K_SO_poly
    h_mol_m3 = 10.0 ** (-7.5) * 1000.0
    k_eff = (10.0 ** (-9.0) * (1000.0 ** 2)) / (h_mol_m3 ** 2)
    kf = k_eq * (k_eff / (1.0 + k_eff))
    expected_so_s32_dso = 0.8 * kf * h2s_vals[1] * so_vals[1] / ((so_vals[1] + 1e-6) ** 2) * f_iso
    np.testing.assert_allclose(J_ana[1, idx["SO_S32"], idx["SO"]], expected_so_s32_dso, rtol=1e-6)
    expected_dso = 0.8 * kf * h2s_vals[2] / 1e-6
    np.testing.assert_allclose(J_ana[2, idx["S_n"], idx["SO"]], expected_dso, rtol=1e-12)
    np.testing.assert_allclose(J_ana[2, idx["SO"], idx["SO"]], -expected_dso, rtol=1e-12)
