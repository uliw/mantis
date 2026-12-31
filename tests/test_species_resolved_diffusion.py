"""Unit and integration tests for species-resolved diffusive flux and multi-acid alkalinity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import solve as dense_solve
from scipy.optimize import root

from mantis import DiageneticModel
from mantis.diff_lib import (
    build_species_resolved_flux_spec,
    compute_carbonate_speciation,
    data_container,
    diff_coeff,
    get_flux,
)
from mantis.monolithic_solver import (
    MonolithicNewtonSystem,
    _phase_boundary_weights,
    _phase_face_weights,
)
from mantis.seawater_carbonate import (
    calc_borate_constant,
    calc_carbonate_constants,
    calc_seawater_density,
    calc_total_boron,
)
from mantis.solvers_numba import pack_block_tridiagonal_dgbsv_full, solve_dgbsv_banded


def _write_model(
    target_dir: Path,
    species_code: str,
    reactions_code: str = "reactions = []\n",
    constants_code: str = "constants = {}\n",
) -> None:
    """Write minimal model files to ``target_dir``."""
    (target_dir / "species.py").write_text(species_code, encoding="utf-8")
    (target_dir / "reactions.py").write_text(reactions_code, encoding="utf-8")
    (target_dir / "kinetic_constants.py").write_text(constants_code, encoding="utf-8")


def _boudreau_sed_d(m0: float, m1: float, temp_c: float, phi: float) -> float:
    """Return tortuosity-corrected porewater molecular diffusivity in m^2/s."""
    theta2 = 1.0 - np.log(phi**2)
    return ((m0 + m1 * temp_c) * 1e-10) / theta2


def _solve_explicit_subspecies_reference(
    z: np.ndarray,
    dx: np.ndarray,
    phi: float,
    w_pw: float,
    temp_c: float,
    salinity: float,
    pressure_bar: float,
    k1: float | np.ndarray,
    k2: float | np.ndarray,
    ka_h2s: float,
    k_b: float,
    top_bc: dict[str, float],
    bot_bc: dict[str, float],
    u_init: np.ndarray | None = None,
    dt: float | None = None,
    n_steps: int = 1,
    kw: float | np.ndarray = 0.0,
    rho_sw: float = 1025.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve 1D Patankar FVM explicitly from individual sub-species diffusive+advective fluxes."""
    N = len(z)
    k1_arr = np.asarray(k1, dtype=np.float64)
    k2_arr = np.asarray(k2, dtype=np.float64)
    kw_arr = np.asarray(kw, dtype=np.float64)
    k1_top = float(k1_arr.flat[0])
    k2_top = float(k2_arr.flat[0])
    kw_top = float(kw_arr.flat[0])
    k1_bot = float(k1_arr.flat[-1])
    k2_bot = float(k2_arr.flat[-1])
    kw_bot = float(kw_arr.flat[-1])

    # Boudreau (1997) Tables 4.5 & 4.6 (viscosity + tortuosity corrected)
    d_sub = {
        "CO2": float(diff_coeff(temp_c, 9.39, 0.388, phi, salinity, pressure_bar)),
        "HCO3": float(diff_coeff(temp_c, 5.06, 0.275, phi, salinity, pressure_bar)),
        "CO3": float(diff_coeff(temp_c, 4.33, 0.199, phi, salinity, pressure_bar)),
        "H2S": float(diff_coeff(temp_c, 8.74, 0.417, phi, salinity, pressure_bar)),
        "HS": float(diff_coeff(temp_c, 10.4, 0.273, phi, salinity, pressure_bar)),
        "BOH3": float(diff_coeff(temp_c, 5.60, 0.228, phi, salinity, pressure_bar)),
        "BOH4": float(diff_coeff(temp_c, 5.04, 0.205, phi, salinity, pressure_bar)),
        "Hplus": float(diff_coeff(temp_c, 54.4, 1.555, phi, salinity, pressure_bar)),
        "OH": float(diff_coeff(temp_c, 25.9, 1.094, phi, salinity, pressure_bar)),
    }

    def _speciate(
        dic: np.ndarray,
        ta: np.ndarray,
        h2s_tot: np.ndarray,
        tboh4: np.ndarray,
        k1_loc: float | np.ndarray,
        k2_loc: float | np.ndarray,
        kw_loc: float | np.ndarray,
    ) -> dict[str, np.ndarray]:
        h = np.full_like(dic, 1e-8, dtype=np.float64)
        for _ in range(30):
            denom_c = h**2 + k1_loc * h + k1_loc * k2_loc
            ta_c = dic * (k1_loc * h + 2.0 * k1_loc * k2_loc) / denom_c
            dta_c = dic * (
                (k1_loc * h * denom_c) - (k1_loc * h + 2.0 * k1_loc * k2_loc) * (2.0 * h + k1_loc) * h
            ) / (denom_c**2)
            hs = h2s_tot * ka_h2s / (h + ka_h2s)
            dhs = -(h2s_tot * ka_h2s * h) / ((h + ka_h2s) ** 2)
            boh4 = tboh4 * k_b / (h + k_b)
            dboh4 = -(tboh4 * k_b * h) / ((h + k_b) ** 2)
            ta_w = rho_sw * (kw_loc / h - h) if np.any(kw_loc > 0.0) else 0.0
            dta_w = -rho_sw * (kw_loc / h + h) if np.any(kw_loc > 0.0) else 0.0
            f = ta_c + hs + boh4 + ta_w - ta
            df = dta_c + dhs + dboh4 + dta_w
            step = -f / np.minimum(df, -1e-18)
            h = np.clip(h * np.exp(np.clip(step, -2.5, 2.5)), 1e-13, 1e-3)
            if np.max(np.abs(step)) < 1e-13:
                break
        denom_c = h**2 + k1_loc * h + k1_loc * k2_loc
        return {
            "CO2": dic * (h**2) / denom_c,
            "HCO3": dic * (k1_loc * h) / denom_c,
            "CO3": dic * (k1_loc * k2_loc) / denom_c,
            "H2S": h2s_tot * h / (h + ka_h2s),
            "HS": h2s_tot * ka_h2s / (h + ka_h2s),
            "BOH3": tboh4 * h / (h + k_b),
            "BOH4": tboh4 * k_b / (h + k_b),
            "Hplus": 1000.0 * h,
            "OH": (rho_sw * kw_loc / h) if np.any(kw_loc > 0.0) else np.zeros_like(h),
            "H": h,
        }

    top_sub = _speciate(
        np.array([top_bc["DIC"]]),
        np.array([top_bc["TA"]]),
        np.array([top_bc["H2S_tot"]]),
        np.array([top_bc["TBOH4"]]),
        k1_top,
        k2_top,
        kw_top,
    )
    bot_sub = _speciate(
        np.array([bot_bc["DIC"]]),
        np.array([bot_bc["TA"]]),
        np.array([bot_bc["H2S_tot"]]),
        np.array([bot_bc["TBOH4"]]),
        k1_bot,
        k2_bot,
        kw_bot,
    )

    phi_arr = np.full(N, phi, dtype=np.float64)
    w_arr = np.full(N, w_pw, dtype=np.float64)
    d_centers = z[1:] - z[:-1]

    # Precompute Patankar operator coefficients for each individual species
    ops: dict[str, tuple[np.ndarray, np.ndarray, float, float, float, float]] = {}
    for sname, d_val in d_sub.items():
        d_arr = np.full(N, d_val, dtype=np.float64)
        aE, aW = _phase_face_weights(phi_arr, d_arr, w_arr, d_centers, scheme="powerlaw")
        a_top_diag, a_top_rhs = _phase_boundary_weights(phi, d_val, w_pw, float(z[0]), is_outflow_right=False)
        a_bot_diag, a_bot_rhs = _phase_boundary_weights(phi, d_val, w_pw, float(z[-1] - z[-2]) / 2.0, is_outflow_right=True)
        ops[sname] = (aE, aW, a_top_diag, a_top_rhs, a_bot_diag, a_bot_rhs)

    def _apply_patankar(sname: str, c_s: np.ndarray) -> np.ndarray:
        aE, aW, a_top_d, a_top_r, a_bot_d, a_bot_r = ops[sname]
        res = np.zeros(N, dtype=np.float64)
        # Flux leaving cell i across right face - entering across left face
        J_int = aE * c_s[:-1] - aW * c_s[1:]
        res[:-1] += J_int
        res[1:] -= J_int
        res[0] += a_top_d * c_s[0] - a_top_r * float(top_sub[sname][0])
        res[-1] += a_bot_d * c_s[-1] - a_bot_r * float(bot_sub[sname][0])
        return res

    comp_terms = {
        0: [("CO2", 1.0), ("HCO3", 1.0), ("CO3", 1.0)],
        1: [("HCO3", 1.0), ("CO3", 2.0), ("HS", 1.0), ("BOH4", 1.0), ("OH", 1.0), ("Hplus", -1.0)],
        2: [("H2S", 1.0), ("HS", 1.0)],
        3: [("BOH3", 1.0), ("BOH4", 1.0)],
    }

    u_curr = (
        u_init.copy()
        if u_init is not None
        else np.tile([top_bc["DIC"], top_bc["TA"], top_bc["H2S_tot"], top_bc["TBOH4"]], (N, 1))
    )
    eff_phi_dx = phi * dx

    for _ in range(n_steps):
        u_old = u_curr.copy()

        def _residual(u_flat: np.ndarray) -> np.ndarray:
            U = u_flat.reshape((N, 4))
            sub = _speciate(U[:, 0], U[:, 1], U[:, 2], U[:, 3], k1_arr, k2_arr, kw_arr)
            R = np.zeros((N, 4), dtype=np.float64)
            if dt is not None:
                R += (eff_phi_dx[:, None] / dt) * (U - u_old)
            for c_idx, terms in comp_terms.items():
                for sname, alpha in terms:
                    R[:, c_idx] += alpha * _apply_patankar(sname, sub[sname])
            return R.ravel()

        sol = root(_residual, u_curr.ravel(), method="hybr", tol=1e-13)
        assert sol.success, f"Explicit sub-species reference solver failed: {sol.message}"
        u_curr = sol.x.reshape((N, 4))

    sub_final = _speciate(u_curr[:, 0], u_curr[:, 1], u_curr[:, 2], u_curr[:, 3], k1_arr, k2_arr, kw_arr)
    ph_final = -np.log10(sub_final["H"])
    return u_curr, ph_final


def test_borate_thermodynamics():
    """Verify Uppström (1974) total boron and Dickson (1990) + Millero (1995) K_B."""
    S = 34.3
    T = 4.2
    P = 79.03
    rho = calc_seawater_density(T, S)
    bt_kg = calc_total_boron(S)
    bt_m3 = calc_total_boron(S, rho_sw=rho)
    assert bt_kg == pytest.approx(0.0004157 * (S / 35.0), rel=1e-12)
    assert bt_m3 == pytest.approx(bt_kg * rho, rel=1e-12)
    assert 0.415 < bt_m3 < 0.422

    kb_total = calc_borate_constant(T, S, P, ph_scale="total")
    kb_free = calc_borate_constant(T, S, P, ph_scale="free")
    pkb_total = -np.log10(kb_total)
    pkb_free = -np.log10(kb_free)
    assert 8.78 < pkb_total < 8.85

    const = calc_carbonate_constants(T, S, P, ph_scale="free")
    assert pkb_free == pytest.approx(pkb_total + np.log10(const.scale_factor), abs=1e-8)

    with pytest.raises(ValueError, match="Invalid ph_scale"):
        calc_borate_constant(T, S, P, ph_scale="invalid")


def test_general_multi_acid_ta_speciation():
    """Verify arbitrary multi-acid (sulfide + borate + polyprotic phosphate) TA balance."""
    mp = data_container()
    mp.is_carbonate = True
    mp.K1_carb = 10.0 ** (-6.0)
    mp.K2_carb = 10.0 ** (-9.2)
    mp.species_defs = {
        "HS": {
            "phase": "liquid",
            "equilibrium_of": "H2S_tot",
            "fraction": "Ka1 / (Hplus + Ka1)",
            "constants": {"pKa1": 6.9},
            "include_in_TA": 1.0,
            "diffusion": {"m0": 10.4, "m1": 0.273},
        },
        "H2S": {
            "phase": "liquid",
            "equilibrium_of": "H2S_tot",
            "fraction": "Hplus / (Hplus + Ka1)",
            "constants": {"pKa1": 6.9},
            "diffusion": {"m0": 8.74, "m1": 0.417},
        },
        "BOH4": {
            "phase": "liquid",
            "equilibrium_of": "TBOH4",
            "fraction": "KB / (Hplus + KB)",
            "constants": {"pKB": 8.8},
            "include_in_TA": 1.0,
            "diffusion": {"m0": 5.04, "m1": 0.205},
        },
        "BOH3": {
            "phase": "liquid",
            "equilibrium_of": "TBOH4",
            "fraction": "Hplus / (Hplus + KB)",
            "constants": {"pKB": 8.8},
            "diffusion": {"m0": 5.60, "m1": 0.228},
        },
        "H3PO4": {
            "phase": "liquid",
            "equilibrium_of": "TPO4",
            "fraction": "(Hplus**3) / (Hplus**3 + Kp1*Hplus**2 + Kp1*Kp2*Hplus + Kp1*Kp2*Kp3)",
            "constants": {"pKp1": 2.0, "pKp2": 6.1, "pKp3": 9.3},
            "include_in_TA": -1.0,
        },
        "HPO4": {
            "phase": "liquid",
            "equilibrium_of": "TPO4",
            "fraction": "(Kp1*Kp2*Hplus) / (Hplus**3 + Kp1*Hplus**2 + Kp1*Kp2*Hplus + Kp1*Kp2*Kp3)",
            "constants": {"pKp1": 2.0, "pKp2": 6.1, "pKp3": 9.3},
            "include_in_TA": 1.0,
        },
        "PO4": {
            "phase": "liquid",
            "equilibrium_of": "TPO4",
            "fraction": "(Kp1*Kp2*Kp3) / (Hplus**3 + Kp1*Hplus**2 + Kp1*Kp2*Hplus + Kp1*Kp2*Kp3)",
            "constants": {"pKp1": 2.0, "pKp2": 6.1, "pKp3": 9.3},
            "include_in_TA": 2.0,
        },
    }
    mp.speciation = {
        "sulfide_acid_base": {
            "type": "acid_base",
            "primary": "H2S_tot",
            "species": {"HS": mp.species_defs["HS"], "H2S": mp.species_defs["H2S"]},
        },
        "borate_acid_base": {
            "type": "acid_base",
            "primary": "TBOH4",
            "species": {"BOH4": mp.species_defs["BOH4"], "BOH3": mp.species_defs["BOH3"]},
        },
        "phosphate_acid_base": {
            "type": "acid_base",
            "primary": "TPO4",
            "species": {
                "H3PO4": mp.species_defs["H3PO4"],
                "HPO4": mp.species_defs["HPO4"],
                "PO4": mp.species_defs["PO4"],
            },
        },
    }

    ph_true = np.linspace(5.5, 9.5, 17)
    h_true = 10.0 ** (-ph_true)
    dic = np.full_like(h_true, 2.5)
    h2s_tot = np.linspace(0.5, 12.0, 17)
    tboh4 = np.full_like(h_true, 0.42)
    tpo4 = np.full_like(h_true, 0.15)

    k1, k2 = mp.K1_carb, mp.K2_carb
    ka_s = 10.0 ** (-6.9)
    kb = 10.0 ** (-8.8)
    kp1, kp2, kp3 = 10.0 ** (-2.0), 10.0 ** (-6.1), 10.0 ** (-9.3)
    denom_p = h_true**3 + kp1 * (h_true**2) + kp1 * kp2 * h_true + kp1 * kp2 * kp3

    ta_true = (
        dic * (k1 * h_true + 2.0 * k1 * k2) / (h_true**2 + k1 * h_true + k1 * k2)
        + h2s_tot * ka_s / (h_true + ka_s)
        + tboh4 * kb / (h_true + kb)
        + tpo4 * ((-1.0) * (h_true**3) + kp1 * kp2 * h_true + 2.0 * kp1 * kp2 * kp3) / denom_p
    )

    c = data_container({"DIC": dic, "TA": ta_true, "H2S_tot": h2s_tot, "TBOH4": tboh4, "TPO4": tpo4})
    compute_carbonate_speciation(c, mp)

    assert np.max(np.abs(c.pH - ph_true)) < 1e-8
    assert np.max(np.abs((c.ta_carb + c.ta_non_carb) - ta_true)) < 1e-10
    for attr in ("HS", "H2S", "BOH4", "BOH3", "H3PO4", "HPO4", "PO4"):
        assert hasattr(c, attr)

    d_mol = {
        "DIC": 5e-10,
        "TA": 5e-10,
        "H2S_tot": 9e-10,
        "TBOH4": 6e-10,
        "TPO4": 4e-10,
        "CO2": 10e-10,
        "HCO3": 5e-10,
        "CO3": 4e-10,
        "HS": 10e-10,
        "H2S": 9e-10,
        "BOH4": 5.5e-10,
        "BOH3": 6e-10,
        "H3PO4": 4e-10,
        "HPO4": 3.5e-10,
        "PO4": 3e-10,
    }
    spec_reg = build_species_resolved_flux_spec(
        ["DIC", "TA", "H2S_tot", "TBOH4", "TPO4"],
        mp.species_defs,
        mp.speciation,
        d_mol,
        mp,
    )
    assert spec_reg is not None
    ta_terms = {t["sub_name"]: t["alpha"] for t in spec_reg["components"]["TA"]["terms"]}
    assert ta_terms["HCO3"] == 1.0
    assert ta_terms["CO3"] == 2.0
    assert ta_terms["HS"] == 1.0
    assert ta_terms["BOH4"] == 1.0
    assert ta_terms["H3PO4"] == -1.0
    assert ta_terms["HPO4"] == 1.0
    assert ta_terms["PO4"] == 2.0
    assert "H2S_tot" in spec_reg["components"]
    assert "TBOH4" in spec_reg["components"]


def test_species_resolved_equivalence_explicit_species(tmp_path: Path):
    """Compare Mantis species_resolved_diffusion=True vs an independent individual-species FVM."""
    species_code = """species = {
    "DIC": {
        "phase": "liquid",
        "include": True,
        "formula": "CO2",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 5.06, "m1": 0.278},
        "bc_top": {"Dirichlet": 2.3},
        "bc_bot": {"Dirichlet": 18.0},
        "prefill": True,
    },
    "TA": {
        "phase": "liquid",
        "include": True,
        "formula": "HCO3",
        "diff_coeff_function": "diff_coeff",
        "diffusion": "DIC",
        "bc_top": {"Dirichlet": 2.4},
        "bc_bot": {"Dirichlet": 26.0},
        "prefill": True,
    },
    "H2S_tot": {
        "phase": "liquid",
        "include": True,
        "formula": "H2S",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 10.4, "m1": 0.273},
        "bc_top": {"Dirichlet": 0.0},
        "bc_bot": {"Dirichlet": 14.0},
    },
    "TBOH4": {
        "phase": "liquid",
        "include": True,
        "formula": "H3BO3",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 5.60, "m1": 0.228},
        "bc_top": {"Dirichlet": 0.42},
        "bc_bot": {"Dirichlet": 0.42},
        "prefill": True,
    },
    "Ca2": {
        "phase": "liquid",
        "include": True,
        "formula": "Ca",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 4.19, "m1": 0.231},
        "bc_top": {"Dirichlet": 10.3},
        "bc_bot": {"Neumann": 0.0},
        "prefill": True,
    },
    "Hplus": {
        "phase": "liquid",
        "include": False,
        "formula": "H",
        "bc_top": {"Dirichlet": 7.8},
        "prefill": True,
    },
    "CO2": {"phase": "liquid", "include": False, "formula": "CO2"},
}

speciation = {
    "sulfide_acid_base": {
        "type": "acid_base",
        "primary": "H2S_tot",
        "constants": {"pKa1": 6.85},
        "species": {
            "HS": {
                "phase": "liquid",
                "fraction": "Ka1 / (Hplus + Ka1)",
                "include_in_TA": 1.0,
                "diffusion": {"m0": 10.4, "m1": 0.273},
            },
            "H2S": {
                "phase": "liquid",
                "fraction": "Hplus / (Hplus + Ka1)",
                "diffusion": {"m0": 8.74, "m1": 0.417},
            },
        },
    },
    "borate_acid_base": {
        "type": "acid_base",
        "primary": "TBOH4",
        "constants": {"pKB": 8.80},
        "species": {
            "BOH4": {
                "phase": "liquid",
                "fraction": "KB / (Hplus + KB)",
                "include_in_TA": 1.0,
                "diffusion": {"m0": 5.04, "m1": 0.205},
            },
            "BOH3": {
                "phase": "liquid",
                "fraction": "Hplus / (Hplus + KB)",
                "diffusion": {"m0": 5.60, "m1": 0.228},
            },
        },
    },
    "carbonate_system": {
        "type": "carbonate_system",
        "primary": {"dic": "DIC", "ta": "TA"},
        "species": ["Hplus", "CO3", "HCO3"],
        "pressure": 1.0,
        "salinity": 35.0,
        "Ca2": 10.3,
        "adjust_omega": False,
        "ph_scale": "free",
        "controls": ["DIC", "TA"],
    },
}
"""
    _write_model(tmp_path, species_code)

    def _run_case(species_resolved: bool, t_end: str, dt: str | None = None):
        model = DiageneticModel(
            base_dir=tmp_path,
            species=tmp_path / "species.py",
            reactions=tmp_path / "reactions.py",
            constants=tmp_path / "kinetic_constants.py",
            equations=tmp_path / "equations.py",
        )
        cfg = {
            "grid_setup": [["0 cm", "20 cm", "1 cm", "1 cm"]],
            "temp": 4.2,
            "w": "0.1 cm/yr",
            "phi": 0.8,
            "t_end": t_end,
            "steady_state_tolerance": 1e-10 if dt is None else 0.0,
            "solver": "monolithic",
            "species_resolved_diffusion": species_resolved,
            "save_csv": False,
            "save_pdf": False,
            "save_state": False,
            "print_info": False,
        }
        if dt is not None:
            cfg["dt_init"] = dt
            cfg["dt_max"] = dt
            cfg["dt_min"] = dt
            cfg["adaptive_dt"] = False
        model.configure(**cfg)
        return model.run()

    res_sr = _run_case(True, t_end="500 yr")
    res_lumped = _run_case(False, t_end="500 yr")

    z = res_sr.z
    N = len(z)
    dx = np.full(N, z[1] - z[0], dtype=np.float64)
    w_pw = float(res_sr.mp.w)
    top_bc = {"DIC": 2.3, "TA": 2.4, "H2S_tot": 0.0, "TBOH4": 0.42}
    bot_bc = {"DIC": 18.0, "TA": 26.0, "H2S_tot": 14.0, "TBOH4": 0.42}

    u_ref_ss, ph_ref_ss = _solve_explicit_subspecies_reference(
        z=z,
        dx=dx,
        phi=0.8,
        w_pw=w_pw,
        temp_c=4.2,
        salinity=35.0,
        pressure_bar=1.0,
        k1=np.asarray(res_sr.mp.K1_carb, dtype=np.float64),
        k2=np.asarray(res_sr.mp.K2_carb, dtype=np.float64),
        ka_h2s=10.0 ** (-6.85),
        k_b=10.0 ** (-8.80),
        top_bc=top_bc,
        bot_bc=bot_bc,
        dt=None,
        n_steps=1,
        kw=np.asarray(res_sr.mp.Kw_carb, dtype=np.float64),
        rho_sw=float(np.asarray(res_sr.mp.rho_sw_carb).flat[0]),
    )

    u_sr_ss = np.column_stack([
        res_sr.c.DIC.value,
        res_sr.c.TA.value,
        res_sr.c.H2S_tot.value,
        res_sr.c.TBOH4.value,
    ])
    rel_err_ss = np.max(np.abs(u_sr_ss - u_ref_ss) / np.maximum(np.max(np.abs(u_ref_ss), axis=0), 1e-12))
    ph_err_ss = float(np.max(np.abs(res_sr.c.pH - ph_ref_ss)))
    assert rel_err_ss < 1e-4, f"Steady-state relative error {rel_err_ss:.3e} exceeds 1e-4"
    assert ph_err_ss < 1e-3, f"Steady-state pH error {ph_err_ss:.3e} exceeds 1e-3"

    # Lumped TA leaves a large spurious pH difference vs species-resolved diffusion
    assert np.max(np.abs(res_sr.c.pH - res_lumped.c.pH)) > 0.05

    # Also verify transient Backward Euler step equivalence (2 equal 0.25-yr steps -> 0.5 yr)
    res_tr = _run_case(True, t_end="0.5 yr", dt="0.25 yr")
    dt_sec = 0.25 * 365.25 * 86400.0
    u_init = np.tile([2.3, 2.4, 0.0, 0.42], (N, 1))
    u_ref_tr, ph_ref_tr = _solve_explicit_subspecies_reference(
        z=z,
        dx=dx,
        phi=0.8,
        w_pw=w_pw,
        temp_c=4.2,
        salinity=35.0,
        pressure_bar=1.0,
        k1=np.asarray(res_tr.mp.K1_carb, dtype=np.float64),
        k2=np.asarray(res_tr.mp.K2_carb, dtype=np.float64),
        ka_h2s=10.0 ** (-6.85),
        k_b=10.0 ** (-8.80),
        top_bc=top_bc,
        bot_bc=bot_bc,
        u_init=u_init,
        dt=dt_sec,
        n_steps=2,
        kw=np.asarray(res_tr.mp.Kw_carb, dtype=np.float64),
        rho_sw=float(np.asarray(res_tr.mp.rho_sw_carb).flat[0]),
    )
    u_sr_tr = np.column_stack([
        res_tr.c.DIC.value,
        res_tr.c.TA.value,
        res_tr.c.H2S_tot.value,
        res_tr.c.TBOH4.value,
    ])
    rel_err_tr = np.max(np.abs(u_sr_tr - u_ref_tr) / np.maximum(np.max(np.abs(u_ref_tr), axis=0), 1e-12))
    ph_err_tr = float(np.max(np.abs(res_tr.c.pH - ph_ref_tr)))
    assert rel_err_tr < 1e-4
    assert ph_err_tr < 1e-3


def test_species_resolved_discrete_mass_conservation(tmp_path: Path):
    """Verify exact discrete mass conservation under closed zero-flux Neumann boundaries."""
    species_code = """import numpy as np

species = {
    "DIC": {
        "phase": "liquid",
        "include": True,
        "formula": "CO2",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 5.06, "m1": 0.278},
        "bc_top": {"Neumann": 0.0},
        "bc_bot": {"Neumann": 0.0},
        "init": lambda z: 2.2 + 12.0 * (z / 0.20),
    },
    "TA": {
        "phase": "liquid",
        "include": True,
        "formula": "HCO3",
        "diff_coeff_function": "diff_coeff",
        "diffusion": "DIC",
        "bc_top": {"Neumann": 0.0},
        "bc_bot": {"Neumann": 0.0},
        "init": lambda z: 2.3 + 18.0 * (z / 0.20) ** 2,
    },
    "H2S_tot": {
        "phase": "liquid",
        "include": True,
        "formula": "H2S",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 10.4, "m1": 0.273},
        "bc_top": {"Neumann": 0.0},
        "bc_bot": {"Neumann": 0.0},
        "init": lambda z: 10.0 * np.exp(-((z - 0.10) / 0.03) ** 2),
    },
    "TBOH4": {
        "phase": "liquid",
        "include": True,
        "formula": "H3BO3",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 5.60, "m1": 0.228},
        "bc_top": {"Neumann": 0.0},
        "bc_bot": {"Neumann": 0.0},
        "init": lambda z: 0.42 + 0.15 * np.sin(np.pi * z / 0.20),
    },
    "Hplus": {"phase": "liquid", "include": False, "formula": "H"},
    "CO2": {"phase": "liquid", "include": False, "formula": "CO2"},
}

speciation = {
    "sulfide_acid_base": {
        "type": "acid_base",
        "primary": "H2S_tot",
        "constants": {"pKa1": 6.85},
        "species": {
            "HS": {
                "phase": "liquid",
                "fraction": "Ka1 / (Hplus + Ka1)",
                "include_in_TA": 1.0,
                "diffusion": {"m0": 10.4, "m1": 0.273},
            },
            "H2S": {
                "phase": "liquid",
                "fraction": "Hplus / (Hplus + Ka1)",
                "diffusion": {"m0": 8.74, "m1": 0.417},
            },
        },
    },
    "borate_acid_base": {
        "type": "acid_base",
        "primary": "TBOH4",
        "constants": {"pKB": 8.80},
        "species": {
            "BOH4": {
                "phase": "liquid",
                "fraction": "KB / (Hplus + KB)",
                "include_in_TA": 1.0,
                "diffusion": {"m0": 5.04, "m1": 0.205},
            },
            "BOH3": {
                "phase": "liquid",
                "fraction": "Hplus / (Hplus + KB)",
                "diffusion": {"m0": 5.60, "m1": 0.228},
            },
        },
    },
    "carbonate_system": {
        "type": "carbonate_system",
        "primary": {"dic": "DIC", "ta": "TA"},
        "species": ["Hplus", "CO3", "HCO3"],
        "pressure": 1.0,
        "salinity": 35.0,
        "Ca2": 10.3,
        "adjust_omega": False,
        "ph_scale": "free",
        "controls": ["DIC", "TA"],
    },
}
"""
    _write_model(tmp_path, species_code)
    model = DiageneticModel(
        base_dir=tmp_path,
        species=tmp_path / "species.py",
        reactions=tmp_path / "reactions.py",
        constants=tmp_path / "kinetic_constants.py",
        equations=tmp_path / "equations.py",
    )
    model.configure(
        grid_setup=[["0 cm", "20 cm", "0.5 cm", "0.5 cm"]],
        temp=10.0,
        w="0.0 cm/yr",
        phi=0.8,
        t_end="1.0 yr",
        solver="monolithic",
        species_resolved_diffusion=True,
        save_csv=False,
        save_pdf=False,
        save_state=False,
        print_info=False,
    )
    mp, c_init, _k, _sp, z, d_mol, _fn = model.setup()
    dx = np.full(len(z), z[1] - z[0], dtype=np.float64)
    inv_init = {
        name: float(np.sum(mp.phi * dx * getattr(c_init, name).value))
        for name in ("DIC", "TA", "H2S_tot", "TBOH4")
    }

    res = model.run()
    for name, m0 in inv_init.items():
        m1 = float(np.sum(res.mp.phi * dx * getattr(res.c, name).value))
        rel_diff = abs(m1 - m0) / max(abs(m0), 1e-12)
        assert rel_diff < 1e-10, f"Mass conservation drift for {name}: {rel_diff:.3e}"

    # Verify get_flux reproduces species-resolved zero-flux BCs
    for name in ("DIC", "TA", "H2S_tot"):
        f_top = get_flux(species=name, result=res, depth=z[0])
        f_bot = get_flux(species=name, result=res, depth=z[-1])
        assert abs(f_top) < 1e-10
        assert abs(f_bot) < 1e-10


def test_species_resolved_jacobian_and_banded_solver(tmp_path: Path):
    """Verify full block-tridiagonal packer/solver and exact Jacobian vs finite differences."""
    # 1. Standalone full block-tridiagonal packer + dgbsv(bw=2*S-1) vs dense solve
    rng = np.random.default_rng(7)
    for N, S in [(4, 3), (10, 5), (16, 7)]:
        A_full = rng.uniform(-0.3, 0.3, (N, S, S))
        C_full = rng.uniform(-0.3, 0.3, (N, S, S))
        B_full = rng.uniform(-0.2, 0.2, (N, S, S))
        for i in range(N):
            for r in range(S):
                B_full[i, r, r] += 5.0
        D = rng.uniform(-2.0, 2.0, (N, S))

        K = np.zeros((N * S, N * S), dtype=np.float64)
        for i in range(N):
            K[i * S : (i + 1) * S, i * S : (i + 1) * S] = B_full[i]
            if i > 0:
                K[i * S : (i + 1) * S, (i - 1) * S : i * S] = A_full[i]
            if i < N - 1:
                K[i * S : (i + 1) * S, (i + 1) * S : (i + 2) * S] = C_full[i]
        expected = dense_solve(K, D.ravel()).reshape((N, S))

        bw = 2 * S - 1
        ab_f = np.zeros((3 * bw + 1, N * S), dtype=np.float64, order="F")
        out = np.zeros((N, S), dtype=np.float64)
        pack_block_tridiagonal_dgbsv_full(A_full, B_full, C_full, ab_f)
        solve_dgbsv_banded(S, ab_f, D, out, bw=bw)
        assert np.max(np.abs(out - expected)) < 1e-11

    # 2. Full finite-difference Jacobian verification against MonolithicNewtonSystem
    species_code = """species = {
    "DIC": {
        "phase": "liquid",
        "include": True,
        "formula": "CO2",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 5.06, "m1": 0.278},
        "bc_top": {"Dirichlet": 2.3},
        "bc_bot": {"Dirichlet": 14.0},
        "prefill": True,
    },
    "TA": {
        "phase": "liquid",
        "include": True,
        "formula": "HCO3",
        "diff_coeff_function": "diff_coeff",
        "diffusion": "DIC",
        "bc_top": {"Dirichlet": 2.4},
        "bc_bot": {"Dirichlet": 18.0},
        "prefill": True,
    },
    "H2S_tot": {
        "phase": "liquid",
        "include": True,
        "formula": "H2S",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 10.4, "m1": 0.273},
        "bc_top": {"Dirichlet": 0.0},
        "bc_bot": {"Neumann": 0.0},
    },
    "TBOH4": {
        "phase": "liquid",
        "include": True,
        "formula": "H3BO3",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 5.60, "m1": 0.228},
        "bc_top": {"Dirichlet": 0.42},
        "bc_bot": {"Dirichlet": 0.42},
        "prefill": True,
    },
    "Ca2": {
        "phase": "liquid",
        "include": True,
        "formula": "Ca",
        "diff_coeff_function": "diff_coeff",
        "diffusion": {"m0": 4.19, "m1": 0.231},
        "bc_top": {"Dirichlet": 10.3},
        "bc_bot": {"Neumann": 0.0},
        "prefill": True,
    },
    "Hplus": {"phase": "liquid", "include": False, "formula": "H", "bc_top": {"Dirichlet": 7.8}},
    "CO2": {"phase": "liquid", "include": False, "formula": "CO2"},
}

speciation = {
    "sulfide_acid_base": {
        "type": "acid_base",
        "primary": "H2S_tot",
        "constants": {"pKa1": 6.85},
        "species": {
            "HS": {
                "phase": "liquid",
                "fraction": "Ka1 / (Hplus + Ka1)",
                "include_in_TA": 1.0,
                "diffusion": {"m0": 10.4, "m1": 0.273},
            },
            "H2S": {
                "phase": "liquid",
                "fraction": "Hplus / (Hplus + Ka1)",
                "diffusion": {"m0": 8.74, "m1": 0.417},
            },
        },
    },
    "borate_acid_base": {
        "type": "acid_base",
        "primary": "TBOH4",
        "constants": {"pKB": 8.80},
        "species": {
            "BOH4": {
                "phase": "liquid",
                "fraction": "KB / (Hplus + KB)",
                "include_in_TA": 1.0,
                "diffusion": {"m0": 5.04, "m1": 0.205},
            },
            "BOH3": {
                "phase": "liquid",
                "fraction": "Hplus / (Hplus + KB)",
                "diffusion": {"m0": 5.60, "m1": 0.228},
            },
        },
    },
    "carbonate_system": {
        "type": "carbonate_system",
        "primary": {"dic": "DIC", "ta": "TA"},
        "species": ["Hplus", "CO3", "HCO3"],
        "pressure": 1.0,
        "salinity": 35.0,
        "Ca2": 10.3,
        "adjust_omega": False,
        "ph_scale": "free",
        "controls": ["DIC", "TA"],
    },
}
"""
    _write_model(tmp_path, species_code)
    model = DiageneticModel(
        base_dir=tmp_path,
        species=tmp_path / "species.py",
        reactions=tmp_path / "reactions.py",
        constants=tmp_path / "kinetic_constants.py",
        equations=tmp_path / "equations.py",
    )
    model.configure(
        grid_setup=[["0 cm", "8 cm", "1 cm", "1 cm"]],
        temp=4.2,
        w="0.1 cm/yr",
        phi=0.8,
        species_resolved_diffusion=True,
        save_csv=False,
        save_pdf=False,
        save_state=False,
        print_info=False,
    )
    mp, c, k, sp_transport, z, d_mol, _fn = model.setup()

    species_struct = [{"name": s, "var": getattr(c, s)} for s in sp_transport]
    sys_obj = MonolithicNewtonSystem(
        species_struct=species_struct,
        mesh=mp.mesh,
        mp=mp,
        bc_map=mp.bc_map,
        D_mol=d_mol,
        z=z,
    )
    assert sys_obj.has_species_resolved_diffusion
    N, S = sys_obj.num_cells, sys_obj.num_species
    ramp = np.linspace(0.0, 1.0, N)
    col_map = {
        "DIC": 2.3 + 10.0 * ramp,
        "TA": 2.4 + 14.0 * (ramp**1.1),
        "H2S_tot": 0.5 + 8.0 * ramp,
        "TBOH4": 0.42 + 0.04 * np.sin(np.pi * ramp),
        "Ca2": np.full(N, 10.3),
    }
    u_base = np.column_stack([col_map[name] for name in sys_obj.species_names])

    class _ArrWrap:
        def __init__(self, arr):
            self.value = arr

    c_eval = data_container()
    for key in c.keys():
        val = getattr(c, key)
        if hasattr(val, "value"):
            setattr(c_eval, key, _ArrWrap(np.asarray(val.value, dtype=np.float64).copy()))
        else:
            setattr(c_eval, key, np.array(val, copy=True) if isinstance(val, np.ndarray) else val)

    dt = 1e6
    inv_dt = sys_obj.eff_phi_vol / dt + sys_obj.B_trans
    J_chem = np.zeros((N, S, S), dtype=np.float64)
    sys_obj.assemble_species_resolved_jacobian(u_base, c_eval, mp, inv_dt, J_chem)

    def _eval_full_R(u_mat: np.ndarray) -> np.ndarray:
        for s_idx, s_name in enumerate(sys_obj.species_names):
            c_eval[s_name].value[:] = u_mat[:, s_idx]
        Tu = sys_obj.evaluate_transport_operator(u_mat)
        dR = sys_obj.evaluate_species_resolved_residual(u_mat, c_eval, mp)
        return (sys_obj.eff_phi_vol / dt) * u_mat + Tu - sys_obj.b_transport + dR

    J_assembled = np.zeros((N * S, N * S), dtype=np.float64)
    J_fd = np.zeros((N * S, N * S), dtype=np.float64)
    for i in range(N):
        J_assembled[i * S : (i + 1) * S, i * S : (i + 1) * S] = sys_obj.B_full[i]
        if i > 0:
            J_assembled[i * S : (i + 1) * S, (i - 1) * S : i * S] = sys_obj.A_full[i]
        if i < N - 1:
            J_assembled[i * S : (i + 1) * S, (i + 1) * S : (i + 2) * S] = sys_obj.C_full[i]

    eps = 1e-7
    for j_cell in range(N):
        for j_sp in range(S):
            h = eps * max(abs(u_base[j_cell, j_sp]), 1e-6)
            up = u_base.copy()
            um = u_base.copy()
            up[j_cell, j_sp] += h
            um[j_cell, j_sp] -= h
            Rp = _eval_full_R(up).ravel()
            Rm = _eval_full_R(um).ravel()
            J_fd[:, j_cell * S + j_sp] = (Rp - Rm) / (2.0 * h)

    max_diff = float(np.max(np.abs(J_assembled - J_fd)))
    scale = float(np.max(np.abs(J_fd)))
    assert max_diff / scale < 1e-5, f"Jacobian mismatch: abs={max_diff:.3e}, rel={max_diff / scale:.3e}"
