"""test_carbonate_chemistry.py

Unit and integration tests for the marine carbonate equilibrium chemistry module.
"""

from pathlib import Path

import pytest
import numpy as np
from mantis.seawater_carbonate import (
    calc_seawater_density,
    calc_carbonate_constants,
    solve_carbonate_speciation_from_ta_dic,
    solve_carbonate_speciation_from_dic_ph,
    solve_carbonate_speciation_from_ta_ph,
    adjust_for_calcite_equilibrium,
)


def test_seawater_density_unesco():
    """Test UNESCO 1981 equation of state against standard benchmark."""
    # At 10 C, 35 PSU, density is approx 1026.9 kg/m^3
    rho = calc_seawater_density(temp_c=10.0, salinity=35.0)
    assert 1026.0 < rho < 1028.0


def test_carbonate_constants_benchmarks():
    """Test K1, K2, and Ksp calculations against oceanographic benchmarks on free and total scales."""
    # 1. Default Free pH scale
    const_free = calc_carbonate_constants(temp_c=10.0, salinity=34.0, pressure_bar=1.0)
    assert const_free.ph_scale == "free"
    assert 6.00 < const_free.pK1 < 6.12
    assert 9.20 < const_free.pK2 < 9.35
    assert 0.40 < const_free.Ksp_calcite < 0.48

    # 2. Total pH scale (Lueker et al. 2000: pK1 ~ 6.00, pK2 ~ 9.22)
    const_tot = calc_carbonate_constants(temp_c=10.0, salinity=34.0, pressure_bar=1.0, ph_scale="total")
    assert const_tot.ph_scale == "total"
    assert 5.95 < const_tot.pK1 < 6.05
    assert 9.15 < const_tot.pK2 < 9.30
    assert 0.40 < const_tot.Ksp_calcite < 0.48

    # Scale factor check: pK_free - pK_total = log10(scale_factor)
    assert const_free.pK1 == pytest.approx(const_tot.pK1 + np.log10(const_free.scale_factor), abs=1e-8)
    assert const_free.pK2 == pytest.approx(const_tot.pK2 + np.log10(const_free.scale_factor), abs=1e-8)


def test_adjust_for_calcite_equilibrium_combinations():
    """Test all 3 boundary combinations with adjust_omega = True."""
    const = calc_carbonate_constants(temp_c=10.0, salinity=34.0, pressure_bar=1.0)
    ca2_top = 10.3  # mol/m^3

    # 1. pH & DIC -> adjust TA
    spec1, msg1 = adjust_for_calcite_equilibrium(
        ca2_top=ca2_top, dic=2.2, ph=7.8, const=const
    )
    omega1 = (ca2_top * spec1["CO3"]) / const.Ksp_calcite
    assert pytest.approx(omega1, rel=1e-5) == 1.0
    assert "Adjusted TA" in msg1

    # 2. pH & TA -> adjust DIC
    spec2, msg2 = adjust_for_calcite_equilibrium(
        ca2_top=ca2_top, ta=2.3, ph=7.8, const=const
    )
    omega2 = (ca2_top * spec2["CO3"]) / const.Ksp_calcite
    assert pytest.approx(omega2, rel=1e-5) == 1.0
    assert "Adjusted DIC" in msg2

    # 3. DIC & TA -> adjust pH
    spec3, msg3 = adjust_for_calcite_equilibrium(
        ca2_top=ca2_top, dic=2.2, ta=2.4, const=const
    )
    omega3 = (ca2_top * spec3["CO3"]) / const.Ksp_calcite
    assert pytest.approx(omega3, rel=1e-5) == 1.0
    assert "Adjusted pH" in msg3


def test_missing_ca2_raises_error():
    """Test that missing or non-positive Ca2 raises a ValueError."""
    const = calc_carbonate_constants(temp_c=10.0, salinity=34.0, pressure_bar=1.0)
    with pytest.raises(ValueError, match="requires species 'Ca2'"):
        adjust_for_calcite_equilibrium(ca2_top=None, dic=2.2, ta=2.4, const=const)

    with pytest.raises(ValueError, match="requires species 'Ca2'"):
        adjust_for_calcite_equilibrium(ca2_top=-1.0, dic=2.2, ta=2.4, const=const)


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "carbonate_test"


def test_model_carbonate_overrides_species_bc(tmp_path: Path):
    """Test that carbonate_equilibrium_chemistry overrides any TA, DIC, pH in species.py."""
    from mantis import DiageneticModel

    eq_file = tmp_path / "test_carbonate_chemistry_equations.py"
    model = DiageneticModel(
        base_dir=FIXTURES_DIR,
        species="species.py",
        reactions="fes_reactions.py",
        constants="kinetic_constants_fast.py",
        equations=eq_file,
        layout="plot_layout.py",
    )
    model.configure(
        w="0.2 cm/yr",
        phi=0.8,
        temp=10.0,
        carbonate_equilibrium_chemistry={
            "pressure": 1,
            "salinity": 34,
            "TA": 2.4,
            "DIC": 2.2,
            "adjust_omega": True,
        },
    )
    model.setup()
    assert model.mp.is_carbonate is True
    assert hasattr(model.mp, "carb_spec_top")
    assert model.mp.carb_spec_top["TA"] == pytest.approx(2.182, rel=1e-2)


def test_compute_carbonate_speciation_with_include_in_ta():
    """Test that declarative include_in_TA properly subtracts non-carbonate alkalinity."""
    from mantis.diff_lib import compute_carbonate_speciation

    class Container:
        pass

    class Params:
        pass

    # 1. Base case: TA = 2.4, DIC = 2.2, no non-carbonate species
    c1 = Container()
    c1.TA = np.array([2.4])
    c1.DIC = np.array([2.2])
    mp1 = Params()
    mp1.is_carbonate = True
    mp1.K1_carb = 10.0 ** (-6.0)
    mp1.K2_carb = 10.0 ** (-9.0)

    compute_carbonate_speciation(c1, mp1)
    ph_base = float(c1.pH[0])

    # 2. Case with H2S_tot and declarative include_in_TA: 1.0 on HS
    c2 = Container()
    c2.TA = np.array([2.4])
    c2.DIC = np.array([2.2])
    c2.H2S_tot = np.array([1.0])  # 1.0 mM sulfide
    mp2 = Params()
    mp2.is_carbonate = True
    mp2.K1_carb = 10.0 ** (-6.0)
    mp2.K2_carb = 10.0 ** (-9.0)
    mp2.species_defs = {
        "H2S_tot": {"phase": "liquid", "include": True},
        "HS": {
            "phase": "liquid",
            "include": False,
            "equilibrium_of": "H2S_tot",
            "fraction": "Ka1 / (Hplus + Ka1)",
            "constants": {"pKa1": 7.0},
            "include_in_TA": 1.0,
        },
    }

    compute_carbonate_speciation(c2, mp2)
    ph_with_hs = float(c2.pH[0])
    ta_carb = float(c2.ta_carb[0])
    ta_non_carb = float(c2.ta_non_carb[0])

    # HS- takes up alkalinity, so carbonate alkalinity is reduced: CA < TA
    assert ta_carb < 2.4
    assert ta_non_carb > 0.0
    assert pytest.approx(ta_carb + ta_non_carb, rel=1e-6) == 2.4
    # With lower CA, pH must be more acidic than without sulfide alkalinity
    assert ph_with_hs < ph_base


def test_compute_carbonate_speciation_negative_factor():
    """Test that a negative include_in_TA factor (proton donor) increases carbonate alkalinity."""
    from mantis.diff_lib import compute_carbonate_speciation

    class Container:
        pass

    class Params:
        pass

    c = Container()
    c.TA = np.array([2.4])
    c.DIC = np.array([2.2])
    c.Acid = np.array([0.2])
    mp = Params()
    mp.is_carbonate = True
    mp.K1_carb = 10.0 ** (-6.0)
    mp.K2_carb = 10.0 ** (-9.0)
    mp.species_defs = {
        "Acid": {
            "phase": "liquid",
            "include": True,
            "include_in_TA": -1.0,
        },
    }

    compute_carbonate_speciation(c, mp)
    ta_carb = float(c.ta_carb[0])
    ta_non_carb = float(c.ta_non_carb[0])

    assert pytest.approx(ta_non_carb, rel=1e-6) == -0.2
    assert pytest.approx(ta_carb, rel=1e-6) == 2.6  # 2.4 - (-0.2) = 2.6
    assert ta_carb > 2.4


def test_species_parser_rejects_non_numeric_include_in_ta():
    """Test that species parser rejects invalid non-numeric include_in_TA."""
    from mantis.species_parser import parse_and_validate_species_dict

    species = {
        "HS": {
            "phase": "liquid",
            "include": False,
            "include_in_TA": "invalid_string",
        }
    }
    with pytest.raises(SystemExit):
        parse_and_validate_species_dict(species, {})


def test_carbonate_configured_via_speciation_block(tmp_path: Path):
    """Test that defining carbonate system under speciation in species.py automatically configures carbonate chemistry."""
    from mantis import DiageneticModel

    simplefe_dir = Path(__file__).resolve().parent.parent / "src" / "mantis" / "examples" / "SimpleFe"
    assert (simplefe_dir / "species.py").exists(), f"SimpleFe directory not found: {simplefe_dir}"

    model = DiageneticModel(
        base_dir=tmp_path,
        species=simplefe_dir / "species.py",
        reactions=simplefe_dir / "reactions.py",
        constants=simplefe_dir / "kinetic_constants.py",
        equations=tmp_path / "equations.py",
    )
    # Configure without passing carbonate_equilibrium_chemistry or iron speciation
    model.configure(
        w="0.14 cm/yr",
        phi=0.8,
        temp=5.0,
    )
    model.setup()

    assert model.mp.is_carbonate is True
    assert model.mp.enable_iron_speciation is True
    assert hasattr(model.mp, "carb_spec_top")
    assert model.mp.carb_constants.pressure_bar == 50.0
    assert model.mp.carb_constants.salinity == 35.0
    assert model.mp.carb_spec_top["DIC"] == pytest.approx(2.345, rel=1e-3)
    assert model.mp.carb_spec_top["pH"] == pytest.approx(7.59, rel=1e-3)
    assert hasattr(model.mp, "beta_FeHS")
    assert model.mp.beta_FeHS == pytest.approx(251.1886, rel=1e-3)


def test_calc_carbonate_constants_vectorized_depth_profile():
    """Verify calc_carbonate_constants supports 1D depth profiles and matches scalar calls."""
    z = np.array([0.0, 100.0, 500.0, 1000.0])  # meters below seafloor
    T_z = np.array([4.0, 7.0, 19.0, 34.0])     # geothermal gradient
    P_z = 50.0 + 1027.0 * 9.80665 * z * 1e-5   # hydrostatic pressure in bar

    const_vec = calc_carbonate_constants(temp_c=T_z, salinity=35.0, pressure_bar=P_z, ph_scale="free")
    assert isinstance(const_vec.K1, np.ndarray) and const_vec.K1.shape == z.shape
    assert isinstance(const_vec.K2, np.ndarray) and const_vec.K2.shape == z.shape
    assert isinstance(const_vec.Ksp_calcite, np.ndarray) and const_vec.Ksp_calcite.shape == z.shape

    for i in range(len(z)):
        c_scalar = calc_carbonate_constants(temp_c=float(T_z[i]), salinity=35.0, pressure_bar=float(P_z[i]), ph_scale="free")
        assert const_vec.K1[i] == pytest.approx(c_scalar.K1, rel=1e-12)
        assert const_vec.K2[i] == pytest.approx(c_scalar.K2, rel=1e-12)
        assert const_vec.Ksp_calcite[i] == pytest.approx(c_scalar.Ksp_calcite, rel=1e-12)

    # Pure isothermal pressure increase must increase calcite solubility Ksp
    const_iso = calc_carbonate_constants(temp_c=4.0, salinity=35.0, pressure_bar=P_z, ph_scale="free")
    assert np.all(np.diff(const_iso.Ksp_calcite) > 0.0)


def test_deep_column_depth_dependent_carbonate_constants(tmp_path: Path):
    """Verify DiageneticModel.setup() computes depth-dependent P(z), T(z), and carbonate constants."""
    from mantis import DiageneticModel

    simplefe_dir = Path(__file__).resolve().parent.parent / "src" / "mantis" / "examples" / "SimpleFe"
    model = DiageneticModel(
        base_dir=tmp_path,
        species=simplefe_dir / "species.py",
        reactions=simplefe_dir / "reactions.py",
        constants=simplefe_dir / "kinetic_constants.py",
        equations=tmp_path / "equations_deep.py",
    )
    model.configure(
        grid_setup=[
            ["0 m", "50 m", "1 m", "5 m"],
            ["50 m", "500 m", "5 m", "25 m"],
        ],
        temp=[4.0, 19.0],
        w="0.14 cm/yr",
        phi=0.8,
    )
    model.setup()

    mp = model.mp
    assert hasattr(mp, "pressure_profile")
    assert isinstance(mp.K1_carb, np.ndarray) and len(mp.K1_carb) == mp.grid_points
    assert isinstance(mp.K2_carb, np.ndarray) and len(mp.K2_carb) == mp.grid_points
    assert isinstance(mp.Ksp_calcite, np.ndarray) and len(mp.Ksp_calcite) == mp.grid_points

    # Top pressure is ~50 bar (SimpleFe surface); bottom pressure at 500 m is ~100 bar
    assert mp.pressure_profile[0] == pytest.approx(50.0, abs=0.5)
    assert mp.pressure_profile[-1] > 95.0
    assert mp.Ksp_calcite[-1] != pytest.approx(mp.Ksp_calcite[0], rel=1e-2)


def test_analytical_carbonate_jacobian_with_depth_arrays(tmp_path: Path):
    """Verify generated compute_chemical_jacobian runs when K1_carb/K2_carb/pK1_carb/pK2_carb are 1D depth arrays."""
    from mantis import DiageneticModel

    simplefe_dir = Path(__file__).resolve().parent.parent / "src" / "mantis" / "examples" / "SimpleFe"
    model = DiageneticModel(
        base_dir=tmp_path,
        species=simplefe_dir / "species.py",
        reactions=simplefe_dir / "reactions.py",
        constants=simplefe_dir / "kinetic_constants.py",
        equations=tmp_path / "equations_jac_vec.py",
    )
    model.configure(
        grid_setup=[["0 m", "100 m", "5 m", "10 m"]],
        temp=[4.0, 19.0],
        w="0.14 cm/yr",
        phi=0.8,
    )
    mp, c, k, species_transport, _z, _d_mol, _fn = model.setup()
    assert isinstance(mp.K1_carb, np.ndarray)
    assert isinstance(mp.pK1_carb, np.ndarray)

    J = mp.reactions_module.compute_chemical_jacobian(c, mp, k, species_transport)
    assert J.shape == (mp.grid_points, len(species_transport), len(species_transport))
    assert np.all(np.isfinite(J))


def test_generic_complexation_arbitrary_metal_carbonate():
    """Verify generic complexation evaluation for an arbitrary metal (Cu) including CO3, HS, and topological order."""
    from mantis.diff_lib import compute_carbonate_speciation, data_container, update_all_species
    from mantis.species_parser import parse_and_validate_species_dict, validate_and_normalize_speciation

    species_raw = {
        "POC": {"phase": "solid", "include": True, "formula": "CH2O", "bc_top": {"Dirichlet": 500.0}},
        "SO4": {"phase": "liquid", "include": True, "formula": "SO4^2-", "bc_top": {"Dirichlet": 28.0}},
        "H2S_tot": {"phase": "liquid", "include": True, "formula": "H2S", "bc_top": {"Dirichlet": 1.0}},
        "Cu_total": {"phase": "mixed", "basis": "porewater", "include": True, "formula": "Cu^2+", "bc_top": {"Dirichlet": 0.01}},
        "DIC": {"phase": "liquid", "include": True, "formula": "DIC", "bc_top": {"Dirichlet": 2.345}},
        "TA": {"phase": "liquid", "include": True, "formula": "TA", "bc_top": {"Dirichlet": 2.40}},
    }
    speciation_raw = {
        "carbonate_system": {"type": "carbonate_system"},
        "sulfide_acid_base": {
            "type": "acid_base",
            "primary": "H2S_tot",
            "constants": {"pKa1": 6.8912},
            "species": {
                "HS": {"formula": "HS-", "fraction": "Ka1 / (Hplus + Ka1)", "include_in_TA": 1.0},
                "H2S": {"formula": "H2S", "fraction": "Hplus / (Hplus + Ka1)"},
            },
        },
        "cu_speciation": {
            "type": "complexation",
            "primary": "Cu_total",
            "constants": {
                "K_Cu_ads": 0.002,
                "beta_CuCO3": 100.0,
                "beta_CuHS": 500.0,
                "beta_CuSO4": 0.05,
            },
            "species": {
                # Deliberately declare Cu_free before Cu_dis to verify topological sorting
                "Cu_free": {
                    "phase": "liquid",
                    "formula": "Cu^2+",
                    "fraction": "cu_dis_frac / (1.0 + beta_CuSO4 * SO4 + beta_CuCO3 * CO3 + beta_CuHS * HS)",
                },
                "Cu_dis": {
                    "phase": "liquid",
                    "formula": "Cu^2+",
                    "fraction": "1.0 / (1.0 + K_Cu_ads * POC * dstopw)",
                },
            },
        },
    }

    species_defs, bc_map, _ = parse_and_validate_species_dict(species_raw, {})
    norm_spec = validate_and_normalize_speciation(speciation_raw, species_defs, bc_map=bc_map)

    c = data_container()
    c.POC = np.array([500.0, 100.0])
    c.SO4 = np.array([28.0, 10.0])
    c.H2S_tot = np.array([0.05, 2.0])
    c.Cu_total = np.array([0.01, 0.02])
    c.DIC = np.array([2.345, 5.0])
    c.TA = np.array([2.40, 5.2])

    mp = data_container()
    mp.is_carbonate = True
    mp.phi = np.array([0.9, 0.8])
    mp.species_defs = species_defs
    mp.speciation = norm_spec
    mp.K1_carb = 10.0 ** (-6.077)
    mp.K2_carb = 10.0 ** (-9.334)
    mp.Kw_carb = 10.0 ** (-14.094)
    mp.rho_sw_carb = 1.028
    mp.water_ionization = True
    for cname, cval in speciation_raw["cu_speciation"]["constants"].items():
        setattr(mp, cname, cval)

    compute_carbonate_speciation(c, mp)
    update_all_species(c, mp)

    dstopw = (1.0 - mp.phi) / mp.phi
    expected_dis_frac = 1.0 / (1.0 + 0.002 * c.POC * dstopw)
    expected_free_frac = expected_dis_frac / (
        1.0 + 0.05 * c.SO4 + 100.0 * c.CO3 + 500.0 * c.HS
    )

    assert np.allclose(mp.cu_dis_frac, expected_dis_frac, rtol=1e-12)
    assert np.allclose(mp.cu_free_frac, expected_free_frac, rtol=1e-12)
    assert np.allclose(c.Cu_dis, c.Cu_total * expected_dis_frac, rtol=1e-12)
    assert np.allclose(c.Cu_free, c.Cu_total * expected_free_frac, rtol=1e-12)


def test_generic_complexation_non_carbonate_fixed_ph(tmp_path: Path):
    """Verify non-carbonate fixed-pH models dynamically evaluate complexation speciation and select numerical Jacobian."""
    from mantis import DiageneticModel

    (tmp_path / "species.py").write_text(
        """
pH = 7.5
species = {
    "H2S_tot": {
        "phase": "liquid",
        "include": True,
        "formula": "H2S",
        "diffusion": {"m0": 10.4, "m1": 0.273},
        "bc_top": {"Dirichlet": 0.1},
    },
    "Cu_total": {
        "phase": "liquid",
        "include": True,
        "formula": "Cu^2+",
        "diffusion": {"m0": 3.5, "m1": 0.15},
        "bc_top": {"Dirichlet": 0.01},
    },
    "Cu_sink": {"phase": "solid", "include": False, "formula": "Cu^2+"},
}
speciation = {
    "sulfide_acid_base": {
        "type": "acid_base",
        "primary": "H2S_tot",
        "constants": {"pKa1": 7.0},
        "species": {
            "HS": {"formula": "HS-", "fraction": "Ka1 / (Hplus + Ka1)"},
            "H2S": {"formula": "H2S", "fraction": "Hplus / (Hplus + Ka1)"},
        },
    },
    "cu_speciation": {
        "type": "complexation",
        "primary": "Cu_total",
        "constants": {"beta_CuHS": 400.0},
        "species": {
            "Cu_free": {
                "phase": "liquid",
                "formula": "Cu^2+",
                "fraction": "1.0 / (1.0 + beta_CuHS * HS)",
            },
        },
    },
}
""",
        encoding="utf-8",
    )
    (tmp_path / "reactions.py").write_text(
        """
reactions = [
    {
        "reaction_name": "cu_loss",
        "reaction": "Cu_free -> Cu_sink",
        "k_value_name": "k_cu",
    },
]
""",
        encoding="utf-8",
    )
    (tmp_path / "kinetic_constants.py").write_text(
        'kinetic_constants = {"k_cu": "1.0 1/year"}\n',
        encoding="utf-8",
    )

    model = DiageneticModel(
        base_dir=tmp_path,
        species=tmp_path / "species.py",
        reactions=tmp_path / "reactions.py",
        constants=tmp_path / "kinetic_constants.py",
        equations=tmp_path / "equations.py",
    )
    model.configure(
        grid_setup=[["0 cm", "10 cm", "1 cm", "1 cm"]],
        temp=10.0,
        salinity=35.0,
        pressure=1.013,
        w="0.1 cm/yr",
        phi=0.8,
    )
    mp, c, k, _sp, _z, _d_mol, rxn_fn = model.setup()

    assert mp.has_dynamic_speciation is True
    assert mp.use_numerical_jacobian is True

    c.H2S_tot.value[:] = 0.5
    c.Cu_total.value[:] = 0.02
    rxn_fn(mp, c, k)

    hs_frac_expected = 10.0 ** (-7.0) / (10.0 ** (-7.5) + 10.0 ** (-7.0))
    expected_cu_free_frac = 1.0 / (1.0 + 400.0 * 0.5 * hs_frac_expected)
    assert np.allclose(mp.cu_free_frac, expected_cu_free_frac, rtol=1e-12)




