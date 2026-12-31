"""Unit tests for generate_equation_system.py (Hoop 1)."""

from pathlib import Path

import pytest

from mantis.generate_equation_system import (
    ReactionSystemValidator,
    build_arg_parser,
)

BASE_DIR = Path(__file__).resolve().parent.parent
EXP_DIR = BASE_DIR / "src" / "mantis" / "examples" / "velde_2016" / "with_isotopes"
SPECIES_FILE = EXP_DIR / "species.py"
CONSTANTS_FILE = EXP_DIR / "kinetic_constants_fast.py"
LIMITERS_FILE = EXP_DIR / "reactions.py"


def test_validator_loading():
    """Verify that validator loads definitions from species.py, constants, and limiters."""
    validator = ReactionSystemValidator(
        species_path=SPECIES_FILE,
        constants_path=CONSTANTS_FILE,
        limiters_path=LIMITERS_FILE,
    )
    assert "SO4" in validator.valid_species
    assert "POC_fast" in validator.valid_species
    assert "Fe2_total" in validator.valid_species
    assert "POC_fast" in validator.valid_constants
    assert "FeS_isp" in validator.valid_constants
    assert "O2_implicit" in validator.valid_limiters
    assert "SO4_implicit" in validator.valid_limiters
    assert "Fe3_diss_red_inhib" in validator.valid_limiters


def test_parse_reaction_species():
    """Test parsing of reaction strings including charges and multi-digit coefficients."""
    r, p = ReactionSystemValidator.parse_reaction_species("2 POC_fast + SO4 -> H2S_tot")
    assert r == [(2.0, "POC_fast"), (1.0, "SO4")]
    assert p == [(1.0, "H2S_tot")]

    r2, p2 = ReactionSystemValidator.parse_reaction_species("4 S0 + 4 H2O -> 3 H2S + SO4 + 2 H+")
    assert r2 == [(4.0, "S0"), (4.0, "H2O")]
    assert p2 == [(3.0, "H2S"), (1.0, "SO4"), (2.0, "H+")]


def test_validation_valid_reaction():
    """Verify that a properly specified reaction passes validation."""
    validator = ReactionSystemValidator(
        species_path=SPECIES_FILE,
        constants_path=CONSTANTS_FILE,
        limiters_path=LIMITERS_FILE,
    )
    rxn = {
        "reaction_name": "sulfate_reduction_fast",
        "reaction": "2 POC_fast + SO4^2- + 2 H+ -> 2 CO2 + H2S_tot + 2 H2O",
        "k_value_name": "POC_fast",
        "limiters": {"SO4": ["O2_inhibit", "SO4_implicit", "Fe3_diss_red_inhib"]},
        "isotope_species": {"SO4": "SO4_S32", "H2S_tot": "H2S_tot_S32"},
    }
    errors = validator.validate_reaction(rxn)
    assert errors == []


def test_validation_catches_unknown_species():
    """Verify that unknown species trigger validation error."""
    validator = ReactionSystemValidator(
        species_path=SPECIES_FILE,
        constants_path=CONSTANTS_FILE,
        limiters_path=LIMITERS_FILE,
    )
    rxn = {
        "reaction_name": "bad_species_rxn",
        "reaction": "Unicorn + SO4 -> H2S_tot",
        "k_value_name": "POC_fast",
    }
    errors = validator.validate_reaction(rxn)
    assert any("Unicorn" in e for e in errors)


def test_validation_catches_unknown_constant():
    """Verify that unknown rate constant triggers validation error."""
    validator = ReactionSystemValidator(
        species_path=SPECIES_FILE,
        constants_path=CONSTANTS_FILE,
        limiters_path=LIMITERS_FILE,
    )
    rxn = {
        "reaction_name": "bad_k_rxn",
        "reaction": "POC_fast + O2 -> CO2 + H2O",
        "k_value_name": "k_magic_constant",
    }
    errors = validator.validate_reaction(rxn)
    assert any("k_magic_constant" in e for e in errors)


def test_validation_catches_unknown_limiter():
    """Verify that unknown limiter triggers validation error."""
    validator = ReactionSystemValidator(
        species_path=SPECIES_FILE,
        constants_path=CONSTANTS_FILE,
        limiters_path=LIMITERS_FILE,
    )
    rxn = {
        "reaction_name": "bad_limiter_rxn",
        "reaction": "POC_fast + O2 -> CO2 + H2O",
        "k_value_name": "POC_fast",
        "limiters": {"O2": "nonexistent_limiter"},
    }
    errors = validator.validate_reaction(rxn)
    assert any("nonexistent_limiter" in e for e in errors)


def test_validation_dynamic_variables():
    """Verify that dynamic variables resolve as valid species in reaction equations."""
    validator = ReactionSystemValidator(
        species_path=SPECIES_FILE,
        constants_path=CONSTANTS_FILE,
        limiters_path=LIMITERS_FILE,
    )
    rxn = {
        "reaction_name": "hs_oxidation_custom",
        "reaction": "HS_custom + 2 O2 -> SO4^2- + H+",
        "k_value_name": "H2S_tot_O2",
        "dynamic_variables": {"HS_custom": "c.H2S_tot * mp.hs_frac"},
    }
    errors = validator.validate_reaction(rxn)
    assert errors == []


def test_cli_help_and_defaults():
    """Verify CLI argument parser configuration."""
    parser = build_arg_parser()
    args = parser.parse_args(["--validate-only"])
    assert args.validate_only is True
    assert args.input == Path("nbk/experiments/chemical_equations_new.py")
    assert args.output == Path("nbk/experiments/equations.py")
    assert args.reactions == Path("nbk/experiments/chemical_equations_new.py")
    assert args.equations == Path("nbk/experiments/equations.py")


def test_cli_new_flags():
    """Verify new CLI flags -r/--reactions, -e/--equations, -k/--kinetic-constants, -l/--limiters."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "-r", "custom_rxn.py",
        "-e", "custom_eq.py",
        "-k", "custom_constants.py",
        "-l", "custom_limiters.py",
        "-s", "custom_species.py",
    ])
    assert args.reactions == Path("custom_rxn.py")
    assert args.equations == Path("custom_eq.py")
    assert args.kinetic_constants == Path("custom_constants.py")
    assert args.limiters == Path("custom_limiters.py")
    assert args.species == Path("custom_species.py")
    # Compatibility properties
    assert args.input == Path("custom_rxn.py")
    assert args.output == Path("custom_eq.py")
    assert args.constants == Path("custom_constants.py")


def test_selective_reaction_inclusion(tmp_path):
    """Verify that only the reactions specified in the reactions file are included in DEFAULT_DIAGENETIC_REACTIONS and Jacobian."""
    from mantis.generate_equation_system import EquationSystemGenerator

    validator = ReactionSystemValidator(
        species_path=SPECIES_FILE,
        constants_path=CONSTANTS_FILE,
        limiters_path=LIMITERS_FILE,
    )
    # Subset with only aerobic respiration fast and hs_oxidation
    reactions = [
        {
            "reaction_name": "aerobic_respiration_fast",
            "reaction": "POC_fast + O2 -> CO2 + H2O",
            "k_value_name": "POC_fast",
            "limiters": {"O2": "O2_implicit"},
        },
        {
            "reaction_name": "hs_oxidation_velde",
            "reaction": "HS + 2 O2 -> SO4^2- + H+",
            "k_value_name": "H2S_tot_O2",
            "dynamic_variables": {"HS": "c.H2S_tot * mp.hs_frac"},
            "limiters": {"O2": "O2_inhibit"},
        },
    ]

    generator = EquationSystemGenerator(reactions=reactions, validator=validator)
    code = generator.generate_code()

    # Verify DEFAULT_DIAGENETIC_REACTIONS contains aerobic_respiration_fast and hs_oxidation_velde
    def_start = code.find("DEFAULT_DIAGENETIC_REACTIONS = [")
    def_end = code.find("DIAGENETIC_REACTIONS = DEFAULT_DIAGENETIC_REACTIONS")
    default_rxns = code[def_start:def_end]
    assert "rxn_aerobic_respiration_fast" in default_rxns
    assert "rxn_hs_oxidation_velde" in default_rxns
    assert "FeS_precipitation_dissolution" not in default_rxns
    assert "dissimilatory_iron_reduction" not in default_rxns
    assert "sulfate_reduction" not in default_rxns

    # Verify Jacobian selectively only includes active reactions
    jac_start = code.find("def compute_chemical_jacobian")
    jacobian_code = code[jac_start:]
    assert "Reaction: aerobic_respiration_fast" in jacobian_code
    assert "Reaction: hs_oxidation_velde" in jacobian_code
    assert "Reaction: dissimilatory_iron_reduction" not in jacobian_code
    assert "Reaction: sulfate_reduction" not in jacobian_code
    assert "Reversible Saturation: FeS_precipitation_dissolution" not in jacobian_code


def test_resolve_and_prepare_equations_timestamp_check(tmp_path, monkeypatch):
    """Verify resolve_and_prepare_equations regenerates on missing equations or outdated mtime."""
    import time

    from mantis.generate_equation_system import resolve_and_prepare_equations

    # Create dummy reaction and support files in tmp_path
    rxn_file = tmp_path / "test_exp_reactions.py"
    eq_file = tmp_path / "test_exp_equations.py"

    rxn_file.write_text(
        'reactions = [\n'
        '    {\n'
        '        "reaction_name": "aerobic_respiration_fast",\n'
        '        "reaction": "POC_fast + O2 -> CO2 + H2O",\n'
        '        "k_value_name": "POC_fast",\n'
        '        "limiters": {"O2": "O2_implicit"},\n'
        '    },\n'
        ']\n',
        encoding="utf-8"
    )

    p_dict = {
        "experiment": "test_exp",
        "reactions": rxn_file,
        "equations": eq_file,
        "kinetic_constants": CONSTANTS_FILE,
        "limiters": LIMITERS_FILE,
        "species": SPECIES_FILE,
    }

    # 1. Equations file doesn't exist -> should generate it
    assert not eq_file.exists()
    eq_mod, r_p, e_p = resolve_and_prepare_equations(p_dict, base_dir=tmp_path)
    assert eq_file.exists()
    assert hasattr(eq_mod, "diagenetic_reactions")
    first_mtime = eq_file.stat().st_mtime

    # 2. Call again without changing reactions file -> should not regenerate (same mtime)
    eq_mod2, _, _ = resolve_and_prepare_equations(p_dict, base_dir=tmp_path)
    assert eq_file.stat().st_mtime == first_mtime

    # 3. Touch reactions file with future timestamp -> should regenerate
    time.sleep(0.05)
    rxn_file.touch()
    new_rxn_mtime = eq_file.stat().st_mtime + 2.0
    import os
    os.utime(rxn_file, (new_rxn_mtime, new_rxn_mtime))

    eq_mod3, _, _ = resolve_and_prepare_equations(p_dict, base_dir=tmp_path)
    assert eq_file.stat().st_mtime > first_mtime


def test_fes2_precipitation_H2S_tot_generation(tmp_path: Path):
    """Verify FeS2_precipitation_H2S_tot is generated in DEFAULT_DIAGENETIC_REACTIONS and Jacobian."""
    from mantis.generate_equation_system import EquationSystemGenerator

    sp_txt = SPECIES_FILE.read_text(encoding="utf-8")
    sp_txt += '\nspecies["FeS2"] = {"phase": "solid", "include": True, "formula": "FeS2", "diffusion": None, "isotopes": {"FeS2_S32": "S"}, "bc_top": {"Robin": 0.0, "d34S": 0.0}}\n'
    sp_file = tmp_path / "species_fes2.py"
    sp_file.write_text(sp_txt, encoding="utf-8")

    validator = ReactionSystemValidator(
        species_path=sp_file,
        constants_path=CONSTANTS_FILE,
        limiters_path=LIMITERS_FILE,
    )
    reactions = [
        {
            "reaction_name": "FeS2_precipitation_H2S_tot",
            "reaction": "1 FeS + 1 HS- + 1 H+ -> 1 FeS2 + 1 H2",
            "k_value_name": "FeS_H2S_tot",
            "dynamic_variables": {"HS": "c.H2S_tot * mp.hs_frac"},
            "isotope_species": {"H2S_tot": "H2S_tot_S32", "FeS": "FeS_S32", "HS": "HS_S32", "FeS2": "FeS2_S32"},
        },
    ]

    generator = EquationSystemGenerator(reactions=reactions, validator=validator)
    code = generator.generate_code()

    # Function defined
    assert "def rxn_FeS2_precipitation_H2S_tot" in code
    # Dispatched in DEFAULT_DIAGENETIC_REACTIONS
    def_start = code.find("DEFAULT_DIAGENETIC_REACTIONS = [")
    def_end = code.find("DIAGENETIC_REACTIONS = DEFAULT_DIAGENETIC_REACTIONS")
    default_rxns = code[def_start:def_end]
    assert "rxn_FeS2_precipitation_H2S_tot" in default_rxns

    # Jacobian included
    jac_start = code.find("def compute_chemical_jacobian")
    jacobian_code = code[jac_start:]
    assert "Reaction: FeS2_precipitation_H2S_tot" in jacobian_code


def test_invalid_reaction_syntax_raises_value_error():
    """Verify that an invalid reaction equation string raises ValueError."""
    from mantis.generate_equation_system import EquationSystemGenerator

    validator = ReactionSystemValidator(
        species_path=SPECIES_FILE,
        constants_path=CONSTANTS_FILE,
        limiters_path=LIMITERS_FILE,
    )
    reactions = [
        {
            "reaction_name": "malformed_reaction",
            "reaction": "POC_fast + Fe2_total == CO2",
            "k_value_name": "POC_fast",
        },
    ]

    generator = EquationSystemGenerator(reactions=reactions, validator=validator)
    with pytest.raises(ValueError, match="missing '->' delimiter"):
        generator.generate_code()


def test_arbitrary_species_and_reactions_generated(tmp_path: Path):
    """Verify that arbitrary novel species and reactions are classified and generated without error."""
    from mantis.generate_equation_system import EquationSystemGenerator

    sp_txt = SPECIES_FILE.read_text(encoding="utf-8")
    sp_txt += '\nspecies["TOC"] = {"phase": "solid", "include": True, "formula": "CH2O", "diffusion": None, "bc_top": {"Robin": 0.0}}\n'
    sp_txt += 'species["NO3"] = {"phase": "liquid", "include": True, "formula": "NO3-", "diff_coeff_function": "diff_coeff", "diffusion": {"m0": 9.5, "m1": 0.3}, "bc_top": {"Dirichlet": 0.0}}\n'
    sp_file = tmp_path / "species_custom.py"
    sp_file.write_text(sp_txt, encoding="utf-8")

    validator = ReactionSystemValidator(
        species_path=sp_file,
        constants_path=CONSTANTS_FILE,
        limiters_path=LIMITERS_FILE,
    )
    reactions = [
        {
            "reaction_name": "custom_poc_fe3_reaction",
            "reaction": "POC_fast + 4 Fe3 + 8 H+ -> 4 Fe2_total + CO2 + 7 H2O",
            "k_value_name": "POC_fast",
        },
        {
            "reaction_name": "denitrification_custom",
            "reaction": "5 TOC + 4 NO3- + 4 H+ -> 5 CO2 + 2 N2 + 7 H2O",
            "k_value_name": "POC_fast",
        },
    ]

    generator = EquationSystemGenerator(reactions=reactions, validator=validator)
    code = generator.generate_code()
    assert "def rxn_custom_poc_fe3_reaction" in code
    assert "def rxn_denitrification_custom" in code
    assert "rxn_custom_poc_fe3_reaction" in code
    assert "rxn_denitrification_custom" in code
    assert "Reaction: custom_poc_fe3_reaction" in code
    assert "Reaction: denitrification_custom" in code


def test_arbitrary_reaction_name_classified_and_generated():
    """Verify that reaction names are arbitrary and reactions are classified by stoichiometry."""
    from mantis.generate_equation_system import EquationSystemGenerator

    validator = ReactionSystemValidator(
        species_path=SPECIES_FILE,
        constants_path=CONSTANTS_FILE,
        limiters_path=LIMITERS_FILE,
    )
    reactions = [
        {
            "reaction_name": "my_arbitrary_fe3_reduction_name",
            "reaction": "POC_fast + 4 Fe3 + 8 H+ -> 4 Fe2_total + CO2 + 7 H2O",
            "k_value_name": "POC_fast",
        },
    ]

    generator = EquationSystemGenerator(reactions=reactions, validator=validator)
    code = generator.generate_code()
    assert "def rxn_my_arbitrary_fe3_reduction_name" in code
    assert "rxn_my_arbitrary_fe3_reduction_name" in code
    assert "compute_chemical_jacobian" in code
    # Check that Jacobian includes iron reduction derivative terms
    jac_start = code.find("def compute_chemical_jacobian")
    jacobian_code = code[jac_start:]
    assert "Reaction: my_arbitrary_fe3_reduction_name" in jacobian_code


def test_missing_reactions_file_raises_filenotfound(tmp_path):
    """Verify that a missing reactions file immediately raises FileNotFoundError without silent fallback."""
    from mantis.generate_equation_system import resolve_and_prepare_equations

    p_dict = {
        "experiment": "non_existent_experiment",
        "reactions": None,  # Will look for non_existent_experiment_reactions.py
        "equations": None,
        "kinetic_constants": CONSTANTS_FILE,
        "limiters": LIMITERS_FILE,
        "species": SPECIES_FILE,
    }

    with pytest.raises(FileNotFoundError, match="Declarative reactions file not found"):
        resolve_and_prepare_equations(p_dict, base_dir=tmp_path)


def test_isotope_fractionation_auto_explicit_limiter(tmp_path):
    """Verify base implicit limiters in isotope_fractionation auto-convert to explicit form."""
    from mantis.generate_equation_system import EquationSystemGenerator

    rxn_file = tmp_path / "reactions.py"
    rxn_file.write_text(
        '''
limiters = {
    "SO4": "1.0 / (c.SO4 + K_SO4)",
    "SO4_alpha": "1.0 / (c.SO4 + K_SO4_alpha)",
}
reactions = [
    {
        "reaction_name": "sulfate_reduction_fast",
        "reaction": "2 POC_fast + SO4^2- + 2 H+ -> 2 CO2 + H2S_tot + 2 H2O",
        "k_value_name": "POC_fast",
        "limiters": ["SO4"],
        "isotope_fractionation": {
            "SO4_S32 to H2S_tot_S32": ["msr_alpha", "SO4_alpha"],
        },
    },
]
''',
        encoding="utf-8",
    )

    validator = ReactionSystemValidator(
        species_path=SPECIES_FILE,
        constants_path=CONSTANTS_FILE,
        reactions_path=rxn_file,
    )
    reactions = [
        {
            "reaction_name": "sulfate_reduction_fast",
            "reaction": "2 POC_fast + SO4^2- + 2 H+ -> 2 CO2 + H2S_tot + 2 H2O",
            "k_value_name": "POC_fast",
            "limiters": ["SO4"],
            "isotope_fractionation": {
                "SO4_S32 to H2S_tot_S32": ["msr_alpha", "SO4_alpha"],
            },
        },
    ]
    assert validator.validate_reactions(reactions) == []

    # Undefined isotope fractionation limiter must fail validation
    bad_reactions = [
        {
            "reaction_name": "sulfate_reduction_fast",
            "reaction": "2 POC_fast + SO4^2- + 2 H+ -> 2 CO2 + H2S_tot + 2 H2O",
            "k_value_name": "POC_fast",
            "limiters": ["SO4"],
            "isotope_fractionation": {
                "SO4_S32 to H2S_tot_S32": ["msr_alpha", "NONEXISTENT_LIM"],
            },
        },
    ]
    errs = validator.validate_reactions(bad_reactions)
    assert any("NONEXISTENT_LIM" in e for e in errs)

    generator = EquationSystemGenerator(reactions=reactions, validator=validator)
    code = generator.generate_code()

    # get_limiters derives SO4_alpha_explicit from the base implicit limiter
    assert 'K_SO4_alpha = getattr(mp, "K_SO4_alpha")' in code
    assert 'limiters["SO4_alpha_explicit"] = (c.SO4) * _l_SO4_alpha' in code
    # Reaction function looks up _explicit first
    assert 'lim.get("SO4_alpha_explicit", lim.get("SO4_alpha", 1.0))' in code
    # No reaction_parameters emitted
    assert "reaction_parameters" not in code
    assert "fractionation_factors" not in code


def test_isotope_fractionation_optional_limiter(tmp_path):
    """Verify isotope_fractionation works when the optional limiter is omitted."""
    from mantis.generate_equation_system import EquationSystemGenerator

    rxn_file = tmp_path / "reactions_no_lim.py"
    rxn_file.write_text(
        '''
limiters = {
    "SO4": "1.0 / (c.SO4 + K_SO4)",
}
reactions = [
    {
        "reaction_name": "sulfate_reduction_list",
        "reaction": "2 POC_fast + SO4^2- + 2 H+ -> 2 CO2 + H2S_tot + 2 H2O",
        "k_value_name": "POC_fast",
        "limiters": ["SO4"],
        "isotope_fractionation": {
            "SO4_S32 to H2S_tot_S32": ["msr_alpha"],
        },
    },
    {
        "reaction_name": "sulfate_reduction_str",
        "reaction": "2 POC_slow + SO4^2- + 2 H+ -> 2 CO2 + H2S_tot + 2 H2O",
        "k_value_name": "POC_slow",
        "limiters": ["SO4"],
        "isotope_fractionation": {
            "SO4_S32 to H2S_tot_S32": "msr_alpha",
        },
    },
]
''',
        encoding="utf-8",
    )

    validator = ReactionSystemValidator(
        species_path=SPECIES_FILE,
        constants_path=CONSTANTS_FILE,
        reactions_path=rxn_file,
    )
    reactions = [
        {
            "reaction_name": "sulfate_reduction_list",
            "reaction": "2 POC_fast + SO4^2- + 2 H+ -> 2 CO2 + H2S_tot + 2 H2O",
            "k_value_name": "POC_fast",
            "limiters": ["SO4"],
            "isotope_fractionation": {
                "SO4_S32 to H2S_tot_S32": ["msr_alpha"],
            },
        },
        {
            "reaction_name": "sulfate_reduction_str",
            "reaction": "2 POC_slow + SO4^2- + 2 H+ -> 2 CO2 + H2S_tot + 2 H2O",
            "k_value_name": "POC_slow",
            "limiters": ["SO4"],
            "isotope_fractionation": {
                "SO4_S32 to H2S_tot_S32": "msr_alpha",
            },
        },
    ]
    assert validator.validate_reactions(reactions) == []

    generator = EquationSystemGenerator(reactions=reactions, validator=validator)
    code = generator.generate_code()
    compile(code, "<generated>", "exec")
    assert 'getattr(mp, "msr_alpha", 1.0)' in code


def test_zero_order_reaction_rate_independent_of_reactant(tmp_path):
    """Verify reaction_order=0 generates rate_master = k * limiters without multiplying by master reactant."""
    from mantis.diff_lib import data_container
    from mantis.generate_equation_system import EquationSystemGenerator

    luff_dir = BASE_DIR / "src" / "mantis" / "examples" / "Luff_and_Wallmann_2003"
    rxn_file = tmp_path / "reactions_calcite.py"
    rxn_file.write_text(
        'limiters = {"calcite_precip_limiter": "np.maximum((c.Ca2 * c.CO3) / np.maximum(mp.Ksp_calcite, 1e-30) - 1.0, 0.0)"}\nreactions = []\n',
        encoding="utf-8",
    )
    validator = ReactionSystemValidator(
        species_path=luff_dir / "species.py",
        constants_path=luff_dir / "kinetic_constants.py",
        reactions_path=rxn_file,
    )
    reactions = [
        {
            "reaction_name": "calcite_precipitation",
            "reaction": "Ca^2+ + CO3^2- -> Calcite",
            "k_value_name": "k_calcite_precip",
            "limiters": ["calcite_precip_limiter"],
            "reaction_order": 0,
        }
    ]
    assert validator.validate_reactions(reactions) == []

    generator = EquationSystemGenerator(reactions=reactions, validator=validator)
    code = generator.generate_code()
    ns: dict = {}
    exec(compile(code, "<generated_zero_order>", "exec"), ns)

    def _run_at_ca(ca_val: float) -> float:
        c = data_container({
            "Ca2": __import__("numpy").array([ca_val]),
            "DIC": __import__("numpy").array([10.0]),
            "TA": __import__("numpy").array([20.0]),
            "Calcite": __import__("numpy").array([0.0]),
            "CO3": __import__("numpy").array([2.0]),
        })
        mp = data_container({
            "phi": __import__("numpy").array([0.8]),
            "Ksp_calcite": 0.5,
            "species_list": ["Ca2", "DIC", "TA", "Calcite"],
        })
        k = data_container({"k_calcite_precip": 4.0})
        # Use fixed limiter value so only direct Ca2 multiplication would differ
        lim = {"calcite_precip_limiter": __import__("numpy").array([2.5])}
        _, rates = ns["diagenetic_reactions"](mp, c, k, lim=lim)
        return float(rates["Calcite"][0])

    rate_low_ca = _run_at_ca(2.0)
    rate_high_ca = _run_at_ca(10.0)
    expected = 0.8 * 4.0 * 2.5
    assert rate_low_ca == pytest.approx(expected)
    assert rate_high_ca == pytest.approx(expected)


def test_product_only_isotope_does_not_emit_empty_if_block(tmp_path: Path):
    """Regression: a reaction whose product has isotopes but reactants do not must still compile."""
    from mantis.generate_equation_system import EquationSystemGenerator

    sp_file = tmp_path / "species.py"
    sp_file.write_text(
        """
pH = 7.5
isotope_standards = {
    "d34S": {"element": "S", "standard": "VCDT", "ratio": 0.044162589, "unit": "mUr"},
}
species = {
    "O2": {"phase": "liquid", "include": True, "formula": "O2", "bc_top": {"Dirichlet": 0.2}},
    "SO4": {
        "phase": "liquid",
        "include": True,
        "formula": "SO4^2-",
        "isotopes": {"SO4_S32": "S"},
        "bc_top": {"Dirichlet": 28.0, "d34S": 21.0},
    },
    "Fe3": {"phase": "solid", "include": True, "formula": "FeOOH", "bc_top": {"Robin": 0.0}},
    "FeS": {"phase": "solid", "include": True, "formula": "FeS", "bc_top": {"Robin": 0.0}},
}
""",
        encoding="utf-8",
    )
    k_file = tmp_path / "constants.py"
    k_file.write_text('kinetic_constants = {"FeS_O2": "1e7 cm^3/(umol*year)"}\n', encoding="utf-8")

    validator = ReactionSystemValidator(species_path=sp_file, constants_path=k_file)
    reactions = [
        {
            "reaction_name": "FeS_oxidation",
            "reaction": "4 FeS + 9 O2 + 6 H2O -> 4 Fe3 + 4 SO4^2- + 8 H+",
            "k_value_name": "FeS_O2",
        },
    ]
    code = EquationSystemGenerator(reactions=reactions, validator=validator).generate_code()
    compile(code, "<generated_product_only_iso>", "exec")
    assert 'if getattr(mp, "isotopes", False):' not in code


def test_get_element_stoichiometry_infers_from_formula_and_honors_override():
    """Verify species-agnostic element stoichiometry resolution from formulas and explicit overrides."""
    from mantis.chemistry import get_element_stoichiometry

    assert get_element_stoichiometry({"formula": "FeS2"}, "S") == pytest.approx(2.0)
    assert get_element_stoichiometry({"formula": "FeS2"}, "Fe") == pytest.approx(1.0)
    assert get_element_stoichiometry({"formula": "Fe3O4"}, "Fe") == pytest.approx(3.0)
    assert get_element_stoichiometry({"formula": "Fe3O4"}, "O") == pytest.approx(4.0)
    assert get_element_stoichiometry({"formula": "S2O3^2-"}, "S") == pytest.approx(2.0)
    assert get_element_stoichiometry({"formula": "FeS2", "stoichiometry": 3.0}, "S") == pytest.approx(3.0)
    assert get_element_stoichiometry({"formula": "SO4^2-", "stoichiometry": {"S": 1.0, "O": 4.0}}, "O") == pytest.approx(4.0)
    assert get_element_stoichiometry({}, "S") == pytest.approx(1.0)


def test_multipool_isotope_mixing_and_jacobian(tmp_path: Path):
    """Verify two-pool isotope reaction (FeS + HS- + H+ -> FeS2 + H2) conserves 32S, mixes 50/50, and matches FD Jacobian."""
    import numpy as np

    from mantis.diff_lib import data_container, get_delta, get_l_mass
    from mantis.generate_equation_system import EquationSystemGenerator

    sp_file = tmp_path / "species.py"
    sp_file.write_text(
        """
pH = 7.5
isotope_standards = {
    "d34S": {"element": "S", "standard": "VCDT", "ratio": 0.044162589, "unit": "mUr"},
}
species = {
    "H2S_tot": {
        "phase": "liquid",
        "include": True,
        "formula": "H2S",
        "isotopes": {"H2S_S32": "S"},
        "bc_top": {"Dirichlet": 0.0},
    },
    "FeS": {
        "phase": "solid",
        "include": True,
        "formula": "FeS",
        "isotopes": {"FeS_S32": "S"},
        "bc_top": {"Robin": 0.0},
    },
    "FeS2": {
        "phase": "solid",
        "include": True,
        "formula": "FeS2",
        "isotopes": {"FeS2_S32": "S"},
        "bc_top": {"Robin": 0.0},
    },
}
speciation = {
    "sulfide_acid_base": {
        "type": "acid_base",
        "primary": "H2S_tot",
        "constants": {"pKa1": -99.0},
        "species": {
            "HS": {"phase": "liquid", "formula": "HS-", "fraction": "1.0", "include_in_TA": 1.0},
            "H2S": {"phase": "liquid", "formula": "H2S", "fraction": "0.0"},
        },
    },
}
""",
        encoding="utf-8",
    )
    k_file = tmp_path / "constants.py"
    k_file.write_text('kinetic_constants = {"FeS2_HS": "1.0 l/(mol * s)"}\n', encoding="utf-8")

    validator = ReactionSystemValidator(species_path=sp_file, constants_path=k_file)
    reactions = [
        {
            "reaction_name": "Pyrite_precipitation",
            "reaction": "FeS + HS- + H+ -> FeS2 + H2",
            "k_value_name": "FeS2_HS",
        },
    ]
    code = EquationSystemGenerator(reactions=reactions, validator=validator).generate_code()
    ns: dict = {}
    exec(compile(code, "<generated_multipool>", "exec"), ns)

    vcdt = 0.044162589
    c_fes = np.array([2.5, 4.0])
    c_h2s = np.array([1.2, 0.8])
    c_fes2 = np.array([0.5, 1.0])
    # Distinct isotope deltas: FeS at -10 mUr, H2S_tot at -30 mUr
    c_fes_32 = get_l_mass(c_fes, -10.0, vcdt)
    c_h2s_32 = get_l_mass(c_h2s, -30.0, vcdt)
    c_fes2_32 = get_l_mass(2.0 * c_fes2, -20.0, vcdt)

    sp_order = ["H2S_tot", "FeS", "FeS2", "H2S_S32", "FeS_S32", "FeS2_S32"]
    mp = data_container({
        "phi": np.array([0.8, 0.7]),
        "hs_frac": np.array([0.75, 0.5]),
        "isotopes": True,
        "species_list": sp_order,
    })
    k = data_container({"FeS2_HS": 3.5})

    def _eval_rates(vec_map: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        c_obj = data_container(vec_map)
        _, rates = ns["diagenetic_reactions"](mp, c_obj, k, lim={})
        return {sp: np.asarray(rates[sp], dtype=np.float64) for sp in sp_order}

    base_map = {
        "H2S_tot": c_h2s,
        "FeS": c_fes,
        "FeS2": c_fes2,
        "H2S_S32": c_h2s_32,
        "FeS_S32": c_fes_32,
        "FeS2_S32": c_fes2_32,
    }
    rates = _eval_rates(base_map)

    # 1. Exact bulk mass balance and 32S atomic conservation
    assert np.allclose(rates["FeS"], -rates["FeS2"])
    assert np.allclose(rates["H2S_tot"], -rates["FeS2"])
    assert np.allclose(rates["FeS_S32"] + rates["H2S_S32"] + rates["FeS2_S32"], 0.0, atol=1e-14)

    # 2. Newly formed FeS2 carries the exact 50/50 isotopic mix of FeS (-10 mUr) and H2S (-30 mUr)
    d34_product = get_delta(2.0 * rates["FeS2"], rates["FeS2_S32"], vcdt)
    expected_mix = get_delta(
        np.array([2.0]),
        np.array([get_l_mass(1.0, -10.0, vcdt) + get_l_mass(1.0, -30.0, vcdt)]),
        vcdt,
    )[0]
    assert np.allclose(d34_product, expected_mix, rtol=1e-12, atol=1e-12)

    # 3. Analytical Jacobian matches finite-difference Jacobian to machine precision
    J_ana = ns["compute_chemical_jacobian"](base_map, mp, k, sp_order)
    eps = 1e-7
    J_fd = np.zeros_like(J_ana)
    for j_idx, sp_j in enumerate(sp_order):
        pert = {k_sp: v.copy() for k_sp, v in base_map.items()}
        pert[sp_j] = pert[sp_j] + eps
        r_plus = _eval_rates(pert)
        for i_idx, sp_i in enumerate(sp_order):
            J_fd[:, i_idx, j_idx] = (r_plus[sp_i] - rates[sp_i]) / eps
    assert np.allclose(J_ana, J_fd, rtol=1e-6, atol=1e-9)


def test_multiatom_reactant_isotope_conservation_and_jacobian(tmp_path: Path):
    """Verify multi-atom reactant (4 FeS2 + 15 O2 + 14 H2O -> 4 Fe3 + 8 SO4^2- + 16 H+) conserves 32S and matches FD Jacobian."""
    import numpy as np

    from mantis.diff_lib import data_container, get_delta, get_l_mass
    from mantis.generate_equation_system import EquationSystemGenerator

    sp_file = tmp_path / "species.py"
    sp_file.write_text(
        """
pH = 7.5
isotope_standards = {
    "d34S": {"element": "S", "standard": "VCDT", "ratio": 0.044162589, "unit": "mUr"},
}
species = {
    "O2": {"phase": "liquid", "include": True, "formula": "O2", "bc_top": {"Dirichlet": 0.2}},
    "SO4": {
        "phase": "liquid",
        "include": True,
        "formula": "SO4^2-",
        "isotopes": {"SO4_S32": "S"},
        "bc_top": {"Dirichlet": 28.0, "d34S": 21.0},
    },
    "Fe3": {"phase": "solid", "include": True, "formula": "Fe(OH)3", "bc_top": {"Robin": 0.0}},
    "FeS2": {
        "phase": "solid",
        "include": True,
        "formula": "FeS2",
        "isotopes": {"FeS2_S32": "S"},
        "bc_top": {"Robin": 0.0},
    },
}
""",
        encoding="utf-8",
    )
    k_file = tmp_path / "constants.py"
    k_file.write_text('kinetic_constants = {"FeS2_O2": "2.0 l/(mol * s)"}\n', encoding="utf-8")

    validator = ReactionSystemValidator(species_path=sp_file, constants_path=k_file)
    reactions = [
        {
            "reaction_name": "FeS2_oxidation",
            "reaction": "4 FeS2 + 15 O2 + 14 H2O -> 4 Fe3 + 8 SO4^2- + 16 H+",
            "k_value_name": "FeS2_O2",
        },
    ]
    code = EquationSystemGenerator(reactions=reactions, validator=validator).generate_code()
    ns: dict = {}
    exec(compile(code, "<generated_multiatom>", "exec"), ns)

    vcdt = 0.044162589
    c_fes2 = np.array([3.0, 1.5])
    c_o2 = np.array([0.2, 0.1])
    c_so4 = np.array([28.0, 25.0])
    c_fe3 = np.array([1.0, 1.0])
    c_fes2_32 = get_l_mass(2.0 * c_fes2, -25.0, vcdt)
    c_so4_32 = get_l_mass(c_so4, 21.0, vcdt)

    sp_order = ["O2", "SO4", "Fe3", "FeS2", "SO4_S32", "FeS2_S32"]
    mp = data_container({
        "phi": np.array([0.8, 0.7]),
        "isotopes": True,
        "species_list": sp_order,
    })
    k = data_container({"FeS2_O2": 2.0})

    def _eval_rates(vec_map: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        c_obj = data_container(vec_map)
        _, rates = ns["diagenetic_reactions"](mp, c_obj, k, lim={})
        return {sp: np.asarray(rates[sp], dtype=np.float64) for sp in sp_order}

    base_map = {
        "O2": c_o2,
        "SO4": c_so4,
        "Fe3": c_fe3,
        "FeS2": c_fes2,
        "SO4_S32": c_so4_32,
        "FeS2_S32": c_fes2_32,
    }
    rates = _eval_rates(base_map)

    # Exact sulfur mass and 32S atomic conservation (2 mol S per mol FeS2 -> 8 mol SO4 per 4 mol FeS2)
    assert np.allclose(rates["SO4"], -2.0 * rates["FeS2"])
    assert np.allclose(rates["FeS2_S32"] + rates["SO4_S32"], 0.0, atol=1e-14)
    # Produced SO4 carries the exact -25 mUr signature of FeS2
    d34_prod_so4 = get_delta(rates["SO4"], rates["SO4_S32"], vcdt)
    assert np.allclose(d34_prod_so4, -25.0, rtol=1e-12, atol=1e-12)

    # Analytical Jacobian matches FD Jacobian (even with c_FeS2_S32 / c_FeS2 ~ 1.91 > 1.5!)
    J_ana = ns["compute_chemical_jacobian"](base_map, mp, k, sp_order)
    eps = 1e-7
    J_fd = np.zeros_like(J_ana)
    for j_idx, sp_j in enumerate(sp_order):
        pert = {k_sp: v.copy() for k_sp, v in base_map.items()}
        pert[sp_j] = pert[sp_j] + eps
        r_plus = _eval_rates(pert)
        for i_idx, sp_i in enumerate(sp_order):
            J_fd[:, i_idx, j_idx] = (r_plus[sp_i] - rates[sp_i]) / eps
    assert np.allclose(J_ana, J_fd, rtol=1e-6, atol=1e-9)


def test_validation_catches_missing_k_value_name():
    """Verify that omitting k_value_name fails validation instead of generating None."""
    validator = ReactionSystemValidator(
        species_path=SPECIES_FILE,
        constants_path=CONSTANTS_FILE,
        limiters_path=LIMITERS_FILE,
    )
    rxn = {
        "reaction_name": "missing_k_rxn",
        "reaction": "POC_fast + O2 -> CO2 + H2O",
    }
    errors = validator.validate_reaction(rxn)
    assert any("k_value_name" in e for e in errors)


def test_validation_catches_unknown_isotope_alpha_constant():
    """Verify that undefined alpha constants in isotope_fractionation fail validation."""
    validator = ReactionSystemValidator(
        species_path=SPECIES_FILE,
        constants_path=CONSTANTS_FILE,
        limiters_path=LIMITERS_FILE,
    )
    rxn = {
        "reaction_name": "bad_alpha_rxn",
        "reaction": "2 POC_fast + SO4^2- + 2 H+ -> 2 CO2 + H2S_tot + 2 H2O",
        "k_value_name": "POC_fast",
        "isotope_fractionation": {"SO4_S32 to H2S_tot_S32": ["nonexistent_alpha"]},
    }
    errors = validator.validate_reaction(rxn)
    assert any("nonexistent_alpha" in e for e in errors)


def test_validation_catches_duplicate_reaction_names():
    """Verify that duplicate reaction_name entries fail validation."""
    validator = ReactionSystemValidator(
        species_path=SPECIES_FILE,
        constants_path=CONSTANTS_FILE,
        limiters_path=LIMITERS_FILE,
    )
    rxns = [
        {
            "reaction_name": "dup_rxn",
            "reaction": "POC_fast + O2 -> CO2 + H2O",
            "k_value_name": "POC_fast",
        },
        {
            "reaction_name": "dup_rxn",
            "reaction": "POC_slow + O2 -> CO2 + H2O",
            "k_value_name": "POC_slow",
        },
    ]
    errors = validator.validate_reactions(rxns)
    assert any("Duplicate reaction_name" in e for e in errors)


def test_validation_catches_missing_limiter_constant(tmp_path: Path):
    """Missing/mistyped K_* constant in a referenced limiter must fail validation."""
    rxn_file = tmp_path / "reactions.py"
    rxn_file.write_text(
        '''
limiters = {
    "S0_stop": "1.0 / (c.H2S_tot + K_H2S_dispro)",
}
reactions = [
    {
        "reaction_name": "aerobic_fast",
        "reaction": "POC_fast + O2 -> CO2 + H2O",
        "k_value_name": "POC_fast",
        "inhibitors": ["S0_stop"],
    },
]
''',
        encoding="utf-8",
    )
    validator = ReactionSystemValidator(
        species_path=SPECIES_FILE,
        constants_path=CONSTANTS_FILE,
        reactions_path=rxn_file,
    )
    rxns = [
        {
            "reaction_name": "aerobic_fast",
            "reaction": "POC_fast + O2 -> CO2 + H2O",
            "k_value_name": "POC_fast",
            "inhibitors": ["S0_stop"],
        },
    ]
    errors = validator.validate_reactions(rxns)
    assert any("K_H2S_dispro" in e for e in errors)


def test_speciation_fraction_typo_raises_name_error():
    """Mistyped constant/variable in speciation fraction expression must raise NameError."""
    import numpy as np

    from mantis.diff_lib import data_container, evaluate_acid_base_speciation

    c = data_container({"H2S_tot": np.array([1.0])})
    mp = data_container({
        "has_dynamic_speciation": True,
        "species_defs": {
            "HS": {
                "phase": "liquid",
                "equilibrium_of": "H2S_tot",
                "fraction": "Ka1_typo / (Hplus + Ka1_typo)",
                "constants": {"Ka1": 1e-7},
            }
        },
        "pH": 7.5,
    })
    with pytest.raises(NameError):
        evaluate_acid_base_speciation(c, mp)


def test_configure_rejects_typos_and_invalid_bioturbation_keys():
    """DiageneticModel.configure must reject close-match typos and unknown bioturbation/bioirrigation keys."""
    from mantis import DiageneticModel

    model = DiageneticModel(
        base_dir=SPECIES_FILE.parent,
        species="species.py",
        reactions="reactions.py",
        constants="kinetic_constants_fast.py",
        experiment="test_cfg_typo",
    )
    with pytest.raises(ValueError, match="bioturbation"):
        model.configure(bioturbations={"BT0": "4 cm^2/yr"})
    with pytest.raises(ValueError, match="bioturbation"):
        model.configure(bioturbation={"bt0": "4 cm^2/yr"})
    with pytest.raises(ValueError, match="bioirrigation"):
        model.configure(bioirrigation={"bi0": "1.0 / yr"})
