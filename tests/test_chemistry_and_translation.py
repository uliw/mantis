"""Unit and integration tests for chemical formula parsing, canonical reactions, and 3-tier pH UI."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from mantis import DiageneticModel
from mantis.chemistry import (
    build_polyprotic_speciation,
    formula_to_mhchem,
    parse_formula,
    validate_acid_base_family_ta,
)
from mantis.diff_lib import compute_carbonate_speciation, data_container
from mantis.errors import MissingDefinitionError, ReactionParseError, ValidationError
from mantis.reaction_translator import (
    SpeciesChemicalTable,
    parse_reaction_string,
    translate_and_validate_reaction,
)
from mantis.seawater_carbonate import (
    calc_carbonate_constants,
    calc_water_constant,
    solve_carbonate_speciation_from_dic_ph,
    solve_carbonate_speciation_from_ta_dic,
    solve_carbonate_speciation_from_ta_ph,
)
from mantis.species_parser import validate_and_normalize_speciation


# =============================================================================
# 1. Chemical Formula & Ionic Charge Parsing
# =============================================================================


def test_parse_formula_ionic_and_nested_variants():
    """Verify ionic shorthand, polyatomic groups, fractional Redfield formulas, and S0."""
    so4_caret = parse_formula("SO4^2-")
    so4_dbl = parse_formula("SO4--")
    so4_br = parse_formula("SO4[2-]")
    for f in (so4_caret, so4_dbl, so4_br):
        assert f.elements == {"S": 1.0, "O": 4.0}
        assert f.charge == pytest.approx(-2.0)
        assert f.has_explicit_charge is True

    fe2_caret = parse_formula("Fe^2+")
    fe2_compact = parse_formula("Fe2+")
    for f in (fe2_caret, fe2_compact):
        assert f.elements == {"Fe": 1.0}
        assert f.charge == pytest.approx(2.0)
        assert f.has_explicit_charge is True

    boh4 = parse_formula("B(OH)4-")
    assert boh4.elements == {"B": 1.0, "O": 4.0, "H": 4.0}
    assert boh4.charge == pytest.approx(-1.0)

    feoh3 = parse_formula("Fe(OH)3")
    assert feoh3.elements == {"Fe": 1.0, "O": 3.0, "H": 3.0}
    assert feoh3.charge == pytest.approx(0.0)
    assert feoh3.has_explicit_charge is False

    redfield = parse_formula("CH2O(NH3)0.151(H3PO4)0.0094")
    assert redfield.elements["C"] == pytest.approx(1.0)
    assert redfield.elements["H"] == pytest.approx(2.0 + 3 * 0.151 + 3 * 0.0094)
    assert redfield.elements["O"] == pytest.approx(1.0 + 4 * 0.0094)
    assert redfield.elements["N"] == pytest.approx(0.151)
    assert redfield.elements["P"] == pytest.approx(0.0094)
    assert redfield.charge == pytest.approx(0.0)

    s0 = parse_formula("S0")
    assert s0.elements == {"S": 1.0}
    assert s0.charge == pytest.approx(0.0)


def test_parse_formula_rejects_ambiguous_and_conflicting_charges():
    """Verify ambiguous multi-digit charges like CO32- and conflicting explicit charge are rejected."""
    with pytest.raises(ValueError, match="Ambiguous|CO3\\^2-"):
        parse_formula("CO32-")

    ok = parse_formula("SO4^2-", charge=-2.0)
    assert ok.charge == pytest.approx(-2.0)

    with pytest.raises(ValueError, match="Conflicting charge"):
        parse_formula("SO4^2-", charge=0.0)


def test_formula_to_mhchem():
    """Verify mhchem formatting preserves charges and polyatomic counts."""
    assert formula_to_mhchem("SO4^2-") == "SO4^{2-}"
    assert formula_to_mhchem("Fe^2+") == "Fe^{2+}"
    assert formula_to_mhchem("NH4+") == "NH4^+"
    assert formula_to_mhchem("B(OH)4-") == "B(OH)4^-"


# =============================================================================
# 2. Canonical Reaction String Parsing
# =============================================================================


def test_parse_reaction_string_syntax_variants_and_errors():
    """Verify irreversible, reversible, attached coefficients, fractions, and invalid forms."""
    p1 = parse_reaction_string("2POC + SO4^2- + 2 H+ -> 2CO2 + H2S_tot + 2 H2O")
    assert not p1.is_reversible
    assert p1.reactants == [(2.0, "POC"), (1.0, "SO4^2-"), (2.0, "H+")]
    assert p1.products == [(2.0, "CO2"), (1.0, "H2S_tot"), (2.0, "H2O")]

    p2 = parse_reaction_string("Fe2_liq + HS- <-> FeS + H+")
    assert p2.is_reversible
    assert p2.reactants == [(1.0, "Fe2_liq"), (1.0, "HS-")]
    assert p2.products == [(1.0, "FeS"), (1.0, "H+")]

    p3 = parse_reaction_string("H2S + 1/2 O2 -> S0 + H2O")
    assert p3.is_reversible is False
    assert p3.reactants == [(1.0, "H2S"), (0.5, "O2")]

    p4 = parse_reaction_string("Ca^2+ + CO3^2- <=> Calcite")
    assert p4.is_reversible is True

    with pytest.raises(ReactionParseError, match="Put spaces around '\\+'"):
        parse_reaction_string("2POC+SO4^2- -> H2S")

    with pytest.raises(ReactionParseError, match="missing '->' delimiter"):
        parse_reaction_string("POC + O2 = CO2")

    with pytest.raises(ReactionParseError, match="exactly one arrow"):
        parse_reaction_string("A -> B -> C")


# =============================================================================
# 3. Strict Validation & Linear (DIC, TA) Projection Invariance
# =============================================================================


def _velde_like_chem_table(is_carbonate: bool = True, redfield: bool = False) -> SpeciesChemicalTable:
    poc_formula = "CH2O(NH3)0.151(H3PO4)0.0094" if redfield else "CH2O"
    sp: dict = {
        "POC": {"phase": "solid", "include": True, "formula": poc_formula},
        "O2": {"phase": "liquid", "include": True, "formula": "O2"},
        "SO4": {"phase": "liquid", "include": True, "formula": "SO4^2-"},
        "H2S_tot": {"phase": "liquid", "include": True, "formula": "H2S"},
        "Fe3": {"phase": "solid", "include": True, "formula": "FeOOH"},
        "Fe2_total": {"phase": "mixed", "include": True, "formula": "Fe^2+"},
        "FeS": {"phase": "solid", "include": True, "formula": "FeS"},
        "Ca2": {"phase": "liquid", "include": True, "formula": "Ca^2+"},
        "CaCO3": {"phase": "solid", "include": True, "formula": "CaCO3"},
    }
    if is_carbonate:
        sp["DIC"] = {"phase": "liquid", "include": True, "formula": "CO2"}
        sp["TA"] = {"phase": "liquid", "include": True, "formula": "HCO3-"}
    spec: dict = {
        "sulfide_acid_base": {
            "type": "acid_base",
            "primary": "H2S_tot",
            "preset": "sulfide",
        },
        "fe2_partitioning": {
            "type": "partition",
            "primary": "Fe2_total",
            "fractions": {"dissolved": "0.5", "sorbed": "0.5"},
            "species": {
                "Fe2_liq": {"phase": "liquid", "alias_of": "Fe2_total.dissolved"},
                "Fe2_sorbed": {"phase": "solid", "alias_of": "Fe2_total.sorbed"},
            },
        },
    }
    if is_carbonate:
        spec["carbonate_system"] = {
            "type": "carbonate_system",
            "primary": {"dic": "DIC", "ta": "TA"},
            "bc_top": {"DIC": 2.3, "TA": 2.4},
        }
    if redfield:
        sp["NH4_tot"] = {"phase": "liquid", "include": True, "formula": "NH4+"}
        sp["PO4_tot"] = {"phase": "liquid", "include": True, "formula": "H2PO4-"}
        spec["nh4_ab"] = {"type": "acid_base", "primary": "NH4_tot", "preset": "ammonium"}
        spec["po4_ab"] = {"type": "acid_base", "primary": "PO4_tot", "preset": "phosphate"}

    norm_spec = validate_and_normalize_speciation(spec, sp, module_ph=None if is_carbonate else 7.5)
    return SpeciesChemicalTable(sp, norm_spec, is_carbonate=is_carbonate)


def test_projection_invariance_across_canonical_representations():
    """Equivalent canonical forms must project to the exact same (DIC, TA) transport equation."""
    table = _velde_like_chem_table(is_carbonate=True)

    # 1. Three equivalent representations of sulfate reduction -> 2 POC + SO4 -> H2S_tot + 2 DIC + 2 TA
    sr_forms = [
        "2 POC + SO4^2- + 2 H+ -> 2 CO2 + H2S_tot + 2 H2O",
        "2 POC + SO4^2- -> 2 HCO3- + HS- + H+",
        "2 POC + SO4^2- -> 2 HCO3- + H2S",
        "2 POC + SO4^2- -> 2 CO3^2- + H2S + 2 H+",
    ]
    for rxn_str in sr_forms:
        tr = translate_and_validate_reaction(
            {"reaction_name": "sr", "reaction": rxn_str, "k_value_name": "k"}, table
        )
        assert tr.delta_dic == pytest.approx(2.0)
        assert tr.delta_ta == pytest.approx(2.0)
        assert tr.transport_reactants == {"POC": 2.0, "SO4": 1.0}
        assert tr.transport_products == {"H2S_tot": 1.0, "DIC": 2.0, "TA": 2.0}

    # 2. Equivalent forms of dissimilatory iron reduction -> POC + 4 Fe3 -> 4 Fe2_total + DIC + 8 TA
    fe_forms = [
        "POC + 4 Fe3 + 8 H+ -> 4 Fe2_total + CO2 + 7 H2O",
        "POC + 4 Fe3 + 7 H+ -> 4 Fe2_total + HCO3- + 6 H2O",
    ]
    for rxn_str in fe_forms:
        tr = translate_and_validate_reaction(
            {"reaction_name": "dir", "reaction": rxn_str, "k_value_name": "k"}, table
        )
        assert tr.delta_dic == pytest.approx(1.0)
        assert tr.delta_ta == pytest.approx(8.0)

    # 3. Secondary sulfide reactions, FeS precipitation, and calcite dissolution
    tr_hs_ox = translate_and_validate_reaction(
        {"reaction_name": "hs_ox", "reaction": "HS- + 2 O2 -> SO4^2- + H+", "k_value_name": "k"},
        table,
    )
    assert tr_hs_ox.delta_dic == pytest.approx(0.0)
    assert tr_hs_ox.delta_ta == pytest.approx(-2.0)

    tr_fes = translate_and_validate_reaction(
        {"reaction_name": "fes", "reaction": "Fe2_liq + HS- <-> FeS + H+", "k_value_name": "k"},
        table,
    )
    assert tr_fes.is_reversible is True
    assert tr_fes.delta_dic == pytest.approx(0.0)
    assert tr_fes.delta_ta == pytest.approx(-2.0)

    tr_caco3 = translate_and_validate_reaction(
        {"reaction_name": "calc", "reaction": "CaCO3 -> Ca^2+ + CO3^2-", "k_value_name": "k"},
        table,
    )
    assert tr_caco3.delta_dic == pytest.approx(1.0)
    assert tr_caco3.delta_ta == pytest.approx(2.0)


def test_redfield_nutrient_alkalinity_projection():
    """Verify Redfield POC oxidation with NH4+ and H2PO4- products computes exact dTA."""
    table = _velde_like_chem_table(is_carbonate=True, redfield=True)
    tr = translate_and_validate_reaction(
        {
            "reaction_name": "aer_redfield",
            "reaction": "POC + O2 + 0.1416 H+ -> CO2 + 0.151 NH4_tot + 0.0094 PO4_tot + H2O",
            "k_value_name": "k",
        },
        table,
    )
    assert tr.delta_dic == pytest.approx(1.0)
    # Net consumes 0.1416 H+ (+0.1416 TA); NH4_tot (NH4+) has TA=0, PO4_tot (H2PO4-) has TA=0
    assert tr.delta_ta == pytest.approx(0.1416, rel=1e-6)


def test_strict_validation_errors():
    """Verify clean-break rejections for TA/DIC, imbalances, acid-base TA errors, ambiguity, and inert reactants."""
    table = _velde_like_chem_table(is_carbonate=True)

    # 1. Explicit TA / DIC forbidden in reaction strings
    with pytest.raises(ValidationError, match="not allowed in reaction equations"):
        translate_and_validate_reaction(
            {"reaction_name": "legacy", "reaction": "2 POC + SO4 -> H2S_tot + 2 DIC + 2 TA", "k_value_name": "k"},
            table,
        )

    # 2. Element imbalance
    with pytest.raises(ValidationError, match="Elemental mass imbalance"):
        translate_and_validate_reaction(
            {"reaction_name": "bad_elem", "reaction": "POC + O2 -> CO2 + SO4^2-", "k_value_name": "k"},
            table,
        )

    # 3. Charge imbalance
    with pytest.raises(ValidationError, match="Charge imbalance"):
        translate_and_validate_reaction(
            {"reaction_name": "bad_charge", "reaction": "2 POC + SO4^2- -> 2 CO2 + H2S_tot + 2 H2O", "k_value_name": "k"},
            table,
        )

    # 4. H/O (redox) imbalance cannot be hidden by omitting H2O
    with pytest.raises(ValidationError, match="Redox / H-O imbalance|Elemental mass imbalance"):
        translate_and_validate_reaction(
            {"reaction_name": "bad_redox", "reaction": "POC + 0.5 O2 -> CO2", "k_value_name": "k"},
            table,
        )

    # 5. Ambiguous ionic shorthand (Fe^2+ matches Fe2_total, Fe2_liq, Fe2_sorbed)
    with pytest.raises(ValidationError, match="ambiguous"):
        translate_and_validate_reaction(
            {"reaction_name": "ambig", "reaction": "4 Fe^2+ + O2 + 6 H2O -> 4 Fe3 + 8 H+", "k_value_name": "k"},
            table,
        )

    # 6. Untracked built-in inert (N2) forbidden on reactant side
    with pytest.raises(ValidationError, match="Untracked balance species"):
        translate_and_validate_reaction(
            {"reaction_name": "n2_reactant", "reaction": "N2 + O2 -> O2 + N2", "k_value_name": "k"},
            table,
        )

    # 7. Acid-base family include_in_TA + charge consistency check
    bad_formulas = {"HS": parse_formula("HS-"), "H2S": parse_formula("H2S")}
    bad_subs = {
        "HS": {"phase": "liquid", "include_in_TA": 2.0},
        "H2S": {"phase": "liquid"},
    }
    with pytest.raises(ValidationError, match="Inconsistent alkalinity definition"):
        validate_acid_base_family_ta("sulfide_acid_base", bad_subs, bad_formulas, require_consistency=True)


# =============================================================================
# 4. Seawater Kw Water Self-Ionization & Acidic Convergence
# =============================================================================


def test_water_ionization_and_acidic_ta_convergence():
    """Verify Kw thermodynamics, 3-solver roundtrip, and TA <= 0 convergence."""
    const = calc_carbonate_constants(temp_c=10.0, salinity=35.0, pressure_bar=50.0, ph_scale="free")
    kw = calc_water_constant(temp_c=10.0, salinity=35.0, pressure_bar=50.0, ph_scale="free")
    assert const.Kw == pytest.approx(kw, rel=1e-12)
    assert 13.5 < const.pKw < 14.5

    # Roundtrip with water ionization enabled
    s_dp = solve_carbonate_speciation_from_dic_ph(dic=2.3, ph=8.1, const=const, include_water=True)
    s_td = solve_carbonate_speciation_from_ta_dic(ta=s_dp["TA"], dic=2.3, const=const, include_water=True)
    s_tp = solve_carbonate_speciation_from_ta_ph(ta=s_dp["TA"], ph=8.1, const=const, include_water=True)
    assert s_td["pH"] == pytest.approx(8.1, abs=1e-6)
    assert s_tp["DIC"] == pytest.approx(2.3, rel=1e-6)
    assert s_dp["OH"] > 0.0

    # Vectorized compute_carbonate_speciation under negative TA (acidic regime)
    c = data_container({"TA": np.array([-0.5, 0.0, 2.4]), "DIC": np.array([2.0, 2.0, 2.2])})
    mp = data_container({
        "is_carbonate": True,
        "K1_carb": const.K1,
        "K2_carb": const.K2,
        "Kw_carb": const.Kw,
        "rho_sw_carb": const.rho_sw,
        "water_ionization": True,
    })
    compute_carbonate_speciation(c, mp)
    assert np.all(np.isfinite(c.pH))
    assert np.all(c.Hplus > 0.0)
    assert c.pH[0] < 4.5  # TA = -0.5 -> excess H+ ~ 0.5 mol/m^3 -> pH ~ 3.3
    ta_check = c.HCO3 + 2.0 * c.CO3 + c.ta_water
    assert np.allclose(ta_check, c.TA, atol=1e-7)


# =============================================================================
# 5. Acid-Base Presets, 3-Tier pH UI, adjust_omega=False & Isotope Sync
# =============================================================================


def test_polyprotic_helper_and_acid_base_presets():
    """Verify automatic ZLP identification for mono/polyprotic acids and preset expansion."""
    const_po4, subs_po4 = build_polyprotic_speciation(
        ["H3PO4", "H2PO4-", "HPO4^2-", "PO4^3-"],
        [2.1, 6.1, 9.3],
    )
    assert const_po4 == {"pKa1": 2.1, "pKa2": 6.1, "pKa3": 9.3}
    assert subs_po4["H3PO4"]["include_in_TA"] == -1.0
    assert "include_in_TA" not in subs_po4["H2PO4"]
    assert subs_po4["HPO4"]["include_in_TA"] == 1.0
    assert subs_po4["PO4"]["include_in_TA"] == 2.0
    assert "Ka1 * Ka2 * Ka3" in subs_po4["PO4"]["fraction"]

    sp = {
        "H2S_tot": {"phase": "liquid", "include": True, "formula": "H2S"},
        "NH4_tot": {"phase": "liquid", "include": True, "formula": "NH4+"},
        "DIC": {"phase": "liquid", "include": True, "formula": "CO2"},
        "TA": {"phase": "liquid", "include": True, "formula": "HCO3-"},
    }
    raw_spec = {
        "sulfide": {"type": "acid_base", "primary": "H2S_tot", "preset": "sulfide"},
        "ammonium": {"type": "acid_base", "primary": "NH4_tot", "preset": "ammonium", "pKa": 9.25},
        "carb": {
            "type": "carbonate_system",
            "bc_top": {"DIC": 2.3, "TA": 2.4},
            "include_borate": True,
        },
    }
    norm = validate_and_normalize_speciation(raw_spec, sp, isotope_standards=None)
    assert "TBOH4" in sp and sp["TBOH4"].get("_auto_boron") is True
    assert norm["sulfide"]["species"]["HS"]["include_in_TA"] == pytest.approx(1.0)
    assert float(norm["ammonium"]["species"]["NH4"].get("include_in_TA", 0.0)) == pytest.approx(0.0)
    assert norm["ammonium"]["species"]["NH3"]["include_in_TA"] == pytest.approx(1.0)
    assert "CO2" in sp and "HCO3" in sp and "CO3" in sp and "Hplus" in sp and "OH" in sp


def test_three_tier_ph_ui_and_adjust_omega_default(tmp_path: Path):
    """Verify Tier 1 (fixed pH), Tier 2 (dynamic pH without Ca2/CaCO3), Tier 3 (Ca2 optional when adjust_omega=False)."""
    # Tier 2 without Ca2, DIC, TA, Hplus declared manually in species dict
    tier2_dir = tmp_path / "tier2"
    tier2_dir.mkdir()
    (tier2_dir / "species.py").write_text(
        '''
isotope_standards = {
    "d13C": {"element": "C", "standard": "VPDB", "ratio": 0.0112372, "unit": "mUr"},
}
species = {
    "O2": {"phase": "liquid", "include": True, "formula": "O2", "diff_coeff_function": "boudreau_o2", "bc_top": {"Dirichlet": 0.25}, "prefill": True},
    "POC": {"phase": "solid", "include": True, "formula": "CH2O", "diffusion": None, "isotopes": {"POC_C12": "C"}, "bc_top": {"Robin": "100 umol/(cm^2 * yr)", "d13C": -25.0}},
    "DIC": {"phase": "liquid", "include": True, "formula": "CO2", "diff_coeff_function": "diff_coeff", "diffusion": {"m0": 5.06, "m1": 0.278}, "isotopes": {"DIC_C12": "C"}},
}
speciation = {
    "carbonate_system": {
        "type": "carbonate_system",
        "bc_top": {"DIC": 2.2, "pH": 7.6},
        "bc_bot": {"DIC": 5.0, "pH": 7.2},
        "include_borate": True,
    }
}
''',
        encoding="utf-8",
    )
    (tier2_dir / "reactions.py").write_text(
        '''
reactions = [
    {"reaction_name": "aer", "reaction": "POC + O2 -> CO2 + H2O", "k_value_name": "k_poc"},
]
''',
        encoding="utf-8",
    )
    (tier2_dir / "kinetic_constants.py").write_text('kinetic_constants = {"k_poc": "0.1 1/yr"}\n', encoding="utf-8")

    model = DiageneticModel(
        base_dir=tier2_dir,
        species=tier2_dir / "species.py",
        reactions=tier2_dir / "reactions.py",
        constants=tier2_dir / "kinetic_constants.py",
        equations=tier2_dir / "equations.py",
    )
    model.configure(temp=10.0, salinity=35.0, pressure=1.0, isotopes=True)
    mp, _c, _k, species_transport, _z, _d, _fn = model.setup()
    assert mp.is_carbonate is True
    assert mp.adjust_omega is False
    assert "TA" in species_transport
    assert "TA_C12" not in species_transport
    assert "DIC_C12" in species_transport
    assert hasattr(mp, "Ksp_calcite") and hasattr(mp, "Ksp_aragonite")
    assert hasattr(mp, "Kw_carb")
    assert "TBOH4" in species_transport

    # Tier 1 fixed pH via top-level pH = 7.5 (no Hplus dict entry required)
    tier1_dir = tmp_path / "tier1"
    tier1_dir.mkdir()
    (tier1_dir / "species.py").write_text(
        '''
pH = 7.5
species = {
    "H2S_tot": {"phase": "liquid", "include": True, "formula": "H2S", "diff_coeff_function": "diff_coeff", "diffusion": {"m0": 10.4, "m1": 0.273}, "bc_top": {"Dirichlet": 0.0}},
    "O2": {"phase": "liquid", "include": True, "formula": "O2", "diff_coeff_function": "boudreau_o2", "bc_top": {"Dirichlet": 0.25}, "prefill": True},
    "SO4": {"phase": "liquid", "include": True, "formula": "SO4^2-", "diff_coeff_function": "diff_coeff", "diffusion": {"m0": 4.88, "m1": 0.232}, "bc_top": {"Dirichlet": 28.0}, "prefill": True},
}
speciation = {
    "sulfide": {"type": "acid_base", "primary": "H2S_tot", "preset": "sulfide"},
}
''',
        encoding="utf-8",
    )
    (tier1_dir / "reactions.py").write_text(
        '''
reactions = [
    {"reaction_name": "hs_ox", "reaction": "HS- + 2 O2 -> SO4^2- + H+", "k_value_name": "k_ox"},
]
''',
        encoding="utf-8",
    )
    (tier1_dir / "kinetic_constants.py").write_text('kinetic_constants = {"k_ox": "10.0 l/(mmol*yr)"}\n', encoding="utf-8")
    m1 = DiageneticModel(
        base_dir=tier1_dir,
        species=tier1_dir / "species.py",
        reactions=tier1_dir / "reactions.py",
        constants=tier1_dir / "kinetic_constants.py",
        equations=tier1_dir / "equations.py",
    )
    m1.configure(temp=10.0, salinity=35.0, pressure=1.0, isotopes=False)
    mp1, _c1, _k1, sp_tr1, _z1, _d1, _fn1 = m1.setup()
    assert mp1.is_carbonate is False
    assert mp1.pH == pytest.approx(7.5)
    assert "H2S_tot" in sp_tr1 and "SO4" in sp_tr1

    # Tier 3 single-line reversible calcite saturation (<->) with Ksp_calcite
    tier3_dir = tmp_path / "tier3"
    tier3_dir.mkdir()
    (tier3_dir / "species.py").write_text(
        '''
species = {
    "Ca2": {"phase": "liquid", "include": True, "formula": "Ca^2+", "diff_coeff_function": "diff_coeff", "diffusion": {"m0": 4.19, "m1": 0.231}, "bc_top": {"Dirichlet": 10.3}, "prefill": True},
    "Calcite": {"phase": "solid", "include": True, "formula": "CaCO3", "diffusion": None, "bc_top": {"Robin": "20 umol/(cm^2 * yr)"}, "prefill": True},
    "DIC": {"phase": "liquid", "include": True, "formula": "CO2", "diff_coeff_function": "diff_coeff", "diffusion": {"m0": 5.06, "m1": 0.278}},
    "TA": {"phase": "liquid", "include": True, "formula": "HCO3-", "diff_coeff_function": "diff_coeff", "diffusion": "DIC"},
}
speciation = {
    "carbonate_system": {
        "type": "carbonate_system",
        "bc_top": {"DIC": 2.2, "TA": 2.4},
    }
}
''',
        encoding="utf-8",
    )
    (tier3_dir / "reactions.py").write_text(
        '''
reactions = [
    {
        "reaction_name": "calcite_eq",
        "reaction": "Ca^2+ + CO3^2- <-> Calcite",
        "k_value_name": {"precipitation": "k_p", "dissolution": "k_d", "equilibrium": "Ksp_calcite"},
        "smooth_epsilon": 0.0,
    },
]
''',
        encoding="utf-8",
    )
    (tier3_dir / "kinetic_constants.py").write_text('kinetic_constants = {"k_p": "1.0 mmol/(l*yr)", "k_d": "0.5 1/yr"}\n', encoding="utf-8")
    m3 = DiageneticModel(
        base_dir=tier3_dir,
        species=tier3_dir / "species.py",
        reactions=tier3_dir / "reactions.py",
        constants=tier3_dir / "kinetic_constants.py",
        equations=tier3_dir / "equations.py",
    )
    m3.configure(temp=10.0, salinity=35.0, pressure=1.0, isotopes=False)
    mp3, _c3, _k3, _sp3, _z3, _d3, _fn3 = m3.setup()
    eq_code3 = (tier3_dir / "equations.py").read_text(encoding="utf-8")
    assert "rxn_calcite_eq" in eq_code3
    assert "Ksp_calcite" in eq_code3
    assert mp3.adjust_omega is False

    # When adjust_omega=True and Ca2 is missing -> must exit with error
    bad_dir = tmp_path / "bad_omega"
    bad_dir.mkdir()
    (bad_dir / "species.py").write_text(
        '''
species = {
    "O2": {"phase": "liquid", "include": True, "formula": "O2", "diff_coeff_function": "boudreau_o2", "bc_top": {"Dirichlet": 0.25}, "prefill": True},
}
speciation = {
    "carbonate_system": {
        "type": "carbonate_system",
        "bc_top": {"DIC": 2.2, "pH": 7.6},
        "adjust_omega": True,
    }
}
''',
        encoding="utf-8",
    )
    (bad_dir / "reactions.py").write_text("reactions = []\n", encoding="utf-8")
    (bad_dir / "kinetic_constants.py").write_text("kinetic_constants = {}\n", encoding="utf-8")
    bad_model = DiageneticModel(
        base_dir=bad_dir,
        species=bad_dir / "species.py",
        reactions=bad_dir / "reactions.py",
        constants=bad_dir / "kinetic_constants.py",
        equations=bad_dir / "equations.py",
    )
    bad_model.configure(temp=10.0, salinity=35.0, pressure=1.0)
    with pytest.raises(SystemExit):
        bad_model.setup()
