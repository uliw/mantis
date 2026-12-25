"""Unit tests for DiageneticModel.classify_jacobian_strategy() limiter inspection."""
from types import SimpleNamespace

from mantis.model import DiageneticModel


def _make_stub_model(limiters: dict, reactions: list[dict]) -> DiageneticModel:
    """Create a minimal DiageneticModel instance without running full file setup."""
    m = object.__new__(DiageneticModel)
    m.p_dict = {}
    m.mp = SimpleNamespace(
        species_defs={
            "SO4": {"include": True},
            "CH4": {"include": True},
            "H2S_tot": {"include": True},
            "O2": {"include": True},
            "POC": {"include": True},
        },
        speciation={},
        limiters=limiters,
    )
    m._raw_reactions = reactions
    return m


def test_standard_monod_limiters_keep_analytical_jacobian():
    """Standard Monod limiters and inhibitors retain the analytical Jacobian."""
    m = _make_stub_model(
        limiters={
            "O2": "1.0 / (c.O2 + K_O2)",
            "SO4": "1.0 / (c.SO4 + K_SO4)",
        },
        reactions=[
            {
                "reaction_name": "sulfate_reduction",
                "reaction": "2 POC + SO4^2- -> 2 CO2 + H2S_tot",
                "k_value_name": "k_poc",
                "limiters": ["SO4"],
                "inhibitors": ["O2"],
            }
        ],
    )
    requires_num, _reason = m.classify_jacobian_strategy()
    assert requires_num is False


def test_multispecies_bioenergetic_limiter_enables_numerical_jacobian():
    """Multi-species bioenergetic limiters switch to the numerical Jacobian."""
    m = _make_stub_model(
        limiters={
            "F_T_AOM": (
                "np.maximum(0.0, 1.0 - np.exp("
                "(-30.56 + 8.314e-3 * 278.15 * np.log("
                "(20.0 * np.maximum(c.H2S_tot, 1e-9)) / "
                "(np.maximum(c.CH4, 1e-9) * np.maximum(c.SO4, 1e-9))"
                ") + 15.0) / (8.0 * 8.314e-3 * 278.15)))"
            ),
        },
        reactions=[
            {
                "reaction_name": "AOM",
                "reaction": "CH4 + SO4^2- + 2 H+ -> CO2 + H2S_tot + 2 H2O",
                "k_value_name": "AOM_vmax",
                "limiters": ["F_T_AOM"],
            }
        ],
    )
    requires_num, reason = m.classify_jacobian_strategy()
    assert requires_num is True
    assert "F_T_AOM" in reason


def test_nonlinear_single_species_limiter_enables_numerical_jacobian():
    """Non-linear single-species limiters (e.g. exp) switch to the numerical Jacobian."""
    m = _make_stub_model(
        limiters={
            "O2_exp": "np.exp(-c.O2 / K_O2)",
        },
        reactions=[
            {
                "reaction_name": "anoxic_rxn",
                "reaction": "POC + SO4^2- -> CO2 + H2S_tot",
                "k_value_name": "k_poc",
                "limiters": ["O2_exp"],
            }
        ],
    )
    requires_num, reason = m.classify_jacobian_strategy()
    assert requires_num is True
    assert "exp" in reason


def test_zero_order_reaction_with_species_limiter_enables_numerical_jacobian():
    """Zero-order reactions with species-dependent limiters switch to the numerical Jacobian."""
    m = _make_stub_model(
        limiters={
            "CH4_AOM": "np.maximum(c.CH4, 0.0) / (np.maximum(c.CH4, 0.0) + K_CH4_AOM)",
        },
        reactions=[
            {
                "reaction_name": "AOM",
                "reaction": "CH4 + SO4^2- + 2 H+ -> CO2 + H2S_tot + 2 H2O",
                "k_value_name": "AOM_vmax",
                "reaction_order": 0,
                "limiters": ["CH4_AOM"],
            }
        ],
    )
    requires_num, reason = m.classify_jacobian_strategy()
    assert requires_num is True
    assert "zero-order" in reason


def test_unused_complex_limiter_does_not_trigger_numerical_jacobian():
    """Unused complex limiters do not force the numerical Jacobian."""
    m = _make_stub_model(
        limiters={
            "O2": "1.0 / (c.O2 + K_O2)",
            "unused_F_T": "np.exp(c.CH4 * c.SO4)",
        },
        reactions=[
            {
                "reaction_name": "aerobic",
                "reaction": "POC + O2 -> CO2 + H2O",
                "k_value_name": "k_poc",
                "limiters": ["O2"],
            }
        ],
    )
    requires_num, _reason = m.classify_jacobian_strategy()
    assert requires_num is False


def test_non_monod_single_species_limiter_enables_numerical_jacobian():
    """Non-Monod single-species limiters (e.g. Hill denominator) switch to the numerical Jacobian."""
    m = _make_stub_model(
        limiters={
            "O2_hill": "1.0 / (c.O2**2 + K_O2)",
        },
        reactions=[
            {
                "reaction_name": "aerobic",
                "reaction": "POC + O2 -> CO2 + H2O",
                "k_value_name": "k_poc",
                "limiters": ["O2_hill"],
            }
        ],
    )
    requires_num, reason = m.classify_jacobian_strategy()
    assert requires_num is True
    assert "O2_hill" in reason


def test_external_limiters_file_enables_numerical_jacobian(tmp_path):
    """External limiters.py files force the numerical Jacobian."""
    lim_file = tmp_path / "limiters.py"
    lim_file.write_text("def get_limiters(c, mp):\n    return {}\n", encoding="utf-8")
    m = _make_stub_model(
        limiters={"O2": "1.0 / (c.O2 + K_O2)"},
        reactions=[
            {
                "reaction_name": "aerobic",
                "reaction": "POC + O2 -> CO2 + H2O",
                "k_value_name": "k_poc",
                "limiters": ["O2"],
            }
        ],
    )
    m.limiters_file = lim_file
    requires_num, reason = m.classify_jacobian_strategy()
    assert requires_num is True
    assert "limiters.py" in reason
