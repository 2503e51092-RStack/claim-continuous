import math
import pytest
from scipy.stats import beta

from claim_continuous.guardrail_gate import clopper_pearson_lcb, guardrail_decision


def test_clopper_pearson_matches_beta_ppf():
    lcb = clopper_pearson_lcb(85, 100, alpha=0.02)
    ref = float(beta.ppf(0.02, 85, 16))
    assert math.isclose(lcb, ref, rel_tol=1e-12, abs_tol=1e-12)


def test_clopper_pearson_edge_cases():
    assert clopper_pearson_lcb(0, 100, alpha=0.02) == 0.0
    lcb_full = clopper_pearson_lcb(50, 50, alpha=0.02)
    assert math.isclose(lcb_full, 0.02 ** (1.0 / 50.0), rel_tol=1e-12)


def test_guardrail_decision_threshold_and_discount_trap():
    ok, lcb = guardrail_decision(92, 100, p_floor=0.80, alpha=0.02)
    assert ok is True
    assert lcb >= 0.80

    bad, lcb_bad = guardrail_decision(78, 100, p_floor=0.80, alpha=0.02)
    assert bad is False
    assert lcb_bad < 0.80


def test_guardrail_invalid_inputs():
    with pytest.raises(ValueError):
        clopper_pearson_lcb(101, 100, alpha=0.02)
    with pytest.raises(ValueError):
        clopper_pearson_lcb(10, 0, alpha=0.02)
