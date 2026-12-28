import math
import numpy as np
import pytest
from scipy.stats import ttest_ind

from claim_continuous.margin_gate import bootstrap_lcb, margin_decision, welch_lcb


def test_welch_lcb_matches_scipy_reference():
    rng = np.random.default_rng(42)
    ya = rng.normal(10.0, 4.0, size=60)
    yb = rng.normal(12.5, 5.5, size=75)
    alpha = 0.02
    lcb = welch_lcb(ya, yb, alpha)
    res = ttest_ind(yb, ya, equal_var=False, alternative="greater")
    ci = res.confidence_interval(confidence_level=1.0 - alpha)
    assert math.isclose(lcb, ci.low, rel_tol=1e-9, abs_tol=1e-9)


def test_bootstrap_lcb_converges_near_welch():
    rng = np.random.default_rng(7)
    ya = rng.normal(0.0, 10.0, size=300)
    yb = rng.normal(5.0, 10.0, size=300)
    w = welch_lcb(ya, yb, alpha=0.02)
    b = bootstrap_lcb(ya, yb, alpha=0.02, n_boot=5000, seed=7)
    assert abs(w - b) < 0.5


def test_margin_gate_null_calibration():
    rng = np.random.default_rng(123)
    reps = 1000
    alpha = 0.02
    passes = 0
    for _ in range(reps):
        ya = rng.normal(0.0, 1.0, size=100)
        yb = rng.normal(0.0, 1.0, size=100)
        ok, _ = margin_decision(ya, yb, delta_0=0.0, alpha=alpha, method="welch")
        passes += int(ok)
    rate = passes / reps
    assert 0.008 <= rate <= 0.038


def test_margin_decision_family_bonferroni():
    rng = np.random.default_rng(9)
    ya = rng.normal(0.0, 5.0, size=80)
    yb = rng.normal(2.0, 5.0, size=80)
    _, lcb1 = margin_decision(ya, yb, delta_0=0.0, alpha=0.02, family_size=1)
    _, lcb4 = margin_decision(ya, yb, delta_0=0.0, alpha=0.02, family_size=4)
    assert lcb4 < lcb1


def test_margin_gate_rejects_tiny_arrays():
    with pytest.raises(ValueError):
        welch_lcb([1.0], [2.0, 3.0], alpha=0.02)
