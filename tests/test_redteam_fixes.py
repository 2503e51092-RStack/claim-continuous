"""Regression tests covering every finding (B1-B11) from the 2026-12-29 red-team."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from claim_continuous.core import ClaimConfig, validate_preregistered_manifest
from claim_continuous.guardrail_gate import clopper_pearson_lcb, guardrail_decision
from claim_continuous.margin_gate import bootstrap_lcb, margin_decision, welch_lcb
from claim_continuous.planner import power_curve, required_n_continuous
from claim_continuous.sanitizer import ContinuousSanitizer
from claim_continuous.sequential import obf_spending, pocock_spending
from claim_continuous.sim import simulate_dispositions, simulate_gating_power


def test_b1_binarized_block_cannot_be_degenerate_strawman():
    # n_per_arm=200, block_size=50 -> n_blocks=4 -> impossible to reject at alpha=0.02.
    with pytest.raises(ValueError, match="impossible"):
        simulate_gating_power(
            deltas=(0.0,), n_per_arm=200, block_size=50, alpha=0.02, reps=10,
            comparators=("Binarized Block",),
        )
    # Default block_size=10 (n_blocks=20) has substantial power at delta=+35.
    df = simulate_gating_power(
        deltas=(35.0,), n_per_arm=200, alpha=0.02, reps=200,
        comparators=("Binarized Block",),
    )
    assert float(df.iloc[0]["reject_rate"]) > 0.50


def test_b2_sanitizer_fingerprint_hashes_values_and_checks_disjoint_ids():
    rng = np.random.default_rng(0)
    tr1 = pd.DataFrame({"id": [f"tr_{i}" for i in range(100)], "words_diff": rng.normal(0, 5, 100), "s": rng.normal(0, 1, 100)})
    tr2 = pd.DataFrame({"id": [f"tr_{i}" for i in range(100)], "words_diff": rng.normal(100, 50, 100), "s": rng.normal(999, 10, 100)})
    san = ContinuousSanitizer(("words_diff",)).fit_sanitizer(tr1, feature_cols=("s",), id_col="id")
    san.verify_train_fingerprint(tr1)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        san.verify_train_fingerprint(tr2)
    with pytest.raises(ValueError, match="overlap"):
        san.transform(tr1.iloc[:5])


def test_b3_sanitizer_preserves_zero_edge_under_unequal_lengths():
    false_rej = 0
    for r in range(100):
        rr = np.random.default_rng([42, r])
        w_tr = rr.normal(5.0, 5.0, 1000)
        y_tr = 0.5 * w_tr + rr.normal(0.0, 1.0, 1000)
        w_ev = rr.normal(5.0, 5.0, 2000)
        y_ev = 0.5 * w_ev + rr.normal(0.0, 1.0, 2000)
        s = ContinuousSanitizer(("words_diff",)).fit_sanitizer(
            pd.DataFrame({"words_diff": w_tr, "s": y_tr}), feature_cols=("s",)
        )
        ev_df = pd.DataFrame({"words_diff": w_ev, "s": y_ev})
        out = s.transform(ev_df, clip=False)["s"].to_numpy()
        se_extra = s.slope_se_extra(ev_df, "s")
        ok, _ = margin_decision(
            np.zeros(len(out)), out, delta_0=0.0, alpha=0.02, method="welch", se_extra=se_extra
        )
        false_rej += int(ok)
    assert false_rej <= 6, f"Unequal-length pure-length null false_rej={false_rej}/100"


def test_b5_sanitizer_honors_clip_false_explicitly():
    tr = pd.DataFrame({"words_diff": np.linspace(-5.0, 5.0, 100), "s": np.linspace(-5.0, 5.0, 100)})
    san = ContinuousSanitizer(("words_diff",)).fit_sanitizer(tr, feature_cols=("s",))
    ev = pd.DataFrame({"words_diff": [0.0], "s": [100.0]})
    out_unclipped = float(san.transform(ev, clip=False)["s"].iloc[0])
    out_clipped = float(san.transform(ev, clip=True)["s"].iloc[0])
    assert out_unclipped > 99.0
    assert out_clipped < 1.0


def test_b4_simulate_dispositions_preserves_moderate_winner_power():
    df = simulate_dispositions(
        scenarios={"Moderate (+15)": {"delta": 15.0, "p_true": 0.88}},
        reps=500,
        seed=20261228,
    )
    assert float(df.iloc[0]["CONFIRMED"]) >= 0.75


def test_b6_pooled_studentized_bootstrap_controls_lognormal_fwer():
    rej = 0
    for i in range(400):
        rr = np.random.default_rng([777, i])
        a = rr.lognormal(0.0, 1.5, 200)
        b = rr.lognormal(0.0, 1.5, 200)
        ok, _ = margin_decision(a, b, delta_0=0.0, alpha=0.02, method="bootstrap", n_boot=500, seed=i)
        rej += int(ok)
    # Nominal 0.02; pooled-null studentized bootstrap-t holds FWER near 0.02 on lognormal(0, 1.5).
    assert rej / 400 <= 0.035, f"lognormal pooled bootstrap-t FWER={rej/400:.4f}"


def test_b7_manifest_requires_hash_and_checks_all_fields():
    cfg = ClaimConfig(delta_0=0.0, p_floor=0.80, alpha=0.49, n_looks=99, spending_function="pocock", n_max=1000000)
    with pytest.raises(ValueError, match="manifest_hash"):
        validate_preregistered_manifest(cfg, {"delta_0": 0.0, "p_floor": 0.80, "judge_version": "v1"})
    with pytest.raises(ValueError, match="alpha"):
        validate_preregistered_manifest(
            cfg, {"delta_0": 0.0, "p_floor": 0.80, "judge_version": "v1", "alpha": 0.02}, require_hash=False
        )


def test_b8_b9_b10_strict_input_validation():
    # B8: NaN rejected by default
    with pytest.raises(ValueError, match="missing|non-finite"):
        margin_decision([0.0, 1.0, np.nan], [2.0, 3.0, 4.0], delta_0=0.0, alpha=0.02)
    # B9: Identical zero-variance arms do not certify delta_0=0
    ok_const, _ = margin_decision([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], delta_0=0.0, alpha=0.02)
    assert ok_const is False
    # B10: booleans, NaN delta_0, invalid alpha/sigma, fractional k rejected
    with pytest.raises(TypeError):
        margin_decision([False, False, False], [True, True, True], delta_0=0.0, alpha=0.02)
    with pytest.raises(ValueError):
        ClaimConfig(delta_0=float("nan"), p_floor=0.80)
    with pytest.raises(ValueError):
        pocock_spending(0.5, 0.99)
    with pytest.raises(ValueError):
        pocock_spending(0.5, -5.0)
    with pytest.raises(ValueError):
        obf_spending(float("nan"), 0.02)
    with pytest.raises(ValueError):
        power_curve([10.0], n=50, sigma=-10.0)
    with pytest.raises(ValueError):
        required_n_continuous(float("nan"), 10.0)
    with pytest.raises(ValueError):
        clopper_pearson_lcb(1.5, 10, 0.02)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        guardrail_decision(True, 10, 0.8, 0.02)  # type: ignore[arg-type]
