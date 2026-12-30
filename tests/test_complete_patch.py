"""Regression tests for the complete AST + Kaggle-audit patch."""
from __future__ import annotations

import ast
import math
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from claim_continuous.planner import required_n_continuous
from claim_continuous.sanitizer import ContinuousSanitizer
from claim_continuous.sequential import exact_obf_fwer, obf_z_boundaries, plan_looks
from claim_continuous.sim import simulate_dispositions

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_exact_obf_boundaries_control_fwer():
    for alpha in (0.02, 0.01):
        for k in (2, 3, 4):
            for mode in ("const_c", "recursive_1s", "recursive_2s"):
                zb = obf_z_boundaries(k, alpha, mode=mode)
                assert len(zb) == k
                assert all(zb[i] > zb[i + 1] for i in range(k - 1))
                fwer = exact_obf_fwer(zb, k)
                assert abs(fwer - alpha) < 1e-4, f"mode={mode}, k={k}, alpha={alpha}, fwer={fwer}"

    # Verify known one-sided recursive OBF boundaries at K=4, alpha=0.02
    zb_rec = obf_z_boundaries(4, 0.02, mode="recursive_1s")
    for got, exp in zip(zb_rec, [4.1075, 2.9059, 2.4009, 2.1276]):
        assert abs(got - exp) < 5e-4

    sched = plan_looks(4, 0.02, spending="obf")
    assert all("z_crit" in row for row in sched)
    assert abs(exact_obf_fwer([r["z_crit"] for r in sched], 4) - 0.02) < 1e-4


def test_sim_dispositions_fixes_false_redesign_and_controls_null():
    df = simulate_dispositions(
        scenarios={
            "Null_p85": {"delta": 0.0, "p_true": 0.85},
            "Null_margin_only": {"delta": 0.0, "p_true": 0.999},
            "Winner": {"delta": 35.0, "p_true": 0.88},
            "Trap": {"delta": -18.0, "p_true": 0.92},
        },
        alpha=0.02,
        n_looks=3,
        p_floor=0.80,
        n_max=600,
        sigma=80.0,
        reps=1000,
        seed=2027,
    ).set_index("scenario")

    assert df.loc["Null_p85", "REDESIGN"] <= 0.005
    assert df.loc["Null_margin_only", "CONFIRMED"] <= 0.032
    assert df.loc["Winner", "CONFIRMED"] >= 0.90
    assert df.loc["Trap", "REDESIGN"] >= 0.15


def test_required_n_unequal_sigmas_and_validation():
    n_eq = required_n_continuous(20.0, 80.0, alpha=0.02, power=0.80)
    n_eq2 = required_n_continuous(20.0, sigma_a=80.0, sigma_b=80.0, alpha=0.02, power=0.80)
    assert math.isclose(n_eq, n_eq2, rel_tol=1e-12)

    n_uneq = required_n_continuous(20.0, sigma_a=60.0, sigma_b=100.0, alpha=0.02, power=0.80)
    assert n_uneq > n_eq

    with pytest.raises(ValueError):
        required_n_continuous(20.0, 80.0, sigma_a=60.0, sigma_b=100.0)
    with pytest.raises(ValueError):
        required_n_continuous(20.0)
    with pytest.raises(ValueError):
        required_n_continuous(20.0, sigma_a=60.0)
    with pytest.raises(ValueError):
        required_n_continuous(20.0, sigma_a=-1.0, sigma_b=100.0)


def test_slope_se_extra_cancels_shared_shift():
    rng = np.random.default_rng(77)
    c_tr = rng.normal(0.0, 5.0, 1000)
    tr = pd.DataFrame({"words_diff": c_tr, "score": 0.5 * c_tr + rng.normal(0.0, 1.0, 1000)})
    san = ContinuousSanitizer(("words_diff",)).fit_sanitizer(tr, feature_cols=("score",))

    df_a = pd.DataFrame({"words_diff": np.full(300, 10.0)})
    df_b_same = pd.DataFrame({"words_diff": np.full(300, 10.0)})
    df_b_diff = pd.DataFrame({"words_diff": np.full(300, 20.0)})

    assert san.slope_se_extra(df_b_same, "score", df_ref=df_a) == 0.0
    assert san.slope_se_extra(df_b_diff, "score", df_ref=df_a) > 0.01


def test_no_rstack_claim_runtime_imports():
    for pf in sorted((ROOT / "claim_continuous").glob("*.py")):
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "claim_core" not in alias.name and "rstack_claim" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "claim_core" not in mod and "rstack_claim" not in mod


def test_table3_script_runs_without_claim_core(tmp_path):
    t3 = tmp_path / "t3.csv"
    meta = tmp_path / "meta.json"
    subprocess.run(
        [sys.executable, str(ROOT / "repro" / "table3_dispositions.py"), "--out", str(t3), "--meta", str(meta), "--reps", "100"],
        check=True,
    )
    assert t3.exists() and meta.exists()


def test_bootstrap_margin_decision_propagates_se_extra():
    from claim_continuous.margin_gate import bootstrap_lcb, margin_decision
    from scipy.stats import norm

    rng = np.random.default_rng(123)
    ya = rng.normal(0.0, 1.0, 100)
    yb = rng.normal(0.2, 1.0, 100)
    diff = float(np.mean(yb) - np.mean(ya))

    ok0, lcb0 = margin_decision(ya, yb, 0.0, 0.02, method="bootstrap", n_boot=1000, seed=5, se_extra=0.0)
    ok1, lcb1 = margin_decision(ya, yb, 0.0, 0.02, method="bootstrap", n_boot=1000, seed=5, se_extra=0.5)
    assert lcb1 < lcb0 - 0.5
    assert isinstance(ok0, bool) and isinstance(ok1, bool)

    # Large se_extra dominates: LCB should match diff - z_{1-alpha} * se_extra closely.
    big_se = 100.0
    lcb_big = bootstrap_lcb(ya, yb, 0.02, n_boot=2000, seed=9, se_extra=big_se)
    exp_big = diff - float(norm.isf(0.02)) * big_se
    assert abs(lcb_big - exp_big) < 10.0

    # Zero-variance eval arms with positive se_extra must still propagate uncertainty.
    za = np.zeros(50)
    zb = np.full(50, 0.5)
    lcb_z = bootstrap_lcb(za, zb, 0.02, n_boot=1000, seed=3, se_extra=0.4)
    assert lcb_z < 0.0

    with pytest.raises(ValueError):
        bootstrap_lcb(ya, yb, 0.02, n_boot=500, se_extra=-0.1)

