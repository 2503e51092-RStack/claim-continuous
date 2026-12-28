import math
import pytest

from claim_continuous.core import ClaimConfig, validate_preregistered_manifest
from claim_continuous.sequential import alpha_at_look, obf_spending, plan_looks, verify_judge_version


def test_obf_spending_boundaries():
    alpha = 0.02
    assert obf_spending(0.0, alpha) == 0.0
    assert math.isclose(obf_spending(1.0, alpha), alpha, rel_tol=1e-12)


def test_obf_early_looks_stricter_than_final_look():
    sched = plan_looks(n_looks=3, alpha=0.02, spending="obf")
    assert len(sched) == 3
    assert sched[0]["inc_alpha"] < sched[1]["inc_alpha"] < sched[2]["inc_alpha"]
    assert math.isclose(sum(s["inc_alpha"] for s in sched), 0.02, rel_tol=1e-12)


def test_single_look_reduces_to_fixed_horizon():
    assert math.isclose(alpha_at_look(1, 1, 0.02, spending="obf"), 0.02, rel_tol=1e-12)


def test_judge_version_lock_and_manifest_validation():
    verify_judge_version("gpt-4o-2026-01", "gpt-4o-2026-01")
    with pytest.raises(ValueError):
        verify_judge_version("gpt-4o-2026-01", "gpt-4o-2026-02")

    cfg = ClaimConfig(delta_0=0.0, p_floor=0.80, judge_version="v1")
    manifest = {"delta_0": 0.0, "p_floor": 0.80, "judge_version": "v1", "manifest_hash": cfg.manifest_hash()}
    validate_preregistered_manifest(cfg, manifest)
    with pytest.raises(ValueError):
        validate_preregistered_manifest(cfg, {**manifest, "delta_0": 5.0})
