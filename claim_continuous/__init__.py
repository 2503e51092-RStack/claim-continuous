"""claim-continuous: Continuous-KPI companion to CLAIM."""
from __future__ import annotations

from .core import ClaimConfig, Disposition, GateResult, validate_preregistered_manifest
from .dispositions import can_stop, disposition
from .guardrail_gate import clopper_pearson_lcb, guardrail_decision
from .margin_gate import bootstrap_lcb, margin_decision, welch_lcb
from .planner import binarization_penalty, power_curve, required_n_continuous
from .sanitizer import ContinuousSanitizer
from .sequential import (
    alpha_at_look,
    brownian_corr,
    exact_obf_fwer,
    obf_spending,
    obf_z_boundaries,
    one_sided_obf_spending,
    plan_looks,
    verify_judge_version,
)

__version__ = "0.1.0"

__all__ = [
    "ClaimConfig",
    "ContinuousSanitizer",
    "Disposition",
    "GateResult",
    "alpha_at_look",
    "binarization_penalty",
    "bootstrap_lcb",
    "brownian_corr",
    "can_stop",
    "clopper_pearson_lcb",
    "disposition",
    "exact_obf_fwer",
    "guardrail_decision",
    "margin_decision",
    "obf_spending",
    "obf_z_boundaries",
    "one_sided_obf_spending",
    "plan_looks",
    "power_curve",
    "required_n_continuous",
    "validate_preregistered_manifest",
    "verify_judge_version",
    "welch_lcb",
]
