"""Exact-binomial Clopper-Pearson guardrail gate (blocks discount traps)."""
from __future__ import annotations

from typing import Tuple

from scipy.stats import beta


def clopper_pearson_lcb(k: int, n: int, alpha: float) -> float:
    """Exact one-sided Clopper-Pearson lower confidence bound at level `1 - alpha`."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must satisfy 0 <= k <= n (got k={k}, n={n})")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
    if k == 0:
        return 0.0
    return float(beta.ppf(alpha, k, n - k + 1))


def guardrail_decision(
    k_b: int,
    n_b: int,
    p_floor: float,
    alpha: float,
    family_size: int = 1,
) -> Tuple[bool, float]:
    """Evaluate exact-binomial guardrail `LCB(k_b / n_b) >= p_floor`."""
    if not (0.0 <= p_floor <= 1.0):
        raise ValueError(f"p_floor must be in [0, 1], got {p_floor}")
    if family_size < 1:
        raise ValueError(f"family_size must be >= 1, got {family_size}")
    lcb = clopper_pearson_lcb(k_b, n_b, alpha / family_size)
    return bool(lcb >= p_floor), lcb
