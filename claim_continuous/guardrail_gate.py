"""Exact-binomial Clopper-Pearson guardrail gate (blocks discount traps)."""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.stats import beta


def _is_strict_int(x: object) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, np.integer))


def _is_finite_real(x: object) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float, np.number)) and math.isfinite(float(x))


def clopper_pearson_lcb(k: int, n: int, alpha: float) -> float:
    """Exact one-sided Clopper-Pearson lower confidence bound at level `1 - alpha`."""
    if not _is_strict_int(n) or int(n) < 1:
        raise ValueError(f"n must be an integer >= 1, got {n!r}")
    if not _is_strict_int(k) or int(k) < 0 or int(k) > int(n):
        raise ValueError(f"k must be an integer satisfying 0 <= k <= n (got k={k!r}, n={n!r})")
    if not _is_finite_real(alpha) or not (0.0 < float(alpha) < 0.5):
        raise ValueError(f"alpha must be a finite number in (0, 0.5), got {alpha!r}")
    ki, ni, af = int(k), int(n), float(alpha)
    if ki == 0:
        return 0.0
    return float(beta.ppf(af, ki, ni - ki + 1))


def guardrail_decision(
    k_b: int,
    n_b: int,
    p_floor: float,
    alpha: float,
    family_size: int = 1,
) -> Tuple[bool, float]:
    """Evaluate exact-binomial guardrail `LCB(k_b / n_b) >= p_floor`."""
    if not _is_finite_real(p_floor) or not (0.0 <= float(p_floor) <= 1.0):
        raise ValueError(f"p_floor must be a finite number in [0, 1], got {p_floor!r}")
    if not _is_finite_real(alpha) or not (0.0 < float(alpha) < 0.5):
        raise ValueError(f"alpha must be a finite number in (0, 0.5), got {alpha!r}")
    if not _is_strict_int(family_size) or int(family_size) < 1:
        raise ValueError(f"family_size must be an integer >= 1, got {family_size!r}")
    lcb = clopper_pearson_lcb(k_b, n_b, float(alpha) / int(family_size))
    return bool(lcb >= float(p_floor)), lcb
