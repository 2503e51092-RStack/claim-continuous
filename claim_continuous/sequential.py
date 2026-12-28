"""Lan-DeMets O'Brien-Fleming sequential alpha spending and judge-version lock."""
from __future__ import annotations

import math
from typing import Dict, List

from scipy.stats import norm


def obf_spending(t: float, alpha: float) -> float:
    """Lan-DeMets O'Brien-Fleming cumulative alpha spent by information fraction `t in (0, 1]`."""
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return float(alpha)
    z = float(norm.ppf(1.0 - alpha / 2.0))
    return float(min(alpha, 2.0 * norm.sf(z / math.sqrt(t))))


def pocock_spending(t: float, alpha: float) -> float:
    """Lan-DeMets Pocock-like cumulative alpha spending."""
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return float(alpha)
    return float(alpha * math.log1p((math.e - 1.0) * t))


def alpha_at_look(look: int, n_looks: int, alpha: float, spending: str = "obf") -> float:
    """Incremental alpha available at checkpoint `look` (`1 <= look <= n_looks`)."""
    if n_looks < 1:
        raise ValueError(f"n_looks must be >= 1, got {n_looks}")
    if not (1 <= look <= n_looks):
        raise ValueError(f"look must be in [1, {n_looks}], got {look}")
    if spending == "fixed":
        return float(alpha) if look == n_looks else 0.0
    fn = obf_spending if spending == "obf" else pocock_spending if spending == "pocock" else None
    if fn is None:
        raise ValueError(f"Unsupported spending function: {spending!r}")
    t_prev = (look - 1) / n_looks
    t_curr = look / n_looks
    return max(0.0, float(fn(t_curr, alpha) - fn(t_prev, alpha)))


def plan_looks(n_looks: int, alpha: float, spending: str = "obf") -> List[Dict[str, float]]:
    """Return full sequential spending schedule across `n_looks` equally spaced checkpoints."""
    schedule: List[Dict[str, float]] = []
    cum = 0.0
    for lk in range(1, n_looks + 1):
        inc = alpha_at_look(lk, n_looks, alpha, spending=spending)
        cum += inc
        schedule.append(
            {
                "look": lk,
                "t": round(lk / n_looks, 6),
                "inc_alpha": inc,
                "cum_alpha": cum,
            }
        )
    return schedule


def verify_judge_version(expected_version: str, observed_version: str) -> None:
    """Enforce judge-version lock so sequential spending is invalidated on mid-campaign drift."""
    if str(expected_version) != str(observed_version):
        raise ValueError(
            f"Judge-version lock violated: expected {expected_version!r}, observed {observed_version!r}. "
            "Sequential spending schedule is invalidated."
        )
