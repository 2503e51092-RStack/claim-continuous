"""Lan-DeMets O'Brien-Fleming sequential alpha spending and judge-version lock."""
from __future__ import annotations

import math
from typing import Dict, List

from scipy.stats import norm


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError(f"alpha must be a real number in (0, 0.5), got {alpha!r}")
    af = float(alpha)
    if not math.isfinite(af) or not (0.0 < af < 0.5):
        raise ValueError(f"alpha must be finite and in (0, 0.5), got {alpha!r}")
    return af


def obf_spending(t: float, alpha: float) -> float:
    """Lan-DeMets O'Brien-Fleming cumulative alpha spent by information fraction `t in (0, 1]`.

    Uses the conservative two-sided OBF spending curve capped at `alpha`, so the
    sum of incremental levels across looks satisfies the union bound <= `alpha`.
    """
    af = _validate_alpha(alpha)
    if isinstance(t, bool) or not math.isfinite(float(t)):
        raise ValueError(f"t must be a finite number, got {t!r}")
    tf = float(t)
    if tf <= 0.0:
        return 0.0
    if tf >= 1.0:
        return af
    z = float(norm.ppf(1.0 - af / 2.0))
    return float(min(af, 2.0 * norm.sf(z / math.sqrt(tf))))


def pocock_spending(t: float, alpha: float) -> float:
    """Lan-DeMets Pocock-like cumulative alpha spending."""
    af = _validate_alpha(alpha)
    if isinstance(t, bool) or not math.isfinite(float(t)):
        raise ValueError(f"t must be a finite number, got {t!r}")
    tf = float(t)
    if tf <= 0.0:
        return 0.0
    if tf >= 1.0:
        return af
    return float(af * math.log1p((math.e - 1.0) * tf))


def alpha_at_look(look: int, n_looks: int, alpha: float, spending: str = "obf") -> float:
    """Incremental alpha available at checkpoint `look` (`1 <= look <= n_looks`)."""
    af = _validate_alpha(alpha)
    if isinstance(n_looks, bool) or not isinstance(n_looks, int) or n_looks < 1:
        raise ValueError(f"n_looks must be an integer >= 1, got {n_looks!r}")
    if isinstance(look, bool) or not isinstance(look, int) or not (1 <= look <= n_looks):
        raise ValueError(f"look must be an integer in [1, {n_looks}], got {look!r}")
    if spending == "fixed":
        return af if look == n_looks else 0.0
    fn = obf_spending if spending == "obf" else pocock_spending if spending == "pocock" else None
    if fn is None:
        raise ValueError(f"Unsupported spending function: {spending!r}")
    t_prev = (look - 1) / n_looks
    t_curr = look / n_looks
    return max(0.0, float(fn(t_curr, af) - fn(t_prev, af)))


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
