"""Sample-size planning, binarization ARE penalty, and power curves for continuous KPIs."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

from scipy.stats import norm


def _is_finite_real(x: object) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x))


def required_n_continuous(delta: float, sigma: float, alpha: float = 0.02, power: float = 0.80) -> float:
    """Two-sample per-arm sample size for one-sided level `alpha` and target `power`."""
    if not _is_finite_real(delta):
        raise ValueError(f"delta must be a finite real number, got {delta!r}")
    if not _is_finite_real(sigma) or float(sigma) <= 0.0:
        raise ValueError(f"sigma must be a finite number > 0, got {sigma!r}")
    if not _is_finite_real(alpha) or not (0.0 < float(alpha) < 0.5):
        raise ValueError(f"alpha must be a finite number in (0, 0.5), got {alpha!r}")
    if not _is_finite_real(power) or not (0.0 < float(power) < 1.0):
        raise ValueError(f"power must be a finite number in (0, 1), got {power!r}")
    if float(delta) <= 0.0:
        return float("inf")
    z_a = float(norm.ppf(1.0 - float(alpha)))
    z_b = float(norm.ppf(float(power)))
    return float(2.0 * (((z_a + z_b) * float(sigma) / float(delta)) ** 2))


def binarization_penalty(n_cont: float, m_blocks: int = 1) -> Dict[str, float]:
    """Compute Gaussian median-split asymptotic relative efficiency (`ARE = 2/pi`).

    Note: `ARE = 2/pi` (traffic penalty `pi/2`) holds strictly for Gaussian data
    binarized at the true median. Skewed, heavy-tailed, or off-median thresholds
    have different efficiency ratios.
    """
    if not _is_finite_real(n_cont) or float(n_cont) < 0.0:
        raise ValueError(f"n_cont must be a finite number >= 0, got {n_cont!r}")
    if isinstance(m_blocks, bool) or not isinstance(m_blocks, int) or m_blocks < 1:
        raise ValueError(f"m_blocks must be an integer >= 1, got {m_blocks!r}")
    are = 2.0 / math.pi
    penalty_factor = math.pi / 2.0
    n_bin = penalty_factor * float(n_cont)
    return {
        "n_cont": float(n_cont),
        "n_bin": float(n_bin),
        "are": are,
        "traffic_penalty": penalty_factor,
        "m_blocks": float(m_blocks),
        "total_traffic_bin": float(n_bin * m_blocks),
    }


def power_curve(
    delta_grid: Sequence[float],
    n: int,
    sigma: float,
    alpha: float = 0.02,
) -> List[Dict[str, float]]:
    """Compute one-sided two-sample power across `delta_grid` at per-arm sample size `n`."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError(f"n must be an integer >= 2, got {n!r}")
    if not _is_finite_real(sigma) or float(sigma) <= 0.0:
        raise ValueError(f"sigma must be a finite number > 0, got {sigma!r}")
    if not _is_finite_real(alpha) or not (0.0 < float(alpha) < 0.5):
        raise ValueError(f"alpha must be a finite number in (0, 0.5), got {alpha!r}")
    z_a = float(norm.ppf(1.0 - float(alpha)))
    se = float(sigma) * math.sqrt(2.0 / n)
    out: List[Dict[str, float]] = []
    for d in delta_grid:
        if not _is_finite_real(d):
            raise ValueError(f"delta_grid contains non-finite value: {d!r}")
        pw = float(norm.sf(z_a - (float(d) / se)))
        out.append({"delta": float(d), "n": float(n), "sigma": float(sigma), "alpha": float(alpha), "power": pw})
    return out
