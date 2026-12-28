"""Sample-size planning, binarization ARE penalty, and power curves for continuous KPIs."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np
from scipy.stats import norm


def required_n_continuous(delta: float, sigma: float, alpha: float = 0.02, power: float = 0.80) -> float:
    """Two-sample per-arm sample size for one-sided level `alpha` and target `power`."""
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
    if not (0.0 < power < 1.0):
        raise ValueError(f"power must be in (0, 1), got {power}")
    if delta <= 0.0:
        return float("inf")
    z_a = float(norm.ppf(1.0 - alpha))
    z_b = float(norm.ppf(power))
    return float(2.0 * (((z_a + z_b) * sigma / delta) ** 2))


def binarization_penalty(n_cont: float, m_blocks: int = 1) -> Dict[str, float]:
    """Compute asymptotic relative efficiency (ARE = 2/pi) and traffic penalty (pi/2) from binarization."""
    if m_blocks < 1:
        raise ValueError(f"m_blocks must be >= 1, got {m_blocks}")
    are = 2.0 / math.pi
    penalty_factor = math.pi / 2.0
    n_bin = penalty_factor * n_cont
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
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    z_a = float(norm.ppf(1.0 - alpha))
    se = sigma * math.sqrt(2.0 / n)
    out: List[Dict[str, float]] = []
    for d in delta_grid:
        pw = float(norm.sf(z_a - (float(d) / se)))
        out.append({"delta": float(d), "n": float(n), "sigma": float(sigma), "alpha": float(alpha), "power": pw})
    return out
