"""Continuous-KPI margin gate using Welch-Satterthwaite and percentile bootstrap LCBs."""
from __future__ import annotations

import math
from typing import Literal, Sequence, Tuple

import numpy as np
from scipy.stats import t as t_dist


def _validate_arrays(y_a: Sequence[float], y_b: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    a = np.asarray(y_a, dtype=float)
    b = np.asarray(y_b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        raise ValueError(f"Both arms require at least 2 finite observations (got {len(a)}, {len(b)}).")
    return a, b


def welch_lcb(y_a: Sequence[float], y_b: Sequence[float], alpha: float) -> float:
    """One-sided Welch-Satterthwaite lower confidence bound on `mean(y_b) - mean(y_a)`."""
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
    a, b = _validate_arrays(y_a, y_b)
    n_a, n_b = len(a), len(b)
    diff = float(np.mean(b) - np.mean(a))
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    se2 = va / n_a + vb / n_b
    if se2 <= 0.0:
        return diff
    se = math.sqrt(se2)
    denom = ((va / n_a) ** 2) / (n_a - 1) + ((vb / n_b) ** 2) / (n_b - 1)
    df = (se2 ** 2) / denom if denom > 0.0 else float(n_a + n_b - 2)
    t_crit = float(t_dist.ppf(1.0 - alpha, df))
    return diff - t_crit * se


def bootstrap_lcb(
    y_a: Sequence[float],
    y_b: Sequence[float],
    alpha: float,
    n_boot: int = 5000,
    seed: int = 0,
) -> float:
    """One-sided percentile bootstrap LCB on `mean(y_b) - mean(y_a)` (`n_boot >= 5000` recommended)."""
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
    if n_boot < 100:
        raise ValueError(f"n_boot must be >= 100, got {n_boot}")
    a, b = _validate_arrays(y_a, y_b)
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, len(a), size=(n_boot, len(a)))
    idx_b = rng.integers(0, len(b), size=(n_boot, len(b)))
    boot_diffs = b[idx_b].mean(axis=1) - a[idx_a].mean(axis=1)
    return float(np.quantile(boot_diffs, alpha))


def margin_decision(
    y_a: Sequence[float],
    y_b: Sequence[float],
    delta_0: float,
    alpha: float,
    method: Literal["welch", "bootstrap"] = "welch",
    n_boot: int = 5000,
    seed: int = 0,
    family_size: int = 1,
) -> Tuple[bool, float]:
    """Evaluate continuous margin gate `LCB(mean(y_b) - mean(y_a)) >= delta_0`."""
    if family_size < 1:
        raise ValueError(f"family_size must be >= 1, got {family_size}")
    alpha_eff = alpha / family_size
    if method == "welch":
        lcb = welch_lcb(y_a, y_b, alpha_eff)
    elif method == "bootstrap":
        lcb = bootstrap_lcb(y_a, y_b, alpha_eff, n_boot=n_boot, seed=seed)
    else:
        raise ValueError(f"Unsupported margin method: {method!r}")
    return bool(lcb >= delta_0), float(lcb)
