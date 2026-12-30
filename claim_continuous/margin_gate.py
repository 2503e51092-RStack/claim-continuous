"""Continuous-KPI margin gate using Welch-Satterthwaite and studentized bootstrap-t LCBs.

Assumes independent observations within and between arms (unpaired two-sample).
For clustered or paired data, aggregate to the independent cluster/pair unit
before calling these functions.

Verified limitation (zero-inflated asymmetric nulls): when two arms share the same
mean (`Delta = 0`) but differ substantially in conversion rate and skewness (e.g.,
`p_A=0.15, p_B=0.24`, LogNormal `sigma=1.0`), both Welch-LCB and pooled-null
studentized bootstrap-t can exceed nominal one-sided `alpha=0.01` (`~0.014-0.020`).
"""
from __future__ import annotations

import math
from typing import Literal, Sequence, Tuple

import numpy as np
from scipy.stats import t as t_dist


def _validate_real_array(values: Sequence[float], name: str, allow_missing: bool) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.complexfloating):
        raise TypeError(f"{name} must be non-boolean real numeric, got dtype={arr.dtype}")
    out = arr.astype(float, copy=False).ravel()
    bad_mask = ~np.isfinite(out)
    if bad_mask.any():
        if not allow_missing:
            raise ValueError(
                f"{name} contains {int(bad_mask.sum())} missing/non-finite value(s). "
                "Pass allow_missing=True explicitly to drop them."
            )
        out = out[~bad_mask]
    if len(out) < 2:
        raise ValueError(f"{name} requires at least 2 finite observations (got {len(out)}).")
    return out


def _validate_arrays(
    y_a: Sequence[float],
    y_b: Sequence[float],
    allow_missing: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    return (
        _validate_real_array(y_a, "y_a", allow_missing=allow_missing),
        _validate_real_array(y_b, "y_b", allow_missing=allow_missing),
    )


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)):
        raise ValueError(f"alpha must be a finite number in (0, 0.5), got {alpha!r}")
    af = float(alpha)
    if not (0.0 < af < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha!r}")
    return af


def welch_lcb(
    y_a: Sequence[float],
    y_b: Sequence[float],
    alpha: float,
    allow_missing: bool = False,
    se_extra: float = 0.0,
) -> float:
    """One-sided Welch-Satterthwaite lower confidence bound on `mean(y_b) - mean(y_a)`.

    `se_extra` allows propagating an independent nuisance-parameter standard error
    (for example, train-fitted slope uncertainty from `ContinuousSanitizer.slope_se_extra()`).
    """
    af = _validate_alpha(alpha)
    if isinstance(se_extra, bool) or not isinstance(se_extra, (int, float)) or not math.isfinite(float(se_extra)) or float(se_extra) < 0.0:
        raise ValueError(f"se_extra must be a finite number >= 0, got {se_extra!r}")
    a, b = _validate_arrays(y_a, y_b, allow_missing=allow_missing)
    n_a, n_b = len(a), len(b)
    diff = float(np.mean(b) - np.mean(a))
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    se_extra_2 = float(se_extra) ** 2
    se2 = va / n_a + vb / n_b + se_extra_2
    if se2 <= 0.0:
        return diff
    se = math.sqrt(se2)
    denom = ((va / n_a) ** 2) / (n_a - 1) + ((vb / n_b) ** 2) / (n_b - 1)
    df = (se2 ** 2) / denom if denom > 0.0 else float(n_a + n_b - 2)
    t_crit = float(t_dist.ppf(1.0 - af, df))
    return diff - t_crit * se


def bootstrap_lcb(
    y_a: Sequence[float],
    y_b: Sequence[float],
    alpha: float,
    n_boot: int = 5000,
    seed: int = 0,
    allow_missing: bool = False,
    studentized: bool = True,
    delta_0: float = 0.0,
    se_extra: float = 0.0,
) -> float:
    """One-sided bootstrap LCB on `mean(y_b) - mean(y_a)` (`studentized=True` default).

    Uses a pooled-null studentized bootstrap-t pivot (`H0: F_a == F_b - delta_0`)
    when `studentized=True`, which preserves nominal coverage on strongly skewed
    distributions (such as lognormal KPIs) where unpooled bootstrap-t under-covers.
    `se_extra` propagates an independent normal nuisance-parameter SE (such as
    train-fitted slope uncertainty from `ContinuousSanitizer.slope_se_extra()`).
    """
    af = _validate_alpha(alpha)
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 100:
        raise ValueError(f"n_boot must be an integer >= 100, got {n_boot!r}")
    if isinstance(delta_0, bool) or not isinstance(delta_0, (int, float)) or not math.isfinite(float(delta_0)):
        raise ValueError(f"delta_0 must be a finite real number, got {delta_0!r}")
    if isinstance(se_extra, bool) or not isinstance(se_extra, (int, float)) or not math.isfinite(float(se_extra)) or float(se_extra) < 0.0:
        raise ValueError(f"se_extra must be a finite number >= 0, got {se_extra!r}")
    a, b = _validate_arrays(y_a, y_b, allow_missing=allow_missing)
    n_a, n_b = len(a), len(b)
    diff = float(np.mean(b) - np.mean(a))
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    se_ex = float(se_extra)
    se_ex2 = se_ex ** 2
    se = math.sqrt(max(va / n_a + vb / n_b + se_ex2, 0.0))
    if se <= 0.0:
        return diff

    rng = np.random.default_rng(seed)
    if not studentized:
        idx_a = rng.integers(0, n_a, size=(n_boot, n_a))
        idx_b = rng.integers(0, n_b, size=(n_boot, n_b))
        boot_diffs = b[idx_b].mean(axis=1) - a[idx_a].mean(axis=1)
        if se_ex > 0.0:
            boot_diffs = boot_diffs + rng.normal(0.0, se_ex, size=n_boot)
        return float(np.quantile(boot_diffs, af))

    # Pooled-null studentized bootstrap-t (shifted by delta_0 for composite boundary)
    pool = np.concatenate([a, b - float(delta_0)])
    n_tot = len(pool)
    idx_p = rng.integers(0, n_tot, size=(n_boot, n_tot))
    pa = pool[idx_p[:, :n_a]]
    pb = pool[idx_p[:, n_a:]]
    p_diff = pb.mean(axis=1) - pa.mean(axis=1)
    if se_ex > 0.0:
        p_diff = p_diff + rng.normal(0.0, se_ex, size=n_boot)
    p_se = np.sqrt(np.maximum(pa.var(axis=1, ddof=1) / n_a + pb.var(axis=1, ddof=1) / n_b + se_ex2, 0.0))
    valid = p_se > 1e-18
    if int(valid.sum()) < max(50, n_boot // 10):
        idx_a = rng.integers(0, n_a, size=(n_boot, n_a))
        idx_b = rng.integers(0, n_b, size=(n_boot, n_b))
        boot_diffs = b[idx_b].mean(axis=1) - a[idx_a].mean(axis=1)
        if se_ex > 0.0:
            boot_diffs = boot_diffs + rng.normal(0.0, se_ex, size=n_boot)
        return float(np.quantile(boot_diffs, af))
    t_stars = p_diff[valid] / p_se[valid]
    t_crit = float(np.quantile(t_stars, 1.0 - af))
    return float(diff - t_crit * se)


def margin_decision(
    y_a: Sequence[float],
    y_b: Sequence[float],
    delta_0: float,
    alpha: float,
    method: Literal["welch", "bootstrap"] = "welch",
    n_boot: int = 5000,
    seed: int = 0,
    family_size: int = 1,
    allow_missing: bool = False,
    se_extra: float = 0.0,
) -> Tuple[bool, float]:
    """Evaluate continuous margin gate `LCB(mean(y_b) - mean(y_a)) >= delta_0`."""
    if isinstance(delta_0, bool) or not isinstance(delta_0, (int, float)) or not math.isfinite(float(delta_0)):
        raise ValueError(f"delta_0 must be a finite real number, got {delta_0!r}")
    if isinstance(family_size, bool) or not isinstance(family_size, int) or family_size < 1:
        raise ValueError(f"family_size must be an integer >= 1, got {family_size!r}")
    if isinstance(se_extra, bool) or not isinstance(se_extra, (int, float)) or not math.isfinite(float(se_extra)) or float(se_extra) < 0.0:
        raise ValueError(f"se_extra must be a finite number >= 0, got {se_extra!r}")
    af = _validate_alpha(alpha)
    a, b = _validate_arrays(y_a, y_b, allow_missing=allow_missing)
    se2 = float(np.var(a, ddof=1)) / len(a) + float(np.var(b, ddof=1)) / len(b) + float(se_extra) ** 2
    alpha_eff = af / family_size
    if method == "welch":
        lcb = welch_lcb(a, b, alpha_eff, allow_missing=allow_missing, se_extra=se_extra)
    elif method == "bootstrap":
        lcb = bootstrap_lcb(
            a,
            b,
            alpha_eff,
            n_boot=n_boot,
            seed=seed,
            allow_missing=allow_missing,
            delta_0=float(delta_0),
            se_extra=se_extra,
        )
    else:
        raise ValueError(f"Unsupported margin method: {method!r}")
    if se2 <= 0.0:
        # Degenerate zero-variance identical arms must not certify delta_0 == 0.
        return bool(lcb > float(delta_0)), float(lcb)
    return bool(lcb >= float(delta_0)), float(lcb)
