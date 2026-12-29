"""Exact MVN O'Brien-Fleming sequential boundaries, spending curves, and judge-version lock."""
from __future__ import annotations

import math
from typing import Dict, List, Literal, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.stats import multivariate_normal, norm


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError(f"alpha must be a real number in (0, 0.5), got {alpha!r}")
    af = float(alpha)
    if not math.isfinite(af) or not (0.0 < af < 0.5):
        raise ValueError(f"alpha must be finite and in (0, 0.5), got {alpha!r}")
    return af


def _validate_t(t: float) -> float:
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(float(t)):
        raise ValueError(f"t must be a finite number, got {t!r}")
    return float(t)


def _normalize_looks(looks: int | Sequence[float]) -> np.ndarray:
    """Return strictly increasing information fractions in `(0, 1]` ending at `1.0`."""
    if isinstance(looks, bool):
        raise ValueError(f"looks must be an int >= 1 or sequence of positive numbers, got {looks!r}")
    if isinstance(looks, int):
        if looks < 1:
            raise ValueError(f"looks must be >= 1, got {looks}")
        return np.array([lk / looks for lk in range(1, looks + 1)], dtype=float)
    arr = np.asarray(list(looks), dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("looks sequence must be non-empty 1D.")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("looks must contain finite positive values.")
    if np.any(np.diff(arr) <= 0.0):
        raise ValueError("looks must be strictly increasing.")
    return arr / float(arr[-1])


def obf_spending(t: float, alpha: float) -> float:
    """Lan-DeMets O'Brien-Fleming cumulative alpha spent (two-sided curve, conservative union bound).

    Note: do NOT plug cumulative or incremental values directly into `norm.isf()` as
    sequential z-boundaries; use `obf_z_boundaries()` for exact multivariate-normal
    FWER control.
    """
    af = _validate_alpha(alpha)
    tf = _validate_t(t)
    if tf <= 0.0:
        return 0.0
    if tf >= 1.0:
        return af
    z = float(norm.ppf(1.0 - af / 2.0))
    return float(min(af, 2.0 * norm.sf(z / math.sqrt(tf))))


def one_sided_obf_spending(t: float, alpha: float) -> float:
    """One-sided Lan-DeMets O'Brien-Fleming cumulative alpha spending `1 - Phi(z_alpha / sqrt(t))`."""
    af = _validate_alpha(alpha)
    tf = _validate_t(t)
    if tf <= 0.0:
        return 0.0
    if tf >= 1.0:
        return af
    z = float(norm.isf(af))
    return float(min(af, norm.sf(z / math.sqrt(tf))))


def pocock_spending(t: float, alpha: float) -> float:
    """Lan-DeMets Pocock-like cumulative alpha spending."""
    af = _validate_alpha(alpha)
    tf = _validate_t(t)
    if tf <= 0.0:
        return 0.0
    if tf >= 1.0:
        return af
    return float(af * math.log1p((math.e - 1.0) * tf))


def brownian_corr(t_fracs: Sequence[float]) -> np.ndarray:
    """Theoretical Brownian-motion correlation matrix `sqrt(min(t_i, t_j) / max(t_i, t_j))`."""
    t = _normalize_looks(t_fracs)
    k = len(t)
    return np.array(
        [[math.sqrt(min(t[i], t[j]) / max(t[i], t[j])) for j in range(k)] for i in range(k)],
        dtype=float,
    )


def exact_obf_fwer(z_bounds: Sequence[float], looks: int | Sequence[float]) -> float:
    """Exact one-sided crossing probability `P(max_i Z_i > z_bounds[i])` under Brownian motion."""
    t = _normalize_looks(looks)
    zb = np.asarray(z_bounds, dtype=float)
    if zb.shape != t.shape or not np.all(np.isfinite(zb)):
        raise ValueError("z_bounds must be finite and match length of looks.")
    if len(t) == 1:
        return float(norm.sf(zb[0]))
    cov = brownian_corr(t)
    return float(1.0 - multivariate_normal(mean=np.zeros(len(t)), cov=cov).cdf(zb))


def obf_z_boundaries(
    looks: int | Sequence[float],
    alpha: float,
    mode: Literal["const_c", "recursive_1s", "recursive_2s"] = "const_c",
) -> List[float]:
    """Solve exact one-sided O'Brien-Fleming z-boundaries via `multivariate_normal.cdf` + `brentq`.

    Modes:
    - `const_c`: solves `C` such that `P(max_i Z_i > C / sqrt(t_i)) = alpha` (classic OBF shape).
    - `recursive_1s`: sequentially matches one-sided Lan-DeMets spending `1 - Phi(z_alpha / sqrt(t_i))`.
    - `recursive_2s`: sequentially matches two-sided Lan-DeMets spending `2*(1 - Phi(z_{alpha/2} / sqrt(t_i)))`.
    """
    af = _validate_alpha(alpha)
    t = _normalize_looks(looks)
    k = len(t)
    if k == 1:
        return [float(norm.isf(af))]

    cov = brownian_corr(t)
    if mode == "const_c":
        mv = multivariate_normal(mean=np.zeros(k), cov=cov)
        c = brentq(lambda x: (1.0 - float(mv.cdf(x / np.sqrt(t)))) - af, 0.5, 10.0, xtol=1e-10)
        return [float(c / math.sqrt(ti)) for ti in t]
    if mode == "recursive_1s":
        a_cum = np.array([one_sided_obf_spending(float(ti), af) for ti in t], dtype=float)
    elif mode == "recursive_2s":
        a_cum = np.array([obf_spending(float(ti), af) for ti in t], dtype=float)
    else:
        raise ValueError(f"Unsupported OBF boundary mode: {mode!r}")

    z_list: List[float] = []
    for i in range(k):
        if i == 0:
            z_list.append(float(norm.isf(a_cum[0])))
        else:
            mvi = multivariate_normal(mean=np.zeros(i + 1), cov=cov[: i + 1, : i + 1])
            target = float(a_cum[i])
            zi = brentq(
                lambda x: (1.0 - float(mvi.cdf(np.array(z_list + [x], dtype=float)))) - target,
                0.0,
                10.0,
                xtol=1e-10,
            )
            z_list.append(float(zi))
    return z_list


def alpha_at_look(look: int, n_looks: int, alpha: float, spending: str = "obf") -> float:
    """Incremental alpha spent at checkpoint `look` (`1 <= look <= n_looks`).

    Returns the spending-curve increment. For exact sequential normal z-boundaries,
    use `obf_z_boundaries()` rather than calling `norm.isf(alpha_at_look(...))`.
    """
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
    """Return sequential spending schedule across `n_looks` equally spaced checkpoints."""
    z_bounds = obf_z_boundaries(n_looks, alpha, mode="const_c") if spending == "obf" else [float("nan")] * n_looks
    schedule: List[Dict[str, float]] = []
    cum = 0.0
    for lk in range(1, n_looks + 1):
        inc = alpha_at_look(lk, n_looks, alpha, spending=spending)
        cum += inc
        row: Dict[str, float] = {
            "look": lk,
            "t": round(lk / n_looks, 6),
            "inc_alpha": inc,
            "cum_alpha": cum,
        }
        if spending == "obf":
            row["z_crit"] = z_bounds[lk - 1]
        schedule.append(row)
    return schedule


def verify_judge_version(expected_version: str, observed_version: str) -> None:
    """Enforce judge-version lock so sequential spending is invalidated on mid-campaign drift."""
    if str(expected_version) != str(observed_version):
        raise ValueError(
            f"Judge-version lock violated: expected {expected_version!r}, observed {observed_version!r}. "
            "Sequential spending schedule is invalidated."
        )
