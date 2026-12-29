"""Monte Carlo simulation harness for Table II (gating power) and Table III (dispositions)."""
from __future__ import annotations

import math
from typing import Dict, List, Literal, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binom, norm, t as t_dist

from .core import Disposition
from .dispositions import can_stop, disposition
from .guardrail_gate import clopper_pearson_lcb
from .margin_gate import margin_decision
from .planner import required_n_continuous
from .sequential import obf_z_boundaries


def simulate_gating_power(
    deltas: Sequence[float] = (0.0, 15.0, 25.0, 35.0),
    n_per_arm: int = 200,
    sigma: float = 80.0,
    delta_0: float = 0.0,
    alpha: float = 0.02,
    block_size: int = 10,
    reps: int = 5000,
    n_boot: int = 1000,
    seed: int = 20261228,
    comparators: Sequence[str] = ("Paired Sign Test", "Binarized Block", "Welch-LCB", "Bootstrap-LCB"),
) -> pd.DataFrame:
    """Simulate continuous vs. binarized gating power and null FWER at nominal one-sided `alpha`.

    Defaults use `block_size=10` (`n_blocks=20` when `n_per_arm=200`) so `Binarized Block`
    has non-zero rejection probability at `alpha=0.02` (`P(20/20)=9.5e-7`, `P(>=16/20)=0.0059`).
    """
    rng = np.random.default_rng(seed)
    rows: List[dict] = []

    for delta in deltas:
        ya = rng.normal(0.0, sigma, size=(reps, n_per_arm))
        yb = rng.normal(delta, sigma, size=(reps, n_per_arm))

        for comp in comparators:
            if comp == "Paired Sign Test":
                wins = (yb > ya).sum(axis=1)
                non_ties = (yb != ya).sum(axis=1)
                pvals = binom.sf(wins - 1, non_ties, 0.50)
                rej = pvals <= alpha
            elif comp == "Binarized Block":
                n_blocks = n_per_arm // block_size
                if n_blocks < 1:
                    raise ValueError(f"block_size={block_size} exceeds n_per_arm={n_per_arm}")
                min_p = float(binom.sf(n_blocks - 1, n_blocks, 0.50))
                if min_p > alpha:
                    raise ValueError(
                        f"Binarized Block has n_blocks={n_blocks}, making rejection impossible "
                        f"at alpha={alpha} (min p={min_p:.4f})."
                    )
                ya_b = ya[:, : n_blocks * block_size].reshape(reps, n_blocks, block_size).mean(axis=2)
                yb_b = yb[:, : n_blocks * block_size].reshape(reps, n_blocks, block_size).mean(axis=2)
                wins = (yb_b > ya_b).sum(axis=1)
                non_ties = (yb_b != ya_b).sum(axis=1)
                pvals = binom.sf(wins - 1, non_ties, 0.50)
                rej = pvals <= alpha
            elif comp == "Welch-LCB":
                passes = np.empty(reps, dtype=bool)
                for r in range(reps):
                    ok, _ = margin_decision(ya[r], yb[r], delta_0=delta_0, alpha=alpha, method="welch")
                    passes[r] = ok
                rej = passes
            elif comp == "Bootstrap-LCB":
                passes = np.empty(reps, dtype=bool)
                for r in range(reps):
                    ok, _ = margin_decision(
                        ya[r], yb[r], delta_0=delta_0, alpha=alpha, method="bootstrap", n_boot=n_boot, seed=seed + r
                    )
                    passes[r] = ok
                rej = passes
            else:
                raise ValueError(f"Unknown comparator: {comp!r}")

            rate = float(np.mean(rej))
            rows.append(
                {
                    "delta": float(delta),
                    "comparator": comp,
                    "alpha": float(alpha),
                    "n_per_arm": int(n_per_arm),
                    "sigma": float(sigma),
                    "reps": int(reps),
                    "reject_rate": round(rate, 4),
                    "metric_type": "FWER" if delta == 0.0 else "Power",
                }
            )
    return pd.DataFrame(rows)


def simulate_dispositions(
    scenarios: Dict[str, dict] | None = None,
    alpha: float = 0.02,
    n_looks: int = 3,
    delta_0: float = 0.0,
    p_floor: float = 0.80,
    n_max: int = 600,
    sigma: float = 80.0,
    futility_alpha: float = 0.05,
    futility_mode: Literal["cp", "ucb"] = "cp",
    futility_cp: float = 0.10,
    design_lift: float = 25.0,
    obf_mode: Literal["const_c", "recursive_1s", "recursive_2s"] = "const_c",
    alpha_guard: float | None = None,
    reps: int = 5000,
    seed: int = 20261228,
) -> pd.DataFrame:
    """Simulate sequential campaigns with exact MVN O'Brien-Fleming boundaries and Clopper-Pearson guardrail.

    - `CONFIRMED`: `z_i > z_bounds[i]` AND `guardrail_lcb >= p_floor`
    - `REDESIGN`: `guardrail_lcb > p_floor` AND `z_i < -z_bounds[i]` (symmetric lower OBF bound)
    - `DEAD_END`: early futility (`cp < futility_cp` under `design_lift`, or `ucb < delta_0` if
      `futility_mode="ucb"`), or final look without `CONFIRMED` / `REDESIGN`.
    """
    if not (0.0 < futility_alpha < 0.5):
        raise ValueError(f"futility_alpha must be in (0, 0.5), got {futility_alpha}")
    if not (0.0 < futility_cp < 1.0):
        raise ValueError(f"futility_cp must be in (0, 1), got {futility_cp}")
    if futility_mode not in ("cp", "ucb"):
        raise ValueError(f"Unsupported futility_mode: {futility_mode!r}")
    if not math.isfinite(float(design_lift)) or float(design_lift) <= 0.0:
        raise ValueError(f"design_lift must be finite and > 0, got {design_lift!r}")

    a_guard = float(alpha if alpha_guard is None else alpha_guard)
    if not (0.0 < a_guard < 0.5):
        raise ValueError(f"alpha_guard must be in (0, 0.5), got {a_guard}")

    if scenarios is None:
        scenarios = {
            "Null (Delta=0)": {"delta": 0.0, "p_true": 0.85},
            "Winner (+35)": {"delta": 35.0, "p_true": 0.88},
            "Discount Trap (-18)": {"delta": -18.0, "p_true": 0.92},
            "Weak Lift (+4)": {"delta": 4.0, "p_true": 0.85},
        }

    rng = np.random.default_rng(seed)
    look_sizes = [max(2, int(round(n_max * (lk / n_looks)))) for lk in range(1, n_looks + 1)]
    t_fracs = [float(ns) / float(look_sizes[-1]) for ns in look_sizes]
    z_bounds = obf_z_boundaries(look_sizes, alpha, mode=obf_mode)
    z_final = z_bounds[-1]
    z_fut = float(norm.ppf(1.0 - futility_alpha))
    rows: List[dict] = []

    for scen_name, cfg in scenarios.items():
        delta_true = float(cfg["delta"])
        p_true = float(cfg["p_true"])
        counts = {d.value: 0 for d in Disposition}
        stop_looks: List[int] = []

        for _ in range(reps):
            ya_full = rng.normal(0.0, sigma, size=look_sizes[-1])
            yb_full = rng.normal(delta_true, sigma, size=look_sizes[-1])
            guard_full = rng.binomial(1, p_true, size=look_sizes[-1])

            final_disp = Disposition.PURSUE
            stopped_at = n_looks

            for lk in range(1, n_looks + 1):
                idx = lk - 1
                n_cur = look_sizes[idx]
                ya, yb = ya_full[:n_cur], yb_full[:n_cur]
                k_b = int(guard_full[:n_cur].sum())

                obs_diff = float(np.mean(yb) - np.mean(ya))
                va = float(np.var(ya, ddof=1))
                vb = float(np.var(yb, ddof=1))
                sa = va / n_cur
                sb = vb / n_cur
                se2 = sa + sb
                if se2 > 0.0:
                    se = math.sqrt(se2)
                    denom = (sa ** 2 + sb ** 2) / (n_cur - 1)
                    df = (se2 ** 2) / denom if denom > 0.0 else float(2 * n_cur - 2)
                    t_i = (obs_diff - delta_0) / se
                    z_i = float(norm.isf(t_dist.sf(t_i, df)))
                else:
                    se = 0.0
                    z_i = float("inf") if obs_diff > delta_0 else (float("-inf") if obs_diff < delta_0 else 0.0)

                low_i = clopper_pearson_lcb(k_b, n_cur, a_guard)
                pass_m = bool(z_i > z_bounds[idx])
                pass_g = bool(low_i >= p_floor)
                guard_confirmed_above = bool(low_i > p_floor)
                sig_negative = bool(z_i < -z_bounds[idx])

                if pass_m and pass_g:
                    disp = Disposition.CONFIRMED
                elif guard_confirmed_above and sig_negative:
                    disp = Disposition.REDESIGN
                elif lk < n_looks:
                    if futility_mode == "cp":
                        tf = t_fracs[idx]
                        theta = float(design_lift) / max(se * math.sqrt(tf), 1e-18)
                        cp_val = float(norm.sf((z_final - z_i * math.sqrt(tf) - theta * (1.0 - tf)) / math.sqrt(1.0 - tf)))
                        futile = cp_val < futility_cp
                    else:
                        obs_sigma = float(math.sqrt(max((va + vb) / 2.0, 1e-12)))
                        ucb = obs_diff + z_fut * se
                        n_req = required_n_continuous(ucb - delta_0, obs_sigma, alpha=alpha, power=0.80)
                        futile = n_req > float(n_max)
                    disp = Disposition.DEAD_END if futile else Disposition.PURSUE
                else:
                    disp = Disposition.DEAD_END

                final_disp = disp
                if can_stop(disp, lk, n_looks):
                    stopped_at = lk
                    break

            counts[final_disp.value] += 1
            stop_looks.append(stopped_at)

        rows.append(
            {
                "scenario": scen_name,
                "delta_true": delta_true,
                "p_true": p_true,
                "reps": int(reps),
                "alpha": float(alpha),
                "n_looks": int(n_looks),
                "n_max": int(n_max),
                "CONFIRMED": round(counts[Disposition.CONFIRMED.value] / reps, 4),
                "REDESIGN": round(counts[Disposition.REDESIGN.value] / reps, 4),
                "DEAD_END": round(counts[Disposition.DEAD_END.value] / reps, 4),
                "PURSUE": round(counts[Disposition.PURSUE.value] / reps, 4),
                "mean_stop_look": round(float(np.mean(stop_looks)), 3),
            }
        )
    return pd.DataFrame(rows)
