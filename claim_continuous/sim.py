"""Monte Carlo simulation harness for Table II (gating power) and Table III (dispositions)."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binom, norm

from .core import Disposition
from .dispositions import can_stop, disposition
from .guardrail_gate import guardrail_decision
from .margin_gate import margin_decision
from .planner import required_n_continuous
from .sequential import alpha_at_look


def simulate_gating_power(
    deltas: Sequence[float] = (0.0, 15.0, 25.0, 35.0),
    n_per_arm: int = 200,
    sigma: float = 80.0,
    delta_0: float = 0.0,
    alpha: float = 0.02,
    block_size: int = 50,
    reps: int = 5000,
    n_boot: int = 500,
    seed: int = 20261228,
    comparators: Sequence[str] = ("Random Pairing", "Binarized Block", "Welch-LCB", "Bootstrap-LCB"),
) -> pd.DataFrame:
    """Simulate continuous vs. binarized gating power and null FWER at nominal one-sided `alpha`."""
    rng = np.random.default_rng(seed)
    rows: List[dict] = []

    for delta in deltas:
        # Generate all replicates vectorized per delta: (reps, n_per_arm)
        ya = rng.normal(0.0, sigma, size=(reps, n_per_arm))
        yb = rng.normal(delta, sigma, size=(reps, n_per_arm))

        for comp in comparators:
            if comp == "Random Pairing":
                # Single-pass unadjusted z-test / naive pairing vs 0.50 on sign(yb - ya)
                # (illustrates anti-conservative pairing / unadjusted threshold inflation)
                wins = (yb > ya).sum(axis=1)
                pvals = binom.sf(wins - 1, n_per_arm, 0.50)
                rej = pvals <= alpha
            elif comp == "Binarized Block":
                # Binarize in blocks of `block_size` and test against 0.50 at one-sided alpha
                n_blocks = max(n_per_arm // block_size, 1)
                ya_b = ya[:, : n_blocks * block_size].reshape(reps, n_blocks, block_size).mean(axis=2)
                yb_b = yb[:, : n_blocks * block_size].reshape(reps, n_blocks, block_size).mean(axis=2)
                wins = (yb_b > ya_b).sum(axis=1)
                pvals = binom.sf(wins - 1, n_blocks, 0.50)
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
    reps: int = 5000,
    seed: int = 20261228,
) -> pd.DataFrame:
    """Simulate sequential multi-look campaigns with Welch margin + Clopper-Pearson guardrail + OBF."""
    if scenarios is None:
        scenarios = {
            "Null (Delta=0)": {"delta": 0.0, "p_true": 0.85},
            "Winner (+35)": {"delta": 35.0, "p_true": 0.88},
            "Discount Trap (-18)": {"delta": -18.0, "p_true": 0.92},
            "Weak Lift (+4)": {"delta": 4.0, "p_true": 0.85},
        }

    rng = np.random.default_rng(seed)
    look_sizes = [max(2, int(round(n_max * (lk / n_looks)))) for lk in range(1, n_looks + 1)]
    rows: List[dict] = []

    for scen_name, cfg in scenarios.items():
        delta_true = float(cfg["delta"])
        p_true = float(cfg["p_true"])
        counts = {d.value: 0 for d in Disposition}
        stop_looks: List[int] = []

        for _ in range(reps):
            ya_full = rng.normal(0.0, sigma, size=n_max)
            yb_full = rng.normal(delta_true, sigma, size=n_max)
            guard_full = rng.binomial(1, p_true, size=n_max)

            final_disp = Disposition.PURSUE
            stopped_at = n_looks

            for lk in range(1, n_looks + 1):
                n_cur = look_sizes[lk - 1]
                a_lk = alpha_at_look(lk, n_looks, alpha, spending="obf")
                ya, yb = ya_full[:n_cur], yb_full[:n_cur]
                k_b = int(guard_full[:n_cur].sum())

                pass_m, _ = margin_decision(ya, yb, delta_0=delta_0, alpha=a_lk, method="welch")
                pass_g, _ = guardrail_decision(k_b, n_cur, p_floor=p_floor, alpha=a_lk)

                obs_diff = float(np.mean(yb) - np.mean(ya))
                obs_sigma = float(math.sqrt((np.var(ya, ddof=1) + np.var(yb, ddof=1)) / 2.0))
                n_req = required_n_continuous(obs_diff - delta_0, max(obs_sigma, 1e-6), alpha=alpha, power=0.80)

                disp = disposition(
                    pass_margin=pass_m,
                    pass_guardrail=pass_g,
                    delta_negative=(obs_diff < delta_0),
                    p_b_above_floor=((k_b / n_cur) >= p_floor),
                    n_req=n_req,
                    n_max=float(n_max),
                )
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
