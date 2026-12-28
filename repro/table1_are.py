#!/usr/bin/env python3
"""Reproduce Table I: Binarization Asymptotic Relative Efficiency (ARE = 2/pi) and traffic penalty."""
from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from claim_continuous.planner import binarization_penalty, required_n_continuous


def build_table1(alpha: float = 0.02, power: float = 0.80, sigma: float = 80.0) -> pd.DataFrame:
    rows = []
    for delta in (15.0, 25.0, 35.0):
        n_cont = required_n_continuous(delta=delta, sigma=sigma, alpha=alpha, power=power)
        pen = binarization_penalty(n_cont, m_blocks=1)
        rows.append(
            {
                "effect_size": delta,
                "sigma": sigma,
                "alpha": alpha,
                "power": power,
                "n_cont": round(pen["n_cont"], 2),
                "n_bin": round(pen["n_bin"], 2),
                "are": round(pen["are"], 6),
                "traffic_penalty": round(pen["traffic_penalty"], 6),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "repro" / "expected" / "table1_are.csv")
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--power", type=float, default=0.80)
    ap.add_argument("--sigma", type=float, default=80.0)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = build_table1(alpha=args.alpha, power=args.power, sigma=args.sigma)
    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
