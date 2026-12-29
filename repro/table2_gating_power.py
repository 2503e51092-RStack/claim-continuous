#!/usr/bin/env python3
"""Reproduce Table II: Continuous vs. Binarized gating power and null FWER (one-sided alpha=0.02)."""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from claim_continuous.sim import simulate_gating_power


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "repro" / "expected" / "table2_gating_power.csv")
    ap.add_argument("--reps", type=int, default=5000)
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--block-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = simulate_gating_power(
        deltas=(0.0, 15.0, 25.0, 35.0),
        n_per_arm=200,
        sigma=80.0,
        delta_0=0.0,
        alpha=args.alpha,
        block_size=args.block_size,
        reps=args.reps,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out} ({len(df)} rows, reps={args.reps}, alpha={args.alpha})")


if __name__ == "__main__":
    main()
