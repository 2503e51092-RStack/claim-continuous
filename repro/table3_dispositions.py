#!/usr/bin/env python3
"""Reproduce Table III: Sequential multi-look disposition shares across 4 scenarios (5,000 campaigns)."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from claim_continuous import __version__ as CC_VERSION
from claim_continuous.sequential import exact_obf_fwer, obf_z_boundaries
from claim_continuous.sim import simulate_dispositions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "repro" / "expected" / "table3_dispositions.csv")
    ap.add_argument("--meta", type=pathlib.Path, default=None)
    ap.add_argument("--reps", type=int, default=5000)
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--n-looks", type=int, default=3)
    ap.add_argument("--delta-0", type=float, default=0.0)
    ap.add_argument("--p-floor", type=float, default=0.80)
    ap.add_argument("--n-max", type=int, default=600)
    ap.add_argument("--obf-mode", choices=("const_c", "recursive_1s", "recursive_2s"), default="const_c")
    ap.add_argument("--futility-mode", choices=("cp", "ucb"), default="cp")
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta_path = args.meta or (args.out.parent / "metadata.json")

    z_bounds = obf_z_boundaries(args.n_looks, args.alpha, mode=args.obf_mode)
    df = simulate_dispositions(
        alpha=args.alpha,
        n_looks=args.n_looks,
        delta_0=args.delta_0,
        p_floor=args.p_floor,
        n_max=args.n_max,
        obf_mode=args.obf_mode,
        futility_mode=args.futility_mode,
        reps=args.reps,
        seed=args.seed,
    )
    df.to_csv(args.out, index=False)

    meta = {
        "reps": int(args.reps),
        "alpha": float(args.alpha),
        "n_looks": int(args.n_looks),
        "delta_0": float(args.delta_0),
        "p_floor": float(args.p_floor),
        "N_max": int(args.n_max),
        "seed": int(args.seed),
        "obf_mode": args.obf_mode,
        "futility_mode": args.futility_mode,
        "obf_z_bounds": [round(float(z), 6) for z in z_bounds],
        "obf_exact_fwer": round(exact_obf_fwer(z_bounds, args.n_looks), 6),
        "claim_continuous_version": CC_VERSION,
        "claim_core_imported": False,
        "companion_claim_freeze_sha256_prefix": "c630e0b948ba47a3",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {args.out} and {meta_path}")


if __name__ == "__main__":
    main()
