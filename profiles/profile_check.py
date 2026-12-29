#!/usr/bin/env python3
"""Validate, plan, and fingerprint a continuous-KPI CLAIM profile."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from claim_continuous.core import ClaimConfig
from claim_continuous.planner import binarization_penalty, required_n_continuous
from claim_continuous.sequential import plan_looks


def fingerprint(profile: dict) -> str:
    payload = json.dumps(profile, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def check_profile(path: pathlib.Path) -> dict:
    prof = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = ClaimConfig(
        delta_0=float(prof["delta_0"]),
        p_floor=float(prof["p_floor"]),
        alpha=float(prof.get("alpha", 0.02)),
        n_looks=int(prof.get("n_looks", 3)),
        spending_function=str(prof.get("spending_function", "obf")),
        n_max=int(prof.get("n_max", 5000)),
        judge_version=str(prof.get("judge_version", "v1")),
    )
    sigma = float(prof.get("sigma_assumed", 80.0))
    target_lift = float(prof.get("target_lift", 25.0))
    target_power = float(prof.get("target_power", 0.80))
    n_req = required_n_continuous(target_lift - cfg.delta_0, sigma, alpha=cfg.alpha, power=target_power)
    pen = binarization_penalty(n_req)
    looks = plan_looks(cfg.n_looks, cfg.alpha, spending=cfg.spending_function)
    return {
        "name": prof.get("name", path.stem),
        "fingerprint": fingerprint(prof),
        "manifest_hash": cfg.manifest_hash(),
        "n_req_continuous": round(n_req, 2),
        "n_req_binarized": round(pen["n_bin"], 2),
        "feasible_under_n_max": n_req <= cfg.n_max,
        "looks": looks,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", type=pathlib.Path)
    args = ap.parse_args()
    res = check_profile(args.profile)
    print(json.dumps(res, indent=2))
    if not res["feasible_under_n_max"]:
        print("WARNING: required sample size exceeds n_max", file=sys.stderr)


if __name__ == "__main__":
    main()
