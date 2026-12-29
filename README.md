# `claim-continuous`

[![claim-continuous](https://img.shields.io/badge/claim--continuous-v0.1.0-0369a1.svg)](pyproject.toml)
[![CLAIM Pinned](https://img.shields.io/badge/rstack--claim-2.6.1%20(frozen)-0f766e.svg)](https://github.com/2503e51092-RStack/CLAIM)
[![Tests](https://img.shields.io/badge/tests-26%20passed-16a34a.svg)](tests/)
[![License: MIT / CC BY 4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-blue.svg)](LICENSES.md)

> *`claim-continuous` is the continuous-KPI companion to CLAIM: same pre-registration and split-locking discipline, but with a Welch/bootstrap margin gate, an exact-binomial guardrail, and O’Brien–Fleming sequential spending. It does not replace CLAIM’s binary pairwise gate.*

## When to use which

- **Binary pairwise win-rate** → [CLAIM](https://github.com/2503e51092-RStack/CLAIM) (`rstack-claim==2.6.1`)
- **Continuous KPI + guardrail + sequential looks** → `claim-continuous`
- **Complementary CIs, permutation tests, and power curves** → `abeval` / StatEval

## Quickstart

```bash
pip install -r requirements.txt
pip install --no-deps -e .
pytest -q tests
bash repro/run_all.sh
```

## Architecture Overview

1. **Continuous Margin Gate (`claim_continuous/margin_gate.py`):** One-sided Welch–Satterthwaite LCB and pooled-null studentized bootstrap-t LCB (`n_boot=5000` default; Table II simulation uses `n_boot=1000`) on `mean(y_b) - mean(y_a) >= delta_0`, assuming independent unpaired observations (aggregate clustered/paired units first). Fails closed on missing/boolean/zero-variance degenerate inputs; supports `se_extra` to propagate train-slope uncertainty.
2. **Confounder Sanitizer (`claim_continuous/sanitizer.py`):** Train-fitted uncentered slope-only linear residualisation (`score - C @ slope`, `ridge_alpha=0.0`, explicit `clip=False` default) with full-content SHA-256 DataFrame fingerprinting and optional train/eval ID disjointness checks.
3. **Exact-Binomial Guardrail (`claim_continuous/guardrail_gate.py`):** Clopper–Pearson exact LCB on `k_b / n_b >= p_floor` to block discount traps (e.g., positive volume/conversion while margin degrades).
4. **Sequential Spending (`claim_continuous/sequential.py`):** Lan–DeMets O’Brien–Fleming alpha spending over `L` locked looks with mandatory `judge_version` lock.
5. **Disposition State Machine (`claim_continuous/dispositions.py`):** Maps `(pass_margin, pass_guardrail, delta_negative, p_b_above_floor, n_req, n_max)` to `CONFIRMED`, `REDESIGN`, `DEAD_END`, or `PURSUE` (using CI-based futility stopping in `sim.py`).

## Documentation

- [Architecture](docs/architecture.md)
- [Positioning vs. CLAIM & StatEval](docs/positions_vs_claim.md)
- [API Reference](docs/api.md)
