# `claim-continuous`

[![claim-continuous](https://img.shields.io/badge/claim--continuous-v0.1.0-0369a1.svg)](pyproject.toml)
[![CI](https://github.com/2503e51092-RStack/claim-continuous/actions/workflows/ci.yml/badge.svg)](https://github.com/2503e51092-RStack/claim-continuous/actions/workflows/ci.yml)
[![License: MIT / CC BY 4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-blue.svg)](LICENSES.md)

`claim-continuous` is a standalone continuous-KPI companion to [CLAIM](https://github.com/2503e51092-RStack/CLAIM) (frozen `v2.6.2` `src/claim_core.py`, SHA-256 prefix `c630e0b948ba47a3`). It does not import `rstack-claim` or `claim_core.py` at runtime, and it does not replace CLAIM's binary pairwise win-rate gate.

## When to use which

- Binary pairwise win-rate (`H0: p <= 0.55`): [CLAIM](https://github.com/2503e51092-RStack/CLAIM)
- Continuous KPI with guardrail and sequential looks: `claim-continuous`
- General CIs, permutation tests, and power curves: `abeval` / StatEval

## Quickstart

```bash
pip install -r requirements.txt
pip install --no-deps -e .
pytest -q tests
bash repro/run_all.sh --fast   # smoke check (reps=200)
bash repro/run_all.sh --full   # full expected-table check (reps=5000)
```

## Components

1. Margin gate (`claim_continuous/margin_gate.py`): one-sided Welch-Satterthwaite LCB and pooled-null studentized bootstrap-t LCB (`n_boot=5000` default; Table II uses `n_boot=1000`) on `mean(y_b) - mean(y_a) >= delta_0`. Assumes independent unpaired observations and supports `se_extra` for train-slope uncertainty.
2. Confounder sanitizer (`claim_continuous/sanitizer.py`): standalone degree-1 uncentered slope-only OLS (`score - C @ slope`, `ridge_alpha=0.0`, `clip=False` default), content SHA-256 fingerprinting, optional ID disjointness check, and `slope_se_extra(df, col, df_ref=df_a)` so shared shifts cancel across arms.
3. Guardrail gate (`claim_continuous/guardrail_gate.py`): exact Clopper-Pearson LCB on `k_b / n_b >= p_floor`.
4. Sequential boundaries (`claim_continuous/sequential.py`): exact multivariate-normal O'Brien-Fleming z-boundaries (`obf_z_boundaries()` via `multivariate_normal.cdf` + `brentq`), `exact_obf_fwer()`, `brownian_corr()`, and `verify_judge_version()`.
5. Simulation & dispositions (`claim_continuous/sim.py`, `claim_continuous/dispositions.py`): uses exact MVN OBF boundaries, symmetric `REDESIGN` (`guardrail_lcb > p_floor` and `z_i < -z_bounds[i]`), and conditional-power futility stopping (`cp < 0.10` under `design_lift`) by default.
6. Sample-size planning (`claim_continuous/planner.py`): `required_n_continuous()` accepts either a common `sigma` or unequal arm SDs (`sigma_a`, `sigma_b`).

## Known limitations

- **Unequal conversion rates / skewness:** When two zero-inflated arms share the same mean (`Delta=0`) but differ substantially in conversion rate and skewness (for example `p_A=0.15, p_B=0.24`, LogNormal `sigma=1.0`), both Welch-LCB and pooled-null studentized bootstrap-t exceed nominal one-sided `alpha=0.01` (`~0.014-0.020` in our offline Kaggle audit at `N=600-1000`).
- **Linear sanitizer only:** `ContinuousSanitizer` fits degree-1 linear slopes only. Quadratic, logarithmic, and threshold confounding are not removed. Always pass `df_ref=df_control` to `slope_se_extra()` when both arms are residualized on the same train slope.
- **Gaussian-only `2/pi` efficiency:** `ARE = 2/pi` (`traffic penalty = pi/2`) applies strictly to Gaussian data split at the true median.

## Documentation

- [Architecture](docs/architecture.md)
- [Positioning vs. CLAIM & StatEval](docs/positions_vs_claim.md)
- [API Reference](docs/api.md)
