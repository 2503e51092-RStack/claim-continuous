# `claim-continuous` Architecture

`claim-continuous` is a standalone pre-registered dual-gate and sequential disposition package for continuous KPIs. It does not import `rstack-claim` or `claim_core.py` at runtime.

## Components

1. **Pre-registration and manifest lock (`core.py`, `sequential.py`):**
   - `ClaimConfig` freezes `delta_0`, `p_floor`, `alpha`, `n_looks`, `spending_function`, `n_max`, and `judge_version`.
   - `verify_judge_version()` invalidates sequential spending if the judge model or prompt changes mid-campaign.
2. **Confounder sanitizer (`sanitizer.py`):**
   - Standalone degree-1 uncentered slope-only OLS (`score - C @ slope`, `ridge_alpha=0.0`, `clip=False` default) with content SHA-256 fingerprinting and optional train/eval ID disjointness checks.
   - `slope_se_extra(df, col, df_ref=df_a)` computes delta-method SE on `mean(C_B) - mean(C_A)` so shared confounder shifts cancel properly.
3. **Dual gate (`margin_gate.py`, `guardrail_gate.py`):**
   - Margin gate: one-sided Welch-Satterthwaite LCB or pooled-null studentized bootstrap-t LCB (`n_boot=5000` default; Table II uses `n_boot=1000`) on `mean(y_b) - mean(y_a) >= delta_0`. Assumes independent unpaired observations.
   - Guardrail gate: exact Clopper-Pearson LCB on `k_b / n_b >= p_floor`.
4. **Exact O'Brien-Fleming sequential boundaries and dispositions (`sequential.py`, `dispositions.py`, `sim.py`):**
   - `obf_z_boundaries()` solves exact one-sided OBF z-boundaries using `scipy.stats.multivariate_normal.cdf` and `scipy.optimize.brentq` (`const_c`, `recursive_1s`, or `recursive_2s`).
   - `simulate_dispositions()` triggers `CONFIRMED` on `z_i > z_bounds[i]` and `guardrail_lcb >= p_floor`, `REDESIGN` on `guardrail_lcb > p_floor` and `z_i < -z_bounds[i]`, and early `DEAD_END` via conditional power (`cp < futility_cp`) under `design_lift` (or `ucb` mode if requested).
5. **Sample-size planning (`planner.py`):**
   - `required_n_continuous()` accepts either a common `sigma` or unequal arm SDs (`sigma_a`, `sigma_b`).
