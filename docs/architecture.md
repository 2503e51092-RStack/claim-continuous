# `claim-continuous` Architecture

`claim-continuous` implements a pre-registered **dual-gate** and **sequential disposition engine** for continuous KPIs while pinning CLAIM's frozen `claim_core.py` (`rstack-claim==2.6.1`) for confounder residualisation and split hygiene.

## Components

1. **Pre-Registration & Manifest Lock (`core.py`, `sequential.py`):**
   - `ClaimConfig` freezes `delta_0`, `p_floor`, `alpha`, `n_looks`, `spending_function`, `n_max`, and `judge_version`.
   - `verify_judge_version()` invalidates sequential spending if the judge model or prompt changes mid-campaign.
2. **Confounder Residualisation (`sanitizer.py`):**
   - Implements train-fitted uncentered slope-only residualisation (`score - C @ slope`, `ridge_alpha=0.0`, explicit `clip=False` default) with full-content SHA-256 fingerprinting and optional train/eval ID disjointness checks.
3. **Dual Gate (`margin_gate.py` + `guardrail_gate.py`):**
   - **Box 2A (Margin Gate):** One-sided Welch–Satterthwaite LCB or pooled-null studentized bootstrap-t LCB (`n_boot=5000` default; Table II uses `n_boot=1000`) on `mean(y_b) - mean(y_a) >= delta_0`, assuming independent unpaired observations (with optional `se_extra` for train-slope uncertainty).
   - **Box 2B (Guardrail Gate):** Exact Clopper–Pearson LCB on `k_b / n_b >= p_floor` to block discount traps.
4. **O’Brien–Fleming Sequential Spending & Dispositions (`sequential.py`, `dispositions.py`):**
   - Allocates incremental `alpha_look` via Lan–DeMets OBF spending (union-bound conservative two-sided curve).
   - Maps checkpoint outcomes to `CONFIRMED`, `REDESIGN`, `DEAD_END`, or `PURSUE` (with `REDESIGN` taking precedence over `DEAD_END`, and CI-based futility stopping in `sim.py`).
