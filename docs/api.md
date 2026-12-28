# API Reference

- `claim_continuous.core`: `ClaimConfig`, `Disposition`, `GateResult`, `validate_preregistered_manifest`
- `claim_continuous.margin_gate`: `welch_lcb`, `bootstrap_lcb`, `margin_decision`
- `claim_continuous.guardrail_gate`: `clopper_pearson_lcb`, `guardrail_decision`
- `claim_continuous.sequential`: `obf_spending`, `pocock_spending`, `alpha_at_look`, `plan_looks`, `verify_judge_version`
- `claim_continuous.dispositions`: `disposition`, `can_stop`
- `claim_continuous.sanitizer`: `ContinuousSanitizer`
- `claim_continuous.planner`: `required_n_continuous`, `binarization_penalty`, `power_curve`
- `claim_continuous.sim`: `simulate_gating_power`, `simulate_dispositions`
