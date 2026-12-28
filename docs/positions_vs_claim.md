# Positioning vs. CLAIM and StatEval / `abeval`

- **Binary pairwise win-rate** → [CLAIM](https://github.com/2503e51092-RStack/CLAIM) (`rstack-claim==2.6.2.post2`)
- **Continuous KPI + guardrail + sequential looks** → `claim-continuous`
- **Complementary CIs, permutation tests, and power curves** → `abeval` / StatEval

`claim-continuous` pins `rstack-claim` as a read-only dependency and never modifies `claim_core.py`. Whereas `abeval` / StatEval provide general-purpose confidence intervals, permutation tests, and power curves, `claim-continuous` provides the pre-registered **decision gate** and **sequential disposition state machine**.
