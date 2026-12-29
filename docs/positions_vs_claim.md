# Positioning vs. CLAIM and StatEval / `abeval`

- Binary pairwise win-rate (`H0: p <= 0.55`): [CLAIM](https://github.com/2503e51092-RStack/CLAIM) (frozen `v2.6.2` `src/claim_core.py`, SHA-256 prefix `c630e0b948ba47a3`).
- Continuous KPI with guardrail and exact MVN O'Brien-Fleming sequential looks: `claim-continuous`.
- General CIs, permutation tests, and power curves: `abeval` / StatEval.

`claim-continuous` is standalone and does not import `rstack-claim` or `claim_core.py` at runtime. Its `ContinuousSanitizer` replaces wrapping `CLAIM v2.6.2`'s `TextLengthSanitizer` (`RIDGE_ALPHA=1.0`, `deg=1`, `clip=True` default, centered residualization).

## Sanitizer and test limits

- `ContinuousSanitizer` handles **degree-1 linear** confounding only (`score - C @ slope`, `ridge_alpha=0.0`, `clip=False` default). Quadratic, logarithmic, and threshold length effects pass through.
- Continuous KPIs are more sensitive to tail length confounding than binary win rates. Always pass `df_ref=df_control` to `slope_se_extra()` when both arms share the same fitted slope so common shifts cancel.
- Under zero-inflated nulls with strongly unequal conversion rates (`p_A=0.15, p_B=0.24, Delta=0`, LogNormal `sigma=1.0`), both Welch-LCB and pooled-null studentized bootstrap-t exceed nominal one-sided `alpha=0.01` (`~0.014-0.020`).
