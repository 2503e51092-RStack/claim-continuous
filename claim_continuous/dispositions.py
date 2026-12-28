"""Sequential disposition state machine (CONFIRMED, REDESIGN, DEAD_END, PURSUE)."""
from __future__ import annotations

from .core import Disposition


def disposition(
    pass_margin: bool,
    pass_guardrail: bool,
    delta_negative: bool,
    p_b_above_floor: bool,
    n_req: float,
    n_max: float,
) -> Disposition:
    """Determine checkpoint disposition with explicit precedence:

    1. Both margin and guardrail pass -> CONFIRMED
    2. Guardrail/floor holds while observed lift is negative -> REDESIGN (beats DEAD_END)
    3. Required sample size exceeds N_max -> DEAD_END
    4. Otherwise -> PURSUE
    """
    if pass_margin and pass_guardrail:
        return Disposition.CONFIRMED
    if p_b_above_floor and delta_negative:
        return Disposition.REDESIGN
    if n_req > n_max:
        return Disposition.DEAD_END
    return Disposition.PURSUE


def can_stop(disp: Disposition, look: int, n_looks: int) -> bool:
    """Return True if campaign must terminate at `look` (terminal state or final look reached)."""
    if disp in (Disposition.CONFIRMED, Disposition.REDESIGN, Disposition.DEAD_END):
        return True
    return look >= n_looks
