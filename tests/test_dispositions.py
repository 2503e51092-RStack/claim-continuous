from claim_continuous.core import Disposition
from claim_continuous.dispositions import can_stop, disposition


def test_all_four_dispositions_reachable():
    assert disposition(True, True, False, True, 100, 600) == Disposition.CONFIRMED
    assert disposition(False, True, True, True, 800, 600) == Disposition.REDESIGN
    assert disposition(False, True, False, True, 800, 600) == Disposition.DEAD_END
    assert disposition(False, True, False, True, 300, 600) == Disposition.PURSUE


def test_redesign_beats_dead_end_precedence():
    # Both delta_negative & p_b_above_floor AND n_req > n_max hold -> REDESIGN wins
    d = disposition(
        pass_margin=False,
        pass_guardrail=True,
        delta_negative=True,
        p_b_above_floor=True,
        n_req=999999.0,
        n_max=600.0,
    )
    assert d == Disposition.REDESIGN


def test_terminal_vs_pursue_can_stop():
    assert can_stop(Disposition.CONFIRMED, 1, 3) is True
    assert can_stop(Disposition.REDESIGN, 1, 3) is True
    assert can_stop(Disposition.DEAD_END, 2, 3) is True
    assert can_stop(Disposition.PURSUE, 1, 3) is False
    assert can_stop(Disposition.PURSUE, 3, 3) is True
