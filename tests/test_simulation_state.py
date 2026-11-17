"""Baseball count semantics, terminal boundaries and immutable observed context."""

from dataclasses import FrozenInstanceError, replace

import pytest

from mlb_at_bat.simulation_state import (
    PAOutcome, PAState, PitchCharacteristics, PitchRecord, PitchResult, advance_state,
)


def test_four_balls_end_pa_without_resolving_bases_or_outs():
    original = PAState(10, 20, outs=2, occupied_bases=(True, True, False), physical_pitches_today=60)
    state = original
    for index in range(4):
        state = advance_state(state, "ball", pitch_type="FF")
        assert state.terminal == (index == 3)
    assert state.balls == 4 and state.terminal_outcome == PAOutcome.WALK
    assert state.outs == 2 and state.occupied_bases == original.occupied_bases
    assert state.physical_pitches_today == 64 and state.event_depth == 4
    assert original.balls == 0 and original.history == ()
    with pytest.raises(ValueError, match="terminal"):
        advance_state(state, "ball", pitch_type="FF")


@pytest.mark.parametrize("result", ["called_strike", "swinging_strike", "foul_tip", "foul_bunt"])
def test_third_strike_variants_end_pa_but_do_not_assert_batter_retired(result):
    state = advance_state(PAState(10, 20, balls=3, strikes=2), result, pitch_type="SL")
    assert state.terminal_outcome == PAOutcome.STRIKEOUT and state.strikes == 3
    # An uncaught third strike can require base advancement and out resolution.
    assert state.outs == 0 and state.occupied_bases == (False, False, False)


def test_ordinary_two_strike_fouls_stay_live_and_earlier_foul_counts_as_strike():
    state = PAState(10, 20)
    state = advance_state(state, "foul", pitch_type="FF")
    assert state.strikes == 1
    state = advance_state(state, "foul", pitch_type="FF")
    for _ in range(4):
        state = advance_state(state, "foul", pitch_type="FF")
    assert state.strikes == 2 and not state.terminal and state.event_depth == 6


@pytest.mark.parametrize("result,outcome", [("in_play", PAOutcome.BALL_IN_PLAY),
                                           ("hit_by_pitch", PAOutcome.HIT_BY_PITCH)])
def test_immediate_terminal_results_preserve_count_and_unresolved_game_context(result, outcome):
    start = PAState(10, 20, balls=2, strikes=1, occupied_bases=(True, False, True), pitcher_score_lead=-3)
    state = advance_state(start, result, pitch_type="CH")
    assert state.terminal_outcome == outcome and (state.balls, state.strikes) == (2, 1)
    assert state.occupied_bases == start.occupied_bases and state.pitcher_score_lead == -3


def test_automatic_events_change_count_and_depth_but_not_physical_workload():
    state = PAState(10, 20, balls=3, physical_pitches_today=70)
    walked = advance_state(state, "automatic_ball")
    assert walked.terminal_outcome == PAOutcome.WALK
    assert walked.physical_pitches_today == 70 and walked.event_depth == 1
    struck = advance_state(PAState(10, 20, strikes=2), "automatic_strike")
    assert struck.terminal_outcome == PAOutcome.STRIKEOUT and struck.physical_pitches_today == 0
    with pytest.raises(ValueError, match="Automatic"):
        advance_state(state, "automatic_ball", pitch_type="FF")


def test_observed_snapshot_is_deeply_frozen_and_records_validate_measurements():
    snapshot = {"pitcher": {"counts": [5, 10]}, "support": 15}
    state = PAState(10, 20, historical_snapshot=snapshot)
    snapshot["pitcher"]["counts"][0] = 999
    assert state.historical_snapshot["pitcher"]["counts"] == (5, 10)
    with pytest.raises(TypeError):
        state.historical_snapshot["support"] = 99
    with pytest.raises(FrozenInstanceError):
        state.balls = 1
    measurements = PitchCharacteristics(95, .2, 2.5, -.6, 1.4)
    advanced = advance_state(state, "ball", pitch_type="FF", characteristics=measurements)
    assert advanced.history[0].characteristics == measurements
    assert advanced.historical_snapshot == state.historical_snapshot


@pytest.mark.parametrize("kwargs", [
    {"balls": 4}, {"strikes": 3}, {"outs": 3}, {"outs": -1}, {"inning": 0},
    {"pitcher_id": True}, {"batter_id": 0}, {"physical_pitches_today": -1},
    {"batter_hand": "S"}, {"inning_half": "Bottom"}, {"occupied_bases": (1, 0, 0)},
    {"historical_snapshot": {"future": float("nan")}}, {"pitcher_score_lead": 1.5},
    {"history": (PitchRecord("FF", PitchResult.BALL),)},
    {"terminal_outcome": "walk"}, {"terminal_outcome": "strikeout"},
])
def test_invalid_states_fail_clearly(kwargs):
    arguments = {"pitcher_id": 10, "batter_id": 20, **kwargs}
    with pytest.raises(ValueError):
        PAState(**arguments)


@pytest.mark.parametrize("measurements", [(0, 0, 2, 0, 1), (95, float("nan"), 2, 0, 1),
                                          (95, 0, float("inf"), 0, 1)])
def test_invalid_characteristics_rejected(measurements):
    with pytest.raises(ValueError):
        PitchCharacteristics(*measurements)


def test_history_cannot_hide_or_continue_after_a_terminal_result():
    terminal_record = PitchRecord('FF', PitchResult.IN_PLAY)
    with pytest.raises(ValueError, match="Terminal result"):
        PAState(10, 20, history=(terminal_record,), event_depth=1, physical_pitches_today=1)
    with pytest.raises(ValueError, match="continue after"):
        PAState(10, 20, history=(terminal_record, PitchRecord('FF', PitchResult.BALL)),
                event_depth=2, physical_pitches_today=2)
    with pytest.raises(ValueError, match='incompatible'):
        advance_state(PAState(10, 20), 'ball', pitch_type='FF', source_description='called_strike')
