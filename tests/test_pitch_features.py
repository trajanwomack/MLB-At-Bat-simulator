"""Chronology and target-leakage checks for pitch-selection feature blocks."""

import numpy as np
import pandas as pd
import pytest

from mlb_at_bat.pitch_features import build_pitch_features


def events(rows):
    defaults = {
        "game_date": "2026-04-01", "game_pk": 1, "at_bat_number": 1,
        "pitch_number": 1, "pitcher": 10, "batter": 20,
        "pitch_type": "FF", "description": "ball", "balls": 0, "strikes": 0,
        "stand": "R", "p_throws": "R", "inning": 1, "inning_topbot": "Top",
        "outs_when_up": 0, "on_1b": None, "on_2b": None, "on_3b": None,
        "bat_score": 1, "fld_score": 3, "release_speed": 95., "plate_x": .5,
        "plate_z": 2., "pfx_x": -.7, "pfx_z": 1.5, "zone": 5,
    }
    return pd.DataFrame([{**defaults, **row} for row in rows])


def build(frame, **kwargs):
    return build_pitch_features(frame, pitch_classes=["FF", "SL"], smoothing=2, **kwargs)


def test_current_target_and_outcome_are_absent_and_cannot_change_own_features():
    source = events([{}, {"pitch_number": 2, "balls": 1}])
    original = source.copy(deep=True)
    first = build(source)
    changed = source.copy()
    changed.loc[1, ["pitch_type", "description", "release_speed", "plate_x"]] = ["SL", "swinging_strike", 80., -3.]
    second = build(changed)
    pd.testing.assert_series_equal(first.X.iloc[1], second.X.iloc[1])
    assert first.y.iloc[1] == "FF" and second.y.iloc[1] == "SL"
    assert not {"pitch_type", "description", "events", "release_speed", "game_date", "batter_days_until_next_game"} & set(first.X)
    assert set(first.X) == {column for block in first.blocks.values() for column in block}
    assert set(first.categorical_columns) <= set(first.X)
    pd.testing.assert_frame_equal(source, original)


def test_future_perturbations_do_not_change_earlier_rows():
    source = events([
        {}, {"pitch_number": 2, "balls": 1},
        {"game_date": "2026-04-02", "game_pk": 2},
        {"game_date": "2026-04-03", "game_pk": 3},
    ])
    first = build(source)
    changed = source.copy()
    changed.loc[3, ["pitch_type", "description", "release_speed", "zone"]] = ["SL", "swinging_strike", 75., 14]
    second = build(changed)
    pd.testing.assert_frame_equal(first.X.iloc[:3], second.X.iloc[:3])
    pd.testing.assert_frame_equal(first.baseline_probabilities.iloc[:3], second.baseline_probabilities.iloc[:3])


def test_daily_repertoire_and_batter_histories_freeze_and_use_proper_denominators():
    source = events([
        {"description": "swinging_strike", "zone": 14},
        {"pitch_number": 2, "strikes": 1, "description": "foul", "zone": 5},
        {"game_pk": 2, "pitch_type": "SL", "description": "ball", "zone": None},
        {"game_date": "2026-04-02", "game_pk": 3, "pitch_type": "SL"},
    ])
    bundle = build(source)
    X = bundle.X
    assert X.pitcher_prior_support.tolist() == [0, 0, 0, 3]
    assert X.pitcher_prior_prob_FF.iloc[:3].tolist() == [.5] * 3
    # Earlier-date FF support: 2 pitches, 2 swings, 1 known out-of-zone pitch.
    assert X.batter_pitches_support_FF.iloc[-1] == 2
    assert X.batter_swings_support_FF.iloc[-1] == 2
    assert X.batter_outside_support_FF.iloc[-1] == 1
    assert X.batter_chase_rate_FF.iloc[-1] == pytest.approx((1 + 2 * (2 / 3)) / 3)
    assert X.batter_whiff_rate_FF.iloc[-1] == .5
    assert X.batter_contact_rate_FF.iloc[-1] == .5
    assert X.batter_outside_support_SL.iloc[-1] == 0  # Missing zone is not outside.
    assert bundle.baseline_probabilities.sum(axis=1).tolist() == pytest.approx([1] * 4)
    np.testing.assert_allclose(bundle.baseline_probabilities.FF, X.pitcher_prior_prob_FF)


def test_previous_features_reset_at_pa_boundary_and_keep_automatic_context():
    source = events([
        {},
        {"pitch_number": 2, "balls": 1, "pitch_type": None, "description": "automatic_ball", "release_speed": None},
        {"pitch_number": 3, "balls": 2},
        {"at_bat_number": 2, "pitch_number": 1, "batter": 21},
        {"at_bat_number": 2, "pitch_number": 2, "batter": 21, "pitcher": 11, "balls": 1},
    ])
    bundle = build(source)
    X = bundle.X
    assert len(X) == 4
    assert X.previous_pitch_result.tolist() == ["MISSING", "automatic_ball", "MISSING", "ball"]
    assert X.pitcher_game_pitch_load.tolist() == [0, 1, 2, 0]
    assert np.isnan(X.previous_release_speed.iloc[1])
    assert np.isnan(X.previous_release_speed.iloc[2])
    assert X.previous_pitcher_same.tolist() == [0, 1, 0, 0]


def test_repeated_matchup_counts_exact_pitcher_batter_encounters_and_rest_dates():
    source = events([
        {},
        {"at_bat_number": 2, "batter": 21},
        {"at_bat_number": 3},
        {"at_bat_number": 4, "pitcher": 11},
        {"game_date": "2026-04-04", "game_pk": 2},
    ])
    X = build(source).X
    assert X.prior_matchup_pa_this_game.tolist() == [0, 0, 1, 0, 0]
    assert X.pitcher_game_pitch_load.tolist() == [0, 1, 2, 0, 0]
    assert X.pitcher_days_since_appearance.iloc[-1] == 3
    assert X.pitcher_days_since_appearance.iloc[:4].isna().all()


def test_same_day_games_cannot_leak_into_each_other_or_ambiguous_later_recent_window():
    source = events([
        {"game_date": "2026-03-31", "game_pk": 1, "pitch_type": "SL"},
        {"game_pk": 2}, {"game_pk": 3, "pitch_type": "SL"},
        {"game_date": "2026-04-02", "game_pk": 4},
    ])
    first = build(source)
    changed = source.copy()
    changed.loc[1, "pitch_type"] = "SL"
    second = build(changed)
    # Same-day game's date-frozen statistics and recent window are identical.
    pd.testing.assert_series_equal(first.X.iloc[2], second.X.iloc[2])
    assert first.X.pitcher_recent50_support.tolist() == [0, 1, 1, 0]
    assert first.X.pitcher_prior_support.tolist() == [0, 1, 1, 3]


def test_recent_window_is_pre_pitch_bounded_and_excludes_automatic_events():
    source = events([
        {"pitch_type": "SL"},
        {"pitch_number": 2, "balls": 1, "pitch_type": "SL"},
        {"pitch_number": 3, "balls": 2, "pitch_type": None, "description": "automatic_ball"},
        {"pitch_number": 4, "balls": 3},
        {"at_bat_number": 2},
    ])
    X = build(source, recent_window=2).X
    assert X.pitcher_recent2_support.tolist() == [0, 1, 2, 2]
    assert X.pitcher_recent2_prob_SL.tolist() == pytest.approx([.5, 2 / 3, .75, .5])


def test_unknowns_and_count_mismatch_are_filtered_only_after_context():
    source = events([
        {"count_transition_status": "start"},
        {"pitch_number": 2, "balls": 1, "count_transition_status": "inconsistent", "pitch_type": "SL"},
        {"pitch_number": 3, "balls": 2, "count_transition_status": "consistent", "pitch_type": "UN"},
        {"pitch_number": 4, "balls": 3, "count_transition_status": "consistent"},
    ])
    bundle = build(source)
    assert bundle.metadata.pitch_number.tolist() == [1, 4]
    assert bundle.X.previous_pitch_type.tolist() == ["MISSING", "UN"]
    assert bundle.X.pitcher_game_pitch_load.tolist() == [0, 3]
    assert bundle.X.pitcher_recent50_support.tolist() == [0, 3]
    assert bundle.X.pitcher_recent50_known_support.tolist() == [0, 2]


def test_history_is_order_independent_and_hand_split_uses_only_earlier_dates():
    source = events([
        {"stand": "L", "pitch_type": "SL"},
        {"game_date": "2026-04-02", "game_pk": 2, "stand": "R"},
        {"game_date": "2026-04-02", "game_pk": 2, "pitch_number": 2, "stand": "L"},
    ])
    first = build(source)
    second = build(source.sample(frac=1, random_state=4))
    pd.testing.assert_frame_equal(first.X, second.X)
    assert first.X.pitcher_hand_prior_support.tolist() == [0, 0, 1]
    assert first.X.pitcher_hand_prior_prob_SL.iloc[2] > first.X.pitcher_hand_prior_prob_SL.iloc[1]


def test_invalid_contracts_fail_clearly():
    frame = events([{}])
    with pytest.raises(ValueError, match="Duplicate"):
        build(pd.concat([frame, frame]))
    with pytest.raises(ValueError, match="Missing"):
        build(frame.drop(columns="batter"))
    with pytest.raises(ValueError, match="mapping"):
        build(frame, pitch_type_mapping={"FF": "OTHER"})


def test_future_unseen_valid_types_use_other_without_learning_taxonomy_from_future():
    source = events([
        {"pitch_type": " ff "},
        {"game_date": "2026-04-02", "game_pk": 2, "pitch_type": "NEW"},
        {"game_date": "2026-04-03", "game_pk": 3, "pitch_type": "PO"},
        {"game_date": "2026-04-04", "game_pk": 4, "pitch_type": "UNKNOWN"},
    ])
    bundle = build_pitch_features(source, pitch_classes=["FF", "OTHER"], pitch_type_mapping={"FF": "FF"})
    assert bundle.y.tolist() == ["FF", "OTHER"]
    assert bundle.metadata.raw_pitch_type.tolist() == ["FF", "NEW"]
    changed = source.copy()
    changed.loc[1, "pitch_type"] = "SOMETHINGELSE"
    second = build_pitch_features(changed, pitch_classes=["FF", "OTHER"], pitch_type_mapping={"FF": "FF"})
    pd.testing.assert_frame_equal(bundle.X, second.X)
