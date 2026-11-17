"""Temporal isolation, support, fallback and input alignment for Model 2."""
import numpy as np
import pandas as pd
import pytest
from mlb_at_bat.pitch_result_features import build_pitch_result_features, RESULT_BLOCK_ORDER
from mlb_at_bat.pitch_result_labels import RESULT_CLASSES


def events(rows):
    defaults = {'game_date': '2026-04-01', 'game_pk': 1, 'at_bat_number': 1,
        'pitch_number': 1, 'pitcher': 10, 'batter': 20, 'pitch_type': 'FF',
        'description': 'ball', 'events': None, 'balls': 0, 'strikes': 0,
        'stand': 'R', 'p_throws': 'R', 'inning': 1, 'inning_topbot': 'Top',
        'outs_when_up': 0, 'on_1b': None, 'on_2b': None, 'on_3b': None,
        'bat_score': 1, 'fld_score': 3, 'release_speed': 95., 'plate_x': .5,
        'plate_z': 2., 'pfx_x': -.7, 'pfx_z': 1.5, 'zone': 5}
    return pd.DataFrame([{**defaults, **row} for row in rows])


def build(source, **kwargs):
    return build_pitch_result_features(source, smoothing=2, **kwargs)


def test_current_result_measurements_and_future_columns_cannot_change_own_features():
    source = events([{}, {'pitch_number': 2, 'balls': 1}])
    original = source.copy(deep=True)
    before = build(source)
    changed = source.copy()
    changed.loc[1, ['description', 'events', 'release_speed', 'plate_x', 'zone']] = ['hit_into_play', 'single', 80, -4, 14]
    changed['launch_speed'] = 120
    changed['batter_days_until_next_game'] = 1
    after = build(changed)
    pd.testing.assert_series_equal(before.X.iloc[1], after.X.iloc[1])
    assert before.y.iloc[1] == 'ball' and after.y.iloc[1] == 'in_play'
    assert not {'description', 'events', 'zone', 'release_speed', 'launch_speed', 'pitch_type'} & set(before.X)
    assert before.X.selected_pitch_type.tolist() == ['FF', 'FF']
    pd.testing.assert_frame_equal(source, original)


def test_future_and_other_same_date_game_results_do_not_change_earlier_features():
    source = events([{}, {'game_pk': 2}, {'game_date': '2026-04-02', 'game_pk': 3}])
    before = build(source)
    changed = source.copy()
    changed.loc[1:, 'description'] = 'swinging_strike'
    changed.loc[1:, 'release_speed'] = 60
    after = build(changed)
    pd.testing.assert_frame_equal(before.X.iloc[:2], after.X.iloc[:2])
    assert before.X.pitcher_result_support.tolist() == [0, 0, 2]
    assert before.X.pitcher_recent50_support.tolist() == [0, 0, 0]


def test_selected_pitch_type_is_available_but_current_outcome_never_selects_a_statistic():
    source = events([{'description': 'swinging_strike'},
                     {'game_date': '2026-04-02', 'game_pk': 2},
                     {'game_date': '2026-04-02', 'game_pk': 2, 'pitch_number': 2,
                      'balls': 1, 'pitch_type': 'SL'}])
    bundle = build(source)
    assert bundle.X.pitcher_result_support.tolist() == [0, 1, 0]
    assert bundle.X.batter_result_support.tolist() == [0, 1, 0]
    assert bundle.X.pitcher_result_prob_swinging_strike.iloc[1] > bundle.X.pitcher_result_prob_ball.iloc[1]
    assert set(bundle.blocks) == set(RESULT_BLOCK_ORDER)
    assert bundle.blocks['pitch'] == ['selected_pitch_type']
    assert 'selected_pitch_type' not in bundle.blocks['context']


def test_prior_rate_denominators_and_cold_start_are_explicit():
    source = events([{'description': 'swinging_strike', 'zone': 14},
                     {'pitch_number': 2, 'description': 'foul', 'zone': 5},
                     {'game_date': '2026-04-02', 'game_pk': 2},
                     {'game_date': '2026-04-03', 'game_pk': 3, 'pitcher': 99, 'batter': 88}])
    bundle = build(source)
    x = bundle.X
    assert x.batter_swings_support.tolist() == [0, 0, 2, 0]
    assert x.batter_outside_support.tolist() == [0, 0, 1, 0]
    assert x.batter_whiff_rate.iloc[2] == pytest.approx(.5)
    assert x.batter_contact_rate.iloc[2] == pytest.approx(.5)
    assert x.pitcher_result_support.iloc[-1] == 0
    assert np.isfinite(bundle.baseline_probabilities.to_numpy()).all()
    np.testing.assert_allclose(bundle.baseline_probabilities.sum(axis=1), 1, atol=1e-6)
    assert bundle.baseline_probabilities.columns.tolist() == list(RESULT_CLASSES)
    assert x.pitcher_days_since_appearance.iloc[-1] != x.pitcher_days_since_appearance.iloc[-1]


def test_exclusions_preserve_context_but_not_invented_outcome_history():
    source = events([{},
        {'pitch_number': 2, 'pitch_type': None, 'description': 'automatic_strike'},
        {'pitch_number': 3, 'strikes': 1, 'description': 'foul', 'events': 'catcher_interf'},
        {'pitch_number': 4, 'strikes': 1},
        {'game_date': '2026-04-02', 'game_pk': 2}])
    bundle = build(source)
    assert bundle.metadata.pitch_number.tolist() == [1, 4, 1]
    assert bundle.X.previous_pitch_result.iloc[1] == 'catcher_interference'
    assert bundle.X.pitcher_game_pitch_load.tolist() == [0, 2, 0]
    assert bundle.X.pitcher_result_support.tolist() == [0, 0, 2]
    assert bundle.X.pitcher_recent50_known_support.tolist() == [0, 1, 2]


def test_resumed_game_is_removed_from_all_histories_not_original_table():
    source = events([{'game_pk': 824912, 'game_date': '2026-06-16'},
                     {'game_pk': 2, 'game_date': '2026-06-17'}])
    before = source.copy(deep=True)
    bundle = build(source)
    assert bundle.metadata.game_pk.tolist() == [2]
    assert bundle.X.pitcher_result_support.tolist() == [0]
    assert bundle.X.pitcher_recent50_support.tolist() == [0]
    assert bundle.audit['exclusion_counts']['resumed_game_chronology'] == 1
    pd.testing.assert_frame_equal(source, before)


def test_shuffle_invariance_pa_resets_and_context_validation():
    source = events([{}, {'pitch_number': 2, 'balls': 1}, {'at_bat_number': 2}])
    first = build(source)
    second = build(source.sample(frac=1, random_state=1))
    pd.testing.assert_frame_equal(first.X, second.X)
    assert first.X.previous_pitch_result.tolist() == ['MISSING', 'ball', 'MISSING']
    assert np.isnan(first.X.previous_release_speed.iloc[2])
    assert first.X.prior_matchup_pa_this_game.tolist() == [0, 0, 1]
    with pytest.raises(ValueError, match='Duplicate'):
        build(pd.concat([source, source]))
    with pytest.raises(ValueError, match='Missing'):
        build(source.drop(columns='batter'))
    with pytest.raises(ValueError, match='classes'):
        build(source, classes=['ball', 'foul'])
