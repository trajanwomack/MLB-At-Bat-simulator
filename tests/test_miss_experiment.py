from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mlb_at_bat.miss_experiment import (
    MEASURED_COLUMN, add_distance_interactions, fit_variants, lagged_tracking,
    paired_game_bootstrap, run_miss_experiment, shared_cohort,
)


def events(rows):
    defaults = dict(game_date=pd.Timestamp('2026-07-01'), game_pk=1,
                    at_bat_number=1, pitch_number=1, pitcher=10, batter=20,
                    description='swinging_strike', miss_distance=2.)
    return pd.DataFrame([{**defaults, **row} for row in rows])


def test_lag_uses_only_preceding_event_and_never_crosses_pa():
    source = events([{}, {'pitch_number': 2, 'miss_distance': 4.},
                     {'pitch_number': 3, 'miss_distance': 8.},
                     {'at_bat_number': 2, 'pitch_number': 1}])
    first = lagged_tracking(source)
    changed = source.copy()
    changed.loc[1, 'miss_distance'] = 99.
    second = lagged_tracking(changed)
    assert first.loc[(1, 1, 2), MEASURED_COLUMN] == second.loc[(1, 1, 2), MEASURED_COLUMN] == 2
    assert first.loc[(1, 1, 3), MEASURED_COLUMN] == 4
    assert second.loc[(1, 1, 3), MEASURED_COLUMN] == 99
    assert not first.loc[(1, 2, 1), 'shared_eligible']
    pd.testing.assert_frame_equal(first, lagged_tracking(source.sample(frac=1, random_state=1)))


def test_auto_events_bunts_takes_tips_missing_and_player_changes_are_not_measured_whiffs():
    rows = []
    for game, description in enumerate(['automatic_ball', 'missed_bunt', 'foul_tip', 'ball', 'swinging_strike_blocked'], 1):
        rows.extend([{'game_pk': game, 'description': description}, {'game_pk': game, 'pitch_number': 2}])
    tracking = lagged_tracking(events(rows))
    assert tracking.shared_eligible.sum() == 1
    source = events([{}, {'pitch_number': 2, 'pitcher': 11}])
    assert not lagged_tracking(source).shared_eligible.any()
    source = events([{'miss_distance': np.nan}, {'pitch_number': 2}])
    assert not lagged_tracking(source).shared_eligible.any()
    source = events([{'miss_distance': 0.}, {'pitch_number': 2}])
    assert not lagged_tracking(source).shared_eligible.any()


def fixture_bundle():
    dates = [pd.Timestamp('2026-07-01')] * 2 + [pd.Timestamp('2026-08-01')] * 2
    metadata = pd.DataFrame({'game_date': dates, 'game_pk': [1, 2, 3, 4],
                             'at_bat_number': [1] * 4, 'pitch_number': [2] * 4})
    X = pd.DataFrame({'previous_release_speed': [90.] * 4, 'previous_plate_x': [.2] * 4,
                      'previous_plate_z': [2.] * 4, 'balls': [0., 1., 0., 1.],
                      'strikes': [1.] * 4, 'previous_pitch_type': ['FF', 'SL'] * 2})
    bundle = SimpleNamespace(X=X, y=pd.Series(['FF', 'SL'] * 2), metadata=metadata)
    tracking = metadata[['game_pk', 'at_bat_number', 'pitch_number']].set_index(['game_pk', 'at_bat_number', 'pitch_number'])
    tracking[MEASURED_COLUMN] = [1., 2., 3., 4.]
    tracking['shared_eligible'] = True
    manifest = {'classes': ['FF', 'SL'], 'feature_columns': list(X), 'categorical_columns': ['previous_pitch_type']}
    return bundle, tracking, manifest


def test_variants_share_exact_rows_targets_and_fixed_classes():
    bundle, tracking, manifest = fixture_bundle()
    cohort = shared_cohort(bundle, tracking, manifest)
    assert len(cohort['X']) == len(cohort['y']) == len(cohort['metadata']) == 4
    assert cohort['train_class_support'] == {'FF': 1, 'SL': 1}
    assert MEASURED_COLUMN not in cohort['variants']['existing']
    assert MEASURED_COLUMN in cohort['variants']['miss_distance']
    assert 'miss_distance_x_strikes' in cohort['variants']['distance_interactions']
    assert not {'miss_alignment', 'early_late', 'timing_error'} & set(cohort['X'])
    bad = SimpleNamespace(X=bundle.X, y=pd.Series(['FF'] * 4), metadata=bundle.metadata)
    with pytest.raises(ValueError, match='lacks fixed target classes'):
        shared_cohort(bad, tracking, manifest)


def test_interactions_do_not_fit_bins_on_future_data():
    bundle, tracking, manifest = fixture_bundle()
    X = bundle.X.copy()
    X[MEASURED_COLUMN] = [1., 2., 3., 4.]
    first, _, _ = add_distance_interactions(X)
    X.loc[3, MEASURED_COLUMN] = 500
    second, _, _ = add_distance_interactions(X)
    pd.testing.assert_frame_equal(first.iloc[:3], second.iloc[:3])


def test_paired_bootstrap_is_seeded_game_clustered_and_correct_direction():
    y = ['FF', 'SL', 'FF', 'SL']
    base = np.array([[.5, .5]] * 4)
    candidate = np.array([[.8, .2], [.2, .8]] * 2)
    first = paired_game_bootstrap(y, base, candidate, ['FF', 'SL'], [1, 1, 2, 2], resamples=40)
    second = paired_game_bootstrap(y, base, candidate, ['FF', 'SL'], [1, 1, 2, 2], resamples=40)
    assert first == second
    assert first['games'] == 2
    assert first['mean_log_loss_improvement'] == pytest.approx(np.log(1.6))
    assert first['game_cluster_bootstrap_95_interval'][0] > 0


def test_experiment_rejects_public_output_and_invalid_budget(tmp_path):
    with pytest.raises(ValueError, match='private'):
        run_miss_experiment('missing.parquet', tmp_path / 'reports', project_root=tmp_path)
    with pytest.raises(ValueError, match='iterations'):
        run_miss_experiment('missing.parquet', 'data/models/new', iterations=500, project_root=tmp_path)


def test_real_toy_ablations_save_weights_only_to_explicit_private_directory(tmp_path):
    pytest.importorskip('catboost')
    bundle, tracking, manifest = fixture_bundle()
    cohort = shared_cohort(bundle, tracking, manifest)
    # Bernoulli subsampling needs more than two toy training observations.
    indices = [0, 1] * 10 + [2, 3] * 4
    for name in ['X', 'y', 'metadata']:
        cohort[name] = cohort[name].iloc[indices].reset_index(drop=True)
    directory = tmp_path / 'data/models/experiment'
    directory.mkdir(parents=True)
    report = fit_variants(cohort, directory, iterations=2, threads=1)
    assert report['training_rows'] == 20 and report['august_rows'] == 8
    assert set(report['variants']) == {'existing', 'miss_distance', 'distance_interactions'}
    assert len(list(directory.glob('*.cbm'))) == 3
    for variant in report['variants'].values():
        assert variant['class_counts'] == {'FF': 4, 'SL': 4}
