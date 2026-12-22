"""No season data or private weights required."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mlb_at_bat.feature_history import FeatureHistoryStore
from mlb_at_bat.hitter_evaluation import paired_gain, review_period, statistical_comparator
from mlb_at_bat.hitter_experiment import augment, fit_candidate, partitions, predict, new_run
from mlb_at_bat.hitter_match import paired_simulations
from mlb_at_bat.hitter_profiles import ARMS, HitterProfiles, contract, pa_counts, schema
from mlb_at_bat.pitch_features import build_pitch_features
from mlb_at_bat.pitch_result_features import build_pitch_result_features
from mlb_at_bat.simulation_state import PitchCharacteristics, advance_state
from test_feature_history import events, manifests, assert_features


def source():
    frame = events().assign(pa_outcome_eligible=False, is_terminal_pa_event=False)
    frame.loc[2, ['description', 'events', 'pa_outcome_eligible', 'is_terminal_pa_event']] = [
        'hit_into_play', 'double', True, True]
    return frame


def test_pa_bookkeeping():
    labels = ['single', 'double', 'triple', 'home_run', 'strikeout_double_play', 'walk',
              'intent_walk', 'hit_by_pitch', 'sac_fly_double_play', 'sac_bunt', 'catcher_interf']
    frame = pd.DataFrame(dict(events=labels, game_pk=10, at_bat_number=range(len(labels)),
                              pa_outcome_eligible=True, is_terminal_pa_event=True))
    counts = pa_counts(frame).sum()
    assert counts.to_dict() == dict(pa=11, ab=5, obp_den=9, hr=1, iso=6, obp=7, walk=2, k=1)
    with pytest.raises(ValueError, match='Multiple'):
        pa_counts(pd.concat([frame, frame], ignore_index=True))
    frame.loc[3, 'pa_outcome_eligible'] = False
    assert pa_counts(frame).hr.sum() == 0


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('kind', ['selection', 'result'])
def test_training_serving_parity_and_fixed_simulated_profiles(kind, arm, monkeypatch):
    if arm == 'speed':
        fixture = pd.DataFrame(dict(h_sprint_speed=[27.2], h_competitive_runs=[25]),
                               index=[20], dtype='float32')
        monkeypatch.setattr('mlb_at_bat.hitter_profiles.speed_table', lambda _: fixture)
    m1, m2 = manifests()
    frame = source()
    spec = contract(kind, arm, m1)
    base = m1 if kind == 'selection' else m2
    bundle = (build_pitch_features(frame, pitch_classes=m1['classes'],
                                   pitch_type_mapping=m1['taxonomy']['mapping'], include_batter=False)
              if kind == 'selection' else build_pitch_result_features(frame))
    x = augment(frame, bundle, spec)
    cols, cats = schema(base, spec)
    base.update(hitter_contract=spec, feature_columns=cols, categorical_columns=cats)
    store = FeatureHistoryStore(frame, m1, m2)
    for i, row in bundle.metadata.iterrows():
        provider, state = store.from_observed_query((row.game_pk, row.at_bat_number, row.pitch_number))

        def features(s):
            if kind == 'selection':
                return provider.selection_features(s)
            return provider.result_features(s, row.pitch_type)

        actual = features(state)
        assert_features(actual, x.loc[[i], cols].reset_index(drop=True))
        after = advance_state(state, 'ball', pitch_type='FF', source_description='ball',
                              characteristics=PitchCharacteristics(95., 0., 2., -.3, 1.))
        pd.testing.assert_frame_equal(features(after).filter(regex='^h_'), actual.filter(regex='^h_'))
    if arm == 'identity':
        assert ('batter_id' in cats) == (kind == 'selection')
    base['hitter_contract'] = {**spec, 'version': 'unexpected'}
    with pytest.raises(ValueError, match='contract'):
        FeatureHistoryStore(frame, m1, m2)


@pytest.mark.parametrize('kind', ['selection', 'result'])
@pytest.mark.parametrize('arm', ['offense', 'power', 'discipline', 'tendencies'])
def test_cutoffs_doubleheaders_missing_support_and_future_mutation(kind, arm):
    frame = source()
    spec = contract(kind, arm, manifests()[0])
    date = pd.Timestamp('2026-04-02')
    frame.loc[1, 'zone'] = np.nan
    changed = frame.loc[[*frame.index, 0]].reset_index(drop=True)
    changed.loc[len(frame), ['game_pk', 'game_date', 'pitch_type', 'zone']] = [777, date, 'SL', 12]
    changed.loc[changed.game_date >= date, ['description', 'events']] = ['hit_into_play', 'home_run']
    original = HitterProfiles(frame, spec)
    modified = HitterProfiles(changed, spec)
    a = original.lookup(date, 20, 'R', 'FF')
    pd.testing.assert_series_equal(pd.Series(a), pd.Series(modified.lookup(date, 20, 'R', 'FF')))
    if arm == 'power':
        assert a['h_pa'] == 0 and original.lookup(date, 21, 'R', 'FF')['h_ab'] == 1
    elif arm == 'discipline':
        assert a['h_swings'] == 1 and a['h_zone_known'] == 1
    elif arm == 'offense':
        assert a['h_outside'] == 0 and a['h_pa'] == 0 and a['h_zone_known'] == 1
        assert original.lookup(date, 21, 'R', 'FF')['h_iso'] == 1
        assert np.isnan(original.lookup(date, 21, 'R', 'FF')['h_chase'])
    else:
        assert a['h_hand_pitches'] == 2
        assert original.lookup(date, 20, 'L', 'FF')['h_hand_pitches'] == 0
        other = original.lookup(date, 20, 'R', 'CH')
        if kind == 'selection':
            assert a == other
            assert sum(v for k, v in a.items() if k.startswith('h_excess_mix_')) == pytest.approx(0, abs=1e-7)
        else:
            assert a['h_pitches_selected'] == 1 and other['h_pitches_selected'] == 0


def test_resumed_game_and_prior_season_do_not_cross_contracts():
    frame = source()
    frame.loc[frame.game_pk == 1, 'game_pk'] = 824912
    frame = frame.loc[[0, *frame.index]].reset_index(drop=True)
    frame.loc[0, ['game_pk', 'game_date']] = [6, pd.Timestamp('2025-06-01')]
    for kind, expected in [('selection', 2), ('result', 0)]:
        spec = contract(kind, 'offense', manifests()[0])
        p = HitterProfiles(frame, spec).lookup(pd.Timestamp('2026-04-02'), 20, 'R', 'FF')
        assert p['h_pitches'] == expected
    with pytest.raises(ValueError, match='2026'):
        partitions(frame.game_date)


def test_paired_game_bootstrap_and_comparator():
    gain = paired_gain([1, 1, 2], [1, 3, -1])
    assert gain['mean_gain'] == 1
    assert gain['game_bootstrap_95'] == [-1, 2]
    assert paired_gain([1], [2])['game_bootstrap_95'] is None
    bundle = SimpleNamespace(y=pd.Series(['FF', 'FF', 'SL']),
        metadata=pd.DataFrame(dict(game_date=[1, 1, 2], batter=[1, 1, 1])),
        baseline_probabilities=pd.DataFrame(dict(FF=[.6, .6, .1], SL=[.4, .4, .9])))
    p, support = statistical_comparator(bundle, ['FF', 'SL'])
    assert support.tolist() == [0, 0, 2]
    assert p.FF.iloc[0] == .6 and p.FF.iloc[-1] > .1
    np.testing.assert_allclose(p.sum(axis=1), 1)


def test_matched_attempts_keep_failures_and_equal_seeds():
    calls = []

    class Fake:
        def simulate(self, key, n, seed):
            calls.append((key, seed))
            if key[0] == 2:
                raise ValueError('unsupported')
            return SimpleNamespace(summary=dict(status_counts={'terminal': 1, 'event_limit': 1},
                failure_error_type_counts={}, terminal_event_counts={'walk': 1}))

    chosen = pd.DataFrame(dict(game_pk=[1, 2], at_bat_number=1, starting_pitch_number=1,
                               comparison_outcome='walk'))
    r = paired_simulations(dict(frozen=Fake(), challenger=Fake()), chosen, 2, 21)
    assert calls[:2] == calls[2:]
    assert r['frozen']['unresolved'] == 3 and r['frozen']['attempts'] == 4
    assert r['frozen']['all_attempt_brier'] == 1.25
    assert r['paired_brier_gain']['mean_gain'] == 0


@pytest.mark.parametrize('kind', ['selection', 'result'])
def test_tiny_synthetic_private_fit_reload(tmp_path, kind):
    pytest.importorskip('catboost')
    m1, m2 = manifests()
    spec = contract(kind, 'identity', m1)
    base = m1 if kind == 'selection' else m2
    base.update(classes=['FF', 'SL'] if kind == 'selection' else ['ball', 'foul'],
                feature_columns=['balls'] if kind == 'selection' else ['balls', 'batter_id'],
                categorical_columns=[] if kind == 'selection' else ['batter_id'],
                source={}, model_sha256='fixture', history_protocol='fixture')
    base['config'].update(iterations=2, depth=2)
    frame = pd.DataFrame(dict(balls=[0, 1] * 30, batter_id=['1', '2'] * 30))
    y = pd.Series(base['classes'] * 30)
    parts = partitions(pd.Series(['2026-07-31'] * 40 + ['2026-08-01'] * 10 + ['2026-09-01'] * 10))
    directory = tmp_path / 'data/models'
    directory.mkdir(parents=True)
    adapter = fit_candidate(frame, y, parts, base, spec, directory / kind, 1, project_root=tmp_path,
                            checkpoint=kind == 'selection')
    p, _ = predict(adapter, frame, parts['september_repeated_diagnostic'], 1)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert adapter.model.manifest['hitter_contract'] == spec
    examples = pd.read_parquet(directory / kind / 'example_features.parquet')
    assert list(examples) == adapter.model.manifest['feature_columns']
    np.testing.assert_allclose(adapter.predict_proba(examples), p)
    if kind == 'selection':
        assert (directory / 'checkpoints/training.cbsnapshot').stat().st_size
        previous = directory / 'previous'
        previous.mkdir()
        (directory / 'checkpoints').rename(previous / 'checkpoints')
        restored = fit_candidate(frame, y, parts, base, spec, directory / 'restored', 1,
                                 project_root=tmp_path, checkpoint=True, resume_from=previous)
        np.testing.assert_allclose(restored.predict_proba(examples), p)
        (previous / 'checkpoints/signature.json').write_text('{}')
        (directory / 'changed').mkdir()
        with pytest.raises(ValueError, match='matching snapshot'):
            fit_candidate(frame, y, parts, base, spec, directory / 'changed/model', 1,
                          project_root=tmp_path, checkpoint=True, resume_from=previous)
    with pytest.raises(ValueError):
        new_run(tmp_path / 'public')


def test_candidate_review_requires_support_and_credible_gain():
    limits = dict(min_gain=.001, max_ece_increase=.001, max_group_loss=.001, max_cost_ratio=2)
    calibration = dict(top_label_ece=.01, macro_classwise_ece=.002)
    frozen = dict(frozen=calibration, frozen_batch_seconds=1)
    metrics = dict(**calibration, batch_seconds=1.5, history_groups={},
                   paired=dict(mean_gain=.002, game_bootstrap_95=[.001, .003]))
    assert not review_period(frozen, metrics, **limits)['passes_screen']
    metrics['history_groups']['example'] = dict(paired=dict(mean_gain=0))
    assert review_period(frozen, metrics, **limits)['passes_screen']
    metrics['paired']['game_bootstrap_95'] = [-.001, .003]
    assert not review_period(frozen, metrics, **limits)['passes_screen']
