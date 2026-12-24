"""Publishable aggregate results for the first two Phase 3B fits."""
import argparse
import json

import pandas as pd

from mlb_at_bat.artifact_security import require_private_model_directory
from mlb_at_bat.hitter_evaluation import paired_gain, review_period
from mlb_at_bat.hitter_experiment import PERIODS, frozen_models
from mlb_at_bat.hitter_match import load_evaluated
from mlb_at_bat.hitter_profiles import GROUPS
from mlb_at_bat.model_cli import predict_private_examples
from mlb_at_bat.pitch_features import KEY
from mlb_at_bat.profile_score import LIMITS


def report(paths):
    models = frozen_models()
    frames, reports, timings = {}, {}, {}
    for mode, path in zip(('off', 'both'), paths, strict=True):
        directory = require_private_model_directory(path)
        profile = directory / 'profile'
        _, adapter = load_evaluated(profile, models)
        spec = adapter.model.manifest['hitter_contract']
        if tuple(spec['groups']) != GROUPS or spec.get('prior_season', 'off') != mode:
            raise ValueError('Expected complete reference and combined profiles in that order')
        probs = predict_private_examples('selection', profile, profile / 'example_features.parquet')
        if probs.empty or not probs.sum(axis=1).sub(1).abs().lt(1e-6).all():
            raise ValueError('Private inference check failed')
        frames[mode] = pd.read_parquet(directory / 'private_paired_gains.parquet').set_index(
            ['period', *KEY, 'target'], verify_integrity=True).sort_index()
        reports[mode] = json.loads((directory / 'aggregate.json').read_bytes())
        benchmark = json.loads((directory / 'benchmark.json').read_bytes())
        timings[mode] = {name: benchmark[name] for name in (
            'base_features_seconds', 'profile_seconds', 'pre_fit_seconds',
            'fit_seconds', 'peak_rss_kib', 'wall_seconds', 'trees', 'model_bytes')}
    reference, combined = frames['off'], frames['both']
    pd.testing.assert_frame_equal(reference.drop(columns='baseline_gain'),
                                  combined.drop(columns='baseline_gain'))
    comparisons = {}
    for period in PERIODS:
        data = reference.loc[period]
        gain = combined.loc[period].baseline_gain - data.baseline_gain
        game = data.index.get_level_values('game_pk')
        history = {}
        for player in ('pitcher', 'hitter'):
            for label, mask in [('sparse', data[player + '_support'].lt(100)),
                                ('established', data[player + '_support'].ge(100))]:
                history[player + '_' + label] = dict(rows=int(mask.sum()), games=game[mask].nunique())
                if mask.sum() >= 100 and game[mask].nunique() >= 5:
                    history[player + '_' + label]['paired'] = paired_gain(game[mask], gain[mask])
        pair = dict(paired=paired_gain(game, gain), history_groups=history)
        off = reports['off']['arms']['profile'][period]
        both = reports['both']['arms']['profile'][period]
        if period == PERIODS[0]:
            pair['screen'] = review_period(
                dict(frozen=off, frozen_batch_seconds=reports['both']['periods'][period]['frozen_batch_seconds']),
                dict(pair, top_label_ece=both['top_label_ece'],
                     macro_classwise_ece=both['macro_classwise_ece'], batch_seconds=both['batch_seconds']),
                **LIMITS)
        comparisons[period] = pair
    return dict(combined_vs_reference=comparisons, vs_frozen=reports, benchmark=timings,
                estimated_hours_for_next_two=sum(t['wall_seconds'] for t in timings.values()) / 3600)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs=2)
    print(json.dumps(report(parser.parse_args().paths), indent=2))
