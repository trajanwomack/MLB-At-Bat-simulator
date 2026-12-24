"""Score a saved selection subset without fitting. Aggregate outputs only."""
import argparse
from statistics import median

import pandas as pd

from .artifact_security import require_private_model_directory
from .expanded_validation import write_json
from .hitter_evaluation import compare, losses, paired_gain, review_period
from .hitter_experiment import (EVENTS, PERIODS, SOURCE_COLUMNS, augment, build_bundle,
                                frozen_models, predict)
from .hitter_profiles import VERSION, profile_contract, schema
from .pitch_features import KEY, _prior_daily
from .pitch_model import evaluate_probabilities
from .simulator import PreparedModelAdapter

LIMITS = dict(min_gain=.001, max_ece_increase=.002, max_group_loss=.005, max_cost_ratio=2.)


def subgroup_gains(meta, x, gain):
    masks = {}
    if 'h_sprint_speed' in x:
        masks.update(speed_available=x.h_sprint_speed.notna(), speed_missing=x.h_sprint_speed.isna(),
                     fast=x.h_sprint_speed.ge(29))
    if 'h_iso' in x:
        masks['power'] = x.h_pa.ge(100) & x.h_iso.ge(.200)
    if 'h_contact' in x:
        masks['contact'] = x.h_swings.ge(100) & x.h_contact.ge(.85)
    if 'h_chase' in x:
        masks['low_chase'] = x.h_outside.ge(100) & x.h_chase.le(.20)
    if 'h_lineup_slot' in x:
        for start in (1, 4, 7):
            masks[f'slots_{start}_{start+2}'] = x.h_lineup_slot.between(start, start+2)
    groups = {}
    for name, mask in masks.items():
        rows = meta.loc[mask]
        group = dict(rows=len(rows), hitters=rows.batter.nunique(), games=rows.game_pk.nunique())
        if len(rows) >= 100 and min(group['hitters'], group['games']) >= 5:
            group.update(paired_gain(rows.game_pk, gain[mask]))
        groups[name] = group
    return groups


def score(output):
    directory = require_private_model_directory(output)
    frozen = frozen_models()['selection']
    base = frozen.model.manifest
    candidate = PreparedModelAdapter.from_pitch_selection(directory / 'profile')
    manifest = candidate.model.manifest
    spec = manifest['hitter_contract']
    if (profile_contract(base, spec['groups'], spec.get('prior_season', 'off')) != spec
            or manifest['baseline_sha256'] != base['model_sha256']
            or manifest['taxonomy'] != base['taxonomy'] or manifest['classes'] != base['classes']
            or schema(base, spec) != (manifest['feature_columns'], manifest['categorical_columns'])):
        raise ValueError('Profile and baseline differ from the expected contract')
    events = pd.read_parquet(EVENTS, columns=SOURCE_COLUMNS)
    bundle, parts = build_bundle(events, 'selection', base)
    target_bundle = bundle
    if spec.get('prior_season') in ('pitcher','both'):
        target_bundle, _ = build_bundle(events, 'selection', base, spec['prior_season'])
        pd.testing.assert_frame_equal(bundle.metadata, target_bundle.metadata)
        pd.testing.assert_series_equal(bundle.y, target_bundle.y)
    frame = augment(events, target_bundle, spec)
    support = _prior_daily(bundle.metadata, ['batter'], pd.DataFrame({'n': 1}, index=frame.index)).n
    classes = base['classes']
    arm = dict(model_sha256=manifest['model_sha256'], groups=spec['groups'])
    report = dict(version=VERSION, kind='selection', baseline_sha256=base['model_sha256'],
                  periods={}, arms={'profile': arm}, thresholds=LIMITS)
    paired = []
    for period in PERIODS:
        mask = parts[period]
        meta, y = bundle.metadata[mask], bundle.y[mask]
        base_time, new_time = [], []
        for _ in range(3):
            p, elapsed = predict(frozen, bundle.X, mask, 2)
            base_time.append(elapsed)
            q, elapsed = predict(candidate, frame, mask, 2)
            new_time.append(elapsed)
        report['periods'][period] = dict(frozen=evaluate_probabilities(y,p,classes)[0],
                                         frozen_batch_seconds=median(base_time))
        gain = losses(y, p, classes) - losses(y, q, classes)
        paired.append(meta[KEY].assign(period=period, target=y, baseline_gain=gain,
            pitcher_support=bundle.X.loc[mask, 'pitcher_prior_support'],
            hitter_support=support[mask]))
        metrics = compare(meta, y, support[mask], p, q, classes)
        history_bands = {}
        for label, condition in [('pitcher_under_100', bundle.X.pitcher_prior_support.lt(100)),
                                 ('pitcher_100_plus', bundle.X.pitcher_prior_support.ge(100))]:
            keep = condition[mask]
            if keep.sum() >= 100 and meta.game_pk[keep].nunique() >= 5:
                history_bands[label] = paired_gain(meta.game_pk[keep], gain[keep])
        arm[period] = dict(metrics, pitcher_history=history_bands, batch_seconds=median(new_time),
                           trait_groups=subgroup_gains(meta, frame[mask], gain))
    report['development'] = review_period(report['periods'][PERIODS[0]], arm[PERIODS[0]], **LIMITS)
    pd.concat(paired).to_parquet(directory / 'private_paired_gains.parquet',index=False)
    write_json(directory / 'aggregate.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output')
    score(parser.parse_args().output)
