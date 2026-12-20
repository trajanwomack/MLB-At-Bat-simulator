"""Paired, game-clustered diagnostics on identical pitch targets."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .pitch_features import _prior_daily
from .pitch_model import evaluate_probabilities


def statistical_comparator(bundle, classes, strength=100):
    """Reweight the current baseline by shrunk earlier observed/expected ratios."""
    observed = pd.get_dummies(bundle.y, dtype=float).reindex(columns=classes, fill_value=0)
    prior = _prior_daily(bundle.metadata, ['batter'], observed)
    support = prior.sum(axis=1)
    base = bundle.baseline_probabilities.loc[:, classes].astype(float)
    expected = _prior_daily(bundle.metadata, ['batter'], base)
    pseudo = strength / len(classes)
    adjusted = base * (prior + pseudo) / (expected + pseudo)
    return adjusted.div(adjusted.sum(axis=1), axis=0), support


def paired_gain(games, gain, *, seed=42, draws=2000):
    """Bootstrap the ratio of paired sums to rows, sampling whole games."""
    pairs = pd.DataFrame({'game': np.asarray(games), 'gain': np.asarray(gain)})
    if pairs.empty or pairs.isna().any().any() or not np.isfinite(pairs.gain).all():
        raise ValueError('Complete paired games and gains required')
    totals = pairs.groupby('game').gain.agg(['sum', 'size']).to_numpy()
    report = dict(games=len(totals), rows=len(pairs), mean_gain=float(pairs.gain.mean()),
                  game_bootstrap_95=None)
    if len(totals) > 1:
        sample = np.random.default_rng(seed).integers(len(totals), size=(draws, len(totals)))
        sums, sizes = totals[sample].sum(axis=1).T
        report['game_bootstrap_95'] = np.quantile(sums / sizes, [.025, .975]).tolist()
    return report


def losses(y, p, classes):
    index = pd.Index(classes).get_indexer(y)
    if (index < 0).any():
        raise ValueError('Unknown outcome')
    return -np.log(np.clip(np.asarray(p)[np.arange(len(y)), index], 1e-15, 1))


def compare(meta, y, support, frozen, candidate, classes):
    """Aggregate only. Positive gain means less log loss than frozen."""
    metrics = evaluate_probabilities(y, candidate, classes)[0]
    gain = losses(y, frozen, classes) - losses(y, candidate, classes)
    metrics['paired'] = paired_gain(meta.game_pk, gain)
    groups = {}
    for label, mask in [('prior_0_99', support < 100), ('prior_100_499', support.between(100, 499)),
                        ('prior_500_plus', support >= 500)]:
        subset = meta.loc[mask]
        group = dict(rows=len(subset), hitters=subset.batter.nunique(), games=subset.game_pk.nunique())
        if len(subset) >= 100 and group['games'] >= 5 and group['hitters'] >= 5:
            group['paired'] = paired_gain(subset.game_pk, gain[mask])
            for name, p in [('frozen', frozen), ('candidate', candidate)]:
                score = evaluate_probabilities(y.loc[mask], p[mask], classes)[0]
                group[name] = {k: score[k] for k in ('multiclass_log_loss', 'top_label_ece',
                                                     'multiclass_brier', 'accuracy')}
        groups[label] = group
    metrics['history_groups'] = groups
    hitters = pd.DataFrame(dict(batter=meta.batter.to_numpy(), gain=gain)).groupby('batter').gain
    supported = hitters.mean()[hitters.size() >= 100]
    metrics['hitters_with_100_targets'] = len(supported)
    if len(supported) >= 5:
        metrics['hitter_gain_p10_median_p90'] = supported.quantile([.1, .5, .9]).tolist()
    return metrics


def review_period(frozen, arm, *, min_gain, max_ece_increase, max_group_loss, max_cost_ratio):
    """Screen with caller-declared tolerances. No model is ever promoted here."""
    thresholds = (min_gain, max_ece_increase, max_group_loss, max_cost_ratio)
    if not np.isfinite(thresholds).all() or min(thresholds) < 0 or not min_gain or not max_cost_ratio:
        raise ValueError('Require a positive gain and cost ratio, and nonnegative tolerances')
    lower = arm['paired']['game_bootstrap_95']
    groups = [g['paired']['mean_gain'] for g in arm['history_groups'].values() if 'paired' in g]
    checks = dict(
        practical=arm['paired']['mean_gain'] >= min_gain,
        paired_interval=lower is not None and lower[0] > 0,
        calibration=all(arm[key] - frozen['frozen'][key] <= max_ece_increase
                        for key in ('top_label_ece', 'macro_classwise_ece')),
        supported_groups=bool(groups) and min(groups) >= -max_group_loss,
        inference=arm['batch_seconds'] <= max_cost_ratio * frozen['frozen_batch_seconds'])
    return dict(checks=checks, passes_screen=all(checks.values()))
