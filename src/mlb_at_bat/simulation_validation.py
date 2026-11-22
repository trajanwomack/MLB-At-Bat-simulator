"""Reused historical simulation diagnostics; full traces remain private."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .artifact_security import require_private_model_directory
from .pitch_result_labels import BATTED_EVENTS, engineer_pitch_result_labels
from .simulation_runner import TrainedSimulationWorkspace, save_simulation_batch

ENDINGS = ('walk', 'strikeout', 'hit_by_pitch', 'ball_in_play')


def validation_cohort(events, plate_appearances, *, start='2026-09-01', end='2026-10-01'):
    """Quality-restricted complete ordinary physical PAs, not unseen test data."""
    labels = engineer_pitch_result_labels(events)
    keys = ['game_pk', 'at_bat_number']
    eligible = labels.result_eligible.groupby([events[k] for k in keys]).all()
    candidates = plate_appearances.copy()
    dates = pd.to_datetime(candidates.game_date)
    mask = dates.ge(pd.Timestamp(start)) & dates.lt(pd.Timestamp(end))
    for name in ['sequence_complete', 'stable_matchup', 'outcome_eligible', 'starts_at_zero_count']:
        mask &= candidates[name].fillna(False).astype(bool)
    candidates = candidates.loc[mask].copy()
    index = pd.MultiIndex.from_frame(candidates[keys])
    candidates = candidates.loc[eligible.reindex(index).fillna(False).to_numpy()].copy()
    terminal = candidates.terminal_event
    mapping = {**{name: 'ball_in_play' for name in BATTED_EVENTS}, 'walk': 'walk',
               'strikeout': 'strikeout', 'strikeout_double_play': 'strikeout', 'hit_by_pitch': 'hit_by_pitch'}
    candidates['comparison_outcome'] = terminal.map(mapping)
    return candidates.loc[candidates.comparison_outcome.notna()].reset_index(drop=True)


def clustered_discrepancy_intervals(contexts, *, seed=42, draws=500):
    """Paired game-cluster bootstrap, retaining noncompletion missing mass."""
    if not contexts:
        raise ValueError('Diagnostic contexts must be nonempty')
    grouped = {}
    for context in contexts:
        vector = np.array([context['probabilities'].get(k, 0.) - float(context['observed_outcome'] == k)
                           for k in ENDINGS])
        grouped.setdefault(context['game_pk'], []).append(vector)
    clusters = list(grouped.values())
    sums = np.array([np.sum(rows, axis=0) for rows in clusters])
    counts = np.array([len(rows) for rows in clusters])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(clusters), size=(draws, len(clusters)))
    samples = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)[:, None]
    point = sums.sum(axis=0) / counts.sum()
    return {name: {'simulated_minus_observed': float(point[i]),
                   'game_cluster_bootstrap_95_interval': np.quantile(samples[:, i], [.025, .975]).tolist()}
            for i, name in enumerate(ENDINGS)}


def run_simulation_validation(input, pa_input, output, *, n_contexts=150, replicates=20,
                              seed=20261121, max_events=100, workspace=None):
    """Execute frozen-model repeated pitches and export aggregate diagnostics.

    `output` and every detailed trace are restricted to private model storage.
    Public aggregate copying is explicit and separate. Cohort and sample are
    selected once before simulation; no tuning or resampling after outcomes.
    """
    if min(n_contexts, replicates, max_events) < 1:
        raise ValueError('Positive context/replicate/event limits required')
    output = require_private_model_directory(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Preserve existing validation runs; choose a new private directory')
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    events = pd.read_parquet(input)
    pa = pd.read_parquet(pa_input)
    cohort = validation_cohort(events, pa)
    if len(cohort) < n_contexts:
        raise ValueError(f'Only {len(cohort)} eligible historical contexts; requested {n_contexts}')
    chosen = cohort.sample(n=n_contexts, random_state=seed).sort_values(['game_date', 'game_pk', 'at_bat_number'])
    chosen.to_parquet(output / 'historical_contexts.parquet', index=False)
    if workspace is None:
        print('Loading frozen models, history and training-only donor pools', flush=True)
        workspace = TrainedSimulationWorkspace.from_events(events)
    contexts, all_counts, actual_counts, tiers, statuses, failures = [], Counter(), Counter(), Counter(), Counter(), Counter()
    observed_lengths, generated_lengths = [], []
    observed_length_counts, generated_length_counts = Counter(), Counter()
    all_traces = []
    streams = np.random.SeedSequence(seed).spawn(n_contexts)
    completed = 0
    sparse_events = detail_attempts = failed_details = 0
    for number, (_, row) in enumerate(chosen.iterrows()):
        key = (int(row.game_pk), int(row.at_bat_number), int(row.starting_pitch_number))
        batch = workspace.simulate(key, n=replicates, seed=int(streams[number].generate_state(1)[0]), max_events=max_events)
        summary = batch.summary
        completed += summary['completed_replicates']
        sparse_events += summary.get('sparse_fallback_event_count', 0)
        detail_attempts += summary.get('detail_generation_attempts', 0)
        failed_details += summary.get('failed_detail_proposals', 0)
        statuses.update(summary['status_counts'])
        tiers.update(summary['generation_tier_counts'])
        failures.update(summary.get('failure_error_type_counts', {}))
        all_counts.update(summary['pre_pitch_count_counts'])
        for count, n in summary['remaining_pa_length_counts_completed'].items():
            generated_length_counts[count] += n
            generated_lengths.extend([int(count)] * n)
        historical = events.loc[events.game_pk.eq(key[0]) & events.at_bat_number.eq(key[1])]
        observed_lengths.append(len(historical))
        observed_length_counts[str(len(historical))] += 1
        actual_counts.update(f'{int(b)}-{int(s)}' for b, s in zip(historical.balls, historical.strikes))
        frame = batch.traces.copy()
        frame['context_number'] = number
        all_traces.append(frame)
        contexts.append({'game_pk': key[0], 'observed_outcome': row.comparison_outcome,
                         'probabilities': summary['terminal_event_probabilities'],
                         'completed': summary['completed_replicates']})
        if number == 0:
            save_simulation_batch(batch, output / 'example_run')
        if (number + 1) % 10 == 0 or number + 1 == n_contexts:
            print(f'Validated {number+1}/{n_contexts} contexts; {completed}/{(number+1)*replicates} completed', flush=True)
    # JSON stores nested probability/generation metadata without flattening away
    # provenance. This is deliberately never part of the aggregate export.
    trace = pd.concat(all_traces, ignore_index=True)
    trace.to_json(output / 'all_traces.json', orient='records', indent=2)
    pd.DataFrame(contexts).to_json(output / 'context_results.json', orient='records', indent=2)
    attempts = n_contexts * replicates
    empirical = Counter(c['observed_outcome'] for c in contexts)
    sim_probs = {name: float(np.mean([c['probabilities'].get(name, 0.) for c in contexts])) for name in ENDINGS}
    total_obs_counts, total_gen_counts = sum(actual_counts.values()), sum(all_counts.values())
    summary = {
        'format_version': 1, 'kind': 'trained_simulation_reused_historical_diagnostic',
        'fresh_end_to_end_test': False, 'mode': 'trained_models', 'trained_models_loaded': True,
        'period': {'start_inclusive': '2026-09-01', 'end_exclusive': '2026-10-01'},
        'seed': seed, 'eligible_reference_pa_count': len(cohort), 'sampled_contexts': n_contexts,
        'distinct_games': len(set(c['game_pk'] for c in contexts)),
        'replicates_per_context': replicates, 'attempts': attempts, 'completed': completed,
        'completion_rate': completed / attempts, 'status_counts': dict(statuses),
        'failure_error_type_counts': dict(failures), 'maximum_events': max_events,
        'observed_terminal_probabilities': {k: empirical[k] / n_contexts for k in ENDINGS},
        'simulated_terminal_probabilities_all_attempts': sim_probs,
        'noncompletion_probability': 1 - completed / attempts,
        'paired_discrepancy_intervals': clustered_discrepancy_intervals(contexts, seed=seed),
        'observed_mean_physical_pa_length': float(np.mean(observed_lengths)),
        'simulated_mean_physical_pa_length_completed_only': float(np.mean(generated_lengths)) if generated_lengths else None,
        'observed_pa_length_counts': dict(observed_length_counts),
        'simulated_pa_length_counts_completed_only': dict(generated_length_counts),
        'observed_pre_pitch_count_fractions': {k: v / total_obs_counts for k, v in sorted(actual_counts.items())},
        'simulated_pre_pitch_count_fractions_all_applied_steps': {k: v / total_gen_counts for k, v in sorted(all_counts.items())} if total_gen_counts else {},
        'generation_tier_counts': dict(tiers),
        'generation_tier_fractions': {k: v / sum(tiers.values()) for k, v in tiers.items()} if tiers else {},
        'sparse_fallback_event_count': sparse_events,
        'sparse_fallback_event_fraction': sparse_events / sum(tiers.values()) if tiers else None,
        'detail_generation_attempts': detail_attempts,
        'failed_detail_proposals': failed_details,
        'detail_generation_failure_fraction': failed_details / detail_attempts if detail_attempts else None,
        'details_training_audit': workspace.details.audit,
        'elapsed_seconds': round(time.monotonic() - started, 3),
        'limitations': [
            'September was previously examined; diagnostic only, not a fresh test or calibration-fit dataset.',
            'Reference restricts to complete stable-matchup fully label-eligible ordinary physical PAs, with no automatic events or pitchouts.',
            'One historical realization per matched context; rare-event uncertainty is substantial.',
            'Bootstrap resamples games with matched contexts; zero observed rare events cannot establish absence in the population.',
            'Terminal frequencies use all attempts. Noncompletion remains missing mass; completed-only length metrics are conditional.',
            'A missing joint donor can fail even a terminal coarse proposal under the conservative complete-trace policy.',
            'Count progression includes applied prefixes of failed runs, not invented continuations.',
            'Ball in play remains unresolved; empirical generated details are not a validated physics model.',
        ],
    }
    (output / 'validation_summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)+'\n')
    return summary
