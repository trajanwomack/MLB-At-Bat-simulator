"""Matched PA diagnostics on repeated September data, retaining all attempts."""
from __future__ import annotations

from collections import Counter
from copy import copy
from dataclasses import replace
import json
from time import perf_counter

import numpy as np
import pandas as pd

from .artifact_security import require_private_model_directory
from .conditional_generation import EmpiricalJointDetails
from .expanded_validation import context_seed, digest, write_json
from .feature_history import FeatureHistoryStore
from .hitter_evaluation import paired_gain
from .hitter_experiment import EVENTS, LOGS, SOURCE_COLUMNS, PERIODS, frozen_models, new_run
from .hitter_profiles import VERSION, HitterProfiles, contract, profile_contract, schema
from .matchup_validation import first_known_meeting_cohort
from .simulation_runner import TrainedSimulationWorkspace
from .simulation_validation import ENDINGS
from .simulator import PreparedModelAdapter


def load_evaluated(path, models):
    path = require_private_model_directory(path)
    manifest = json.loads((path / 'model_manifest.json').read_text())
    report = json.loads((path.parent / 'aggregate.json').read_text())
    spec = manifest['hitter_contract']
    kind, arm = spec['kind'], spec['arm']
    base = models[kind].model.manifest
    evaluated = report['arms'][arm]
    selection = models['selection'].model.manifest
    expected = (profile_contract(selection, spec['groups'], spec.get('prior_season', 'off')) if arm == 'profile' and kind == 'selection'
                else contract(kind, arm, selection))
    if (spec != expected
            or report['version'] != VERSION or report['kind'] != kind
            or not all(period in evaluated for period in PERIODS)
            or report['baseline_sha256'] != base['model_sha256']
            or manifest['baseline_sha256'] != base['model_sha256']
            or manifest['model_sha256'] != evaluated['model_sha256']
            or manifest['source'] != base['source']
            or any(manifest['config'][k] != v for k, v in base['config'].items() if k != 'threads')
            or manifest['classes'] != base['classes']
            or manifest.get('taxonomy') != base.get('taxonomy')
            or schema(base, spec) != (manifest['feature_columns'], manifest['categorical_columns'])):
        raise ValueError('Expected a scored challenger against the frozen baseline')
    loader = (PreparedModelAdapter.from_pitch_selection if kind == 'selection'
              else PreparedModelAdapter.from_pitch_result)
    return kind, loader(path)


def matched_workspaces(events, models, kind, candidate):
    frozen = {k: replace(v, inference_threads=1) for k, v in models.items()}
    store = FeatureHistoryStore(events, frozen['selection'].model.manifest, frozen['result'].model.manifest)
    details = EmpiricalJointDetails(events, train_end='2026-08-01')
    # Identical base features and taxonomies allow reuse of read-only daily
    # snapshots. The second workspace gets its own manifest and profile map.
    changed = copy(store)
    changed._hitter_profiles = {}
    manifest = candidate.model.manifest
    setattr(changed, kind + '_manifest', manifest)
    spec = manifest['hitter_contract']
    if spec.get('prior_season') in ('both','pitcher'):
        changed._snapshots = {}
    if spec['arm'] != 'identity':
        changed._hitter_profiles[kind] = HitterProfiles(events, spec)
    alternatives = dict(frozen, **{kind: replace(candidate, inference_threads=1)})
    return dict(frozen=TrainedSimulationWorkspace(**frozen, store=store, details=details),
                challenger=TrainedSimulationWorkspace(**alternatives, store=changed, details=details))


def paired_simulations(workspaces, chosen, replicates, seed):
    results, scores = {}, {}
    for name, workspace in workspaces.items():
        status, failures, endings, brier = Counter(), Counter(), Counter(), []
        start = perf_counter()
        for row in chosen.itertuples():
            key = int(row.game_pk), int(row.at_bat_number), int(row.starting_pitch_number)
            try:
                batch = workspace.simulate(key, n=replicates, seed=context_seed(seed, *key[:2]))
            except (ValueError, RuntimeError) as exc:
                status['context_error'] += replicates
                failures[type(exc).__name__] += replicates
                counts = {}
            else:
                status.update(batch.summary['status_counts'])
                failures.update(batch.summary['failure_error_type_counts'])
                counts = batch.summary['terminal_event_counts']
            endings.update(counts)
            # Noncompletion is a fifth outcome with zero observed occurrences.
            missing = 1 - sum(counts.values()) / replicates
            brier.append(missing ** 2 + sum((counts.get(k, 0) / replicates -
                         int(row.comparison_outcome == k)) ** 2 for k in ENDINGS))
        attempts = len(chosen) * replicates
        if sum(status.values()) != attempts:
            raise ValueError('Missing simulation attempts')
        results[name] = dict(attempts=attempts, statuses=dict(status), failures=dict(failures),
            unresolved=attempts - sum(endings.values()), terminal_counts=dict(endings),
            all_attempt_brier=float(np.mean(brier)), seconds=perf_counter() - start)
        scores[name] = np.asarray(brier)
    results['paired_brier_gain'] = paired_gain(chosen.game_pk, scores['frozen'] - scores['challenger'])
    return results


def run_match(candidate_path, output, contexts, replicates, seed):
    if min(contexts, replicates) < 1 or seed < 0:
        raise ValueError('Positive sample sizes and nonnegative seed required')
    models = frozen_models()
    kind, candidate = load_evaluated(candidate_path, models)
    directory = new_run(output)
    events = pd.read_parquet(EVENTS, columns=SOURCE_COLUMNS)
    pa_path = LOGS / 'plate_appearances.parquet'
    cohort, coverage = first_known_meeting_cohort(events, pd.read_parquet(pa_path))
    if len(cohort) < contexts:
        raise ValueError('Insufficient first-known-meeting contexts')
    chosen = cohort.sample(n=contexts, random_state=seed).sort_values(['game_date','game_pk','at_bat_number'])
    chosen.to_parquet(directory / 'contexts.parquet', index=False)
    workspaces = matched_workspaces(events, models, kind, candidate)
    report = dict(version=VERSION, kind=kind, arm=candidate.model.manifest['hitter_contract']['arm'],
        candidate_sha256=candidate.model.manifest['model_sha256'], seed=seed, contexts=contexts,
        frozen_sha256={k: v.model.manifest['model_sha256'] for k, v in models.items()},
        pa_sha256=digest(pa_path), replicates=replicates, period=PERIODS[1], coverage=coverage,
        observed=chosen.comparison_outcome.value_counts().to_dict())
    # Both sides share the same observed snapshots. Charge initialization
    # separately so that the first side does not pay for both.
    start = perf_counter()
    for date in chosen.game_date.unique():
        workspaces['frozen'].store._daily(date)
    report['shared_history_seconds'] = perf_counter() - start
    report.update(paired_simulations(workspaces, chosen, replicates, seed))
    write_json(directory / 'aggregate.json', report)
    return report
