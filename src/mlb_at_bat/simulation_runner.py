"""Repeated-pitch execution with private trained artifacts and explicit traces."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from numbers import Integral
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .artifact_security import require_private_model_directory
from .model_reports import PROJECT_ROOT
from .simulation_state import PAState
from .simulator import (ExplicitPitchTypeResolver, PreparedModelAdapter, SimulationRun,
                        TwoModelSimulator)

DEFAULT_SELECTION = 'data/models/pitch_selection_catboost'
DEFAULT_RESULT = 'data/models/pitch_result_catboost_2026_v1'


@dataclass(frozen=True)
class SimulationBatch:
    summary: dict
    traces: pd.DataFrame
    runs: tuple[SimulationRun, ...]


@dataclass(frozen=True)
class _DatedDetails:
    provider: object
    query_date: object

    def generate_details(self, state, pitch_type, pitch_result, rng):
        return self.provider.sample(state, pitch_type, pitch_result, rng,
                                    query_date=self.query_date)


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


def _native_resolver(selection):
    mapping = {}
    for label, members in getattr(selection, 'grouped_pitch_types', ()):
        if len(members) == 1:
            mapping[label] = members[0]
    return ExplicitPitchTypeResolver(mapping) if mapping else None


def _json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    return value


def simulate_context(selection, result, features, details, initial_state: PAState, *,
                     n: int = 100, seed: int = 42, max_events: int = 100,
                     mode: str = 'mock_only', pitch_type_resolver=None) -> SimulationBatch:
    """Run independent replicates and retain every failed/capped attempt.

    A terminal event is never invented when a dependency is missing or the event
    cap is reached. Rates in terminal_event_probabilities use ALL requested
    replicates as denominator, including failures, so missing mass is visible.
    ``mode`` is supplied by the workspace adapter; fixtures must use mock_only.
    """
    _integer('n', n, 1)
    _integer('max_events', max_events, 1)
    if not isinstance(initial_state, PAState) or initial_state.terminal:
        raise ValueError('Simulation requires a nonterminal initial PAState')
    if mode not in {'trained_models', 'mock_only'}:
        raise ValueError('mode must distinguish trained_models from mock_only')
    engine = TwoModelSimulator(selection, result, features,
        pitch_type_resolver=pitch_type_resolver or _native_resolver(selection),
        joint_details_provider=details)
    streams = np.random.SeedSequence(seed).spawn(n)
    initial_signature = (initial_state.balls, initial_state.strikes, initial_state.event_depth,
                         initial_state.physical_pitches_today, initial_state.history)
    rows, successes, lengths, all_lengths = [], [], [], []
    statuses, endings, fallback_counts, count_progression, failure_types = {}, {}, {}, {}, {}
    started = time.monotonic()
    for replicate, stream in enumerate(streams):
        rng = np.random.default_rng(stream)
        current, steps = initial_state, []
        status, error = 'event_limit', None
        for step_number in range(1, max_events + 1):
            before = current
            try:
                event = engine.step(current, rng)
            except (ValueError, RuntimeError) as exc:
                status, error = 'dependency_error', f'{type(exc).__name__}: {exc}'
                failure_type = getattr(exc, 'cause_type', type(exc).__name__)
                failure_types[failure_type] = failure_types.get(failure_type, 0) + 1
                failed_row = {'replicate': replicate, 'step': step_number,
                    'pre_balls': before.balls, 'pre_strikes': before.strikes,
                    'post_balls': before.balls, 'post_strikes': before.strikes,
                    'applied': False, 'status': status, 'error': error, 'next_step_ready': False}
                failed_row.update(getattr(exc, 'proposal', {}))
                rows.append(failed_row)
                break
            current = event.state
            steps.append(event)
            record = current.history[-1]
            generated = dict(event.generated_details)
            tier = generated.get('tier', 'unspecified')
            fallback_counts[str(tier)] = fallback_counts.get(str(tier), 0) + 1
            count_key = f'{before.balls}-{before.strikes}'
            count_progression[count_key] = count_progression.get(count_key, 0) + 1
            row = {'replicate': replicate, 'step': step_number, 'applied': True,
                'pre_balls': before.balls, 'pre_strikes': before.strikes,
                'post_balls': current.balls, 'post_strikes': current.strikes,
                'pre_event_depth': before.event_depth, 'post_event_depth': current.event_depth,
                'pre_workload': before.physical_pitches_today,
                'post_workload': current.physical_pitches_today,
                'selected_pitch_class': event.selected_pitch_class,
                'pitch_type': event.pitch_type, 'pitch_result': event.pitch_result,
                'source_description': record.source_description,
                'next_step_ready': event.next_step_ready,
                'terminal_event': current.terminal_outcome.value if current.terminal else None,
                'pitch_type_probabilities': dict(event.pitch_type_probabilities),
                'result_probabilities': dict(event.result_probabilities),
                'generation': generated, 'error': None,
                'status': 'terminal' if current.terminal else 'nonterminal'}
            if record.characteristics is not None:
                row.update({name: getattr(record.characteristics, name)
                            for name in ('release_speed', 'plate_x', 'plate_z', 'pfx_x', 'pfx_z')})
            rows.append(row)
            if current.terminal:
                status = 'terminal'
                successes.append(SimulationRun(initial_state, current, tuple(steps)))
                lengths.append(len(steps))
                name = current.terminal_outcome.value
                endings[name] = endings.get(name, 0) + 1
                break
        if status == 'event_limit':
            # Mark the last actually applied event, never an invented ending.
            rows[-1]['status'] = 'event_limit'
            rows[-1]['error'] = f'PA reached maximum {max_events} events without terminal result'
        statuses[status] = statuses.get(status, 0) + 1
        all_lengths.append(len(steps))
    total_events = sum(all_lengths)
    sparse_events = sum(bool(row.get('generation', {}).get('sparse_fallback', False))
                        for row in rows if row.get('applied'))
    failed_detail_proposals = sum(not row.get('applied') and 'proposed_result' in row for row in rows)
    summary = {
        'format_version': 1, 'mode': mode, 'trained_models_loaded': mode == 'trained_models',
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'seed': int(seed),
        'requested_replicates': n, 'completed_replicates': len(successes),
        'max_events': max_events, 'status_counts': statuses,
        'failure_error_type_counts': failure_types,
        'terminal_event_counts': endings,
        'terminal_event_probabilities': {name: endings.get(name, 0) / n for name in
            ('walk', 'strikeout', 'hit_by_pitch', 'ball_in_play')},
        'unresolved_ball_in_play': True,
        'terminal_probability_interpretation': 'All-attempt denominator; unresolved failures/caps leave missing mass. These are lower bounds under the full-detail completion policy.',
        'mean_remaining_pa_length_completed': float(np.mean(lengths)) if lengths else None,
        'remaining_pa_length_counts_completed': {str(k): lengths.count(k) for k in sorted(set(lengths))},
        'applied_events_all_attempts': total_events,
        'failed_detail_proposals': failed_detail_proposals,
        'detail_generation_attempts': total_events + failed_detail_proposals,
        'detail_generation_failure_fraction': (failed_detail_proposals / (total_events + failed_detail_proposals)
            if total_events + failed_detail_proposals else None),
        'sparse_fallback_event_count': sparse_events,
        'sparse_fallback_event_fraction': sparse_events / total_events if total_events else None,
        'mean_applied_events_all_attempts': float(np.mean(all_lengths)),
        'pre_pitch_count_counts': count_progression, 'generation_tier_counts': fallback_counts,
        'generation_tier_fractions': {k: v / total_events for k, v in fallback_counts.items()} if total_events else {},
        'initial_count': [initial_state.balls, initial_state.strikes],
        'initial_history_unchanged': initial_signature == (initial_state.balls, initial_state.strikes,
            initial_state.event_depth, initial_state.physical_pitches_today, initial_state.history),
        'elapsed_seconds': round(time.monotonic() - started, 3),
        'limitations': ['Ball in play is unresolved; no hit/out, runner advancement or scoring.',
            'Generated detail policies are empirical approximations, not a validated physical model.',
            'Previously examined September is a reused diagnostic benchmark, not a fresh combined test.'],
    }
    return SimulationBatch(summary, pd.DataFrame(rows), tuple(successes))


class TrainedSimulationWorkspace:
    """Load native models and observed history once for many PA contexts."""

    def __init__(self, selection, result, store, details):
        self.selection, self.result, self.store, self.details = selection, result, store, details

    @classmethod
    def from_events(cls, events, *, selection_directory=DEFAULT_SELECTION,
                    result_directory=DEFAULT_RESULT, min_support=20, project_root=None):
        from .feature_history import FeatureHistoryStore
        from .conditional_generation import EmpiricalJointDetails
        for directory in (selection_directory, result_directory):
            path = Path(directory)
            root = Path(project_root or PROJECT_ROOT)
            if not path.is_absolute():
                path = root / path
            if not (path / 'model.cbm').is_file() or not (path / 'model_manifest.json').is_file():
                raise ValueError('Private trained weights are unavailable; provide local model directories. No download is attempted.')
        selection = PreparedModelAdapter.from_pitch_selection(selection_directory, project_root=project_root)
        result = PreparedModelAdapter.from_pitch_result(result_directory, project_root=project_root)
        manifests = selection.model.manifest, result.model.manifest
        store = FeatureHistoryStore(events, *manifests)
        cutoff = min(manifests[0]['config']['train_end'], manifests[1]['config']['train_end'])
        details = EmpiricalJointDetails(events, train_end=cutoff, min_support=min_support)
        return cls(selection, result, store, details)

    @classmethod
    def from_paths(cls, input, **kwargs):
        return cls.from_events(pd.read_parquet(input), **kwargs)

    def matchup_service(self, catalog):
        from .custom_matchup import MatchupHistoryService
        if not hasattr(self, '_matchup_services'):
            self._matchup_services = {}
        if catalog.fingerprint not in self._matchup_services:
            self._matchup_services[catalog.fingerprint] = MatchupHistoryService(self.store, catalog)
        return self._matchup_services[catalog.fingerprint]

    def simulate_matchup(self, request, catalog, *, game_history=None, n=100, seed=42, max_events=100):
        """Construct an independent matchup; no observed target/game ID is needed."""
        service = self.matchup_service(catalog)
        features, state = service.prepare(request, game_history=game_history)
        batch = simulate_context(self.selection, self.result, features,
            _DatedDetails(self.details, features.query_date), state,
            n=n, seed=seed, max_events=max_events, mode='trained_models')
        batch.summary.update(query_kind='constructed_matchup', query_date=str(request.as_of),
            evaluation_status='scenario_projection_not_measured_matchup_accuracy',
            scenario=request.to_dict(), initial_batter_hand=state.batter_hand,
            initial_pitcher_hand=state.pitcher_hand, historical_support=features.support,
            query_provenance=features.provenance,
            observed_game_evidence=({'prior_event_keys': game_history.prior_event_keys,
                'pa_prefix_keys': game_history.pa_prefix_keys} if game_history is not None else None),
            models={name: {'classes':len(adapter.classes),
                'selected_feature_block':adapter.model.manifest['selected_feature_block'],
                'model_sha256':adapter.model.manifest['model_sha256']}
                for name,adapter in [('selection',self.selection),('result',self.result)]})
        return batch

    def simulate(self, key, *, n=100, seed=42, max_events=100):
        features, state = self.store.from_observed_query(tuple(key))
        trained_before = max(pd.Timestamp(adapter.model.manifest['config']['train_end'])
                             for adapter in (self.selection, self.result))
        query_date = pd.Timestamp(features.query_date).normalize()
        if query_date < trained_before:
            raise ValueError('Frozen models contain later training observations for this query. '
                             'Use historical feature replay for training-period diagnostics, not trained forecast mode.')
        batch = simulate_context(self.selection, self.result, features,
            _DatedDetails(self.details, features.query_date), state,
            n=n, seed=seed, max_events=max_events, mode='trained_models')
        batch.summary['query_date'] = str(query_date.date())
        validation_end = max(pd.Timestamp(adapter.model.manifest['config']['validation_end'])
                             for adapter in (self.selection, self.result))
        batch.summary['evaluation_status'] = ('validation_period_diagnostic' if query_date < validation_end
            else 'reused_historical_evaluation_period_diagnostic')
        batch.summary['models'] = {name: {'classes': len(adapter.classes),
            'selected_feature_block': adapter.model.manifest['selected_feature_block'],
            'model_sha256': adapter.model.manifest['model_sha256']}
            for name, adapter in [('selection', self.selection), ('result', self.result)]}
        return batch


def save_simulation_batch(batch: SimulationBatch, output, *, project_root=None):
    output = require_private_model_directory(output, project_root=project_root)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Simulation output must be new or empty; preserve existing runs.')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'summary.json').write_text(json.dumps(_json_value(batch.summary), indent=2, sort_keys=True, allow_nan=False) + '\n')
    # JSON retains nested probabilities/generation provenance; full traces never
    # enter an aggregate export or public directory.
    records = [_json_value(row) for row in batch.traces.to_dict(orient='records')]
    for row in records:
        for name, value in list(row.items()):
            if isinstance(value, float) and np.isnan(value):
                row[name] = None
    (output / 'trace.json').write_text(json.dumps(records, indent=2, allow_nan=False) + '\n')
    (output / 'checksums.json').write_text(json.dumps({name: hashlib.sha256((output / name).read_bytes()).hexdigest()
        for name in ['summary.json', 'trace.json']}, indent=2, sort_keys=True) + '\n')
    return output


def load_simulation_summary(path):
    path = Path(path)
    if path.is_dir():
        path = path / 'summary.json'
    result = json.loads(path.read_text())
    if not isinstance(result, dict) or result.get('mode') not in {'trained_models', 'mock_only'}:
        raise ValueError('Select an aggregate simulation summary, not a trace or model file')
    if {'traces', 'predictions', 'records', 'steps'} & set(result):
        raise ValueError('Per-event data cannot be loaded as an aggregate simulation summary')
    return result
