from dataclasses import dataclass
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mlb_at_bat.cli import main
from mlb_at_bat.simulation_runner import (SimulationBatch, TrainedSimulationWorkspace,
    load_simulation_summary, save_simulation_batch, simulate_context)
from mlb_at_bat.simulator import TwoModelSimulator
from mlb_at_bat.simulation_state import PAState, PitchCharacteristics


@dataclass
class Probabilities:
    classes: tuple
    values: tuple

    def predict_proba(self, frame):
        return pd.DataFrame([self.values], columns=self.classes)


class Features:
    def selection_features(self, state):
        return pd.DataFrame({'balls': [state.balls], 'strikes': [state.strikes]})

    def result_features(self, state, pitch_type):
        return pd.DataFrame({'selected_pitch_type': [pitch_type], 'balls': [state.balls]})


@dataclass(frozen=True)
class Details:
    characteristics: PitchCharacteristics
    source_description: str
    tier: str = 'fixture'
    support: int = 100
    generated: bool = True


class Joint:
    def __init__(self):
        self.results = []

    def generate_details(self, state, pitch_type, result, rng):
        self.results.append(result)
        return Details(PitchCharacteristics(95, .3, 2.5, -.5, 1.2),
            {'ball': 'blocked_ball', 'called_strike': 'called_strike',
             'foul': 'foul', 'in_play': 'hit_into_play'}[result])


def selection():
    return Probabilities(('FF', 'SL'), (.7, .3))


def result():
    return Probabilities(('ball', 'called_strike', 'foul', 'in_play'), (.35, .3, .2, .15))


def test_seeded_full_loop_traces_and_independent_initial_state():
    initial = PAState(1, 2, historical_snapshot={'observed': {'n': 100}})
    a = simulate_context(selection(), result(), Features(), Joint(), initial, n=30, seed=11)
    b = simulate_context(selection(), result(), Features(), Joint(), initial, n=30, seed=11)
    pd.testing.assert_frame_equal(a.traces, b.traces)
    assert a.summary['mode'] == 'mock_only'
    assert not a.summary['trained_models_loaded']
    assert a.summary['completed_replicates'] == 30
    assert sum(a.summary['terminal_event_probabilities'].values()) == pytest.approx(1)
    assert a.traces.loc[a.traces.step.eq(1), 'pre_balls'].eq(0).all()
    assert a.traces.loc[a.traces.step.eq(1), 'pre_workload'].eq(0).all()
    assert initial.history == () and initial.event_depth == 0
    assert a.summary['initial_history_unchanged']
    assert a.traces.source_description.notna().all()
    assert all(row['tier'] == 'fixture' for row in a.traces.generation)
    assert a.traces.release_speed.eq(95).all()


def test_post_result_details_order_and_legacy_generator_mixture_rejected():
    order = []
    class Result(Probabilities):
        def predict_proba(self, frame):
            assert 'release_speed' not in frame
            order.append('result')
            return super().predict_proba(frame)
    class Generation(Joint):
        def generate_details(self, *args):
            order.append('details')
            return super().generate_details(*args)
    batch = simulate_context(selection(), Result(('in_play',), (1.,)), Features(), Generation(), PAState(1, 2), n=1)
    assert order == ['result', 'details']
    assert batch.summary['completed_replicates'] == 1
    with pytest.raises(ValueError, match='cannot be mixed'):
        TwoModelSimulator(selection(), result(), Features(), characteristics_generator=object(), joint_details_provider=Joint())


def test_generation_failure_retains_sampled_terminal_proposal_without_completed_mass():
    class Unavailable:
        def generate_details(self, *args):
            raise ValueError('No compatible training donor')
    batch = simulate_context(selection(), Probabilities(('in_play',), (1.,)), Features(), Unavailable(), PAState(1, 2), n=3)
    assert batch.summary['completed_replicates'] == 0
    assert batch.summary['status_counts'] == {'dependency_error': 3}
    assert sum(batch.summary['terminal_event_probabilities'].values()) == 0
    assert batch.traces.proposed_terminal.all()
    assert batch.traces.proposed_result.eq('in_play').all()
    assert not batch.traces.applied.any()
    assert batch.summary['failure_error_type_counts'] == {'ValueError': 3}


def test_event_cap_preserves_partial_trace_not_ending():
    batch = simulate_context(selection(), Probabilities(('foul',), (1.,)), Features(), Joint(), PAState(1, 2), n=2, max_events=4)
    assert batch.summary['status_counts'] == {'event_limit': 2}
    assert batch.summary['completed_replicates'] == 0
    assert len(batch.traces) == 8
    assert batch.traces.loc[batch.traces.step.eq(4), 'status'].eq('event_limit').all()
    assert batch.traces.terminal_event.isna().all()


def test_private_save_and_aggregate_only_loader(tmp_path):
    batch = simulate_context(selection(), result(), Features(), Joint(), PAState(1, 2), n=3)
    with pytest.raises(ValueError, match='private'):
        save_simulation_batch(batch, 'reports/no', project_root=tmp_path)
    path = save_simulation_batch(batch, 'data/models/run', project_root=tmp_path)
    assert load_simulation_summary(path)['requested_replicates'] == 3
    rows = json.loads((path / 'trace.json').read_text())
    assert rows[0]['generation']['generated']
    with pytest.raises(ValueError, match='new or empty'):
        save_simulation_batch(batch, path, project_root=tmp_path)
    with pytest.raises(ValueError, match='aggregate'):
        load_simulation_summary(path / 'trace.json')


def test_missing_weights_actionable_and_never_downloaded(tmp_path):
    with pytest.raises(ValueError, match='No download'):
        TrainedSimulationWorkspace.from_events(pd.DataFrame(), project_root=tmp_path)


def test_simulation_cli_rejects_public_output_before_loading(capsys):
    args = ['simulate-pa', '--input', 'missing.parquet', '--game-pk', '1', '--at-bat-number', '1', '--output', 'reports/no']
    assert main(args) == 1
    assert 'private' in capsys.readouterr().err


def test_frozen_models_cannot_forecast_training_period():
    manifest = {'config': {'train_end': '2026-08-01', 'validation_end': '2026-09-01'}}
    adapter = SimpleNamespace(model=SimpleNamespace(manifest=manifest))
    store = SimpleNamespace(from_observed_query=lambda key: (SimpleNamespace(query_date=pd.Timestamp('2026-07-31')), PAState(1, 2)))
    workspace = TrainedSimulationWorkspace(adapter, adapter, store, Joint())
    with pytest.raises(ValueError, match='later training'):
        workspace.simulate((1, 1, 1))


@pytest.mark.parametrize('n,max_events', [(0, 100), (True, 100), (1, 0)])
def test_invalid_sampling_limits(n, max_events):
    with pytest.raises(ValueError):
        simulate_context(selection(), result(), Features(), Joint(), PAState(1, 2), n=n, max_events=max_events)


def test_optional_dashboard_idle_trained_mode_does_not_load_models(monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    import mlb_at_bat.simulation_runner as runner
    def forbidden(*args, **kwargs):
        raise AssertionError('Idle mode must not load history or models')
    monkeypatch.setattr(runner.TrainedSimulationWorkspace, 'from_paths', forbidden)
    from pathlib import Path
    script = Path(__file__).resolve().parents[1] / 'scripts/model_dashboard.py'
    app = testing.AppTest.from_file(str(script)).run(timeout=20)
    app.sidebar.radio[0].set_value('Private trained PA simulation').run(timeout=20)
    assert not app.exception
    assert next(x for x in app.button if x.label == 'Run trained-model PA simulation')
