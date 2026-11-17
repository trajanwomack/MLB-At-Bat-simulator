"""Two separately replaceable models, deterministic sampling and readiness gates."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from mlb_at_bat.simulation_state import PAState, PitchCharacteristics, advance_state
from mlb_at_bat.simulator import (
    ExplicitPitchTypeResolver, FeatureDependencyError, PreparedModelAdapter, SimulationLimitError,
    TwoModelSimulator, checked_distribution, run_mock_smoke,
)


@dataclass
class Probabilities:
    classes: tuple
    probabilities: tuple
    required_previous_measurements: frozenset = frozenset()

    def predict_proba(self, frame):
        return pd.DataFrame([self.probabilities], columns=self.classes)


class Features:
    def selection_features(self, state):
        return pd.DataFrame({"balls": [state.balls], "strikes": [state.strikes]})

    def result_features(self, state, pitch_type):
        assert pitch_type in {"FF", "SL"}
        return pd.DataFrame({"pitch_type": [pitch_type], "count": [f'{state.balls}-{state.strikes}']})


def engine(result="ball", *, required=False, generator=None):
    selection = Probabilities(("FF", "SL"), (.6, .4),
                              frozenset({"release_speed"}) if required else frozenset())
    return TwoModelSimulator(selection, Probabilities((result,), (1.,)), Features(), generator)


def test_two_models_receive_correct_features_and_selected_type_precedes_result():
    class Result(Probabilities):
        def predict_proba(self, features):
            assert features.pitch_type.iloc[0] in {"FF", "SL"}
            assert features["count"].iloc[0] == "0-0"
            return super().predict_proba(features)
    simulator = TwoModelSimulator(Probabilities(("FF", "SL"), (.6, .4)),
                                  Result(("in_play",), (1.,)), Features())
    event = simulator.step(PAState(10, 20), np.random.default_rng(7))
    assert event.pitch_result == "in_play" and event.state.terminal
    assert not event.next_step_ready


def test_class_columns_are_aligned_by_label_and_invalid_distributions_rejected():
    np.testing.assert_allclose(checked_distribution(pd.DataFrame({"SL": [.2], "FF": [.8]}), ["FF", "SL"]), [.8, .2])
    for frame in [pd.DataFrame({"FF": [.5]}), pd.DataFrame([[.5, .5]], columns=["FF", "FF"]),
                  pd.DataFrame({"FF": [.9], "SL": [.2]}), pd.DataFrame({"FF": [np.nan], "SL": [.5]}),
                  pd.DataFrame({"FF": [-.1], "SL": [1.1]}), np.array([[.5, .5]])]:
        with pytest.raises(ValueError):
            checked_distribution(frame, ["FF", "SL"])
    with pytest.raises(ValueError, match="unique"):
        checked_distribution(pd.DataFrame([[1.]]), ["FF", "FF"])


def test_sampled_replicates_are_reproducible_independent_and_do_not_update_observed_history():
    initial = PAState(10, 20, historical_snapshot={"n": 100, "shares": {"FF": .6}})
    simulator = engine()
    first = simulator.run_replicates(initial, n=15, seed=4)
    second = simulator.run_replicates(initial, n=15, seed=4)
    assert first == second
    sequences = [tuple(p.pitch_type for p in run.steps) for run in first]
    assert len(set(sequences)) > 1
    assert all(run.final_state.balls == 4 for run in first)
    assert all(run.final_state.event_depth == 4 for run in first)
    assert all(run.final_state.historical_snapshot["n"] == 100 for run in first)
    assert initial.history == () and initial.event_depth == 0
    assert simulator.run_replicates(initial, n=0) == ()


def test_missing_previous_simulated_measurements_stop_before_next_forecast():
    simulator = engine(required=True)
    initial = PAState(10, 20)
    first = simulator.step(initial, np.random.default_rng(3))
    assert first.state.balls == 1 and not first.next_step_ready
    with pytest.raises(FeatureDependencyError, match="release_speed"):
        simulator.step(first.state, np.random.default_rng(3))
    with pytest.raises(FeatureDependencyError):
        simulator.run_plate_appearance(initial)
    with pytest.raises(FeatureDependencyError, match="previous_event_history"):
        simulator.step(PAState(10, 20, event_depth=2), np.random.default_rng(3))
    with pytest.raises(FeatureDependencyError, match="previous_event_history"):
        simulator.step(PAState(10, 20, balls=3, strikes=2), np.random.default_rng(3))


def test_observed_measurements_or_independent_generator_satisfy_dependency():
    class Generator:
        def generate(self, state, pitch_type, rng):
            return PitchCharacteristics(float(rng.normal(94, .1)), .2, 2.5, -.5, 1.3)
    simulator = engine(required=True, generator=Generator())
    run = simulator.run_plate_appearance(PAState(10, 20), seed=7)
    assert run.final_state.terminal and all(p.state.history[-1].characteristics for p in run.steps)
    assert run == simulator.run_plate_appearance(PAState(10, 20), seed=7)
    observed = advance_state(PAState(10, 20), "ball", pitch_type="FF",
                             characteristics=PitchCharacteristics(95, 0, 2, 0, 1))
    # The existing observed prior pitch permits one new prediction without a generator.
    event = engine(required=True).step(observed, np.random.default_rng(2))
    assert event.state.balls == 2 and not event.next_step_ready


def test_automatic_event_measurement_absence_is_structural_not_fabricated():
    state = advance_state(PAState(10, 20), "automatic_ball")
    event = engine(required=True).step(state, np.random.default_rng(1))
    assert event.state.physical_pitches_today == 1


def test_event_limit_and_incompatible_models_raise_instead_of_fake_completion():
    with pytest.raises(SimulationLimitError) as caught:
        engine("foul").run_plate_appearance(PAState(10, 20), max_events=5)
    assert not caught.value.state.terminal and caught.value.state.event_depth == 5
    with pytest.raises(ValueError, match="physical"):
        TwoModelSimulator(Probabilities(("FF",), (1.,)), Probabilities(("automatic_ball",), (1.,)), Features())
    with pytest.raises(ValueError, match="max_events"):
        engine().run_plate_appearance(PAState(10, 20), max_events=0)
    with pytest.raises(ValueError, match="nonnegative"):
        engine().run_replicates(PAState(10, 20), n=-1)


def test_prepared_adapter_derives_measurement_contract_without_loading_weights():
    class FakeFrozenModel:
        manifest = {"classes": ["FF", "SL"], "feature_columns": ["previous_release_speed", "count"]}
        def predict_proba(self, frame):
            return pd.DataFrame({"SL": [.4], "FF": [.6]})
    adapter = PreparedModelAdapter.from_model(FakeFrozenModel())
    assert adapter.required_previous_measurements == frozenset({"release_speed"})
    assert adapter.classes == ("FF", "SL")
    np.testing.assert_allclose(checked_distribution(adapter.predict_proba(pd.DataFrame([{}])), adapter.classes), [.6, .4])


def test_smoke_is_explicitly_mock_only_and_repeatable():
    first = run_mock_smoke(42)
    assert first == run_mock_smoke(42)
    assert first["mode"] == "mock_only" and not first["trained_models_loaded"]
    assert first["plate_appearances"] == 10 and first["initial_state_unchanged"]
    assert sum(first["terminal_outcomes"].values()) == 10


def test_selected_native_pitch_cannot_be_replaced_by_recorded_pitch_in_result_features():
    class WrongFeatures(Features):
        def result_features(self, state, pitch_type):
            return pd.DataFrame({"selected_pitch_type": ["CH"]})
    simulator = engine("in_play")
    simulator.features = WrongFeatures()
    with pytest.raises(ValueError, match="must match"):
        simulator.step(PAState(10, 20), np.random.default_rng(4))
    class MissingFeatures(Features):
        def result_features(self, state, pitch_type):
            return pd.DataFrame({"selected_pitch_type": [pd.NA]})
    simulator.features = MissingFeatures()
    with pytest.raises(ValueError, match="must match"):
        simulator.step(PAState(10, 20), np.random.default_rng(4))


def test_grouped_other_requires_explicit_native_policy_before_model2_prediction():
    class Pooled:
        manifest = {"classes": ["OTHER"], "feature_columns": [], "taxonomy": {"mapping": {"CS": "OTHER"}}}
        def predict_proba(self, features):
            return pd.DataFrame({"OTHER": [1.]})
    class NativeFeatures(Features):
        def result_features(self, state, pitch_type):
            assert pitch_type == "CS"
            return pd.DataFrame({"selected_pitch_type": [pitch_type]})
    simulator = TwoModelSimulator(PreparedModelAdapter.from_model(Pooled()),
                                  Probabilities(("in_play",), (1.,)), NativeFeatures())
    with pytest.raises(FeatureDependencyError, match="native-pitch resolver"):
        simulator.step(PAState(10, 20), np.random.default_rng(4))
    simulator.pitch_type_resolver = ExplicitPitchTypeResolver({"OTHER": "CS"})
    event = simulator.step(PAState(10, 20), np.random.default_rng(4))
    assert event.selected_pitch_class == "OTHER" and event.pitch_type == "CS"
    assert event.state.history[-1].pitch_type == "CS"
    simulator.pitch_type_resolver = ExplicitPitchTypeResolver({"OTHER": "FF"})
    with pytest.raises(ValueError, match="incompatible"):
        simulator.step(PAState(10, 20), np.random.default_rng(4))


def test_native_weight_loaders_require_private_paths_and_safe_manifest_members(tmp_path, monkeypatch):
    import json
    import mlb_at_bat.pitch_model as native
    monkeypatch.setattr(native.PitchSelectionModel, 'load', lambda _: pytest.fail('Unsafe model reached loader'))
    with pytest.raises(ValueError, match="inside data/models"):
        PreparedModelAdapter.from_pitch_selection(tmp_path / 'public', project_root=tmp_path)
    private = tmp_path / 'data/models/selection'
    private.mkdir(parents=True)
    manifest = private / 'model_manifest.json'
    manifest.write_text(json.dumps({'model_file': '../../outside.cbm'}))
    with pytest.raises(ValueError, match="model.cbm"):
        PreparedModelAdapter.from_pitch_selection(private, project_root=tmp_path)
    manifest.write_text(json.dumps({'model_file': 'model.cbm'}))
    outside = tmp_path / 'outside.cbm'
    outside.write_text('not a model; guard fixture only')
    (private / 'model.cbm').symlink_to(outside)
    with pytest.raises(ValueError, match="symlinks"):
        PreparedModelAdapter.from_pitch_selection(private, project_root=tmp_path)


def test_native_previous_raw_description_is_not_invented_from_merged_result():
    class Frozen:
        manifest = {'classes': ['FF'], 'feature_columns': ['previous_pitch_result']}
        def predict_proba(self, features):
            return pd.DataFrame({'FF': [1.]})
    selection = PreparedModelAdapter.from_model(Frozen())
    assert selection.requires_previous_description
    simulator = TwoModelSimulator(selection, Probabilities(('ball',), (1.,)), Features())
    first = simulator.step(PAState(10, 20), np.random.default_rng(4))
    assert first.state.history[-1].source_description is None and not first.next_step_ready
    with pytest.raises(FeatureDependencyError, match='previous_source_description'):
        simulator.step(first.state, np.random.default_rng(4))
    class Description:
        def resolve(self, state, pitch_type, pitch_result, rng):
            # Explicit deterministic test policy, not a realistic subtype model.
            return 'blocked_ball'
    simulator.source_description_resolver = Description()
    run = simulator.run_plate_appearance(PAState(10, 20), seed=4)
    assert run.final_state.balls == 4
    assert all(record.source_description == 'blocked_ball' for record in run.final_state.history)
    class WrongDescription:
        def resolve(self, state, pitch_type, pitch_result, rng):
            return 'called_strike'
    simulator.source_description_resolver = WrongDescription()
    with pytest.raises(ValueError, match='compatible ordinary-pitch subtype'):
        simulator.step(PAState(10, 20), np.random.default_rng(4))


def test_observed_source_description_and_automatic_description_are_preserved():
    class Selection(Probabilities):
        requires_previous_description = True
    simulator = TwoModelSimulator(Selection(('FF',), (1.,)), Probabilities(('in_play',), (1.,)), Features())
    observed = advance_state(PAState(10, 20), 'ball', pitch_type='FF', source_description='blocked_ball')
    assert not simulator.missing_dependencies(observed)
    assert simulator.step(observed, np.random.default_rng(1)).state.terminal
    automatic = advance_state(PAState(10, 20), 'automatic_ball')
    assert automatic.history[-1].source_description == 'automatic_ball'
    assert not simulator.missing_dependencies(automatic)
