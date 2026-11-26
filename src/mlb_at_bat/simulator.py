"""Seeded two-model orchestration with explicit feature-dependency boundaries.

Sprint 2.1 supplies an explicit empirical joint-details path for repeated-pitch
execution. Native model history, subtype and pitch-type dependencies remain
validated, and empirical draws do not establish physical realism. Mock
providers exercise the count engine without trained weights.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import json
from pathlib import Path
from types import MappingProxyType
from typing import Protocol, Sequence

import numpy as np
import pandas as pd

from .simulation_state import (
    AUTOMATIC_RESULTS, MEASUREMENT_FIELDS, PHYSICAL_RESULTS, PAState,
    PitchCharacteristics, PitchResult, advance_state,
)


class ProbabilityProvider(Protocol):
    classes: Sequence[str]

    def predict_proba(self, features: pd.DataFrame) -> pd.DataFrame: ...


class FeatureProvider(Protocol):
    """Implementations must use the immutable pre-pitch snapshot and PA state."""

    def selection_features(self, state: PAState) -> pd.DataFrame: ...

    def result_features(self, state: PAState, pitch_type: str) -> pd.DataFrame: ...


class PitchCharacteristicsGenerator(Protocol):
    def generate(self, state: PAState, pitch_type: str,
                 rng: np.random.Generator) -> PitchCharacteristics: ...


class PitchTypeResolver(Protocol):
    """Explicit policy resolving a grouped selection class into a physical code."""

    def resolve(self, selected_class: str, state: PAState,
                rng: np.random.Generator) -> str: ...


class SourceDescriptionResolver(Protocol):
    """Generate a source subtype for future history, after sampling the outcome.

    A merged ball label cannot reveal whether the source event was a blocked
    ball. This separate policy must be supplied and validated explicitly.
    """

    def resolve(self, state: PAState, pitch_type: str, pitch_result: str,
                rng: np.random.Generator) -> str: ...


class JointDetailsProvider(Protocol):
    """Sample compatible measured details and raw subtype after coarse result.

    Returned objects expose characteristics and source_description; dataclass
    metadata is copied into the trace. Details never enter their own Model 2
    prediction because generation happens after that result is sampled.
    """

    def generate_details(self, state: PAState, pitch_type: str, pitch_result: str,
                         rng: np.random.Generator): ...


@dataclass(frozen=True)
class ExplicitPitchTypeResolver:
    """An explicitly supplied deterministic native-code policy, not a learned model."""

    mapping: dict[str, str]

    def __post_init__(self):
        object.__setattr__(self, "mapping", MappingProxyType(dict(self.mapping)))

    def resolve(self, selected_class, state, rng):
        if selected_class not in self.mapping:
            raise FeatureDependencyError(f"No explicit native-pitch resolution for {selected_class}")
        return self.mapping[selected_class]


class FeatureDependencyError(ValueError):
    """Forecasting stopped because required historical measurements are absent."""


class DetailGenerationError(FeatureDependencyError):
    """A sampled proposal exists, but a complete compatible trace cannot be built."""

    def __init__(self, message, proposal, cause_type):
        super().__init__(message)
        self.proposal = proposal
        self.cause_type = cause_type


class SimulationLimitError(RuntimeError):
    def __init__(self, message: str, state: PAState):
        super().__init__(message)
        self.state = state


@dataclass(frozen=True)
class PreparedModelAdapter:
    """Wrap either frozen native model without fitting or changing its weights."""

    model: object
    classes: tuple[str, ...]
    required_previous_measurements: frozenset[str] = frozenset()
    grouped_pitch_types: tuple[tuple[str, tuple[str, ...]], ...] = ()
    requires_previous_description: bool = False
    inference_threads: int = -1

    @classmethod
    def from_model(cls, model) -> "PreparedModelAdapter":
        manifest = model.manifest
        required = frozenset(name for name in MEASUREMENT_FIELDS
                             if f"previous_{name}" in manifest["feature_columns"])
        taxonomy = manifest.get("taxonomy", {}).get("mapping", {})
        groups = tuple((label, tuple(sorted(raw for raw, target in taxonomy.items() if target == label)))
                       for label in manifest["classes"]
                       if any(raw != label and target == label for raw, target in taxonomy.items()))
        raw_description = ("previous_pitch_result" in manifest["feature_columns"]
                           and manifest.get("model_kind", "pitch_selection") == "pitch_selection")
        return cls(model, _classes(manifest["classes"]), required, groups, raw_description)

    @classmethod
    def from_pitch_selection(cls, directory: str | Path, *, project_root=None) -> "PreparedModelAdapter":
        from .pitch_model import PitchSelectionModel
        return cls.from_model(PitchSelectionModel.load(_private_native_directory(directory, project_root)))

    @classmethod
    def from_pitch_result(cls, directory: str | Path, *, project_root=None) -> "PreparedModelAdapter":
        from .pitch_result_model import PitchResultModel
        directory = _private_native_directory(directory, project_root)
        return cls.from_model(PitchResultModel.load(directory, project_root=project_root))

    def predict_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        from .pitch_model import PitchSelectionModel, align_class_probabilities
        from .pitch_result_model import PitchResultModel

        # HistoricalFeatureProvider already returns the frozen serving schema.
        # Avoid repeating every per-column conversion for these prepared rows;
        # arbitrary callers still pass through the original model's validation.
        if type(self.model) in (PitchSelectionModel, PitchResultModel) and isinstance(features, pd.DataFrame):
            manifest = self.model.manifest
            columns = list(manifest['feature_columns'])
            categorical = set(manifest['categorical_columns'])
            schema_matches = (list(features.columns) == columns
                              and len(set(columns)) == len(columns)
                              and not categorical - set(columns))
            if schema_matches:
                numeric_names = [name for name in columns if name not in categorical]
                category_names = [name for name in columns if name in categorical]
                numeric_ready = all(features[name].dtype == np.dtype('float32') for name in numeric_names)
                categories_ready = (all(features[name].dtype == np.dtype('object') for name in category_names)
                                    and all(isinstance(value, str)
                                            for value in features[category_names].to_numpy().flat))
                if numeric_ready and categories_ready and not np.isinf(features[numeric_names].to_numpy()).any():
                    if features.empty:
                        return pd.DataFrame(index=features.index, columns=manifest['classes'], dtype=float)
                    probabilities = align_class_probabilities(
                        self.model.model.predict_proba(features, thread_count=self.inference_threads), self.model.model.classes_, manifest['classes'])
                    return pd.DataFrame(probabilities, index=features.index, columns=manifest['classes'])
        return self.model.predict_proba(features)


def _private_native_directory(directory, project_root):
    from .model_reports import private_artifact_path
    directory = private_artifact_path(directory, project_root=project_root)
    manifest_path = directory / "model_manifest.json"
    model_path = directory / "model.cbm"
    if manifest_path.is_symlink() or model_path.is_symlink():
        raise ValueError("Private model/manifest files cannot be symlinks")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("model_file") != "model.cbm":
        raise ValueError("Native model manifest must name model.cbm inside its private directory")
    return directory


def _classes(values: Sequence[str]) -> tuple[str, ...]:
    labels = tuple(values)
    if (not labels or any(not isinstance(label, str) or not label for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("Probability classes must be unique nonempty strings")
    return labels


def checked_distribution(frame: pd.DataFrame, classes: Sequence[str]) -> np.ndarray:
    """Validate one labeled probability row and align columns by class name."""
    labels = _classes(classes)
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Probability providers must return a labeled DataFrame")
    if frame.shape != (1, len(labels)) or frame.columns.duplicated().any() or set(frame) != set(labels):
        raise ValueError("Probability columns/rows do not match the declared class schema")
    try:
        probabilities = frame.loc[:, list(labels)].to_numpy(dtype=float)[0]
    except (TypeError, ValueError) as exc:
        raise ValueError("Probabilities must be numeric") from exc
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities > 1).any()
            or not np.isclose(probabilities.sum(), 1, atol=1e-8, rtol=0)):
        raise ValueError("Probabilities must be finite, in [0, 1], and sum to one")
    return probabilities


def _feature_row(frame: pd.DataFrame, stage: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or len(frame) != 1 or frame.columns.duplicated().any():
        raise ValueError(f"{stage} features must be one DataFrame row with unique columns")
    return frame


@dataclass(frozen=True)
class SampledPitch:
    state: PAState
    pitch_type: str
    selected_pitch_class: str
    pitch_result: str
    pitch_type_probabilities: tuple[tuple[str, float], ...]
    result_probabilities: tuple[tuple[str, float], ...]
    next_step_ready: bool
    generated_details: tuple[tuple[str, object], ...] = ()


@dataclass(frozen=True)
class SimulationRun:
    initial_state: PAState
    final_state: PAState
    steps: tuple[SampledPitch, ...]


@dataclass
class TwoModelSimulator:
    selection_model: ProbabilityProvider
    result_model: ProbabilityProvider
    features: FeatureProvider
    characteristics_generator: PitchCharacteristicsGenerator | None = None
    pitch_type_resolver: PitchTypeResolver | None = None
    source_description_resolver: SourceDescriptionResolver | None = None
    joint_details_provider: JointDetailsProvider | None = None

    def __post_init__(self):
        if self.joint_details_provider is not None and (
                self.characteristics_generator is not None or self.source_description_resolver is not None):
            raise ValueError('Joint post-result generation cannot be mixed with separate detail generators')
        _classes(self.selection_model.classes)
        outcomes = _classes(self.result_model.classes)
        if set(outcomes) - set(PHYSICAL_RESULTS):
            raise ValueError("Model 2 must predict supported physical-pitch result labels")
        self._required_measurements = frozenset().union(*(
            frozenset(getattr(provider, "required_previous_measurements", ()))
            for provider in (self.selection_model, self.result_model, self.features)
        ))
        if self._required_measurements - MEASUREMENT_FIELDS:
            raise ValueError("Unsupported previous-measurement dependency")
        self._requires_description = any(bool(getattr(provider, 'requires_previous_description', False))
                                         for provider in (self.selection_model, self.result_model, self.features))

    def missing_dependencies(self, state: PAState) -> tuple[str, ...]:
        if state.terminal or not (self._required_measurements or self._requires_description):
            return ()
        if not state.history:
            return (("previous_event_history",) if state.event_depth or state.balls or state.strikes else ())
        previous = state.history[-1]
        missing = []
        if self._requires_description and previous.source_description is None:
            missing.append('previous_source_description')
        if previous.result in AUTOMATIC_RESULTS:
            # Structural missingness after an automatic event matches historical
            # feature semantics; no physical measurement exists for that event.
            return tuple(missing)
        if previous.characteristics is None:
            missing.extend(sorted(self._required_measurements))
        return tuple(missing)

    def step(self, state: PAState, rng: np.random.Generator) -> SampledPitch:
        if not isinstance(state, PAState) or state.terminal:
            raise ValueError("A forecast requires a nonterminal PAState")
        if not isinstance(rng, np.random.Generator):
            raise ValueError("Sampling requires a NumPy Generator")
        missing = self.missing_dependencies(state)
        if missing:
            raise FeatureDependencyError(
                f"Missing previous-pitch inputs: {', '.join(missing)}. "
                "Supply observed prior context, a calibrated pitch-characteristics generator and/or "
                "an explicit source-description resolver as required; "
                "missing values are not silently fabricated for simulated physical pitches.")
        pitch_classes = _classes(self.selection_model.classes)
        selection_features = _feature_row(self.features.selection_features(state), "Model 1")
        pitch_probs = checked_distribution(self.selection_model.predict_proba(selection_features), pitch_classes)
        selected_class = str(rng.choice(pitch_classes, p=pitch_probs))
        pitch_type = selected_class
        groups = dict(getattr(self.selection_model, "grouped_pitch_types", ()))
        if selected_class == "OTHER" or selected_class in groups:
            if self.pitch_type_resolver is None:
                raise FeatureDependencyError(
                    f"Selected grouped pitch class {selected_class} needs an explicit native-pitch resolver "
                    "before Model 2 prediction; grouped classes are not physical pitch codes.")
            pitch_type = self.pitch_type_resolver.resolve(selected_class, state, rng)
            if (not isinstance(pitch_type, str) or not pitch_type.strip()
                    or pitch_type in {"OTHER", "PO", "UN", "UNKNOWN"}):
                raise ValueError("Pitch-type resolver must return a supported native physical-pitch code")
            if selected_class in groups and pitch_type not in groups[selected_class]:
                raise ValueError("Resolved pitch type is incompatible with the selection class's trained pool")
        characteristics = None
        if self.characteristics_generator is not None:
            characteristics = self.characteristics_generator.generate(state, pitch_type, rng)
            if not isinstance(characteristics, PitchCharacteristics):
                raise ValueError("Characteristics generator must return PitchCharacteristics")
        # The selected type is known before result prediction. Actual current-
        # pitch measurements and outcomes are never read from a recorded row.
        result_classes = _classes(self.result_model.classes)
        result_features = _feature_row(self.features.result_features(state, pitch_type), "Model 2")
        for column in ("pitch_type", "selected_pitch_type"):
            if column in result_features:
                value = result_features[column].iloc[0]
                if not isinstance(value, str) or value != pitch_type:
                    raise ValueError(f"Model 2 {column} must match the sampled native pitch type {pitch_type}")
        result_probs = checked_distribution(self.result_model.predict_proba(result_features), result_classes)
        outcome = str(rng.choice(result_classes, p=result_probs))
        description = None
        details_metadata = ()
        if self.joint_details_provider is not None:
            try:
                details = self.joint_details_provider.generate_details(state, pitch_type, outcome, rng)
            except (ValueError, RuntimeError) as exc:
                proposal = {'proposed_pitch_type': pitch_type, 'proposed_result': outcome,
                    'selected_pitch_class': selected_class,
                    'proposed_terminal': (outcome in {'in_play', 'hit_by_pitch'}
                        or (outcome == 'ball' and state.balls == 3)
                        or (outcome in {'called_strike', 'swinging_strike', 'foul_tip', 'foul_bunt'} and state.strikes == 2)),
                    'pitch_type_probabilities': dict(zip(pitch_classes, map(float, pitch_probs))),
                    'result_probabilities': dict(zip(result_classes, map(float, result_probs)))}
                raise DetailGenerationError(f'Compatible details unavailable: {exc}', proposal,
                                            type(exc).__name__) from exc
            characteristics = getattr(details, 'characteristics', None)
            description = getattr(details, 'source_description', None)
            if not isinstance(characteristics, PitchCharacteristics):
                raise ValueError('Joint details must contain complete PitchCharacteristics')
            from .pitch_result_labels import DESCRIPTION_TO_RESULT
            if (not isinstance(description, str)
                    or DESCRIPTION_TO_RESULT.get(description.strip().lower()) != outcome):
                raise ValueError('Joint details source description must match the sampled result')
            if is_dataclass(details):
                details_metadata = tuple((item.name, getattr(details, item.name)) for item in fields(details)
                                         if item.name not in {'characteristics', 'source_description'})
        if self.source_description_resolver is not None:
            description = self.source_description_resolver.resolve(state, pitch_type, outcome, rng)
            from .pitch_result_labels import DESCRIPTION_TO_RESULT
            if (not isinstance(description, str)
                    or DESCRIPTION_TO_RESULT.get(description.strip().lower()) != outcome):
                raise ValueError("Source-description resolver must return a compatible ordinary-pitch subtype")
        next_state = advance_state(state, outcome, pitch_type=pitch_type, characteristics=characteristics,
                                   source_description=description)
        return SampledPitch(next_state, pitch_type, selected_class, outcome,
                            tuple(zip(pitch_classes, map(float, pitch_probs))),
                            tuple(zip(result_classes, map(float, result_probs))),
                            not next_state.terminal and not self.missing_dependencies(next_state),
                            details_metadata)

    def run_plate_appearance(self, state: PAState, *, seed: int = 42,
                             max_events: int = 100) -> SimulationRun:
        if state.terminal:
            raise ValueError("Initial plate appearance must be nonterminal")
        if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
            raise ValueError("max_events must be a positive integer")
        rng = np.random.default_rng(seed)
        current, steps = state, []
        for _ in range(max_events):
            event = self.step(current, rng)
            current = event.state
            steps.append(event)
            if current.terminal:
                return SimulationRun(state, current, tuple(steps))
        raise SimulationLimitError("PA event limit reached without a terminal result", current)

    def run_replicates(self, initial_state: PAState, *, n: int, seed: int = 42,
                       max_events: int = 100) -> tuple[SimulationRun, ...]:
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError("n must be a nonnegative integer")
        # Independent child streams and immutable snapshots prevent one sampled
        # PA from updating another replicate or the observed player histories.
        streams = np.random.SeedSequence(seed).spawn(n)
        return tuple(self.run_plate_appearance(initial_state, seed=stream, max_events=max_events)
                     for stream in streams)


class _MockFeatures:
    def selection_features(self, state):
        return pd.DataFrame({"balls": [state.balls], "strikes": [state.strikes]})

    def result_features(self, state, pitch_type):
        return pd.DataFrame({"pitch_type": [pitch_type], "balls": [state.balls], "strikes": [state.strikes]})


@dataclass(frozen=True)
class _MockProbabilities:
    classes: tuple[str, ...]
    probabilities: tuple[float, ...]

    def predict_proba(self, features):
        return pd.DataFrame([self.probabilities], columns=self.classes)


def run_mock_smoke(seed: int = 42) -> dict:
    """Deterministic integration smoke; probabilities are declared test fixtures."""
    engine = TwoModelSimulator(
        _MockProbabilities(("FF", "SL"), (.6, .4)),
        _MockProbabilities(("ball", "called_strike", "swinging_strike", "foul", "in_play", "hit_by_pitch"),
                           (.3, .15, .15, .2, .19, .01)), _MockFeatures())
    initial = PAState(10, 20, historical_snapshot={"source": "mock fixture; no learned forecasts"})
    runs = engine.run_replicates(initial, n=10, seed=seed)
    counts = {}
    for run in runs:
        outcome = run.final_state.terminal_outcome.value
        counts[outcome] = counts.get(outcome, 0) + 1
    return {"mode": "mock_only", "trained_models_loaded": False, "seed": seed,
            "plate_appearances": len(runs), "terminal_outcomes": counts,
            "physical_pitches": sum(len(run.steps) for run in runs),
            "initial_state_unchanged": initial.event_depth == 0 and initial.physical_pitches_today == 0}
