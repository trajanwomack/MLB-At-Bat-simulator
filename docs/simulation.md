# Pitch-result integration and PA state

Sprint 2 supplies a typed integration contract and a tested PA count engine.
The mock harness exercises sequencing without trained weights. It does not
establish that the trained models can already simulate complete real matchups.

## Responsibilities

`simulation_state.py` defines immutable `PAState`, `PitchRecord`,
`PitchCharacteristics`, `PitchResult` and `PAOutcome` values. `advance_state`
applies one event and returns a new state. Historical aggregates are copied into
recursively immutable JSON-like mappings/tuples. Each Monte Carlo replicate
starts from the same snapshot; sampled events never update observed player
statistics or another replicate's workload and history.

`simulator.py` defines these replaceable interfaces:

| Interface | Responsibility |
| --- | --- |
| `ProbabilityProvider` | Named classes and a one-row probability dataframe |
| `FeatureProvider` | Selection inputs from current state; result inputs from state and the selected native pitch type |
| `PitchTypeResolver` | Explicit policy resolving a pooled selection class into a native physical pitch code |
| `PitchCharacteristicsGenerator` | Independently generate physical characteristics before Model 2 prediction |
| `SourceDescriptionResolver` | Resolve a sampled coarse outcome into a compatible source-description subtype for subsequent history |

`PreparedModelAdapter` wraps the frozen Sprint 1 or Sprint 2 predictor. Its
private loaders require paths inside ignored `data/models/`, reject symlinked
model/manifest files and require the native `model.cbm` filename. No loader
downloads or retrains a model. Missing artifacts cause an error.

Sprint 2.1 implements the feature-provider contract for observed historical
starting contexts in [feature_history.py](../src/mlb_at_bat/feature_history.py).
It builds unlabeled query features directly, freezes observed statistics, and
updates only replicate-local history. General new matchup/date queries and live
ingestion remain extensions. Supplying fake labeled rows remains unsupported.

## One event

`TwoModelSimulator.step(state, rng)` performs this sequence:

1. Reject terminal states and check known previous-event dependencies.
2. Ask the feature provider for one pre-pitch row for Model 1.
3. Validate Model 1 probabilities and sample a pitch class.
4. Resolve any grouped class into a native pitch type through an explicit policy.
5. Generate independent pitch characteristics if a generator was supplied.
6. Build Model 2 features using that selected native type, then predict/sample
   a physical result. If a `selected_pitch_type` or `pitch_type` column is
   supplied, its value must match the selected native type.
7. Resolve the source-description subtype if a resolver was supplied. The
   generated description is history metadata, never a predictor of its own
   already-sampled result.
8. Apply the result to a new state, retaining the event in PA-local history.

Probability rows must be finite, nonnegative, sum to one and have exactly the
declared class names. Column permutations are aligned by name. Missing or
duplicate classes, unlabeled arrays and incompatible feature rows fail clearly.
The trace retains both `selected_pitch_class` and resolved `pitch_type`.

`run_plate_appearance` stops at a terminal PA event. Its event limit raises a
`SimulationLimitError` containing the partial state instead of inventing an
ending. `run_replicates` uses independent `SeedSequence` child streams and an
unchanged immutable initial snapshot.

## Baseball rules and terminal boundaries

| Result | Count/state transition |
| --- | --- |
| Ball | Add one ball; four balls terminates as walk |
| Called/swinging strike | Add one strike; three strikes terminates as strikeout |
| Foul tip | Add a strike, including strike three |
| Ordinary foul | Add a strike below two; retain two strikes otherwise |
| Foul bunt | Add a strike, including strike three |
| HBP | Terminate as hit by pitch |
| Ball in play | Terminate as unresolved ball in play |
| Automatic ball/strike | Apply count rule and increase event depth; do not increase physical pitch workload |

Automatic events are accepted by `advance_state` as explicit events; they are
not sampled from Model 2's ordinary physical-pitch taxonomy. Their missing
physical measurements are structural and their source descriptions are known.

The PA engine preserves occupied bases, outs and score when a PA terminates.
Walk/HBP forced advances, hits/errors/outs, runner advancement and scoring belong
to a future game-resolution component. A strikeout ends the PA here but does
not assert the batter was retired: uncaught third strikes require base/out
rules. Catcher interference and other excluded exceptional outcomes are not
invented by the simulator.

## Explicit readiness limits

The native Sprint 1 sequence model requires previous-pitch speed, location and
movement. After a simulated physical pitch, a missing required measurement
causes `FeatureDependencyError` before forecasting another pitch. Its genuine
first-pitch missingness and missing measurements after an automatic event have
different meanings and are handled separately. A partial count without any
previous-event history cannot bypass this check by claiming event depth zero.

The same Sprint 1 model uses raw previous source descriptions. Model 2's `ball`
merges `ball` and `blocked_ball`, while `swinging_strike` merges several source
descriptions. A sampled coarse result cannot reconstruct the subtype. Native
adapter readiness therefore requires an observed `source_description` or an
explicit `SourceDescriptionResolver` before the following forecast. The engine
validates that supplied subtypes agree with their coarse result. A realistic
subtype generation now has an explicit training-only empirical joint path in
Sprint 2.1; no default subtype is silently chosen. This path draws the complete
measurement vector and raw subtype together after sampling the coarse result.

Sprint 1's `OTHER` class pools raw `CS` in this training snapshot, while Model 2
uses native pitch codes. Sampling `OTHER` without a resolver raises
`FeatureDependencyError`. A caller can explicitly supply
`ExplicitPitchTypeResolver({'OTHER': 'CS'})` for that known singleton training
pool. This is a declared policy, not evidence that all future unknown pitches
are slow curves. An ambiguous pool needs a justified policy; known trained pool
membership is checked, and `OTHER` is never treated as a physical pitch code.

`SampledPitch.next_step_ready` reports the known dependency gate for the next
nonterminal step; it does not certify that an arbitrary feature provider is
implemented or valid. A supplied characteristics generator alone does not
establish end-to-end trained-model readiness. Online features, descriptor
subtypes, grouped pitch resolution and batted-ball/game resolution also require
explicit implementations and validation.

## Deterministic smoke example

From the repository root with the core environment installed:

```python
from mlb_at_bat.simulator import run_mock_smoke

summary = run_mock_smoke(seed=42)
print(summary)
```

This uses declared fixture probabilities for ten independent PAs. Its summary
is explicitly marked `mock_only` and `trained_models_loaded=False`. No binary,
season dataset or model download is needed. The result is a plumbing/rules test,
not a hitter-versus-pitcher projection.

The integration tests cover class alignment, seeded repeatability, independent
replicates, all count/terminal rules, measurement and descriptor dependency
failures, native/grouped pitch compatibility, immutable snapshots and private
adapter paths. Production predictions remain the separately evaluated historical
Model 1 and Model 2 outputs until these online dependencies are satisfied.
