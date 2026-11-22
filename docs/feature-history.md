# Frozen-model feature history connection

`FeatureHistoryStore` prepares reusable snapshots from complete observed event
history. `from_observed_query((game_pk, at_bat_number, pitch_number))` returns a
`HistoricalFeatureProvider` and the true pre-pitch `PAState`. The provider offers
`selection_features(state)` and `result_features(state, native_pitch_type)`.
No invented outcome or dummy labeled row is used to obtain query features.

```python
import json
import pandas as pd
from mlb_at_bat.feature_history import FeatureHistoryStore

selection_schema = json.load(open('reports/pitch-model-2026/model_manifest.json'))
result_schema = json.load(open('reports/pitch-result-2026/model_summary.json'))
events = pd.read_parquet('data/processed/game_logs_2026/pitch_events.parquet')
store = FeatureHistoryStore(events, selection_schema, result_schema)
provider, initial_state = store.from_observed_query((GAME_ID, PA_NUMBER, PITCH_NUMBER))
selection_inputs = provider.selection_features(initial_state)
result_inputs = provider.result_features(initial_state, 'FF')
```

The example requires actual accessible private source data and a real pitch key;
the uppercase values are placeholders, not a claimed historical prediction.
The provider's `query_date` and `query_key` identify the snapshot. It is bound to
that matchup and does not silently substitute another player's history.

## Historical semantics

Cross-game counts, rates, shrinkage fallbacks and supports use dates strictly
before the query's official game date. Per-date dictionaries are cached, so
later pitches and independent replicates use lookups rather than repeatedly
scanning the season. Earlier games on the same date do not enter these
statistics, regardless of numeric game-ID order.

The models deliberately retain their distinct original semantics:

- Model 1's prior repertoire includes mapped known physical types, including
  some records excluded as supervised targets. Its official-date suspended-game
  limitation remains as documented in Sprint 1. The provider does not alter
  the frozen model's history definition.
- Model 2 uses only audited eligible outcomes in result counts/rates and
  excludes game 824912 entirely, including from appearance/recent history.
- Unknown physical types/results occupy recent physical-event window positions
  but do not invent a modeled class. Automatic events occupy PA history without
  increasing physical workload or recent physical-event window length.
- The prior-date recent window resets after ambiguous multi-game pitcher dates.
  Current-game preceding events can extend that window, while other games on
  the query date cannot.

Same-game events before the current PA are held separately from current-PA
`state.history`. This avoids double-counting observed prefix events. An observed
intermediate-count start retains all prior events in that PA; subsequent
simulated events are appended only to that replicate. Player/league historical
statistics remain fixed while count, depth, workload and recent sequence
windows advance locally.

## Measurements and handoffs

First-pitch lagged measurements are genuinely missing. Automatic events have
structurally missing physical measurements. Observed raw missing measurements
remain missing in historical features; they are never backfilled using future
rows. Later simulated physical events must supply their required measurements
and Model 1 raw-description subtype before a subsequent forecast.

`PitchRecord.pitcher_id` is optional for backward compatibility. New observed
and generated records retain the throwing pitcher's identity. This allows a
reliever entering mid-PA to preserve the preceding pitch's measurements while
its own workload starts at zero. Older records without an ID are treated as
belonging to the state's current pitcher for the existing workload invariant.

The observed PA prefix is bound to the provider; changing it or removing it
causes an error instead of mixing altered state with original observations.
Prefixes whose physical type or outcome cannot be represented safely fail
explicitly. The store does not manufacture labels for conflicting catcher
interference, unknown descriptions, or inconsistent-count histories.

## Replay verification

Tests compare query feature names, order, categorical values and float32
numbers against both existing historical training builders, including same-day
isolation, automatic events, mid-PA pitcher handoffs, resumed-game policies,
future/current-outcome perturbations, support/shrinkage and simulated updates.
The original builders and native weights are unchanged. Full-season replay
coverage and any unsupported contexts are reported as aggregates in the sprint
evaluation, not hidden by silently filling values.
