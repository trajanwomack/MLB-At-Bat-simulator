# Sprint 2.3: independent pitcher–hitter scenarios

The **Custom matchup** mode selects supported players independently. It needs no
recorded meeting, game ID or PA ID. The existing historical explorer remains
available separately. Neither production model is retrained, and the count
engine, pitch taxonomy and empirical donor policy remain unchanged.

## Supported starting policy

The primary policy begins a hypothetical new PA at 0–0, with zero current-game
pitcher workload, zero earlier encounters in that game, and an empty PA prefix.
Users supply inning/half, outs, occupied bases and the pitching team's score lead.
Rest and recent usage derive from strictly prior-date source history, using each
model's original semantics. These assumptions describe the requested scenario;
they do not claim to reconstruct a real game's workload from player names alone.

Each repetition resets the same initial state. Repetitions are independent
Monte Carlo samples, not consecutive real-world PAs accumulating fatigue or
updating observed season profiles. Count, depth, workload and recent pitch/result
history advance within each repetition. Bases, outs and score remain fixed;
walk, strikeout, HBP and unresolved ball in play terminate the PA. Hits/outs,
runner advancement and scoring are not supplied.

A player is supported when verified identity/handedness metadata exists and the
selected role has positive pre-date history: mapped physical repertoire history
for pitchers, audited eligible outcome history for hitters. Fewer than 100 prior
modeled pitches is a review flag, not a rejection or calibration guarantee.
Type-specific zero supports use the existing frozen shrinkage/fallback formulas.
A head-to-head record is never required. Metadata/hand conflicts and impossible
or unsupported states produce explicit errors rather than silent defaults.

## Frozen feature contracts

`PrePitchFeatureProvider` contains the shared, unchanged feature formulas.
`HistoricalFeatureProvider` continues to supply recorded context;
`ConstructedFeatureProvider` supplies explicit scenario context and, optionally,
genuine observed history. Queries are not fabricated labeled rows and do not
copy a recorded matchup and overwrite its player IDs.

The saved selection model uses **74 features** and the result model **78**. The
selection model's hitter input is batting side, not hitter identity. With the
same pitcher, date and initial context, changing only a hitter to another with
the same batting side therefore preserves initial pitch-selection probabilities.
The result model does use hitter ID, pitch-type-specific history, swing/chase/
whiff/contact rates and support. Different results can subsequently change the
count and sequence, so later pitch-selection probabilities can diverge.

Model 1 retains its mapped physical-type history, including some records
excluded as supervised targets and its original official-date/resumed-game
limitation. Model 2 retains audited eligible outcomes and excludes the entire
known resumed game. The models' recent-window resets, same-day game isolation,
shrinkage, float32 values, missingness and class/column ordering are preserved.
First-pitch lagged measurements are genuinely missing. Generated later physical
measurements/raw descriptions come from the unchanged training-only joint donor
policy after the current result is sampled, never before that same result forecast.
Unsupported donor cells can still fail; probabilities are not masked to force
completion.

## Cutoff and metadata provenance

The as-of date is an **exclusive calendar-day cutoff**. Cross-game player stats
use dates strictly before it. Full source history must be installed; do not
filter the input to September or to only the two players before constructing
the store. Same-day history enters only through explicit genuine game evidence.

The public forecast API rejects dates before the latest model training cutoff.
`purpose='feature_replay'` permits earlier feature consistency checks without
claiming an honest forecast. Dates in the model-selection period are explicitly
marked validation-era scenarios. A later as-of date does not make a model
trained/selected on future observations suitable for an honest earlier backtest.
Dates later than one day after available source coverage are rejected: missing
intervening appearances cannot silently be treated as extra days of rest.

Identity metadata comes from an explicitly fetched MLB Stats API `/api/v1/people`
snapshot. Names and batting/throwing traits are verified; recorded Statcast
batting side alone is not used to declare someone a switch hitter. Raw responses
and their SHA-256 checksums remain private. This is a **current identity registry,
not a point-in-time historical trait registry**. Historical stability of those
traits is an explicit assumption and limitation, not a claim that registry data
was available on every earlier date. Historical parity uses the actual known
pre-pitch batting side when compatible with the catalog.

Verified switch hitters conventionally bat opposite the opposing throwing hand.
An explicit L/R choice is allowed for a switch hitter and recorded as a scenario
assumption; it does not predict the hitter's tactical decision. A fixed-side
hitter cannot be silently switched to the opposite side. Pitchers with conflicting
observed throwing sides or unsupported catalog traits are not offered.

## Prepare and run

Install the project dependencies with `pip install -e '.[dev,model,dashboard]'`.
The private models must already exist; these commands never download weights.
If a verified catalog is not installed, explicitly build one into a **new**
ignored snapshot directory:

```bash
mlb-data build-player-catalog --input data/processed/game_logs_2026/pitch_events.parquet --output data/models/player_catalog_2026_v1
```

Existing snapshots are preserved. For a later refresh choose a new versioned
directory and pass its catalog to CLI/API or the dashboard's
[Local artifact settings](local-artifacts.md). Only this explicit preparation command contacts the metadata API;
browsing and simulating do not automatically fetch metadata.

For example, choose available supported IDs and run:

```bash
mlb-data simulate-matchup --input data/processed/game_logs_2026/pitch_events.parquet --catalog data/models/player_catalog_2026_v1/catalog.json --pitcher-id 657277 --batter-id 592450 --as-of 2026-09-28 --bases empty --inning 1 --outs 0 --score-lead 0 --n 100 --seed 42 --output data/models/custom_matchup_001
```

The IDs illustrate API usage, not a claimed prediction result. Available source
coverage and pre-date support are checked at execution. Outcomes and full traces
are saved privately. `mlb-data simulation-report --report data/models/custom_matchup_001/summary.json`
reads the private summary without loading weights.

```python
from mlb_at_bat.custom_matchup import MatchupRequest
from mlb_at_bat.player_catalog import PlayerCatalog
from mlb_at_bat.simulation_runner import TrainedSimulationWorkspace, save_simulation_batch

workspace = TrainedSimulationWorkspace.from_paths(
    'data/processed/game_logs_2026/pitch_events.parquet')
catalog = PlayerCatalog.load('data/models/player_catalog_2026_v1/catalog.json')
request = MatchupRequest(
    pitcher_id=657277, batter_id=592450, as_of='2026-09-28',
    occupied_bases=(False, False, False), inning=1, outs=0)
provider, state = workspace.matchup_service(catalog).prepare(request)
# These are unlabeled query frames, not invented training events.
selection_frame = provider.selection_features(state)
result_frame_for_a_selected_type = provider.result_features(state, 'FF')
batch = workspace.simulate_matchup(request, catalog, n=100, seed=42)
save_simulation_batch(batch, 'data/models/custom_matchup_001')
```

## Advanced genuine game context

Nonzero workload or previous encounters require `ObservedGameHistory`, containing
complete available chronological `prior_event_keys` and, for an intermediate
count, `pa_prefix_keys`. Keys identify genuine source records; missing, duplicate,
reordered, cross-game, wrong-date or incomplete evidence is rejected. Workload
and earlier encounters must agree with that evidence. Evidence must cover known
earlier innings/halves, and an observed ongoing PA prefix cannot be relocated to
a different inning or half. Current-PA records must
start at pitch one, reproduce the requested count, and not terminate the PA.
Required lagged measurements must exist for a rolling forecast, except genuine
structural missingness after an automatic event. Feature replay can retain real
missing measurements without claiming rolling readiness.

The advanced CLI accepts `--history data/models/private_history.json` with:

```json
{"prior_event_keys": [], "pa_prefix_keys": []}
```

The empty example represents fresh context only. Populate it with actual
complete source keys when using `--workload`, `--prior-encounters`, `--balls` or
`--strikes`. No arbitrary count slider or invented synthetic prefix is added.
`observed_context_request(store, key)` is a retrospective evidence adapter for
parity/evaluation, not a prerequisite for a new custom matchup. Evidence is
complete relative to available source records, not a guarantee of unobserved
real-world game history outside that source.

## Streamlit and validation

Run `streamlit run scripts/model_dashboard.py` in the private modeling environment
and select **Custom matchup**. Pitcher and hitter lists are independent. Choose
an as-of date and situation, then press **Simulate custom matchup**. Weights
load only after that explicit action. Support and initialization provenance are
visible; changed settings hide stale results, while changing the displayed PA
or pitch slider does not rerun simulations. The numbered 3D display remains
schematic, and display coordinates never enter either model.

The bounded diagnostic is reproducible with:

```bash
mlb-data validate-first-meetings --input data/processed/game_logs_2026/pitch_events.parquet --pa-input data/processed/game_logs_2026/plate_appearances.parquet --catalog data/models/player_catalog_2026_v1/catalog.json --contexts 200 --replicates 10 --seed 20261201 --output data/models/new_sprint23_validation --report-output reports/new_sprint23_validation.json
```

It compares against the exact Sprint 2.2 serving source, checks both feature and
probability parity, and compares bounded rolling traces. It also tests a supported
pair absent from all available source meetings and evaluates a fixed sample of
first-known-meeting September PAs, with genuine observed context. First meetings
are determined before PA quality exclusions; within-day multi-game ambiguity is
excluded rather than ordered by numeric game ID. This is first within available
official-date records, not lifetime first. The source starts during 2026 and
cannot establish a career encounter history.

Historical feature parity validates implementation consistency, not predictive
accuracy for imaginary matchups. September is reused diagnostic data. Actual-pitch
Model 2 scoring conditions on the thrown type; free-running simulation samples
it. Game-cluster intervals and support accompany results. Comparing this cohort
with Sprint 2.2's general sample is descriptive, not a paired causal comparison.
Weights, prepared historical inputs, donor observations and full prediction/trace
rows remain private; only source, tests, documentation and approved aggregates
belong in Git.
