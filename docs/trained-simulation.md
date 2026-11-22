# Sprint 2.1 trained-model repeated-pitch execution

The private runner connects both existing frozen classifiers to the historical
feature provider, an empirical conditional details generator, and the PA count
engine. It does not refit either model or resolve balls in play into hits/outs.

## Execute and inspect

Activate the Python 3.12 project environment with model dependencies installed.
Private weights must already exist inside ignored `data/models/`. No workflow
downloads missing weights or replaces a missing predictor with mock numbers.

Choose a real query key from the immutable event table, then run:

```bash
mlb-data simulate-pa --input data/processed/game_logs_2026/pitch_events.parquet --game-pk GAME_ID --at-bat-number PA_NUMBER --pitch-number 1 --n 100 --seed 42 --output data/models/simulation_run_001
mlb-data simulation-report --report data/models/simulation_run_001/summary.json
```

`GAME_ID` and `PA_NUMBER` are placeholders, not fabricated example identifiers.
An intermediate starting pitch is supported when its recorded preceding PA
history supplies the required context. Missing/ambiguous history raises an
actionable error. The frozen models contain all March–July training data;
trained forecast mode therefore rejects queries before August 1. Historical
feature replay remains available for diagnostic parity in that period.

Optional flags include `--selection-model`, `--result-model`, `--max-events`
(default 100), and `--min-support` (default 20). Keep outputs in a new private
experiment directory. Existing runs and both original models are preserved.

The optional Streamlit dashboard has **Private trained PA simulation** mode.
Only its explicit run button loads weights/history and executes models. It
caches the shared workspace rather than reading the season again for each
replicate, and displays the local summary and full trace without a download
button. Report-only and idle modes do not load models.

## Reusable APIs

```python
from mlb_at_bat.simulation_runner import TrainedSimulationWorkspace, save_simulation_batch

workspace = TrainedSimulationWorkspace.from_paths(
    'data/processed/game_logs_2026/pitch_events.parquet')
# key = (game_pk, at_bat_number, pitch_number), chosen from real observations.
batch = workspace.simulate(key, n=100, seed=42, max_events=100)
save_simulation_batch(batch, 'data/models/simulation_run_001')
```

One workspace shares read-only native adapters, observed statistics, cached
date snapshots and training-only donor pools across many query contexts.
`batch.summary` contains aggregate results, `batch.traces` contains all private
pitch events/failures, and `batch.runs` contains completed `SimulationRun`
objects. Standalone `simulate_context` defaults to `mock_only`; the workspace
explicitly marks native execution as `trained_models`.

Each PA uses an independent child RNG stream and the same initial observed
snapshot. A replicate updates its own count, workload, recent usage and sequence
history. Simulated outcomes never become observed historical player statistics.

## Coherent post-result details

The new `joint_details_provider` branch samples the coarse Model 2 result first,
then jointly samples compatible measurements and the raw source-description
subtype from one training observation. These details supply subsequent-pitch
history; they never enter the current frozen Model 2 prediction. This is a
statistical factorization, not evidence of a physically causal trajectory model.

The existing prior-characteristics and separate description generator interfaces
remain supported for legacy/tests. Mixing them with the joint provider raises
an error rather than drawing contradictory independent details.

The runner supplies an explicit singleton mapping for a grouped pitch category
only when the saved taxonomy has exactly one native member (`OTHER` → `CS` in
this snapshot). Ambiguous grouped classes need a caller-supplied justified
resolver and cannot be passed to Model 2 as native pitch codes.

## Trace, failure mass and interpretation

`trace.json` records replicate/event, pre/post count, event depth/workload,
sampled selection class, native type, coarse result, complete generated vector,
raw description, named probability distributions, generation tier/support,
readiness and error status. It stays private with the detailed run artifacts.

All requested replicates remain in the summary denominator. If a compatible
details donor is unavailable, even for a sampled coarse terminal result, the
attempt is a failed full-detail trace under this version's conservative policy.
The error record preserves the proposed native pitch, result and terminal flag,
but does not apply an incomplete event or invent a completed ending. The runner
does not mask/renormalize model probabilities or borrow a different native pitch
type merely to force completion.

Reported terminal-event probabilities use all requested attempts. Missing mass
is explicitly represented by failure/cap counts; completed terminal frequencies
are lower bounds under this full-detail completion policy. Completed-only PA
lengths are conditional on successful completion and can be selection-biased.
`detail_generation_failure_fraction` uses all successful and failed detail
proposals; sparse-fallback fractions use the successfully applied event count.

A maximum-event cap retains the actual partial trace and an `event_limit`
status. Terminal endpoints are walk, strikeout, HBP or unresolved ball in play.
Runner advancement, hits/outs, uncaught-third-strike game resolution and scoring
remain outside this sprint.

August contexts are validation-period diagnostics. September contexts are a
reused historical evaluation period because both models were already examined
there. A successful trained-model loop is distinct from historical feature
parity and from independently validated combined predictive quality. Population
comparisons must include failure frequency, conditional/remaining PA lengths,
uncertainty, donor fallback rates and the historical eligibility cohort.

Only source, tests, documentation and approved aggregate summaries belong in
Git. Models, donor observations, prepared examples and full traces remain in
the secure modeling environment under ignored private paths.

## Reproduce the aggregate diagnostic

```bash
mlb-data validate-pa-simulation --input data/processed/game_logs_2026/pitch_events.parquet --pa-input data/processed/game_logs_2026/plate_appearances.parquet --output data/models/new_population_diagnostic --contexts 150 --replicates 20 --seed 20261121 --report-output reports/new_population_diagnostic.json
```

The command samples complete, stable-matchup, fully label-eligible ordinary
physical PAs from September. It retains all failed/capped attempts and writes
detailed contexts and traces only in the private run directory. The explicit
report output contains aggregates only. Existing outputs are preserved.
Comparisons are reused historical diagnostics, not a fresh combined-model test.
Game-cluster bootstrap intervals retain matched historical contexts; rare-event
uncertainty and unmodeled runner/base/score changes limit interpretation.

Published Sprint 2.1 figures can be regenerated from the safe aggregate files:

```bash
python scripts/report_sprint21.py
```

The dashboard also exposes the tracking-coverage audit, August experimental
comparisons and population diagnostic without loading weights. Run
`mlb-data audit-swing-tracking --help` for the source audit workflow; the separate
[miss-distance experiment](miss-distance-experiment.md) is not a production model.
