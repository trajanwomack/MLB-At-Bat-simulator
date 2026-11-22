# Pitch-result prediction and local model evaluation

Model 2 estimates a distribution over the result of a selected physical pitch:

`P(result | selected pitch type, pitcher, batter, count, history, context)`

Historical training uses the pitch actually thrown. Model 1 and Model 2 are
trained independently; during future Monte Carlo simulation, Model 1's sampled
pitch type becomes Model 2's selected-pitch input. Model 2 predicts pitch events,
not the eventual hit/out classification of a ball put in play.

## Labels and preserved source data

The immutable source is `data/processed/game_logs_2026/pitch_events.parquet`.
`pitch_result_labels.py` maps observed descriptions into eight fixed classes:

| Target | Source descriptions / rule meaning |
| --- | --- |
| `ball` | `ball`, `blocked_ball`; the fourth ball produces a walk in the state engine |
| `called_strike` | `called_strike` |
| `swinging_strike` | `swinging_strike`, `swinging_strike_blocked`, `missed_bunt` |
| `foul` | Ordinary foul; count stays at two strikes when already at two |
| `foul_bunt` | Foul bunt; with two strikes it produces strike three |
| `foul_tip` | Caught foul tip including `bunt_foul_tip`; strike even with two strikes |
| `in_play` | `hit_into_play`; hit/out and runner resolution remain separate |
| `hit_by_pitch` | `hit_by_pitch`; terminal PA event |

Automatic balls/strikes are state-engine events and are not physical-pitch
targets. Pitchouts are excluded because the existing ordinary pitch-selection
model does not generate them. Unknown/missing descriptions/types, catcher
interference, invalid counts, and contradictory event metadata receive explicit
exclusion reasons. No unspecified `other` class invents outcomes. Semantic
classes are fixed; no held-out category pooling is performed.

Excluded rows remain in sequencing context when appropriate. The known resumed
game `824912` is conservatively excluded entirely from Model 2 targets and
histories: all 310 source rows use June 16, although 226 pitches occurred June
17. Removing the whole game avoids premature daily history updates and workload
across the interruption. The original table, quality reports and Sprint 1 model
remain unchanged. The aggregate label audit documents every exclusion.

## Install optional dependencies

Use the repository's tested Python 3.12 environment. From the repository root
with `.venv` activated:

```bash
python -m pip install -r requirements-model.lock
python -m pip install -e '.[model]'
```

Core data cleaning and report loading do not require CatBoost or Streamlit.
Model fitting needs the model extra; the optional dashboard has its own extra.
Run `python -m mlb_at_bat.cli --help` to list the centralized commands.

## Audit, benchmark and train

```bash
python -m mlb_at_bat.cli audit-pitch-results --input data/processed/game_logs_2026/pitch_events.parquet --output reports/pitch-result-label-audit.json
python -m mlb_at_bat.cli train-pitch-result --input data/processed/game_logs_2026/pitch_events.parquet --output data/models/pitch_result_benchmark --benchmark
python -u -m mlb_at_bat.cli train-pitch-result --input data/processed/game_logs_2026/pitch_events.parquet --output data/models/pitch_result_catboost --iterations 200 --threads 4 --report-output reports/pitch-result-2026
```

Choose new output directories and a new audit filename. The trainer refuses to
overwrite an existing experiment or train into the preserved Sprint 1 model
directory. Symlink escapes and weight destinations outside private
`data/models/` are rejected. The benchmark fits training/validation samples only,
reports a rough runtime estimate, and never evaluates final-test predictions.
The `-u` option keeps progress visible when redirecting output to a log file.

The five cumulative configurations are context, selected pitch type, pitcher
history, batter history, and sequencing. Historical aggregates use strictly
earlier dates with support counts and shrinkage/fallbacks. Within-game counters
and PA lags use preceding events only. The actual current release speed,
location, movement, exit velocity, launch angle and resulting event metadata
are not predictors. Current pitch type is allowed because it is selected before
the result. Previous measured characteristics are permitted as historical inputs.

March–July fits model parameters; August selects/early-stops the models;
September evaluates the selected frozen model once. Selection prioritizes
validation log loss and chooses the simplest block within 0.001 of the best.
The classifier is not refit on August afterward. Observed earlier held-out
dates advance the feature history, while classifier parameters stay frozen.
CatBoost's internal per-iteration label `validation` refers to August, not the
final September period. September was previously examined for Model 1, so it
is not an untouched end-to-end test of a future combined simulator.

The statistical comparator uses earlier-date pitch-type/count outcome rates
with hierarchical shrinkage. Reports include log loss, top-class accuracy,
multiclass Brier (sum over classes, range 0–2), top-label/classwise calibration
and bin counts, class support, precision/recall/F1, conditional class log loss,
confusion counts and feature importance. Rare-class calibration needs separate
inspection; low aggregate ECE alone is not evidence for any individual matchup.
No post-hoc calibrator is fitted in this sprint.

## Inspect aggregate results without weights

```bash
python -m mlb_at_bat.cli model-report --report reports/pitch-result-2026
python -m mlb_at_bat.cli models
python -m mlb_at_bat.cli model-smoke --seed 42
python scripts/report_pitch_result.py --report-dir reports/pitch-result-2026
```

The renderer uses safe aggregate JSON/CSV exports only, creates the Markdown
sprint report and standalone PNG/SVG calibration/block figures, and never loads
weights or makes predictions. With a read-only home directory, optionally set
`MPLCONFIGDIR` to a writable cache before generating plots.

Open `exploratory analysis.py` in VS Code and run the Sprint 2 `# %%` cells.
They load the small versioned metrics, class performance, calibration bins and
importance dataframes; no model training is triggered.

## Optional local dashboard

```bash
python -m pip install -r requirements-dashboard.lock
python -m pip install -e '.[dashboard]'
python -m streamlit run scripts/model_dashboard.py --server.address 127.0.0.1
```

Report-only mode explores Pitch Selection or Pitch Result performance versus
baseline, sample sizes, block comparisons, importances, class frequencies and
calibration bins without loading CatBoost or private weights. The separate
private historical prediction mode requires actual local weights and matching
prepared feature history. Missing artifacts produce an error; predictions are
never fabricated or downloaded. Keep the dashboard local to the secure modeling
environment; it is not a public model deployment.

## Private historical predictions and integration

```bash
python -m mlb_at_bat.cli predict-example --model-kind result --model-dir data/models/pitch_result_catboost --features data/models/pitch_result_catboost/example_features.parquet
```

This reads private prepared examples created by the trainer. It requires the
local model and validates the feature schema, class order and model checksum.
Raw game logs are not interchangeable with prepared feature rows. The reusable
loader is `PitchResultModel.load(directory)` from `mlb_at_bat.pitch_result_model`;
`predict_proba(frame)` returns a class-aligned DataFrame whose rows sum to one.

Typed probability-provider and feature-builder interfaces let the two models
participate in the same orchestration harness without embedding CatBoost into
the state engine. Unit tests use lightweight mock probability providers and a
seeded NumPy random generator; Sprint 1 weights are not required. Each independent
replicate keeps its own simulated state/history and leaves observed historical
player aggregates unchanged.

Walks, strikeouts, HBP and balls in play terminate the PA state. Ordinary
two-strike fouls remain nonterminal, while foul bunts and caught foul tips can
produce strike three. Automatic count events do not increment physical-pitch
workload. Resolving batted balls, forced runner movement and uncaught-third-strike
batter/runner consequences belongs to later game-resolution components.

Sprint 2.1 connects the frozen models to direct historical feature snapshots
and an empirical joint-details generator for repeated-pitch execution. This
does not establish physical realism or fresh end-to-end predictive quality.
Unsupported details still raise explicit errors; batted-ball and game resolution
remain separate. See [trained simulation](trained-simulation.md). The mock
harness proves orchestration and rules independently of the actual trained runs.

## Artifact policy and validation

All `.cbm` weights, private manifests, full prediction tables and prepared
examples remain inside ignored `data/models/`. They are never committed,
uploaded to external services, published as Release assets, or copied into
version-controlled directories. Version control contains source, tests,
documentation and approved aggregate evaluation exports only. Existing private
Sprint 1 artifacts are preserved; this sprint does not retrain or download them.

```bash
python -m pytest -q
python -m mlb_at_bat.artifact_security
git config core.hooksPath .githooks
```

The opt-in pre-commit hook guards staged artifacts, including renamed model
bytes and archive wrappers. `.gitignore` also protects model suffixes globally.
Automated tests cover mapping/exclusions, time boundaries and leakage, support
and shrinkage, class/probability alignment, seeded mock integration, count and
terminal transitions, private model save/load parity, CLI/error handling,
dashboard report loading, and private artifact destinations. Neither the report
renderer nor the unit suite needs an external weight download.
