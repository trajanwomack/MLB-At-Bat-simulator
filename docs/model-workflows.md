# Model operations and local evaluation

Run these commands from the repository root with its Python 3.12 `.venv`
activated. `mlb-data` and `python -m mlb_at_bat.cli` use the same parser;
existing cleaning and statistical-baseline commands remain available.

## Audit and train

```bash
mlb-data audit-pitch-results --input data/processed/game_logs_2026/pitch_events.parquet --output reports/pitch-result-label-audit.json
mlb-data train-pitch-result --input data/processed/game_logs_2026/pitch_events.parquet --output data/models/pitch_result_benchmark --benchmark
mlb-data train-pitch-result --input data/processed/game_logs_2026/pitch_events.parquet --output data/models/pitch_result_catboost_2026_v1 --iterations 200 --threads 4 --report-output reports/pitch-result-2026
```

The audit writes aggregate description/event counts, explicit exclusions and
class balance. It preserves the original table. Existing audit output files
are not overwritten. Training outputs must be a new experiment inside
`data/models/`; the existing Sprint 1 directory is reserved. The benchmark
uses only training/validation samples and never scores September. Full training
prints progress and elapsed time, selects by validation log loss, and evaluates
one frozen classifier on the final test period. `--train-end` and
`--validation-end` set exclusive boundaries; defaults are August 1 and September
1, 2026. Configuration errors are reported before training starts.

Install the optional model dependencies before fitting:

```bash
python -m pip install -r requirements-model.lock
python -m pip install -e '.[model]'
```

The explicit `train-pitch-selection` command wraps the existing Sprint 1
trainer, with private-output protection. Sprint 2 does not need to refit Model 1.

## Inspect results and run infrastructure smoke tests

```bash
mlb-data model-report --report reports/pitch-model-2026
mlb-data model-report --report reports/pitch-result-2026
mlb-data models
mlb-data model-smoke --seed 42
python -m pytest -q
```

`model-report` reads aggregate metrics and date/sample summaries without
importing CatBoost or loading weights. `models` inspects private manifests and
file availability; it does not load or download classifiers. `model-smoke`
uses declared mock probabilities to exercise seeded, independent PA replicates
and count transitions. Its results are test fixtures, not learned forecasts.

Open `exploratory analysis.py` in VS Code and run its Sprint 2 `# %%` cells to
load metrics, feature blocks, outcome support, importance and calibration into
dataframes. A later cell plots observed outcome counts if Matplotlib is
available. These cells neither train a model nor require private weights.
If the Sprint 2 report is absent, they explain which report is missing.

## Optional local dashboard

```bash
python -m pip install -e '.[dashboard]'
streamlit run scripts/model_dashboard.py --server.address 127.0.0.1
```

The dashboard is local and optional. Its default **Report only** mode uses
approved aggregate files in `reports/` and supports both Pitch Selection and
Pitch Result. It shows baseline comparisons, chronological sizes, cumulative
feature-block results, importance, observed class frequencies, and top-label or
classwise calibration curves with bin counts. CatBoost and private model files
are not needed for this mode. Empty reports or missing aggregate charts are
identified explicitly.

Calibration error is an absolute probability gap: ECE 0.01 corresponds to a
one-percentage-point average gap under the documented bins. Log loss measures
probability assigned to the observed class; lower is better. Accuracy measures
whether the most probable class occurred. Small aggregate errors cannot prove
calibration for a rare outcome or individual matchup. Feature importance is a
fitted contribution, not a causal estimate.

## Explicit private historical predictions

If weights and prepared feature history are already available in the secure
workspace, use the dashboard's **Private historical predictions** mode or:

```bash
mlb-data predict-example --model-kind selection --model-dir data/models/pitch_selection_catboost --features data/models/pitch_selection_catboost/example_features.parquet
mlb-data predict-example --model-kind result --model-dir data/models/pitch_result_catboost_2026_v1 --features data/models/pitch_result_catboost_2026_v1/example_features.parquet --output data/models/pitch_result_catboost_2026_v1/historical_probabilities.csv
```

The feature Parquet must contain the frozen model's required pre-pitch columns,
constructed from the correct history. Raw game logs and season profiles are not
interchangeable with these prepared rows. The example paths are illustrative:
if a file is absent, the command stops and explains the missing dependency.
Neither CLI nor dashboard downloads weights, fabricates predictions or creates
sample feature history to bypass a missing input. Existing prediction outputs
are preserved.

Both model and prepared feature paths must resolve inside ignored
`data/models/`. Weight/manifest symlinks and manifest filename escapes are
rejected in this prediction workflow. Model binaries, full predictions and
historical feature rows remain private; only aggregate exports belong in Git.
There is no model-weight upload, archive download or dashboard download button.

Prediction mode is historical evaluation. Repeated trained-model PA simulation
still requires an online feature-history provider and realistic generation of
previous-pitch measurements where required by the selected model. The count
engine and mock harness can be tested independently of those future components.
