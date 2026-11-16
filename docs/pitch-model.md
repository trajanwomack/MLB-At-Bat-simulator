# CatBoost pitch-selection model

The supervised model estimates a distribution over the next pitch type from
pre-pitch context and observed history. It predicts pitch selection, not pitch
results or completed plate-appearance outcomes. The earlier season-percentage
sampler remains available separately.

## Install and train

Use the repository's Python 3.12 environment and install the versioned game
tables described in the README. Then, from the repository root with `.venv`
activated:

```bash
python -m pip install -r requirements-model.lock
python -m pip install -e '.[model]'
python -m mlb_at_bat.pitch_model train --input data/processed/game_logs_2026/pitch_events.parquet --output data/models/pitch_selection_catboost --iterations 400 --threads 4
```

The output directory must be new or empty. Training never overwrites the input
tables. Model binaries and full prediction tables stay under ignored `data/`;
small evaluation reports are versioned separately. The model dependencies are
optional: normal workspace setup still builds the statistical baselines without
training a classifier.

## Install the trained bundle

The sprint also supplies `pitch_selection_catboost_2026_v1.zip` (about 2.7 MB),
containing the selected model, schema, metrics and 64 prepared prediction
examples. Git pulls include the code/reports; the model ZIP is a separate
download. Save it in `data/downloads/` and run this from the repository root
after installing the model dependencies:

```python
from pathlib import Path
import hashlib
import json
import zipfile

archive = Path('data/downloads/pitch_selection_catboost_2026_v1.zip')
expected = json.loads(Path('reports/pitch-model-2026/verification.json').read_text())['inference_bundle']
with archive.open('rb') as stream:
    if hashlib.file_digest(stream, 'sha256').hexdigest() != expected['sha256']:
        raise ValueError('Model bundle checksum mismatch.')
target = Path('data/models/pitch_selection_catboost')
if target.exists():
    raise FileExistsError('Preserve the existing model or choose another destination.')
with zipfile.ZipFile(archive) as bundle:
    if bundle.testzip() is not None:
        raise ValueError('Model bundle integrity check failed.')
    bundle.extractall('data/models')
```

The included README shows how to load `example_features.parquet` and call
`predict_proba`. No retraining or season-table download is needed for that
example. `example_context.csv` identifies the original pitches and actual
labels for comparison; labels are not prediction inputs. The ZIP and every
included file have recorded SHA-256 checksums.
The sprint completion message provides the workspace bundle download. Its
checksum is also recorded in the versioned
[verification report](../reports/pitch-model-2026/verification.json).

## Target and feature blocks

Each example is one physical pitch with a known pitch type and a valid
pre-pitch count. Automatic balls/strikes, pitchouts, unknown codes, and the one
locally inconsistent count row are excluded as supervised targets. Automatic
events remain in the source history so count and sequence context are preserved.
Pitch targets do not require a completed, eligible plate appearance.
They are not restricted to the season-profile exports' 10-IP cohort; pitchers
with little observed history receive shrinkage/fallback features.

Native codes with at least 100 training examples remain separate. Rarer codes
are pooled into `OTHER`; future unseen valid codes also map to `OTHER`.
The class mapping is saved in the model manifest. This season has 14 native
classes plus `OTHER`, which contains the 99 training `CS` pitches.

Four experiments add feature blocks cumulatively:

| Block | Added information |
| --- | --- |
| Core | Pitcher identity, handedness, count, inning/outs, occupied bases, pitcher-side score lead, pitch number within PA |
| Pitcher | Earlier-date repertoire and handedness splits with support and shrinkage, pitches already thrown this game, days since observed appearance, prior encounters with this batter in this game |
| Sequence | Previous recorded event's type/result and measured velocity/location/movement within the PA, same-pitcher flag, prior 50 physical pitches' usage and support |
| Batter | Earlier-date swing, whiff, contact and chase rates with support/shrinkage for every candidate pitch class, plus marginal count tendencies |

Batter features expose a vector over all candidate classes. The pitch actually
thrown never selects which batter statistic becomes an input. Contact means
one minus whiffs per swing and includes fouls; chase uses Savant zones 11–14.
Supports are included so small samples remain visible.

Stadium/weather, leverage, release-point consistency, matchup-specific career
rates, and recent velocity trends are deferred. The feature-importance tables
describe fitted prediction contributions, not causal effects. These cumulative
experiments measure each block's contribution in this order, not every possible
combination or interaction.

## Time boundaries and evaluation

The split uses complete dates: March 25–July 31 for fitting, August 1–31 for
selection/early stopping, and September 1–27 for the final test. There is no
random pitch split. All experiments use the same examples, class order, seed,
and CatBoost settings. Each has at most 400 depth-6 trees, with validation
early stopping after 40 rounds without improvement.
CatBoost labels its per-iteration validation `eval_set` as `test` in the console;
that column is August validation, not the held-out September test.

Cross-game historical features are frozen before each official game date. Same-game counts
and sequences use only preceding events. Game IDs are never used to infer the
order of separate games played on the same day. Ambiguous same-day pitcher
appearances reset the recent-pitch window for subsequent dates.

An independent schedule/live-feed audit found one resumed game, `824912`:
84 pitches were played June 16 and 226 on June 17, but all 310 source rows use
the June 16 official date. Both dates are within training; no resumed game
crosses the validation/test boundaries. This version retains the original
tables and official dates, so histories, rest and game workload around this
interruption approximate actual event time. Actual-pitch timestamp reconciliation
is needed because resumed June 17 pitches can enter June 17 prior-date histories
prematurely. This reconciliation
is a later data refinement. See the
[chronology audit](../reports/pitch-model-2026/chronology-audit.json).

During validation and test, history advances using observed completed earlier
dates, while the classifier remains frozen. This measures next-pitch forecasts
with newly observed game history. It does not measure a season forecast made
once before the validation/test period starts.

Model selection uses August multiclass log loss. The simplest cumulative block
within 0.001 of the best loss is selected. Only that frozen model is evaluated
on September; it is not refit on August afterward. The comparison baseline is
a strictly earlier-date pitcher repertoire, shrunk toward an earlier-date
league distribution, on exactly the same target rows and classes. Full-season
2026 player summaries are never joined into historical predictors.

The reports contain:

- Multiclass log loss: mean negative log probability assigned to the true type;
  lower is better.
- Accuracy: fraction whose highest-probability type matches the observed type.
- Multiclass Brier score: mean sum of squared errors across classes, from 0 to 2.
- Top-label expected calibration error (ECE): count-weighted confidence versus
  accuracy gaps in 15 equal-width bins.
- Classwise reliability: mean predicted probability, observed frequency, and
  sample count for each class and bin, plus per-class and macro ECE.

Calibration is evaluated without fitting a post-hoc calibrator. Small aggregate
ECE does not establish calibration for rare pitches or individual matchups.
Inspect classwise bins and their counts, particularly at high probabilities.

## Load predictions

```python
from mlb_at_bat.pitch_model import PitchSelectionModel

model = PitchSelectionModel.load("data/models/pitch_selection_catboost")
# df_pre_pitch_features must contain the manifest's required feature columns.
df_pitch_probabilities = model.predict_proba(df_pre_pitch_features)
```

Columns are the manifest's ordered classes; every row sums to one. Loading
checks the model SHA-256. Prediction validates the feature schema and handles
categorical missing values consistently with training. Extra dataframe columns
are ignored; missing required columns cause an error.

`build_pitch_features` in `mlb_at_bat.pitch_features` prepares aligned features,
targets and keys from complete observed event history using the saved taxonomy,
smoothing and window settings. Supplying only an isolated pitch or a short
date slice loses its earlier history and changes the inputs. The builder is a
historical training/evaluation transformer; prediction accepts already prepared
feature rows. An online history-state service is a later step.

Sequence measurements in real logs are available after previous pitches. A
closed-loop simulated PA will need a pitch-result/measurement generator to
supply those values and update the state. This classifier alone does not yet
simulate a complete PA. An individual pitch probability or 100 sampled pitches
also does not establish a batter-versus-pitcher PA outcome probability.

## Artifacts and reproducibility

The experiment saves the chosen `model.cbm`, `model_manifest.json`, all four
block models, validation/final-test metrics, calibration CSVs, importances,
test predictions, and SHA-256 checksums. The manifest records the input digest,
ordered feature schema, class mapping, historical protocol, parameters and
runtime versions. Keep it with the model. The final report links the measured
results. Regenerate its tables and standalone calibration figures from an
existing experiment without retraining:

```bash
python scripts/report_pitch_model.py --experiment data/models/pitch_selection_catboost
```

The CatBoost evaluation cell in `exploratory analysis.py` opens the small
versioned metrics and classwise calibration dataframes without loading the
model or training anything.
