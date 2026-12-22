# MLB At-Bat Simulator

## Open locally in VS Code

Clone `https://github.com/trajanwomack/MLB-At-Bat-simulator.git`, then open
`mlb-at-bat.code-workspace` in VS Code. Accept the suggested Python, Jupyter,
and CSV extensions if desired.

Use Python **3.12** for the tested dependency versions. From the repository
root, run:

```bash
python scripts/setup_workspace.py
```

On Windows, `py -3.12 scripts/setup_workspace.py` also selects Python 3.12.
On macOS/Linux, use `python3.12 scripts/setup_workspace.py` if `python` does
not select that version. The script creates a local `.venv`, installs pinned
dependencies, regenerates cleaned datasets and both statistical baselines,
and runs the tests. It does not require Savant access or credentials.
Select the `.venv` Python interpreter
and notebook kernel in VS Code afterward.

You can browse the versioned CSVs immediately, before setup:

- `datasets/2026/views/pitchers.csv`: 649 pitcher profiles.
- `datasets/2026/views/hitters.csv`: all 630 hitter profiles.
- `datasets/2026/views/hitters_min_100_pa.csv`: the 465-player review subset.
- `datasets/2026/views/pitch_arsenal_types.csv`: 3,174 pitcher–pitch-type rows.
- `datasets/2026/baselines/`: pitch-selection probabilities and repertoire coverage.
- `datasets/2026/baselines/hitter_outcomes/`: hitter PA outcome probabilities and profiles.
- `datasets/2026/game_table_examples/`: small pitch-event and completed-PA review tables.
- `datasets/2026/pitchers/` and `datasets/2026/hitters/`: original inputs.
- `notebooks/01_data_review.ipynb`: a guided view of the tables and flags.
- `exploratory analysis.py`: run cells for EDA, pitch sampling, and hitter PA outcomes.

Reference CSVs and baseline review snapshots are versioned. `.venv/`, caches, and regenerated
working outputs under `data/` remain ignored. The older cloud-only paths below
are historical setup instructions; use this section for local VS Code setup.
The setup script builds pitcher and hitter statistical baselines. CatBoost model
training is a separate, optional step described below.

The first milestone is a traceable Baseball Savant dataset for next-pitch
prediction and batter–pitcher outcome statistics. This repository currently
provides ingestion, conservative cleaning, quality reports, exploratory analysis,
game-log tables, reusable statistical baselines, and a supervised CatBoost
pitch-selection and pitch-result pipelines, a PA count engine, and optional
local evaluation dashboard. Trained models now execute repeated-pitch PAs from
historical contexts. Physical realism, general new-matchup queries, and
batted-ball/runner resolution remain separate extensions.

## Sprint 2.1: repeated-pitch trained-model simulation

Both existing frozen models now run repeatedly from an observed historical
matchup context. Direct feature-history queries match the frozen schemas;
training-only conditional donors supply coherent joint measurements and raw
descriptions after each sampled result. Each replicate updates only its own PA
state. No dummy labeled rows, future measurements, or model retraining are used
to connect the production loop.

The initial diagnostic completed **3,000/3,000 PAs across 150 contexts**.
Unresolved balls in play were **67.93% simulated versus 68.00% observed**, with
mean physical PA lengths **3.88 versus 4.03**. This is reused September data
with broad uncertainty, not a fresh end-to-end validation or a guarantee of
matchup accuracy. Sparse donor combinations can still fail explicitly.

The independent research audit found measured unsigned miss distance but no
verified pitch-level timing error or signed alignment. Small August
miss-distance gains have uncertainty intervals crossing zero; experimental
models remain separate and are not used in the core loop.

```bash
python -m mlb_at_bat.cli simulate-pa --input data/processed/game_logs_2026/pitch_events.parquet --game-pk GAME_ID --at-bat-number PA_NUMBER --pitch-number 1 --n 100 --seed 42 --output data/models/new_simulation_run
python -m mlb_at_bat.cli simulation-report --report data/models/new_simulation_run/summary.json
```

Use real observed identifiers for the uppercase placeholders. Intermediate
counts require sufficient recorded preceding history. The local dashboard's
**Private trained PA simulation** mode runs models only after its explicit
button is pressed and displays the private trace. Report-only diagnostics show
tracking coverage, experimental comparisons and aggregate simulation results
without loading weights.

[Sprint 2.1 results and limits](reports/sprint-21.md) ·
[Run and validation instructions](docs/trained-simulation.md) ·
[Feature-history semantics](docs/feature-history.md) ·
[Conditional detail policy](docs/conditional-generation.md)

## Sprint 2: pitch results and simulation infrastructure

Model 2 estimates physical pitch-result probabilities conditional on the selected
pitch type and pre-pitch history. It uses the observed type during historical
training; the integration interface uses a native type resolved from Model 1's
sampled class. Eight documented outcomes preserve foul-tip and foul-bunt rules.
Automatic events, pitchouts, ambiguous metadata and malformed counts are audited
explicitly. The known resumed game is excluded from Sprint 2 histories and
targets without changing the original season tables.

The initial 78-feature Model 2 was evaluated once on **105,992 September
pitches**. Log loss improved **1.5265 → 1.5055** (1.38% relative reduction),
accuracy **36.24% → 36.69%**, and Brier score **0.7473 → 0.7404**. Top-label
calibration error improved slightly; mean classwise error increased. These are
modest conditional pitch-result gains, not a validated complete PA simulator.
See [the sprint completion report](reports/sprint-2.md) and
[the full model evaluation](reports/pitch-result-2026.md).

The [hitter experiment workflow](docs/hitter-experiments.md) isolates identity,
power, discipline, pitch-specific tendencies, lineup slot and sprint speed.
See the [feature coverage and lineup audit](reports/hitter-context-2026.md) and the
[frozen replay and statistical comparison](reports/hitter-audit-2026.md).
The default simulator continues to use the original weights.

The immutable PA state engine and seeded mock harness cover count transitions
and terminal events. They keep batted-ball and runner/out resolution separate.
Typed adapters stop when required history, previous measurements, raw result
subtypes or a native pitch-type resolution are unavailable. Mock smoke tests
do not establish trained-model closed-loop simulation readiness.

```bash
python -m mlb_at_bat.cli model-smoke --seed 42
python -m mlb_at_bat.cli model-report --report reports/pitch-result-2026
python -m mlb_at_bat.cli models
```

For the optional local dashboard, install the separate dependency snapshot:

```bash
python -m pip install -r requirements-dashboard.lock
python -m pip install -e '.[dashboard]'
streamlit run scripts/model_dashboard.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Report-only mode reads approved aggregate summaries and requires no weights.
Open [Local artifact settings](docs/local-artifacts.md) in the sidebar to
select local model directories, verified catalog, event and PA tables, and
optional prepared features across all four private modes. Relative paths
start at the repository root. The dashboard never downloads missing files.
VS Code review cells in `exploratory analysis.py` open Sprint 2 aggregate results
without retraining.

See [model operations](docs/model-workflows.md),
[Model 2 definitions and evaluation](docs/pitch-result-model.md),
[state and integration rules](docs/simulation.md), and
[the architecture diagram](docs/architecture.md).

### Private model artifacts

All trained weights, full prediction tables and prepared historical examples
stay in the secure modeling environment under ignored `data/models/`. Do not
commit them, attach them to GitHub Releases or upload them to external services.
The earlier Sprint 1 archive is now in private storage; Sprint 1 weights and
historical reports are preserved. Only source, tests, documentation and safe
aggregate evaluation summaries are versioned.

Enable the supplied local commit guard and check tracked artifacts:

```bash
git config core.hooksPath .githooks
python -m mlb_at_bat.artifact_security
```

The hook also inspects staged bytes for renamed binaries and archives. Model
output paths in the centralized workflows reject public directories and symlink escapes. Missing Sprint 1
weights do not trigger a download; mock integration remains available.

## CatBoost pitch-selection model

The first supervised model predicts next-pitch probabilities from four cumulative
feature blocks: game context, earlier pitcher history, sequencing/recent usage,
and earlier batter tendencies. Model selection uses August multiclass log loss;
September is held out for the selected model's final evaluation. Reports include
log loss, classwise calibration with sample counts, accuracy, and Brier score.

The 2026 experiment selected **74 features through the sequence block**. On
106,000 September pitches, log loss improved from **1.4210 to 1.2744** and
accuracy from **39.33% to 44.75%**. Mean classwise calibration error improved;
top-label error increased slightly (**0.0058 to 0.0075**). Adding the batter
block gave negligible validation log-loss improvement, so it was omitted from
the selected model.

With `.venv` activated and the full game tables installed:

```bash
python -m pip install -r requirements-model.lock
python -m pip install -e '.[model]'
python -m mlb_at_bat.pitch_model train --input data/processed/game_logs_2026/pitch_events.parquet --output data/models/pitch_selection_catboost --iterations 400 --threads 4
```

Use a new or empty output directory. Original tables remain unchanged. Large
models and predictions stay under ignored `data/`; pulling Git alone does not
download trained binaries. See [the model contract and local usage](docs/pitch-model.md)
and [the full-season evaluation](reports/pitch-model-2026.md). The model consumes
prepared pre-pitch feature rows; connecting it to a closed-loop PA simulator
still requires pitch-result predictions and a history-state updater.

## Game-log tables before modeling

The season logs now produce two main typed tables: `pitch_events.parquet`
(716,792 records) and `plate_appearances.parquet` (183,849 completed PA).
Automatic events remain visible. Starting matchup/context, ending IDs, terminal
outcomes, and eligibility/review flags are explicit. Audit files explain 439
unresolved PA groups and 69 completed PA requiring review; no outcome is invented.

With the raw season archive downloaded, run:

```bash
python -m mlb_at_bat.cli build-game-tables --input data/raw/statcast_2026_regular_season.zip --output data/processed/game_logs_2026
```

Alternatively, install the existing tables from the versioned release below.
The game-table cells in `exploratory analysis.py`
load a week by date, or explicitly use the small versioned review example if
full tables are absent. Large raw/derived data remains outside Git. These are
analysis foundations, not automatically selected model features or training splits.

See [the table definitions and reading instructions](docs/game-tables.md) and
[the season-table audit](reports/game-tables-2026.md).

### Download and install the versioned tables

Data release: [game-logs-2026-v1.0.0](https://github.com/trajanwomack/MLB-At-Bat-simulator/releases/tag/game-logs-2026-v1.0.0).
Download [game_logs_2026_tables.zip](https://github.com/trajanwomack/MLB-At-Bat-simulator/releases/download/game-logs-2026-v1.0.0/game_logs_2026_tables.zip)
through the browser, or use GitHub CLI from the repository root:

```bash
gh release download game-logs-2026-v1.0.0 --repo trajanwomack/MLB-At-Bat-simulator --pattern game_logs_2026_tables.zip --dir data/downloads
```

The ZIP is **108,916,547 bytes**, with SHA-256
`99d0f6164c350f0fb52cd88d84e50d390647b5ef72196a7e3ad647bc7fe5bcc3`.
It is a Release asset, outside the Git tree. The release also supplies the
archive checksum, a checksum list for every member, and the original
`game-tables-2026.json` report. The checksum lists and release notes are
versioned under `releases/game-logs-2026-v1.0.0/`.

The published asset was downloaded from GitHub and verified byte-for-byte,
including all seven archive members. The [publication record](releases/game-logs-2026-v1.0.0/publication.json)
records its asset URLs, sizes, checksums, and verification status.

For a browser download, save the ZIP in `data/downloads/`. Use Python 3.12
to run this block from the repository root (it can be pasted into a temporary
Python file or a VS Code Python cell). It verifies the entire archive and the
reported table hashes before extracting all included files. The destination
must not exist, so an existing installation is never overwritten:

```python
from pathlib import Path
import hashlib
import json
import zipfile

archive = Path("data/downloads/game_logs_2026_tables.zip")
report = json.loads(Path("reports/game-tables-2026.json").read_text())
target = Path("data/processed/game_logs_2026")
if target.exists():
    raise FileExistsError("Preserve the existing directory or choose a new destination.")
with archive.open("rb") as stream:
    actual = hashlib.file_digest(stream, "sha256").hexdigest()
if archive.stat().st_size != report["archive_bytes"] or actual != report["archive_sha256"]:
    raise ValueError("Archive size/checksum mismatch; do not extract.")
with zipfile.ZipFile(archive) as bundle:
    for name, expected in report["output_sha256"].items():
        with bundle.open(name) as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Included file checksum mismatch: {name}")
    if bundle.testzip() is not None:
        raise ValueError("Archive integrity check failed.")
    bundle.extractall(target)
print(f"Verified and installed tables in {target}")
```

Run `python scripts/setup_workspace.py` if dependencies are not installed,
select `.venv` in VS Code, then run the game-table cells in
`exploratory analysis.py`. Installing this snapshot does not regenerate the
dataset or require another Savant download. Large data under `data/` stays
ignored by Git.

## Pitch-selection baseline

Open `exploratory analysis.py` and use **Run Cell** with the `.venv` interpreter.
The pitch-selection sections let you choose a pitcher, inspect their repertoire,
and compare seeded pitch samples with the baseline probabilities. Original
usage percentages remain unchanged; small rounding differences are normalized
only for sampling. Unavailable or incomplete repertoires are explicitly marked.

With the `.venv` interpreter active, run from the repository root:

```bash
python -m mlb_at_bat.cli build-pitch-baseline
python -m mlb_at_bat.cli sample-pitches --player-id 453286 --season 2026 --n-pitches 10000 --seed 42
```

All 649 pitchers currently have usable distributions across 3,174 reported
pitch-type rows. These are independent pitch selections from season usage;
count, hitter context, and pitch results are later steps. The separate hitter
baseline below is not yet connected to this pitch sampler.
See [the reusable API and data rules](docs/pitch-selection.md) and
[the 2026 baseline review](reports/pitch-selection-2026.md).

## Hitter outcome baseline

The hitter baseline calculates strikeout, walk, HBP, single, double, triple,
home-run, and other-PA-outcome probabilities from counts divided by PA. All
630 hitter profiles remain available, including 165 below the optional 100-PA
comparison threshold. Source counts remain unchanged; inconsistent or missing
counts produce an unavailable status instead of invented probabilities.

Use the hitter-selection cells in `exploratory analysis.py`, or run:

```bash
python -m mlb_at_bat.cli build-hitter-baseline
python -m mlb_at_bat.cli sample-plate-appearances --player-id 592450 --season 2026 --n-pa 100 --seed 42
```

These are independent hypothetical plate appearances based on a hitter's
observed season rates, with no pitcher adjustment. The remaining-outcome
category includes ordinary outs and other events; it is not labeled an out.
See [the API and outcome rules](docs/hitter-outcomes.md) and
[the 2026 hitter baseline review](reports/hitter-outcomes-2026.md).

Use the existing checkout in this isolated cloud task; do not create a Git
worktree for ordinary development.

## Setup

Run from `/workspace/MLB-At-Bat-simulator` with Python 3.12:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
```

`requirements.lock` pins the tested runtime and test dependencies for this
Python/Linux environment. The package is installed separately in editable mode.
No credentials, database, or background service are required.

## First verified dataset

The historical sample is an eight-game Savant export from September 3, 2020,
published in the public `pybaseball` test fixtures at a pinned Git commit.
It is an explicitly labeled development sample, not a fresh Savant download
or a representative training dataset.

```bash
.venv/bin/mlb-data sample
.venv/bin/mlb-data clean \
  --input data/raw/historical_sample \
  --output data/processed/historical_sample
```

The raw file has a provenance manifest containing its source URL, retrieval
time, and SHA-256. Repeating `sample` verifies and reuses the cache. Existing
raw files are never overwritten. Source provenance is included in the quality
report. Data and virtual environments are ignored by Git; preserve the cloud
snapshot or export these files separately if needed.

See [the sample findings](reports/historical-sample.md) and
[the cleaning rules](docs/data-cleaning.md).

## Download recent data when Savant access works

Start with one day before expanding to the planned 2025 sample week:

```bash
.venv/bin/mlb-data fetch --start 2025-04-01 --end 2025-04-01
.venv/bin/mlb-data clean \
  --input data/raw/savant \
  --output data/processed/savant
```

The downloader requests regular-season pitch details, one day at a time,
checks the CSV shape and returned game dates, and stores immutable raw files
plus manifests. TLS verification remains enabled. It fails explicitly on an
HTTP error and never silently substitutes the historical fixture. Previously
downloaded days can be reused after verifying their manifests and hashes.
Savant detail downloads were successfully validated in November 2026. Earlier
sessions encountered proxy HTTP 403 responses; availability can vary by host
and session. The MLB schedule API remains unavailable from this environment.

For a resumable season acquisition with two workers, bounded resource use,
daily source manifests, and a streamed combined CSV archive, see
[the season acquisition workflow](docs/season-acquisition.md):

```bash
python scripts/acquire_season.py --season 2026 --through 2026-11-03 --workers 2 --raw data/raw/savant_2026_regular --output data/acquisition/savant_2026_regular
```

The pitch records remain separate from the player-summary exports and model
baselines. Large acquired data is preserved separately from Git.
The [2026 acquisition review](reports/2026-season-acquisition.md) records the
completed export: 716,792 pitch/event rows across 2,429 played games, including
the coverage reconciliation for a cancelled Orioles–Yankees game.

You can also import a CSV exported manually from Savant's search interface:

```bash
.venv/bin/mlb-data clean \
  --input /path/to/export.csv \
  --output data/processed/imported
```

Imports without a download manifest are labeled `user_supplied_csv`, not
verified live downloads. Keep output directories separate from raw inputs.

## Outputs

Each cleaning run writes:

- `pitches.parquet`: chronological, typed records with source-record references
  and a candidate pitch-type eligibility flag.
- `plate_appearances.parquet`: reconstructed groups, mapped batting outcomes,
  completion and sequence flags, and conservative matchup eligibility.
- `rejected_rows.parquet`: questionable records and explicit rejection reasons.
- `quality_report.json`: input hashes and provenance, row accounting, null counts,
  duplicate handling, event distributions, and unresolved cases.

The cleaner preserves unknown and deprecated source columns for inspection.
These tables contain information observed after the pitch: they must not be
passed wholesale into a next-pitch model. The [CatBoost feature builder](docs/pitch-model.md)
explicitly selects and shifts historical predictors; richer matchup aggregation
remains a later step.

## Uploaded pitcher-season summaries

Season summaries use a separate command; they are not individual pitch rows.
To archive and clean an uploaded Savant-style pitcher summary:

```bash
.venv/bin/mlb-data clean-pitchers \
  --input /path/to/stats.csv \
  --raw-output data/raw/pitcher_seasons_2026/stats.csv \
  --output data/processed/pitcher_seasons_2026 \
  --min-innings 10
```

After the first import, the archived raw CSV can also serve as `--input`.
No network access is needed. Repeating the command verifies and reuses the
raw archive; differing input at an existing raw destination is refused.

Outputs include full `pitcher_profiles.csv` and Parquet files, a compact
`pitcher_summary.csv`, `flagged_pitchers.csv`, rejected rows, and a JSON quality
report. Blank source columns can be omitted from the clean table; all supplied
values remain in the byte-for-byte raw archive. Malformed optional values are
flagged and their columns retained, even if coercion makes the column empty.
Unknown columns remain strings. Conflicting duplicate player-season records
and invalid identities/innings-threshold records are quarantined.

Baseball innings notation is retained as text and decimal innings are computed
from recorded outs. Percentage-point fields retain their source units alongside
explicit fractional variants; slugging and other decimal rates retain their
existing scales. Arithmetic/rate discrepancies are flagged rather than silently
corrected. See [the 2026 upload findings](reports/pitcher-season-2026.md).

Use player IDs for joins, not names. Full-season summaries cannot reconstruct
pitch sequences or direct batter–pitcher history. They also cannot be used as
features for earlier pitches in that same season without leaking future data.

## Related pitcher exports and combined view

Keep separate raw exports for stats, bat tracking, contact quality, location,
and arsenal. The combined master is generated from cleaned category tables;
it is not the only copy of the data. Player ID and season are the join keys.

To import a new batch, replace the five input paths below with your files:

```bash
.venv/bin/mlb-data clean-pitcher-exports \
  --stats /path/to/2026pitcher_statcast_stats.csv \
  --bat-tracking /path/to/2026_pitcher_battracking_10innings.csv \
  --contact /path/to/2026pitcher_quality_contact_10inning.csv \
  --location /path/to/2026pitcher_pitch_location_10inning.csv \
  --arsenal /path/to/2026pitcher_pitch_arsenals_10innng.csv \
  --raw-output data/raw/pitcher_exports_2026_10ip \
  --output data/processed/pitcher_exports_2026_10ip
```

After import, the same command can use `stats.csv`, `bat_tracking.csv`,
`contact.csv`, `location.csv`, and `arsenal.csv` from the raw directory as
inputs. It verifies cached hashes and uses no network. Re-exported files with
different contents need a new raw directory; raw archives are never replaced.
Do not supply both the original stats file and its identical renamed copy as
separate datasets.

The output directory contains category CSV/Parquet tables, a cleaned `stats/`
subdirectory, `pitcher_master.csv` and Parquet, `pitch_arsenal_types.csv` and
Parquet, `source_differences.csv`, `data_dictionary.csv`, and `quality_report.json`.
The last report marks a completed run. See
[the five-export audit](reports/pitcher-exports-2026-10ip.md).

The stats table anchors a one-row-per-pitcher-season left join. Coverage flags
show missing category rows, and no pitcher is dropped merely for missing
advanced statistics. Each join validates one-to-one keys. Equal known shared
metrics use the stats column in the master after comparing values; conflicting
values retain separate source columns. New category fields carry source
prefixes, so the origin remains visible. Category tables retain their source
metrics independently.

Arsenal `n_*_formatted` fields are usage percentages, renamed to
`*_usage_percent`; `n` becomes `arsenal_pitch_total`. The long arsenal table
contains individual pitch types and observed percentages, with separate
fractional values. Fastball/breaking/offspeed family totals remain in the wide
arsenal table and are not added as extra pitch types. No integer per-type pitch
counts are inferred from rounded percentages. Known empty type columns remain
nullable; an unreported type is not automatically converted to zero.

Signed movement and angle values remain signed. Source units are retained;
source metric definitions should be reviewed before modeling. Comparisons of
arsenal, zone, or pitch-family totals are reported as source differences, not
silently corrected. `has_source_total_difference` is separate from the basic
stats quality flags. It does not by itself mean a pitcher should be excluded.

## Hitter profiles and specialist measurements

`clean-hitter-exports` imports nine player-season files. It produces a batting
master and separate catcher, catch-probability, jump, and running tables. See
[the hitter audit and reproduction command](reports/hitter-exports-2026.md).

The full master retains 630 players. A flag and separate view identify the
465 with at least 100 PA, preserving the other 165. No innings threshold is
applied to hitters. File rows without specialist measurements remain nullable;
file coverage and actual measurements are separate flags. Signed OAA,
expected-stat differences, angles, and jump metrics remain signed. The running
export's home-to-first time and bolts are not relabeled as sprint speed.

## Sprint 2.2: expanded validation and interactive matchups

The frozen-model validation workflow expands to 3,000 distinct September PAs
with ten simulations each, genuine-history model scoring, count transitions,
PA-length hazards, donor-support audits and game-cluster uncertainty. Checkpoint
and resume preserve keyed random streams. September remains reused diagnostic
data. See [execution and interpretation](docs/validation-sprint-22.md).

The optional Streamlit **Matchup explorer** lets you choose a pitcher, a supported
historical hitter matchup and starting context, then inspect numbered pitches
in a rotatable 3D batter/box scene. Display positions are schematic and never
model inputs. See [installation and controls](docs/matchup-explorer.md).

Read the [Sprint 2.2 findings and charts](reports/sprint-22.md) and
[verification record](reports/sprint-22-verification.json). Aggregate exports
under `reports/sprint-22/` run without private weights; actual matchup simulation
requires the private modeling environment.

## Sprint 2.3: independent pitcher–hitter scenarios

**Custom matchup** in Streamlit selects supported pitcher and hitter identities
independently, including pairs with no recorded meeting. Choose an explicit
historical cutoff, inning, outs, bases and score. The initial policy is a fresh
0–0 PA with zero current-game workload; advanced starts require genuine history.
The frozen models and original per-model historical semantics are reused.

See [setup, Python API, CLI commands and assumptions](docs/custom-matchups.md).
The pitch-selection model uses batting side; the pitch-result model also uses
hitter identity and pitch-type history. Initial same-side hitter changes need
not alter pitch-selection probabilities. Sampled scenario outcomes are not
measured matchup accuracy, and balls in play remain unresolved.

Read the [Sprint 2.3 completion report](reports/sprint-23.md),
[first-known-meeting diagnostics](reports/sprint-23-validation.json), and
[verification record](reports/sprint-23-verification.json). The Custom matchup
mode runs in the private modeling environment; Git pulls do not include weights,
identity snapshots or complete game tables.
