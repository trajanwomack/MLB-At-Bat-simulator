# Sprint 2.2: expanded frozen-model validation

This sprint diagnoses the Sprint 2.1 PA-length discrepancy. It does not retrain,
calibrate, change probabilities, alter donor tiers, or resolve hits/outs.
September is reused historical diagnostic data. A later, previously unexamined
regular-season acquisition must be reserved and its protocol locked before any
future validation results are inspected. Existing September data cannot be made
untouched retrospectively; postseason data would also change the population.

## Execution

Install Python 3.12 dependencies with `pip install -e '.[dev,model,reports]'`.
Both original private model directories and complete game tables must already
exist locally. No weights are downloaded or replaced by mock predictions.
Run from the repository root:

```bash
mlb-data validate-expanded --input data/processed/game_logs_2026/pitch_events.parquet --pa-input data/processed/game_logs_2026/plate_appearances.parquet --output data/models/new_sprint22_run --contexts 3000 --replicates 10 --workers 2 --batch-size 50 --limit 12
```

This benchmarks twelve contexts from the **fixed 3,000-context sample**, rather
than choosing a different benchmark sample after observing results. Startup and
shutdown costs appear in elapsed time; the compute projection uses measured
context runtimes and is approximate. Worker count must fit available memory:
complete history stores are large. Two workers were used for the expanded run.

Continue with the identical command, removing `--limit 12` and adding `--resume`.
Context selection, model/input/source hashes and policies are verified. Worker
count and batch size can change without changing the keyed random streams.
Per-context checkpoints and trace hashes are verified on resume; corrupt files
or changed execution semantics produce an error. A batch submits at most
`--batch-size` contexts. Progress is printed after each batch, while individual
contexts are checkpointed immediately. Unexpected worker/runtime errors stop
the run and leave completed checkpoints for inspection and resume.

```bash
mlb-data export-validation --run data/models/new_sprint22_run --output reports/new_sprint22_export
```

The export loads completed aggregates and private traces for donor diagnostics;
it never loads weights. It writes approved JSON/CSV and PNG figures. Existing
export directories are preserved. `scripts/report_sprint22.py` provides the same
workflow with the completed sprint's default private/output paths.

Reusable API: `run_expanded_validation` in `mlb_at_bat.expanded_validation` and
`export_validation` / `render_figures` in `mlb_at_bat.validation_reporting`.
Multiprocess callers must use a Python `if __name__ == '__main__':` guard.

## Population and weighting

The primary sample uses Sprint 2.1's complete, stable-matchup, outcome-eligible,
0–0-starting PAs, with every pitch result label eligible and an interpretable
terminal event. It excludes automatic events, pitchouts and ambiguous outcomes.
This is a restricted population; coverage and exclusion counts must accompany
results. Sequential exclusion reasons are mutually exclusive. Additional flag
and pitch-exclusion counts overlap and are explicitly labeled.

Each historical PA has equal weight. Its ten simulations collectively receive
that same weight. Replicates are not ten independent historical observations.
Reports include eligible/selected player, game, date and matchup coverage,
handedness composition and player concentration. Real-history model scoring is
per observed pitch, so longer PAs contribute more scoring rows.

## Primary checks and denominators

Predeclared primary checks are mean-length difference, two-pitch frequency
difference and the pitch-reach survival curve. Detailed count, player-support,
handedness, fallback and observed-length analyses are exploratory. Intervals
for curve points are pointwise, not simultaneous multiple-comparison bounds.

- Ending frequencies and exact-length ending frequencies divide by all
  attempts. Failed/capped runs retain missing mass.
- Length means/quantiles are completed-only and can be selection-biased.
  The primary paired mean first averages successful lengths within each context,
  then weights contexts equally; contexts with no completion cannot supply a
  completed-only length. A pooled completed-only mean is also descriptive.
- Pitch reach means at least n **applied physical events**. Failed next proposals
  are not invented pitches; failure can underestimate reach. Ending hazards
  divide completed endings at n by attempts with n applied events. These are
  diagnostic summaries, not estimates assuming independent censoring.
- Count reach counts unique attempts visiting a count. Occupancy counts every
  pitch there. Visits per PA and repeated visits keep two-strike fouls visible.
- Result and transition rates at a count condition on applied pitches at that
  count. They are not unconditional PA-ending probabilities.

Paired historical uncertainty resamples whole games with matched contexts.
Monte Carlo standard errors separately estimate finite-replicate variability
conditional on the fixed contexts; they are not an additional historical sample.
Intervals spanning zero do not establish equivalence. Rare classes and low
support are visible, and should not drive unsupported subgroup conclusions.

## Diagnose without claiming causal attribution

A: Model 1 probabilities use genuine observed pre-pitch histories.
B: Model 2 uses genuine histories **and the actual thrown pitch type**.
C: Free-running simulations sample pitch types/results and generate later history.
These condition on different information. Compare log loss, Brier, calibration,
expected/observed counts and count/pitch-number groups to identify plausible
mechanisms, not a clean causal decomposition.

Observed-prefix checks start at the third recorded pitch of preselected PAs
when available and compare **remaining** length separately from full-PA length.
They use true recorded prior history. They do not replace prefixes with invented
measurements. No alternative policy is tuned on these comparisons.

The donor audit summarizes native type/result/handedness groups, support bins,
identity loss and sparse usage. Pitcher-specific measurement comparisons also
match native type, result and handedness, requiring at least twenty observed and
generated measurements. Only aggregate discrepancy summaries are public;
player-level diagnostics and full predictions/traces remain in `data/models/`.
Measurement differences can reflect sampling and conditioning differences;
associations with PA length are diagnostic rather than causal evidence.

The export also compares generated measurement quantiles and maximum empirical
CDF gaps with the selected observed population within native-type/result/
handedness groups, requiring at least one hundred observations on each side.
These are descriptive shape comparisons, not independent-sample hypothesis
tests: simulations share contexts, and player mixtures can differ. Reference
PA-length statistics are recomputed only when the original table hashes match.
