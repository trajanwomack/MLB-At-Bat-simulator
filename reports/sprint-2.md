# Sprint 2 completion: pitch results and simulation infrastructure

Sprint 2 delivers a trained, chronologically evaluated pitch-result classifier,
a count/state engine and typed two-model orchestration infrastructure, optional
local model evaluation dashboard, centralized CLI, VS Code review cells, and
private-artifact safeguards. It does not establish complete trained-model PA
simulation readiness.

## Data and labels

The immutable season source contains 716,792 records. Model 2 uses **713,667
eligible physical-pitch targets** and eight fixed semantic outcomes: ball,
called strike, swinging strike, foul, foul bunt, foul tip, ball in play, and HBP.
Blocked balls map to ball; blocked swings and missed bunts map to swinging
strike. Foul tips advance the strike count; ordinary two-strike fouls do not,
while two-strike foul bunts produce strike three.

Explicit exclusions total 3,125 records:

| Reason | Records |
| --- | ---: |
| Automatic count events | 2,309 |
| Missing/unknown pitch type | 381 |
| Entire suspended/resumed game 824912 | 310 |
| Catcher interference | 83 |
| Pitchouts | 40 |
| Inconsistent count transition | 1 |
| Contradictory terminal count | 1 |

The resumed-game exclusion removes it from both targets and historical
statistics, preventing backdated observations from entering earlier-date
histories. The original tables remain unchanged. Other excluded records remain
available for sequencing where appropriate, without inventing normal outcomes.
[The label audit](pitch-result-2026/label_audit.json) records mappings,
description/event counts, missingness, class balance and exclusion policy.

## Initial model results

Model 2 learns `P(result | selected pitch type, pitcher, batter, count, history,
context)`. Historical training uses the observed native pitch type. Simulation
uses a native type resolved from Model 1's sampled category. Cross-game
aggregates use strictly earlier dates; within-game features use preceding
events. Same-pitch measured velocity, location, movement and batted-ball
characteristics are excluded from predictors. Sparse historical rates receive
shrinkage/fallback values and explicit support counts.

Training: **484,823** March–July pitches. Validation: **122,852** August pitches.
Final test: **105,992** September pitches. Five configurations used the same
examples, seed and bounded CatBoost settings (200 trees, depth 5, four threads).
The benchmark used training/validation samples only; all five full fits took
**16.92 minutes**.

| Cumulative block | Features | August log loss |
| --- | ---: | ---: |
| Context | 13 | 1.528532 |
| Selected pitch type | 14 | 1.512111 |
| Pitcher history | 39 | 1.507740 |
| Batter history | 60 | 1.498749 |
| Sequencing/recent form | 78 | 1.497539 |

Selection uses validation log loss with a 0.001 simplicity tolerance. The
**78-feature sequence model** was selected; its incremental gain over batter
history was small but exceeded the threshold. It was not refit on August.

| September metric | Type/count historical baseline | CatBoost |
| --- | ---: | ---: |
| Multiclass log loss ↓ | 1.526515 | 1.505494 |
| Top-class accuracy ↑ | 36.24% | 36.69% |
| Multiclass Brier ↓ | 0.747324 | 0.740415 |
| Top-label ECE ↓ | 0.003812 | 0.003650 |
| Mean classwise ECE ↓ | 0.001465 | 0.002973 |

The log-loss reduction is **1.38%** and accuracy improves **0.45 percentage
points**. This is a modest improvement over a strong conditional baseline.
Calibration is mixed: confidence in the most probable class improves slightly,
but mean classwise error worsens. No post-hoc calibrator was fitted. Rare HBP,
foul-bunt and foul-tip outcomes receive nonzero probabilities but are never
the top prediction in this test. Aggregate error and simulation sample counts
do not establish reliable individual-matchup forecasts.

See [the complete evaluation](pitch-result-2026.md) for per-outcome support,
precision/recall, conditional log loss, confusion counts, feature importance,
calibration plots and bin counts. September was already examined for Model 1;
this is Model 2's final evaluation, not an untouched end-to-end simulator test.

## State and integration infrastructure

The immutable PA state engine handles balls, strikes, ordinary fouls,
two-strike foul bunts/tips, walks, strikeouts, HBP, unresolved balls in play,
and automatic count events. Automatic events increment event depth without
adding physical workload. Terminal PA events do not silently resolve outs,
bases or score; uncaught-third-strike and batted-ball resolution remain separate.

Typed probability, feature, characteristics, descriptor and pitch-type resolver
interfaces connect the two models. Distributions are validated and aligned by
class name. Sampling uses explicit seeds and independent replicate streams.
Observed historical snapshots remain immutable; simulated events update only
their own replicate and never become observed historical training statistics.

The harness raises explicit dependency errors for missing previous measurements
or history, unresolved raw-description subtypes, pooled pitch classes such as
`OTHER`, and result features inconsistent with the sampled native pitch type.
The mock-only smoke run exercises ten PAs without loading weights; its outcomes
are fixtures, not trained-model forecasts.

## Operations, validation and privacy

- Existing CLI commands remain available. Added label auditing, resource
  benchmarking/training, report viewing, private model inventory, mock smoke
  testing, and explicit private historical prediction workflows.
- The optional Streamlit dashboard supports both models in report-only mode
  without weights. Explicit prediction mode uses private weights and prepared
  feature history; missing inputs produce actionable errors, never downloads
  or invented predictions. Both modes were exercised with the real reports;
  Model 2's private historical prediction was verified through CLI and UI.
- VS Code review cells load aggregate dataframes and charts without retraining.
- **261 tests passed**, preserving all Sprint 1 tests. Coverage includes labels,
  leakage prevention, chronological supports/shrinkage, probabilities, native
  save/load parity, count rules, mock integration, CLI, dashboard and security.
- All six original table-file hashes and the Sprint 1 native model/training
  source hashes were verified. Existing Sprint 1 reports are unchanged.
- All 34 original Model 2 training artifacts passed their size/hash checks.
  The saved model exactly reproduced 64 stored probability rows; the private
  historical CLI also matched. See [verification](sprint-2-verification.json).
- Trained weights, prepared examples and full prediction data remain in
  private ignored `data/models/`. None are committed, uploaded, attached to
  a release or offered as downloads. The old Sprint 1 archive was relocated
  into private storage without changing its bytes. Global ignore rules and
  a pre-commit guard help prevent accidental binary/archive/per-pitch commits,
  including renamed signatures in the actual staged index.

## Remaining work

Before trained-model closed-loop simulation, implement and validate the online
feature-history/query provider, realistic previous-pitch characteristics and
compatible raw-description subtype generation, and an explicit native-type
resolution policy. Resolving balls in play into hits/outs and advancing runners
requires another component. Combined simulation quality needs fresh backtesting;
Model 2 calibration and rare-outcome behavior also warrant further validation.

[Architecture](../docs/architecture.md) · [Model operations](../docs/model-workflows.md)
· [State rules](../docs/simulation.md) · [Model definitions](../docs/pitch-result-model.md)
· [Implementation plan](../docs/sprint-2-plan.md) · [Resource benchmark](sprint-2-resource-benchmark.json)
