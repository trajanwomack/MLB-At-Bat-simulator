# Sprint 2: pitch-result model evaluation

The validation-selected **sequence** cumulative block uses **78 features**.
On **105,992 held-out pitch events**, its multiclass log loss is
**1.505494**, versus **1.526515**
for the statistical baseline (1.38% relative reduction). Top-class
accuracy is **36.69%**. This is pitch-result forecasting with
observed history; complete trained-model PA simulation remains a later stage.

## Data and target

Input pitch-event SHA-256: `a6930a710cfddc373db25394bb76bd3cc923f6267d2dbfd111efd38ac535d5df`.
The original season tables and Sprint 1 model are preserved. The derived
Sprint 2 pipeline removes all 310 source rows from resumed game `824912`, from
both targets and history. This conservative exclusion prevents the 226 resumed
June 17 pitches, officially dated June 16, entering June 17 histories too early.
It also avoids interpreting workload across the interruption as one day's load.

There are eight fixed, mutually exclusive semantic classes: `ball`,
`called_strike`, `swinging_strike`, `foul`, `foul_bunt`, `foul_tip`, `in_play`,
and `hit_by_pitch`. Their rule meanings are fixed rather than pooled using
held-out frequencies. Blocked balls map to ball; blocked swinging strikes and
missed bunts map to swinging strike. A caught foul tip, including
`bunt_foul_tip`, is a strike even with two strikes. A foul bunt with two strikes
also produces strike three; an ordinary foul does not.

Automatic count events, pitchouts, unknown/missing descriptions or pitch types,
catcher interference, invalid counts, and contradictory terminal metadata are
explicitly audited/excluded from supervised targets. Excluded events remain
in sequence context where appropriate; ambiguous outcomes are never invented.
See the [complete label audit](pitch-result-2026/label_audit.json) for source counts,
mapping, class balance, missingness and exclusion reasons.

## Chronological protocol

| Partition | Inclusive dates | Pitch targets |
| --- | --- | ---: |
| Train | 2026-03-25–2026-07-31 | 484,823 |
| Validation | 2026-08-01–2026-08-31 | 122,852 |
| Test | 2026-09-01–2026-09-27 | 105,992 |

The selected pitch type is the **actual observed historical type** during
training. At simulation time it must be supplied by Model 1's sampled type.
Current release speed, location, movement, launch angle, exit velocity and
resulting event metadata are not input predictors. Previous-pitch measurements
are permitted only from preceding events. Cross-game aggregates are frozen
before each date; same-game counters and lags use preceding events only.
Observed earlier validation/test dates advance history while the classifier
remains frozen. Full-season player summaries are not joined as past predictors.

## Validation feature-block comparison

| Cumulative block | Features | Trees | Log loss ↓ | Accuracy ↑ | Top-label ECE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| context | 13 | 200 | 1.528532 | 36.39% | 0.0015 |
| pitch | 14 | 200 | 1.512111 | 36.64% | 0.0012 |
| pitcher | 39 | 200 | 1.507740 | 36.88% | 0.0067 |
| batter | 60 | 199 | 1.498749 | 37.08% | 0.0061 |
| sequence | 78 | 200 | 1.497539 | 37.06% | 0.0071 |

![Validation feature blocks](pitch-result-2026/feature_blocks.png)

Context contains count/inning/outs/base/score/handedness inputs. The pitch block
adds the selected pitch type; pitcher history adds identity, repertoire,
workload, prior results and support. Batter history adds identity, historical
rates and supported tendency interactions. Sequence adds preceding pitch
context/measurements and recent form. These cumulative comparisons measure
block contributions in this order, not all combinations or causal effects.

The baseline is a strictly earlier-date result distribution conditional on
pitch type/count, with hierarchical shrinkage. It is intentionally a stronger
information baseline than the context-only ablation, which omits pitch type.
Each model uses the same examples/seed and at most 200
depth-5 trees, 64 numeric borders,
and 4 CPU threads. Selection minimizes validation log
loss and retains the simplest block within 0.001
of the best. No model is refit on August after selection.

## Final held-out evaluation

| Metric | Historical baseline | CatBoost |
| --- | ---: | ---: |
| Multiclass log loss ↓ | 1.526515 | 1.505494 |
| Top-class accuracy ↑ | 36.24% | 36.69% |
| Multiclass Brier ↓ | 0.747324 | 0.740415 |
| Top-label ECE ↓ | 0.0038 | 0.0037 |
| Mean classwise ECE ↓ | 0.0015 | 0.0030 |

September enters no training Pool, category statistics, early stopping, or
block selection. Only the selected frozen Model 2 is scored on it. September
was already examined for Model 1, so this is not an untouched end-to-end test
of the eventual two-model simulator. Training runtime was
16.92 minutes.

![Final-test calibration](pitch-result-2026/calibration.png)

Reliability uses 15 equal-width bins with sample counts retained in the
CSV files. ECE is an absolute probability gap: 0.01 means one percentage point
of average discrepancy. Top-label ECE compares confidence against accuracy;
classwise ECE compares each outcome's predicted probability against its observed
frequency. Brier sums squared errors over all classes (range 0–2). No post-hoc
calibrator was fitted. Rare outcomes and small high-probability bins require
separate inspection; aggregate calibration is not a matchup guarantee.

## Per-outcome performance

| Outcome | Actual support | Predicted top class | Precision | Recall | F1 | Conditional log loss | Classwise ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ball | 37,668 | 88,623 | 37.14% | 87.38% | 0.521 | 1.023 | 0.00288 |
| called_strike | 17,121 | 4,859 | 43.30% | 12.29% | 0.191 | 1.575 | 0.00676 |
| swinging_strike | 11,663 | 224 | 26.79% | 0.51% | 0.010 | 2.049 | 0.00333 |
| foul | 19,396 | 7,485 | 30.21% | 11.66% | 0.168 | 1.607 | 0.00470 |
| foul_bunt | 253 | 0 | — | 0.00% | — | 5.059 | 0.00019 |
| foul_tip | 1,124 | 0 | — | 0.00% | — | 4.380 | 0.00055 |
| in_play | 18,439 | 4,801 | 32.24% | 8.40% | 0.133 | 1.677 | 0.00508 |
| hit_by_pitch | 328 | 0 | — | 0.00% | — | 5.693 | 0.00029 |

Conditional log loss averages only rows whose actual outcome is that class.
Undefined precision/recall/F1 values are shown as a dash. All rare observations
remain visible; lack of top-class predictions is not the same as zero assigned
probability. The following confusion matrix contains aggregate counts only.

| Actual / predicted | ball | called_strike | swinging_strike | foul | foul_bunt | foul_tip | in_play | hit_by_pitch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ball | 32,914 | 1,595 | 74 | 1,905 | 0 | 0 | 1,180 | 0 |
| called_strike | 14,089 | 2,104 | 16 | 527 | 0 | 0 | 385 | 0 |
| swinging_strike | 10,200 | 169 | 60 | 835 | 0 | 0 | 399 | 0 |
| foul | 15,438 | 457 | 39 | 2,261 | 0 | 0 | 1,201 | 0 |
| foul_bunt | 221 | 18 | 0 | 8 | 0 | 0 | 6 | 0 |
| foul_tip | 885 | 21 | 4 | 155 | 0 | 0 | 59 | 0 |
| in_play | 14,611 | 478 | 31 | 1,771 | 0 | 0 | 1,548 | 0 |
| hit_by_pitch | 265 | 17 | 0 | 23 | 0 | 0 | 23 | 0 |

## Selected feature importance

| Feature | CatBoost importance |
| --- | ---: |
| `strikes` | 17.311 |
| `outs` | 7.940 |
| `batter_id` | 7.275 |
| `selected_pitch_type` | 4.372 |
| `previous_pitch_result` | 3.591 |
| `balls` | 3.033 |
| `on_base_1` | 2.799 |
| `on_base_2` | 2.649 |
| `pa_pitch_number` | 2.564 |
| `matchup_contact_product` | 2.338 |
| `batter_hand` | 2.332 |
| `pitcher_score_lead` | 2.102 |
| `pitcher_hand` | 1.964 |
| `pitcher_id` | 1.955 |
| `batter_result_prob_called_strike` | 1.788 |

Importances describe this fitted model. Correlated predictors may share
importance; the values do not establish causal effects.

## Integration and private artifacts

The typed integration harness samples pitch type, predicts/samples pitch result,
and applies separately tested count/state transitions with a seeded generator.
Walk, strikeout, HBP and in-play are PA terminal states. Batted-ball hit/out,
runner advancement and uncaught-third-strike batter/runner resolution are
separate responsibilities. Automatic events are explicit state transitions,
not ordinary physical pitches sampled from this result classifier.

Real-model prediction accepts already prepared feature rows. Maintaining a
compatible historical feature snapshot and generating realistic simulated
velocity/location/movement remain dependencies for a complete closed loop.
Missing physical measurements cause explicit readiness errors rather than
fabricated inputs. Independent Monte Carlo replicates keep separate simulated
histories and never update observed historical player statistics.

Weights, manifests and full prediction/example tables remain in private ignored
`data/models/` directories. This report and its assets contain safe aggregate
statistics only. Model weights are not committed, uploaded, released or copied
into version-controlled directories. Sprint 1 is not retrained or overwritten.

- [Complete aggregate metrics](pitch-result-2026/results.json)
- [Label mapping, balance and exclusions](pitch-result-2026/label_audit.json)
- [Safe feature/configuration summary](pitch-result-2026/model_summary.json)
- [All classwise reliability bins](pitch-result-2026/test_model_classwise_calibration.csv)
- [Top-label reliability bins](pitch-result-2026/test_model_top_label_calibration.csv)
- [Standalone vector calibration figure](pitch-result-2026/calibration.svg)
- [Training and local evaluation instructions](../docs/pitch-result-model.md)
