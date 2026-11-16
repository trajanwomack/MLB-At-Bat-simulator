# 2026 CatBoost pitch-selection evaluation

The validation-selected **sequence** cumulative block was evaluated on
**106,000 final-test pitches**. Its test log loss is
**1.274427**, compared with
**1.420978** for the earlier-date historical repertoire
(10.31% relative reduction). Accuracy is **44.75%**.

## Data and time split

| Partition | Inclusive dates | Pitch targets |
| --- | --- | ---: |
| Train | 2026-03-25–2026-07-31 | 485,199 |
| Validation | 2026-08-01–2026-08-31 | 122,862 |
| Test | 2026-09-01–2026-09-27 | 106,000 |

The unchanged pitch-event input SHA-256 is
`a6930a710cfddc373db25394bb76bd3cc923f6267d2dbfd111efd38ac535d5df`. Automatic events, pitchouts/unknown types, and
one inconsistent-count target are excluded; context from prior events remains.
Incomplete PA outcomes do not remove otherwise eligible pitch targets.
The training-only taxonomy has 15 classes. Pooled
training codes and their counts are `CS` (99); the minimum class support is
100. Future unseen valid types map to `OTHER`.

## Feature-block experiment: August only

| Cumulative block | Features | Trees | Log loss ↓ | Accuracy ↑ | Top-label ECE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| core | 14 | 400 | 1.388355 | 42.17% | 0.0134 |
| pitcher | 49 | 400 | 1.319507 | 43.09% | 0.0083 |
| sequence | 74 | 400 | 1.275773 | 44.71% | 0.0069 |
| batter | 186 | 400 | 1.275767 | 44.88% | 0.0054 |
| Historical repertoire | — | — | 1.434468 | 39.29% | 0.0040 |

Selection uses validation log loss and picks the simplest block within
0.001 of the best. Four cumulative blocks
use the same split, seed and training settings. Each permits at most
400 trees with validation early stopping.
The selected model is retained without an August refit. September never enters
training, early stopping, category statistics, or block selection.

The batter block changed validation log loss by only 0.00000623 relative to the sequence block. The selection rule retains 74 features. Batter history remains available for analysis and future pitch-result work.

## Final held-out test

| Metric | Historical repertoire | CatBoost |
| --- | ---: | ---: |
| Multiclass log loss ↓ | 1.420978 | 1.274427 |
| Accuracy ↑ | 39.33% | 44.75% |
| Top-label ECE ↓ | 0.0058 | 0.0075 |
| Macro classwise ECE ↓ | 0.0029 | 0.0024 |
| Multiclass Brier ↓ | 0.714562 | 0.661346 |

The baseline and classifier use identical rows and class order. The baseline is
the pitcher's strictly earlier-date usage, shrunk toward earlier-date league
usage; it does not use the full-season pitcher percentage exports.

![Final-test calibration](pitch-model-2026/calibration.png)

Calibration uses 15 equal-width probability bins with counts retained in the
CSV files. The figure shows top-label calibration and the three most common
test classes; all classes are in the CSV. ECE is an absolute probability gap,
not a percentage score. The Brier score sums squared errors over all classes
(range 0–2). No post-hoc calibrator was fitted. Rare classes and small high-
probability bins need separate inspection; aggregate ECE cannot guarantee
calibration for a particular pitcher/batter matchup.

Calibration results are mixed: mean classwise ECE improves, while top-label ECE
increases slightly. The log-loss improvement does not imply improvement in
every calibration measure.

For example, four-seam (FF) forecasts in the 60.0%–66.7% bin average 63.00% predicted versus 62.49% observed across 3,210 pitches.

| Pitch class | Test support | Classwise ECE |
| --- | ---: | ---: |
| CH | 11,777 | 0.00410 |
| CU | 7,129 | 0.00328 |
| EP | 42 | 0.00027 |
| FA | 63 | 0.00027 |
| FC | 8,863 | 0.00299 |
| FF | 33,206 | 0.00437 |
| FO | 58 | 0.00032 |
| FS | 3,342 | 0.00247 |
| KC | 1,438 | 0.00135 |
| KN | 17 | 0.00007 |
| OTHER | 12 | 0.00005 |
| SI | 17,526 | 0.00490 |
| SL | 13,381 | 0.00602 |
| ST | 8,668 | 0.00433 |
| SV | 478 | 0.00115 |

## Selected-model feature importance

| Feature | CatBoost importance |
| --- | ---: |
| `pitcher_id` | 15.173 |
| `pitcher_hand_prior_prob_CH` | 6.238 |
| `pitcher_recent50_prob_FC` | 4.566 |
| `pitcher_hand_prior_prob_SI` | 4.258 |
| `pitcher_recent50_prob_SL` | 4.008 |
| `pitcher_recent50_prob_CU` | 3.860 |
| `pitcher_recent50_prob_ST` | 3.569 |
| `count` | 3.500 |
| `pitcher_hand_prior_prob_ST` | 3.455 |
| `pitcher_recent50_prob_FF` | 3.341 |
| `pitcher_hand_prior_prob_SL` | 3.339 |
| `previous_pitch_type` | 3.021 |

Importances describe this fitted model and are not causal estimates. Correlated
features can share importance. Cumulative ablations measure contributions in
this order, rather than every possible combination.

## Reproducibility and limits

Historical aggregates are frozen before each official game date. The current game's counters
and PA lags use only preceding rows. History advances using observed earlier
validation/test dates while the trained classifier remains frozen. The result
is a forecast with observed game history, not a season forecast made once in
July. Same-day other games are excluded from recent histories when their order
cannot be established.

An independent schedule/live-feed check reconciles all 2,429 source games. It
also identifies one chronology limitation: game `824912` is officially June 16,
but 226 of its 310 pitches were played after a June 17 resumption (84 on June
16). Both dates lie inside training; no resumed game crosses the validation/test
boundaries. The input tables retain official dates, so histories/rest/workload
around this interruption approximate actual event time: resumed June 17 pitches
can enter June 17 prior-date histories prematurely. Timestamp reconciliation
is a later data refinement; see the [audit](pitch-model-2026/chronology-audit.json).

Automated tests cover current/future outcome perturbations, same-day game
isolation, rare-class mapping, probability metrics, schema validation and
saved-model inference roundtrip. The original game tables
remain unchanged. Runtime was 86.29 minutes on
4 CPU threads. See the manifest for versions,
code/input hashes and parameters.

Prediction currently accepts prepared pre-pitch feature rows. An online history
updater and unlabeled next-event query builder remain to be implemented.
Using previous pitch measurements in a closed-loop simulation will also require
the pitch-result/measurement model. The PA-outcome model is a later sprint.

- [Complete metrics](pitch-model-2026/results.json)
- [Model schema, parameters and source hashes](pitch-model-2026/model_manifest.json)
- [All pitch-class reliability bins](pitch-model-2026/test_model_classwise_calibration.csv)
- [Top-label reliability bins](pitch-model-2026/test_model_top_label_calibration.csv)
- [Integrity and saved-prediction parity checks](pitch-model-2026/verification.json)
- [Vector calibration figure](pitch-model-2026/calibration.svg)
- [Training, inference and feature definitions](../docs/pitch-model.md)
