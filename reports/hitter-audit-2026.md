# 2026 frozen replay and hitter-aware statistical comparison

Both frozen CatBoost models reproduced their published log losses. The
hitter-aware statistical comparator had higher log loss in both months for
both models. This comparison does not isolate the contribution of a particular
feature to CatBoost. The six single-block experiments have no season fitting
results in this report.

August was reused for development and September was repeatedly examined.
Neither supports a fresh confirmation claim. The [protocol](../docs/hitter-experiments.md)
specifies the earlier-date comparator, chronological splits and independent
experiments. An exploratory raw hitter-frequency comparator gave too much
weight to the opponent mix. The figures below use the revised context-adjusted
comparator, developed after inspecting that replay.

## Pitch selection

The model used 485,199 March–July training targets. Both predictors
are compared on the same eligible pitches in each month. Lower is better
except for accuracy. ECE is expected calibration error over 15 bins.

| Period | Predictor | Pitches | Log loss | Brier | Accuracy | Top ECE | Macro ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| August | Frozen | 122,862 | 1.275773 | 0.660009 | 44.71% | 0.00686 | 0.00244 |
| August | Statistical | 122,862 | 1.421589 | 0.710764 | 39.68% | 0.00630 | 0.00231 |
| September | Frozen | 106,000 | 1.274427 | 0.661346 | 44.75% | 0.00752 | 0.00240 |
| September | Statistical | 106,000 | 1.410029 | 0.710676 | 39.70% | 0.00876 | 0.00272 |

| Period | Games | Log loss gain | Paired 95% interval |
| --- | ---: | ---: | ---: |
| August | 417 | -0.145816 | [-0.152183, -0.139214] |
| September | 360 | -0.135603 | [-0.141542, -0.130152] |

| Period | Prior targets | Pitches | Hitters | Gain |
| --- | --- | ---: | ---: | ---: |
| August | 0–99 | 3,310 | 56 | -0.169321 |
| August | 100–499 | 12,352 | 116 | -0.164338 |
| August | 500+ | 107,200 | 369 | -0.142956 |
| September | 0–99 | 2,361 | 41 | -0.189723 |
| September | 100–499 | 10,838 | 102 | -0.161214 |
| September | 500+ | 92,801 | 382 | -0.131235 |

## Pitch result

The model used 484,823 March–July training targets. Both predictors
are compared on the same eligible pitches in each month. Lower is better
except for accuracy. ECE is expected calibration error over 15 bins.

| Period | Predictor | Pitches | Log loss | Brier | Accuracy | Top ECE | Macro ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| August | Frozen | 122,852 | 1.497539 | 0.737697 | 37.06% | 0.00705 | 0.00350 |
| August | Statistical | 122,852 | 1.507626 | 0.741366 | 36.72% | 0.00159 | 0.00183 |
| September | Frozen | 105,992 | 1.505494 | 0.740415 | 36.69% | 0.00365 | 0.00297 |
| September | Statistical | 105,992 | 1.515706 | 0.743879 | 36.44% | 0.00290 | 0.00183 |

| Period | Games | Log loss gain | Paired 95% interval |
| --- | ---: | ---: | ---: |
| August | 417 | -0.010087 | [-0.011298, -0.008899] |
| September | 360 | -0.010212 | [-0.011352, -0.009055] |

| Period | Prior targets | Pitches | Hitters | Gain |
| --- | --- | ---: | ---: | ---: |
| August | 0–99 | 3,310 | 56 | -0.012885 |
| August | 100–499 | 12,352 | 116 | -0.010643 |
| August | 500+ | 107,190 | 369 | -0.009936 |
| September | 0–99 | 2,361 | 41 | -0.017377 |
| September | 100–499 | 10,890 | 102 | -0.010405 |
| September | 500+ | 92,741 | 382 | -0.010007 |

Gain is frozen minus statistical log loss. Negative values favor the frozen
model. Intervals use 2,000 paired game resamples, seed 42. The same hitter
may enter multiple history bands as support grows.

## Matched simulation control

The quality filters identified 12,153 first-known-meeting PAs among 27,134
eligible September PAs. A small wiring check sampled five contexts on the
last eligible date (seed 42) and ran the identical frozen pair on both sides
with three repetitions each. Both sides completed 15 of 15 attempts with
one walk, seven strikeouts and seven balls in play. The paired Brier gain
was zero. This checks seeded pairing only. A comparison with a fitted
challenger is still pending.
