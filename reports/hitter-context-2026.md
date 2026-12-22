# 2026 hitter feature readiness

The two frozen models remain in use. All new feature sets were constructed on
the full local 2026 source without fitting season challengers. Predictive gain
remains unmeasured. The source contains 716,792 pitch-event records across
2,429 games and 662 hitters.

## Batting order

A pre-pitch reconstruction assigned a batting slot to **715,871 records
(99.87%)**. The other 921 retain missing values. Each team advances through
nine slots on completed turns. A mid-turn replacement inherits the slot.
A truncated turn does not advance the order. A gap in PA numbers makes both
cycles uncertain. An earlier known participant can reestablish their own
team's position. The algorithm never fills earlier gaps from later records.

We checked against public MLB Stats API box scores in 156 distinct games.
The sample combined 100 randomly selected games (seed 42), all 38 games with
PA-number gaps, and games containing 23 mid-PA hitter changes. These sets
overlap. Official batting-order codes were used for validation only.

| Check | Count |
| --- | ---: |
| Sample plate appearances | 11,909 |
| Sample pitch-event records | 46,393 |
| Missing official slot | 0 |
| Unavailable reconstructed slot | 907 |
| Paired records | 45,486 |
| Paired records involving substitutes | 2,284 |
| Slot disagreements among paired records | 0 |

This is a sampled check. Repeated pitches share a slot, so the record count
overstates the number of independent comparisons. A hypothetical matchup
needs an explicit slot or the unavailable option.

## Running speed

The [2025 Statcast sprint-speed leaderboard](https://baseballsavant.mlb.com/leaderboard/sprint_speed?year=2025)
contains 617 player measurements. Of the 662 hitters observed in 2026, 509
(76.89%) had a prior-season measurement. These players account for 634,032
records (88.45%). The remaining 153 hitters have missing speed and zero
observed prior runs in the feature table. A missing value makes no claim
about a player's athletic ability.

| Model 1 period | Targets with prior speed | Total targets | Coverage |
| --- | ---: | ---: | ---: |
| March–July training | 439,961 | 485,199 | 90.68% |
| August reused development | 104,346 | 122,862 | 84.93% |
| September repeated diagnostic | 87,203 | 106,000 | 82.27% |

Coverage falls as the season progresses. For a future screen, compare
performance separately for hitters with and without speed observations.
A prior-season snapshot cannot capture changes in 2026 running ability.
Competitive run counts may also reflect playing time.

## Feature checks

Each row below represents a separate addition to the frozen baseline.
Both target counts were preserved across all four additions. Only the
combined legacy offense experiment includes OBP.

| New arm | Selection features | Result features |
| --- | ---: | ---: |
| Power | 78 | 82 |
| Discipline and contact | 84 | 88 |
| Batting order | 75 | 79 |
| Prior-season speed | 76 | 80 |

| Model | Eligible targets | Slot available | Speed available |
| --- | ---: | ---: | ---: |
| Selection | 714,061 | 713,140 | 631,510 |
| Result | 713,667 | 712,746 | 631,137 |

See the [experiment protocol](../docs/hitter-experiments.md) for feature
definitions and the commands to reproduce the coverage and lineup audit.
