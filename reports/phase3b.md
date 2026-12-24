# Phase 3B preparation

The 2025 archive contains 712,528 Statcast records and matches all 2,430
completed game IDs. Of 183,362 appearance groups, 436 end without a
recognized PA outcome and 14 contain multiple batters. All observed PAs
have contiguous pitch numbers starting at one. In 25 games PA numbers have
gaps. Numbering and game coverage alone cannot detect a missing final pitch.
There are 2,444 automatic events and 2,619 missing pitch types.

Official season totals cover 765 players. Comparing recognized final
events to official batting totals, six hitters differ in PA and six in
strikeouts, despite matching league sums. AB and OBP denominator each
differ for eight hitters and are two higher in the logs league-wide.
HR, walk, ISO numerator and OBP numerator match player by player.
Official totals supply these PA inputs. Pitch-level counts supply measured
zone and swing splits. Savant lists 673 discipline rows but supplies no
in-zone swing rates in this export. The verified speed table has 617 players.
See the [source audit](phase3b-source-audit.json) for field coverage.

| 2026 eligible targets | Rows | Pitcher observed in 2025 logs | Hitter with 2025 official PA |
| --- | ---: | ---: | ---: |
| All | 714,061 | 609,164 | 639,885 |
| March–April | 139,319 | 129,140 | 133,202 |
| Under 100 prior-date 2026 modeled pitches by pitcher | 100,238 | 74,764 | 93,934 |

One complete combined feature build took 115.8 seconds on the two-core
machine. Process high-water RSS through that build was 3,931,552 KiB
(3.75 GiB). Other tests were sharing the machine. The combined design's
keys and labels matched the 2026-only design row for row. A two-tree,
depth-three private fit using up to 64 examples per class per split
exercised the pipeline. Its loss does not estimate season performance.

Budget about nine hours per 400-tree fit from the interrupted Phase 3
timing, or about 18 hours for the first pair and 36 hours for all four
serially, excluding evaluation. The earlier failed fit yielded no reusable
weights. No season-fit performance measurements are available for Phase 3B.
See the [experiment protocol](../docs/phase3b.md) for comparisons,
thresholds and recovery.

Private reload produced normalized probabilities for 64 prepared examples
across 15 pitch classes. Three observed queries (one per partition) matched
batch features and predicted probabilities through the simulation store.
Two September PA repetitions with seed 42 both reached a terminal event.
These counts check the interface only. The frozen result model and original
details generator supplied downstream outcomes. The 430 existing tests and
six new tests passed. Recovery tests exercised the private signature and
reload path. In a separate synthetic forced-interruption check CatBoost
resumed at iteration 23 and finished 300 iterations.
