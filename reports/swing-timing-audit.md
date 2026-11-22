# Sprint 2.1 swing-tracking availability audit

The actual season source contains **716,792 pitch/event records** and
**130 columns**. It provides a measured scalar miss distance,
but no verified pitch-level early/late timing error or signed ball-to-bat miss
alignment. Timing hypotheses are therefore untested, not disproven. No frozen
model was changed and no new event-level data was acquired by this audit.

Input SHA-256: `a6930a710cfddc373db25394bb76bd3cc923f6267d2dbfd111efd38ac535d5df`.

## Available pitch-level measurements

| Field | Units | Finite observations | All-event coverage |
| --- | --- | ---: | ---: |
| `miss_distance` | inches | 76,583 | 10.68% |
| `bat_speed` | mph | 331,815 | 46.29% |
| `swing_length` | feet | 331,815 | 46.29% |
| `attack_angle` | degrees | 331,815 | 46.29% |
| `attack_direction` | degrees | 331,815 | 46.29% |
| `swing_path_tilt` | degrees | 331,809 | 46.29% |
| `intercept_ball_minus_batter_pos_x_inches` | inches | 331,363 | 46.23% |
| `intercept_ball_minus_batter_pos_y_inches` | inches | 331,363 | 46.23% |

Coverage uses all source events as its denominator, including takes and
nonphysical automatic events. It is not a missingness rate conditional on
swinging. The [JSON audit](swing-timing-audit.json) separates takes, bunts,
automatic events, ordinary whiffs, other non-bunt swings and each description.

Official Savant documentation defines miss distance in **inches**, as closest
separation between the ball and barrel half of the bat; bunt attempts are
excluded by that definition. The source has **76,583** observed distances:
72,713 ordinary swinging strikes, 3,852 blocked swinging strikes, 17 foul tips
and one missed bunt. The primary scalar-distance research population is thus
**76,565 measured ordinary whiffs**, with finite positive values. The 18 unusual
foul-tip/bunt observations are audited separately rather than silently assumed
to have comparable semantics. There are no finite nonpositive miss distances.

The raw source has **48,730 recorded successor events in the same PA** after a
measured ordinary whiff. This is a coverage count, not the final eligible/shared
model experiment cohort. A previous-event lag must not cross a PA boundary or
skip intervening recorded events.

| Period | All source events | Ordinary whiffs | Whiffs with positive finite distance |
| --- | ---: | ---: | ---: |
| train | 487,063 | 52,918 | 52,152 |
| validation | 123,373 | 13,093 | 12,899 |
| reused_september | 106,356 | 11,634 | 11,514 |

Missing distance on contact or a take is not an observed zero and cannot be
converted into perfect alignment or on-time timing. Bat speed, swing length,
attack angle/direction and swing-path tilt describe bat motion. The intercept
X/Y fields measure position relative to the batter's center of mass, not
horizontal/vertical ball-to-bat alignment. In particular, distance divided by
pitch velocity does not reconstruct timing error.

## Timing availability and hypotheses

The official Swing Timing + Miss Distance leaderboard defines on-time as within
±7 ms, centered as within ±4 inches horizontally and lined-up as within ±2
inches vertically. Those event-level quantities are absent from the current
pitch source. Their existence as aggregate leaderboard percentages does not
supply a joinable prior-pitch measurement.

All **nine supplied hitter CSVs** were inspected. Each is a 630-row player-season
aggregate without `game_pk`/`at_bat_number`/`pitch_number` keys. The newly inspected
official timing leaderboard is also aggregate (player/season/optional splits).
Neither source can be joined as the preceding pitch's timing observation;
using full-season summaries on earlier pitches additionally risks future-data
leakage.

| Hypothesis | Status |
| --- | --- |
| A: badly mistimed swing changes next-pitch repetition | Not testable: no verified pitch-level timing field |
| B: miss distance/alignment improves next-result forecasts | Scalar distance component is testable; signed alignment is unavailable |
| C: timing improves forecasts beyond existing sequence controls | Not testable: no verified pitch-level timing field |

The separate miss-distance experiment should compare existing controls, lagged
scalar distance and declared interactions for **each model independently on the
same eligible sample**. March–July can fit experimental models and August can
provide development comparisons. September has already been examined and is
not a fresh combined-model test. The timing and signed-alignment ablations
cannot be represented as completed experiments. No result of this availability
audit establishes predictive improvement or a causal swing-timing effect.

The frozen models and core simulation loop remain independent of this tracking
research. Simulated use of an eventual tracking model requires a coherent
tracking generator, not observations from future recorded events. Experimental
weights, prepared rows and full predictions belong only in private ignored
storage.

## Official reference evidence and acquisition boundary

- [https://baseballsavant.mlb.com/csv-docs](https://baseballsavant.mlb.com/csv-docs) — retrieved `2026-11-21T23:14:52.464216+00:00`, 112,703 bytes, SHA-256 `da2c0bea06a96fc5c75b9a0cf6f9d8aa4ddbb3f992650bc3667b702f586c5b6e`.
- [https://baseballsavant.mlb.com/leaderboard/bat-tracking](https://baseballsavant.mlb.com/leaderboard/bat-tracking) — retrieved `2026-11-21T23:15:30.153564+00:00`, 491,673 bytes, SHA-256 `9d0bb0416eaf35eb665ae97b031183a685a18d9ea28325bac07ba56b3d4747be`.
- [https://baseballsavant.mlb.com/leaderboard/bat-tracking/swing-timing-miss-distance?type=batter&season[]=2026&split[]=api_pitch_type_group09](https://baseballsavant.mlb.com/leaderboard/bat-tracking/swing-timing-miss-distance?type=batter&season[]=2026&split[]=api_pitch_type_group09) — retrieved `2026-11-21T23:15:53.305236+00:00`, 1,791,833 bytes, SHA-256 `adce4f7fb41d47acd708cbb54dcd54718d47991e321bce6fe157e98221c3bfe1`.

Only bounded official reference pages were retrieved. No player-level
leaderboard response or raw HTML is versioned. An event-level timing export
must first be established with official definitions, units, date provenance and
unique pitch keys; the availability of such a public export is unverified.
Inspect the supported Statcast Search CSV fields and official documentation
before further acquisition. Aggregate early/on-time/late percentages cannot be
used as a substitute.

[Field definitions and reusable audit API](../docs/swing-timing-research.md) ·
[Complete aggregate coverage and provenance](swing-timing-audit.json)
