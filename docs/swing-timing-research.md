# Swing timing and miss-distance research

Sprint 2.1 separates the core trained-model simulation loop from experimental
tracking features. Neither frozen model is changed by this audit. Tracking
availability or experimental improvements are not requirements for the core
loop, and observed future tracking is never injected into a simulated history.

## What the actual sources contain

The 130-column season pitch table has a genuine **`miss_distance`** field.
The official [Swing Timing + Miss Distance leaderboard](https://baseballsavant.mlb.com/leaderboard/bat-tracking/swing-timing-miss-distance?type=batter&season[]=2026&split[]=api_pitch_type_group09)
defines it in **inches**, measuring closest separation between the ball and
the barrel half of the bat. The metric definition excludes bunt attempts.

There are 76,583 nonmissing source observations: 72,713 ordinary swinging
strikes, 3,852 blocked swinging strikes, 17 foul tips and one missed bunt.
The primary research cohort therefore uses the **76,565 measured ordinary
whiffs**, with finite positive values, and audits the unusual records rather
than silently assigning them comparable semantics. These are source-measurement
counts, not the final shared model-eligible next-pitch experiment sample.

Missing `miss_distance` on takes or contact is not zero distance, perfect
alignment, an on-time swing, or an imputed observation. Swings with missing
tracking, takes, bunts, automatic events and measured ordinary whiffs remain
separate audit groups. The audit records counts by source description and
chronological period, including structural missingness.

Other present pitch-level fields describe bat geometry:

| Field | Units | Meaning and limitation |
| --- | --- | --- |
| `bat_speed` | mph | Sweet-spot speed; not early/late timing |
| `swing_length` | feet | Tracked bat-head travel; not temporal error |
| `attack_angle` | degrees | Vertical direction of sweet-spot movement; not signed vertical miss alignment |
| `attack_direction` | degrees | Horizontal direction of bat movement; not timing or ball-to-bat horizontal misalignment |
| `swing_path_tilt` | degrees | Swing-plane tilt; its 40-ms observation window is not a timing-error measurement |
| `intercept_ball_minus_batter_pos_x_inches` | inches | Intercept point relative to the batter's center of mass, horizontally; not bat-to-ball miss distance |
| `intercept_ball_minus_batter_pos_y_inches` | inches | Intercept point relative to the batter along the mound/plate axis; not early/late timing |

The [CSV documentation](https://baseballsavant.mlb.com/csv-docs) and
[bat-tracking reference](https://baseballsavant.mlb.com/leaderboard/bat-tracking)
provide the geometry definitions. The aggregate audit records official reference
URLs, retrieval timestamps, response byte counts and SHA-256 checksums. No
official HTML response or player-level leaderboard data is copied into Git.

## What is unavailable

The current pitch source has **no verified early/on-time/late label, continuous
timing error, signed over/under alignment, or horizontal ball-to-bat alignment**.
Do not infer these from a swinging-strike label, scalar miss distance, bat speed,
attack direction, or the intercept coordinates. Dividing miss distance by pitch
speed is not a valid reconstruction of swing-timing error.

The official timing leaderboard does contain aggregate timing/alignment counts.
Its definitions include on-time within ±7 ms, horizontally centered within
±4 inches and vertically lined-up within ±2 inches. These are metric definitions,
not measured event-level columns in our source. The leaderboard's player,
season and pitch-type summaries have no unique game/PA/pitch join. Likewise,
the supplied hitter statcast/bat-tracking CSVs are player-season aggregates.
Joining their full-season values onto earlier 2026 pitches would also introduce
future information, not reconstruct the preceding swing's measurement.

To acquire timing later, first establish a documented official pitch-level
export with `game_pk`, `at_bat_number`, `pitch_number`, units, date provenance
and coverage. Inspect the supported Statcast Search CSV fields and official
documentation; a public event-level timing export has not been established
here. No bulk reacquisition is required or performed in this sprint.

## Hypothesis status and experimental boundaries

| Hypothesis | What can be established now |
| --- | --- |
| A: badly mistimed swings change pitch repetition | Untestable with the verified current fields; miss distance is not timing |
| B: miss distance/alignment adds next-result information | The scalar miss-distance component is testable; signed alignment remains unavailable |
| C: timing adds value beyond previous-pitch controls | Untestable until a genuine timing measurement is acquired |

The isolated miss-distance experiment uses exactly the previous recorded event
within the same PA. Both control and augmented fits must use the same eligible
rows after a measured ordinary whiff. No lag crosses an automatic intervening
event or PA boundary. Compare Model 1 and Model 2 separately, using March–July
for fitting and August for development. Previously inspected September is a
reused diagnostic benchmark, not an untouched combined-simulator test.

The model sequence is existing controls → lagged scalar miss distance →
predeclared interactions with existing pitch/count controls. Timing and signed
alignment stages remain unavailable; they must not be presented as completed
ablations. Report log loss, Brier, calibration and sample counts. Any improvement
is predictive evidence on that restricted cohort, not proof of a causal timing
effect or generalization to all swings.

Experimental models and all prepared rows/predictions remain private under
ignored `data/models/`. Frozen Sprint 1/Sprint 2 weights are not overwritten.
Simulated use of a future experimental model would require coherent generation
of its timing/miss inputs, not retrieval of observed future measurements.

## Reusable audit API

```python
from pathlib import Path
from mlb_at_bat.timing_audit import audit_swing_tracking, write_swing_tracking_audit

report = audit_swing_tracking(
    'data/processed/game_logs_2026/pitch_events.parquet',
    sorted(Path('datasets/2026/hitters').glob('*.csv')),
)
# Output must be new; only aggregate summaries are written.
write_swing_tracking_audit(
    'data/processed/game_logs_2026/pitch_events.parquet',
    'reports/my-new-tracking-audit.json',
)
```

The saved [coverage audit](../reports/swing-timing-audit.json) includes missing
fields and nonfinite values explicitly and preserves all input data. Candidate
field names in future files require semantic verification before being treated
as genuine timing or alignment measurements.
