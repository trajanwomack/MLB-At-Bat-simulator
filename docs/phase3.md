# Model 1 complete profile protocol

Decision rule recorded before fitting. These are provisional engineering tolerances I chose.
On reused August development data, require a mean frozen-minus-candidate log loss
of at least 0.001 nats per pitch (the existing simplicity margin), a positive
lower endpoint of the 95% paired game bootstrap, increases of at most 0.002
in top and macro classwise ECE, and at most 0.005 loss deterioration in each
supported prior-history band. Limit prepared batch latency to twice baseline.
Review subgroup harms and simulation failures before advancing. September
serves as a repeatedly examined diagnostic. Require fresh later data for
confirmation. Among qualifying subsets within 0.001 of the best August score,
prefer fewer groups, then lower inference cost. Multiple searches make these
intervals exploratory. This phase authorizes one full fit only.

## Feature contract

Use the private Model 1 source and frozen 74-column sequence block from
`76fa07b`. The new profile contract has version 1. It accepts any nonempty
subset in canonical group order. The existing individual experiments keep
their original definitions. Profile inputs are statistics and support counts.
Letter grades are a display concern.

| Group | Added columns |
| --- | --- |
| identity | `batter_id` (categorical) |
| power | `h_hr`, `h_iso`, `h_pa`, `h_ab` |
| discipline | `h_swing`, `h_chase`, `h_zone_swing`, `h_pitches`, `h_zone_known`, `h_inside`, `h_outside` |
| contact | `h_contact`, `h_zone_contact`, `h_outside_contact`, `h_swings`, `h_inside_swings`, `h_outside_swings` |
| outcomes | `h_walk`, `h_k`, `h_obp`, `h_pa`, `h_obp_den` |
| tendencies | `h_hand_pitches` and every combination of the suffixes and codes below |
| lineup | `h_lineup_slot` |
| speed | `h_sprint_speed`, `h_competitive_runs` |

For tendencies, use `h_{stat}_{code}` for each stat in
`pitches swings zone_known outside swing contact chase excess_mix exposure_whiff`
and each code in `CH CU EP FA FC FF FO FS KC KN OTHER SI SL ST SV`. All
classes are exposed before selection. The full schema includes 235 columns
after sharing `h_pa` between outcomes and power. The swing supports of
contact can reveal swing rates in conjunction with discipline denominators.
Pitch splits recapture some marginal behavior. OBP includes hits and walks,
and strikeouts reflect decisions and contact. Removing a block measures its
incremental contribution given these overlaps.

Follow [the historical definitions](hitter-experiments.md) for the PA audit,
earlier-date smoothing, repertoire adjustment, speed and lineup. In-zone
means Savant zones 1–9 and outside means 11–14. In-zone swing uses known
inside pitches. Contact uses swings, with fouls counted as contact. Earlier
league rates supply 20 equivalent observations. Missing zone measurements
are excluded from zone splits. No available league denominator yields a missing
rate. Historical rates advance after each official date. Earlier events in
the same game inform the frozen sequence and current lineup slot. Unknown
slots and speeds stay missing. Speed uses the verified 2025 snapshot and
cannot capture in-season changes. These groups omit count-specific hitter
rates and exit-velocity or launch-angle quality measures.

## Execution and evaluation

The fit command below starts one full season fit. For another authorized
subset use a new private output and append e.g. `--groups power contact`.
The score command rebuilds features and loads saved weights independently.

```bash
python -m mlb_at_bat.profile_experiment data/models/phase3_complete
python -m mlb_at_bat.profile_score data/models/phase3_complete
```

Use the same eligibility, frozen taxonomy, March–July fit, reused August
early stopping and fixed CatBoost protocol as the original selection model
with two threads. Report 2,000 paired game resamples with seed 42.
The latency check uses the median of three two-thread prepared batch calls.
Descriptive groups require 100 targets across at least five games and
five hitters. High ISO means at least .200 with 100 PA, high contact at
least .85 with 100 swings, low chase at most .20 with 100 outside pitches
and fast means at least 29 ft/s after shrinkage. These are exploratory
cutoffs using earlier information for each target. Membership may change.

## Next comparison

Retrain each leave-one-group-out subset on the same rows. Compare full
minus reduced per-pitch losses using whole-game resampling. Test joint
removals for overlapping groups and measure pair interactions by comparing
the gain of a pair to the sum of its single-group gains. A staged design
contains eight singles, 28 pairs, eight removals and the full model. It can
miss higher-order combinations. For an exhaustive search, compare each
group across all 128 matched subset pairs including the empty frozen reference.
Reserve fresh data for confirmation after freezing finalists.

For finalists, freeze 1,000 eligible September first-known meetings using
seed 20261201 and the same game/PA keys. Compare observed-pitch log losses
on matched prefixes. Report predicted class-share changes at fixed contexts
separately from gains against observed labels. For PA simulation run
`python -m mlb_at_bat.hitter_experiment match data/models/phase3_complete/profile data/models/phase3_matched`
with the intended finalist path. Use the same Model 2, training-only donor
generator, keyed seeds and ten independent repetitions per context.
Observed profiles stay fixed. Include setup errors, proposal failures and
caps in attempted totals and score noncompletion as a fifth PA outcome.

## Recovery after interruption

Future profile runs request CatBoost snapshots every 300 seconds under
the private run's `checkpoints/` directory. Keep the entire directory
private. For an authorized recovery, use a fresh output directory and
append `--resume-from data/models/<interrupted-run>` with the same groups,
code and inputs. The runner checks the saved signature and copies the
snapshot into the new run. CatBoost checks the training pools. Inspect
the log for recovery errors or fallback to iteration zero. Timing fields
cover the current invocation only. The first attempt predated this option
and has no snapshot. See the [partial benchmark](../reports/phase3.md).
