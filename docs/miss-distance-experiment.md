# Preceding measured miss-distance experiment

This Sprint 2.1 research path is separate from frozen production models and the
core simulation loop. It tests whether **unsigned measured distance on the
preceding ordinary whiff** adds predictive information. It does not infer
early/on-time/late timing or signed over/under/horizontal miss alignment.

The actual source has `miss_distance`, measured in inches. The official
[Savant swing-timing/miss-distance page](https://baseballsavant.mlb.com/leaderboard/bat-tracking/swing-timing-miss-distance)
defines closest approach between the ball and the barrel half of the bat and
excludes bunts. The source also contains a few distances on foul tips and a
missed bunt; those are not silently mixed into the ordinary-whiff experiment.
Attack angles, swing-path tilt and intercept coordinates describe geometry;
they are not measured signed bat-to-ball miss alignment. Pitch-level early/
late timing is unavailable, so timing hypotheses A and C remain untested.

## Design

- Lag exactly one recorded event within the PA, preserving automatic events.
- Require an ordinary prior `swinging_strike` or
  `swinging_strike_blocked`, finite positive measured distance, and unchanged
  pitcher/batter. All variants share precisely the same eligible target rows.
- Exclude suspended game 824912 from both models' experimental histories and
  targets. This is an explicit experimental chronology refinement; frozen
  production models and their original historical reports are unchanged.
- Fit on March–July only. August is development evaluation, with no September
  outcomes loaded into the experimental frame or scored. No new final-test or
  causal claim is made.
- Rebuild each frozen model's selected feature definitions from preceding
  history, then compare `existing` → `miss_distance` →
  `distance_interactions`. Models are refitted under identical bounded settings
  within this experiment; frozen deployed weights are never modified.
- Interactions use preceding type, speed/location and known current count.
  Distance bins have fixed inch boundaries, never held-out-derived quantiles.
  There is no alignment ablation without actual alignment measurements.
- Keep each existing target taxonomy fixed and verify every class has training
  support. A missing class causes a clear error rather than silently dropping
  held-out observations or pooling rule-significant outcomes.

Metrics include log loss, accuracy, multiclass Brier, top-label and mean
classwise calibration error, class support, and paired differences against the
existing-feature refit. The 95% intervals resample whole August games with 500
seeded bootstrap draws. They describe development-sample uncertainty, not a
fresh generalization test; multiple feature variants are examined.

## Operation and privacy

After the source/units audit and resource approval, from the secure workspace:

```bash
python -u -m mlb_at_bat.miss_experiment --input data/processed/game_logs_2026/pitch_events.parquet --output data/models/sprint21_miss_experiment_v1 --report-output reports/miss-distance-experiment.json --iterations 100 --threads 2
```

The command requires a new private experiment directory. It runs a small
train/August resource benchmark first and stops if the rough six-fit estimate
exceeds 30 minutes. All feature caches, labels/keys, validation probability
rows, reliability files and trained `.cbm` binaries remain in ignored
`data/models/`. Only the aggregate JSON report can be exported for review.

Experimental improvements on the tracked prior-whiff cohort cannot be assumed
to apply to all pitches or to simulated sequences. Integrating miss distance
would require a coherent measured-distance generator and a separately versioned
model/schema with additional validation. The existing simulation models do not
consume this experimental measurement.
