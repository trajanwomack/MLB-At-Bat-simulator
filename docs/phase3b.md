# Phase 3B | Model 1 prior-season context

The experiment tests four complete profiles. All use the same 235 columns,
2026 eligible targets, split dates, labels, lineup estimator, 2025 speed
snapshot, Model 2 and training-only pitch-details generator. Reference
means the complete 2026 history profile. The frozen 74-column model is
a separate common benchmark.

The pitcher switch adds mapped 2025 physical-pitch counts to the league,
pitcher and batter-side repertoire distributions before smoothing. Each
2026 day adds its counts after the date ends. Equal count weights mean a
large older sample can dominate for some time. The recent window starts
with up to the final 50 physical pitches, including unknown types, and
rolls forward within the current game. Multi-game ambiguity resets it.
Days since appearance and game-local features retain their original semantics.

The hitter switch seeds PA sufficient statistics from MLB official regular-season
totals by player ID. ISO uses total bases minus hits over AB. OBP uses hits,
walks and HBP over AB, walks, HBP and sacrifice flies. Use logs exclusively
for swing, contact and zone supports and the existing per-code, pitcher-hand
splits. The Savant leaderboard is a coverage audit. Its rounded rates are never
converted into fabricated counts or added to the logs. The exposure adjustment
uses prior dates within each season when estimating the repertoire seen at
a historical opportunity. Seeds require a 2026 query. No 2025 target is fitted.
Both batch and serving use the same source fingerprints and sufficients.
Zero support means no observations. Earlier league smoothing and missingness
follow the Phase 3 contract. Off-season decay and opponent-conditioned pitcher
histories are separate experiments.

## Runbook

Use the repository virtual environment. Run the source audit and bounded
two-tree smoke with the scripts below. The latter builds the combined design
on the real rows and fits up to 64 rows per class per split. Use a fresh
private directory for every fit.

```bash
.venv/bin/python scripts/audit_prior_season.py
.venv/bin/python scripts/check_prior_season.py data/models/phase3b_smoke_new
```

After explicit authorization, fit one fresh private directory per mode with
`python -m mlb_at_bat.profile_experiment <directory> --history <mode>`
and score with `python -m mlb_at_bat.profile_score <directory>`.
The modes are off, pitcher, hitter and both. Start with off and both,
then pitcher and hitter to attribute any gain or cancellation. Score all
four and run `python -m mlb_at_bat.prior_comparison <off> <pitcher> <hitter> <both>`.
Keep paired per-pitch scores private. Recovery uses the Phase 3
`--resume-from` option and requires an identical experiment signature.

Use March–July for training, reused August for development and repeatedly
examined September for diagnostics. Reserve fresh later data for confirmation.
Before viewing season losses, retain the [Phase 3 decision rule](phase3.md):
August gain at least .001 nats/pitch, paired whole-game 95% lower endpoint
above zero, calibration increases at most .002, history-band loss deterioration
at most .005, median batch latency at most twice frozen. Compare both vs off,
each single vs off, and both vs each single. The interaction contrast is
both minus the two singles plus off in frozen-minus-model gain. Report the
four cells against frozen, calibration, Brier, speed and support groups.
Use existing 2,000 game resamples with seed 42. March–April coverage is
descriptive because these pitches belong to training.

For the first-pair comparison, score off and both and run
`python scripts/report_prior_pair.py <off> <both>`. The reporter verifies
identical pitch keys, labels and unseeded support counts. It uses fewer
than 100 prior 2026 observations as the sparse cutoff, with modeled
pitches for pitcher support and eligible pitches faced for hitter support.
An interval is reported for bands with at least 100 targets and five
games. The August screen compares combined to reference for log loss,
calibration and supported history bands, and checks latency against
frozen Model 1. Treat the output as aggregate. Keep the intermediate
paired Parquet files under the private run directories.
