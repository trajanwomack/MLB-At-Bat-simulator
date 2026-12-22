# Phase 3 complete hitter profile | interrupted benchmark

One full-profile Model 1 training attempt on commit `4d71bbc` ended with
SIGKILL. The cause is unknown. The cgroup reported zero OOM kills.
No saved weights or restart snapshot survived. No further season fits
were started. Model 2, the pitch-details generator and both baselines
remain unchanged. The [predeclared rule](../docs/phase3.md) cannot yet
be evaluated.

## Measurements

Two CPU cores, two training threads, 8 GiB memory. The 235-column
design took 40.44 seconds for frozen features and 90.82 seconds for
the hitter profile. Total preparation before entering the fit helper
took 139.53 seconds including setup. Sampled process RSS reached at
least 3.73 GiB. The true peak and final model size are unknown.

The last logged iteration completed 201 of 400 trees in 4 h 30 min 7 s.
August validation loss was still declining at 1.298622. The process
ended around five hours after launch. The interim loss cannot establish
whether any group improves prediction.

[Frozen replay](hitter-audit-2026.md) and [speed coverage](hitter-context-2026.md)
give the following reference values for the fixed target population.

| Period | Pitches | Speed known | Frozen loss | Brier | Top / macro ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| March–July training | 485,199 | 90.68% | — | — | — |
| August reused development | 122,862 | 84.93% | 1.275773 | 0.660009 | .00686 / .00244 |
| September repeated diagnostic | 106,000 | 82.27% | 1.274427 | 0.661346 | .00752 / .00240 |

Final candidate losses, paired intervals, calibration, Brier, subgroup
comparisons, latency and season-model simulation checks are unavailable.
No matched simulations were attempted. No model qualifies for promotion
on this evidence.

## Serial compute budget

Extrapolating the observed average per tree to 400 trees plus preparation
gives about nine hours per fit. Each alternative below includes one
replacement full fit. The interrupted attempt is already spent.

| Search | Additional fits after a successful full fit | Hours for additional fits | Total hours from here |
| --- | ---: | ---: | ---: |
| Complete profile only | 0 | 0 | 9 |
| Remove each group once | 8 | 72 | 81 |
| Singles, pairs and removals | 44 | 396 | 405 |
| Every nonempty subset | 254 | 2,286 | 2,295 |

These planning estimates exclude scoring, simulations and interruptions.
Smaller feature sets, early stopping and CPU availability may change
runtime substantially. Recover a full reference first, then use removals
to prioritize joint tests of overlapping groups. A removal alone can
miss redundant signals or effects that arise only in smaller subsets.
