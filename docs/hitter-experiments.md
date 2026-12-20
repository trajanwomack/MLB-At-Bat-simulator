# Hitter experiments for 2026

The production defaults remain the frozen 74-feature pitch-selection model and
78-feature pitch-result model. The [replay report](../reports/hitter-audit-2026.md)
covers the existing weights and a statistical comparator. No challenger has
been selected.

## Protocol

Each run uses one model's existing target builder, eligibility rules, taxonomy,
CatBoost settings and ordered feature list. The original source checksum must
match both private manifests. Each challenger starts from the same frozen
feature list. The following changes are independent.

| Arm | Model 1 selection | Model 2 result |
| --- | --- | --- |
| A · identity | Add categorical batter ID | Remove only categorical batter ID |
| B · offense | Add overall historical rates and supports | Add the same block while retaining the existing hitter features |
| C · tendencies | Add every candidate pitch class in parallel | Add the selected pitch class only, retaining the native type in existing features |

A positive gain in Model 2 arm A favors **removing** identity. Negate the gain
to describe the contribution of retaining identity. No group is combined
before separate evidence warrants it.

- Fit only March through July 2026. August was used previously and is reused for
  early stopping and development. No refit follows selection.
- September is a repeatedly examined diagnostic. Freeze the decision rules and
  finalists before acquiring genuinely unseen later data for confirmation.
  The runner rejects dates outside March through September 2026.
- Use the official date cutoff for each prediction. Observed held-out dates
  advance history only after the date ends. Earlier events in a game can still
  update workload, count and sequence. Model 2 excludes the resumed game from
  targets and history. Model 1 retains its original historical policy.
- No 2025 rows are used. A future previous-season initialization must seed
  profiles separately from any expansion of the supervised training set.
- Lineup and speed remain unavailable. No inference from batting order,
  substitution patterns or season totals is made. The experiment does not
  change pitch location generation or resolve balls in play into hits or outs.

## Historical inputs

The versioned contract in each private manifest specifies arm, model, pitch
mapping and smoothing. The batch builders, observed replay and custom scenario
providers use the same profile tables and lookup. A lookup is bound to the
scenario date, hitter, throwing hand and, for Model 2 tendencies, the chosen
pitch. Simulated outcomes never update these observed profiles.

**Offense** uses only audited, eligible terminal records, one per PA. HR,
walks including intentional walks, and strikeouts including strikeout double
plays use PA denominators. ISO uses (2B + 2 × 3B + 3 × HR) / AB. OBP uses
(H + BB + HBP) / (AB + BB + HBP + SF). Sacrifices, interference, HBP and walks
are excluded from AB. Sacrifice flies include double plays. The estimates are
restricted to eligible records and can differ from official totals.

Swing per classified pitch, contact per swing including fouls, and chase per
known outside pitch use physical history. The offense block shrinks each rate
toward the earlier league rate with 20 equivalent observations. A league rate
with no denominator is missing. Supports include PA, AB, OBP denominator,
classified pitches, swings, measured zones and outside pitches. Missing zones
are excluded from chase opportunities.

**Tendencies** split by hitter, opposing throwing hand and the frozen selection
class. Rates shrink toward 0.5 with weight 20. Each historical pitch contributes
one expected exposure vector from that pitcher's repertoire on strictly earlier
dates, smoothed toward the earlier league mix and ultimately a uniform prior.
The excess share is (observed minus expected count) / (hand support + 20).
The interaction multiplies this share by estimated whiffs per swing.
This adjusts for repertoire without claiming to remove count or sequencing effects.

**Statistical comparator** starts from the existing earlier-date pitcher mix
or pitch-type/count result baseline. For each class, multiply the current
baseline by the hitter's ratio of earlier observed to expected targets, adding
100 / class count to both counts. Normalize across classes. The expectation
sums each earlier opportunity's own baseline. Cold hitters retain the baseline.

## Private workflow

Use the repository virtual environment with model dependencies installed and
the existing private 2026 game logs and frozen models. Run from the project
root. Every output must be a new direct child of ignored `data/models/`.

The audit command does no fitting.

```bash
python -m mlb_at_bat.hitter_experiment audit selection data/models/replay_selection
python -m mlb_at_bat.hitter_experiment audit result data/models/replay_result
```

The following commands explicitly start training. Each trains three separate
challengers. Append `--arm identity`, `--arm offense` or `--arm tendencies` to
run only one. The default is two CPU threads.

```bash
python -m mlb_at_bat.hitter_experiment screen selection data/models/screen_selection
python -m mlb_at_bat.hitter_experiment screen result data/models/screen_result
```

Each run writes private `aggregate.json`. Gain is frozen minus alternative log
loss on identical rows. Paired 95% percentile intervals use 2,000 whole-game
bootstrap draws, seed 42, retaining pitch weighting. The runner also records
multiclass Brier, accuracy, 15-bin top-label and classwise calibration errors,
and batch inference time. Groups use prior eligible hitter targets (0–99,
100–499, 500+). Scoring requires at least 100 rows, five games and five hitters
per group. Hitter gain percentiles require five hitters with 100 targets each.
Treat individual intervals as exploratory given repeated comparisons.

Before screening, agree on practical thresholds. The numbers below illustrate
the interface only. The review checks August gain and a positive interval
lower bound, top-label and macro calibration, supported group loss and relative
batch prediction time. It never changes the production defaults.

```bash
python -m mlb_at_bat.hitter_experiment review data/models/screen_selection/offense \
  --min-gain .001 --max-ece-increase .002 --max-group-loss .005 --max-cost-ratio 1.5
```

After reviewing individual scores, compare a selected arm with its frozen
counterpart, changing only one model. The match command requires the candidate's
completed evaluation and checks its provenance, schema and taxonomy.

```bash
python -m mlb_at_bat.hitter_experiment match data/models/screen_selection/offense \
  data/models/matched_offense --contexts 1000 --replicates 10 --seed 20261201
```

This expands the previous 200-context first-known-meeting diagnostic to 1,000
by default. It samples September PAs from the existing quality-restricted
cohort before simulation. A first meeting refers only to available history.
Ambiguous first dates are excluded. Both sides use the same genuine prior game
context, training-only empirical detail generator and per-PA seeds, with
independent replicate streams. Context errors, dependency failures and event
caps remain in the denominator. The paired PA Brier comparison treats
noncompletion as a fifth outcome with zero observed frequency. Review failures
and inference cost alongside the score. Small replicate counts introduce
Monte Carlo noise. No PA-level log loss is inferred from zero Monte Carlo counts.

Keep private weights, manifests, context selections, prepared rows, predictions
and traces under ignored storage. Publish only reviewed aggregate summaries.
