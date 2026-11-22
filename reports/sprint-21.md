# Sprint 2.1 completion: repeated-pitch trained-model simulation

## What runs with the trained models

The existing frozen pitch-selection and pitch-result classifiers now execute
repeatedly from an observed historical starting context. A direct feature-history
provider produces their exact schemas without invented labeled rows. Each event
samples a pitch class, explicitly resolves its native type, samples the coarse
result, jointly generates compatible details, and updates an independent PA state.
Walk, strikeout, HBP and unresolved ball in play terminate the PA. This is an
operational statistical simulation, not validated physical trajectories or a
complete game/hit-out simulator.

The empirical generator samples all five measurements and a compatible raw
description from one training-period observation after the result is sampled.
Current generated measurements never become inputs to the current Model 2
prediction. Every donor tier preserves native type, result and throwing arm;
preferred tiers condition on pitcher, count and batting side. Sparse and broader
fallbacks are explicit in private traces. No arbitrary constants, default raw
subtypes, probability masking or cross-type donor borrowing force completion.
Singleton `OTHER` is explicitly resolved to its saved native member `CS`.

Current query factories bind to real observed matchup contexts. They support
0–0 and sufficiently documented intermediate counts; arbitrary new matchup/date
construction is not claimed by this historical-context interface. Runner/out,
base and scoring changes remain outside the PA engine, including runner plays
that could occur during an actual PA.

## What is validated historically

**360 historical feature queries** across the beginning, middle and
late part of the available season matched both frozen builders, with **zero categorical
mismatches and maximum numeric difference 0.0**.
No queries were skipped in that replay sample. This checks feature parity,
not fresh predictive scoring on training-period examples. Separate native
prepared-inference checks preserved probabilities exactly while eliminating
redundant per-column conversions; original model/feature source and weights
remain unchanged. No model was retrained for the core simulation.

Population diagnostic: **150 historical PA contexts
from 123 games × 20
independent replicates = 3,000 attempts**. The historical
eligible cohort contains 27,134 complete,
stable-matchup, fully label-eligible ordinary physical PAs. It excludes automatic
events, pitchouts and ambiguous outcomes. Contexts were seeded once before
simulation and were not changed after inspecting results. September is a
**reused diagnostic period**, not an untouched combined-model test.

**3,000/3,000 completed
(100.00%)**. Status counts: `{'terminal': 3000}`.
Terminal frequencies below retain all attempted runs in their denominator.
Failed/capped attempts remain missing mass (0.00%);
completed-only frequencies or lengths can be selection-biased. The conservative
full-detail policy can fail an attempt even after a terminal coarse proposal if
no compatible donor exists; no ending or physical detail is invented.

| Terminal event | Observed matched contexts | Simulated / all attempts | 95% game-cluster interval for simulated minus observed |
| --- | ---: | ---: | ---: |
| walk | 7.33% | 9.30% | -2.81 to +5.80 pp |
| strikeout | 23.33% | 21.93% | -7.82 to +4.74 pp |
| hit_by_pitch | 1.33% | 0.83% | -2.27 to +0.97 pp |
| ball_in_play | 68.00% | 67.93% | -6.86 to +7.17 pp |

Observed mean physical PA length: **4.033**.
Simulated mean among completed PAs:
**3.880**.
The paired intervals resample whole games with their matched contexts; they
describe limited historical-sample uncertainty, not a matchup guarantee. One
observed realization per context, rare outcomes, and omitted runner changes
limit interpretation. Bootstrap zero-event samples cannot establish population
absence. Applied prefixes of failed runs remain in count-progression metrics.

![Aggregate simulation diagnostics](sprint-21/simulation_diagnostics.png)

### Generation support

Sparse native/result/throwing-arm fallback accounts for
**0.06%** of applied events.
Detail-generation failure rate per proposal:
**0.00%**.

| Generation tier | Applied-event fraction |
| --- | ---: |
| native_result_count_hands | 44.89% |
| native_result_hands | 1.13% |
| native_result_pitcher_hand | 0.15% |
| pitcher_native_result_count_hands | 4.34% |
| pitcher_native_result_hands | 49.50% |

These are empirically sampled details with explicit coverage limits. Success
does not establish physical realism; zero-support rare native/result cells
remain unsupported rather than silently borrowed from another pitch type.

## What the tracking experiment established

The source contains **76,565 measured ordinary-whiff miss distances**, in
**inches**, plus 17 foul-tip and one missed-bunt observations excluded from the
primary whiff experiment. It contains no verified pitch-level early/late timing
error or signed miss alignment. Bat geometry and player-season leaderboards
are not substituted for those unavailable measurements. Hypotheses about
mistiming and timing beyond prior features remain untested, not disproved.

Separate versioned experimental refits compared existing features, lagged
unsigned miss distance and distance interactions on exactly the same eligible
prior-whiff rows within each model. Training used March–July; August was
development evaluation. September was not loaded into this experiment.
Experimental weights, caches and row probabilities remain private. Neither
production model was replaced, and the core simulation has no tracking-field
dependency.

| Model | Experimental features | August rows | Log loss | Brier | Top-label ECE | 95% game-cluster interval for log-loss gain vs existing |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pitch_result | existing | 8,193 | 1.501438 | 0.735195 | 0.00988 | +0.000000 to +0.000000 |
| pitch_result | miss_distance | 8,193 | 1.500846 | 0.735332 | 0.00787 | -0.001018 to +0.002332 |
| pitch_result | distance_interactions | 8,193 | 1.500808 | 0.734956 | 0.00897 | -0.000950 to +0.002279 |
| pitch_selection | existing | 8,195 | 1.260704 | 0.628762 | 0.02473 | +0.000000 to +0.000000 |
| pitch_selection | miss_distance | 8,195 | 1.257176 | 0.627867 | 0.01748 | -0.000073 to +0.007145 |
| pitch_selection | distance_interactions | 8,195 | 1.260973 | 0.629915 | 0.02449 | -0.004509 to +0.003884 |

Point improvements are small and the distance-feature gain intervals include
zero. Multiple variants were examined; this does not establish causal effects
or reliable generalization gains. No experimental variant is promoted. Signed
alignment was not tested because those measurements were unavailable.

## What remains unresolved

- Fresh end-to-end evaluation on untouched data and larger matched cohorts.
- Empirical generator physical realism, sparse/native-cell coverage and fuller
  conditioning. Unsupported cells deliberately produce explicit failures.
- Pitch-level timing and signed alignment acquisition with units and stable
  game/PA/pitch join keys; their effects and simulated generation remain open.
- Hits/outs, runner advancement and scoring, including uncaught-third-strike
  game resolution and automatic-event scheduling during future simulated play.
- General counterfactual matchup/query construction beyond observed contexts.

The CLI and optional local dashboard expose trained runs, private traces,
terminal/length/count summaries and research coverage. Mock-only runs retain
distinct labels. Private weights, donors, prepared examples and all per-event
traces stay under ignored `data/models/`; only code, tests, documentation and
approved aggregates are committed. The source season tables and prior reports
are preserved.

Validation: **319 passed in 25.57s**. Both original weight hashes and
their training/feature source hashes, and all six original table-file hashes,
were verified unchanged. Actual trained-model CLI and dashboard execution passed.
Intermediate-count and observed automatic-event-prefix runs completed, and
repeating seeds reproduced exact private traces. See the
[complete verification record](sprint-21-verification.json).

[Feature replay](sprint-21-feature-replay.json) ·
[Population diagnostics and uncertainty](sprint-21-simulation-validation.json) ·
[Tracking audit](swing-timing-audit.md) · [Experimental results](miss-distance-experiment.json) ·
[Inference benchmark](sprint-21-inference-performance.json) ·
[Run instructions](../docs/trained-simulation.md) ·
[History semantics](../docs/feature-history.md) ·
[Detail policy](../docs/conditional-generation.md)
