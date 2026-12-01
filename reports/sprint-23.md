# Sprint 2.3: independent pitcher–hitter matchup projections

## Implemented behavior

Supported pitchers and hitters can be selected independently, including a pair with no meeting anywhere in the available season source. A typed request supplies the cutoff and situation, without requiring a recorded game/event. The initial policy is a fresh 0–0 PA with empty PA history, zero current-game workload and zero earlier encounters in that hypothetical game. Bases, outs, inning/half and score are user-defined; independent repetitions reset the same initial scenario.
Advanced workload/intermediate-count starts require complete genuine observed game/PA evidence. Inputs are rejected when history, counts, measurements or verified handedness are incompatible. No invented labeled query rows, arbitrary current-pitch measurements, automatic retraining or probability calibration are added.

| Frozen component | Input contract |
| --- | --- |
| Pitch selection | 74 features; original selected sequence block; hitter input is batting side, not identity |
| Pitch result | 78 features; original selected sequence block; hitter identity and pitch-type history included |
| Rolling engine | Existing seeded count/state transitions, native pitch resolution and post-result joint details |
| History | Shared formulas with separate original Model 1 and Model 2 eligibility/chronology |

Changing only a same-side hitter need not change initial pitch-selection probabilities. Different pitch results can change later counts/sequences. Model 1 retains its original official-date and resumed-game behavior; Model 2 retains audited eligible outcomes and excludes the entire known resumed game. Cross-game profiles use strictly earlier dates, while genuine same-game evidence is explicit and isolated.

## Model and historical parity

The reference is the exact Sprint 2.2 serving implementation at `8bdad8c`. Across 60 selected PA contexts, **204 model feature rows** and **204 probability rows** matched exactly. Column order/dtypes, categorical values and missingness matched; maximum numeric and probability differences were **0.0**.
**20 rolling contexts × 5 replicates** produced identical traces through the old recorded path, current recorded path and constructed-query path with genuine context. Unsupported parity-query reasons: `{}`. Feature parity establishes implementation consistency, not predictive accuracy.

## Independent-pair and interface evidence

For a supported pair absent from all meetings in the available source, the empty-base scenario completed **100/100** and the occupied-base/changed inning-outs-score scenario completed **100/100**. Repeating the seed reproduced the exact private trace. There is no observed outcome for that hypothetical pairing, so this is operational evidence only.
Actual private-model CLI execution completed **3/3** attempts. Actual Streamlit execution completed **2/2** attempts, emitted the 3D chart, and hid stale results after settings changed. Unit tests verify independent selectors, explicit run actions, cache behavior, replica isolation and schematic-coordinate separation. No interactive browser visual inspection is claimed.

The optional Custom matchup mode preserves the historical explorer. It adds independent player selectors, cutoff and situation controls, a bases-empty preset, support/provenance details and the existing numbered 3D pitch scene. Display positions remain schematic and never enter model features.

## Bounded first-known-meeting diagnostic

Of 27,134 eligible September PAs, 12,153 were first-known meetings. 302 lacked the required prior role history or verified identity, leaving 11,851 candidates. The fixed sample evaluated **200/200 PAs** from **150 games**. Post-selection exclusions: `{}`.
First means earliest encounter in available official-date records, before quality exclusions; it does not establish a lifetime first meeting. Ambiguous multi-game first-date pairs across the entire source: 1. September was previously examined, so this is reused diagnostic data rather than a fresh test. Evaluation supplies genuine observed pre-pitch history; Model 2 additionally conditions on the actual thrown pitch type.

| Frozen model | Observed pitches | Log loss | Brier | Top-class accuracy | Top-label ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| result | 828 | 1.48224 | 0.73835 | 35.87% | 0.02016 |
| selection | 828 | 1.21110 | 0.63781 | 49.03% | 0.03060 |

Classwise calibration, observed/expected class counts and game-cluster intervals are in the aggregate JSON. These are unchanged frozen models, not improvements from retraining. The cohort differs from Sprint 2.2’s general sample; cross-cohort score differences are not paired or causal comparisons.

![Observed-history calibration](sprint-23/first_meeting_calibration.png)

All **2,000/2,000** free-running attempts completed; statuses `{'terminal': 2000}`. Observed mean length: **4.1400**; simulated completed-only mean: **4.0135**. Paired difference **-0.1265**; 95% game-cluster interval **[-0.4061, +0.1717]**. The interval spanning zero is not proof of equivalence.
Two-pitch endings: **9.50% observed / 15.20% simulated**. The paired excess is **+5.70 pp**, with 95% interval **[+1.80, +9.54] pp**. Keep this bounded-cohort signal visible; do not resample to erase it or adjust probabilities merely to match it.
The complete supported first-known-meeting candidate population has mean length **3.9223** and two-pitch frequency **15.23%**. The selected 200 observed PAs underrepresent two-pitch endings. Expand the predeclared first-meeting diagnostic before treating this small-sample result as a general defect or a reason to recalibrate. The current sample and result are retained unchanged.

![First-known-meeting PA diagnostics](sprint-23/first_meeting_diagnostics.png)

Pitcher identity was not conditioned on in **53.98%** of applied detail draws; **0.037%** used sparse compatible fallback. Native type/result/throwing hand remain hard constraints. Fallback exposure is diagnostic information, not proof that it causes the length discrepancy.

## Support boundaries and next actions

1. Expand the first-known-meeting diagnostic before model changes, with a fixed larger sample and explicit multiplicity/precision policy. Preserve this 200-PA result and compare length, count transitions and real-history forecasts.
2. Examine sparse/native donor coverage and pitcher conditioning separately. Do not mask unsupported outcomes or borrow incompatible pitch types to force completion.
3. Reserve genuinely unexamined later data for predictive evaluation. Hypothetical pairings have no direct ground-truth outcomes. Current identity metadata assumes stable traits and is not a point-in-time historical registry.
4. Unsupported starts without genuine workload/prefix evidence remain blocked. Arbitrary synthetic prefixes, batted-ball hit/out resolution, runner advancement, scoring and precise physical pitch/swing trajectories remain outside this sprint.

Profiles are dated scenarios. Dates before model training cannot be honest trained-model forecasts; the model-selection period is explicitly marked. Dates beyond available coverage plus one day are rejected instead of treating unknown intervening appearances as rest. Each repetition resets the same state; observed season aggregates are never updated with simulated outcomes.

## Preservation and verification

**385 passed in 21.47s**. All six original table hashes and all **61 original model-artifact hashes** match. Frozen training/feature builders, label taxonomy, state engine and conditional generator are unchanged. The serving feature provider was factored into shared formulas and separate query constructors, verified by exact parity. Prior reports were preserved. Weights, prepared input histories, identity snapshots, donor rows, full probabilities and traces stay under ignored `data/models/`.
The verified catalog contains **1468** identities; **2** records have unavailable/unsupported traits. Only the explicit catalog-build command contacts the public MLB metadata endpoint; prediction and browsing do not fetch missing artifacts automatically.
Completed diagnostic elapsed time: **654.5 seconds**. An earlier private attempt was stopped after whole-season PA grouping was found wasteful; target grouping was restricted to the fixed selected PAs, with complete feature history retained. Models, seed, sample and simulation policy were unchanged.

[Aggregate validation](sprint-23-validation.json) · [Verification](sprint-23-verification.json) · [API, CLI and initialization policies](../docs/custom-matchups.md)
