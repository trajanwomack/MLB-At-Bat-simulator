# Sprint 2.2: expanded validation and interactive matchup explorer

Both production models and the Sprint 2.1 donor policy remained frozen. This is a reused September diagnostic, not an untouched combined-model test.

## Population and execution

Selected **3,000 distinct 0–0 PAs** from **27,134 eligible PAs**; 160 of 27,294 September PAs were excluded by the primary quality rules.
The selected population covers 360 games, 27 dates, 503 pitchers, 449 hitters and 2,801 distinct pitcher–hitter pairs.

**29,995/30,000 attempts completed**. Status counts: `{'dependency_error': 5, 'terminal': 29995}`. Failure reasons: `{'GenerationUnavailable': 5}`. Failed/capped attempts remain missing mass.
Each historical PA has equal weight; its ten repetitions collectively receive that weight. Eligible-versus-selected composition, concentration, exclusions and low-support groups are in the aggregate JSON.

## PA length and endings

| Measurement | Observed | Simulated |
| --- | ---: | ---: |
| Mean physical pitches, completed-only | 3.8827 | 3.8617 |
| Two-pitch endings / all attempts | 16.27% | 15.50% |
| ball_in_play / all attempts | 67.43% | 67.77% |
| strikeout / all attempts | 23.03% | 22.97% |
| walk / all attempts | 8.47% | 8.19% |
| hit_by_pitch / all attempts | 1.07% | 1.05% |

The complete eligible reference has mean length **3.8873** and two-pitch frequency **15.42%**. This helps distinguish the small initial sample from the full eligible September population.
The original 150 observed PAs had mean length **4.0333** and two-pitch frequency **7.33%**.

Primary paired checks use game-cluster resampling and equal context weights:

| Check | Simulated − observed | 95% game-cluster interval | Conditional MC standard error |
| --- | ---: | --- | ---: |
| mean_length_completed_only | -0.02107 | [-0.09076, +0.04833] | 0.01099 |
| two_pitch_frequency | -0.00763 | [-0.02399, +0.00732] | 0.00209 |

The average-length comparison does not establish a consistently negative difference at this interval precision; an interval spanning zero is not proof of equivalence.
The two-pitch-ending comparison does not establish a positive difference at this interval precision.

Length quantiles are completed-only. The paired mean averages within context first; the table also shows the pooled completed-only descriptive mean. Pitch reach counts applied physical events, and failures can underestimate reach. Survival intervals are pointwise, not simultaneous.

![PA length, survival, hazards and count reach](sprint-22/length_and_counts.png)

![Paired survival uncertainty and count transitions](sprint-22/survival_and_transitions.png)

Count reach is distinct from occupancy: the report separately counts unique visits, all pitches, repeated visits, result subtypes and transition probabilities for all twelve nonterminal counts.

## Observed-history scoring versus free-running paths

| Frozen model | Observed pitch rows | Log loss | Brier | Accuracy | Top-label ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| result | 11,648 | 1.50934 | 0.74112 | 36.56% | 0.00632 |
| selection | 11,648 | 1.27469 | 0.66046 | 45.19% | 0.00684 |

Selection scoring uses real pre-pitch history. Result scoring additionally conditions on the **actual thrown pitch type**. Free-running paths instead sample types and generate subsequent history. These condition on different information; their differences are diagnostic evidence, not a clean causal attribution. Scoring is per observed pitch. Scoring-error contexts: 0.

![Ending probabilities and observed-history calibration](sprint-22/endings_and_calibration.png)

### Early-count ball-in-play forecasts

| Count | Support | Observed BIP rate | Expected BIP rate | Difference |
| --- | ---: | ---: | ---: | ---: |
| 0-0 | 3,000 | 11.53% | 11.68% | +0.15% |
| 0-1 | 1,504 | 18.35% | 17.39% | -0.96% |
| 1-0 | 1,146 | 17.80% | 16.17% | -1.63% |

### Exploratory count-specific forecast discrepancies

These selected point discrepancies are not causal effects or multiplicity-adjusted findings. Rare-count estimates need additional support before choosing a change.

| Count | Outcome | Observed pitches | Expected − observed rate |
| --- | --- | ---: | ---: |
| 0-2 | foul | 742 | +2.84% |
| 3-1 | foul | 247 | -5.89% |
| 3-0 | called_strike | 114 | -9.49% |

Observed-prefix continuation checks covered **216 PAs** beginning at their third recorded pitch. Observed mean remaining length: 2.7593; simulated completed-only remaining length: 2.7991. These are separate from full-PA lengths.

## Generation support and state audits

Pitcher identity was not conditioned on in **45.78%** of applied donor draws; **0.049%** used sparse compatible fallback. Invalid workload/depth increments: **0**; count/terminal mismatches: **0**.
Native pitch type, result and throwing hand remain hard constraints. Public donor summaries include support bins and type/result/handedness groups. Pitcher-specific matched measurement details stay private; only aggregate discrepancies are exported. Fallback/length associations and player/workload subgroups are exploratory and cannot establish causal drift. Observed-length subgroups additionally condition on the realized outcome and naturally exhibit regression toward the mean.

## Interactive Streamlit experience

The optional Matchup explorer selects a pitcher, a supported historical hitter opponent and game context. An explicit button runs private trained models. Numbered pitches appear beside a generic 3D batter, bat, plate, boxes and zone; users can rotate/zoom and inspect each sampled PA. Changing settings hides stale results.
**Locations are schematic.** Called strikes are shown inside and balls outside the fixed illustrative zone. Swinging strikes can occur outside the real zone; contact markers have unspecified location. Display coordinates use a separate RNG, ignore donor coordinates and never enter model features. No physical swing/trajectory or hit/out result is claimed. Sample probabilities are not measured matchup accuracy.

## Limits and next actions

1. Preserve the current baseline and reserve unseen regular-season evaluation with a predeclared practical tolerance. The expanded sample does not justify a global adjustment to force longer PAs.
2. Investigate count-specific result calibration, including two-strike fouls, 3–1 fouls and the low-support 3–0 called-strike discrepancy above. These are exploratory candidates for a separately controlled development experiment, not established causal explanations.
3. Prioritize generator support and pitcher conditioning: nearly half of applied draws lose pitcher identity, and five attempts hit zero-support cells. Keep unsupported combinations explicit rather than masking probabilities or borrowing incompatible pitches.
4. Keep arbitrary counterfactual matchup construction, batted-ball hit/out resolution, runner advancement and scoring in separate work. Base occupancy, outs and score remain fixed within each free-running PA; real runner plays can change that context.

Worker-context compute: 3031.7 seconds; final invocation elapsed: 1803.4 seconds with 2 workers.
No production model was retrained. Weights, full predictions, prepared features, player-level diagnostics and traces remain in ignored private storage. Prior reports and source game tables are preserved.

Standalone browser visual inspection was blocked by managed browser policy. Streamlit AppTest exercised the controls and actual private models; 3D figure geometry is unit tested.

Validation: **339 passed in 27.34s**. Original table/model checksums unchanged: **True**. Native probability parity and actual private-model Streamlit execution passed.

[Aggregate JSON](sprint-22/validation.json) · [Count CSV](sprint-22/count_summary.csv) · [Pitch-number CSV](sprint-22/pitch_number_summary.csv) · [Validation instructions](../docs/validation-sprint-22.md) · [Matchup explorer](../docs/matchup-explorer.md)
