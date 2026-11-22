"""Render Sprint 2.1 figures and report from approved aggregate files only."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def render(root=Path.cwd()):
    reports = root / 'reports'
    validation = json.loads((reports/'sprint-21-simulation-validation.json').read_text())
    experiment = json.loads((reports/'miss-distance-experiment.json').read_text())
    replay = json.loads((reports/'sprint-21-feature-replay.json').read_text())
    verification = json.loads((reports/'sprint-21-verification.json').read_text())
    assets = reports/'sprint-21'
    assets.mkdir(exist_ok=True)
    names = ['walk', 'strikeout', 'hit_by_pitch', 'ball_in_play']
    observed = validation['observed_terminal_probabilities']
    simulated = validation['simulated_terminal_probabilities_all_attempts']
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), constrained_layout=True)
    x = np.arange(len(names))
    axes[0].bar(x-.18, [observed[k] for k in names], .36, label='Matched historical PAs')
    axes[0].bar(x+.18, [simulated[k] for k in names], .36, label='Simulated / all attempts')
    axes[0].set(xticks=x, xticklabels=['Walk', 'Strikeout', 'HBP', 'Unresolved BIP'],
                ylabel='Terminal probability', title='Reused September diagnostic')
    axes[0].tick_params(axis='x', labelrotation=25)
    axes[0].legend(fontsize=8)
    historical = validation['observed_pa_length_counts']
    generated = validation['simulated_pa_length_counts_completed_only']
    lengths = sorted(set(map(int,historical))|set(map(int,generated)))
    axes[1].plot(lengths,[historical.get(str(k),0)/sum(historical.values()) for k in lengths], 'o-',label='Historical')
    axes[1].plot(lengths,[generated.get(str(k),0)/sum(generated.values()) for k in lengths], 'o-',label='Completed simulations')
    axes[1].set(xlabel='Physical pitches per PA',ylabel='Fraction',title='PA length (simulation conditional on completion)')
    axes[1].legend(fontsize=8)
    counts = [f'{b}-{s}' for b in range(4) for s in range(3)]
    before = validation['observed_pre_pitch_count_fractions']
    after = validation['simulated_pre_pitch_count_fractions_all_applied_steps']
    axes[2].plot(counts,[before.get(k,0) for k in counts],'o-',label='Historical')
    axes[2].plot(counts,[after.get(k,0) for k in counts],'o-',label='All applied simulated steps')
    axes[2].set(xlabel='Pre-pitch balls-strikes',ylabel='Fraction of pitches',title='Count progression')
    axes[2].tick_params(axis='x',labelrotation=45)
    axes[2].legend(fontsize=8)
    for ax in axes: ax.grid(axis='y',alpha=.2)
    fig.suptitle(f"Frozen trained models: {validation['sampled_contexts']} observed contexts × {validation['replicates_per_context']} independent PAs\nNoncompletion remains missing mass; empirical details are not validated physical trajectories")
    fig.savefig(assets/'simulation_diagnostics.png',dpi=180)
    svg=assets/'simulation_diagnostics.svg';fig.savefig(svg)
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    plt.close(fig)
    terminal_rows=[]
    for name in names:
        interval=validation['paired_discrepancy_intervals'][name]['game_cluster_bootstrap_95_interval']
        terminal_rows.append(f"| {name} | {observed[name]:.2%} | {simulated[name]:.2%} | {100*interval[0]:+.2f} to {100*interval[1]:+.2f} pp |")
    experiment_rows=[]
    for model, data in experiment['models'].items():
        for name in ['existing','miss_distance','distance_interactions']:
            scores=data['variants'][name]; paired=scores['paired_vs_existing']
            ci=paired['game_cluster_bootstrap_95_interval']
            experiment_rows.append(f"| {model} | {name} | {data['august_rows']:,} | {scores['multiclass_log_loss']:.6f} | {scores['multiclass_brier']:.6f} | {scores['top_label_ece']:.5f} | {ci[0]:+.6f} to {ci[1]:+.6f} |")
    tiers='\n'.join(f'| {name} | {fraction:.2%} |' for name,fraction in validation['generation_tier_fractions'].items())
    content=f'''# Sprint 2.1 completion: repeated-pitch trained-model simulation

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

**{replay['rows']} historical feature queries** across the beginning, middle and
late part of the available season matched both frozen builders, with **zero categorical
mismatches and maximum numeric difference {replay['numeric_max_error']}**.
No queries were skipped in that replay sample. This checks feature parity,
not fresh predictive scoring on training-period examples. Separate native
prepared-inference checks preserved probabilities exactly while eliminating
redundant per-column conversions; original model/feature source and weights
remain unchanged. No model was retrained for the core simulation.

Population diagnostic: **{validation['sampled_contexts']} historical PA contexts
from {validation['distinct_games']} games × {validation['replicates_per_context']}
independent replicates = {validation['attempts']:,} attempts**. The historical
eligible cohort contains {validation['eligible_reference_pa_count']:,} complete,
stable-matchup, fully label-eligible ordinary physical PAs. It excludes automatic
events, pitchouts and ambiguous outcomes. Contexts were seeded once before
simulation and were not changed after inspecting results. September is a
**reused diagnostic period**, not an untouched combined-model test.

**{validation['completed']:,}/{validation['attempts']:,} completed
({validation['completion_rate']:.2%})**. Status counts: `{validation['status_counts']}`.
Terminal frequencies below retain all attempted runs in their denominator.
Failed/capped attempts remain missing mass ({validation['noncompletion_probability']:.2%});
completed-only frequencies or lengths can be selection-biased. The conservative
full-detail policy can fail an attempt even after a terminal coarse proposal if
no compatible donor exists; no ending or physical detail is invented.

| Terminal event | Observed matched contexts | Simulated / all attempts | 95% game-cluster interval for simulated minus observed |
| --- | ---: | ---: | ---: |
{chr(10).join(terminal_rows)}

Observed mean physical PA length: **{validation['observed_mean_physical_pa_length']:.3f}**.
Simulated mean among completed PAs:
**{validation['simulated_mean_physical_pa_length_completed_only']:.3f}**.
The paired intervals resample whole games with their matched contexts; they
describe limited historical-sample uncertainty, not a matchup guarantee. One
observed realization per context, rare outcomes, and omitted runner changes
limit interpretation. Bootstrap zero-event samples cannot establish population
absence. Applied prefixes of failed runs remain in count-progression metrics.

![Aggregate simulation diagnostics](sprint-21/simulation_diagnostics.png)

### Generation support

Sparse native/result/throwing-arm fallback accounts for
**{validation['sparse_fallback_event_fraction']:.2%}** of applied events.
Detail-generation failure rate per proposal:
**{validation['detail_generation_failure_fraction']:.2%}**.

| Generation tier | Applied-event fraction |
| --- | ---: |
{tiers}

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
{chr(10).join(experiment_rows)}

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

Validation: **{verification['test_suite']}**. Both original weight hashes and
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
'''
    (reports/'sprint-21.md').write_text(content)
    print(reports/'sprint-21.md')


if __name__=='__main__': render()
