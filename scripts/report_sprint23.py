"""Render approved Sprint 2.3 aggregates; never load private weights or predictions."""
from pathlib import Path
import argparse
import json
import os
import tempfile


def render_report(source, output, verification):
    import numpy as np
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'mlb-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report=json.loads(Path(source).read_text());verified=json.loads(Path(verification).read_text())
    output=Path(output)
    narrative=output.parent/(output.name+'.md')
    if narrative.exists():raise ValueError('Existing narrative report is preserved')
    if output.exists():raise ValueError('Preserve existing Sprint 2.3 figures; choose a new output directory')
    output.mkdir(parents=True)
    rows=report['first_meeting_scoring'];simulation=report['first_meeting_simulation'];o,s=simulation['observed'],simulation['simulated']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    buckets=['1','2','3','4','5','6','7+'];ending=['ball_in_play','strikeout','walk','hit_by_pitch']
    for name,color,offset in [('observed','#2563eb',-.18),('simulated','#f97316',.18)]:
        r=simulation[name]
        axes[0].bar(np.arange(len(buckets))+offset,[r['length_frequencies_all_attempts'][k] for k in buckets],width=.35,label=name,color=color)
        axes[1].bar(np.arange(len(ending))+offset,[r['endings_all_attempts'][k] for k in ending],width=.35,label=name,color=color)
    axes[0].set(xticks=np.arange(7),xticklabels=buckets,title='First-known-meeting PA length',xlabel='Physical pitches',ylabel='Ending frequency / all attempts')
    axes[1].set(xticks=np.arange(4),xticklabels=['Unresolved BIP','Strikeout','Walk','HBP'],title='PA-ending frequencies',ylabel='Probability / all attempts')
    for ax in axes:ax.legend();ax.grid(axis='y',alpha=.15)
    fig.suptitle(f"{report['first_meeting_coverage']['evaluated_contexts']} observed PAs / {s['attempts']:,} simulations · reused September diagnostic")
    fig.tight_layout();fig.savefig(output/'first_meeting_diagnostics.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,(name,m) in zip(axes,rows.items()):
        populated=[r for r in m['top_calibration'] if r['count']]
        ax.plot([0,1],[0,1],':',color='gray')
        ax.plot([r['mean_probability'] for r in populated],[r['observed_frequency'] for r in populated],'o-',color='#2563eb')
        ax.set(title=f"{name}: top-label calibration",xlabel='Predicted top-class confidence',ylabel='Observed correctness',xlim=(0,1),ylim=(0,1))
        ax.text(.03,.95,f"Observed pitches: {m['n_rows']}\nECE: {m['top_label_ece']:.4f}",va='top',transform=ax.transAxes)
        ax.grid(alpha=.15)
    fig.suptitle('Genuine observed history; result model conditions on actual pitch type')
    fig.tight_layout();fig.savefig(output/'first_meeting_calibration.png',dpi=160);plt.close(fig)
    mean=report['paired_discrepancy_intervals']['mean_length_completed_only'];two=report['paired_discrepancy_intervals']['two_pitch_frequency']
    parity=report['parity'];smoke=report['independent_pair_smoke'];coverage=report['first_meeting_coverage'];reference=report.get('supported_candidate_reference')
    lines=['# Sprint 2.3: independent pitcher–hitter matchup projections','',
        '## Implemented behavior','',
        'Supported pitchers and hitters can be selected independently, including a pair with no meeting anywhere in the available season source. '
        'A typed request supplies the cutoff and situation, without requiring a recorded game/event. '
        'The initial policy is a fresh 0–0 PA with empty PA history, zero current-game workload and zero earlier encounters in that hypothetical game. '
        'Bases, outs, inning/half and score are user-defined; independent repetitions reset the same initial scenario.',
        'Advanced workload/intermediate-count starts require complete genuine observed game/PA evidence. '
        'Inputs are rejected when history, counts, measurements or verified handedness are incompatible. '
        'No invented labeled query rows, arbitrary current-pitch measurements, automatic retraining or probability calibration are added.','',
        '| Frozen component | Input contract |','| --- | --- |',
        '| Pitch selection | 74 features; original selected sequence block; hitter input is batting side, not identity |',
        '| Pitch result | 78 features; original selected sequence block; hitter identity and pitch-type history included |',
        '| Rolling engine | Existing seeded count/state transitions, native pitch resolution and post-result joint details |',
        '| History | Shared formulas with separate original Model 1 and Model 2 eligibility/chronology |','',
        'Changing only a same-side hitter need not change initial pitch-selection probabilities. '
        'Different pitch results can change later counts/sequences. Model 1 retains its original official-date and resumed-game behavior; '
        'Model 2 retains audited eligible outcomes and excludes the entire known resumed game. '
        'Cross-game profiles use strictly earlier dates, while genuine same-game evidence is explicit and isolated.','',
        '## Model and historical parity','',
        f"The reference is the exact Sprint 2.2 serving implementation at `{parity['previous_serving_commit']}`. "
        f"Across {parity['selected_pa_contexts']} selected PA contexts, **{parity['compared_model_feature_rows']} model feature rows** "
        f"and **{parity['compared_probability_rows']} probability rows** matched exactly. "
        'Column order/dtypes, categorical values and missingness matched; maximum numeric and probability differences were **0.0**.',
        f"**{parity['exact_trace_regression_contexts']} rolling contexts × {parity['regression_replicates_per_context']} replicates** "
        'produced identical traces through the old recorded path, current recorded path and constructed-query path with genuine context. '
        f"Unsupported parity-query reasons: `{parity['unsupported_query_reasons']}`. Feature parity establishes implementation consistency, not predictive accuracy.",'',
        '## Independent-pair and interface evidence','',
        f"For a supported pair absent from all meetings in the available source, the empty-base scenario completed **{smoke['completed']}/{smoke['replicates']}** "
        f"and the occupied-base/changed inning-outs-score scenario completed **{smoke['occupied_scenario_completed']}/{smoke['replicates']}**. "
        'Repeating the seed reproduced the exact private trace. There is no observed outcome for that hypothetical pairing, so this is operational evidence only.',
        f"Actual private-model CLI execution completed **{verified['actual_cli']['completed']}/{verified['actual_cli']['requested']}** attempts. "
        f"Actual Streamlit execution completed **{verified['actual_streamlit']['completed']}/{verified['actual_streamlit']['requested']}** attempts, "
        'emitted the 3D chart, and hid stale results after settings changed. Unit tests verify independent selectors, explicit run actions, '
        'cache behavior, replica isolation and schematic-coordinate separation. No interactive browser visual inspection is claimed.','',
        'The optional Custom matchup mode preserves the historical explorer. It adds independent player selectors, cutoff and situation controls, '
        'a bases-empty preset, support/provenance details and the existing numbered 3D pitch scene. Display positions remain schematic and never enter model features.','',
        '## Bounded first-known-meeting diagnostic','',
        f"Of {coverage['eligible_september_pas']:,} eligible September PAs, {coverage['first_known_meeting_pas']:,} were first-known meetings. "
        f"{coverage['excluded_missing_prior_history_or_verified_identity']} lacked the required prior role history or verified identity, "
        f"leaving {coverage['supported_candidate_pas']:,} candidates. The fixed sample evaluated **{coverage['evaluated_contexts']}/{coverage['selected_contexts']} PAs** "
        f"from **{coverage['distinct_evaluated_games']} games**. Post-selection exclusions: `{coverage['post_selection_exclusion_reasons']}`.",
        'First means earliest encounter in available official-date records, before quality exclusions; it does not establish a lifetime first meeting. '
        f"Ambiguous multi-game first-date pairs across the entire source: {coverage['ambiguous_first_date_pairs_all_dates']}. "
        'September was previously examined, so this is reused diagnostic data rather than a fresh test. '
        'Evaluation supplies genuine observed pre-pitch history; Model 2 additionally conditions on the actual thrown pitch type.','',
        '| Frozen model | Observed pitches | Log loss | Brier | Top-class accuracy | Top-label ECE |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name,m in rows.items():lines.append(f"| {name} | {m['n_rows']} | {m['multiclass_log_loss']:.5f} | {m['multiclass_brier']:.5f} | {m['accuracy']:.2%} | {m['top_label_ece']:.5f} |")
    lines+=['','Classwise calibration, observed/expected class counts and game-cluster intervals are in the aggregate JSON. '
        'These are unchanged frozen models, not improvements from retraining. The cohort differs from Sprint 2.2’s general sample; '
        'cross-cohort score differences are not paired or causal comparisons.','',
        '![Observed-history calibration](sprint-23/first_meeting_calibration.png)','',
        f"All **{s['completed']:,}/{s['attempts']:,}** free-running attempts completed; statuses `{report['status_counts']}`. "
        f"Observed mean length: **{o['mean_length_completed_only']:.4f}**; simulated completed-only mean: **{s['mean_length_completed_only']:.4f}**. "
        f"Paired difference **{mean['simulated_minus_observed']:+.4f}**; 95% game-cluster interval **[{mean['game_cluster_95_interval'][0]:+.4f}, {mean['game_cluster_95_interval'][1]:+.4f}]**. "
        'The interval spanning zero is not proof of equivalence.',
        f"Two-pitch endings: **{o['length_frequencies_all_attempts']['2']:.2%} observed / {s['length_frequencies_all_attempts']['2']:.2%} simulated**. "
        f"The paired excess is **{two['simulated_minus_observed']*100:+.2f} pp**, with 95% interval "
        f"**[{two['game_cluster_95_interval'][0]*100:+.2f}, {two['game_cluster_95_interval'][1]*100:+.2f}] pp**. "
        'Keep this bounded-cohort signal visible; do not resample to erase it or adjust probabilities merely to match it.']
    if reference:
        lines += [f"The complete supported first-known-meeting candidate population has mean length **{reference['mean_physical_pa_length']:.4f}** "
            f"and two-pitch frequency **{reference['two_pitch_frequency']:.2%}**. "
            f"The selected {coverage['evaluated_contexts']} observed PAs have a different two-pitch-ending frequency. Expand the predeclared first-meeting diagnostic before treating this "
            'small-sample result as a general defect or a reason to recalibrate. The current sample and result are retained unchanged.']
    lines+=['','![First-known-meeting PA diagnostics](sprint-23/first_meeting_diagnostics.png)','',
        f"Pitcher identity was not conditioned on in **{s['pitcher_identity_lost_fraction']:.2%}** of applied detail draws; "
        f"**{s['sparse_fraction']:.3%}** used sparse compatible fallback. Native type/result/throwing hand remain hard constraints. "
        'Fallback exposure is diagnostic information, not proof that it causes the length discrepancy.','',
        '## Support boundaries and next actions','',
        '1. Expand the first-known-meeting diagnostic before model changes, with a fixed larger sample and explicit multiplicity/precision policy. '
        'Preserve this bounded result and compare length, count transitions and real-history forecasts.',
        '2. Examine sparse/native donor coverage and pitcher conditioning separately. Do not mask unsupported outcomes or borrow incompatible pitch types to force completion.',
        '3. Reserve genuinely unexamined later data for predictive evaluation. Hypothetical pairings have no direct ground-truth outcomes. '
        'Current identity metadata assumes stable traits and is not a point-in-time historical registry.',
        '4. Unsupported starts without genuine workload/prefix evidence remain blocked. Arbitrary synthetic prefixes, batted-ball hit/out resolution, '
        'runner advancement, scoring and precise physical pitch/swing trajectories remain outside this sprint.','',
        'Profiles are dated scenarios. Dates before model training cannot be honest trained-model forecasts; the model-selection period is explicitly marked. '
        'Dates beyond available coverage plus one day are rejected instead of treating unknown intervening appearances as rest. '
        'Each repetition resets the same state; observed season aggregates are never updated with simulated outcomes.','',
        '## Preservation and verification','',
        f"**{verified['test_suite']}**. All six original table hashes and all **61 original model-artifact hashes** match. "
        'Frozen training/feature builders, label taxonomy, state engine and conditional generator are unchanged. '
        'The serving feature provider was factored into shared formulas and separate query constructors, verified by exact parity. '
        'Prior reports were preserved. Weights, prepared input histories, identity snapshots, donor rows, full probabilities and traces stay under ignored `data/models/`.',
        f"The verified catalog contains **{verified['metadata']['verified_identity_records']}** identities; "
        f"**{verified['metadata']['unavailable_identity_records']}** records have unavailable/unsupported traits. "
        'Only the explicit catalog-build command contacts the public MLB metadata endpoint; prediction and browsing do not fetch missing artifacts automatically.',
        f"Completed diagnostic elapsed time: **{report['elapsed_seconds']:.1f} seconds**. "
        'An earlier private attempt was stopped after whole-season PA grouping was found wasteful; target grouping was restricted to the fixed selected PAs, '
        'with complete feature history retained. Models, seed, sample and simulation policy were unchanged.','',
        '[Aggregate validation](sprint-23-validation.json) · [Verification](sprint-23-verification.json) · '
        '[API, CLI and initialization policies](../docs/custom-matchups.md)']
    text='\n'.join(lines)+'\n'
    text=text.replace('(sprint-23/', '('+output.name+'/')
    narrative.write_text(text)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,default=Path('reports/sprint-23-validation.json'))
    parser.add_argument('--verification',type=Path,default=Path('reports/sprint-23-verification.json'))
    parser.add_argument('--output',type=Path,default=Path('reports/sprint-23'))
    args=parser.parse_args();render_report(args.report,args.output,args.verification)
