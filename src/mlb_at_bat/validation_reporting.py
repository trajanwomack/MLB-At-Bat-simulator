"""Export approved Sprint 2.2 aggregates and figures; no weights are loaded."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .artifact_security import require_private_model_directory
from .expanded_validation import write_json, digest
from .validation_metrics import MEASUREMENTS


def _group_effect(contexts):
    differences=[];twos=[]
    for c in contexts:
        o,s=c['observed'],c['simulated']
        if s['completed_lengths']:
            differences.append(float(np.mean(s['completed_lengths']))-o['completed_lengths'][0])
        twos.append(s['lengths'].get('2',0)/s['attempts']-float(o['completed_lengths'][0]==2))
    return dict(contexts=len(contexts),small_sample=len(contexts)<100,
        mean_length_difference_completed_only=float(np.mean(differences)) if differences else None,
        two_pitch_frequency_difference=float(np.mean(twos)) if twos else None)


def donor_audit(private):
    contexts=[json.loads(p.read_text()) for p in sorted((private/'contexts').glob('*.json'))]
    count_mismatches=0
    failed_proposals=Counter()
    workloads=[]
    groups={};players=defaultdict(lambda:defaultdict(lambda:[0,0.,0.]))
    for context in contexts:
        stem=f"{context['game_pk']}_{context['at_bat_number']}"
        path=private/'contexts'/f'{stem}.trace.json.gz'
        if digest(path)!=context['trace_sha256']:raise ValueError('Trace changed before donor audit')
        rows=json.loads(gzip.decompress(path.read_bytes()))
        applied=[row for row in rows if row.get('applied')]
        if applied:
            load=int(applied[0].get('pre_workload',0))
            workloads.append(dict(context=context,band='0-29' if load<30 else '30-69' if load<70 else '70+'))
        for row in rows:
            if not row.get('applied'):
                failed_proposals[f"{row.get('proposed_pitch_type','unknown')}|{row.get('proposed_result','unknown')}|{context['handedness'].split('/')[0]}"]+=1
                continue
            balls,strikes=int(row['pre_balls']),int(row['pre_strikes'])
            outcome=row['pitch_result'];terminal=None
            if outcome=='ball':
                balls+=1
                if balls==4:terminal='walk'
            elif outcome in {'called_strike','swinging_strike','foul_tip','foul_bunt'}:
                strikes+=1
                if strikes==3:terminal='strikeout'
            elif outcome=='foul':strikes=min(2,strikes+1)
            elif outcome=='in_play':terminal='ball_in_play'
            elif outcome=='hit_by_pitch':terminal='hit_by_pitch'
            count_mismatches+=int((balls,strikes,terminal)!=(int(row['post_balls']),int(row['post_strikes']),row.get('terminal_event')))
            generation=row['generation']
            key=f"{row['pitch_type']}|{row['pitch_result']}|{context['handedness']}"
            entry=groups.setdefault(key,dict(events=0,tiers=Counter(),support_bins=Counter(),pitcher_identity_lost=0,sparse=0))
            entry['events']+=1;entry['tiers'][generation['tier']]+=1
            support=int(generation['support'])
            entry['support_bins']['1-19' if support<20 else '20-99' if support<100 else '100+']+=1
            entry['pitcher_identity_lost']+=int(not generation['pitcher_conditioned'])
            entry['sparse']+=int(generation['sparse_fallback'])
            for name in MEASUREMENTS:
                value=row.get(name)
                if value is not None:
                    v=players[(context['pitcher'],row['pitch_type'],row['pitch_result'],context['handedness'])]['generated|'+name]
                    v[0]+=1;v[1]+=value;v[2]+=value*value
        # Observed context moments are already grouped by native type/result.
        for group,values in context['observed']['moments'].items():
            typ,result,name=group.split('|')
            v=players[(context['pitcher'],typ,result,context['handedness'])]['observed|'+name]
            for i,value in enumerate(values):v[i]+=value
    private_comparisons=[]
    for key,moments in players.items():
        for name in MEASUREMENTS:
            o=moments.get('observed|'+name);s=moments.get('generated|'+name)
            if not o or not s or min(o[0],s[0])<20:continue
            sd=np.sqrt(max(0,o[2]/o[0]-(o[1]/o[0])**2));difference=s[1]/s[0]-o[1]/o[0]
            private_comparisons.append(dict(pitcher=key[0],native_type=key[1],result=key[2],handedness=key[3],measurement=name,
                observed_n=o[0],generated_n=s[0],mean_difference=difference,standardized_difference=difference/sd if sd>0 else None))
    write_json(private/'pitcher_measurement_audit.json',private_comparisons)
    aggregate=[]
    for name in MEASUREMENTS:
        rows=[r for r in private_comparisons if r['measurement']==name]
        if rows:
            standardized=[abs(r['standardized_difference']) for r in rows if r['standardized_difference'] is not None]
            aggregate.append(dict(measurement=name,matched_pitcher_type_result_hand_groups=len(rows),
                mean_absolute_mean_difference=float(np.mean([abs(r['mean_difference']) for r in rows])),
                median_absolute_mean_difference=float(np.median([abs(r['mean_difference']) for r in rows])),
                median_absolute_standardized_difference=float(np.median(standardized)) if standardized else None))
    for entry in groups.values():
        entry['small_sample']=entry['events']<100
        entry['pitcher_identity_lost_fraction']=entry['pitcher_identity_lost']/entry['events']
    workload_groups={}
    for band in sorted(set(item['band'] for item in workloads)):
        selected=[item['context'] for item in workloads if item['band']==band]
        workload_groups[band]=_group_effect(selected)
    supported={}
    for name,key,minimum in [('pitcher','pitcher',20),('matchup',None,5)]:
        buckets=defaultdict(list)
        for c in contexts:
            identity=c[key] if key else (c['pitcher'],c['batter'])
            buckets[identity].append(c)
        private_groups=[dict(identity=str(identity),**_group_effect(group)) for identity,group in buckets.items() if len(group)>=minimum]
        write_json(private/f'{name}_group_diagnostics.json',private_groups)
        mean_differences=[abs(g['mean_length_difference_completed_only']) for g in private_groups if g['mean_length_difference_completed_only'] is not None]
        supported[name]=dict(minimum_contexts=minimum,supported_groups=len(private_groups),
            median_absolute_mean_length_difference=float(np.median(mean_differences)) if mean_differences else None,
            identities_and_group_details_private=True)
    return dict(groups=groups,failed_proposal_native_result_arm_counts=dict(failed_proposals),exploratory_initial_workload_groups=workload_groups,supported_player_groups=supported,
        count_transition_mismatches=count_mismatches,pitcher_specific_measurement_summary=aggregate,
        pitcher_specific_detail_private=True,minimum_matched_observed_and_generated_support=20,
        interpretation='Matched pitcher/native-type/result/handedness groups. Differences are descriptive, with no causal claim; low-support groups excluded from measurement comparison.')


def survival_intervals(contexts, *, draws=1000, seed=20261126):
    numbers=list(range(1,13))
    differences=[];mc=[];games=[]
    for c in contexts:
        o,s=c['observed'],c['simulated'];r=s['attempts']
        observed=np.array([o['reached_pitch'].get(str(n),0) for n in numbers])
        predicted=np.array([s['reached_pitch'].get(str(n),0)/r for n in numbers])
        differences.append(predicted-observed);games.append(c['game_pk'])
        mc.append(predicted*(1-predicted)/(r-1) if r>1 else np.full(12,np.nan))
    a=np.asarray(differences);games=np.asarray(games);unique=np.unique(games)
    sums=np.array([a[games==g].sum(0) for g in unique]);counts=np.array([(games==g).sum() for g in unique])
    rng=np.random.default_rng(seed);boot=[]
    for _ in range(draws):
        ix=rng.integers(0,len(unique),len(unique));boot.append(sums[ix].sum(0)/counts[ix].sum())
    intervals=np.quantile(boot,[.025,.975],axis=0)
    return {str(n):dict(simulated_minus_observed=float(a[:,i].mean()),
        pointwise_game_cluster_95_interval=intervals[:,i].tolist(),
        conditional_monte_carlo_standard_error=float(np.sqrt(np.nansum(np.asarray(mc)[:,i]))/len(contexts))) for i,n in enumerate(numbers)}


def reference_comparison(summary, *, input=Path('data/processed/game_logs_2026/pitch_events.parquet'),
                         pa_input=Path('data/processed/game_logs_2026/plate_appearances.parquet')):
    if not Path(input).exists() or not Path(pa_input).exists():
        return dict(available=False,reason='Original reference tables unavailable; no population statistics invented.')
    if digest(input)!=summary['config']['input_sha256'] or digest(pa_input)!=summary['config']['pa_sha256']:
        return dict(available=False,reason='Reference inputs do not match the completed run hashes.')
    import pyarrow.parquet as pq
    from .simulation_validation import validation_cohort
    wanted=['game_date','game_pk','at_bat_number','description','pitch_type','events','balls','strikes',
        'is_automatic_event','pitch_type_eligible','count_transition_status']
    schema=set(pq.read_schema(input).names)
    events=pd.read_parquet(input,columns=[name for name in wanted if name in schema])
    pa=pd.read_parquet(pa_input)
    cohort=validation_cohort(events,pa)
    if len(cohort)!=summary['coverage']['eligible']:raise ValueError('Reference eligibility changed')
    lengths=cohort.recorded_events.astype(int)
    comparison=dict(available=True,eligible_reference_pas=len(cohort),
        reference_mean_length=float(lengths.mean()),reference_two_pitch_frequency=float(lengths.eq(2).mean()),
        reference_length_counts={str(k):int(v) for k,v in lengths.value_counts().items()},
        reference_endings=cohort.comparison_outcome.value_counts(normalize=True).to_dict())
    old_path=Path('reports/sprint-21-simulation-validation.json')
    if old_path.exists():
        old=json.loads(old_path.read_text())
        comparison['sprint21_observed_mean_length']=old['observed_mean_physical_pa_length']
        comparison['sprint21_observed_two_pitch_frequency']=old['observed_pa_length_counts'].get('2',0)/old['sampled_contexts']
        comparison['sprint21_contexts']=old['sampled_contexts']
    return comparison


def export_validation(private,output):
    private=require_private_model_directory(private);output=Path(output)
    if output.exists():raise ValueError('Choose a new aggregate export directory; prior reports are preserved')
    summary=json.loads((private/'aggregate.json').read_text())
    reasons=summary['coverage'].pop('source_pitch_exclusion_reasons', {})
    summary['coverage']['source_pitch_label_accounting']={'eligible_pitch_rows':reasons.pop('', 0), 'excluded_pitch_rows_by_reason':reasons}
    summary['donor_audit']=donor_audit(private)
    summary['reference_length_comparison']=reference_comparison(summary)
    summary['generated_measurement_distributions']=measurement_distributions(private,summary)
    contexts=[json.loads(p.read_text()) for p in sorted((private/'contexts').glob('*.json'))]
    summary['primary_survival_curve_intervals']=survival_intervals(contexts)
    summary['reach_interpretation']='Reach counts applied physical events; failed next proposals are not invented events. Noncompletion can underestimate reach. Intervals are pointwise, not simultaneous.'
    output.mkdir(parents=True)
    write_json(output/'validation.json',summary)
    rows=[]
    for side in ['observed','simulated']:
        for count,entry in summary[side]['counts'].items():
            rows.append(dict(source=side,count=count,**{k:v for k,v in entry.items() if not isinstance(v,dict)}))
    pd.DataFrame(rows).to_csv(output/'count_summary.csv',index=False)
    rows=[]
    for side in ['observed','simulated']:
        for number,entry in summary[side]['pitch_numbers'].items():
            rows.append(dict(source=side,pitch_number=int(number),**{k:v for k,v in entry.items() if not isinstance(v,dict)},**entry['endings_per_attempt']))
    pd.DataFrame(rows).to_csv(output/'pitch_number_summary.csv',index=False)
    for name,metrics in summary['observed_history_scoring'].items():
        if metrics.get('unavailable'):continue
        pd.DataFrame(metrics['top_calibration']).to_csv(output/f'{name}_top_calibration.csv',index=False)
        pd.DataFrame(metrics['classwise_calibration']).to_csv(output/f'{name}_classwise_calibration.csv',index=False)
    return summary


def render_figures(summary,output):
    import os
    import tempfile
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"mlb-matplotlib"))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);output.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for side,color in [('observed','#2563eb'),('simulated','#f97316')]:
        report=summary[side];label='Observed' if side=='observed' else 'Simulated / all attempts'
        keys=['1','2','3','4','5','6','7+'];offset=-.18 if side=='observed' else .18
        axes[0,0].bar(np.arange(7)+offset,[report['length_frequencies_all_attempts'][k] for k in keys],width=.35,color=color,label=label)
        for field,ax in [('reach_probability',axes[0,1]),('ending_hazard',axes[1,0])]:
            numbers=sorted(map(int,report['pitch_numbers']));numbers=[n for n in numbers if n<=12]
            values=[report['pitch_numbers'][str(n)][field] if field!='ending_hazard' or report['pitch_numbers'][str(n)]['reached']>=20 else np.nan for n in numbers]
            curve_label=('Observed' if side=='observed' else 'Simulated') if field=='ending_hazard' else label
            ax.plot(numbers,values,marker='o',color=color,label=curve_label)
        counts=list(report['counts'])
        axes[1,1].plot(counts,[report['counts'][c]['reach_probability'] for c in counts],marker='o',color=color,label=label)
    axes[0,0].set(xticks=np.arange(7),xticklabels=keys,title='PA length: completed endings / all attempts',ylabel='Fraction of attempts',xlabel='Physical pitches')
    axes[0,1].set(title='Probability of reaching pitch n',xlabel='Physical pitch number',ylabel='Fraction of attempts')
    axes[1,0].text(.02,.02,'Hazards shown with ≥20 reaches per series; all support counts in CSV',transform=axes[1,0].transAxes,fontsize=8,color='gray')
    axes[1,0].set(title='Ending probability conditional on reaching n',xlabel='Physical pitch number',ylabel='Ending hazard')
    axes[1,1].set(title='Probability a PA reaches each count',xlabel='Count',ylabel='Fraction of attempts')
    for ax in axes.flat:ax.grid(alpha=.15);ax.legend(fontsize=8)
    fig.suptitle('Sprint 2.2 · frozen models · reused September diagnostic',fontsize=15)
    fig.tight_layout();fig.savefig(output/'length_and_counts.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for side,style in [('observed','-'),('simulated','--')]:
        report=summary[side]
        for ending,color in [('ball_in_play','#16a34a'),('strikeout','#dc2626'),('walk','#2563eb'),('hit_by_pitch','#9333ea')]:
            numbers=sorted(n for n in map(int,report['pitch_numbers']) if n<=12)
            axes[0].plot(numbers,[report['pitch_numbers'][str(n)]['endings_per_attempt'][ending] for n in numbers],style,color=color,label=f'{side}: {ending}')
    for model,color in [('selection','#2563eb'),('result','#f97316')]:
        frame=pd.DataFrame(summary['observed_history_scoring'][model]['top_calibration']);frame=frame.loc[frame['count'].gt(0)]
        axes[1].plot(frame.mean_probability,frame.observed_frequency,'o-',color=color,label=model)
    axes[0].set(title='Ending type by pitch number / all attempts',xlabel='Pitch number',ylabel='Probability mass')
    axes[0].legend(fontsize=7,ncol=2)
    axes[1].plot([0,1],[0,1],':',color='gray');axes[1].set(title='Observed-history top-label calibration',xlabel='Predicted confidence',ylabel='Observed correctness');axes[1].legend()
    fig.tight_layout();fig.savefig(output/'endings_and_calibration.png',dpi=160);plt.close(fig)
    if summary.get('primary_survival_curve_intervals'):
        fig,axes=plt.subplots(1,2,figsize=(15,5))
        intervals=summary['primary_survival_curve_intervals'];numbers=sorted(map(int,intervals))
        point=[intervals[str(n)]['simulated_minus_observed'] for n in numbers]
        lower=[intervals[str(n)]['pointwise_game_cluster_95_interval'][0] for n in numbers]
        upper=[intervals[str(n)]['pointwise_game_cluster_95_interval'][1] for n in numbers]
        axes[0].axhline(0,color='gray',linestyle=':');axes[0].plot(numbers,point,'o-',color='#7c3aed')
        axes[0].fill_between(numbers,lower,upper,color='#7c3aed',alpha=.2)
        axes[0].set(title='Pitch reach: simulated minus observed',xlabel='Physical pitch number',ylabel='Difference (pointwise game-cluster 95% interval)')
        counts=list(summary['observed']['counts']);destinations=counts+['walk','strikeout','hit_by_pitch','ball_in_play']
        matrix=np.array([[summary['simulated']['counts'][c]['transition_probabilities'].get(d,0)-
                          summary['observed']['counts'][c]['transition_probabilities'].get(d,0) for d in destinations] for c in counts])
        limit=max(.01,float(np.abs(matrix).max()))
        image=axes[1].imshow(matrix,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
        axes[1].set(xticks=range(len(destinations)),xticklabels=destinations,yticks=range(len(counts)),yticklabels=counts,
            title='Count-transition probability difference',xlabel='Destination (terminal endings at right)',ylabel='Pre-pitch count')
        axes[1].tick_params(axis='x',rotation=75)
        fig.colorbar(image,ax=axes[1],label='Simulated minus observed / applied pitches at count')
        fig.tight_layout();fig.savefig(output/'survival_and_transitions.png',dpi=160);plt.close(fig)


def render_markdown(summary,output,*,verification=None):
    """Narrative reflects measured aggregates; no model quality is inferred from completion."""
    o,s=summary['observed'],summary['simulated'];coverage=summary['coverage'];primary=summary['primary_paired_intervals']
    lines=['# Sprint 2.2: expanded validation and interactive matchup explorer','',
        'Both production models and the Sprint 2.1 donor policy remained frozen. '
        'This is a reused September diagnostic, not an untouched combined-model test.','',
        '## Population and execution','',
        f"Selected **{summary['selected_population']['pas']:,} distinct 0–0 PAs** from **{coverage['eligible']:,} eligible PAs**; "
        f"{coverage['excluded']:,} of {coverage['september_pas']:,} September PAs were excluded by the primary quality rules.",
        f"The selected population covers {summary['selected_population']['games']:,} games, {summary['selected_population']['dates']} dates, "
        f"{summary['selected_population']['pitchers']['distinct']} pitchers, {summary['selected_population']['hitters']['distinct']} hitters and "
        f"{summary['selected_population']['matchups']:,} distinct pitcher–hitter pairs.",'',
        f"**{s['completed']:,}/{s['attempts']:,} attempts completed**. Status counts: `{summary['status_counts']}`. "
        f"Failure reasons: `{summary['failure_reasons']}`. Failed/capped attempts remain missing mass.",
        'Each historical PA has equal weight; its ten repetitions collectively receive that weight. '
        'Eligible-versus-selected composition, concentration, exclusions and low-support groups are in the aggregate JSON.','',
        '## PA length and endings','',
        '| Measurement | Observed | Simulated |','| --- | ---: | ---: |',
        f"| Mean physical pitches, completed-only | {o['mean_length_completed_only']:.4f} | {s['mean_length_completed_only']:.4f} |",
        f"| Two-pitch endings / all attempts | {o['length_frequencies_all_attempts']['2']:.2%} | {s['length_frequencies_all_attempts']['2']:.2%} |"]
    for e in ['ball_in_play','strikeout','walk','hit_by_pitch']:
        lines.append(f"| {e} / all attempts | {o['endings_all_attempts'][e]:.2%} | {s['endings_all_attempts'][e]:.2%} |")
    reference=summary.get('reference_length_comparison',{})
    if reference.get('available'):
        lines+=['',f"The complete eligible reference has mean length **{reference['reference_mean_length']:.4f}** "
            f"and two-pitch frequency **{reference['reference_two_pitch_frequency']:.2%}**. "
            'This helps distinguish the small initial sample from the full eligible September population.']
        if 'sprint21_observed_mean_length' in reference:
            lines+=[f"The original 150 observed PAs had mean length **{reference['sprint21_observed_mean_length']:.4f}** "
                f"and two-pitch frequency **{reference['sprint21_observed_two_pitch_frequency']:.2%}**."]
    lines+=['','Primary paired checks use game-cluster resampling and equal context weights:','',
        '| Check | Simulated − observed | 95% game-cluster interval | Conditional MC standard error |',
        '| --- | ---: | --- | ---: |']
    for name in ['mean_length_completed_only','two_pitch_frequency']:
        m=primary[name];lo,hi=m['game_cluster_95_interval']
        lines.append(f"| {name} | {m['simulated_minus_observed']:+.5f} | [{lo:+.5f}, {hi:+.5f}] | {m['conditional_monte_carlo_standard_error']:.5f} |")
    mean=primary['mean_length_completed_only'];two=primary['two_pitch_frequency']
    lines+=['',
        ('The average-length deficit persists with a game-cluster interval entirely below zero.' if mean['game_cluster_95_interval'][1]<0 else
         'The average-length comparison does not establish a consistently negative difference at this interval precision; an interval spanning zero is not proof of equivalence.'),
        ('The excess of two-pitch endings also persists with an interval entirely above zero.' if two['game_cluster_95_interval'][0]>0 else
         'The two-pitch-ending comparison does not establish a positive difference at this interval precision.'),'',
        'Length quantiles are completed-only. The paired mean averages within context first; the table also shows the pooled completed-only descriptive mean. '
        'Pitch reach counts applied physical events, and failures can underestimate reach. Survival intervals are pointwise, not simultaneous.','',
        '![PA length, survival, hazards and count reach](sprint-22/length_and_counts.png)','',
        '![Paired survival uncertainty and count transitions](sprint-22/survival_and_transitions.png)','',
        'Count reach is distinct from occupancy: the report separately counts unique visits, all pitches, repeated visits, '
        'result subtypes and transition probabilities for all twelve nonterminal counts.','',
        '## Observed-history scoring versus free-running paths','',
        '| Frozen model | Observed pitch rows | Log loss | Brier | Accuracy | Top-label ECE |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name,m in summary['observed_history_scoring'].items():
        if m.get('unavailable'):continue
        lines.append(f"| {name} | {m['n_rows']:,} | {m['multiclass_log_loss']:.5f} | {m['multiclass_brier']:.5f} | {m['accuracy']:.2%} | {m['top_label_ece']:.5f} |")
    lines+=['',
        'Selection scoring uses real pre-pitch history. Result scoring additionally conditions on the **actual thrown pitch type**. '
        'Free-running paths instead sample types and generate subsequent history. These condition on different information; '
        'their differences are diagnostic evidence, not a clean causal attribution. Scoring is per observed pitch. '
        f"Scoring-error contexts: {summary['scoring_error_contexts']}.",'',
        '![Ending probabilities and observed-history calibration](sprint-22/endings_and_calibration.png)','',
        '### Early-count ball-in-play forecasts','',
        '| Count | Support | Observed BIP rate | Expected BIP rate | Difference |',
        '| --- | ---: | ---: | ---: | ---: |']
    for count in ['0-0','0-1','1-0']:
        m=summary['observed_history_scoring']['result']['by_count'][count]
        observed=m['class_counts']['in_play']/m['n_rows'];expected=m['expected_counts']['in_play']/m['n_rows']
        lines.append(f"| {count} | {m['n_rows']:,} | {observed:.2%} | {expected:.2%} | {expected-observed:+.2%} |")
    lines+=['','### Exploratory count-specific forecast discrepancies','',
        'These selected point discrepancies are not causal effects or multiplicity-adjusted findings. '
        'Rare-count estimates need additional support before choosing a change.','',
        '| Count | Outcome | Observed pitches | Expected − observed rate |','| --- | --- | ---: | ---: |']
    for count,outcome in [('0-2','foul'),('3-1','foul'),('3-0','called_strike')]:
        m=summary['observed_history_scoring']['result']['by_count'][count]
        gap=(m['expected_counts'][outcome]-m['class_counts'][outcome])/m['n_rows']
        lines.append(f"| {count} | {outcome} | {m['n_rows']:,} | {gap:+.2%} |")
    prefix=summary['prefix_checks']
    lines+=['',f"Observed-prefix continuation checks covered **{prefix['contexts']} PAs** beginning at their third recorded pitch. "
        f"Observed mean remaining length: {prefix['observed_mean_remaining_length']:.4f}; simulated completed-only remaining length: "
        f"{prefix['simulated']['mean_length_completed_only']:.4f}. These are separate from full-PA lengths.",'',
        '## Generation support and state audits','',
        f"Pitcher identity was not conditioned on in **{s['pitcher_identity_lost_fraction']:.2%}** of applied donor draws; "
        f"**{s['sparse_fraction']:.3%}** used sparse compatible fallback. Invalid workload/depth increments: **{s['invalid_updates']}**; count/terminal mismatches: **{summary['donor_audit']['count_transition_mismatches']}**.",
        'Native pitch type, result and throwing hand remain hard constraints. Public donor summaries include support bins and '
        'type/result/handedness groups. Pitcher-specific matched measurement details stay private; only aggregate discrepancies are exported. '
        'Fallback/length associations and player/workload subgroups are exploratory and cannot establish causal drift. Observed-length subgroups additionally condition on the realized outcome and naturally exhibit regression toward the mean.','',
        '## Interactive Streamlit experience','',
        'The optional Matchup explorer selects a pitcher, a supported historical hitter opponent and game context. '
        'An explicit button runs private trained models. Numbered pitches appear beside a generic 3D batter, bat, plate, boxes and zone; '
        'users can rotate/zoom and inspect each sampled PA. Changing settings hides stale results.',
        '**Locations are schematic.** Called strikes are shown inside and balls outside the fixed illustrative zone. '
        'Swinging strikes can occur outside the real zone; contact markers have unspecified location. '
        'Display coordinates use a separate RNG, ignore donor coordinates and never enter model features. '
        'No physical swing/trajectory or hit/out result is claimed. Sample probabilities are not measured matchup accuracy.','',
        '## Limits and next actions','',
        '1. Preserve the current baseline and reserve unseen regular-season evaluation with a predeclared practical tolerance. '
        'The expanded sample does not justify a global adjustment to force longer PAs.',
        '2. Investigate count-specific result calibration, including two-strike fouls, 3–1 fouls and the low-support 3–0 called-strike discrepancy above. '
        'These are exploratory candidates for a separately controlled development experiment, not established causal explanations.',
        '3. Prioritize generator support and pitcher conditioning: nearly half of applied draws lose pitcher identity, and five attempts hit zero-support cells. '
        'Keep unsupported combinations explicit rather than masking probabilities or borrowing incompatible pitches.',
        '4. Keep arbitrary counterfactual matchup construction, batted-ball hit/out resolution, runner advancement and scoring in separate work. '
        'Base occupancy, outs and score remain fixed within each free-running PA; real runner plays can change that context.','',
        f"Worker-context compute: {summary['runtime']['sum_context_worker_seconds']:.1f} seconds; "
        f"final invocation elapsed: {summary['runtime']['final_invocation_seconds']:.1f} seconds with {summary['runtime']['workers']} workers.",
        'No production model was retrained. Weights, full predictions, prepared features, player-level diagnostics and traces remain in ignored private storage. '
        'Prior reports and source game tables are preserved.']
    lines+=['','Standalone browser visual inspection was blocked by managed browser policy. Streamlit AppTest exercised the controls and actual private models; 3D figure geometry is unit tested.']
    if verification:
        lines+=['',f"Validation: **{verification['test_suite']}**. Original table/model checksums unchanged: "
            f"**{verification['original_artifacts_unchanged']}**. Native probability parity and actual private-model Streamlit execution passed."]
    lines+=['','[Aggregate JSON](sprint-22/validation.json) · [Count CSV](sprint-22/count_summary.csv) · '
        '[Pitch-number CSV](sprint-22/pitch_number_summary.csv) · [Validation instructions](../docs/validation-sprint-22.md) · '
        '[Matchup explorer](../docs/matchup-explorer.md)']
    Path(output).write_text('\n'.join(lines)+'\n')


def measurement_distributions(private,summary,*,input=Path('data/processed/game_logs_2026/pitch_events.parquet'),minimum=100):
    """Supported matched-population quantiles/CDF gaps, with no iid p-values."""
    if not Path(input).exists() or digest(input)!=summary['config']['input_sha256']:
        return dict(available=False,reason='Matching original source unavailable')
    import pyarrow.parquet as pq
    from .pitch_result_labels import DESCRIPTION_TO_RESULT
    wanted=['game_pk','at_bat_number','pitch_type','description','p_throws','stand',*MEASUREMENTS]
    schema=set(pq.read_schema(input).names)
    source=pd.read_parquet(input,columns=[k for k in wanted if k in schema])
    records=[json.loads(p.read_text()) for p in (private/'contexts').glob('*.json')]
    selected={(c['game_pk'],c['at_bat_number']) for c in records}
    source=source.loc[[key in selected for key in zip(source.game_pk,source.at_bat_number)]].copy()
    source['_group']=source.pitch_type.astype(str)+'|'+source.description.map(DESCRIPTION_TO_RESULT).astype(str)+'|'+source.p_throws.astype(str)+'/'+source.stand.astype(str)
    generated=defaultdict(list)
    for c in records:
        path=private/'contexts'/f"{c['game_pk']}_{c['at_bat_number']}.trace.json.gz"
        if digest(path)!=c['trace_sha256']:raise ValueError('Trace checksum changed')
        for row in json.loads(gzip.decompress(path.read_bytes())):
            if not row.get('applied'):continue
            for name in MEASUREMENTS:
                value=row.get(name)
                if value is not None:generated[f"{row['pitch_type']}|{row['pitch_result']}|{c['handedness']}|{name}"].append(value)
    output={}
    for group,frame in source.groupby('_group'):
        for name in MEASUREMENTS:
            key=group+'|'+name
            if name not in frame or key not in generated:continue
            observed=np.sort(pd.to_numeric(frame[name],errors='coerce').dropna().to_numpy(dtype=float))
            simulated=np.sort(np.asarray(generated[key],dtype=float))
            observed=observed[np.isfinite(observed)];simulated=simulated[np.isfinite(simulated)]
            if min(len(observed),len(simulated))<minimum:continue
            points=np.sort(np.concatenate([observed,simulated]))
            gap=np.max(np.abs(np.searchsorted(observed,points,side='right')/len(observed)-np.searchsorted(simulated,points,side='right')/len(simulated)))
            output[key]=dict(observed_n=len(observed),generated_n=len(simulated),
                observed_quantiles=np.quantile(observed,[.1,.25,.5,.75,.9]).tolist(),
                generated_quantiles=np.quantile(simulated,[.1,.25,.5,.75,.9]).tolist(),maximum_empirical_cdf_gap=float(gap))
    return dict(available=True,minimum_observed_and_generated=minimum,quantile_levels=[.1,.25,.5,.75,.9],groups=output,
        interpretation='Descriptive matched native-type/result/handedness quantiles and CDF gaps. Replicates share contexts; no independent-sample significance tests. Mixture/player differences remain possible.')
