"""Frozen-model validation with immutable selection, private checkpoints and resume."""
from __future__ import annotations
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .artifact_security import require_private_model_directory
from .pitch_model import evaluate_probabilities
from .pitch_result_labels import DESCRIPTION_TO_RESULT, engineer_pitch_result_labels
from .simulation_runner import TrainedSimulationWorkspace, _json_value
from .simulation_validation import validation_cohort
from .validation_metrics import trace_statistics, combine_statistics, distribution_report, paired_intervals, MEASUREMENTS

_WORKSPACE = _GROUPS = None


def digest(path):
    sha=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): sha.update(block)
    return sha.hexdigest()


def write_json(path,value):
    path=Path(path); temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(_json_value(value),allow_nan=False,sort_keys=True)+'\n')
    temporary.replace(path)


def context_seed(seed, game, pa, *, prefix=False):
    """Stable keyed streams independent of job ordering, batching and resume."""
    return int(np.random.SeedSequence([int(seed),int(game),int(pa),int(prefix)]).generate_state(1)[0])


def _initialize(input):
    global _WORKSPACE,_GROUPS
    events=pd.read_parquet(input)
    _WORKSPACE=TrainedSimulationWorkspace.from_events(events)
    # Read-only thread choice changes computation resources, not fitted parameters.
    from dataclasses import replace
    _WORKSPACE.selection=replace(_WORKSPACE.selection,inference_threads=1)
    _WORKSPACE.result=replace(_WORKSPACE.result,inference_threads=1)
    september=events.loc[pd.to_datetime(events.game_date).ge('2026-09-01') & pd.to_datetime(events.game_date).lt('2026-10-01')]
    _GROUPS={tuple(map(int,key)):g.sort_values('pitch_number') for key,g in september.groupby(['game_pk','at_bat_number'])}


def observed_rows(frame, outcome):
    records=[]; items=list(frame.to_dict('records'))
    for i,row in enumerate(items):
        terminal=outcome if i==len(items)-1 else None
        following=items[i+1] if not terminal else row
        records.append(dict(replicate=0,step=i+1,applied=True,pre_balls=int(row['balls']),pre_strikes=int(row['strikes']),
            post_balls=int(following['balls']),post_strikes=int(following['strikes']),
            pitch_result=DESCRIPTION_TO_RESULT[row['description']],pitch_type=row['pitch_type'],terminal_event=terminal,
            **{k:float(row[k]) if pd.notna(row[k]) else None for k in MEASUREMENTS}))
    return records


def _run_context(task):
    row,config,output=task; started=time.monotonic()
    game,pa=int(row['game_pk']),int(row['at_bat_number']); key=(game,pa,int(row['starting_pitch_number']))
    historical=_GROUPS[(game,pa)]
    seed=context_seed(config['seed'],game,pa)
    batch=_WORKSPACE.simulate(key,n=config['replicates'],seed=seed,max_events=config['max_events'])
    traces=batch.traces.copy()
    # Full nested trace remains private; compression bounds output overhead.
    trace_path=Path(output)/f'{game}_{pa}.trace.json.gz'
    traces.to_json(trace_path,orient='records',compression='gzip')
    result=dict(game_pk=game,at_bat_number=pa,pitcher=int(row['pitcher']),batter=int(row['batter']),
        handedness=f"{row['p_throws']}/{row['stand']}",game_date=str(row['game_date']),
        observed=trace_statistics(observed_rows(historical,row['comparison_outcome']),1),
        simulated=trace_statistics(traces.to_dict('records'),config['replicates']),
        statuses=batch.summary['status_counts'],failure_reasons=batch.summary['failure_error_type_counts'],
        trace_sha256=digest(trace_path),scoring={},prefix=None)
    feature_frames={'selection':[],'result':[]}; y1=[]; y2=[]; counts=[]; pitch_numbers=[]
    try:
        for event in historical.itertuples():
            provider,state=_WORKSPACE.store.from_observed_query((game,pa,int(event.pitch_number)))
            feature_frames['selection'].append(provider.selection_features(state))
            feature_frames['result'].append(provider.result_features(state,str(event.pitch_type)))
            taxonomy=_WORKSPACE.selection.model.manifest['taxonomy']['mapping']
            y1.append(taxonomy.get(str(event.pitch_type),'OTHER'));y2.append(DESCRIPTION_TO_RESULT[event.description])
            counts.append(f'{state.balls}-{state.strikes}');pitch_numbers.append(int(event.pitch_number))
        for name,labels in [('selection',y1),('result',y2)]:
            adapter=getattr(_WORKSPACE,name)
            p=adapter.predict_proba(pd.concat(feature_frames[name],ignore_index=True))
            result['scoring'][name]=dict(y=labels,probabilities=p.to_numpy().tolist(),counts=counts,pitch_numbers=pitch_numbers)
    except (ValueError,RuntimeError) as exc:
        result['scoring_error']=str(exc)
    if row['prefix_selected'] and len(historical)>=3:
        event=historical.iloc[2]
        prefix=_WORKSPACE.simulate((game,pa,int(event.pitch_number)),n=config['replicates'],
            seed=context_seed(config['seed'],game,pa,prefix=True),max_events=config['max_events'])
        prefix_path=Path(output)/f'{game}_{pa}.prefix.trace.json.gz'
        prefix.traces.to_json(prefix_path,orient='records',compression='gzip')
        result['prefix']=dict(observed_remaining_length=len(historical)-2,
            starting_count=f'{int(event.balls)}-{int(event.strikes)}',
            simulated=trace_statistics(prefix.traces.to_dict('records'),config['replicates']),
            trace_sha256=digest(prefix_path))
    result['elapsed_seconds']=time.monotonic()-started
    record=Path(output)/f'{game}_{pa}.json';write_json(record,result)
    record.with_suffix('.sha256').write_text(digest(record))
    return result


def population(frame):
    def concentration(column):
        counts=frame[column].value_counts(); n=len(frame)
        return dict(distinct=len(counts),largest_share=float(counts.iloc[0]/n) if n else None,
                    top_ten_share=float(counts.head(10).sum()/n) if n else None)
    return dict(pas=len(frame),pitchers=concentration('pitcher'),hitters=concentration('batter'),
        matchups=int(frame[['pitcher','batter']].drop_duplicates().shape[0]),games=int(frame.game_pk.nunique()),
        dates=int(frame.game_date.nunique()),handedness=dict((frame.p_throws.astype(str)+'/'+frame.stand.astype(str)).value_counts().items()))


def _scoring_report(contexts,workspace):
    output={}
    for name in ['selection','result']:
        records=[c['scoring'][name] for c in contexts if name in c['scoring']]
        if not records:
            output[name]={'unavailable':True};continue
        y=np.concatenate([r['y'] for r in records]);p=np.concatenate([r['probabilities'] for r in records])
        counts=np.concatenate([r['counts'] for r in records]);numbers=np.concatenate([r['pitch_numbers'] for r in records])
        classes=list(getattr(workspace,name).classes)
        def score(mask):
            metrics,top,calibration=evaluate_probabilities(y[mask],p[mask],classes)
            metrics['expected_counts']={k:float(p[mask,i].sum()) for i,k in enumerate(classes)}
            metrics['small_sample']=int(mask.sum())<100
            return metrics,top,calibration
        metrics,top,calibration=score(np.ones(len(y),dtype=bool))
        metrics['top_calibration']=top.replace({np.nan:None}).to_dict('records')
        metrics['classwise_calibration']=calibration.replace({np.nan:None}).to_dict('records')
        metrics['by_count']={str(k):score(counts==k)[0] for k in sorted(set(counts))}
        metrics['by_pitch_number']={str(k):score(numbers==k)[0] for k in sorted(set(numbers))}
        metrics['scored_contexts']=len(records)
        output[name]=metrics
    return output


def _measurement_comparison(contexts):
    """Publish supported aggregate pitch/result groups; pitcher detail remains private."""
    combined={side:combine_statistics([c[side] for c in contexts]) for side in ['observed','simulated']}
    rows=[]
    for key,obs in combined['observed']['moments'].items():
        sim=combined['simulated']['moments'].get(key)
        if not sim or min(obs[0],sim[0])<100:continue
        def stats(x):return dict(n=x[0],mean=x[1]/x[0],std=float(np.sqrt(max(0,x[2]/x[0]-(x[1]/x[0])**2))))
        rows.append(dict(group=key,observed=stats(obs),generated=stats(sim)))
    # Compare each pitcher's matched mixture as a diagnostic; no identities exported.
    pitcher_rows=[]
    for pitcher in sorted(set(c['pitcher'] for c in contexts)):
        group=[c for c in contexts if c['pitcher']==pitcher]
        for row in _group_measurements(group):pitcher_rows.append(row)
    return dict(supported_native_type_result_measurements=rows,
        pitcher_specific_comparisons=len(pitcher_rows),
        pitcher_specific_mean_absolute_difference={name:float(np.mean([r['difference'] for r in pitcher_rows if r['measurement']==name]))
            for name in MEASUREMENTS if any(r['measurement']==name for r in pitcher_rows)},
        minimum_observed_support=20,
        interpretation='Descriptive differences; outcome/type mixtures and selection differ. Associations do not establish causal drift.')


def _group_measurements(contexts):
    output=[]
    for name in MEASUREMENTS:
        sides=[]
        for side in ['observed','simulated']:
            vals=[v for c in contexts for k,v in c[side]['moments'].items() if k.endswith('|'+name)]
            sides.append(np.sum(vals,axis=0) if vals else np.array([0.,0.,0.]))
        o,s=sides
        if min(o[0],s[0])>=20:output.append(dict(measurement=name,difference=abs(s[1]/s[0]-o[1]/o[0])))
    return output


def aggregate(contexts,workspace):
    o=distribution_report(combine_statistics([c['observed'] for c in contexts]));s=distribution_report(combine_statistics([c['simulated'] for c in contexts]))
    prefixes=[c['prefix'] for c in contexts if c['prefix']]
    statuses=Counter();reasons=Counter()
    for c in contexts:statuses.update(c['statuses']);reasons.update(c['failure_reasons'])
    groups={}
    for kind,fn in [('handedness',lambda c:c['handedness']),
                    ('fallback_exposure',lambda c:'high' if c['simulated']['pitcher_unconditioned']/max(1,c['simulated']['applied'])>=.5 else 'low'),
                    ('observed_length',lambda c:'short_1_2' if c['observed']['completed_lengths'][0]<=2 else 'long_7_plus' if c['observed']['completed_lengths'][0]>=7 else 'middle_3_6')]:
        groups[kind]={}
        for label in sorted(set(fn(c) for c in contexts)):
            subset=[c for c in contexts if fn(c)==label]
            groups[kind][label]=dict(contexts=len(subset),small_sample=len(subset)<100,
                observed=distribution_report(combine_statistics([c['observed'] for c in subset])),
                simulated=distribution_report(combine_statistics([c['simulated'] for c in subset])))
    return dict(observed=o,simulated=s,status_counts=dict(statuses),failure_reasons=dict(reasons),
        primary_paired_intervals=paired_intervals(contexts),
        observed_history_scoring=_scoring_report(contexts,workspace),
        generated_measurements=_measurement_comparison(contexts),exploratory_groups=groups,
        prefix_checks=dict(contexts=len(prefixes),observed_mean_remaining_length=float(np.mean([p['observed_remaining_length'] for p in prefixes])) if prefixes else None,
            simulated=distribution_report(combine_statistics([p['simulated'] for p in prefixes])) if prefixes else None))


def run_expanded_validation(input,pa_input,output,*,n_contexts=3000,replicates=10,seed=20261126,
                            max_events=100,workers=3,resume=False,batch_size=50,limit=None):
    if min(n_contexts,replicates,max_events,workers,batch_size)<1:raise ValueError('Positive execution limits required')
    output=require_private_model_directory(output);output.mkdir(parents=True,exist_ok=True)
    config=dict(format_version=1,contexts=n_contexts,replicates=replicates,seed=seed,max_events=max_events,
        input_sha256=digest(input),pa_sha256=digest(pa_input),policy='sprint21_unchanged_min_support_20',
        primary_checks=['mean_length_completed_only','two_pitch_frequency','reach_pitch_survival'],
        model_hashes={name:digest(Path('data/models')/name/'model.cbm') for name in ['pitch_selection_catboost','pitch_result_catboost_2026_v1']},
        implementation_hashes={name:digest(Path(__file__).parent/name) for name in ['expanded_validation.py','validation_metrics.py','simulation_runner.py','simulator.py','feature_history.py','conditional_generation.py']})
    manifest=output/'config.json'
    if manifest.exists():
        if not resume:raise ValueError('Existing run requires --resume; artifacts preserved')
        if json.loads(manifest.read_text())!=config:raise ValueError('Resume configuration/input/model/implementation mismatch')
    elif any(output.iterdir()):raise ValueError('Unrecognized nonempty output directory')
    else:write_json(manifest,config)
    started=time.monotonic();events=pd.read_parquet(input);pa=pd.read_parquet(pa_input)
    cohort=validation_cohort(events,pa)
    if n_contexts>len(cohort):raise ValueError(f'Only {len(cohort)} eligible PAs')
    selected=output/'selected_contexts.parquet'
    if not selected.exists():
        chosen=cohort.sample(n=n_contexts,random_state=seed).sort_values(['game_date','game_pk','at_bat_number']).reset_index(drop=True)
        chosen['prefix_selected']=np.arange(len(chosen))%10==0
        chosen.to_parquet(selected,index=False)
        (output/'selection.sha256').write_text(digest(selected))
    if digest(selected)!=(output/'selection.sha256').read_text():raise ValueError('Selected cohort checksum changed')
    chosen=pd.read_parquet(selected)
    checkpoint=output/'contexts';checkpoint.mkdir(exist_ok=True)
    contexts=[];tasks=[]
    for row in chosen.to_dict('records'):
        stem=f"{int(row['game_pk'])}_{int(row['at_bat_number'])}";path=checkpoint/f'{stem}.json'
        if path.exists() and path.with_suffix('.sha256').exists():
            if digest(path)!=path.with_suffix('.sha256').read_text():raise ValueError('Checkpoint hash mismatch')
            record=json.loads(path.read_text())
            if digest(checkpoint/f'{stem}.trace.json.gz')!=record['trace_sha256']:raise ValueError('Private trace checksum mismatch')
            if record['prefix'] and digest(checkpoint/f'{stem}.prefix.trace.json.gz')!=record['prefix']['trace_sha256']:raise ValueError('Prefix trace checksum mismatch')
            contexts.append(record)
        else:tasks.append((row,config,str(checkpoint)))
    if limit is not None:tasks=tasks[:limit]
    print(f'Frozen sample {len(chosen)} / eligible {len(cohort)}; restored {len(contexts)}; executing {len(tasks)} contexts with {workers} workers',flush=True)
    original_completed=len(contexts)
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),initializer=_initialize,initargs=(str(input),)) as pool:
        # Bounded submission prevents full-run futures/trace memory accumulation.
        for start in range(0,len(tasks),batch_size):
            pending=[pool.submit(_run_context,task) for task in tasks[start:start+batch_size]]
            for future in as_completed(pending):contexts.append(future.result())
            elapsed=time.monotonic()-started
            print(f'Checkpointed {len(contexts)}/{n_contexts}; new contexts/sec={(len(contexts)-original_completed)/elapsed:.3f}; elapsed={elapsed:.1f}s',flush=True)
            write_json(output/'progress.json',dict(completed_contexts=len(contexts),target=n_contexts,elapsed_seconds=elapsed))
    # Canonical aggregation order makes reports independent of process completion order.
    contexts.sort(key=lambda c:(c['game_date'],c['game_pk'],c['at_bat_number']))
    if len(contexts)<n_contexts:
        return dict(complete=False,completed_contexts=len(contexts),target=n_contexts,elapsed_seconds=time.monotonic()-started,
            projected_total_compute_seconds=sum(c['elapsed_seconds'] for c in contexts)/max(1,len(contexts))/workers*n_contexts,
            startup_and_shutdown_included_in_elapsed=True)
    workspace=TrainedSimulationWorkspace.from_events(events)
    summary=aggregate(contexts,workspace)
    september=pa.loc[pd.to_datetime(pa.game_date).ge('2026-09-01') & pd.to_datetime(pa.game_date).lt('2026-10-01')]
    labels=engineer_pitch_result_labels(events)
    exclusion_counts={};remaining=september.copy()
    for flag in ['sequence_complete','stable_matchup','outcome_eligible','starts_at_zero_count']:
        accepted=remaining[flag].fillna(False).astype(bool)
        exclusion_counts[flag]=int((~accepted).sum());remaining=remaining.loc[accepted]
    exclusion_counts['excluded_pitch_labels_or_unmapped_terminal']=len(remaining)-len(cohort)
    summary.update(format_version=1,kind='sprint22_frozen_expanded_reused_diagnostic',fresh_test=False,
        config=config,selected_population=population(chosen),eligible_population=population(cohort),
        coverage=dict(sequential_exclusion_reasons=exclusion_counts,september_pas=len(september),eligible=len(cohort),excluded=len(september)-len(cohort),selected=n_contexts,
            exclusion_flags_overlapping={flag:int((~september[flag].fillna(False).astype(bool)).sum()) for flag in ['sequence_complete','stable_matchup','outcome_eligible','starts_at_zero_count']},
            source_pitch_exclusion_reasons=labels.loc[pd.to_datetime(events.game_date).ge('2026-09-01') & pd.to_datetime(events.game_date).lt('2026-10-01'),'exclusion_reason'].value_counts().to_dict()),
        scoring_error_contexts=sum('scoring_error' in c for c in contexts),
        runtime=dict(final_invocation_seconds=time.monotonic()-started,sum_context_worker_seconds=sum(c['elapsed_seconds'] for c in contexts),workers=workers),
        interpretation=['September reused diagnostic, not fresh final evaluation.',
            'Each historical PA has equal weight; its replicates collectively have that weight.',
            'Failures/caps retain missing mass; length quantiles are completed-only.',
            'Observed-history forecasts, actual-pitch result forecasts, and free-running paths condition on different information; differences are not causal attribution.',
            'Subgroups and donor associations are exploratory. An interval spanning zero is not proof of equivalence.',
            'Future evaluation must use a locked later unseen acquisition before results are examined; September cannot become untouched again.'])
    write_json(output/'aggregate.json',summary)
    return summary


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--pa-input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--contexts',type=int,default=3000)
    p.add_argument('--replicates',type=int,default=10);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--seed',type=int,default=20261126);p.add_argument('--batch-size',type=int,default=50)
    p.add_argument('--max-events',type=int,default=100);p.add_argument('--resume',action='store_true')
    p.add_argument('--limit',type=int,help='Checkpoint a benchmark subset of the fixed full sample')
    args=p.parse_args();kwargs=vars(args);kwargs['n_contexts']=kwargs.pop('contexts')
    result=run_expanded_validation(**kwargs)
    print(json.dumps({k:v for k,v in result.items() if k in ['complete','completed_contexts','target','elapsed_seconds','projected_total_compute_seconds','selected_population','runtime']},indent=2),flush=True)

if __name__=='__main__':main()
