"""Bounded first-known-meeting diagnostics and frozen-baseline parity checks."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .artifact_security import require_private_model_directory
from .custom_matchup import MatchupRequest, observed_context_request
from .expanded_validation import digest, observed_rows, write_json, context_seed
from .feature_history import _physical, _type_labels
from .pitch_model import evaluate_probabilities
from .pitch_result_labels import DESCRIPTION_TO_RESULT, engineer_pitch_result_labels
from .player_catalog import PlayerCatalog
from .simulation_runner import TrainedSimulationWorkspace, simulate_context, _DatedDetails, save_simulation_batch
from .simulation_validation import validation_cohort
from .validation_metrics import trace_statistics, combine_statistics, distribution_report, paired_intervals

BASELINE_COMMIT = '8bdad8c'


def first_known_meeting_cohort(events, pa):
    """Earliest PA per pair in available official-date records, not lifetime firsts.

    First encounters are determined before applying PA quality exclusions. A
    pair spanning multiple games on its earliest official date is conservatively
    excluded: numeric game IDs do not establish within-day chronology.
    """
    frame = events.copy(deep=False)
    dates = pd.to_datetime(frame.game_date)
    first = dates.groupby([frame.pitcher, frame.batter]).transform('min')
    earliest = frame.loc[dates.eq(first)].copy()
    game_counts = earliest.groupby(['pitcher','batter']).game_pk.transform('nunique')
    ambiguous_pairs = earliest.loc[game_counts.gt(1), ['pitcher','batter']].drop_duplicates()
    earliest = earliest.loc[game_counts.eq(1)].sort_values(['game_date','game_pk','at_bat_number','pitch_number'])
    first_rows = earliest.drop_duplicates(['pitcher','batter'])
    known_keys = pd.MultiIndex.from_frame(first_rows[['game_pk','at_bat_number','pitcher','batter']])
    cohort = validation_cohort(events,pa)
    keys = pd.MultiIndex.from_frame(cohort[['game_pk','at_bat_number','pitcher','batter']])
    result = cohort.loc[keys.isin(known_keys)].copy()
    return result, dict(eligible_september_pas=len(cohort),first_known_meeting_pas=len(result),
        ambiguous_first_date_pairs_all_dates=len(ambiguous_pairs),
        interpretation='First meeting in available official-date records only; no lifetime head-to-head claim.')


def _compare_features(left, right):
    if list(left) != list(right) or left.dtypes.astype(str).tolist() != right.dtypes.astype(str).tolist():
        raise AssertionError('Frozen feature schema/order/dtype changed')
    maximum = 0.
    for name in left:
        if left[name].dtype == object:
            if left[name].tolist() != right[name].tolist():
                raise AssertionError(f'Categorical feature mismatch: {name}')
        else:
            a,b = left[name].to_numpy(float),right[name].to_numpy(float)
            if not np.array_equal(np.isnan(a),np.isnan(b)):
                raise AssertionError(f'Missingness mismatch: {name}')
            finite = np.isfinite(a)&np.isfinite(b)
            if finite.any():maximum=max(maximum,float(np.max(np.abs(a[finite]-b[finite]))))
    if maximum != 0:
        raise AssertionError(f'Numeric feature mismatch: {maximum}')
    return maximum


def _baseline_store(events, workspace, output):
    # Preserve the exact previous serving implementation privately for comparison.
    try:
        raw = subprocess.check_output(['git','show',f'{BASELINE_COMMIT}:src/mlb_at_bat/feature_history.py'],stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        raise ValueError('Sprint 2.2 baseline commit unavailable locally; fetch repository history before running exact regression checks') from exc
    path = output/'sprint22_feature_history.py';path.write_bytes(raw)
    name = 'mlb_at_bat._sprint22_reference_history'
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module.FeatureHistoryStore(events,workspace.selection.model.manifest,workspace.result.model.manifest),digest(path)


def regression_and_parity(events, pa, workspace, catalog, output, *, seed, queries=60, regression=20, n=5):
    baseline, baseline_sha = _baseline_store(events,workspace,output)
    service = workspace.matchup_service(catalog)
    cohort = validation_cohort(events,pa)
    chosen = cohort.sample(n=min(queries,len(cohort)),random_state=seed).sort_values(['game_date','game_pk','at_bat_number'])
    feature_queries = probability_queries = equivalent_runs = 0
    unsupported = Counter();records=[]
    for index, row in enumerate(chosen.itertuples()):
        historical = events.loc[events.game_pk.eq(row.game_pk)&events.at_bat_number.eq(row.at_bat_number)].sort_values('pitch_number')
        positions = [int(row.starting_pitch_number)]
        if len(historical)>=3:positions.append(int(historical.iloc[2].pitch_number))
        for pitch in positions:
            key = (int(row.game_pk),int(row.at_bat_number),pitch)
            old,old_state=baseline.from_observed_query(key)
            observed,observed_state=workspace.store.from_observed_query(key)
            native = str(historical.loc[historical.pitch_number.eq(pitch),'pitch_type'].iloc[0])
            for method,args in [('selection_features',()),('result_features',(native,))]:
                _compare_features(getattr(old,method)(old_state,*args),getattr(observed,method)(observed_state,*args))
            request,history=observed_context_request(workspace.store,key)
            try:
                custom,state=service.prepare(request,game_history=history)
            except ValueError as exc:
                unsupported[_reason(exc)]+=1
                continue
            for adapter,method,args in [(workspace.selection,'selection_features',()),(workspace.result,'result_features',(native,))]:
                left=getattr(old,method)(old_state,*args);right=getattr(custom,method)(state,*args)
                _compare_features(left,right)
                p=adapter.predict_proba(left);q=adapter.predict_proba(right)
                np.testing.assert_array_equal(p.to_numpy(),q.to_numpy())
                feature_queries+=1;probability_queries+=1
            if pitch==positions[0] and index<regression:
                run_seed=context_seed(seed,int(row.game_pk),int(row.at_bat_number))
                reference=simulate_context(workspace.selection,workspace.result,old,_DatedDetails(workspace.details,old.query_date),old_state,
                    n=n,seed=run_seed,max_events=100,mode='trained_models')
                current=workspace.simulate(key,n=n,seed=run_seed)
                constructed=workspace.simulate_matchup(request,catalog,game_history=history,n=n,seed=run_seed)
                pd.testing.assert_frame_equal(reference.traces,current.traces)
                pd.testing.assert_frame_equal(reference.traces,constructed.traces)
                equivalent_runs+=1
                records.append(dict(key=key,seed=run_seed,status_counts=constructed.summary['status_counts']))
    write_json(output/'private_regression_contexts.json',records)
    return dict(previous_serving_commit=BASELINE_COMMIT,reference_source_sha256=baseline_sha,
        selected_pa_contexts=len(chosen),compared_model_feature_rows=feature_queries,compared_probability_rows=probability_queries,
        maximum_numeric_difference=0.,maximum_probability_difference=0.,categorical_mismatches=0,
        unsupported_query_reasons=dict(unsupported),exact_trace_regression_contexts=equivalent_runs,
        regression_replicates_per_context=n,feature_parity_is_not_predictive_accuracy=True)


def _reason(exc):
    text=str(exc)
    if 'metadata' in text:return 'verified_metadata_unavailable_or_incompatible'
    if 'pre-date' in text:return 'insufficient_pre_date_history'
    if 'throwing hand' in text:return 'throwing_hand_conflict'
    if 'batting side' in text or 'hitter/batting' in text:return 'batting_side_conflict'
    if 'prefix' in text:return 'incompatible_observed_prefix'
    if 'workload' in text:return 'incompatible_game_workload'
    return type(exc).__name__


def _score(labels, probabilities, classes, games):
    y=np.asarray(labels,dtype=str);p=np.asarray(probabilities,dtype=float)
    metrics,top,classwise=evaluate_probabilities(y,p,classes)
    metrics['expected_counts']={c:float(p[:,i].sum()) for i,c in enumerate(classes)}
    metrics['top_calibration']=top.replace({np.nan:None}).to_dict('records')
    metrics['classwise_calibration']=classwise.replace({np.nan:None}).to_dict('records')
    target=np.array([list(classes).index(x) for x in y]);onehot=np.eye(len(classes))[target]
    contributions=np.column_stack([-np.log(np.clip(p[np.arange(len(p)),target],1e-15,1)),
        np.square(p-onehot).sum(1),p.argmax(1)==target])
    games=np.asarray(games);unique=np.unique(games)
    sums=np.array([contributions[games==g].sum(0) for g in unique]);counts=np.array([(games==g).sum() for g in unique])
    rng=np.random.default_rng(20261201);draws=[]
    for _ in range(500):
        ix=rng.integers(0,len(unique),len(unique));draws.append(sums[ix].sum(0)/counts[ix].sum())
    intervals=np.quantile(draws,[.025,.975],axis=0)
    metrics['game_cluster_95_intervals']={name:intervals[:,i].tolist() for i,name in enumerate(['multiclass_log_loss','multiclass_brier','accuracy'])}
    return metrics


def run_matchup_validation(input,pa_input,catalog_path,output,*,contexts=200,replicates=10,seed=20261201,report_output=None):
    if min(contexts,replicates)<1:raise ValueError('Positive bounded context/replicate limits required')
    output=require_private_model_directory(output)
    if output.exists() and any(output.iterdir()):raise ValueError('Preserve existing validation runs; choose a new private directory')
    if report_output and Path(report_output).exists():raise ValueError('Existing public report is preserved')
    output.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    catalog=PlayerCatalog.load(catalog_path)
    events=pd.read_parquet(input);pa=pd.read_parquet(pa_input)
    print('Loading existing native models, observed history, and unchanged training-only donors',flush=True)
    workspace=TrainedSimulationWorkspace.from_events(events)
    workspace.selection=replace(workspace.selection,inference_threads=1)
    workspace.result=replace(workspace.result,inference_threads=1)
    service=workspace.matchup_service(catalog)
    plan=dict(seed=seed,requested_contexts=contexts,replicates=replicates,
        source_sha256=digest(input),pa_sha256=digest(pa_input),catalog_sha256=digest(catalog_path),
        model_hashes={name:a.model.manifest['model_sha256'] for name,a in [('selection',workspace.selection),('result',workspace.result)]},
        initialization='fresh independent scenarios for smoke; genuine prior-game/PA evidence for historical evaluation',
        first_meeting_definition='earliest observed PA per pair in available official-date source records; not lifetime first')
    write_json(output/'configuration.json',plan)
    print('Checking exact Sprint 2.2 serving/features/probabilities and rolling traces',flush=True)
    parity=regression_and_parity(events,pa,workspace,catalog,output,seed=seed)
    write_json(output/'parity.json',parity)
    print(f"Parity complete: {parity['compared_probability_rows']} probability rows; {parity['exact_trace_regression_contexts']} trace contexts",flush=True)
    # Independent supported players that never meet anywhere in this available source.
    last_date=workspace.store._frame.game_date.max()
    cutoff=(last_date.date()+__import__('datetime').timedelta(days=1)).isoformat()
    choices=service.supported_players(cutoff)
    seen=set(zip(map(int,events.pitcher),map(int,events.batter)))
    pair=next(((p['player_id'],b['player_id']) for p in choices['pitchers'] for b in choices['hitters']
        if p['player_id']!=b['player_id'] and (p['player_id'],b['player_id']) not in seen),None)
    if pair is None:raise ValueError('No supported unseen pair available for actual smoke test')
    request=MatchupRequest(*pair,cutoff)
    smoke=workspace.simulate_matchup(request,catalog,n=100,seed=seed)
    repeat=workspace.simulate_matchup(request,catalog,n=100,seed=seed)
    pd.testing.assert_frame_equal(smoke.traces,repeat.traces)
    save_simulation_batch(smoke,output/'independent_pair_smoke')
    scenario=replace(request,occupied_bases=(True,False,True),inning=7,inning_half='Bot',outs=2,pitcher_score_lead=-2)
    altered=workspace.simulate_matchup(scenario,catalog,n=100,seed=seed)
    save_simulation_batch(altered,output/'occupied_bases_smoke')
    smoke_report=dict(pair_never_meets_in_available_source=True,replicates=100,completed=smoke.summary['completed_replicates'],
        occupied_scenario_completed=altered.summary['completed_replicates'],same_seed_trace_exact=True,
        models_loaded=True,observed_matchup_required=False,private_results_only=True)
    candidate,coverage=first_known_meeting_cohort(events,pa)
    # Support pre-screen uses only each player's first eligible observation date.
    m1first=events.loc[_type_labels(events,workspace.selection.model.manifest).notna()&_physical(events)].groupby('pitcher').game_date.min()
    m2first=events.loc[engineer_pitch_result_labels(events).result_eligible].groupby('batter').game_date.min()
    eligible=(pd.to_datetime(candidate.game_date).gt(candidate.pitcher.map(m1first)) &
              pd.to_datetime(candidate.game_date).gt(candidate.batter.map(m2first)) &
              candidate.pitcher.isin(catalog.players) & candidate.batter.isin(catalog.players))
    coverage['excluded_missing_prior_history_or_verified_identity']=int((~eligible).sum())
    candidate=candidate.loc[eligible]
    coverage['supported_candidate_pas']=len(candidate)
    if candidate.empty:raise ValueError('No supported first-known-meeting evaluation cohort')
    chosen=candidate.sample(n=min(contexts,len(candidate)),random_state=seed).sort_values(['game_date','game_pk','at_bat_number'])
    chosen.to_parquet(output/'first_meeting_contexts.parquet',index=False)
    print(f'Fixed first-known-meeting sample: {len(chosen)} contexts / {len(candidate)} supported candidates',flush=True)
    selected_index=pd.MultiIndex.from_frame(chosen[['game_pk','at_bat_number']])
    selected_events=events.loc[pd.MultiIndex.from_frame(events[['game_pk','at_bat_number']]).isin(selected_index)]
    groups={key:frame.sort_values('pitch_number') for key,frame in selected_events.groupby(['game_pk','at_bat_number'],sort=False)}
    scored={'selection':dict(y=[],p=[],games=[]),'result':dict(y=[],p=[],games=[])}
    context_results=[];excluded=Counter();statuses=Counter();failures=Counter()
    for i,row in enumerate(chosen.itertuples()):
        game,atbat=int(row.game_pk),int(row.at_bat_number);frame=groups[game,atbat]
        local={'selection':dict(y=[],p=[],games=[]),'result':dict(y=[],p=[],games=[])}
        try:
            for event in frame.itertuples():
                req,history=observed_context_request(workspace.store,(game,atbat,int(event.pitch_number)))
                provider,state=service.prepare(req,game_history=history)
                label=workspace.selection.model.manifest['taxonomy']['mapping'].get(str(event.pitch_type),'OTHER')
                for name,target,features in [('selection',label,provider.selection_features(state)),
                    ('result',DESCRIPTION_TO_RESULT[event.description],provider.result_features(state,str(event.pitch_type)))]:
                    probability=getattr(workspace,name).predict_proba(features).iloc[0].tolist()
                    local[name]['y'].append(target);local[name]['p'].append(probability);local[name]['games'].append(game)
            first_req,first_history=observed_context_request(workspace.store,(game,atbat,int(row.starting_pitch_number)))
            batch=workspace.simulate_matchup(first_req,catalog,game_history=first_history,n=replicates,
                seed=context_seed(seed,game,atbat))
        except ValueError as exc:
            excluded[_reason(exc)]+=1
            write_json(output/f'excluded_{i:03}.json',dict(game_pk=game,at_bat_number=atbat,error=str(exc)))
            continue
        for name in scored:
            for column in ['y','p','games']:scored[name][column].extend(local[name][column])
        for record in [local]:write_json(output/f'prediction_rows_{i:03}.json',record)
        batch.traces.to_json(output/f'first_meeting_{i:03}.trace.json.gz',orient='records',compression='gzip')
        statuses.update(batch.summary['status_counts']);failures.update(batch.summary['failure_error_type_counts'])
        context_results.append(dict(game_pk=game,observed=trace_statistics(observed_rows(frame,row.comparison_outcome),1),
            simulated=trace_statistics(batch.traces.to_dict('records'),replicates)))
        if (i+1)%20==0 or i+1==len(chosen):print(f'First-meeting diagnostic: {i+1}/{len(chosen)} contexts; supported {len(context_results)}',flush=True)
    write_json(output/'context_results.json',context_results)
    if not context_results:raise ValueError('All first-meeting contexts were unsupported; see private exclusion records')
    report=dict(format_version=1,kind='sprint23_constructed_matchup_validation',fresh_test=False,
        protocol=plan,parity=parity,independent_pair_smoke=smoke_report,
        first_meeting_coverage={**coverage,'selected_contexts':len(chosen),'evaluated_contexts':len(context_results),
            'post_selection_exclusion_reasons':dict(excluded),'distinct_evaluated_games':len(set(c['game_pk'] for c in context_results))},
        first_meeting_scoring={name:_score(values['y'],values['p'],list(getattr(workspace,name).classes),values['games']) for name,values in scored.items()},
        first_meeting_simulation={name:distribution_report(combine_statistics([c[name] for c in context_results])) for name in ['observed','simulated']},
        paired_discrepancy_intervals=paired_intervals(context_results,seed=seed),
        status_counts=dict(statuses),failure_reasons=dict(failures),elapsed_seconds=time.monotonic()-started,
        limitations=['September reused diagnostic; not a fresh test or evidence of accuracy for an unobserved hypothetical outcome.',
            'First known meeting in available official-date records, not lifetime first; history before source start is unavailable.',
            'Actual-pitch Model 2 scoring conditions on the observed pitch type; free-running simulation samples it.',
            'Historical evaluation supplies genuine prior-game and PA history; independent fresh scenarios assume zero current-game workload.',
            'Verified catalog contains current identity traits, not a point-in-time historical trait registry. Historical side is supplied for replay when compatible.',
            'Balls in play remain unresolved; bases/outs/score are fixed within a simulated PA.',
            'Unsupported native/result donors can fail; no probability masking or opposite-arm/type borrowing is added.'])
    write_json(output/'aggregate.json',report)
    if report_output:
        path=Path(report_output);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    return report


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--pa-input',type=Path,required=True)
    p.add_argument('--catalog',type=Path,default=Path('data/models/player_catalog_2026_v1/catalog.json'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--contexts',type=int,default=200)
    p.add_argument('--replicates',type=int,default=10);p.add_argument('--seed',type=int,default=20261201)
    p.add_argument('--report-output',type=Path)
    a=p.parse_args();report=run_matchup_validation(a.input,a.pa_input,a.catalog,a.output,contexts=a.contexts,replicates=a.replicates,seed=a.seed,report_output=a.report_output)
    print(json.dumps({key:report[key] for key in ['parity','independent_pair_smoke','first_meeting_coverage','status_counts','elapsed_seconds']},indent=2))

if __name__=='__main__':main()
