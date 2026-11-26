import gzip
import json
from pathlib import Path
import pytest
from mlb_at_bat.expanded_validation import write_json,digest
from mlb_at_bat.validation_metrics import trace_statistics
from mlb_at_bat.validation_reporting import donor_audit,survival_intervals,render_figures


def test_donor_audit_exports_supported_groups_without_player_identifiers(tmp_path):
    folder=tmp_path/'contexts';folder.mkdir()
    trace=[dict(applied=True,pitch_type='FF',pitch_result='ball',release_speed=90,pre_balls=0,pre_strikes=0,post_balls=1,post_strikes=0,terminal_event=None,
        generation=dict(tier='native_result_hands',support=80,pitcher_conditioned=False,sparse_fallback=False))]*20
    path=folder/'1_2.trace.json.gz';path.write_bytes(gzip.compress(json.dumps(trace).encode()))
    context=dict(game_pk=1,at_bat_number=2,pitcher=987654,handedness='R/L',trace_sha256=digest(path),
        observed=dict(moments={'FF|ball|release_speed':[20,1800,162000]}))
    context['batter']=123456
    context['simulated']={'completed_lengths':[4], 'lengths':{'4':1}, 'attempts':1}
    context['observed'].update(completed_lengths=[4])
    write_json(folder/'1_2.json',context)
    audit=donor_audit(tmp_path)
    assert '987654' not in json.dumps(audit)
    assert audit['groups']['FF|ball|R/L']['pitcher_identity_lost_fraction']==1
    assert audit['count_transition_mismatches']==0
    assert audit['pitcher_specific_measurement_summary'][0]['mean_absolute_mean_difference']==0
    assert (tmp_path/'pitcher_measurement_audit.json').exists()
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Trace changed'):donor_audit(tmp_path)


def test_survival_intervals_keep_noncompletion_mass_and_reproduce():
    row=dict(replicate=0,step=1,pre_balls=0,pre_strikes=0,post_balls=0,post_strikes=0,pitch_result='in_play',terminal_event='ball_in_play')
    o=trace_statistics([row],1);s=trace_statistics([row],2)
    contexts=[dict(game_pk=1,observed=o,simulated=s),dict(game_pk=2,observed=o,simulated=s)]
    first=survival_intervals(contexts,draws=20)
    assert first==survival_intervals(contexts,draws=20)
    assert first['1']['simulated_minus_observed']==-.5
    assert first['2']['simulated_minus_observed']==0


def test_figures_render_from_aggregates_without_models(tmp_path):
    pytest.importorskip('matplotlib')
    from mlb_at_bat.validation_metrics import distribution_report
    row=dict(replicate=0,step=1,pre_balls=0,pre_strikes=0,post_balls=0,post_strikes=0,
        pitch_result='in_play',terminal_event='ball_in_play')
    report=distribution_report(trace_statistics([row],1))
    calibration=[dict(count=10,mean_probability=.6,observed_frequency=.5)]
    summary=dict(observed=report,simulated=report,observed_history_scoring={
        name:dict(top_calibration=calibration) for name in ['selection','result']})
    summary['primary_survival_curve_intervals']=survival_intervals([dict(game_pk=1,observed=trace_statistics([row],1),simulated=trace_statistics([row],1))],draws=10)
    render_figures(summary,tmp_path)
    assert (tmp_path/'length_and_counts.png').stat().st_size>1000
    assert (tmp_path/'endings_and_calibration.png').stat().st_size>1000
    assert (tmp_path/'survival_and_transitions.png').stat().st_size>1000


def test_reference_statistics_require_original_input_hashes(tmp_path):
    import pandas as pd
    from mlb_at_bat.validation_reporting import reference_comparison
    events=pd.DataFrame(dict(game_pk=[1],at_bat_number=[1],game_date=['2026-09-01'],
        description=['hit_into_play'],pitch_type=['FF'],events=['single'],balls=[0],strikes=[0]))
    pa=pd.DataFrame(dict(game_pk=[1],at_bat_number=[1],game_date=['2026-09-01'],recorded_events=[1],
        sequence_complete=[True],stable_matchup=[True],outcome_eligible=[True],starts_at_zero_count=[True],terminal_event=['single']))
    ep=tmp_path/'events.parquet';pp=tmp_path/'pa.parquet';events.to_parquet(ep);pa.to_parquet(pp)
    summary=dict(config=dict(input_sha256=digest(ep),pa_sha256=digest(pp)),coverage=dict(eligible=1))
    reference=reference_comparison(summary,input=ep,pa_input=pp)
    assert reference['reference_mean_length']==1
    assert reference['reference_two_pitch_frequency']==0
    summary['config']['input_sha256']='wrong'
    assert not reference_comparison(summary,input=ep,pa_input=pp)['available']


def test_measurement_shape_comparison_is_aggregate_and_matches_selected_contexts(tmp_path):
    import pandas as pd
    from mlb_at_bat.validation_reporting import measurement_distributions
    source=pd.DataFrame(dict(game_pk=[1,2],at_bat_number=[1,1],pitch_type=['FF','FF'],description=['ball','ball'],p_throws=['R','R'],stand=['L','L'],release_speed=[90.,999.]))
    ep=tmp_path/'events.parquet';source.to_parquet(ep)
    folder=tmp_path/'contexts';folder.mkdir()
    trace=folder/'1_1.trace.json.gz';trace.write_bytes(gzip.compress(json.dumps([dict(applied=True,pitch_type='FF',pitch_result='ball',release_speed=90.)]).encode()))
    write_json(folder/'1_1.json',dict(game_pk=1,at_bat_number=1,handedness='R/L',trace_sha256=digest(trace)))
    result=measurement_distributions(tmp_path,dict(config=dict(input_sha256=digest(ep))),input=ep,minimum=1)
    group=result['groups']['FF|ball|R/L|release_speed']
    assert group['maximum_empirical_cdf_gap']==0
    assert group['observed_quantiles']==[90.]*5
    assert group['observed_n']==1
