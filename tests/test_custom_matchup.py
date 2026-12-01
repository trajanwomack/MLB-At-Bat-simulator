"""Independent queries and exact preservation of the two frozen feature contracts."""
from dataclasses import replace
from datetime import date
import numpy as np
import pandas as pd
import pytest
from mlb_at_bat.custom_matchup import MatchupRequest, MatchupHistoryService, ObservedGameHistory, observed_context_request
from mlb_at_bat.feature_history import FeatureHistoryStore
from mlb_at_bat.player_catalog import PlayerCatalog, PlayerIdentity
from mlb_at_bat.simulation_state import advance_state, PitchCharacteristics
from test_feature_history import events,manifests,assert_features


def catalog():
    return PlayerCatalog([PlayerIdentity(10,'Pitcher R','R','R'),PlayerIdentity(11,'Pitcher L','L','L'),
        PlayerIdentity(20,'Switch hitter','S','R'),PlayerIdentity(21,'Fixed hitter','R','R')],source='verified fixture registry',fetched_at='2026-12-01')


def source():
    frame=events();frame['game_date']+=pd.DateOffset(months=5)
    frame.loc[frame.pitcher.eq(11),'p_throws']='L'
    frame.loc[(frame.game_pk==2)&(frame.at_bat_number==1),'stand']='L'
    prior=frame.iloc[[0]].copy();prior['game_pk']=101;prior['pitcher']=11;prior['batter']=21;prior['p_throws']='L'
    return pd.concat([frame,prior],ignore_index=True)


def service(frame=None):
    return MatchupHistoryService(FeatureHistoryStore(source() if frame is None else frame,*manifests()),catalog())


def test_independent_never_seen_pair_has_no_game_key_or_dummy_target():
    original=source();svc=service(original)
    request=MatchupRequest(11,20,'2026-09-03')
    provider,state=svc.prepare(request)
    assert not ((original.pitcher==11)&(original.batter==20)).any()
    assert provider.query_key is None and state.history==() and state.event_depth==0
    assert state.pitcher_hand=='L' and state.batter_hand=='R'
    assert provider.support['prior_recorded_head_to_head_pitch_rows']==0
    x=provider.selection_features(state);y=provider.result_features(state,'FF')
    assert list(x)==manifests()[0]['feature_columns']
    assert list(y)==manifests()[1]['feature_columns']
    assert pd.isna(x.previous_release_speed.iloc[0])
    assert x.pitcher_game_pitch_load.iloc[0]==0
    assert_features(x,provider.selection_features(state))
    pd.testing.assert_frame_equal(original,source())


def test_recorded_contexts_have_exact_feature_parity_including_prefix_and_workload():
    svc=service()
    for key in [(2,1,1),(2,1,3),(2,2,1),(2,2,2),(3,1,1)]:
        old,state=svc.store.from_observed_query(key)
        request,history=observed_context_request(svc.store,key)
        new,initial=svc.prepare(request,game_history=history)
        for make in [('selection_features',()),('result_features',('CH',))]:
            method,args=make
            assert_features(getattr(new,method)(initial,*args),getattr(old,method)(state,*args))
        assert (initial.balls,initial.strikes,initial.physical_pitches_today)==(state.balls,state.strikes,state.physical_pitches_today)
        assert initial.history==state.history


def test_user_context_changes_values_without_requiring_probability_changes():
    svc=service();request=MatchupRequest(11,20,'2026-09-03')
    a,s=svc.prepare(request)
    b,t=svc.prepare(replace(request,inning=7,inning_half='Bot',outs=2,occupied_bases=(True,False,True),pitcher_score_lead=-3))
    x=b.selection_features(t)
    assert t.occupied_bases==(True,False,True) and x.inning.iloc[0]==7 and x.outs.iloc[0]==2
    assert x.on_base_1.iloc[0]==1 and x.on_base_3.iloc[0]==1 and x.pitcher_score_lead.iloc[0]==-3
    for key in a.selection_features(s):
        if key.startswith(('pitcher_prior','pitcher_hand_prior')):
            assert x[key].iloc[0]==a.selection_features(s)[key].iloc[0]


def test_models_keep_distinct_resumed_game_and_exclusion_semantics():
    frame=source();extra=frame.iloc[[0]].copy();extra['game_pk']=824912
    altered=service(pd.concat([frame,extra],ignore_index=True));original=service(frame)
    req=MatchupRequest(11,20,'2026-09-03')
    a,s=original.prepare(req);b,t=altered.prepare(req)
    assert_features(a.result_features(s,'FF'),b.result_features(t,'FF'))
    # Change a modeled pitch for pitcher 10 in M1 history, while resumed M2 remains excluded.
    req=replace(req,pitcher_id=10)
    a,s=original.prepare(req);b,t=altered.prepare(req)
    assert b.selection_features(t).pitcher_prior_support.iloc[0]==a.selection_features(s).pitcher_prior_support.iloc[0]+1
    assert_features(a.result_features(s,'FF'),b.result_features(t,'FF'))


def test_current_future_and_same_day_other_game_outcomes_do_not_leak():
    frame=source();key=(2,1,1)
    svc=service(frame);request,history=observed_context_request(svc.store,key)
    a,s=svc.prepare(request,game_history=history)
    changed=frame.copy();changed.loc[changed.game_date.ge('2026-09-02'),['description','pitch_type','release_speed']]=['foul','SL',60.]
    other=service(changed);b,t=other.prepare(request,game_history=history)
    assert_features(a.selection_features(s),b.selection_features(t))
    assert_features(a.result_features(s,'FF'),b.result_features(t,'FF'))


def test_local_simulated_history_updates_without_changing_observed_profiles():
    svc=service();provider,state=svc.prepare(MatchupRequest(11,20,'2026-09-03'))
    before=provider.result_features(state,'FF')
    changed=advance_state(state,'ball',pitch_type='FF',source_description='ball',characteristics=PitchCharacteristics(95.,.1,2.,-.5,1.))
    after=provider.result_features(changed,'FF')
    assert after.balls.iloc[0]==1 and after.previous_release_speed.iloc[0]==95.
    assert after.pitcher_game_pitch_load.iloc[0]==1 and after.pa_pitch_number.iloc[0]==2
    # Fixed historical pitcher/batter probabilities can change with count baseline
    # through shrinkage; the underlying observed support must stay unchanged.
    assert after.pitcher_result_support.iloc[0]==before.pitcher_result_support.iloc[0]
    assert after.batter_result_support.iloc[0]==before.batter_result_support.iloc[0]
    assert_features(before,provider.result_features(state,'FF'))


@pytest.mark.parametrize('kwargs,match',[
    ({'balls':1},'Intermediate counts'),({'strikes':2},'Intermediate counts'),
    ({'physical_pitches_today':60},'workload'),({'prior_matchup_pa':1},'workload'),
    ({'as_of':'2026-09-05'},'history coverage'),({'as_of':'2026-08-01'},'no supported'),
    ({'pitcher_id':999},'metadata unavailable'),({'batter_id':999},'metadata unavailable'),
    ({'batter_id':21,'batter_hand':'L'},'contradicts'),
])
def test_unsupported_scenarios_fail_without_silent_defaults(kwargs,match):
    req=replace(MatchupRequest(11,20,'2026-09-03'),**kwargs)
    with pytest.raises(ValueError,match=match):service().prepare(req)


@pytest.mark.parametrize('kwargs',[
    {'pitcher_id':True},{'outs':3},{'inning':0},{'balls':4},{'physical_pitches_today':-1},
    {'occupied_bases':(1,0,0)},{'occupied_bases':(True,False)},{'as_of':'not a date'},
    {'as_of':'2026-09-03T12:00:00'},{'as_of':'2026-09-03T00:00:00Z'},
    {'batter_hand':'S'},{'batter_id':11},{'as_of':'2026-09'},{'as_of':None},{'as_of':0},
])
def test_typed_request_rejects_invalid_states(kwargs):
    values=dict(pitcher_id=11,batter_id=20,as_of='2026-09-03');values.update(kwargs)
    with pytest.raises((ValueError,TypeError)):MatchupRequest(**values)


def test_reject_inconsistent_missing_or_incomplete_game_evidence():
    svc=service();request,history=observed_context_request(svc.store,(2,2,2))
    with pytest.raises(ValueError,match='complete available'):
        svc.prepare(request,game_history=replace(history,prior_event_keys=history.prior_event_keys[:-1]))
    with pytest.raises(ValueError,match='disagrees'):
        svc.prepare(replace(request,balls=2),game_history=history)
    with pytest.raises(ValueError,match='pitch one'):
        svc.prepare(request,game_history=replace(history,pa_prefix_keys=((2,2,2),)))
    with pytest.raises(ValueError,match='unavailable'):
        svc.prepare(request,game_history=ObservedGameHistory(((999,1,1),),()))
    with pytest.raises(ValueError,match='as-of date'):
        svc.prepare(replace(request,as_of='2026-09-03'),game_history=history)


def test_switch_side_resolution_and_explicit_choice():
    svc=service()
    for pitcher,expected in [(10,'L'),(11,'R')]:
        _,state=svc.prepare(MatchupRequest(pitcher,20,'2026-09-03'))
        assert state.batter_hand==expected
    _,state=svc.prepare(MatchupRequest(10,20,'2026-09-03',batter_hand='R'))
    assert state.batter_hand=='R'


def test_feature_replay_does_not_authorize_trained_forecasts():
    svc=service(events());req=MatchupRequest(11,20,'2026-04-03')
    # Fixture metadata for pitcher 11 uses L; match the source before testing date guards.
    frame=events();frame.loc[frame.pitcher.eq(11),'p_throws']='L';svc=service(frame)
    with pytest.raises(ValueError,match='trained on later'):svc.prepare(req)
    provider,_=svc.prepare(req,purpose='feature_replay')
    assert provider.provenance['purpose']=='feature_replay'


def test_missing_observed_measurements_allow_feature_replay_but_block_rolling_forecast():
    frame=source();frame.loc[(frame.game_pk==2)&(frame.at_bat_number==2)&(frame.pitch_number==1),'release_speed']=None
    svc=service(frame);request,history=observed_context_request(svc.store,(2,2,2))
    with pytest.raises(ValueError,match='previous-pitch measurements'):svc.prepare(request,game_history=history)
    provider,state=svc.prepare(request,game_history=history,purpose='feature_replay')
    assert np.isnan(provider.selection_features(state).previous_release_speed.iloc[0])


def test_constructed_query_rejects_state_hand_mutation_after_validation():
    svc=service();provider,state=svc.prepare(MatchupRequest(11,20,'2026-09-03'))
    with pytest.raises(ValueError,match='differs from its verified'):
        provider.selection_features(replace(state,pitcher_hand='R'))


def test_frozen_model1_same_side_hitter_identity_is_not_a_new_feature():
    svc=service();a,s=svc.prepare(MatchupRequest(11,20,'2026-09-03'))
    b,t=svc.prepare(MatchupRequest(11,21,'2026-09-03'))
    assert s.batter_hand==t.batter_hand=='R'
    assert_features(a.selection_features(s),b.selection_features(t))
    assert a.result_features(s,'FF').batter_id.iloc[0]!=b.result_features(t,'FF').batter_id.iloc[0]


def test_genuine_prefix_cannot_be_relocated_or_skip_known_earlier_innings():
    svc=service();request,history=observed_context_request(svc.store,(2,2,2))
    with pytest.raises(ValueError,match='cannot be moved'):
        svc.prepare(replace(request,inning=7),game_history=history)
    request,history=observed_context_request(svc.store,(2,2,1))
    with pytest.raises(ValueError,match='stops before the requested inning'):
        svc.prepare(replace(request,inning=2),game_history=history)
