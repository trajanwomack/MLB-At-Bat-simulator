"""Frozen-model historical replay and simulated-state query parity."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mlb_at_bat.feature_history import FeatureHistoryStore
from mlb_at_bat.pitch_features import build_pitch_features
from mlb_at_bat.pitch_result_features import build_pitch_result_features
from mlb_at_bat.simulation_state import advance_state, PitchCharacteristics

ROOT = Path(__file__).resolve().parents[1]


def manifests():
    return (json.loads((ROOT/'reports/pitch-model-2026/model_manifest.json').read_text()),
            json.loads((ROOT/'reports/pitch-result-2026/model_summary.json').read_text()))


def events():
    defaults = {'game_date':'2026-04-01','game_pk':1,'at_bat_number':1,
        'pitch_number':1,'pitcher':10,'batter':20,'pitch_type':'FF','description':'ball',
        'events':None,'balls':0,'strikes':0,'stand':'R','p_throws':'R','inning':1,
        'inning_topbot':'Top','outs_when_up':0,'on_1b':None,'on_2b':None,'on_3b':None,
        'bat_score':1,'fld_score':2,'release_speed':95.,'plate_x':.3,'plate_z':2.5,
        'pfx_x':-.7,'pfx_z':1.2,'zone':5,'is_automatic_event':False,
        'pitch_type_eligible':True,'count_transition_status':'consistent'}
    rows = [
        {}, {'pitch_number':2,'balls':1,'description':'swinging_strike','zone':14,'pitch_type':'SL'},
        {'at_bat_number':2,'batter':21,'pitch_type':'CS','description':'foul'},
        {'game_date':'2026-04-02','game_pk':2,'pitch_type':'SL','stand':'L'},
        {'game_date':'2026-04-02','game_pk':2,'pitch_number':2,'balls':1,'pitch_type':None,
         'description':'automatic_ball','is_automatic_event':True,'pitch_type_eligible':False,
         'release_speed':None,'plate_x':None,'plate_z':None,'pfx_x':None,'pfx_z':None},
        {'game_date':'2026-04-02','game_pk':2,'pitch_number':3,'balls':2,'stand':'L'},
        {'game_date':'2026-04-02','game_pk':2,'at_bat_number':2,'batter':21,'pitch_type':'CU'},
        {'game_date':'2026-04-02','game_pk':2,'at_bat_number':2,'pitch_number':2,'batter':21,
         'pitcher':11,'balls':1,'pitch_type':'CH'},
        {'game_date':'2026-04-03','game_pk':3,'pitch_type':'FF','description':'foul_tip'},
    ]
    frame = pd.DataFrame([{**defaults,**row} for row in rows])
    frame['game_date'] = pd.to_datetime(frame.game_date)
    # Match typed source count strings (not floats).
    frame[['balls','strikes']] = frame[['balls','strikes']].astype('Int64')
    frame[['pitcher','batter']] = frame[['pitcher','batter']].astype('Int64')
    return frame


def assert_features(actual, expected):
    assert actual.columns.tolist() == expected.columns.tolist()
    for column in actual:
        if actual[column].dtype == object:
            assert actual[column].tolist() == expected[column].astype(str).tolist(), column
        else:
            np.testing.assert_allclose(actual[column], expected[column], rtol=0, atol=1e-6, equal_nan=True, err_msg=column)


def test_replay_matches_both_frozen_builders_without_current_target_inputs():
    m1,m2=manifests(); source=events(); original=source.copy(deep=True)
    first=build_pitch_features(source,pitch_classes=m1['classes'],pitch_type_mapping=m1['taxonomy']['mapping'])
    second=build_pitch_result_features(source,classes=m2['classes'])
    store=FeatureHistoryStore(source,m1,m2)
    for i, row in first.metadata.iterrows():
        key=tuple(int(row[name]) for name in ['game_pk','at_bat_number','pitch_number'])
        provider,state=store.from_observed_query(key)
        assert_features(provider.selection_features(state),first.X.loc[[i],m1['feature_columns']].reset_index(drop=True))
    for i,row in second.metadata.iterrows():
        key=tuple(int(row[name]) for name in ['game_pk','at_bat_number','pitch_number'])
        provider,state=store.from_observed_query(key)
        assert_features(provider.result_features(state,row.pitch_type),second.X.loc[[i],m2['feature_columns']].reset_index(drop=True))
    pd.testing.assert_frame_equal(source,original)


def test_current_and_future_outcomes_cannot_change_query_features():
    m1,m2=manifests(); source=events(); key=(2,1,3)
    first,state=FeatureHistoryStore(source,m1,m2).from_observed_query(key)
    changed=source.copy()
    changed.loc[5,['pitch_type','description','release_speed','plate_x']]=['CH','foul',73.,-4.]
    changed.loc[8,['pitch_type','description']]=['SL','swinging_strike']
    other,same=FeatureHistoryStore(changed,m1,m2).from_observed_query(key)
    assert_features(first.selection_features(state),other.selection_features(same))
    assert_features(first.result_features(state,'FF'),other.result_features(same,'FF'))


def test_simulated_sequence_updates_local_features_and_leaves_profiles_fixed():
    m1,m2=manifests(); provider,state=FeatureHistoryStore(events(),m1,m2).from_observed_query((3,1,1))
    before=provider.selection_features(state); result_before=provider.result_features(state,'FF')
    chars=PitchCharacteristics(94.,.2,2.3,-.5,1.4)
    after_state=advance_state(state,'swinging_strike',pitch_type='SL',characteristics=chars,source_description='swinging_strike')
    after=provider.selection_features(after_state)
    assert after.strikes.iloc[0]==1 and after.pa_pitch_number.iloc[0]==2
    assert after.pitcher_game_pitch_load.iloc[0]==before.pitcher_game_pitch_load.iloc[0]+1
    assert after.previous_pitch_type.iloc[0]=='SL'
    assert after.previous_pitch_result.iloc[0]=='swinging_strike'
    assert after.previous_release_speed.iloc[0]==94.
    assert after.pitcher_recent50_support.iloc[0]==before.pitcher_recent50_support.iloc[0]+1
    for col in before:
        if col.startswith(('pitcher_prior','pitcher_hand_prior')):
            assert after[col].iloc[0]==before[col].iloc[0]
    # Same selected type and same count in an independent reset reproduce inputs.
    assert_features(provider.selection_features(state),before)
    assert_features(provider.result_features(state,'FF'),result_before)


def test_automatic_events_have_structural_missingness_without_physical_load():
    m1,m2=manifests(); provider,state=FeatureHistoryStore(events(),m1,m2).from_observed_query((3,1,1))
    after=advance_state(state,'automatic_ball')
    frame=provider.selection_features(after)
    assert frame.balls.iloc[0]==1 and frame.pa_pitch_number.iloc[0]==2
    assert frame.pitcher_game_pitch_load.iloc[0]==state.physical_pitches_today
    assert frame.previous_pitch_type.iloc[0]=='MISSING'
    assert frame.previous_pitch_result.iloc[0]=='automatic_ball'
    assert np.isnan(frame.previous_release_speed.iloc[0])


def test_future_date_and_same_day_other_games_are_not_history():
    m1,m2=manifests(); source=events(); target=source.loc[[3]].copy()
    target['game_pk']=99; target['pitch_type']='CH'; source=pd.concat([source,target],ignore_index=True)
    source['game_date']=pd.to_datetime(source.game_date)
    provider,state=FeatureHistoryStore(source,m1,m2).from_observed_query((2,1,1))
    changed=source.copy(); changed.loc[changed.game_pk.eq(99),'description']='swinging_strike'
    other,same=FeatureHistoryStore(changed,m1,m2).from_observed_query((2,1,1))
    assert_features(provider.result_features(state,'FF'),other.result_features(same,'FF'))


def test_resumed_game_only_excluded_for_model_two_history():
    m1,m2=manifests(); source=events(); extra=source.iloc[[0]].copy();extra['game_pk']=824912
    source=pd.concat([source,extra],ignore_index=True)
    store=FeatureHistoryStore(source,m1,m2); provider,state=store.from_observed_query((3,1,1))
    original,baseline=FeatureHistoryStore(events(),m1,m2).from_observed_query((3,1,1))
    assert provider.selection_features(state).pitcher_prior_support.iloc[0] == original.selection_features(baseline).pitcher_prior_support.iloc[0]+1
    assert_features(provider.result_features(state,'FF'),original.result_features(baseline,'FF'))
    with pytest.raises(ValueError,match='resumed'):
        store.from_observed_query((824912,1,1))


def test_invalid_schema_and_missing_history_are_actionable():
    m1,m2=manifests(); provider,state=FeatureHistoryStore(events(),m1,m2).from_observed_query((2,1,3))
    with pytest.raises(ValueError,match='prefix'):
        provider.selection_features(replace(state,history=()))
    with pytest.raises(ValueError,match='native'):
        provider.result_features(state,'OTHER')
    with pytest.raises(ValueError,match='matchup'):
        provider.result_features(replace(state,pitcher_id=12),'FF')
    altered=replace(state.history[0], source_description='blocked_ball')
    with pytest.raises(ValueError,match='prefix differs'):
        provider.selection_features(replace(state,history=(altered,*state.history[1:])))


def test_handoff_preserves_previous_measurements_without_inflating_new_pitcher_load():
    m1,m2=manifests(); provider,state=FeatureHistoryStore(events(),m1,m2).from_observed_query((2,2,2))
    assert state.physical_pitches_today == 0
    assert state.history[-1].pitcher_id == 10
    features=provider.selection_features(state)
    assert features.previous_pitcher_same.iloc[0] == 0
    assert features.previous_release_speed.iloc[0] == 95.
    assert features.pitcher_game_pitch_load.iloc[0] == 0
    changed=advance_state(state,'foul',pitch_type='FF',characteristics=PitchCharacteristics(96.,.3,2.,-.4,1.2),source_description='foul')
    assert changed.history[-1].pitcher_id == 11
    assert changed.physical_pitches_today == 1
    assert provider.selection_features(changed).previous_pitcher_same.iloc[0] == 1
