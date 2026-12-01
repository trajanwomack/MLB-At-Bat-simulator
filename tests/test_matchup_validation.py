import pandas as pd
import numpy as np
import pytest
from mlb_at_bat.matchup_validation import first_known_meeting_cohort,_compare_features,_score


def test_first_known_meetings_use_all_prior_encounters_before_quality_filters():
    events=pd.DataFrame([
        dict(game_pk=1,at_bat_number=1,pitch_number=1,game_date='2026-08-01',pitcher=10,batter=20,pitch_type='FF',description='ball',events=None,balls=0,strikes=0),
        *[dict(game_pk=g,at_bat_number=1,pitch_number=1,game_date='2026-09-01',pitcher=p,batter=b,pitch_type='FF',description='hit_into_play',events='single',balls=0,strikes=0) for g,p,b in [(2,10,20),(3,11,21),(4,12,22),(5,12,22)]]])
    pa=pd.DataFrame([dict(game_pk=g,at_bat_number=1,pitcher=p,batter=b,game_date='2026-09-01',terminal_event='single',
        sequence_complete=True,stable_matchup=True,outcome_eligible=True,starts_at_zero_count=True) for g,p,b in [(2,10,20),(3,11,21),(4,12,22),(5,12,22)]])
    result,audit=first_known_meeting_cohort(events,pa)
    assert result.game_pk.tolist()==[3]
    assert audit['ambiguous_first_date_pairs_all_dates']==1
    # Earliest excluded August pitch still establishes a prior encounter.
    assert 2 not in result.game_pk.tolist()


def test_parity_rejects_missingness_dtype_order_and_actual_numeric_changes():
    frame=pd.DataFrame({'x':np.array([1],dtype='float32'),'category':['FF']})
    assert _compare_features(frame,frame.copy())==0
    with pytest.raises(AssertionError):_compare_features(frame,frame[['category','x']])
    with pytest.raises(AssertionError):_compare_features(frame,frame.assign(x=np.array([1.],dtype='float64')))
    with pytest.raises(AssertionError):_compare_features(frame,frame.assign(x=np.array([np.nan],dtype='float32')))
    with pytest.raises(AssertionError):_compare_features(frame,frame.assign(category='SL'))


def test_scoring_bootstrap_keeps_class_order_and_real_support():
    report=_score(['ball','foul'],[[.8,.2],[.3,.7]],['ball','foul'],[1,2])
    assert report['n_rows']==2 and report['accuracy']==1
    assert report['expected_counts']['ball']==pytest.approx(1.1)
    assert report['game_cluster_95_intervals']['accuracy']==[1.,1.]
