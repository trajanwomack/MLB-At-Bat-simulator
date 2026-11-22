import numpy as np
import pandas as pd
import pytest

from mlb_at_bat.simulation_validation import clustered_discrepancy_intervals, validation_cohort


def test_game_bootstrap_retains_failure_mass_and_seed():
    contexts = [dict(game_pk=1, observed_outcome='walk', probabilities={'walk': .5}),
                dict(game_pk=2, observed_outcome='ball_in_play', probabilities={'ball_in_play': 1.})]
    first = clustered_discrepancy_intervals(contexts, seed=3)
    assert first == clustered_discrepancy_intervals(contexts, seed=3)
    assert first['walk']['simulated_minus_observed'] == -.25
    assert first['ball_in_play']['simulated_minus_observed'] == 0
    with pytest.raises(ValueError): clustered_discrepancy_intervals([])


def test_quality_cohort_excludes_automatic_and_malformed_pa_targets():
    events = pd.DataFrame({'game_pk':[1,2,3], 'at_bat_number':[1]*3,
        'description':['hit_into_play','automatic_ball','ball'], 'pitch_type':['FF',None,'FF'],
        'events':['single',None,'walk'], 'balls':[0,0,2], 'strikes':[0,0,1]})
    pa = pd.DataFrame({'game_pk':[1,2,3],'at_bat_number':[1]*3,'game_date':['2026-09-01']*3,
        'sequence_complete':[True]*3,'stable_matchup':[True]*3,'outcome_eligible':[True]*3,
        'starts_at_zero_count':[True]*3,'terminal_event':['single','walk','walk']})
    cohort = validation_cohort(events,pa)
    assert cohort.game_pk.tolist()==[1]
    assert cohort.comparison_outcome.tolist()==['ball_in_play']
