import numpy as np
import pytest
from mlb_at_bat.validation_metrics import trace_statistics, combine_statistics, distribution_report, paired_intervals
from mlb_at_bat.expanded_validation import context_seed, write_json, digest


def pitch(run,step,count,post,result,terminal=None,**kwargs):
    return dict(replicate=run,step=step,pre_balls=count[0],pre_strikes=count[1],
        post_balls=post[0],post_strikes=post[1],pitch_result=result,terminal_event=terminal,**kwargs)


def test_reach_occupancy_repeats_and_failure_missing_mass_are_distinct():
    rows=[pitch(0,1,(0,2),(0,2),'foul'),pitch(0,2,(0,2),(0,2),'foul'),
          pitch(0,3,(0,2),(0,3),'swinging_strike','strikeout'),
          pitch(1,1,(0,2),(0,2),'foul'),dict(replicate=1,applied=False)]
    s=trace_statistics(rows,2);r=distribution_report(s)
    assert r['counts']['0-2']['reach_probability']==1
    assert r['counts']['0-2']['pitch_share']==1
    assert r['counts']['0-2']['visits_per_pa']==2
    assert r['counts']['0-2']['repeated_visits_per_pa']==1
    assert r['noncompletion']==.5
    assert r['endings_all_attempts']['strikeout']==.5
    assert r['pitch_numbers']['3']['reach_probability']==.5
    assert r['pitch_numbers']['3']['ending_hazard']==1
    assert r['mean_length_completed_only']==3


def test_batch_aggregation_matches_whole_trace():
    a=trace_statistics([pitch(0,1,(0,0),(0,0),'in_play','ball_in_play',release_speed=90)],1)
    b=trace_statistics([pitch(0,1,(0,0),(0,0),'hit_by_pitch','hit_by_pitch',release_speed=80)],1)
    r=distribution_report(combine_statistics([a,b]))
    assert r['attempts']==2
    assert r['length_frequencies_all_attempts']['1']==1
    assert sum(r['endings_all_attempts'].values())==1
    assert len(r['counts'])==12


def test_game_cluster_pairing_and_mc_error_reproducible():
    o=trace_statistics([pitch(0,1,(0,0),(0,0),'in_play','ball_in_play')],1)
    s=trace_statistics([pitch(0,1,(0,0),(0,0),'in_play','ball_in_play'),
        pitch(1,1,(0,0),(0,1),'called_strike'),pitch(1,2,(0,1),(0,1),'in_play','ball_in_play')],2)
    contexts=[dict(game_pk=i,observed=o,simulated=s) for i in [1,1,2]]
    a=paired_intervals(contexts,draws=50,seed=9)
    assert a==paired_intervals(contexts,draws=50,seed=9)
    assert a['mean_length_completed_only']['simulated_minus_observed']==.5
    assert a['two_pitch_frequency']['conditional_monte_carlo_standard_error']>0


def test_keyed_seeds_ignore_batch_order_and_distinguish_prefix():
    keys=[(2,1),(3,5),(1,2)]
    first={key:context_seed(42,*key) for key in keys}
    assert first=={key:context_seed(42,*key) for key in reversed(keys)}
    assert len(set(first.values()))==3
    assert context_seed(42,2,1)!=context_seed(42,2,1,prefix=True)


def test_atomic_checkpoint_digest_and_no_invalid_json(tmp_path):
    p=tmp_path/'checkpoint.json';write_json(p,{'value':np.int64(3)})
    before=digest(p);assert not p.with_suffix('.json.tmp').exists()
    write_json(p,{'value':4});assert digest(p)!=before
    with pytest.raises(ValueError):write_json(p,{'value':float('nan')})


def test_sequence_workload_audit_catches_bad_update():
    row=pitch(0,1,(0,0),(1,0),'ball',pre_workload=3,post_workload=3,
        pre_event_depth=0,post_event_depth=1)
    assert trace_statistics([row],1)['invalid_updates']==1
