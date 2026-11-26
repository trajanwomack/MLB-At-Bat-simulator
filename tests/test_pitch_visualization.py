import pandas as pd
import pytest
from mlb_at_bat.pitch_visualization import display_pitches, pitch_scene, matchup_catalog


def trace():
    return pd.DataFrame([dict(step=i+1,pitch_type='FF',pitch_result=result,applied=True,
        pre_balls=0,pre_strikes=0,post_balls=0,post_strikes=1,
        plate_x=999,plate_z=999,terminal_event=None) for i,result in enumerate(['ball','called_strike','swinging_strike','foul','in_play'])])


def test_schematic_locations_are_separate_and_reproducible():
    source=trace();original=source.copy(deep=True)
    a=display_pitches(source);pd.testing.assert_frame_equal(a,display_pitches(source))
    pd.testing.assert_frame_equal(source,original)
    assert abs(a.iloc[0].x)>.71
    assert abs(a.iloc[1].x)<.71 and 1.5<a.iloc[1].z<3.5
    assert a.iloc[4].placement.startswith('Neutral')
    assert max(a.x)<999
    assert display_pitches(source.assign(applied=False)).empty


def test_3d_scene_has_batter_zone_numbered_pitches_and_slider_filter():
    pytest.importorskip('plotly')
    points=display_pitches(trace())
    fig=pitch_scene(points,through=2)
    assert any(t.type=='surface' for t in fig.data)
    assert any(t.name=='Illustrative strike zone' for t in fig.data)
    assert any((t.name or '').startswith('2: FF') for t in fig.data)
    assert not any((t.name or '').startswith('3: FF') for t in fig.data)
    left=pitch_scene(points,batter_hand='L')
    assert fig.data[4].x is not None and left.data[4].x is not None


def test_catalog_requires_real_quality_flags_and_time_range():
    frame=pd.DataFrame(dict(game_date=['2026-09-01','2026-08-01','2026-09-02'],
        pitcher=[1]*3,batter=[2]*3,game_pk=[3]*3,at_bat_number=[1,2,3],starting_pitch_number=[1]*3,
        sequence_complete=[True]*3,stable_matchup=[True,True,False],outcome_eligible=[True]*3,starts_at_zero_count=[True]*3))
    assert matchup_catalog(frame).at_bat_number.tolist()==[1]
    with pytest.raises(ValueError):matchup_catalog(frame.drop(columns='stable_matchup'))


def test_hbp_display_follows_generic_batter_handedness():
    frame=trace().iloc[:1].assign(pitch_result='hit_by_pitch')
    assert display_pitches(frame,batter_hand='R').iloc[0].x<0
    assert display_pitches(frame,batter_hand='L').iloc[0].x>0
