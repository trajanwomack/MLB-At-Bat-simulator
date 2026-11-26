from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import pytest


def test_matchup_controls_are_idle_until_explicit_run_and_render_actual_result(monkeypatch,tmp_path):
    testing=pytest.importorskip('streamlit.testing.v1');pytest.importorskip('plotly')
    import mlb_at_bat.model_reports as reports
    import mlb_at_bat.simulation_runner as runner
    from test_simulation_runner import selection,result,Features,Joint
    from mlb_at_bat.simulation_state import PAState
    root=Path(__file__).resolve().parents[1]
    saved_reports=reports.discover_reports(root/'reports')
    monkeypatch.setattr(reports,'PROJECT_ROOT',tmp_path)
    monkeypatch.setattr(reports,'discover_reports',lambda _:saved_reports)
    folder=tmp_path/'data/processed/game_logs_2026';folder.mkdir(parents=True)
    pa=pd.DataFrame([dict(game_date='2026-09-01',game_pk=1,at_bat_number=1,pitcher=10,batter=20,
        starting_pitch_number=1,sequence_complete=True,stable_matchup=True,outcome_eligible=True,
        starts_at_zero_count=True,inning=1,inning_topbot='Top',outs_when_up=0,p_throws='R',stand='L',
        on_1b=None,on_2b=None,on_3b=None,fld_score=0,bat_score=0)])
    pa.to_parquet(folder/'plate_appearances.parquet')
    events=pd.DataFrame([dict(game_pk=1,at_bat_number=1,pitch_type='FF',description='hit_into_play',
        events='single',balls=0,strikes=0)])
    events.to_parquet(folder/'pitch_events.parquet')
    calls=[]
    class Workspace:
        store=SimpleNamespace(_games={1:events},from_observed_query=lambda key:(None,PAState(10,20)))
        def simulate(self,key,**kwargs):
            return runner.simulate_context(selection(),result(),Features(),Joint(),PAState(10,20),**kwargs)
    def load(*args,**kwargs):calls.append(1);return Workspace()
    monkeypatch.setattr(runner.TrainedSimulationWorkspace,'from_paths',load)
    app=testing.AppTest.from_file(str(root/'scripts/model_dashboard.py')).run(timeout=30)
    app.sidebar.radio[0].set_value('Matchup explorer').run(timeout=30)
    assert not app.exception and not calls
    assert next(w for w in app.selectbox if w.label=='Pitcher')
    assert next(w for w in app.selectbox if w.label=='Hitter')
    next(w for w in app.button if w.label=='Simulate selected matchup').click().run(timeout=30)
    assert not app.exception and calls==[1]
    assert len(app.get('plotly_chart'))==1
    assert any('Schematic locations' in str(x.value) for x in app.info)
    # Changing a sampling setting hides stale results without loading again.
    next(w for w in app.number_input if w.label=='Random seed').set_value(43).run(timeout=30)
    assert not app.exception and calls==[1]
    assert len(app.get('plotly_chart'))==0
