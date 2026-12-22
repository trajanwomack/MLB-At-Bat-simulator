from pathlib import Path
import json
import pytest
from mlb_at_bat.feature_history import FeatureHistoryStore
from mlb_at_bat.custom_matchup import MatchupHistoryService
from test_custom_matchup import source,catalog
from test_feature_history import manifests


def test_custom_ui_independent_selectors_explicit_run_cache_and_stale_hiding(monkeypatch,tmp_path):
    testing=pytest.importorskip('streamlit.testing.v1');pytest.importorskip('plotly')
    import mlb_at_bat.model_reports as reports
    import mlb_at_bat.simulation_runner as runner
    from test_simulation_runner import selection,result,Joint
    root=Path(__file__).resolve().parents[1];available=reports.discover_reports(root/'reports')
    monkeypatch.setattr(reports,'PROJECT_ROOT',tmp_path);monkeypatch.setattr(reports,'discover_reports',lambda _:available)
    data=tmp_path/'data/processed/game_logs_2026';data.mkdir(parents=True)
    frame=source();frame.to_parquet(data/'pitch_events.parquet')
    private=tmp_path/'data/models/player_catalog_2026_v1';private.mkdir(parents=True)
    from dataclasses import asdict
    c=catalog();(private/'catalog.json').write_text(json.dumps(dict(format_version=1,source=c.source,fetched_at=c.fetched_at,players=[asdict(p) for p in c.players.values()])))
    for name, manifest in zip(['pitch_selection_catboost', 'pitch_result_catboost_2026_v1'], manifests()):
        schema = tmp_path / 'data/models' / name
        schema.mkdir()
        (schema / 'model_manifest.json').write_text(json.dumps(dict(manifest, model_file='model.cbm')))
    loads=[];requests=[]
    class Workspace:
        def __init__(self):self.service=MatchupHistoryService(FeatureHistoryStore(frame,*manifests()),c)
        def simulate_matchup(self,request,catalog,**kwargs):
            requests.append(request)
            provider,state=self.service.prepare(request)
            batch=runner.simulate_context(selection(),result(),provider,Joint(),state,**kwargs)
            batch.summary.update(historical_support=provider.support,query_provenance=provider.provenance)
            return batch
    def load(*args,**kwargs):loads.append(1);return Workspace()
    monkeypatch.setattr(runner.TrainedSimulationWorkspace,'from_paths',load)
    app=testing.AppTest.from_file(str(root/'scripts/model_dashboard.py')).run(timeout=30)
    app.sidebar.radio[0].set_value('Custom matchup').run(timeout=30)
    assert not app.exception and not loads
    def select(label):return next(w for w in app.selectbox if w.label==label)
    before=select('Custom hitter').options
    select('Custom pitcher').set_value(11).run(timeout=30)
    assert select('Custom hitter').options==before
    select('Custom hitter').set_value(20)
    next(w for w in app.number_input if w.label=='Custom PA simulations').set_value(2)
    next(w for w in app.button if w.label=='Simulate custom matchup').click().run(timeout=30)
    assert not app.exception,[str(e.value) for e in app.exception]
    assert not app.error,[str(e.value) for e in app.error]
    assert loads==[1] and len(requests)==1 and len(app.get('plotly_chart'))==1
    assert requests[0].pitcher_id==11 and requests[0].batter_id==20
    next(w for w in app.selectbox if w.label=='Inspect custom simulated PA').set_value(1).run(timeout=30)
    assert len(requests)==1 and loads==[1] and len(app.get('plotly_chart'))==1
    next(w for w in app.multiselect if w.label=='Occupied bases').set_value([1,3]).run(timeout=30)
    assert len(requests)==1 and len(app.get('plotly_chart'))==0
    next(w for w in app.button if w.label=='Simulate custom matchup').click().run(timeout=30)
    assert not app.exception and len(requests)==2 and loads==[1]
    assert requests[-1].occupied_bases==(True,False,True)
    next(w for w in app.button if w.label=='Bases empty preset').click().run(timeout=30)
    assert len(app.get('plotly_chart'))==0 and len(requests)==2
