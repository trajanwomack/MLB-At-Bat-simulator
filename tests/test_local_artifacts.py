"""Dashboard settings stay local and work outside the launch directory."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from mlb_at_bat.local_artifacts import LocalArtifacts
from test_feature_history import manifests


def fixture_inputs(root):
    values = dict(selection='data/models/pitch_selection_catboost_retry1',
                  result='data/models/results_local', catalog='data/models/verified/catalog.json',
                  events='data/other/pitches.parquet', pa='data/other/pa.parquet')
    for kind, manifest in zip(('selection', 'result'), manifests()):
        directory = root / values[kind]
        directory.mkdir(parents=True)
        (directory / 'model_manifest.json').write_text(json.dumps(dict(manifest, model_file='model.cbm')))
        (directory / 'model.cbm').write_bytes(b'fixture')
    return values


def test_settings_resolve_from_project_and_track_replaced_files(tmp_path, monkeypatch):
    root = tmp_path / 'repo'
    values = fixture_inputs(root)
    monkeypatch.chdir(tmp_path)
    settings = LocalArtifacts(root, values)
    assert settings.table('events') == root / values['events']
    assert settings.table('pa') == root / values['pa']
    assert settings.private('catalog') == root / values['catalog']
    assert settings.prepared('selection') == root / values['selection'] / 'example_features.parquet'
    assert settings.manifest('result')['model_kind'] == 'pitch_result'
    args = settings.workspace_args()
    (settings.model('selection') / 'model.cbm').write_bytes(b'changed')
    assert args != settings.workspace_args()
    with pytest.raises(ValueError, match='checksum'):
        settings.check('selection')
    swapped = LocalArtifacts(root, dict(values, result=values['selection']))
    with pytest.raises(ValueError, match='Incompatible'):
        swapped.manifest('result')


@pytest.mark.parametrize('key', ['selection','result','events','pa','catalog','selection_features','result_features'])
def test_external_and_symlink_paths_rejected_before_read(tmp_path,key):
    root = tmp_path / 'repo'
    private = root / 'data/models'
    private.mkdir(parents=True)
    outside = tmp_path / 'external.parquet'
    outside.write_text('outside')
    (private / 'link.parquet').symlink_to(outside)
    for path in [str(outside), 'data/models/link.parquet', 'data/models/../../../external.parquet']:
        settings = LocalArtifacts(root, {key: path})
        with pytest.raises(ValueError, match='data/'):
            if key in ('events','pa'):
                settings.table(key)
            elif key.endswith('_features'):
                settings.prepared(key.split('_')[0])
            else:
                settings.private(key)


def test_native_symlink_and_automatic_feature_escape_rejected(tmp_path):
    root = tmp_path / 'repo'
    values = fixture_inputs(root)
    settings = LocalArtifacts(root, values)
    result = settings.model('result')
    (result / 'example_features.parquet').symlink_to(tmp_path / 'outside.parquet')
    with pytest.raises(ValueError):
        settings.prepared('result')
    weights = result / 'model.cbm'
    weights.rename(result / 'backup')
    weights.symlink_to(result / 'backup')
    with pytest.raises(ValueError, match='symlink'):
        settings.workspace_args()


def test_all_modes_share_retry_paths_cache_and_reset(tmp_path, monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    pytest.importorskip('plotly')
    from dataclasses import asdict
    from types import SimpleNamespace
    from test_custom_matchup import source, catalog
    from test_simulation_runner import selection, result, Features, Joint
    from mlb_at_bat import model_cli, model_reports, simulation_runner
    from mlb_at_bat.simulation_state import PAState

    root = tmp_path / 'repo'
    values = fixture_inputs(root)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(model_reports, 'PROJECT_ROOT', root)
    events = source()
    data = root / 'data/other'
    data.mkdir()
    events.to_parquet(root / values['events'])
    row = events.loc[events.game_pk == 3].iloc[[0]]
    row.assign(starting_pitch_number=1, sequence_complete=True, stable_matchup=True,
               outcome_eligible=True, starts_at_zero_count=True).to_parquet(root / values['pa'])
    verified = catalog()
    path = root / values['catalog']
    path.parent.mkdir()
    path.write_text(json.dumps(dict(format_version=1, source=verified.source, fetched_at=verified.fetched_at,
                                    players=[asdict(p) for p in verified.players.values()])))
    calls, predicted, simulations = [], [], []

    def predict(kind, directory, features):
        predicted.append((kind, directory, features))
        return pd.DataFrame({'FF': [1.]})

    class Workspace:
        store = SimpleNamespace(_games={3: row}, from_observed_query=lambda key:(None,PAState(10,20)))

        def simulate(self, key, **kwargs):
            simulations.append(tuple(key))
            return simulation_runner.simulate_context(selection(), result(), Features(), Joint(), PAState(10,20), **kwargs)

        def simulate_matchup(self, request, catalog, **kwargs):
            assert catalog.fingerprint == verified.fingerprint
            batch = self.simulate((request.pitcher_id, request.batter_id), **kwargs)
            batch.summary.update(historical_support={}, query_provenance={})
            return batch

    def load(path, selection_directory, result_directory, min_support):
        calls.append((path, selection_directory, result_directory))
        return Workspace()

    monkeypatch.setattr(simulation_runner.TrainedSimulationWorkspace, 'from_paths', load)
    monkeypatch.setattr(model_cli, 'predict_private_examples', predict)
    script = Path(__file__).resolve().parents[1] / 'scripts/model_dashboard.py'
    app = testing.AppTest.from_file(str(script), default_timeout=30).run()

    def click(label):
        next(w for w in app.button if w.label == label).click().run()
        assert not app.exception and not app.error, [e.value for e in app.error]

    def mode(label):
        app.sidebar.radio[0].set_value(label).run()
        assert not app.exception and not app.error, [e.value for e in app.error]

    for key, value in values.items():
        app.text_input(key='artifact_' + key).set_value(value)
    mode('Custom matchup')
    next(w for w in app.number_input if w.label=='Custom PA simulations').set_value(1)
    click('Simulate custom matchup')
    assert len(app.get('plotly_chart')) == 1
    mode('Matchup explorer')
    click('Simulate selected matchup')
    assert len(app.get('plotly_chart')) == 1
    mode('Private trained PA simulation')
    click('Run trained-model PA simulation')
    assert len(simulations) == 3
    assert calls == [tuple(str(root / values[k]) for k in ('events','selection','result'))]
    mode('Private historical predictions')
    click('Run actual historical predictions')
    app.selectbox[0].set_value('result')
    app.text_input(key='artifact_result_features').set_value('data/models/custom.parquet')
    click('Run actual historical predictions')
    assert predicted == [('selection', root / values['selection'], root / values['selection'] / 'example_features.parquet'),
                         ('result', root / values['result'], root / 'data/models/custom.parquet')]
    mode('Matchup explorer')
    assert len(app.get('plotly_chart')) == 0
    click('Simulate selected matchup')
    (root / values['result'] / 'model.cbm').write_bytes(b'replacement')
    app.run()
    assert len(app.get('plotly_chart')) == 0
    click('Simulate selected matchup')
    assert len(calls) == 2
    click('Restore defaults')
    assert app.text_input(key='artifact_selection').value == 'data/models/pitch_selection_catboost'
    assert app.text_input(key='artifact_result_features').value == ''
