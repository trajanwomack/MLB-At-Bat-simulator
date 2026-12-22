"""Report-only operation, private historical prediction boundaries and CLI errors."""
import json
from pathlib import Path

import pandas as pd
import pytest

from mlb_at_bat.cli import main
from mlb_at_bat.model_reports import (discover_reports, inspect_private_models,
                                     load_model_report, private_artifact_path)


def write_report(folder):
    folder.mkdir(parents=True)
    metrics = {'n_rows': 10, 'multiclass_log_loss': .8, 'accuracy': .6,
               'multiclass_brier': .4, 'top_label_ece': .02, 'macro_classwise_ece': .01,
               'class_counts': {'ball': 6, 'foul': 4}}
    report = {'classes': ['ball', 'foul'], 'selected_feature_block': 'context', 'splits': {
        'train': {'n_rows': 30, 'first_date': '2026-03-25', 'last_date': '2026-07-31'},
        'validation': {'n_rows': 10, 'first_date': '2026-08-01', 'last_date': '2026-08-31'},
        'test': {'n_rows': 10, 'first_date': '2026-09-01', 'last_date': '2026-09-27'}},
        'validation': {'blocks': {'context': {'feature_count': 2, 'multiclass_log_loss': .8}}},
        'test': {'model': metrics, 'baseline': {**metrics, 'multiclass_log_loss': 1.}}}
    (folder / 'results.json').write_text(json.dumps(report))
    return report


def test_report_only_load_needs_no_weights_or_optional_dashboard(tmp_path):
    folder = tmp_path / 'report'
    write_report(folder)
    r = load_model_report(folder)
    assert r.metrics.loc['n_rows', 'model'] == 10
    assert r.outcome_counts['count'].sum() == 10
    assert r.importance.empty and r.top_calibration.empty
    assert not (folder / 'model.cbm').exists()
    assert main(['model-report', '--report', str(folder)]) == 0


def test_private_examples_never_enter_aggregate_loader(tmp_path):
    folder = tmp_path / 'report'
    payload = write_report(folder)
    payload['predictions'] = [{'prob_ball': .7}]
    (folder / 'results.json').write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='Unrecognized|per-row'):
        load_model_report(folder)
    payload.pop('predictions')
    payload['test']['model']['examples'] = [1, 2]
    (folder / 'results.json').write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='per-row'):
        load_model_report(folder)


def test_aggregate_csv_rejects_pitch_identifiers(tmp_path):
    folder = tmp_path / 'report'
    write_report(folder)
    pd.DataFrame({'game_pk': [1], 'prob_ball': [.7]}).to_csv(folder / 'context_feature_importances.csv', index=False)
    with pytest.raises(ValueError, match='Unexpected aggregate columns'):
        load_model_report(folder)


def test_missing_malformed_and_incomplete_reports_actionable(tmp_path, capsys):
    assert main(['model-report', '--report', str(tmp_path)]) == 1
    assert 'No aggregate results.json' in capsys.readouterr().err
    (tmp_path / 'results.json').write_text('not json')
    with pytest.raises(ValueError, match='Invalid JSON'):
        load_model_report(tmp_path)
    (tmp_path / 'results.json').write_text('{}')
    with pytest.raises(ValueError, match='Incomplete'):
        load_model_report(tmp_path)


def test_report_discovery_ignores_private_artifacts(tmp_path):
    write_report(tmp_path / 'pitch-result-2026')
    (tmp_path / 'weights.cbm').write_bytes(b'not a report')
    assert list(discover_reports(tmp_path)) == ['pitch-result-2026']
    with pytest.raises(ValueError, match='aggregate results.json'):
        load_model_report(tmp_path / 'weights.cbm')


def test_private_paths_reject_external_and_symlink_escapes(tmp_path):
    root = tmp_path / 'project'
    (root / 'data/models').mkdir(parents=True)
    expected = root / 'data/models/result/model.cbm'
    assert private_artifact_path('data/models/result/model.cbm', project_root=root) == expected
    with pytest.raises(ValueError, match='inside data/models'):
        private_artifact_path('reports/model.cbm', project_root=root)
    outside = tmp_path / 'outside'
    outside.mkdir()
    (root / 'data/models/escape').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='inside data/models|escapes'):
        private_artifact_path('data/models/escape/file.cbm', project_root=root)


def test_model_inventory_reads_metadata_without_loading_weights(tmp_path):
    root = tmp_path / 'project'
    folder = root / 'data/models/example'
    folder.mkdir(parents=True)
    (folder / 'model_manifest.json').write_text(json.dumps({'classes': ['ball', 'foul'], 'selected_feature_block': 'context'}))
    (folder / 'model.cbm').write_bytes(b'not a real model: inventory must not load it')
    records = inspect_private_models(project_root=root)
    assert records == [{'name': 'example', 'classes': 2, 'selected_feature_block': 'context', 'weights_available': True}]


def test_cli_rejects_public_prediction_paths_before_model_loading(capsys):
    assert main(['predict-example', '--model-kind', 'result', '--model-dir', 'reports/model',
                 '--features', 'data/models/prepared.parquet']) == 1
    assert 'inside data/models' in capsys.readouterr().err


def test_existing_cli_still_supports_help():
    with pytest.raises(SystemExit) as exc:
        main(['--help'])
    assert exc.value.code == 0


def test_committed_sprint1_report_loads_without_private_model_access():
    folder = Path(__file__).resolve().parents[1] / 'reports/pitch-model-2026'
    report = load_model_report(folder)
    assert report.results['selected_feature_block'] == 'sequence'
    assert int(report.metrics.loc['n_rows', 'model']) == 106000
    assert len(report.class_calibration) == 225


def test_private_prediction_rejects_manifest_path_escape(tmp_path, monkeypatch):
    import mlb_at_bat.model_reports as reports
    from mlb_at_bat.model_cli import predict_private_examples
    root = tmp_path / 'project'
    folder = root / 'data/models/example'
    folder.mkdir(parents=True)
    monkeypatch.setattr(reports, 'PROJECT_ROOT', root)
    (folder / 'model.cbm').write_bytes(b'placeholder')
    (folder / 'model_manifest.json').write_text(json.dumps({'model_file': '../../public.cbm'}))
    with pytest.raises(ValueError, match='manifest must reference'):
        predict_private_examples('selection', folder, folder / 'features.parquet')
    (folder / 'model.cbm').unlink()
    outside = tmp_path / 'public.cbm'
    outside.write_bytes(b'private weights must not come from public locations')
    (folder / 'model.cbm').symlink_to(outside)
    (folder / 'model_manifest.json').write_text(json.dumps({'model_file': 'model.cbm'}))
    with pytest.raises(ValueError, match='weights must remain'):
        predict_private_examples('selection', folder, folder / 'features.parquet')


def test_mock_cli_is_reproducible_without_weights(capsys):
    assert main(['model-smoke', '--seed', '91']) == 0
    first = json.loads(capsys.readouterr().out)
    assert main(['model-smoke', '--seed', '91']) == 0
    second = json.loads(capsys.readouterr().out)
    assert first == second
    assert first['mode'] == 'mock_only' and not first['trained_models_loaded']
    assert sum(first['terminal_outcomes'].values()) == first['plate_appearances'] == 10


def test_label_audit_cli_writes_aggregate_only_and_preserves_input(tmp_path, capsys):
    source = tmp_path / 'events.parquet'
    pd.DataFrame({'description': ['ball', 'foul_tip', 'automatic_ball'],
                  'pitch_type': ['FF', 'FF', None], 'balls': [0, 0, 1],
                  'strikes': [0, 1, 1]}).to_parquet(source, index=False)
    before = source.read_bytes()
    output = tmp_path / 'audit.json'
    assert main(['audit-pitch-results', '--input', str(source), '--output', str(output)]) == 0
    result = json.loads(output.read_text())
    assert result['input_rows'] == 3 and result['eligible_rows'] == 2
    assert 'predictions' not in result and 'records' not in result
    assert source.read_bytes() == before
    capsys.readouterr()
    assert main(['audit-pitch-results', '--input', str(source), '--output', str(output)]) == 1
    assert 'existing reports are preserved' in capsys.readouterr().err


def test_train_cli_validates_config_and_private_destination_before_reading(capsys):
    assert main(['train-pitch-result', '--input', 'missing.parquet', '--output', 'reports/public-model']) == 1
    assert 'private data/models' in capsys.readouterr().err
    assert main(['train-pitch-result', '--input', 'missing.parquet', '--output', 'data/models/uncreated', '--threads', '0']) == 1
    assert 'threads must be a positive integer' in capsys.readouterr().err


def test_optional_dashboard_report_and_idle_prediction_modes_do_not_load_weights(monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    import mlb_at_bat.model_cli as workflows
    def forbidden_prediction(*args, **kwargs):
        raise AssertionError('Idle dashboard modes must not load trained models')
    monkeypatch.setattr(workflows, 'predict_private_examples', forbidden_prediction)
    script = Path(__file__).resolve().parents[1] / 'scripts/model_dashboard.py'
    app = testing.AppTest.from_file(str(script)).run(timeout=20)
    assert not app.exception
    assert len(app.dataframe) >= 3
    app.sidebar.radio[0].set_value('Private historical predictions').run(timeout=20)
    assert not app.exception
    assert len(app.main.button) == 1
