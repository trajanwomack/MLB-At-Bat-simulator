from pathlib import Path
import json
import subprocess

import pytest

from mlb_at_bat.artifact_security import artifact_violation, check_tracked_artifacts, require_private_model_directory


def test_private_output_and_sprint_one_preservation(tmp_path):
    assert require_private_model_directory('data/models/new', tmp_path) == tmp_path / 'data/models/new'
    for path in ['reports/model', 'data/models', 'data/models/pitch_selection_catboost',
                 'data/models/pitch_selection_catboost/nested', '../outside']:
        with pytest.raises(ValueError):
            require_private_model_directory(path, tmp_path)
    (tmp_path / 'data/models').mkdir(parents=True)
    (tmp_path / 'data/models/escape').symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError):
        require_private_model_directory('data/models/escape/weights', tmp_path)


def test_renamed_binary_archives_and_prediction_rows_blocked(tmp_path):
    disguised = tmp_path / 'innocent.txt'
    disguised.write_bytes(b'CBM1private weights')
    assert artifact_violation(disguised, disguised.name)
    disguised.write_bytes(b'PK\x03\x04private zip')
    assert artifact_violation(disguised, disguised.name)
    for name in ['weights.cbm', 'bundle.zip', 'test_predictions.csv', 'features.parquet']:
        assert artifact_violation(tmp_path / name, name)
    rows = tmp_path / 'examples.csv'
    rows.write_text('game_pk,at_bat_number,pitch_number\n1,1,1\n')
    assert artifact_violation(rows, 'reports/examples.csv')
    assert artifact_violation(rows, 'datasets/2026/game_table_examples/pitch_events.csv') is None


def test_repo_guard_and_gitignore_cover_models_and_predictions(tmp_path):
    root = Path(__file__).resolve().parents[1]
    assert check_tracked_artifacts(root) == []
    names = ['data/models/new/model.cbm', 'reports/accidental.cbm', 'weights.pkl',
             'reports/test_predictions.parquet', 'data/models/new/example_features.parquet']
    for name in names:
        p = subprocess.run(['git', 'check-ignore', '--no-index', name], cwd=root, capture_output=True)
        assert p.returncode == 0, name


def test_staged_guard_reads_index_not_modified_worktree(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    model = tmp_path / 'innocent.txt'
    model.write_bytes(b'CBM1private')
    subprocess.run(['git', 'add', 'innocent.txt'], cwd=tmp_path, check=True)
    model.write_text('now harmless in worktree')
    assert check_tracked_artifacts(tmp_path, staged_only=True)


def test_private_output_rejects_internal_public_symlink(tmp_path):
    (tmp_path / 'reports/models').mkdir(parents=True)
    (tmp_path / 'data').symlink_to(tmp_path / 'reports', target_is_directory=True)
    with pytest.raises(ValueError):
        require_private_model_directory('data/models/new', tmp_path)


def test_per_event_trace_is_private_even_if_renamed_or_index_differs(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    trace = tmp_path / 'innocent.json'
    trace.write_text(json.dumps([{'replicate': 0, 'step': 1, 'pre_balls': 0, 'pitch_result': 'ball'}]))
    assert artifact_violation(trace, trace.name)
    subprocess.run(['git', 'add', trace.name], cwd=tmp_path, check=True)
    trace.write_text('{"attempts": 100, "completed": 99}')
    assert check_tracked_artifacts(tmp_path, staged_only=True)
    assert artifact_violation(tmp_path / 'trace.json', 'trace.json')
