"""Chronological result-model fitting, aggregate metrics and private artifacts."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mlb_at_bat.pitch_result_model import (
    BLOCK_ORDER, PitchResultModel, ResultTrainingConfig, benchmark_pitch_result,
    export_pitch_result_report, outcome_performance, select_result_block,
    train_pitch_result_model,
)


def test_result_block_selection_is_validation_log_loss_with_simplicity():
    assert select_result_block({'context': 1.4, 'pitch': 1.3, 'pitcher': 1.2995}) == 'pitch'
    assert select_result_block({'context': 1.4, 'pitch': 1.3, 'batter': 1.29}) == 'batter'
    for scores in ({}, {'bad': 1.}, {'context': np.nan}):
        with pytest.raises(ValueError):
            select_result_block(scores)


def test_per_outcome_metrics_have_known_values_and_null_undefined_rates():
    metrics = outcome_performance(['ball', 'ball', 'foul'],
        [[.8, .2, 0], [.7, .3, 0], [.6, .4, 0]], ['ball', 'foul', 'hbp'])
    assert metrics['confusion_matrix'] == [[2, 0, 0], [1, 0, 0], [0, 0, 0]]
    assert metrics['per_outcome']['ball']['precision'] == pytest.approx(2 / 3)
    assert metrics['per_outcome']['ball']['recall'] == 1
    assert metrics['per_outcome']['foul']['precision'] is None
    assert metrics['per_outcome']['foul']['recall'] == 0
    assert metrics['per_outcome']['hbp']['conditional_log_loss'] is None
    assert metrics['per_outcome']['hbp']['recall'] is None
    assert metrics['per_outcome']['foul']['conditional_log_loss'] == pytest.approx(-np.log(.4))


@pytest.mark.parametrize('changes', [
    {'iterations': 0}, {'depth': 11}, {'threads': 5}, {'threads': True},
    {'learning_rate': np.nan}, {'smoothing': np.inf}, {'simplicity_tolerance': -1},
    {'train_end': '2026-10-01'}, {'validation_end': 'bad'}, {'border_count': 1.5},
])
def test_configuration_rejects_invalid_values(changes):
    with pytest.raises(ValueError):
        ResultTrainingConfig(**changes).validate()


def fake_bundle():
    from mlb_at_bat.pitch_result_labels import RESULT_CLASSES
    labels = list(RESULT_CLASSES)
    nclass = len(labels)
    y = pd.Series(labels * 8, name='pitch_result')
    size = len(y)
    dates = ['2026-07-31'] * (nclass * 4) + ['2026-08-15'] * (nclass * 2) + ['2026-09-15'] * (nclass * 2)
    X = pd.DataFrame({'balls': np.arange(size) % 4,
                      'selected_pitch_type': ['FF', 'SL'] * (size // 2),
                      'pitcher': ['10', '11'] * (size // 2),
                      'batter_swing': np.arange(size) % 5 / 5,
                      'previous': ['ball', 'foul'] * (size // 2)})
    return SimpleNamespace(X=X, y=y,
        metadata=pd.DataFrame({'game_date': dates, 'game_pk': np.arange(size),
                               'at_bat_number': 1, 'pitch_number': 1}),
        blocks={'context': ['balls'], 'pitch': ['selected_pitch_type'],
                'pitcher': ['pitcher'], 'batter': ['batter_swing'], 'sequence': ['previous']},
        categorical_columns=['selected_pitch_type', 'pitcher', 'previous'],
        baseline_probabilities=pd.DataFrame(np.full((size, nclass), 1 / nclass), columns=labels),
        feature_definitions={}, audit={'input_rows': size, 'eligible': size})


def test_private_training_all_blocks_serialization_and_safe_export(tmp_path, monkeypatch):
    pytest.importorskip('catboost')
    import mlb_at_bat.pitch_result_model as module
    bundle = fake_bundle()
    from mlb_at_bat.pitch_result_labels import RESULT_CLASSES
    monkeypatch.setattr(module, '_feature_bundle', lambda events, config: (bundle, list(RESULT_CLASSES)))
    output = tmp_path / 'data/models/result_test'
    config = ResultTrainingConfig(iterations=3, depth=2, threads=1, early_stopping_rounds=2)
    result = train_pitch_result_model(pd.DataFrame(), output, config=config, project_root=tmp_path)
    assert list(result['validation']['blocks']) == list(BLOCK_ORDER)
    assert result['protocol']['final_test_evaluations'] == 1
    assert not result['protocol']['combined_simulator_holdout']
    fitted = PitchResultModel.load(output, project_root=tmp_path)
    expected = pd.read_parquet(output / 'test_predictions.parquet')
    p = fitted.predict_proba(bundle.X.iloc[-16:])
    np.testing.assert_allclose(p.to_numpy(), expected[[f'prob_{label}' for label in p]].to_numpy())
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert fitted.predict_proba(bundle.X.iloc[:0]).empty
    export = tmp_path / 'reports/result'
    export_pitch_result_report(output, export, project_root=tmp_path)
    assert (export / 'results.json').is_file()
    assert (export / 'model_summary.json').is_file()
    assert not list(export.glob('*.cbm'))
    assert not list(export.glob('*.parquet'))
    assert not (export / 'model_manifest.json').exists()
    assert not (export / 'artifact_checksums.json').exists()
    assert not (export / 'model_summary.json').read_text().find('model_file') >= 0
    with pytest.raises(ValueError, match='empty'):
        train_pitch_result_model(pd.DataFrame(), output, config=config, project_root=tmp_path)
    (output / 'model.cbm').write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='SHA-256'):
        PitchResultModel.load(output, project_root=tmp_path)


def test_result_outputs_reject_public_or_sprint1_paths(tmp_path):
    for output in [tmp_path / 'reports/weights', tmp_path / 'data/models/pitch_selection_catboost',
                   tmp_path / 'data/models/pitch_selection_catboost/subdir']:
        with pytest.raises(ValueError):
            train_pitch_result_model(pd.DataFrame(), output, project_root=tmp_path)


def test_benchmark_does_not_score_final_test(tmp_path, monkeypatch):
    pytest.importorskip('catboost')
    import mlb_at_bat.pitch_result_model as module
    from mlb_at_bat.pitch_result_labels import RESULT_CLASSES
    bundle = fake_bundle()
    # An invalid test-only target must never enter benchmark fitting or scoring.
    bundle.y.iloc[-16:] = 'future_unknown'
    monkeypatch.setattr(module, '_feature_bundle', lambda events, config: (bundle, list(RESULT_CLASSES)))
    result = benchmark_pitch_result(pd.DataFrame(), config=ResultTrainingConfig(threads=1, depth=2),
                                    train_rows=16, validation_rows=8, iterations=2)
    assert result['test_evaluated'] is False
    assert result['train_rows'] == 16
    assert result['validation_rows'] == 8
    assert result['iterations'] == 2


def test_no_semantic_pooling_when_training_class_absent(tmp_path, monkeypatch):
    import mlb_at_bat.pitch_result_model as module
    from mlb_at_bat.pitch_result_labels import RESULT_CLASSES
    bundle = fake_bundle()
    bundle.y.iloc[:32] = 'ball'
    monkeypatch.setattr(module, '_feature_bundle', lambda events, config: (bundle, list(RESULT_CLASSES)))
    with pytest.raises(ValueError, match='training support'):
        train_pitch_result_model(pd.DataFrame(), tmp_path / 'data/models/missing_class', project_root=tmp_path)
