"""Prepared-query optimization retains the frozen model's serving contract."""
import numpy as np
import pandas as pd
import pytest

from mlb_at_bat.feature_history import HistoricalFeatureProvider
from mlb_at_bat.pitch_model import PitchSelectionModel, prepare_model_frame
from mlb_at_bat.pitch_result_model import PitchResultModel
from mlb_at_bat.simulator import PreparedModelAdapter


@pytest.mark.parametrize('row', [
    {'category': 'FF', 'number': 12, 'missing': np.nan, 'identity': 10},
    {'category': None, 'number': '12.5', 'missing': pd.NA, 'identity': 10.5},
    {'category': pd.NA, 'number': True, 'missing': None, 'identity': 'MISSING'},
])
def test_vectorized_query_matches_frozen_preparation(row):
    manifest = {'feature_columns': ['category', 'number', 'identity', 'missing'],
                'categorical_columns': ['category', 'identity']}
    expected = prepare_model_frame(pd.DataFrame([row]), manifest['feature_columns'],
                                   manifest['categorical_columns'])
    pd.testing.assert_frame_equal(HistoricalFeatureProvider._frame(row, manifest), expected)


@pytest.mark.parametrize('row, manifest, message', [
    ({'x': np.inf}, {'feature_columns': ['x'], 'categorical_columns': []}, 'Infinite numeric'),
    ({'x': 'invalid'}, {'feature_columns': ['x'], 'categorical_columns': []}, 'Unable to parse'),
    ({}, {'feature_columns': ['x'], 'categorical_columns': []}, 'Unsupported frozen'),
    ({'x': 1}, {'feature_columns': ['x', 'x'], 'categorical_columns': []}, 'unique'),
    ({'x': 1}, {'feature_columns': ['x'], 'categorical_columns': ['missing']}, 'Categorical'),
])
def test_vectorized_query_rejects_invalid_schema_and_values(row, manifest, message):
    with pytest.raises(ValueError, match=message):
        HistoricalFeatureProvider._frame(row, manifest)


@pytest.fixture(scope='module')
def native_model():
    catboost = pytest.importorskip('catboost')
    frame = pd.DataFrame({'x': np.arange(8, dtype='float32'), 'category': ['a', 'b'] * 4})
    native = catboost.CatBoostClassifier(iterations=3, depth=2, verbose=False, thread_count=1, allow_writing_files=False)
    native.fit(frame, ['ball', 'foul'] * 4, cat_features=['category'])
    return native


@pytest.mark.parametrize('wrapper', [PitchSelectionModel, PitchResultModel])
def test_prepared_adapter_native_parity_and_class_order(native_model, wrapper, monkeypatch):
    manifest = {'classes': ['foul', 'ball'], 'feature_columns': ['x', 'category'],
                'categorical_columns': ['category']}
    # The source query arrives in a different order; serving restores the
    # frozen training order before entering the native predictor.
    model = wrapper(native_model, manifest)
    frame = prepare_model_frame(pd.DataFrame({'category': ['a', 'b', 'a'], 'x': [1, 3, np.nan]},
                                             index=[4, 7, 12]),
                                manifest['feature_columns'], manifest['categorical_columns'])
    expected = model.predict_proba(frame)
    adapter = PreparedModelAdapter.from_model(model)
    monkeypatch.setattr(model, 'predict_proba', lambda _: pytest.fail('Prepared query was converted again'))
    actual = adapter.predict_proba(frame)
    pd.testing.assert_frame_equal(actual, expected)
    assert list(actual.columns) == ['foul', 'ball']
    np.testing.assert_allclose(actual.sum(axis=1), 1)
    empty = adapter.predict_proba(frame.iloc[:0])
    assert empty.empty and list(empty.columns) == manifest['classes']


@pytest.mark.parametrize('wrapper', [PitchSelectionModel, PitchResultModel])
def test_adapter_unprepared_inputs_retain_frozen_validation(native_model, wrapper):
    manifest = {'classes': ['ball', 'foul'], 'feature_columns': ['x', 'category'],
                'categorical_columns': ['category']}
    model = wrapper(native_model, manifest)
    adapter = PreparedModelAdapter.from_model(model)
    raw = pd.DataFrame({'x': ['2', '3'], 'category': [None, 'a']}, index=[5, 8])
    pd.testing.assert_frame_equal(adapter.predict_proba(raw), model.predict_proba(raw))
    for bad, match in [
        (raw.drop(columns='x'), 'Missing model'),
        (raw.assign(x='bad'), 'Unable to parse'),
        (raw.assign(x=np.float32(np.inf)), 'Infinite numeric'),
        (pd.DataFrame([[1, 2, 'a']], columns=['x', 'x', 'category']), 'unique'),
    ]:
        with pytest.raises(ValueError, match=match):
            adapter.predict_proba(bad)
