from itertools import combinations

import pandas as pd
import pytest

from mlb_at_bat.feature_history import FeatureHistoryStore
from mlb_at_bat.hitter_experiment import augment
from mlb_at_bat.hitter_profiles import GROUPS, profile_contract, schema
from mlb_at_bat.pitch_features import build_pitch_features
from test_feature_history import manifests, assert_features
from test_hitter_experiment import source


def test_complete_profile_and_subsets(monkeypatch):
    m1, m2 = manifests()
    speeds = pd.DataFrame({'h_sprint_speed': [28.], 'h_competitive_runs': [30.]}, index=[20])
    monkeypatch.setattr('mlb_at_bat.hitter_profiles.speed_table', lambda _: speeds)
    frame = source()
    bundle = build_pitch_features(frame, pitch_classes=m1['classes'],
        pitch_type_mapping=m1['taxonomy']['mapping'], include_batter=False)
    spec = profile_contract(m1, GROUPS)
    full = augment(frame, bundle, spec)
    sets = set()
    for size in range(1, 9):
        for groups in combinations(GROUPS, size):
            columns, cats = schema(m1, profile_contract(m1, groups))
            assert len(set(columns)) == len(columns)
            assert set(columns) <= set(full)
            assert ('batter_id' in cats) == ('identity' in groups)
            sets.add(tuple(columns))
    assert len(sets) == 255
    with pytest.raises(ValueError):
        profile_contract(m1, ['contact', 'contact'])
    cols, cats = schema(m1, spec)
    m1.update(feature_columns=cols, categorical_columns=cats, hitter_contract=spec)
    store = FeatureHistoryStore(frame, m1, m2)
    for i, row in bundle.metadata.iterrows():
        provider, state = store.from_observed_query((row.game_pk,row.at_bat_number,row.pitch_number))
        assert_features(provider.selection_features(state), full.loc[[i],cols].reset_index(drop=True))
    assert full.h_inside.iloc[0] == 0
    assert full.h_inside.iloc[-1] > 0
