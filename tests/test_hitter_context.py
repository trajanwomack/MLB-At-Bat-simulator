"""Chronological controls and missing-history behavior, without network access."""
import hashlib
import numpy as np
import pandas as pd
import pytest

from mlb_at_bat import hitter_context
from mlb_at_bat.custom_matchup import MatchupRequest, MatchupHistoryService, observed_context_request
from mlb_at_bat.feature_history import FeatureHistoryStore
from mlb_at_bat.hitter_context import lineup_slots
from mlb_at_bat.hitter_profiles import HitterProfiles, contract, profile_names, schema
from test_custom_matchup import catalog, source
from test_feature_history import manifests


def game(rows):
    return pd.DataFrame(rows, columns=['game_pk','at_bat_number','pitch_number','inning_topbot','batter','events'])


def test_turns_rotate_by_team_only_after_a_completed_pa_and_follow_substitutions():
    frame = game([
        (1,1,1,'Top',20,None), (1,1,2,'Top',21,'walk'),
        (1,2,1,'Top',22,'truncated_pa'), (1,3,1,'Bot',50,'home_run'),
        (1,4,1,'Top',22,'strikeout'), (1,5,1,'Bot',51,'single'),
        *[(1,i,1,'Top',i+30,'field_out') for i in range(6,13)],
        (1,13,1,'Top',60,None), (2,1,1,'Top',11,'intent_walk'), (2,2,1,'Top',12,None)])
    slots = lineup_slots(frame.sample(frac=1, random_state=10))
    assert slots.tolist() == [1,1,2,1,2,2,3,4,5,6,7,8,9,1,1,2]
    frame.loc[1:, 'events'] = None
    assert lineup_slots(frame).iloc[:2].tolist() == [1,1]


def test_lineup_gap_uncertainty_is_not_backfilled_by_later_records():
    frame = game([(1,1,1,'Top',11,'single'),(1,2,1,'Top',12,'single'),
                  (1,10,1,'Top',19,'walk'),(1,11,1,'Top',11,'strikeout'),
                  (1,12,1,'Top',21,'home_run')])
    result = lineup_slots(frame)
    np.testing.assert_allclose(result, [1,2,np.nan,1,2])
    pd.testing.assert_series_equal(result.iloc[:3], lineup_slots(frame.iloc[:3]))


def test_lineup_custom_requests_explicit_or_missing_and_replay():
    m1, m2 = manifests()
    spec = contract('selection', 'lineup', m1)
    cols, cats = schema(m1, spec)
    m1.update(hitter_contract=spec, feature_columns=cols, categorical_columns=cats)
    store = FeatureHistoryStore(source(), m1, m2)
    service = MatchupHistoryService(store, catalog())
    for slot in [None, 4]:
        request = MatchupRequest(11,20,'2026-09-03',lineup_slot=slot)
        provider,state = service.prepare(request)
        actual = provider.selection_features(state).h_lineup_slot.iloc[0]
        assert pd.isna(actual) if slot is None else actual == slot
    for bad in [True,0,10,2.5]:
        with pytest.raises(ValueError, match='Lineup'):
            MatchupRequest(11,20,'2026-09-03',lineup_slot=bad)
    request, history = observed_context_request(store, (3,1,1))
    assert request.lineup_slot == 1
    provider, state = service.prepare(request, game_history=history)
    assert provider.selection_features(state).h_lineup_slot.iloc[0] == 1


def test_prior_season_speed_support_shrinkage_cutoff_and_integrity(monkeypatch, tmp_path):
    data = b'player_id,competitive_runs,sprint_speed\n10,5,30.0\n11,100,26.0\n'
    path = tmp_path / 'speed.csv'
    monkeypatch.setattr(hitter_context, 'SPEED_FILE', path)
    monkeypatch.setattr(hitter_context, 'SPEED_DIGEST', hashlib.sha256(data).hexdigest())
    with pytest.raises(ValueError, match='2025'):
        hitter_context.speed_table(20)
    path.write_bytes(data)
    spec = contract('selection','speed',manifests()[0])
    profiles = HitterProfiles(pd.DataFrame(), spec)
    values = profiles.transform(pd.DataFrame(dict(batter=[10,11,12,10],
        game_date=['2026-03-25']*3+['2025-12-31'])))
    assert values.h_competitive_runs.tolist() == [5,100,0,0]
    assert 26 < values.h_sprint_speed.iloc[1] < values.h_sprint_speed.iloc[0] < 30
    assert values.h_sprint_speed.iloc[2:].isna().all()
    path.write_bytes(data.replace(b'30.0', b'29.0'))
    with pytest.raises(ValueError, match='snapshot'):
        hitter_context.speed_table(20)


def test_power_and_discipline_share_only_pa_support():
    power = set(profile_names({'arm': 'power'}))
    discipline = set(profile_names({'arm': 'discipline'}))
    assert power & discipline == {'h_pa'}
    assert {'h_hr', 'h_iso', 'h_ab'} <= power
    assert {'h_k','h_walk','h_chase','h_contact','h_swing'} <= discipline
