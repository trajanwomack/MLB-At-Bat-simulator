import pandas as pd
import pytest

from mlb_at_bat import prior_season
from mlb_at_bat.feature_history import FeatureHistoryStore
from mlb_at_bat.hitter_experiment import augment
from mlb_at_bat.hitter_profiles import GROUPS, profile_contract, schema
from mlb_at_bat.pitch_features import build_pitch_features
from test_feature_history import manifests, assert_features
from test_hitter_experiment import source


@pytest.mark.parametrize('mode',prior_season.MODES)
def test_switches_keep_targets_and_replay(monkeypatch,mode):
    m1,m2 = manifests()
    events = source()
    history = events.assign(game_date=events.game_date.map(lambda value: value.replace(year=2025)))
    monkeypatch.setattr(prior_season,'pitches',lambda:history)
    official = pd.DataFrame(dict(batter=[20],pa=[3],ab=[2],obp_den=[3],obp=[2],
                                  walk=[1],hr=[1],k=[0],iso=[3])).set_index('batter')
    monkeypatch.setattr(prior_season,'batting',lambda:official)
    speeds = pd.DataFrame(dict(h_sprint_speed=[28.],h_competitive_runs=[12.]),index=[20])
    monkeypatch.setattr('mlb_at_bat.hitter_profiles.speed_table',lambda _:speeds)
    prior_season.pitcher_seed.cache_clear()
    try:
        seed = prior_season.selection_seed(m1) if mode in ('both','pitcher') else None
        kwargs=dict(pitch_classes=m1['classes'],pitch_type_mapping=m1['taxonomy']['mapping'],include_batter=False)
        bundle = build_pitch_features(events,**kwargs,pitcher_seed=seed)
        reference = build_pitch_features(events,**kwargs)
        pd.testing.assert_series_equal(bundle.y,reference.y)
        pd.testing.assert_frame_equal(bundle.metadata,reference.metadata)
        spec = profile_contract(m1,GROUPS,mode)
        frame = augment(events,bundle,spec)
        assert (frame.pitcher_prior_support.iloc[0]>0)==(mode in ('pitcher','both'))
        assert frame.h_pa.iloc[0]==(3 if mode in ('hitter','both') else 0)
        cols,cats=schema(m1,spec)
        m1.update(feature_columns=cols,categorical_columns=cats,hitter_contract=spec)
        store=FeatureHistoryStore(events,m1,m2)
        for i,row in bundle.metadata.iterrows():
            provider,state=store.from_observed_query((row.game_pk,row.at_bat_number,row.pitch_number))
            assert_features(provider.selection_features(state),frame.loc[[i],cols].reset_index(drop=True))
    finally:
        prior_season.pitcher_seed.cache_clear()


def test_invalid_prior_mode():
    with pytest.raises(ValueError, match='prior season mode'):
        profile_contract(manifests()[0],GROUPS,'previous-and-current')


def test_paired_interaction_and_row_alignment(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from mlb_at_bat import prior_comparison as comparison
    monkeypatch.setattr(comparison,'require_private_model_directory',lambda p:p)
    monkeypatch.setattr(comparison,'frozen_models',lambda:{})
    paths=[]
    for mode,gain in zip(prior_season.MODES,[.01,.03,.04,.09]):
        path=tmp_path/mode
        path.mkdir()
        paths.append(path)
        pd.DataFrame(dict(period='august',game_pk=[2,1],at_bat_number=1,pitch_number=1,
                          target='FF',baseline_gain=gain)).to_parquet(path/'private_paired_gains.parquet')
    def model(path,models):
        spec=dict(groups=GROUPS,prior_season=path.parent.name)
        return 'selection',SimpleNamespace(model=SimpleNamespace(manifest=dict(hitter_contract=spec)))
    monkeypatch.setattr(comparison,'load_evaluated',model)
    assert comparison.compare_cells(paths)['interaction']['august']['mean_gain']==pytest.approx(.03)
    file=paths[-1]/'private_paired_gains.parquet'
    pd.read_parquet(file).iloc[:1].to_parquet(file)
    with pytest.raises(ValueError,match='targets differ'):
        comparison.compare_cells(paths)
