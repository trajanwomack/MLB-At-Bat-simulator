import json
from pathlib import Path
import pytest
from mlb_at_bat.player_catalog import PlayerIdentity,PlayerCatalog,build_player_catalog


def test_verified_identity_and_catalog_require_provenance_and_valid_traits():
    for args in [(True,'Player','R','R'),(1,'Player','R','B'),(1,'Player','X','R'),(1,'','R','R')]:
        with pytest.raises(ValueError):PlayerIdentity(*args)
    p=PlayerIdentity(1,'Switch hitter','S','R')
    with pytest.raises(ValueError):PlayerCatalog([p,p],source='fixture',fetched_at='today')
    c=PlayerCatalog([p],source='verified fixture',fetched_at='2026-12-01')
    assert c.player(1).bats=='S'
    with pytest.raises(TypeError):c.players[2]=p
    with pytest.raises(ValueError,match='unavailable'):c.player(2)
    assert c.fingerprint==PlayerCatalog([p],source=c.source,fetched_at=c.fetched_at).fingerprint


def test_catalog_explicit_fetch_is_bounded_private_and_preserves_snapshot(tmp_path,monkeypatch):
    import mlb_at_bat.player_catalog as mod
    monkeypatch.setattr(mod,'require_private_model_directory',lambda p:Path(p))
    seen=[]
    def fetch(url):
        seen.append(url)
        ids=list(map(int,url.split('=')[-1].split(',')))
        return json.dumps({'people':[dict(id=i,fullName=f'Player {i}',batSide={'code':'S'},pitchHand={'code':'R'}) for i in ids if i!=3]}).encode()
    output=tmp_path/'private';result=build_player_catalog([1,2,3],output,fetch=fetch,batch_size=2)
    assert len(seen)==2 and result['available_players']==2 and result['unavailable_players']==1
    assert result['raw_sha256'] and result['trait_policy']
    with pytest.raises(ValueError,match='Preserve'):build_player_catalog([1],output,fetch=fetch)
    with pytest.raises(ValueError):build_player_catalog([1],tmp_path/'other',fetch=fetch,batch_size=101)


def test_private_catalog_load_checks_source_response_integrity(tmp_path,monkeypatch):
    import mlb_at_bat.player_catalog as mod
    monkeypatch.setattr(mod,'require_private_model_directory',lambda p:Path(p))
    monkeypatch.setattr(mod,'private_artifact_path',lambda p,**kwargs:Path(p))
    def fetch(_):
        return json.dumps({'people':[dict(id=1,fullName='Verified player',batSide={'code':'R'},pitchHand={'code':'L'})]}).encode()
    root=tmp_path/'snapshot';build_player_catalog([1],root,fetch=fetch)
    loaded=PlayerCatalog.load(root/'catalog.json')
    assert loaded.player(1).throws=='L'
    (root/'people_000.json').write_bytes(b'changed')
    with pytest.raises(ValueError,match='checksum'):PlayerCatalog.load(root/'catalog.json')
