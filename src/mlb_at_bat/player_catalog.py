"""Verified identity/handedness metadata; never a season-stat feature join."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from numbers import Integral
from pathlib import Path
from typing import Iterable
from types import MappingProxyType
import urllib.request

from .artifact_security import require_private_model_directory
from .model_reports import private_artifact_path

DEFAULT_CATALOG = 'data/models/player_catalog_2026_v1/catalog.json'
TRAIT_POLICY = ('Current MLB identity-registry batting/throwing traits, not a point-in-time '
                'historical registry. Switch batting side uses the explicit conventional '
                'opposite-pitcher-hand policy unless a compatible side is supplied. '
                'Historical outcome features use strictly prior-date observations.')


@dataclass(frozen=True)
class PlayerIdentity:
    player_id: int
    name: str
    bats: str
    throws: str

    def __post_init__(self):
        if isinstance(self.player_id, bool) or not isinstance(self.player_id, Integral) or self.player_id < 1:
            raise ValueError('Player identity requires a positive integer ID')
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError('Player identity requires a display name')
        if self.bats not in {'L', 'R', 'S'} or self.throws not in {'L', 'R'}:
            raise ValueError('Verified batting/throwing traits must be L/R/S and L/R')


class PlayerCatalog:
    def __init__(self, players: Iterable[PlayerIdentity], *, source: str, fetched_at: str):
        values = tuple(players)
        if not source or not fetched_at or len({p.player_id for p in values}) != len(values):
            raise ValueError('Catalog requires unique verified identities and source provenance')
        self.players = MappingProxyType({p.player_id: p for p in values})
        self.fingerprint = hashlib.sha256(json.dumps([asdict(p) for p in sorted(values, key=lambda p:p.player_id)], sort_keys=True).encode()+source.encode()+fetched_at.encode()).hexdigest()
        self.source, self.fetched_at = source, fetched_at

    def player(self, identity: int) -> PlayerIdentity:
        if identity not in self.players:
            raise ValueError(f'Verified player metadata unavailable for ID {identity}; refresh the private player catalog')
        return self.players[identity]

    @classmethod
    def load(cls, path=DEFAULT_CATALOG, *, project_root=None):
        path = private_artifact_path(path, project_root=project_root)
        if not path.is_file():
            raise ValueError('Private player catalog unavailable. Run build-player-catalog explicitly; no automatic fetch is attempted.')
        data = json.loads(path.read_text())
        if data.get('format_version') != 1:
            raise ValueError('Unsupported player catalog format')
        for name, expected in data.get('raw_sha256', {}).items():
            if Path(name).name != name:
                raise ValueError('Catalog source response path must remain within its snapshot')
            source_path = path.parent / name
            if source_path.is_symlink() or not source_path.is_file() or hashlib.sha256(source_path.read_bytes()).hexdigest() != expected:
                raise ValueError('Verified catalog source response checksum mismatch')
        return cls([PlayerIdentity(**p) for p in data['players']], source=data['source'], fetched_at=data['fetched_at'])


def build_player_catalog(player_ids, output, *, fetch=None, batch_size=100):
    """Explicit bounded public MLB API acquisition; raw responses stay private."""
    output = require_private_model_directory(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Preserve existing metadata snapshots; choose a new catalog directory')
    ids = sorted(set(player_ids))
    if not ids or any(isinstance(x, bool) or not isinstance(x, Integral) or x < 1 for x in ids):
        raise ValueError('Positive integer player IDs are required')
    if not 1 <= batch_size <= 100:
        raise ValueError('Catalog batch size must be between 1 and 100')
    output.mkdir(parents=True, exist_ok=True)
    def download(url):
        with urllib.request.urlopen(url, timeout=30) as response:
            return response.read()
    fetch = fetch or download
    players, hashes, excluded = {}, {}, {}
    for batch, start in enumerate(range(0, len(ids), batch_size)):
        wanted = set(ids[start:start+batch_size])
        url = 'https://statsapi.mlb.com/api/v1/people?personIds=' + ','.join(map(str, sorted(wanted)))
        raw = fetch(url)
        filename = f'people_{batch:03}.json'
        (output / filename).write_bytes(raw)
        hashes[filename] = hashlib.sha256(raw).hexdigest()
        for item in json.loads(raw).get('people', []):
            identity = item.get('id')
            if identity not in wanted:
                raise ValueError('MLB API returned an unexpected player identity')
            try:
                player = PlayerIdentity(identity, item.get('fullName'), item.get('batSide', {}).get('code'), item.get('pitchHand', {}).get('code'))
            except ValueError:
                excluded[str(identity)] = 'missing_or_unsupported_verified_traits'
            else:
                players[identity] = player
    fetched_at = datetime.now(timezone.utc).isoformat()
    document = dict(format_version=1, source='MLB Stats API /api/v1/people', fetched_at=fetched_at,
        trait_policy=TRAIT_POLICY, requested_players=len(ids), available_players=len(players),
        unavailable_players=len(set(ids)-set(players)), excluded=excluded, raw_sha256=hashes,
        players=[asdict(players[k]) for k in sorted(players)])
    (output / 'catalog.json').write_text(json.dumps(document, indent=2, sort_keys=True)+'\n')
    return document
