"""Pre-pitch lineup position and a fixed, prior-season Statcast speed snapshot."""
from __future__ import annotations

import hashlib
from io import BytesIO
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from .artifact_security import PROJECT_ROOT
from .data import OUTCOMES
from .pitch_features import KEY

SPEED_URL = ('https://baseballsavant.mlb.com/leaderboard/sprint_speed'
             '?year=2025&position=&team=&min=0&csv=true')
SPEED_FILE = PROJECT_ROOT / 'data/processed/hitter_history_2025/sprint_speed.csv'
SPEED_DIGEST = '2023c6a857855122ed070bc816796e09d58791eaf9b2cb9c6606b07939e8accf'
SPEED_FIELDS = ['player_id', 'competitive_runs', 'sprint_speed']


def _parse_speed(raw):
    rows = pd.read_csv(BytesIO(raw), usecols=SPEED_FIELDS)[SPEED_FIELDS].sort_values('player_id')
    canonical = rows.to_csv(index=False, lineterminator='\n').encode()
    if hashlib.sha256(canonical).hexdigest() != SPEED_DIGEST:
        raise ValueError('Sprint speed snapshot differs from the verified 2025 player, run and speed data')
    return rows.set_index('player_id', verify_integrity=True)


def acquire_speed():
    """Explicit acquisition only. Never replace a snapshot or train a model."""
    if SPEED_FILE.exists():
        raise ValueError('Preserve existing speed snapshot')
    request = Request(SPEED_URL, headers={"User-Agent": "MLB-At-Bat-Simulator/1.0", "Accept": "text/csv"})
    with urlopen(request, timeout=30) as response:
        raw = response.read()
    _parse_speed(raw)
    SPEED_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SPEED_FILE.open('xb') as stream:
        stream.write(raw)


def speed_table(weight):
    if not SPEED_FILE.is_file():
        raise ValueError('The speed experiment needs the verified 2025 snapshot. '
                         'Run python -m mlb_at_bat.hitter_context explicitly to install it.')
    rows = _parse_speed(SPEED_FILE.read_bytes())
    n = rows.competitive_runs
    prior = np.average(rows.sprint_speed, weights=n)
    return pd.DataFrame({'h_sprint_speed': (n * rows.sprint_speed + weight * prior) / (n + weight),
                         'h_competitive_runs': n}, dtype='float32')


def lineup_slots(events):
    """Return slots keyed by pitch. Never inspect a PA ending to assign its own slot.

    Keep independent cycles per game and batting team. Missing PA numbers
    obscure which team lost a turn. Resume a cycle only when a player with
    an already known slot returns. A substitute inherits the current turn.
    """
    cols = [*KEY, 'inning_topbot', 'batter', 'events']
    ordered = events[cols].sort_values(KEY, kind='stable')
    index = pd.MultiIndex.from_frame(ordered[KEY])
    if index.has_duplicates or ordered[cols[:-1]].isna().any().any():
        raise ValueError('Lineup history requires unique, complete game, pitch and hitter keys')
    result = np.full(len(ordered), np.nan, dtype='float32')
    previous_game = None
    for i, (game, pa, pitch, side, batter, event) in enumerate(ordered.itertuples(index=False, name=None)):
        if side not in ('Top', 'Bot'):
            raise ValueError('Expected Top or Bot for the batting team')
        if game != previous_game:
            slots = {'Top': 1, 'Bot': 1}
            known = {}
            previous_pa, previous_side, previous_event = 0, None, None
        if pa != previous_pa:
            if pa != previous_pa + 1:
                slots = {'Top': None, 'Bot': None}
            elif previous_side is not None:
                if previous_event in OUTCOMES:
                    last = slots[previous_side]
                    slots[previous_side] = last % 9 + 1 if last else None
                elif previous_event != 'truncated_pa':
                    slots[previous_side] = None
        # A returning player is an anchor even after an ambiguous interruption.
        prior = known.get((side, batter))
        if prior is not None:
            slots[side] = prior
        slot = slots[side]
        if slot is not None:
            result[i] = slot
            known[side, batter] = slot
        previous_game, previous_pa, previous_side = game, pa, side
        previous_event = None if pd.isna(event) else event
    return pd.Series(result, index=index, name='h_lineup_slot')


if __name__ == '__main__':
    acquire_speed()
    print('Verified and saved 2025 sprint speed under data/processed/hitter_history_2025/')
