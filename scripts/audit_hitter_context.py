"""Aggregate coverage and independent lineup validation. Never train or write examples."""
from __future__ import annotations

import argparse
import json
import time
from urllib.request import urlopen

import pandas as pd

from mlb_at_bat.artifact_security import PROJECT_ROOT
from mlb_at_bat.hitter_context import lineup_slots, speed_table
from mlb_at_bat.pitch_features import KEY

CACHE = PROJECT_ROOT / 'data/acquisition/hitter_lineup_sample_2026'


def sample_games(frame):
    """Include at-bat number gaps and mid-PA hitter changes in addition to a random sample."""
    pa = frame.groupby('game_pk').at_bat_number
    gaps = set(pa.max()[pa.max() != pa.nunique()].index)
    batters = frame.groupby(KEY[:2]).batter.nunique()
    changes = set(batters[batters > 1].index.get_level_values(0))
    games = set(pa.size().sample(100, random_state=42).index) | changes | gaps
    return sorted(games), len(gaps), int((batters > 1).sum())


def official_slots(games, fetch):
    records = []
    if fetch:
        CACHE.mkdir(parents=True, exist_ok=True)
    for game in games:
        path = CACHE / f'{game}.json'
        if fetch and not path.exists():
            with urlopen(f'https://statsapi.mlb.com/api/v1/game/{game}/boxscore', timeout=20) as response:
                raw = response.read()
            if not json.loads(raw)['teams']:
                raise ValueError('Empty official box score')
            with path.open('xb') as output:
                output.write(raw)
            time.sleep(.25)
        if not path.is_file():
            raise ValueError('Local MLB box scores are missing. Run with --fetch-boxes to populate the cache.')
        teams = json.loads(path.read_bytes())['teams']
        for half, side in [('Top', 'away'), ('Bot', 'home')]:
            for player in teams[side]['players'].values():
                if 'battingOrder' in player:
                    code = int(player['battingOrder'])
                    records.append(dict(game_pk=game, inning_topbot=half, batter=player['person']['id'],
                                        official=code // 100, substitute=bool(code % 100)))
    return pd.DataFrame(records)


def audit(fetch=False):
    path = PROJECT_ROOT / 'data/processed/game_logs_2026/pitch_events.parquet'
    frame = pd.read_parquet(path, columns=[*KEY, 'inning_topbot', 'batter', 'events'])
    frame['slot'] = lineup_slots(frame).reindex(pd.MultiIndex.from_frame(frame[KEY])).to_numpy()
    speed = speed_table(20)
    known = frame.batter.isin(speed.index)
    games, gaps, changes = sample_games(frame)
    # Official data is joined only after reconstruction, never used as a feature.
    sample = frame.loc[frame.game_pk.isin(games)].merge(official_slots(games, fetch),
        how='left', on=['game_pk', 'inning_topbot', 'batter'], validate='many_to_one')
    paired = sample.dropna(subset=['slot', 'official'])
    return dict(pitches=len(frame), games=frame.game_pk.nunique(), hitters=frame.batter.nunique(),
        speed_snapshot_rows=len(speed), speed_hitters=frame.loc[known].batter.nunique(),
        speed_pitches=int(known.sum()), lineup_pitches=int(frame.slot.count()),
        games_with_pa_gap=gaps, mid_pa_batter_changes=changes,
        box_score_games=len(games), sample_pitches=len(sample), sample_pas=len(sample.drop_duplicates(KEY[:2])),
        official_missing=int(sample.official.isna().sum()), paired_pitches=len(paired),
        paired_substitute_pitches=int(paired.substitute.sum()), disagreements=int(paired.slot.ne(paired.official).sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch-boxes', action='store_true', help='Download only missing sampled public MLB box scores')
    print(json.dumps(audit(parser.parse_args().fetch_boxes), indent=2))
