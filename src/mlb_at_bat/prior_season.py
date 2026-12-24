"""Verified 2025 sufficient statistics for 2026 Model 1 queries."""
from functools import lru_cache
import hashlib
import json

import pandas as pd

from .artifact_security import PROJECT_ROOT

ARCHIVE = PROJECT_ROOT / 'data/acquisition/savant_2025_regular/statcast_2025_regular_season.csv.gz'
BATTING = PROJECT_ROOT / 'data/raw/hitter_stats_2025/mlb_batting.json'
ARCHIVE_HASH = '9aca53bc643a7ee8cc8ba53711eee702ade5c4c849b7debc2dd82ae11bded3c8'
BATTING_HASH = '15218d56f05919d3ffc70c3c00830efbf783bbbee7d80acfcdb1ce8eeaf2a53e'
MODES = ('off', 'pitcher', 'hitter', 'both')


def verify(path, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected prior-season source: {path.name}')


@lru_cache(maxsize=1)
def pitches():
    verify(ARCHIVE, ARCHIVE_HASH)
    cols = 'game_pk at_bat_number pitch_number game_date pitcher batter stand p_throws pitch_type description zone'.split()
    frame = pd.read_csv(ARCHIVE, usecols=cols, parse_dates=['game_date'])
    return frame.sort_values(['game_date', *cols[:3]]).reset_index(drop=True)


def batting():
    verify(BATTING, BATTING_HASH)
    records = []
    for row in json.loads(BATTING.read_bytes())['stats'][0]['splits']:
        s = row['stat']
        ab, bb, hbp = s['atBats'], s['baseOnBalls'], s['hitByPitch']
        records.append(dict(batter=row['player']['id'], pa=s['plateAppearances'], ab=ab,
            obp_den=ab+bb+hbp+s['sacFlies'], obp=s['hits']+bb+hbp, walk=bb,
            hr=s['homeRuns'], k=s['strikeOuts'], iso=s['totalBases']-s['hits']))
    return pd.DataFrame(records).set_index('batter', verify_integrity=True)


@lru_cache(maxsize=2)
def pitcher_seed(classes, mapping, window):
    from .feature_history import _snapshot, _type_labels, _physical
    frame = pitches().assign(_hand=pitches().stand.fillna('MISSING'))
    labels = _type_labels(frame, dict(classes=classes, taxonomy=dict(mapping=dict(mapping))))
    return _snapshot(frame, classes, labels, _physical(frame),
                     {'global': [], 'pitcher': ['pitcher'], 'hand': ['pitcher','_hand']}, window=window)


def selection_seed(base):
    return pitcher_seed(tuple(base['classes']), tuple(sorted(base['taxonomy']['mapping'].items())),
                        base['config']['recent_window'])


def hitter_seed(profile):
    from .hitter_profiles import discipline
    frame = pitches()
    valid = (frame.pitch_type.notna() & ~frame.pitch_type.isin(['PO','UN','UNKNOWN'])
             & ~frame.description.isin(['automatic_ball','automatic_strike']))
    frame = frame.loc[valid].reset_index(drop=True)
    stats = discipline(frame)
    if profile.spec['arm'] == 'tendencies':
        table = profile._split_counts(frame, stats)
        return table.groupby(level=profile.keys).last()
    inside = frame.zone.between(1,9) & stats.pitches.eq(1)
    stats['inside'] = inside
    stats['inside_swings'] = stats.swings * inside
    stats['outside_swings'] = stats.chase
    stats['zone_swing'] = stats.inside_swings
    stats['zone_contact'] = stats.contact * inside
    stats['outside_contact'] = stats.contact * stats.outside
    return batting().join(stats.groupby(frame.batter).sum(), how='outer').fillna(0)
