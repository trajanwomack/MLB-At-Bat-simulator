"""Versioned, observed-only hitter snapshots shared by fitting and PA replay."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import OUTCOMES
from .hitter_context import SPEED_DIGEST, lineup_slots, speed_table
from .pitch_features import KEY, SWINGS, WHIFFS, TAKES, _prior_daily
from .pitch_result_labels import EXCLUDED_RESUMED_GAMES, engineer_pitch_result_labels

VERSION = 'hitter-2026-v1'
SCREEN_ARMS = ('identity', 'power', 'discipline', 'tendencies', 'lineup', 'speed')
ARMS = (*SCREEN_ARMS, 'offense')  # Legacy combined block is opt-in only.
PA_RATES = {'hr': 'pa', 'iso': 'ab', 'obp': 'obp_den', 'walk': 'pa', 'k': 'pa'}
DISCIPLINE = {'swing': 'pitches', 'contact': 'swings', 'chase': 'outside'}


GROUPS = ('identity', 'power', 'discipline', 'contact', 'outcomes', 'tendencies', 'lineup', 'speed')
ZONE_RATES = {'zone_swing': 'inside', 'zone_contact': 'inside_swings',
              'outside_contact': 'outside_swings'}


def profile_contract(selection, groups, history='off'):
    from .prior_season import MODES
    if history not in MODES:
        raise ValueError('Unknown prior season mode')
    if not groups or set(groups) - set(GROUPS) or len(set(groups)) != len(groups):
        raise ValueError('Choose unique nonempty profile groups')
    spec = contract('selection', 'offense', selection)
    spec.update(arm='profile', profile_version=1, groups=[g for g in GROUPS if g in groups])
    if history != 'off':
        spec.update(prior_season=history, profile_version=2)
    if 'speed' in groups:
        spec.update(speed_season=2025, speed_snapshot_sha256=SPEED_DIGEST)
    if 'lineup' in groups:
        spec['lineup_policy'] = 'prior-turns-with-returning-player-anchors-v1'
    return spec


def group_columns(spec):
    return {
        'identity': ['batter_id'],
        'power': ['h_hr', 'h_iso', 'h_pa', 'h_ab'],
        'discipline': ['h_swing', 'h_chase', 'h_zone_swing', 'h_pitches', 'h_zone_known',
                       'h_inside', 'h_outside'],
        'contact': ['h_contact', 'h_zone_contact', 'h_outside_contact', 'h_swings',
                    'h_inside_swings', 'h_outside_swings'],
        'outcomes': ['h_walk', 'h_k', 'h_obp', 'h_pa', 'h_obp_den'],
        'tendencies': profile_names(dict(spec, arm='tendencies')),
        'lineup': ['h_lineup_slot'],
        'speed': ['h_sprint_speed', 'h_competitive_runs'],
    }


def contract(kind, arm, selection):
    if kind not in ('selection', 'result') or arm not in ARMS:
        raise ValueError('Expected one isolated hitter experiment')
    spec = dict(version=VERSION, kind=kind, arm=arm, pitch_classes=selection['classes'],
                mapping=selection['taxonomy']['mapping'], prior_weight=20)
    if arm == 'speed':
        spec.update(speed_season=2025, speed_snapshot_sha256=SPEED_DIGEST)
    if arm == 'lineup':
        spec['lineup_policy'] = 'prior-turns-with-returning-player-anchors-v1'
    return spec


def schema(base, spec):
    """Exactly one change to the frozen schema, including identity removal."""
    columns, cats = list(base['feature_columns']), list(base['categorical_columns'])
    if 'identity' in spec.get('groups', []):
        columns.append('batter_id')
        cats.append('batter_id')
    if spec['arm'] == 'identity':
        for names in (columns, cats):
            if spec['kind'] == 'selection':
                names.append('batter_id')
            else:
                names.remove('batter_id')
    else:
        columns.extend(profile_names(spec))
    return columns, cats


def profile_names(spec):
    if spec['arm'] == 'profile':
        mapping = group_columns(spec)
        return list(dict.fromkeys(c for g in spec['groups'] for c in mapping[g] if c != 'batter_id'))
    if spec['arm'] == 'overall':
        return profile_names(dict(spec, arm='offense')) + ['h_' + name for name in
            (*ZONE_RATES, *ZONE_RATES.values())]
    if spec['arm'] == 'lineup':
        return ['h_lineup_slot']
    if spec['arm'] == 'speed':
        return ['h_sprint_speed', 'h_competitive_runs']
    if spec['arm'] == 'power':
        return ['h_hr', 'h_iso', 'h_pa', 'h_ab']
    if spec['arm'] == 'discipline':
        return ['h_walk', 'h_k', 'h_swing', 'h_contact', 'h_chase', 'h_pa',
                'h_pitches', 'h_swings', 'h_zone_known', 'h_outside']
    if spec['arm'] == 'offense':
        return ['h_' + k for k in (*PA_RATES, *DISCIPLINE, 'pa', 'ab', 'obp_den',
                                    'pitches', 'swings', 'zone_known', 'outside')]
    if spec['arm'] == 'identity':
        return []
    types = spec['pitch_classes'] if spec['kind'] == 'selection' else ['selected']
    return ['h_hand_pitches'] + [
        f'h_{name}_{code}' for code in types
        for name in ('pitches', 'swings', 'zone_known', 'outside', 'swing', 'contact', 'chase',
                     'excess_mix', 'exposure_whiff')]


def pa_counts(frame):
    """Use the game-table audit, including only one eligible terminal per PA."""
    ok = frame.pa_outcome_eligible.fillna(False) & frame.is_terminal_pa_event.fillna(False)
    terminal = frame.loc[ok]
    if terminal.duplicated(['game_pk', 'at_bat_number']).any():
        raise ValueError('Multiple eligible PA endings')
    event = terminal.events
    if not event.isin(OUTCOMES).all():
        raise ValueError('Unrecognized eligible PA ending')
    walk = event.isin(['walk', 'intent_walk'])
    hbp = event.eq('hit_by_pitch')
    fly = event.isin(['sac_fly', 'sac_fly_double_play'])
    ab = ~(walk | hbp | fly | event.isin(['sac_bunt', 'sac_bunt_double_play', 'catcher_interf']))
    hit = event.isin(['single', 'double', 'triple', 'home_run'])
    return pd.DataFrame(dict(pa=1, ab=ab, obp_den=ab | walk | hbp | fly,
        hr=event.eq('home_run'), iso=event.map({'double': 1, 'triple': 2, 'home_run': 3}).fillna(0),
        obp=hit | walk | hbp, walk=walk, k=event.isin(['strikeout', 'strikeout_double_play']))
        ).reindex(frame.index, fill_value=0).astype(float)


def discipline(frame):
    swing = frame.description.isin(SWINGS)
    known = swing | frame.description.isin(TAKES)
    outside = known & frame.zone.isin([11, 12, 13, 14])
    measured = known & frame.zone.isin([*range(1, 10), 11, 12, 13, 14])
    return pd.DataFrame(dict(pitches=known, swings=swing, zone_known=measured, outside=outside, swing=swing,
        contact=swing & ~frame.description.isin(WHIFFS), chase=outside & swing)).astype(float)


def cumulative(frame, values, keys):
    daily = values.groupby([frame[k] for k in [*keys, 'game_date']], sort=True).sum()
    if keys:
        return daily.groupby(level=list(range(len(keys))), sort=False).cumsum()
    return daily.cumsum()


def earlier(table, query, keys):
    """Look up the last complete date, rejecting pad across player boundaries."""
    before = pd.to_datetime(query.game_date).dt.normalize().to_numpy() - np.timedelta64(1, 'D')
    if keys:
        target = pd.MultiIndex.from_arrays([query[k] for k in keys] + [before])
    else:
        target = pd.Index(before)
    if table.empty:
        return pd.DataFrame(0., index=query.index, columns=table.columns)
    loc = table.index.get_indexer(target, method='pad')
    absent = loc < 0
    for i, k in enumerate(keys):
        absent |= table.index.get_level_values(i).take(loc) != query[k].to_numpy()
    found = table.to_numpy()[loc]
    found[absent] = 0
    return pd.DataFrame(found, index=query.index, columns=table.columns)


def pitch_codes(raw, spec):
    return raw.map(spec['mapping']).fillna('OTHER')


class HitterProfiles:
    """Daily sufficient statistics. No simulated event updates these tables."""

    def __init__(self, events, spec):
        self.spec = spec
        if spec['arm'] == 'profile':
            groups = spec['groups']
            parts = ['overall'] if set(groups) & {'power','discipline','contact','outcomes'} else []
            parts.extend(g for g in ('tendencies','speed') if g in groups)
            self.parts = [HitterProfiles(events, dict(spec, arm=g)) for g in parts]
            if 'lineup' in groups:
                self.slots = lineup_slots(events)
            return
        if spec['arm'] == 'speed':
            self.speed = speed_table(spec['prior_weight'])
            return
        if spec['arm'] == 'lineup':
            self.slots = lineup_slots(events)
            return
        self.keys = ['batter']
        frame = events.reset_index(drop=True).copy(deep=False)
        frame['game_date'] = pd.to_datetime(frame.game_date).dt.normalize()
        frame = frame.loc[frame.game_date.between('2026-03-01', '2026-09-30')]
        if spec['kind'] == 'result':
            frame = frame.loc[~frame.game_pk.isin(EXCLUDED_RESUMED_GAMES)]
            valid = engineer_pitch_result_labels(frame).result_eligible
        else:
            valid = (~frame.description.isin(['automatic_ball', 'automatic_strike'])
                     & ~frame.is_automatic_event.fillna(False) & frame.pitch_type.notna()
                     & ~frame.pitch_type.isin(['PO', 'UN', 'UNKNOWN']))
        physical = frame.loc[valid].reset_index(drop=True)
        stats = discipline(physical)
        if spec['arm'] == 'overall':
            inside = physical.zone.isin(range(1, 10)) & stats.pitches.eq(1)
            outside = stats.outside.eq(1)
            stats['inside'] = inside.astype(float)
            stats['inside_swings'] = stats.swings * inside
            stats['outside_swings'] = stats.swings * outside
            stats['zone_swing'] = stats.inside_swings
            stats['zone_contact'] = stats.contact * inside
            stats['outside_contact'] = stats.contact * outside
        if spec['arm'] in ('offense', 'power', 'discipline', 'overall'):
            stats.index = frame.index[valid]
            values = pd.concat([pa_counts(frame), stats.reindex(frame.index, fill_value=0)], axis=1)
            self.league = cumulative(frame, values, [])
            self.player = cumulative(frame, values, self.keys)
        elif spec['arm'] == 'tendencies':
            self.keys.append('p_throws')
            self.player = self._split_counts(physical, stats)
        else:
            raise ValueError('Identity needs no historical profile')

        if spec.get("prior_season") in ("both", "hitter"):
            from .prior_season import hitter_seed
            self.seed = hitter_seed(self)

    def _split_counts(self, frame, stats):
        classes = self.spec['pitch_classes']
        codes = pitch_codes(frame.pitch_type, self.spec)
        indicators = pd.get_dummies(codes, dtype=float).reindex(columns=classes, fill_value=0.)
        # Expected exposure at each historical opportunity uses only the
        # opposing pitcher's earlier dates, with a league/uniform fallback.
        weight = self.spec['prior_weight']
        league = _prior_daily(frame, [], indicators)
        league = (league + weight / len(classes)).div(league.sum(axis=1) + weight, axis=0)
        pitcher = _prior_daily(frame, ['pitcher'], indicators)
        expected = (pitcher + weight * league).div(pitcher.sum(axis=1) + weight, axis=0)
        parts = [cumulative(frame, pd.DataFrame({'total': np.ones(len(frame))}), self.keys)]
        for code in classes:
            values = stats.mul(indicators[code], axis=0)
            values['seen'] = indicators[code]
            values['expected'] = expected[code]
            parts.append(cumulative(frame, values, self.keys).add_suffix('_' + code))
        return pd.concat(parts, axis=1).copy()

    def transform(self, query):
        if self.spec['arm'] == 'profile':
            out = pd.DataFrame(index=query.index)
            if self.parts:
                out = pd.concat([part.transform(query) for part in self.parts], axis=1)
            if hasattr(self, 'slots'):
                out['h_lineup_slot'] = (query.h_lineup_slot if 'h_lineup_slot' in query else
                    self.slots.reindex(pd.MultiIndex.from_frame(query[KEY])).to_numpy())
            return out[profile_names(self.spec)]
        if self.spec['arm'] == 'lineup':
            slots = self.slots.reindex(pd.MultiIndex.from_frame(query[KEY]))
            return pd.DataFrame({'h_lineup_slot': slots.to_numpy()}, index=query.index)
        if self.spec['arm'] == 'speed':
            rows = self.speed.reindex(query.batter)
            rows.index = query.index
            # Entire prior-year snapshot must predate the scenario.
            rows.loc[~pd.to_datetime(query.game_date).dt.year.gt(self.spec['speed_season'])] = np.nan
            rows['h_competitive_runs'] = rows.h_competitive_runs.fillna(0)
            return rows
        counts = earlier(self.player, query, self.keys)
        if hasattr(self, 'seed'):
            if not pd.to_datetime(query.game_date).dt.year.eq(2026).all():
                raise ValueError('Expected a 2026 profile query')
            keys = query.batter if len(self.keys)==1 else pd.MultiIndex.from_frame(query[self.keys])
            seed = self.seed.reindex(keys).fillna(0)
            seed.index = counts.index
            counts = counts + seed[counts.columns]
        weight = self.spec['prior_weight']
        output = {}
        if self.spec['arm'] in ('offense', 'power', 'discipline', 'overall'):
            league = earlier(self.league, query, [])
            if hasattr(self, "seed"):
                league = league + self.seed.sum()[league.columns]
            output['h_zone_known'] = counts.zone_known
            rates = PA_RATES | DISCIPLINE
            if self.spec['arm'] == 'overall':
                rates.update(ZONE_RATES)
            for name, den in rates.items():
                prior = league[name] / league[den].replace(0, np.nan)
                output['h_' + name] = (counts[name] + weight * prior) / (counts[den] + weight)
                output['h_' + den] = counts[den]
        else:
            output['h_hand_pitches'] = counts.total
            selected = self.spec['kind'] == 'result'
            if selected:
                codes = pitch_codes(query.pitch_type, self.spec)
            for code in self.spec['pitch_classes']:
                suffix = 'selected' if selected else code
                part = counts.filter(regex=f'_{code}$').rename(columns=lambda col: col.rsplit('_', 1)[0])
                values = {'zone_known': part.zone_known}
                for name, den in DISCIPLINE.items():
                    values[den] = part[den]
                    values[name] = (part[name] + weight * .5) / (part[den] + weight)
                values['excess_mix'] = (part.seen - part.expected) / (counts.total + weight)
                values['exposure_whiff'] = values['excess_mix'] * (1 - values['contact'])
                for name, value in values.items():
                    key = f'h_{name}_{suffix}'
                    if selected:
                        output[key] = np.where(codes.eq(code), value, output.get(key, np.nan))
                    else:
                        output[key] = value
        return pd.DataFrame(output, index=query.index, dtype='float32')[profile_names(self.spec)]

    def lookup(self, date, batter, hand, pitch_type, slot=np.nan):
        query = pd.DataFrame([dict(game_date=date, batter=batter, p_throws=hand, pitch_type=pitch_type, h_lineup_slot=slot)])
        return self.transform(query).iloc[0].to_dict()
