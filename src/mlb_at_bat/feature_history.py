"""Unlabeled feature queries for the two frozen pitch models.

This module evaluates the frozen feature formulas directly. It never appends a
dummy target, calls a training builder on invented labels, or updates observed
player statistics with Monte Carlo outcomes.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from .pitch_features import KEY, FEATURE_SOURCE_COLUMNS
from .pitch_model import MISSING_CATEGORY
from .pitch_result_labels import (DESCRIPTION_TO_RESULT, AUTOMATIC_EVENTS,
    EXCLUDED_RESUMED_GAMES, engineer_pitch_result_labels)
from .simulation_state import PAState, PitchRecord, PitchCharacteristics, PitchResult

MEASUREMENTS = ('release_speed', 'plate_x', 'plate_z', 'pfx_x', 'pfx_z')


def _physical(frame):
    automatic = frame.description.isin(AUTOMATIC_EVENTS)
    if 'is_automatic_event' in frame:
        automatic |= frame.is_automatic_event.fillna(False).astype(bool)
    return ~automatic


def _type_labels(frame, manifest):
    raw = frame.pitch_type.astype('string').str.strip().str.upper().replace('', pd.NA)
    mapping = manifest.get('taxonomy', {}).get('mapping', {c: c for c in manifest['classes']})
    result = raw.map(mapping).astype('string')
    if 'OTHER' in manifest['classes']:
        result = result.fillna('OTHER')
    return result.where(raw.notna() & ~raw.isin({'PO', 'UN', 'UNKNOWN'}))


def _group_sums(frame, columns, values):
    if not columns:
        return {(): values.sum().to_numpy(dtype='float32')}
    grouped = values.groupby([frame[c] for c in columns], dropna=False, sort=False).sum()
    return {(key if isinstance(key, tuple) else (key,)): row.to_numpy(dtype='float32')
            for key, row in grouped.iterrows()}


@dataclass
class _Snapshot:
    tables: dict
    rest_dates: dict
    recent: dict

    def counts(self, group, key, size):
        return self.tables[group].get(tuple(key), np.zeros(size, dtype='float32'))


def _snapshot(frame, classes, labels, physical, groups, rates=False, window=50):
    indicators = pd.DataFrame({c: (labels.eq(c).fillna(False) & physical).astype('float32') for c in classes}, index=frame.index)
    tables = {name: _group_sums(frame, keys, indicators) for name, keys in groups.items()}
    if rates:
        valid = labels.notna() & physical
        swings = labels.isin({'swinging_strike', 'foul', 'foul_bunt', 'foul_tip', 'in_play'})
        outside = pd.to_numeric(frame.get('zone', pd.Series(np.nan, index=frame.index)), errors='coerce').between(11, 14)
        values = pd.DataFrame({'pitches': valid.astype('float32'), 'swings': swings.astype('float32'),
            'whiffs': labels.eq('swinging_strike').fillna(False).astype('float32'),
            'outside': (outside & valid).astype('float32'), 'chases': (outside & swings).astype('float32')}, index=frame.index)
        for name, keys in [('league_rates', ['_pitch']), ('pitcher_rates', ['pitcher', '_pitch']), ('batter_rates', ['batter', '_pitch'])]:
            tables[name] = _group_sums(frame, keys, values)
        n = valid.astype('float32').to_frame('n')
        for name, keys in [('usage_total', []), ('usage_type', ['_pitch']), ('usage_pitcher', ['pitcher']),
                            ('usage_pitcher_type', ['pitcher', '_pitch']), ('usage_hand', ['pitcher', '_hand']),
                            ('usage_hand_type', ['pitcher', '_hand', '_pitch'])]:
            tables[name] = _group_sums(frame, keys, n)
    dates = frame.loc[physical].groupby('pitcher').game_date.max().to_dict()
    # Replay just real preceding events. Same-day separate games may be
    # ambiguous; their day's update resets the next date's recent window.
    recent = {}
    for pitcher, rows in frame.groupby('pitcher', sort=False):
        game_counts = rows.groupby('game_date').game_pk.nunique()
        ambiguous = game_counts[game_counts.gt(1)]
        cutoff = ambiguous.index.max() if not ambiguous.empty else None
        keep = rows.loc[physical.reindex(rows.index).to_numpy()]
        if cutoff is not None:
            keep = keep.loc[keep.game_date.gt(cutoff)]
        recent[pitcher] = tuple(None if pd.isna(labels.loc[i]) else str(labels.loc[i])
                                for i in keep.tail(window).index)
    return _Snapshot(tables, dates, recent)


class FeatureHistoryStore:
    """Observed immutable event source with bounded, reusable daily snapshots.

    The input must contain complete available history. Date filtering before
    construction loses earlier observations and changes model semantics.
    """

    def __init__(self, events: pd.DataFrame, selection_manifest: Mapping, result_manifest: Mapping):
        required = {'game_date', *KEY, 'pitcher', 'batter', 'description', 'pitch_type', 'balls', 'strikes'}
        if required - set(events):
            raise ValueError(f'Missing historical columns: {sorted(required - set(events))}')
        self.selection_manifest = deepcopy(dict(selection_manifest))
        self.result_manifest = deepcopy(dict(result_manifest))
        names = [c for c in [*FEATURE_SOURCE_COLUMNS, 'events'] if c in events]
        frame = events[names].copy()
        frame['game_date'] = pd.to_datetime(frame.game_date, errors='raise').dt.normalize()
        if frame[['game_date', *KEY, 'pitcher', 'batter']].isna().any().any() or frame.duplicated(KEY).any():
            raise ValueError('Historical chronology keys must be complete and unique')
        frame['pitch_type'] = frame.pitch_type.astype('string').str.strip().str.upper().replace('', pd.NA)
        frame['_pitch'] = frame.pitch_type.fillna('MISSING')
        frame['_count'] = frame.balls.astype('string') + '-' + frame.strikes.astype('string')
        frame['_hand'] = frame.get('stand', pd.Series('MISSING', index=frame.index)).astype('string').fillna('MISSING')
        self._frame = frame.sort_values(['game_date', *KEY], kind='stable').reset_index(drop=True)
        first_same = self._frame.pitcher.iloc[:1].shift().eq(self._frame.pitcher.iloc[:1])
        self._missing_same_pitcher = (np.nan if len(first_same) and pd.isna(first_same.iloc[0]) else 0)
        self._keys = {tuple(map(int, key)): i for i, key in enumerate(self._frame[KEY].itertuples(index=False, name=None))}
        self._m1_labels = _type_labels(self._frame, self.selection_manifest).where(_physical(self._frame))
        self._result_labels = engineer_pitch_result_labels(self._frame)
        self._m2_labels = self._result_labels.pitch_result.where(self._result_labels.result_eligible)
        self._hitter_profiles = {}
        for kind, manifest in [('selection', selection_manifest), ('result', result_manifest)]:
            if 'hitter_contract' not in manifest:
                continue
            from .hitter_profiles import HitterProfiles, contract, profile_names, profile_contract
            spec = manifest['hitter_contract']
            expected = (profile_contract(selection_manifest, spec['groups'], spec.get('prior_season', 'off'))
                        if kind == 'selection' and spec['arm'] == 'profile'
                        else contract(kind, spec['arm'], selection_manifest))
            if spec != expected:
                raise ValueError('Incompatible hitter feature contract')
            columns = manifest['feature_columns']
            needs_id = (kind == 'selection') == (spec['arm'] == 'identity')
            if spec['arm'] == 'profile':
                needs_id = 'identity' in spec['groups']
            if (('batter_id' in columns) != needs_id or
                    ('batter_id' in manifest['categorical_columns']) != needs_id or
                    [col for col in columns if col.startswith('h_')] != profile_names(spec)):
                raise ValueError('Hitter feature schema differs from experiment')
            if spec['arm'] != 'identity':
                self._hitter_profiles[kind] = HitterProfiles(events, spec)
        self._snapshots = {}
        self._games = {game: rows for game, rows in self._frame.groupby('game_pk', sort=False)}

    def lineup_slot(self, key):
        for profile in self._hitter_profiles.values():
            if hasattr(profile, 'slots'):
                value = profile.slots.at[key]
                return None if pd.isna(value) else int(value)
        return None

    def _daily(self, date):
        date = pd.Timestamp(date).normalize()
        if date not in self._snapshots:
            prior = self._frame.loc[self._frame.game_date.lt(date)]
            m1 = _snapshot(prior, self.selection_manifest['classes'], self._m1_labels.reindex(prior.index),
                _physical(prior), {'global': [], 'pitcher': ['pitcher'], 'hand': ['pitcher', '_hand']},
                window=self.selection_manifest['config'].get('recent_window', 50))
            if self.selection_manifest.get('hitter_contract', {}).get('prior_season') in ('pitcher','both'):
                from .prior_season import selection_seed
                if date.year != 2026:
                    raise ValueError('Expected 2026 selection query')
                seed = selection_seed(self.selection_manifest)
                for group, table in seed.tables.items():
                    for key, counts in table.items():
                        m1.tables[group][key] = counts + m1.tables[group].get(key, 0)
                window = self.selection_manifest['config']['recent_window']
                ambiguous = prior.groupby(['pitcher','game_date']).game_pk.nunique()
                reset = set(ambiguous[ambiguous.gt(1)].index.get_level_values(0))
                for pitcher, tail in seed.recent.items():
                    if pitcher not in reset:
                        m1.recent[pitcher] = (tail + m1.recent.get(pitcher, ()))[-window:]
            older = prior.loc[~prior.game_pk.isin(EXCLUDED_RESUMED_GAMES)]
            m2 = _snapshot(older, self.result_manifest['classes'], self._m2_labels.reindex(older.index),
                _physical(older), {'global': [], 'count': ['_count'], 'type_count': ['_pitch', '_count'],
                    'pitcher': ['pitcher', '_pitch'], 'batter': ['batter', '_pitch']}, rates=True,
                window=self.result_manifest['config'].get('recent_window', 50))
            self._snapshots[date] = (m1, m2)
        return self._snapshots[date]

    def records_for_prefix(self, pa_prefix):
        """Validate genuine observed PA records with the original sequence rules."""
        records = []
        for _, observed in pa_prefix.iterrows():
            reason = self._result_labels.loc[observed.name, 'exclusion_reason']
            if reason in {'catcher_interference', 'incompatible_event_metadata', 'inconsistent_count',
                          'inconsistent_terminal_count', 'invalid_pre_pitch_count'}:
                raise ValueError(f'Observed prefix has ambiguous/excluded outcome context: {reason}')
            description = str(observed.description)
            outcome = description if description in AUTOMATIC_EVENTS else DESCRIPTION_TO_RESULT.get(description)
            if outcome is None:
                outcome = {'pitchout': 'ball', 'swinging_pitchout': 'swinging_strike', 'foul_pitchout': 'foul'}.get(description)
            if outcome is None:
                raise ValueError(f'Observed prefix has unsupported result description {description!r}')
            automatic = description in AUTOMATIC_EVENTS
            native = None if automatic else observed.pitch_type
            if not automatic and pd.isna(native):
                raise ValueError('Observed prefix has missing physical pitch type; cannot invent history')
            measurements = [pd.to_numeric(observed.get(name, np.nan), errors='coerce') for name in MEASUREMENTS]
            chars = PitchCharacteristics(*map(float, measurements)) if not automatic and np.isfinite(measurements).all() else None
            records.append(PitchRecord(None if automatic else str(native), PitchResult(outcome), chars, description, int(observed.pitcher)))
        return tuple(records)

    def from_observed_query(self, key):
        """Return a provider and true pre-pitch state; ignore the query outcome.

        Unsupported observed prefix records fail explicitly rather than being
        replaced with fabricated pitch codes, outcomes or measurements.
        """
        key = tuple(int(x) for x in key)
        if key not in self._keys:
            raise ValueError(f'Historical pitch key unavailable: {key}')
        i = self._keys[key]
        row = self._frame.iloc[i]
        if int(row.game_pk) in EXCLUDED_RESUMED_GAMES:
            raise ValueError('Known resumed game is unsupported by the frozen Model 2 schema')
        game = self._games[row.game_pk]
        prefix = game.loc[(game.at_bat_number.lt(row.at_bat_number)) |
                          (game.at_bat_number.eq(row.at_bat_number) & game.pitch_number.lt(row.pitch_number))]
        pa_prefix = prefix.loc[prefix.at_bat_number.eq(row.at_bat_number)]
        records = self.records_for_prefix(pa_prefix)
        count = prefix.loc[prefix.pitcher.eq(row.pitcher)]
        physical_load = int(_physical(count).sum())
        earlier_pa = prefix.loc[prefix.at_bat_number.lt(row.at_bat_number) & prefix.pitcher.eq(row.pitcher) & prefix.batter.eq(row.batter)]
        state = PAState(int(row.pitcher), int(row.batter), balls=int(row.balls), strikes=int(row.strikes),
            pitcher_hand=str(row.get('p_throws', 'R')), batter_hand=str(row.get('stand', 'R')),
            inning=int(row.get('inning', 1)), inning_half=str(row.get('inning_topbot', 'Top')),
            outs=int(row.get('outs_when_up', 0)),
            occupied_bases=tuple(bool(pd.notna(row.get(f'on_{n}b')) and row.get(f'on_{n}b') != 0) for n in (1,2,3)),
            pitcher_score_lead=int(row.get('fld_score', 0) - row.get('bat_score', 0)),
            physical_pitches_today=physical_load, prior_matchup_pa=int(earlier_pa.at_bat_number.nunique()),
            event_depth=int(row.pitch_number) - 1, history=tuple(records),
            historical_snapshot={'query_date': row.game_date.date().isoformat(), 'history_policy': 'strictly prior-date observed statistics'})
        provider = HistoricalFeatureProvider(self, key, row, prefix, pa_prefix)
        provider._observed_records = tuple(records)
        return provider, state


class PrePitchFeatureProvider:
    """Shared frozen formulas; subclasses supply explicit query/history context."""

    def _context(self, state):
        self._check(state)
        return {'pitcher_id': str(state.pitcher_id), 'batter_id': str(state.batter_id),
            'batter_hand': state.batter_hand, 'pitcher_hand': state.pitcher_hand,
            'count': f'{state.balls}-{state.strikes}', 'inning_half': state.inning_half,
            'balls': state.balls, 'strikes': state.strikes, 'inning': state.inning,
            'outs': state.outs, 'pa_pitch_number': state.event_depth + 1,
            'on_base_1': state.occupied_bases[0], 'on_base_2': state.occupied_bases[1], 'on_base_3': state.occupied_bases[2],
            'pitcher_score_lead': state.pitcher_score_lead,
            'pitcher_game_pitch_load': state.physical_pitches_today,
            'prior_matchup_pa_this_game': state.prior_matchup_pa}

    def _previous(self, state, model):
        result = {'previous_pitch_type': 'MISSING', 'previous_pitch_result': 'MISSING', 'previous_pitcher_same': self.store._missing_same_pitcher,
                  **{f'previous_{name}': np.nan for name in MEASUREMENTS}}
        if not state.history:
            return result
        last = state.history[-1]
        observed = len(state.history) <= self.observed_history_length
        if observed:
            row = self._pa_prefix.iloc[len(state.history)-1]
            result['previous_pitch_type'] = str(row.pitch_type) if pd.notna(row.pitch_type) else 'MISSING'
            result['previous_pitch_result'] = (str(row.description) if model == 1 else self.store._result_labels.loc[row.name, 'context_result'])
            result['previous_pitcher_same'] = int(row.pitcher == state.pitcher_id)
            result.update({f'previous_{name}': pd.to_numeric(row.get(name, np.nan), errors='coerce') for name in MEASUREMENTS})
        else:
            result['previous_pitch_type'] = last.pitch_type or 'MISSING'
            result['previous_pitch_result'] = (last.source_description if model == 1 else last.result.value)
            if result['previous_pitch_result'] is None:
                raise ValueError('Generated preceding pitch lacks required source description')
            result['previous_pitcher_same'] = int(last.pitcher_id in (None, state.pitcher_id))
            if last.characteristics is not None:
                result.update({f'previous_{name}': getattr(last.characteristics, name) for name in MEASUREMENTS})
            elif last.result.value not in AUTOMATIC_EVENTS:
                raise ValueError('Generated preceding physical pitch lacks required measurements')
        return result

    def _recent(self, state, model, prior):
        manifest = self.store.selection_manifest if model == 1 else self.store.result_manifest
        classes, window = manifest['classes'], manifest['config'].get('recent_window', 50)
        snapshot = self._m1 if model == 1 else self._m2
        history = deque(snapshot.recent.get(state.pitcher_id, ()), maxlen=window)
        before = self._before_pa.loc[self._before_pa.pitcher.eq(state.pitcher_id)]
        labels = self.store._m1_labels if model == 1 else self.store._m2_labels
        for index in before.loc[_physical(before)].index:
            value = labels.loc[index]
            history.append(None if pd.isna(value) else str(value))
        for i, record in enumerate(state.history):
            if record.result.value in AUTOMATIC_EVENTS:
                continue
            if i < self.observed_history_length:
                row = self._pa_prefix.iloc[i]
                if row.pitcher != state.pitcher_id:
                    continue
                value = labels.loc[row.name]
                history.append(None if pd.isna(value) else str(value))
            elif model == 1:
                mapping = manifest.get('taxonomy', {}).get('mapping', {})
                history.append(mapping.get(record.pitch_type, 'OTHER' if 'OTHER' in classes else None))
            else:
                history.append(record.result.value)
        counts = np.asarray([sum(value == label for value in history) for label in classes], dtype=float)
        smoothing = manifest['config'].get('smoothing', 20.)
        probabilities = (counts + smoothing * prior) / (counts.sum() + smoothing)
        return probabilities.astype('float32'), len(history), int(counts.sum())

    def _profile(self, kind, state, pitch_type=None):
        profiles = self.store._hitter_profiles.get(kind)
        if profiles is None:
            return {}
        slot = np.nan
        if hasattr(profiles, 'slots'):
            slot = self.request.lineup_slot if self.query_key is None else self.store.lineup_slot(self.query_key)
            slot = np.nan if slot is None else slot
            if profiles.spec['arm'] == 'lineup':
                return {'h_lineup_slot': slot}
        if profiles.spec['arm'] != 'tendencies':
            pitch_type = None
        # The provider is bound to one scenario. No observed table is updated.
        if not hasattr(self, '_profile_cache'):
            self._profile_cache = {}
        key = kind, state.batter_id, state.pitcher_hand, pitch_type
        if key not in self._profile_cache:
            self._profile_cache[key] = profiles.lookup(self.query_date, *key[1:], slot=slot)
        return self._profile_cache[key]

    def selection_features(self, state):
        manifest = self.store.selection_manifest
        classes, alpha = manifest['classes'], manifest['config'].get('smoothing', 20.)
        n, p = len(classes), state.pitcher_id
        c = self._m1.counts('global', (), n)
        league = (c + alpha / n) / (c.sum() + alpha)
        c = self._m1.counts('pitcher', (p,), n)
        pitcher = (c + alpha * league) / (c.sum() + alpha)
        hand = self._m1.counts('hand', (p, state.batter_hand), n)
        handed = (hand + alpha * pitcher) / (hand.sum() + alpha)
        row = self._context(state)
        for i, label in enumerate(classes):
            row[f'pitcher_prior_prob_{label}'] = pitcher[i]
            row[f'pitcher_hand_prior_prob_{label}'] = handed[i]
        row.update(pitcher_prior_support=c.sum(), pitcher_hand_prior_support=hand.sum())
        date = self._m1.rest_dates.get(p)
        row['pitcher_days_since_appearance'] = (self.query_date-date).days if date is not None else np.nan
        row.update(self._profile('selection', state))
        row.update(self._previous(state, 1))
        recent, support, known = self._recent(state, 1, pitcher)
        window = manifest['config'].get('recent_window', 50)
        for i, label in enumerate(classes):
            row[f'pitcher_recent{window}_prob_{label}'] = recent[i]
        row[f'pitcher_recent{window}_support'], row[f'pitcher_recent{window}_known_support'] = support, known
        return self._frame(row, manifest)

    def result_features(self, state, pitch_type):
        if not isinstance(pitch_type, str) or pitch_type in {'OTHER', 'PO', 'UN', 'UNKNOWN', ''}:
            raise ValueError('Model 2 requires a resolved native physical pitch type')
        manifest = self.store.result_manifest
        classes, alpha = manifest['classes'], manifest['config'].get('smoothing', 20.)
        n, p, b, typ, cnt = len(classes), state.pitcher_id, state.batter_id, pitch_type, f'{state.balls}-{state.strikes}'
        snapshot = self._m2
        c = snapshot.counts('global', (), n)
        league = (c + alpha / n) / (c.sum() + alpha)
        c = snapshot.counts('count', (cnt,), n)
        count_prior = (c + alpha * league) / (c.sum() + alpha)
        c = snapshot.counts('type_count', (typ, cnt), n)
        baseline = (c + alpha * count_prior) / (c.sum() + alpha)
        pitcher_c = snapshot.counts('pitcher', (p, typ), n)
        batter_c = snapshot.counts('batter', (b, typ), n)
        pitcher = (pitcher_c + alpha * baseline) / (pitcher_c.sum() + alpha)
        batter = (batter_c + alpha * baseline) / (batter_c.sum() + alpha)
        row = self._context(state)
        row['selected_pitch_type'] = typ
        for i, label in enumerate(classes):
            row[f'pitcher_result_prob_{label}'] = pitcher[i]
            row[f'batter_result_prob_{label}'] = batter[i]
        row.update(pitcher_result_support=pitcher_c.sum(), batter_result_support=batter_c.sum(), league_type_count_support=c.sum())
        def scalar(group, key):
            return snapshot.counts(group, key, 1)[0]
        total = scalar('usage_total', ())
        type_total = scalar('usage_type', (typ,))
        ptotal, ptype = scalar('usage_pitcher', (p,)), scalar('usage_pitcher_type', (p, typ))
        htotal, htype = scalar('usage_hand', (p, state.batter_hand)), scalar('usage_hand_type', (p, state.batter_hand, typ))
        league_usage = (type_total + 1) / (total + 16)
        usage = (ptype + alpha * league_usage) / (ptotal + alpha)
        row.update(pitcher_selected_type_usage=usage,
            pitcher_hand_selected_type_usage=(htype + alpha * usage) / (htotal + alpha),
            pitcher_repertoire_support=ptotal, pitcher_hand_repertoire_support=htotal)
        date = snapshot.rest_dates.get(p)
        row['pitcher_days_since_appearance'] = (self.query_date-date).days if date is not None else np.nan
        league_rates = snapshot.counts('league_rates', (typ,), 5)
        rates = {}
        for subject, identity in [('pitcher', p), ('batter', b)]:
            history = snapshot.counts(f'{subject}_rates', (identity, typ), 5)
            for name, numerator, denominator in [('swing', 1, 0), ('whiff', 2, 1), ('chase', 4, 3)]:
                prior_rate = (league_rates[numerator] + 1) / (league_rates[denominator] + 2)
                rate = (history[numerator] + alpha * prior_rate) / (history[denominator] + alpha)
                rates[subject, name] = rate
                row[f'{subject}_{name}_rate'] = rate
            rates[subject, 'contact'] = 1-rates[subject, 'whiff']
            row[f'{subject}_contact_rate'] = rates[subject, 'contact']
            for name, i in [('pitches', 0), ('swings', 1), ('outside', 3)]:
                row[f'{subject}_{name}_support'] = history[i]
        row['matchup_whiff_difference'] = rates['pitcher', 'whiff']-rates['batter', 'whiff']
        row['matchup_chase_difference'] = rates['pitcher', 'chase']-rates['batter', 'chase']
        row['matchup_contact_product'] = rates['pitcher', 'contact']*rates['batter', 'contact']
        row['matchup_support_min'] = min(pitcher_c.sum(), batter_c.sum())
        row.update(self._profile('result', state, pitch_type))
        row.update(self._previous(state, 2))
        recent, support, known = self._recent(state, 2, pitcher)
        window = manifest['config'].get('recent_window', 50)
        for i, label in enumerate(classes):
            row[f'pitcher_recent{window}_result_prob_{label}'] = recent[i]
        row[f'pitcher_recent{window}_support'], row[f'pitcher_recent{window}_known_support'] = support, known
        return self._frame(row, manifest)

    @staticmethod
    def _frame(row, manifest):
        columns = list(manifest['feature_columns'])
        missing = set(columns) - set(row)
        if missing:
            raise ValueError(f'Unsupported frozen feature schema: {sorted(missing)}')
        if len(set(columns)) != len(columns):
            raise ValueError('Feature column names must be unique')
        categorical = set(manifest['categorical_columns'])
        if categorical - set(columns):
            raise ValueError('Categorical columns must be model features')
        numeric_names = [name for name in columns if name not in categorical]
        category_names = [name for name in columns if name in categorical]
        # Normalize a single query in two blocks instead of repeatedly inserting
        # 70+ Series. These are the same serving conversions as the frozen models.
        numeric = pd.to_numeric(pd.Series([row[name] for name in numeric_names], dtype=object),
                                errors='raise').to_numpy(dtype=np.float32, na_value=np.nan)
        infinite = np.isinf(numeric)
        if infinite.any():
            raise ValueError(f'Infinite numeric feature: {numeric_names[np.flatnonzero(infinite)[0]]}')
        categories = (pd.Series([row[name] for name in category_names], dtype='string')
                      .fillna(MISSING_CATEGORY).astype(str).to_numpy())
        return pd.concat([
            pd.DataFrame(numeric.reshape(1, -1), columns=numeric_names),
            pd.DataFrame(categories.reshape(1, -1), columns=category_names),
        ], axis=1).loc[:, columns]


class HistoricalFeatureProvider(PrePitchFeatureProvider):
    """Prepared-feature provider bound to one historical date/game/matchup."""
    def __init__(self, store, key, row, prefix, pa_prefix):
        self.store = store
        self.query_key = key
        self.query_date = row.game_date
        self.pitcher_id, self.batter_id = int(row.pitcher), int(row.batter)
        self.observed_history_length = len(pa_prefix)
        self._pa_prefix = pa_prefix.copy()
        self._before_pa = prefix.loc[prefix.at_bat_number.lt(row.at_bat_number)].copy()
        self._m1, self._m2 = store._daily(self.query_date)

    @classmethod
    def from_observed_query(cls, events, key, selection_manifest, result_manifest):
        return FeatureHistoryStore(events, selection_manifest, result_manifest).from_observed_query(key)

    def _check(self, state):
        if state.terminal:
            raise ValueError('Cannot build next-pitch features after PA termination')
        if state.pitcher_id != self.pitcher_id or state.batter_id != self.batter_id:
            raise ValueError('Historical provider is bound to its observed pitcher/batter matchup')
        if len(state.history) < self.observed_history_length:
            raise ValueError('State lost required observed PA prefix history')
        if tuple(state.history[:self.observed_history_length]) != self._observed_records:
            raise ValueError('State observed PA prefix differs from the bound historical snapshot')
