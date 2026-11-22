"""Training-only empirical joint details for a sampled physical pitch result.

These draws define P(details, description | result, type, available context).
They populate subsequent-pitch history; they are not inputs to the current
frozen result classifier and are not a validated physical trajectory model.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType

import numpy as np
import pandas as pd

from .pitch_result_labels import RESULT_CLASSES, engineer_pitch_result_labels
from .simulation_state import PAState, PitchCharacteristics

MEASUREMENT_COLUMNS = ('release_speed', 'plate_x', 'plate_z', 'pfx_x', 'pfx_z')


class GenerationUnavailable(ValueError):
    """No compatible observed donor exists; no replacement is fabricated."""


@dataclass(frozen=True)
class GeneratedPitchDetails:
    characteristics: PitchCharacteristics
    source_description: str
    tier: str
    support: int
    generated: bool
    donor_pitch_type: str
    count_conditioned: bool
    sparse_fallback: bool
    donor_cutoff_exclusive: str
    batter_hand_conditioned: bool
    pitcher_conditioned: bool

    @property
    def metadata(self):
        return MappingProxyType({name: getattr(self, name) for name in (
            'tier', 'support', 'generated', 'donor_pitch_type', 'count_conditioned',
            'sparse_fallback', 'donor_cutoff_exclusive', 'batter_hand_conditioned',
            'pitcher_conditioned')})


# Pitch type, coarse result and throwing arm are hard constraints at every tier.
# Dropping throwing arm would borrow incompatible movement/release distributions.
TIERS = (
    ('pitcher_native_result_count_hands', ('pitcher', 'pitch_type', '_result', 'balls', 'strikes', 'p_throws', 'stand')),
    ('pitcher_native_result_hands', ('pitcher', 'pitch_type', '_result', 'p_throws', 'stand')),
    ('native_result_count_hands', ('pitch_type', '_result', 'balls', 'strikes', 'p_throws', 'stand')),
    ('native_result_hands', ('pitch_type', '_result', 'p_throws', 'stand')),
    ('native_result_pitcher_hand', ('pitch_type', '_result', 'p_throws')),
)


def _date(value):
    result = pd.Timestamp(value)
    if pd.isna(result) or result.tzinfo is not None:
        raise ValueError('Generation dates must be finite timezone-naive game dates')
    return result.normalize()


class EmpiricalJointDetails:
    """Cached empirical observations with explicit support/fallback accounting.

    The broadest compatible group may be used below ``min_support`` only when
    ``allow_sparse`` is true. It is tagged as sparse, not presented as evidence
    of adequate support. Groups never cross type, coarse result, or throwing arm.
    Complete five-value vectors and raw descriptions are always drawn together.
    """

    def __init__(self, events: pd.DataFrame, *, train_end='2026-08-01',
                 min_support=20, query_date=None, allow_sparse=True):
        if isinstance(min_support, bool) or not isinstance(min_support, Integral) or min_support < 1:
            raise ValueError('min_support must be a positive integer')
        if not isinstance(allow_sparse, bool):
            raise ValueError('allow_sparse must be boolean')
        required = {'game_date', 'game_pk', 'pitch_type', 'description', 'pitcher',
                    'balls', 'strikes', 'p_throws', 'stand', *MEASUREMENT_COLUMNS}
        missing = required - set(events)
        if missing:
            raise ValueError(f'Missing joint-generation columns: {sorted(missing)}')
        self.train_end = _date(train_end)
        self.query_date = _date(query_date) if query_date is not None else self.train_end
        self.pool_cutoff = min(self.train_end, self.query_date)
        self.min_support, self.allow_sparse = int(min_support), allow_sparse
        optional = {'events', 'is_automatic_event', 'pitch_type_eligible', 'count_transition_status'}
        frame = events[sorted(required | (optional & set(events)))].copy()
        dates = pd.to_datetime(frame.game_date, errors='raise')
        if dates.isna().any() or dates.dt.tz is not None:
            raise ValueError('Donor game dates must be present and timezone-naive')
        frame['game_date'] = dates.dt.normalize()
        training = frame.game_date.lt(self.pool_cutoff)
        labels = engineer_pitch_result_labels(frame)
        eligible = labels.result_eligible & training
        values = frame.loc[:, list(MEASUREMENT_COLUMNS)].apply(pd.to_numeric, errors='coerce')
        complete = pd.Series(np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all(axis=1), index=frame.index)
        complete &= values.release_speed.gt(0)
        known_hand = frame.p_throws.astype('string').str.strip().str.upper().isin(['L', 'R'])
        valid = eligible & complete & known_hand
        self.audit = {
            'source_rows': len(frame), 'eligible_training_result_rows': int(eligible.sum()),
            'complete_compatible_donor_rows': int(valid.sum()),
            'excluded_incomplete_or_invalid_measurements': int((eligible & ~complete).sum()),
            'excluded_unknown_throwing_hand': int((eligible & complete & ~known_hand).sum()),
            'training_end_exclusive': str(self.train_end.date()),
            'pool_cutoff_exclusive': str(self.pool_cutoff.date()),
            'min_support': self.min_support, 'allow_sparse_native_result_hand_fallback': allow_sparse,
            'hard_constraints': ['native_pitch_type', 'coarse_result', 'pitcher_throwing_hand'],
            'joint_fields': [*MEASUREMENT_COLUMNS, 'description'],
            'tiers': [name for name, _ in TIERS],
            'units': {'release_speed': 'mph', 'plate_x': 'feet', 'plate_z': 'feet',
                      'pfx_x': 'feet', 'pfx_z': 'feet'},
            'no_heldout_donors': True, 'no_independent_measurement_draws': True,
        }
        frame = frame.loc[valid].copy()
        frame['_result'] = labels.loc[valid, 'pitch_result']
        frame.loc[:, list(MEASUREMENT_COLUMNS)] = values.loc[valid]
        for name in ['pitch_type', 'stand', 'p_throws']:
            frame[name] = frame[name].astype('string').str.strip().str.upper().fillna('MISSING')
        frame['description'] = frame.description.astype('string').str.strip().str.lower()
        frame = frame.reset_index(drop=True)
        self._values = frame[list(MEASUREMENT_COLUMNS)].to_numpy(dtype=float)
        self._descriptions = frame.description.to_numpy(dtype=str)
        self._types = frame.pitch_type.to_numpy(dtype=str)
        self._dates = frame.game_date.to_numpy(dtype='datetime64[ns]')
        self._indices = {
            tier: {key if isinstance(key, tuple) else (key,): indices
                   for key, indices in frame.groupby(list(keys), sort=False, dropna=False).indices.items()}
            for tier, keys in TIERS
        }
        self._cache = {}
        self.audit['native_result_hand_support'] = {
            '|'.join(str(x) for x in key): len(indices)
            for key, indices in self._indices[TIERS[-1][0]].items()
        }

    @classmethod
    def from_events(cls, events, **kwargs):
        return cls(events, **kwargs)

    def _candidates(self, tier, key, cutoff):
        cache_key = tier, key, cutoff
        if cache_key not in self._cache:
            rows = self._indices[tier].get(key, np.empty(0, dtype=np.int64))
            if cutoff < self.pool_cutoff:
                rows = rows[self._dates[rows] < cutoff.to_datetime64()]
            self._cache[cache_key] = rows
        return self._cache[cache_key]

    def sample(self, state: PAState, pitch_type: str, pitch_result: str,
               rng: np.random.Generator, *, query_date=None) -> GeneratedPitchDetails:
        if not isinstance(state, PAState) or state.terminal:
            raise ValueError('Joint generation requires a nonterminal PAState')
        if not isinstance(rng, np.random.Generator):
            raise ValueError('Joint generation requires a NumPy Generator')
        if not isinstance(pitch_type, str) or not pitch_type.strip():
            raise ValueError('A native pitch code is required')
        pitch_type = pitch_type.strip().upper()
        if pitch_type in {'OTHER', 'UN', 'UNKNOWN', 'PO'}:
            raise ValueError('Resolve a native ordinary pitch code before detail generation')
        if pitch_result not in RESULT_CLASSES:
            raise ValueError('Joint generation supports ordinary physical result classes only')
        cutoff = min(self.train_end, self.pool_cutoff,
                     _date(query_date) if query_date is not None else self.query_date)
        values = {'pitcher': state.pitcher_id, 'pitch_type': pitch_type, '_result': pitch_result,
                  'balls': state.balls, 'strikes': state.strikes,
                  'p_throws': state.pitcher_hand, 'stand': state.batter_hand}
        chosen = None
        for tier, keys in TIERS:
            rows = self._candidates(tier, tuple(values[name] for name in keys), cutoff)
            if len(rows) >= self.min_support:
                chosen = tier, keys, rows, False
                break
        if chosen is None:
            tier, keys = TIERS[-1]
            rows = self._candidates(tier, tuple(values[name] for name in keys), cutoff)
            if not len(rows) or not self.allow_sparse:
                raise GenerationUnavailable(
                    f'No sufficiently supported joint details for {pitch_type}/{pitch_result}/'
                    f'{state.pitcher_hand} before {cutoff.date()}; support={len(rows)}, '
                    f'min_support={self.min_support}, allow_sparse={self.allow_sparse}. '
                    'No cross-type, cross-result, opposite-arm, held-out or constant fallback is permitted.')
            chosen = tier, keys, rows, True
        tier, keys, rows, sparse = chosen
        index = int(rng.choice(rows))
        vector = self._values[index]
        return GeneratedPitchDetails(
            PitchCharacteristics(**dict(zip(MEASUREMENT_COLUMNS, map(float, vector)))),
            self._descriptions[index], tier, len(rows), True, self._types[index],
            'balls' in keys, sparse, str(cutoff.date()), 'stand' in keys, 'pitcher' in keys)

    def generate_details(self, state, pitch_type, pitch_result, rng):
        return self.sample(state, pitch_type, pitch_result, rng)
