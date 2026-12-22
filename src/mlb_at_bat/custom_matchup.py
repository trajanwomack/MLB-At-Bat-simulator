"""Independent matchup requests using the frozen pre-pitch feature contracts."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, timedelta
from numbers import Integral
from typing import Literal

import numpy as np
import pandas as pd

from .feature_history import FeatureHistoryStore, PrePitchFeatureProvider, _physical
from .pitch_features import KEY
from .pitch_result_labels import EXCLUDED_RESUMED_GAMES
from .player_catalog import PlayerCatalog, TRAIT_POLICY
from .simulation_state import AUTOMATIC_RESULTS, PAState, advance_state


def _date(value) -> pd.Timestamp:
    if not isinstance(value, (str, date, pd.Timestamp, np.datetime64)):
        raise ValueError('As-of date must be an explicit calendar date')
    if isinstance(value, str):
        value = date.fromisoformat(value)
    result = pd.Timestamp(value)
    if pd.isna(result) or result.tzinfo is not None or result != result.normalize():
        raise ValueError('As-of date must be a finite timezone-naive calendar date, not an intraday cutoff')
    return result


@dataclass(frozen=True)
class MatchupRequest:
    pitcher_id: int
    batter_id: int
    as_of: date | str
    inning: int = 1
    inning_half: str = 'Top'
    outs: int = 0
    occupied_bases: tuple[bool, bool, bool] = (False, False, False)
    pitcher_score_lead: int = 0
    balls: int = 0
    strikes: int = 0
    physical_pitches_today: int = 0
    prior_matchup_pa: int = 0
    batter_hand: str | None = None
    lineup_slot: int | None = None

    def __post_init__(self):
        object.__setattr__(self, 'as_of', _date(self.as_of).date())
        # The state engine is authoritative for IDs, integer ranges and bases.
        PAState(self.pitcher_id, self.batter_id, balls=self.balls, strikes=self.strikes,
            inning=self.inning, inning_half=self.inning_half, outs=self.outs,
            occupied_bases=self.occupied_bases, pitcher_score_lead=self.pitcher_score_lead,
            physical_pitches_today=self.physical_pitches_today, prior_matchup_pa=self.prior_matchup_pa)
        object.__setattr__(self, 'occupied_bases', tuple(self.occupied_bases))
        if self.lineup_slot is not None:
            if (isinstance(self.lineup_slot, bool) or not isinstance(self.lineup_slot, Integral)
                    or not 1 <= self.lineup_slot <= 9):
                raise ValueError('Lineup slot must be 1–9 or unavailable')
            object.__setattr__(self, 'lineup_slot', int(self.lineup_slot))
        if self.pitcher_id == self.batter_id:
            raise ValueError('Pitcher and hitter must be different players in a matchup')
        if self.batter_hand not in {None, 'L', 'R'}:
            raise ValueError('Explicit batting side must be L or R')

    def to_dict(self):
        return {**asdict(self), 'as_of': self.as_of.isoformat()}


@dataclass(frozen=True)
class ObservedGameHistory:
    """Optional advanced evidence: actual source keys, never invented event rows."""
    prior_event_keys: tuple[tuple[int, int, int], ...] = ()
    pa_prefix_keys: tuple[tuple[int, int, int], ...] = ()

    def __post_init__(self):
        for field in ('prior_event_keys', 'pa_prefix_keys'):
            keys = tuple(tuple(key) for key in getattr(self, field))
            if any(len(key) != 3 or any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in key) for key in keys):
                raise ValueError('Observed history keys must be positive (game_pk, at_bat_number, pitch_number) triples')
            if len(keys) != len(set(keys)):
                raise ValueError('Observed history cannot repeat source events')
            object.__setattr__(self, field, keys)
        if set(self.prior_event_keys) & set(self.pa_prefix_keys):
            raise ValueError('Prior-game and current-PA evidence must not overlap')


def _keys(frame):
    return tuple(tuple(map(int, key)) for key in frame[KEY].itertuples(index=False, name=None))


class MatchupHistoryService:
    """Reuse separate Model 1/2 daily snapshots; support never requires a duel."""
    def __init__(self, store: FeatureHistoryStore, catalog: PlayerCatalog):
        if {'p_throws','stand'}-set(store._frame):
            raise ValueError('Observed history needs throwing/batting-side columns for supported matchup construction')
        self.store, self.catalog = store, catalog
        self._profiles = {}
        self.history_end = store._frame.game_date.max()
        if pd.isna(self.history_end):
            raise ValueError('Complete observed event history is required')

    def _date_profiles(self, cutoff):
        cutoff = _date(cutoff)
        if cutoff.date() > self.history_end.date() + timedelta(days=1):
            raise ValueError('As-of date exceeds available history coverage. Refresh the source history; unknown intervening appearances cannot be treated as rest.')
        if cutoff not in self._profiles:
            frame = self.store._frame
            prior = frame.loc[frame.game_date.lt(cutoff)]
            m1 = prior.loc[self.store._m1_labels.reindex(prior.index).notna()]
            m2 = prior.loc[self.store._m2_labels.reindex(prior.index).notna() & ~prior.game_pk.isin(EXCLUDED_RESUMED_GAMES)]
            physical = prior.loc[_physical(prior)]
            self._profiles[cutoff] = dict(
                pitcher_support=m1.groupby('pitcher').size().to_dict(),
                batter_support=m2.groupby('batter').size().to_dict(),
                pitcher_last=physical.groupby('pitcher').game_date.max().to_dict(),
                batter_last=m2.groupby('batter').game_date.max().to_dict(),
                throwing_sides=physical.groupby('pitcher').p_throws.agg(lambda x: frozenset(x.dropna().astype(str))).to_dict(),
                batter_types=m2.groupby(['batter', 'pitch_type']).size().to_dict(),
                pitcher_types=m2.groupby(['pitcher', 'pitch_type']).size().to_dict(),
                encounter_counts=prior.groupby(['pitcher', 'batter']).at_bat_number.agg('count').to_dict())
        return self._profiles[cutoff]

    def supported_players(self, as_of):
        profiles = self._date_profiles(as_of)
        result = {}
        for role, key in [('pitchers', 'pitcher_support'), ('hitters', 'batter_support')]:
            result[role] = [dict(player_id=int(identity), name=p.name, bats=p.bats, throws=p.throws,
                prior_pitch_support=int(support), weak_support=support < 100)
                for identity, support in sorted(profiles[key].items())
                if (p := self.catalog.players.get(identity)) is not None
                and (role != 'pitchers' or profiles['throwing_sides'].get(identity, frozenset()) <= {p.throws})]
        return result

    def prepare(self, request: MatchupRequest, *, game_history: ObservedGameHistory | None = None,
                purpose: Literal['forecast', 'feature_replay'] = 'forecast'):
        if not isinstance(request, MatchupRequest) or purpose not in {'forecast', 'feature_replay'}:
            raise ValueError('A typed MatchupRequest and explicit forecast/feature_replay purpose are required')
        cutoff = _date(request.as_of)
        if purpose == 'forecast':
            train_end = max(pd.Timestamp(m['config']['train_end']) for m in (self.store.selection_manifest, self.store.result_manifest))
            if cutoff < train_end:
                raise ValueError('Frozen models were trained on later data. Use feature_replay only for feature consistency, not honest retrospective forecasts.')
        profiles = self._date_profiles(cutoff)
        pitcher, batter = self.catalog.player(request.pitcher_id), self.catalog.player(request.batter_id)
        if not profiles['pitcher_support'].get(request.pitcher_id) or not profiles['batter_support'].get(request.batter_id):
            raise ValueError('Selected player has no supported pre-date pitcher repertoire or eligible hitter outcome history')
        if not profiles['throwing_sides'].get(request.pitcher_id, frozenset()) <= {pitcher.throws}:
            raise ValueError('Verified throwing hand conflicts with prior observations; this pitcher is unsupported')
        if batter.bats == 'S':
            hand = request.batter_hand or ('L' if pitcher.throws == 'R' else 'R')
            hand_policy = 'explicit_switch_side' if request.batter_hand else 'conventional_opposite_throwing_hand'
        else:
            if request.batter_hand is not None and request.batter_hand != batter.bats:
                raise ValueError('Requested batting side contradicts verified fixed-side player metadata')
            hand, hand_policy = batter.bats, 'verified_fixed_batting_side'
        before, prefix = self._game_frames(game_history, cutoff, request)
        records = self.store.records_for_prefix(prefix)
        if len(prefix):
            if not prefix.batter.eq(request.batter_id).all() or not prefix.stand.eq(hand).all():
                raise ValueError('PA prefix is incompatible with selected hitter/batting side')
            replay = PAState(request.pitcher_id, request.batter_id)
            for (_, row), record in zip(prefix.iterrows(), records):
                if (replay.balls, replay.strikes) != (int(row.balls), int(row.strikes)):
                    raise ValueError('Observed PA prefix contains inconsistent pre-pitch counts')
                replay = advance_state(replay, record.result, pitch_type=record.pitch_type,
                    characteristics=record.characteristics, source_description=record.source_description)
                if replay.terminal:
                    raise ValueError('An observed prefix cannot continue after a terminal event')
            if (request.balls, request.strikes) != (replay.balls, replay.strikes):
                raise ValueError('Starting count disagrees with the genuine observed PA prefix')
        elif request.balls or request.strikes:
            raise ValueError('Intermediate counts require a complete compatible observed PA prefix; no synthetic prefix is invented')
        required_previous = any(any(name.startswith('previous_') and name.removeprefix('previous_') in
            {'release_speed','plate_x','plate_z','pfx_x','pfx_z'} for name in m['feature_columns'])
            for m in (self.store.selection_manifest,self.store.result_manifest))
        if (purpose == 'forecast' and records and required_previous
                and records[-1].result not in AUTOMATIC_RESULTS and records[-1].characteristics is None):
            raise ValueError('Observed PA prefix lacks required previous-pitch measurements; rolling forecast cannot begin')
        supplied = pd.concat([before, prefix]) if len(before) and len(prefix) else (before if len(before) else prefix)
        workload = int((_physical(supplied) & supplied.pitcher.eq(request.pitcher_id)).sum())
        encounters = int(before.loc[before.pitcher.eq(request.pitcher_id) & before.batter.eq(request.batter_id), 'at_bat_number'].nunique())
        if request.physical_pitches_today != workload or request.prior_matchup_pa != encounters:
            raise ValueError('Explicit workload/prior encounters require matching complete observed game history; use a fresh zero-workload appearance otherwise')
        warnings = []
        if min(profiles['pitcher_support'][request.pitcher_id], profiles['batter_support'][request.batter_id]) < 100:
            warnings.append('Fewer than 100 prior modeled pitches for at least one player; this is a review flag, not a calibration guarantee')
        source_end_prior = self.store._frame.loc[self.store._frame.game_date.lt(cutoff), 'game_date'].max()
        support = dict(pitcher_prior_modeled_pitches=int(profiles['pitcher_support'][request.pitcher_id]),
            hitter_prior_eligible_pitches=int(profiles['batter_support'][request.batter_id]),
            pitcher_type_support={str(k[1]): int(v) for k,v in profiles['pitcher_types'].items() if k[0] == request.pitcher_id},
            hitter_type_support={str(k[1]): int(v) for k,v in profiles['batter_types'].items() if k[0] == request.batter_id},
            prior_recorded_head_to_head_pitch_rows=int(profiles['encounter_counts'].get((request.pitcher_id,request.batter_id), 0)),
            pitcher_last_recorded_date=str(profiles['pitcher_last'][request.pitcher_id].date()),
            hitter_last_eligible_date=str(profiles['batter_last'][request.batter_id].date()),
            latest_available_source_date=str(self.history_end.date()), latest_source_date_before_cutoff=str(source_end_prior.date()),
            source_age_days=int((cutoff-source_end_prior).days), warnings=warnings,
            support_definitions={'pitcher_prior_modeled_pitches':'Model 1 mapped physical-type history, including its original target-excluded records',
                'hitter_prior_eligible_pitches':'Model 2 eligible outcomes, excluding the resumed game',
                'pitcher_type_support':'Model 2 eligible pitcher result support by native type, not Model 1 repertoire percentages',
                'hitter_type_support':'Model 2 eligible hitter result support by native type'})
        training_end=max(pd.Timestamp(m['config']['train_end']) for m in (self.store.selection_manifest,self.store.result_manifest))
        selection_end=max(pd.Timestamp(m['config']['validation_end']) for m in (self.store.selection_manifest,self.store.result_manifest))
        date_status=('training_era_feature_replay_only' if cutoff<training_end else
            'validation_era_scenario_not_honest_backtest' if cutoff<selection_end else 'post_selection_scenario_not_measured_accuracy')
        provenance = dict(query_kind='constructed_matchup', purpose=purpose, model_date_status=date_status,
            resolved_pitcher_hand=pitcher.throws,resolved_batter_hand=hand,
            model_history_policies={'selection':'Mapped physical-type history; original official-date and resumed-game behavior retained',
                'result':'Audited eligible outcome history; entire known resumed game excluded'},
            history_cutoff_exclusive=str(cutoff.date()), historical_features='observed strictly prior-date snapshots, each model retaining its original eligibility/chronology',
            user_inputs=request.to_dict(), initialization_policy='complete_observed_game_context' if game_history and (game_history.prior_event_keys or game_history.pa_prefix_keys) else 'fresh_appearance_zero_workload',
            lagged_first_pitch='genuinely missing at a new PA', replicate_updates='local generated history; observed profile aggregates stay fixed',
            batter_side_policy=hand_policy, identity_metadata_source=self.catalog.source,
            identity_metadata_fetched_at=self.catalog.fetched_at, identity_trait_policy=TRAIT_POLICY,
            simulation_details='unchanged training-only empirical donor policy; explicit failures remain possible')
        state = PAState(request.pitcher_id, request.batter_id, balls=request.balls, strikes=request.strikes,
            pitcher_hand=pitcher.throws, batter_hand=hand, inning=request.inning, inning_half=request.inning_half,
            outs=request.outs, occupied_bases=request.occupied_bases, pitcher_score_lead=request.pitcher_score_lead,
            physical_pitches_today=workload, prior_matchup_pa=encounters, event_depth=len(prefix), history=records,
            historical_snapshot={'query_date': str(cutoff.date()), 'initialization_policy': provenance['initialization_policy']})
        provider = ConstructedFeatureProvider(self.store, request, before, prefix, records, support, provenance)
        # Schema completeness is verified by the real frozen formulas, without labeled query rows.
        provider.selection_features(state)
        provider.result_features(state, 'FF')
        return provider, state

    def _game_frames(self, history, cutoff, request):
        empty = self.store._frame.iloc[:0]
        if history is None:
            return empty, empty
        if not isinstance(history, ObservedGameHistory):
            raise ValueError('Advanced history must contain typed genuine source-key evidence')
        all_keys = history.prior_event_keys + history.pa_prefix_keys
        if not all_keys:
            return empty, empty
        if any(key not in self.store._keys for key in all_keys):
            raise ValueError('Observed game-history source key is unavailable')
        if len({key[0] for key in all_keys}) != 1 or all_keys[0][0] in EXCLUDED_RESUMED_GAMES:
            raise ValueError('Observed history must belong to one non-resumed game')
        game = self.store._games[all_keys[0][0]]
        if not game.game_date.eq(cutoff).all():
            raise ValueError('Same-game evidence must be on the requested as-of date')
        before = self.store._frame.iloc[[self.store._keys[k] for k in history.prior_event_keys]]
        prefix = self.store._frame.iloc[[self.store._keys[k] for k in history.pa_prefix_keys]]
        if _keys(before) != _keys(before.sort_values(KEY)) or _keys(prefix) != _keys(prefix.sort_values(KEY)):
            raise ValueError('Observed evidence must be chronological')
        if len(prefix):
            if prefix.at_bat_number.nunique() != 1 or prefix.pitch_number.tolist() != list(range(1,len(prefix)+1)):
                raise ValueError('PA prefix must start at pitch one with no gaps')
            boundary = int(prefix.at_bat_number.iloc[0])
            expected_prefix = game.loc[game.at_bat_number.eq(boundary) & game.pitch_number.le(len(prefix))]
            if _keys(expected_prefix) != history.pa_prefix_keys:
                raise ValueError('Observed PA prefix is incomplete')
        else:
            boundary = int(before.at_bat_number.max())+1
        if _keys(game.loc[game.at_bat_number.lt(boundary)]) != history.prior_event_keys:
            raise ValueError('Prior-game evidence must include the complete available earlier game prefix')
        if len(prefix) and ((request.inning,request.inning_half) !=
                (int(prefix.inning.iloc[-1]),str(prefix.inning_topbot.iloc[-1]))):
            raise ValueError('An observed PA prefix cannot be moved to another inning/half')
        earlier_phase=(game.inning.lt(request.inning) |
            (game.inning.eq(request.inning) & game.inning_topbot.eq('Top') & (request.inning_half=='Bot')))
        if not set(_keys(game.loc[earlier_phase])) <= set(history.prior_event_keys):
            raise ValueError('Observed game evidence stops before the requested inning/half; complete earlier history is required')
        last = (prefix if len(prefix) else before).iloc[-1]
        if (request.inning, request.inning_half == 'Bot') < (int(last.inning), last.inning_topbot == 'Bot'):
            raise ValueError('Requested inning cannot precede its supplied game history')
        return before, prefix


class ConstructedFeatureProvider(PrePitchFeatureProvider):
    """Same frozen formulas, explicitly supplied context and real evidence only."""
    def __init__(self, store, request, before, prefix, records, support, provenance):
        self.store, self.request = store, request
        self.query_date, self.query_key = _date(request.as_of), None
        self.pitcher_id, self.batter_id = request.pitcher_id, request.batter_id
        self._before_pa, self._pa_prefix = before.copy(), prefix.copy()
        self.observed_history_length, self._observed_records = len(prefix), records
        self._m1, self._m2 = store._daily(self.query_date)
        self.support, self.provenance = support, provenance

    def _check(self, state):
        if state.terminal or (state.pitcher_id,state.batter_id) != (self.pitcher_id,self.batter_id):
            raise ValueError('Constructed features require the bound nonterminal pitcher/hitter state')
        if (state.pitcher_hand,state.batter_hand)!=(self.provenance['resolved_pitcher_hand'],self.provenance['resolved_batter_hand']):
            raise ValueError('State batting/throwing hand differs from its verified constructed query')
        if tuple(state.history[:self.observed_history_length]) != self._observed_records:
            raise ValueError('State lost or changed its bound observed PA prefix')


def observed_context_request(store, key):
    """Retrospective evidence adapter. Not required for new independent matchups."""
    key = tuple(map(int,key))
    if key not in store._keys:
        raise ValueError('Historical context key unavailable')
    row = store._frame.iloc[store._keys[key]]
    game = store._games[key[0]]
    before = game.loc[game.at_bat_number.lt(key[1])]
    prefix = game.loc[game.at_bat_number.eq(key[1]) & game.pitch_number.lt(key[2])]
    supplied = pd.concat([before,prefix]) if len(before) and len(prefix) else (before if len(before) else prefix)
    request = MatchupRequest(int(row.pitcher),int(row.batter),row.game_date.date(),
        inning=int(row.inning),inning_half=str(row.inning_topbot),outs=int(row.outs_when_up),
        occupied_bases=tuple(bool(pd.notna(row.get(f'on_{n}b')) and row.get(f'on_{n}b') != 0) for n in (1,2,3)),
        pitcher_score_lead=int(row.fld_score-row.bat_score),balls=int(row.balls),strikes=int(row.strikes),
        physical_pitches_today=int((_physical(supplied)&supplied.pitcher.eq(row.pitcher)).sum()),
        prior_matchup_pa=int(before.loc[before.pitcher.eq(row.pitcher)&before.batter.eq(row.batter),'at_bat_number'].nunique()),
        batter_hand=str(row.stand), lineup_slot=store.lineup_slot(key))
    return request, ObservedGameHistory(_keys(before),_keys(prefix))


def independent_player_choices(events, catalog, as_of, selection_manifest):
    """Lightweight selector metadata, with the same eligibility as serving support."""
    from .feature_history import _type_labels
    from .pitch_result_labels import engineer_pitch_result_labels
    cutoff = _date(as_of)
    dates = pd.to_datetime(events.game_date)
    latest = pd.Timestamp(dates.max())
    if cutoff.date() > latest.date() + timedelta(days=1):
        raise ValueError('As-of date exceeds available history coverage')
    prior = events.loc[dates.lt(cutoff)]
    m1 = prior.loc[_type_labels(prior, selection_manifest).notna() & _physical(prior)]
    m2 = prior.loc[engineer_pitch_result_labels(prior).result_eligible]
    result = {}
    hands = prior.loc[_physical(prior)].groupby('pitcher').p_throws.agg(lambda x: frozenset(x.dropna().astype(str))).to_dict()
    for name, frame, identity in [('pitchers',m1,'pitcher'),('hitters',m2,'batter')]:
        result[name] = [dict(player_id=int(pid),name=p.name,bats=p.bats,throws=p.throws,
            prior_pitch_support=int(n),weak_support=n < 100)
            for pid,n in sorted(frame.groupby(identity).size().items())
            if (p:=catalog.players.get(pid)) is not None
            and (name!='pitchers' or hands.get(pid,frozenset()) <= {p.throws})]
    result['latest_available_source_date'] = str(latest.date())
    return result
