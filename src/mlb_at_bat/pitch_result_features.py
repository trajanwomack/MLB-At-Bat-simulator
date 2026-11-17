"""Daily-frozen Model 2 inputs; the selected pitch type is known before result.

Only lagged measurements enter model inputs. Current measurements and result
metadata feed strictly earlier-date aggregates, never their own prediction.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .pitch_features import KEY, FEATURE_SOURCE_COLUMNS, _number, _text, _prior_daily, _recent_pitcher_usage
from .pitch_result_labels import (RESULT_CLASSES, EXCLUDED_RESUMED_GAMES,
    AUTOMATIC_EVENTS, engineer_pitch_result_labels, audit_pitch_result_labels)

RESULT_BLOCK_ORDER = ('context', 'pitch', 'pitcher', 'batter', 'sequence')
RESULT_SOURCE_COLUMNS = [*FEATURE_SOURCE_COLUMNS, 'events']


@dataclass
class PitchResultFeatureBundle:
    X: pd.DataFrame
    y: pd.Series
    metadata: pd.DataFrame
    blocks: dict[str, list[str]]
    categorical_columns: list[str]
    baseline_probabilities: pd.DataFrame
    feature_definitions: dict[str, str]
    audit: dict


def build_pitch_result_features(events: pd.DataFrame, *, classes: Sequence[str] | None = None,
                                smoothing: float = 20.0, recent_window: int = 50) -> PitchResultFeatureBundle:
    """Build aligned supervised examples from complete observed history.

    Labels have fixed baseball semantics: no class is pooled using held-out
    frequencies. The known resumed game is removed from both history and targets
    conservatively; all other excluded events remain in within-PA chronology.
    Histories advance on observed validation/test dates after each date ends.
    This is a historical transformer, not an unlabeled online query builder.
    """
    classes = list(RESULT_CLASSES if classes is None else classes)
    if len(classes) != len(RESULT_CLASSES) or set(classes) != set(RESULT_CLASSES):
        raise ValueError('classes must contain each fixed pitch-result class exactly once')
    if not np.isfinite(smoothing) or smoothing <= 0 or isinstance(recent_window, bool) or not isinstance(recent_window, int) or recent_window < 1:
        raise ValueError('Positive finite smoothing and positive integer recent_window required')
    required = {'game_date', *KEY, 'pitcher', 'batter', 'pitch_type', 'description', 'balls', 'strikes'}
    missing = required - set(events)
    if missing:
        raise ValueError(f'Missing result feature columns: {sorted(missing)}')
    audit = audit_pitch_result_labels(events)
    frame = events[[name for name in RESULT_SOURCE_COLUMNS if name in events]].copy()
    frame = frame.loc[~frame.game_pk.isin(EXCLUDED_RESUMED_GAMES)]
    frame['game_date'] = pd.to_datetime(frame.game_date, errors='raise').dt.normalize()
    if frame[['game_date', *KEY, 'pitcher', 'batter']].isna().any().any():
        raise ValueError('Missing chronology or player keys')
    if frame.duplicated(KEY).any():
        raise ValueError('Duplicate pitch-event keys')
    frame = frame.sort_values(['game_date', *KEY], kind='stable').reset_index(drop=True)
    if frame.empty:
        raise ValueError('No events remain after conservative chronology exclusion')
    frame['pitch_type'] = frame.pitch_type.astype('string').str.strip().str.upper().replace('', pd.NA)
    frame['_pitch'] = frame.pitch_type.fillna('MISSING')
    frame['_count'] = _text(frame, 'balls') + '-' + _text(frame, 'strikes')
    frame['_hand'] = _text(frame, 'stand')
    label_frame = engineer_pitch_result_labels(frame)
    eligible = label_frame.result_eligible
    labels = label_frame.pitch_result.where(eligible)
    description = frame.description.astype('string').str.strip().str.lower()
    automatic = description.isin(AUTOMATIC_EVENTS)
    if 'is_automatic_event' in frame:
        automatic |= frame.is_automatic_event.fillna(False).astype(bool)
    physical = ~automatic
    values = pd.DataFrame({name: labels.eq(name).fillna(False).astype('float32') for name in classes})
    columns, definitions, categories = {}, {}, []
    blocks = {name: [] for name in RESULT_BLOCK_ORDER}

    def add(block, name, data, definition, categorical=False):
        series = pd.Series(data, index=frame.index)
        if categorical:
            columns[name] = series.astype('string').fillna('MISSING').astype(str)
            categories.append(name)
        else:
            columns[name] = pd.to_numeric(series, errors='coerce').astype('float32')
        definitions[name] = definition
        blocks[block].append(name)

    for source, name in [('stand', 'batter_hand'), ('p_throws', 'pitcher_hand'), ('inning_topbot', 'inning_half')]:
        add('context', name, _text(frame, source), 'Known pre-pitch context.', True)
    add('context', 'count', frame._count, 'Pre-pitch balls-strikes count.', True)
    for source, name in [('balls', 'balls'), ('strikes', 'strikes'), ('inning', 'inning'),
                         ('outs_when_up', 'outs'), ('pitch_number', 'pa_pitch_number')]:
        add('context', name, _number(frame, source), 'Known pre-pitch context.')
    for base in (1, 2, 3):
        runner = _number(frame, f'on_{base}b')
        add('context', f'on_base_{base}', runner.notna() & runner.ne(0), 'Base occupied before pitch.')
    add('context', 'pitcher_score_lead', _number(frame, 'fld_score') - _number(frame, 'bat_score'), 'Fielding minus batting score before pitch.')
    add('pitch', 'selected_pitch_type', frame._pitch, 'Observed historical pitch type; sampled Model 1 type at simulation time.', True)

    global_counts = _prior_daily(frame, [], values).to_numpy(dtype='float32')
    league_prior = (global_counts + smoothing / len(classes)) / (global_counts.sum(axis=1, keepdims=True) + smoothing)

    def conditional(keys, prior):
        counts = _prior_daily(frame, keys, values).to_numpy(dtype='float32')
        support = counts.sum(axis=1)
        return (counts + smoothing * prior) / (support[:, None] + smoothing), support

    count_prior, _ = conditional(['_count'], league_prior)
    baseline, baseline_support = conditional(['_pitch', '_count'], count_prior)
    pitcher_prior, pitcher_support = conditional(['pitcher', '_pitch'], baseline)
    batter_prior, batter_support = conditional(['batter', '_pitch'], baseline)
    add('pitcher', 'pitcher_id', _text(frame, 'pitcher'), 'Pitcher identity known before delivery.', True)
    for index, name in enumerate(classes):
        add('pitcher', f'pitcher_result_prob_{name}', pitcher_prior[:, index], 'Earlier-date pitcher/type outcome share shrunk to league type/count baseline.')
        add('batter', f'batter_result_prob_{name}', batter_prior[:, index], 'Earlier-date batter/type outcome share shrunk to league type/count baseline.')
    add('pitcher', 'pitcher_result_support', pitcher_support, 'Earlier-date eligible outcomes for this pitcher and selected type.')
    add('pitcher', 'league_type_count_support', baseline_support, 'Earlier-date eligible outcomes for selected type and count.')
    add('batter', 'batter_id', _text(frame, 'batter'), 'Batter identity known before delivery.', True)
    add('batter', 'batter_result_support', batter_support, 'Earlier-date eligible outcomes for this batter and selected type.')

    pitches = pd.DataFrame({'n': eligible.astype('float32')})
    pitcher_total = _prior_daily(frame, ['pitcher'], pitches).n
    pitcher_type = _prior_daily(frame, ['pitcher', '_pitch'], pitches).n
    hand_total = _prior_daily(frame, ['pitcher', '_hand'], pitches).n
    hand_type = _prior_daily(frame, ['pitcher', '_hand', '_pitch'], pitches).n
    type_total = _prior_daily(frame, ['_pitch'], pitches).n
    league_total = _prior_daily(frame, [], pitches).n
    # Smoothed selected-type repertoire frequency, not a result-conditioned lookup.
    league_usage = (type_total + 1) / (league_total + 16)
    usage = (pitcher_type + smoothing * league_usage) / (pitcher_total + smoothing)
    handed_usage = (hand_type + smoothing * usage) / (hand_total + smoothing)
    add('pitcher', 'pitcher_selected_type_usage', usage, 'Earlier-date selected pitch usage shrunk toward league repertoire.')
    add('pitcher', 'pitcher_hand_selected_type_usage', handed_usage, 'Earlier-date selected pitch usage vs current batting side, shrunk to pitcher usage.')
    add('pitcher', 'pitcher_repertoire_support', pitcher_total, 'Earlier-date eligible physical pitches by pitcher.')
    add('pitcher', 'pitcher_hand_repertoire_support', hand_total, 'Earlier-date eligible physical pitches vs batting side.')
    game_pitcher = [frame.game_pk, frame.pitcher]
    load = physical.astype(int).groupby(game_pitcher, sort=False).cumsum() - physical.astype(int)
    add('pitcher', 'pitcher_game_pitch_load', load, 'Earlier physical events in this game; automatic events excluded.')
    appearances = frame.loc[physical, ['pitcher', 'game_date']].drop_duplicates().sort_values(['pitcher', 'game_date'])
    appearances['_rest'] = appearances.groupby('pitcher').game_date.diff().dt.days
    rest = frame[['pitcher', 'game_date']].merge(appearances, on=['pitcher', 'game_date'], how='left', sort=False)._rest
    add('pitcher', 'pitcher_days_since_appearance', rest, 'Rest since earlier observed appearance date; first appearance unknown.')
    encounters = frame[['game_pk', 'pitcher', 'batter', 'at_bat_number']].drop_duplicates()
    encounters['_prior'] = encounters.groupby(['game_pk', 'pitcher', 'batter'], sort=False).cumcount()
    prior = frame[['game_pk', 'pitcher', 'batter', 'at_bat_number']].merge(encounters, how='left', sort=False)._prior
    add('pitcher', 'prior_matchup_pa_this_game', prior, 'Earlier distinct PAs between current pitcher and batter in this game.')

    swings = labels.isin({'swinging_strike', 'foul', 'foul_bunt', 'foul_tip', 'in_play'})
    whiffs = labels.eq('swinging_strike').fillna(False)
    outside = _number(frame, 'zone').between(11, 14)
    rates_values = pd.DataFrame({'pitches': eligible.astype('float32'), 'swings': swings.astype('float32'),
        'whiffs': whiffs.astype('float32'), 'outside': (outside & eligible).astype('float32'),
        'chases': (outside & swings).astype('float32')})
    league_rates = _prior_daily(frame, ['_pitch'], rates_values)
    pitcher_rates = _prior_daily(frame, ['pitcher', '_pitch'], rates_values)
    batter_rates = _prior_daily(frame, ['batter', '_pitch'], rates_values)
    rates = {}
    for subject, history, block in [('pitcher', pitcher_rates, 'pitcher'), ('batter', batter_rates, 'batter')]:
        for name, numerator, denominator in [('swing', 'swings', 'pitches'), ('whiff', 'whiffs', 'swings'), ('chase', 'chases', 'outside')]:
            league_rate = (league_rates[numerator] + 1) / (league_rates[denominator] + 2)
            rate = (history[numerator] + smoothing * league_rate) / (history[denominator] + smoothing)
            rates[subject, name] = rate
            add(block, f'{subject}_{name}_rate', rate, 'Earlier-date selected-type rate with Beta-smoothed league fallback and support shrinkage.')
        contact = 1 - rates[subject, 'whiff']
        rates[subject, 'contact'] = contact
        add(block, f'{subject}_contact_rate', contact, 'One minus whiff-per-swing rate; fouls count as contact.')
        for denominator in ['pitches', 'swings', 'outside']:
            add(block, f'{subject}_{denominator}_support', history[denominator], 'Earlier-date selected-type denominator support.')
    add('batter', 'matchup_whiff_difference', rates['pitcher', 'whiff'] - rates['batter', 'whiff'], 'Difference of independently shrunk pitcher and batter whiff rates.')
    add('batter', 'matchup_chase_difference', rates['pitcher', 'chase'] - rates['batter', 'chase'], 'Difference of independently shrunk pitcher and batter chase rates.')
    add('batter', 'matchup_contact_product', rates['pitcher', 'contact'] * rates['batter', 'contact'], 'Interaction of independently shrunk pitcher and batter contact rates.')
    add('batter', 'matchup_support_min', np.minimum(pitcher_support, batter_support), 'Minimum earlier-date selected-type outcome support for either side.')

    frame['_context_result'] = label_frame.context_result
    groups = frame.groupby(['game_pk', 'at_bat_number'], sort=False)
    add('sequence', 'previous_pitch_type', groups.pitch_type.shift(), 'Previous recorded event pitch type in this PA.', True)
    add('sequence', 'previous_pitch_result', groups._context_result.shift(), 'Previous known result or explicit exceptional/automatic context in this PA.', True)
    add('sequence', 'previous_pitcher_same', groups.pitcher.shift().eq(frame.pitcher), 'Previous PA event thrown by same pitcher.')
    for name in ['release_speed', 'plate_x', 'plate_z', 'pfx_x', 'pfx_z']:
        previous = _number(frame, name).groupby([frame.game_pk, frame.at_bat_number], sort=False).shift()
        add('sequence', f'previous_{name}', previous, 'Previous recorded PA-event measurement, never current pitch.')
    recent, recent_support, recent_known = _recent_pitcher_usage(frame, labels, physical, classes, pitcher_prior, smoothing, recent_window)
    for index, name in enumerate(classes):
        add('sequence', f'pitcher_recent{recent_window}_result_prob_{name}', recent[:, index], 'Prior physical-event window from older dates/current game only; unknown results retain window position.')
    add('sequence', f'pitcher_recent{recent_window}_support', recent_support, 'Prior physical-event window length; ambiguous same-date multi-game appearances reset later windows.')
    add('sequence', f'pitcher_recent{recent_window}_known_support', recent_known, 'Known eligible outcomes in prior physical-event window.')
    chosen = np.flatnonzero(eligible.to_numpy(dtype=bool))
    X = pd.DataFrame(columns).iloc[chosen].reset_index(drop=True)
    y = labels.iloc[chosen].reset_index(drop=True).rename('pitch_result')
    metadata = frame[['game_date', *KEY, 'pitcher', 'batter', 'pitch_type']].iloc[chosen].reset_index(drop=True)
    return PitchResultFeatureBundle(X, y, metadata, blocks, categories,
        pd.DataFrame(baseline[chosen], columns=classes), definitions, audit)
