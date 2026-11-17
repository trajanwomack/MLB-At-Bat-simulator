"""Physical pitch-result labels, explicit exclusions, and aggregate audits.

Rules are semantic rather than learned category pooling. Automatic count events
and pitchouts remain in chronology but are outside the ordinary-pitch model.
The original frame is never modified or reduced by these functions.
"""
from __future__ import annotations

import pandas as pd

RESULT_CLASSES = ('ball', 'called_strike', 'swinging_strike', 'foul', 'foul_bunt',
                  'foul_tip', 'in_play', 'hit_by_pitch')
DESCRIPTION_TO_RESULT = {
    'ball': 'ball', 'blocked_ball': 'ball', 'called_strike': 'called_strike',
    'swinging_strike': 'swinging_strike', 'swinging_strike_blocked': 'swinging_strike',
    'missed_bunt': 'swinging_strike', 'foul': 'foul', 'foul_bunt': 'foul_bunt',
    'foul_tip': 'foul_tip', 'bunt_foul_tip': 'foul_tip',
    'hit_into_play': 'in_play', 'hit_by_pitch': 'hit_by_pitch',
}
AUTOMATIC_EVENTS = frozenset({'automatic_ball', 'automatic_strike'})
PITCHOUT_DESCRIPTIONS = frozenset({'pitchout', 'swinging_pitchout', 'foul_pitchout'})
EXCLUDED_RESUMED_GAMES = (824912,)
BATTED_EVENTS = frozenset({'single', 'double', 'triple', 'home_run', 'field_out',
    'force_out', 'field_error', 'fielders_choice', 'fielders_choice_out',
    'double_play', 'grounded_into_double_play', 'triple_play', 'sac_bunt',
    'sac_fly', 'sac_fly_double_play', 'sac_bunt_double_play'})
STRIKEOUT_EVENTS = frozenset({'strikeout', 'strikeout_double_play'})


def _strings(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame:
        return pd.Series(pd.NA, index=frame.index, dtype='string')
    return frame[name].astype('string').str.strip().str.lower().replace('', pd.NA)


def engineer_pitch_result_labels(events: pd.DataFrame) -> pd.DataFrame:
    """Return labels and one prioritized exclusion reason per source row.

    ``pitch_result`` documents a recognized description even if another quality
    rule excludes that row. Only ``result_eligible`` rows are supervised targets
    or historical outcome observations. Past excluded events remain available
    via ``context_result`` for sequence construction.
    """
    if 'description' not in events or 'pitch_type' not in events:
        raise ValueError('description and pitch_type are required for result labels')
    description = _strings(events, 'description')
    metadata = _strings(events, 'events')
    codes = events.pitch_type.astype('string').str.strip().str.upper().replace('', pd.NA)
    labels = description.map(DESCRIPTION_TO_RESULT).astype('string')
    reason = pd.Series('', index=events.index, dtype='string')

    def exclude(mask, text):
        reason.loc[mask.fillna(False) & reason.eq('')] = text

    if 'game_pk' in events:
        exclude(events.game_pk.isin(EXCLUDED_RESUMED_GAMES), 'resumed_game_chronology')
    automatic = description.isin(AUTOMATIC_EVENTS)
    if 'is_automatic_event' in events:
        automatic |= events.is_automatic_event.fillna(False).astype(bool)
    exclude(automatic, 'automatic_count_event')
    exclude(description.isin(PITCHOUT_DESCRIPTIONS) | codes.eq('PO'), 'pitchout_not_in_selection_model')
    exclude(metadata.eq('catcher_interf'), 'catcher_interference')
    exclude(description.isna(), 'missing_description')
    exclude(labels.isna(), 'unmapped_description')
    exclude(codes.isna() | codes.isin({'UN', 'UNKNOWN'}), 'missing_or_unknown_pitch_type')
    if 'pitch_type_eligible' in events:
        exclude(~events.pitch_type_eligible.fillna(False).astype(bool), 'source_pitch_type_ineligible')
    if 'count_transition_status' in events:
        exclude(events.count_transition_status.eq('inconsistent'), 'inconsistent_count')
    for name, maximum in [('balls', 3), ('strikes', 2)]:
        if name in events:
            count = pd.to_numeric(events[name], errors='coerce')
            exclude(~count.between(0, maximum) | count.mod(1).ne(0), 'invalid_pre_pitch_count')
    if 'balls' in events:
        exclude(metadata.eq('walk') & pd.to_numeric(events.balls, errors='coerce').ne(3),
                'inconsistent_terminal_count')
    if 'strikes' in events:
        exclude(metadata.isin(STRIKEOUT_EVENTS) & pd.to_numeric(events.strikes, errors='coerce').ne(2),
                'inconsistent_terminal_count')
    # Terminal event metadata may contradict an otherwise recognizable tracking
    # description. A truncated PA is an audit status, not a missing pitch result.
    compatible = metadata.isna() | metadata.eq('truncated_pa')
    compatible |= labels.eq('ball') & metadata.eq('walk')
    compatible |= labels.isin({'called_strike', 'swinging_strike', 'foul_tip', 'foul_bunt'}) & metadata.isin(STRIKEOUT_EVENTS)
    compatible |= labels.eq('in_play') & metadata.isin(BATTED_EVENTS)
    compatible |= labels.eq('hit_by_pitch') & metadata.eq('hit_by_pitch')
    exclude(~compatible.fillna(False), 'incompatible_event_metadata')
    context = labels.fillna('unmapped_description').copy()
    context.loc[automatic] = description.loc[automatic].fillna('automatic_count_event')
    context.loc[metadata.eq('catcher_interf').fillna(False)] = 'catcher_interference'
    context.loc[description.isin(PITCHOUT_DESCRIPTIONS)] = description.loc[description.isin(PITCHOUT_DESCRIPTIONS)]
    incompatible = reason.isin({'incompatible_event_metadata', 'inconsistent_terminal_count'})
    context.loc[incompatible] = 'exceptional_event_metadata'
    return pd.DataFrame({'pitch_result': labels, 'result_eligible': reason.eq(''),
                         'exclusion_reason': reason, 'context_result': context}, index=events.index)


def audit_pitch_result_labels(events: pd.DataFrame) -> dict:
    """Aggregate-only audit suitable for version control; no prediction rows."""
    labels = engineer_pitch_result_labels(events)
    eligible = labels.result_eligible

    def counts(values):
        return {str(k): int(v) for k, v in values.fillna('<MISSING>').value_counts().sort_index().items()}

    return {
        'schema_version': 1, 'input_rows': len(events), 'eligible_rows': int(eligible.sum()),
        'excluded_rows': int((~eligible).sum()), 'classes': list(RESULT_CLASSES),
        'taxonomy': DESCRIPTION_TO_RESULT, 'data_dependent_pooling': False,
        'source_description_counts': counts(_strings(events, 'description')),
        'source_event_counts': counts(_strings(events, 'events')),
        'class_balance': counts(labels.loc[eligible, 'pitch_result']),
        'exclusion_counts': counts(labels.loc[~eligible, 'exclusion_reason']),
        'missing_data': {name: int(events[name].isna().sum()) if name in events else len(events)
                         for name in ['description', 'events', 'pitch_type', 'balls', 'strikes']},
        'chronology_policy': {'excluded_game_ids': list(EXCLUDED_RESUMED_GAMES),
            'action': 'Entire resumed game excluded from targets and all histories; originals unchanged.'},
        'history_policy': 'Retain excluded events as sequence context; never invent an outcome for ambiguous events.',
        'semantic_notes': {
            'foul_tip': 'Caught foul tip is a strike, including strike three; includes bunt_foul_tip.',
            'foul_bunt': 'Separate class: a foul bunt with two strikes ends in strikeout.',
            'blocked_ball': 'Ball; blocked delivery alone does not resolve runner advancement.',
            'swinging_strike_blocked': 'Swinging strike; uncaught third-strike runner/out resolution is separate.',
            'hit_into_play': 'Terminal pitch result; batted-ball hit/out and runner resolution remain separate.',
            'truncated_pa': 'Recognized physical pitch descriptions retained; PA completion not required.',
            'automatic_events': 'Count-engine events, not targets generated after an ordinary selected pitch.',
        },
    }
