"""Semantic result taxonomy and audit accounting, including exceptional events."""
import pandas as pd
import pytest
from mlb_at_bat.pitch_result_labels import (
    DESCRIPTION_TO_RESULT, RESULT_CLASSES, engineer_pitch_result_labels, audit_pitch_result_labels,
)


def frame(description='ball', **values):
    return pd.DataFrame([{'description': description, 'pitch_type': 'FF', 'events': None,
                         'balls': 0, 'strikes': 0, 'game_pk': 1, **values}])


@pytest.mark.parametrize('description,target', DESCRIPTION_TO_RESULT.items())
def test_explicit_physical_description_mapping(description, target):
    labels = engineer_pitch_result_labels(frame(description))
    assert labels.pitch_result.iloc[0] == target
    assert labels.result_eligible.iloc[0]


@pytest.mark.parametrize('description,reason', [
    ('automatic_ball', 'automatic_count_event'), ('automatic_strike', 'automatic_count_event'),
    ('pitchout', 'pitchout_not_in_selection_model'), ('swinging_pitchout', 'pitchout_not_in_selection_model'),
    ('never_seen', 'unmapped_description'), (None, 'missing_description'),
])
def test_excluded_descriptions_are_visible_and_audited(description, reason):
    events = frame(description)
    labels = engineer_pitch_result_labels(events)
    assert not labels.result_eligible.iloc[0]
    assert labels.exclusion_reason.iloc[0] == reason
    audit = audit_pitch_result_labels(events)
    assert audit['input_rows'] == audit['eligible_rows'] + audit['excluded_rows']
    assert audit['exclusion_counts'][reason] == 1


def test_metadata_exceptions_and_inconsistencies_are_not_invented_labels():
    for event, reason in [('catcher_interf', 'catcher_interference'),
                          ('single', 'incompatible_event_metadata'),
                          ('unknown_event', 'incompatible_event_metadata')]:
        result = engineer_pitch_result_labels(frame(events=event))
        assert not result.result_eligible.iloc[0]
        assert result.exclusion_reason.iloc[0] == reason
    assert engineer_pitch_result_labels(frame(events='truncated_pa')).result_eligible.iloc[0]
    assert engineer_pitch_result_labels(frame('hit_into_play', events='home_run')).pitch_result.iloc[0] == 'in_play'


def test_audit_preserves_input_and_lists_rule_specific_subtypes():
    original = frame('bunt_foul_tip', strikes=2)
    untouched = original.copy(deep=True)
    report = audit_pitch_result_labels(original)
    assert report['taxonomy']['bunt_foul_tip'] == 'foul_tip'
    assert report['taxonomy']['foul_bunt'] == 'foul_bunt'
    assert report['data_dependent_pooling'] is False
    assert set(report['classes']) == set(RESULT_CLASSES)
    pd.testing.assert_frame_equal(original, untouched)


def test_unknown_pitch_type_count_error_and_resumed_game_exclusions():
    for source, reason in [(frame(pitch_type=None), 'missing_or_unknown_pitch_type'),
                           (frame(pitch_type='UN'), 'missing_or_unknown_pitch_type'),
                           (frame(balls=4), 'invalid_pre_pitch_count'),
                           (frame(count_transition_status='inconsistent'), 'inconsistent_count'),
                           (frame(game_pk=824912), 'resumed_game_chronology')]:
        assert engineer_pitch_result_labels(source).exclusion_reason.iloc[0] == reason


def test_terminal_metadata_requires_walk_and_strikeout_counts():
    for source in [frame(events='walk', balls=2),
                   frame('called_strike', events='strikeout', strikes=1)]:
        labels = engineer_pitch_result_labels(source)
        assert labels.exclusion_reason.iloc[0] == 'inconsistent_terminal_count'
        assert labels.context_result.iloc[0] == 'exceptional_event_metadata'
        assert not labels.result_eligible.iloc[0]
    assert engineer_pitch_result_labels(frame(events='walk', balls=3)).result_eligible.iloc[0]
    assert engineer_pitch_result_labels(frame('foul_tip', events='strikeout', strikes=2)).result_eligible.iloc[0]
