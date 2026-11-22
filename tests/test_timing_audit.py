"""Timing audit distinguishes measured distance from unsupported timing proxies."""
import json

import numpy as np
import pandas as pd
import pytest

from mlb_at_bat.timing_audit import audit_swing_tracking, write_swing_tracking_audit


def sample():
    return pd.DataFrame({
        'game_pk': [1] * 7, 'at_bat_number': [1, 1, 1, 2, 2, 3, 3],
        'pitch_number': [1, 2, 3, 1, 2, 1, 2],
        'game_date': ['2026-07-31'] * 3 + ['2026-08-01'] * 2 + ['2026-09-01'] * 2,
        'description': ['swinging_strike', 'ball', 'foul', 'missed_bunt',
                        'foul_tip', 'swinging_strike_blocked', 'automatic_ball'],
        'miss_distance': [2.5, np.nan, np.nan, 3., 1.2, 4., np.nan],
        'bat_speed': [72., np.nan, 70., 20., 65., 71., np.nan],
        'attack_direction': [12., np.nan, -10., 0., 5., -20., np.nan],
        'intercept_ball_minus_batter_pos_y_inches': [30., np.nan, 25., 24., 27., 35., np.nan],
    })


def test_measured_distance_does_not_establish_timing_or_signed_alignment():
    frame = sample()
    original = frame.copy(deep=True)
    result = audit_swing_tracking(frame)
    assert result['miss_distance_experiment']['primary_ordinary_whiff_rows'] == 2
    assert result['measurements']['miss_distance']['units'] == 'inches'
    assert result['measurements']['miss_distance']['finite'] == 4
    assert result['miss_distance_experiment']['nonordinary_description_measurements'] == {
        'foul_tip': 1, 'missed_bunt': 1}
    assert result['hypotheses']['A_mistiming_changes_pitch_repetition']['status'].startswith('not_testable')
    assert result['hypotheses']['B_miss_distance_alignment_improves_next_result']['status'] == 'scalar_distance_component_testable'
    assert result['hypotheses']['C_timing_adds_value_beyond_previous_pitch']['status'].startswith('not_testable')
    assert result['measurements']['attack_direction']['classification'].endswith('not_miss_alignment')
    assert result['measurements']['intercept_ball_minus_batter_pos_y_inches']['classification'].endswith('not_timing')
    pd.testing.assert_frame_equal(frame, original)


def test_event_groups_and_lag_never_cross_plate_appearance_boundary():
    result = audit_swing_tracking(sample())
    groups = result['measurements']['miss_distance']['coverage_by_event_group']
    assert groups['takes'] == {'rows': 1, 'finite': 0}
    assert groups['bunt_attempts'] == {'rows': 1, 'finite': 1}
    assert groups['automatic_events'] == {'rows': 1, 'finite': 0}
    assert result['prior_event_coverage']['same_pa_recorded_successors_after_measured_ordinary_whiff'] == 2
    assert result['period_coverage']['train']['ordinary_whiffs_with_valid_miss_distance'] == 1
    assert result['period_coverage']['validation']['ordinary_whiffs_with_valid_miss_distance'] == 0
    assert result['period_coverage']['reused_september']['ordinary_whiffs_with_valid_miss_distance'] == 1


def test_missing_and_nonfinite_measurements_are_audited_without_invention():
    frame = sample().drop(columns=['miss_distance'])
    result = audit_swing_tracking(frame)
    assert not result['measurements']['miss_distance']['present']
    assert result['miss_distance_experiment']['status'] == 'blocked_no_usable_measurements'
    assert result['measurements']['swing_length']['finite'] == 0
    frame['miss_distance'] = [np.inf, np.nan, 'bad', -1., 0., np.nan, np.nan]
    result = audit_swing_tracking(frame)
    assert result['measurements']['miss_distance']['nonfinite_or_nonnumeric_nonmissing'] == 2
    assert result['miss_distance_experiment']['nonpositive_finite_miss_values'] == 2
    assert result['miss_distance_experiment']['primary_ordinary_whiff_rows'] == 0


def test_aggregate_profiles_cannot_supply_previous_pitch_measurements(tmp_path):
    profile = tmp_path / 'bat_tracking.csv'
    pd.DataFrame({'player_id': [10, 20], 'year': [2026, 2026],
                  'attack_direction': [1., 3.], 'early_percent': [.3, .4]}).to_csv(profile, index=False)
    result = audit_swing_tracking(sample(), [profile])
    detail = result['profile_exports'][0]
    assert detail['grain'] == 'player-season aggregate'
    assert detail['player_season_key_present']
    assert not detail['pitch_event_key_present']
    assert not detail['usable_as_previous_pitch_measurement']
    assert result['timing_candidate_fields_present'] == []


def test_column_name_alone_cannot_claim_documented_timing_measurement():
    frame = sample()
    frame['timing_error_ms'] = 1.
    result = audit_swing_tracking(frame)
    assert result['timing_candidate_fields_present'] == ['timing_error_ms']
    assert result['timing_status'] == 'requires_documented_field_verification'
    assert result['hypotheses']['A_mistiming_changes_pitch_repetition']['status'].startswith('not_testable')


def test_path_projection_provenance_and_safe_new_report(tmp_path):
    source = tmp_path / 'events.parquet'
    frame = sample()
    frame['unrelated_future_column'] = 'never needed by audit'
    frame.to_parquet(source, index=False)
    report = tmp_path / 'audit.json'
    result = write_swing_tracking_audit(source, report)
    stored = json.loads(report.read_text())
    assert stored['source_columns'] == len(frame.columns)
    assert len(stored['source']['sha256']) == 64
    assert stored['source_rows'] == len(frame)
    assert 'records' not in stored
    assert 'batter' not in stored
    assert result['external_acquisition']['new_pitch_data_downloaded'] is False
    with pytest.raises(FileExistsError):
        write_swing_tracking_audit(source, report)


def test_description_and_unique_nonmissing_keys_required():
    with pytest.raises(ValueError, match='description'):
        audit_swing_tracking(pd.DataFrame({'miss_distance': [2.]}))
    frame = sample()
    frame.loc[1, ['game_pk', 'at_bat_number', 'pitch_number']] = frame.loc[0, ['game_pk', 'at_bat_number', 'pitch_number']]
    with pytest.raises(ValueError, match='Unique'):
        audit_swing_tracking(frame)


def test_no_keys_means_no_assumed_successor_order():
    result = audit_swing_tracking(sample().drop(columns=['game_pk', 'at_bat_number', 'pitch_number']))
    assert not result['prior_event_coverage']['available']
