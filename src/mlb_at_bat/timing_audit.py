"""Coverage and semantic audit for swing timing and spatial miss research.

This module never estimates timing from an outcome label or a bat-geometry
proxy. It writes aggregates only, and never trains or changes frozen models.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

KEY = ('game_pk', 'at_bat_number', 'pitch_number')
WHIFFS = frozenset({'swinging_strike', 'swinging_strike_blocked'})
BUNTS = frozenset({'missed_bunt', 'foul_bunt', 'bunt_foul_tip'})
SWINGS = WHIFFS | frozenset({'foul', 'foul_tip', 'hit_into_play', 'swinging_pitchout'})
TAKES = frozenset({'ball', 'blocked_ball', 'called_strike', 'hit_by_pitch', 'pitchout'})
AUTOMATIC = frozenset({'automatic_ball', 'automatic_strike'})
TIMING_CANDIDATES = ('swing_timing', 'swing_timing_ms', 'timing_error_ms',
                     'swing_timing_error', 'early_late', 'swing_timing_y')
ALIGNMENT_CANDIDATES = ('miss_distance_x', 'miss_distance_z', 'swing_alignment_x',
                        'swing_alignment_z', 'swing_timing_x', 'swing_timing_z')
CSV_DOCS = 'https://baseballsavant.mlb.com/csv-docs'
BAT_TRACKING = 'https://baseballsavant.mlb.com/leaderboard/bat-tracking'
TIMING_LEADERBOARD = ('https://baseballsavant.mlb.com/leaderboard/bat-tracking/'
                     'swing-timing-miss-distance?type=batter&season[]=2026&split[]=api_pitch_type_group09')

FIELD_DEFINITIONS = {
    'miss_distance': {'units': 'inches', 'classification': 'measured_scalar_miss_distance',
        'definition': 'Closest-approach separation between the ball and the barrel half of the bat; bunt attempts are excluded by the official metric definition.',
        'source': TIMING_LEADERBOARD},
    'bat_speed': {'units': 'mph', 'classification': 'measured_bat_geometry_not_timing',
        'definition': 'Speed at the bat sweet spot; not an early/late timing error.', 'source': BAT_TRACKING},
    'swing_length': {'units': 'feet', 'classification': 'measured_bat_geometry_not_timing',
        'definition': 'Total tracked travel of the bat head in three-dimensional space.', 'source': BAT_TRACKING},
    'attack_angle': {'units': 'degrees', 'classification': 'measured_bat_geometry_not_miss_alignment',
        'definition': 'Vertical direction of sweet-spot movement relative to the ground; not signed ball-to-bat miss alignment.', 'source': CSV_DOCS},
    'attack_direction': {'units': 'degrees', 'classification': 'measured_bat_geometry_not_miss_alignment',
        'definition': 'Horizontal direction of sweet-spot movement relative to center field; not early/late timing or ball-to-bat horizontal alignment.', 'source': CSV_DOCS},
    'swing_path_tilt': {'units': 'degrees', 'classification': 'measured_bat_geometry_not_timing',
        'definition': 'Swing-plane tilt relative to the ground in the 40 milliseconds before contact; the 40-ms window is not a swing-timing error.', 'source': CSV_DOCS},
    'intercept_ball_minus_batter_pos_x_inches': {'units': 'inches', 'classification': 'intercept_position_not_miss_alignment',
        'definition': 'Horizontal separation between the bat/ball intercept point and the batter center of mass; not bat-to-ball miss distance.', 'source': CSV_DOCS},
    'intercept_ball_minus_batter_pos_y_inches': {'units': 'inches', 'classification': 'intercept_position_not_timing',
        'definition': 'Mound-to-plate separation between the intercept point and batter center of mass; not early/late timing error.', 'source': CSV_DOCS},
}


def _counts(values: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in values.fillna('<MISSING>').value_counts().sort_index().items()}


def _numeric_coverage(frame: pd.DataFrame, field: str, masks: dict[str, pd.Series]) -> dict:
    present = field in frame
    raw = frame[field] if present else pd.Series(np.nan, index=frame.index)
    numeric = pd.to_numeric(raw, errors='coerce').to_numpy(dtype=float, na_value=np.nan)
    finite = pd.Series(np.isfinite(numeric), index=frame.index)
    values = numeric[finite.to_numpy()]
    return {'present': present, 'nonmissing': int(raw.notna().sum()), 'finite': int(finite.sum()),
        'nonfinite_or_nonnumeric_nonmissing': int((raw.notna() & ~finite).sum()),
        'minimum': float(values.min()) if len(values) else None,
        'maximum': float(values.max()) if len(values) else None,
        'median': float(np.median(values)) if len(values) else None,
        'coverage_by_event_group': {name: {'rows': int(mask.sum()),
            'finite': int((mask & finite).sum())} for name, mask in masks.items()},
        'coverage_by_description': {str(name): {'rows': len(group),
            'finite': int(finite.loc[group.index].sum())}
            for name, group in frame.groupby('_description', dropna=False, sort=True)}}


def audit_swing_tracking(events: pd.DataFrame | str | Path,
                        profile_paths: Iterable[str | Path] = (), *,
                        source_provenance: list[dict] | None = None) -> dict:
    """Audit actual columns and aggregates; no per-pitch records are returned.

    Candidate field names alone never establish a valid measured timing signal:
    new fields need documented semantics, units and coverage before experiments.
    Path input projects only audit fields rather than loading the full source.
    """
    source = {}
    if not isinstance(events, pd.DataFrame):
        path = Path(events)
        columns = pq.ParquetFile(path).schema_arrow.names
        needed = {*KEY, 'game_date', 'description', *FIELD_DEFINITIONS,
                  *TIMING_CANDIDATES, *ALIGNMENT_CANDIDATES}
        frame = pd.read_parquet(path, columns=[name for name in columns if name in needed])
        with path.open('rb') as stream:
            source = {'filename': path.name, 'bytes': path.stat().st_size,
                      'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}
    else:
        columns = list(events.columns)
        frame = events.copy()
    if 'description' not in frame:
        raise ValueError('description is required to separate takes, swings, bunts and automatic events')
    if frame.index.has_duplicates:
        frame = frame.reset_index(drop=True)
    frame['_description'] = frame.description.astype('string').str.strip().str.lower()
    desc = frame['_description']
    masks = {'ordinary_whiffs': desc.isin(WHIFFS), 'non_bunt_swings': desc.isin(SWINGS),
        'bunt_attempts': desc.isin(BUNTS), 'takes': desc.isin(TAKES),
        'automatic_events': desc.isin(AUTOMATIC),
        'unclassified_events': ~desc.isin(WHIFFS | SWINGS | BUNTS | TAKES | AUTOMATIC)}
    measurements = {name: {**definition, **_numeric_coverage(frame, name, masks)}
                    for name, definition in FIELD_DEFINITIONS.items()}
    miss = pd.to_numeric(frame.get('miss_distance', pd.Series(np.nan, index=frame.index)), errors='coerce')
    finite_miss = pd.Series(np.isfinite(miss.to_numpy(dtype=float, na_value=np.nan)), index=frame.index)
    positive_miss = finite_miss & miss.gt(0).fillna(False)
    eligible_miss = positive_miss & desc.isin(WHIFFS)
    splits = {}
    if 'game_date' in frame:
        dates = pd.to_datetime(frame.game_date, errors='raise').dt.normalize()
        for name, mask in {'train': dates.lt('2026-08-01'),
                           'validation': dates.ge('2026-08-01') & dates.lt('2026-09-01'),
                           'reused_september': dates.ge('2026-09-01')}.items():
            splits[name] = {'source_rows': int(mask.sum()),
                'ordinary_whiffs': int((mask & desc.isin(WHIFFS)).sum()),
                'ordinary_whiffs_with_valid_miss_distance': int((mask & eligible_miss).sum())}
    lag = {'available': False, 'reason': 'Pitch keys unavailable; no assumed row-order lag.'}
    if set(KEY) <= set(frame):
        if frame[list(KEY)].isna().any().any() or frame.duplicated(list(KEY)).any():
            raise ValueError('Unique nonmissing pitch keys are required for prior-event coverage')
        ordered = frame.sort_values(list(KEY), kind='stable').copy()
        ordered['_eligible_miss'] = eligible_miss.loc[ordered.index]
        previous = ordered.groupby(list(KEY[:2]), sort=False)._eligible_miss.shift().eq(True)
        lag = {'available': True, 'same_pa_recorded_successors_after_measured_ordinary_whiff': int(previous.sum()),
            'semantics': 'Exactly preceding recorded event within the same PA; this count is not the final model-eligible shared experiment cohort.'}
    profiles = []
    for entry in profile_paths:
        path = Path(entry)
        table = pd.read_csv(path)
        keys = ['player_id', 'year']
        profiles.append({'filename': path.name, 'rows': len(table), 'columns': list(table),
            'grain': 'player-season aggregate' if set(keys) <= set(table) and not set(KEY) <= set(table) else 'requires_grain_review',
            'player_season_key_present': set(keys) <= set(table),
            'player_season_duplicates': int(table.duplicated(keys).sum()) if set(keys) <= set(table) else None,
            'pitch_event_key_present': set(KEY) <= set(table),
            'usable_as_previous_pitch_measurement': False,
            'reason': 'A season profile has no unique game/PA/pitch join and can leak future season information into historical rows.'})
    suspected_timing = [name for name in TIMING_CANDIDATES if name in columns]
    suspected_alignment = [name for name in ALIGNMENT_CANDIDATES if name in columns]
    return {'schema_version': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'source': source, 'source_rows': len(frame), 'source_columns': len(columns),
        'source_description_counts': _counts(desc),
        'pitch_join_keys': list(KEY), 'pitch_join_keys_available': set(KEY) <= set(frame),
        'measurements': measurements, 'period_coverage': splits, 'prior_event_coverage': lag,
        'miss_distance_experiment': {'status': 'measured_scalar_distance_available' if eligible_miss.any() else 'blocked_no_usable_measurements',
            'primary_ordinary_whiff_rows': int(eligible_miss.sum()),
            'ordinary_whiff_rows': int(desc.isin(WHIFFS).sum()),
            'nonpositive_finite_miss_values': int((finite_miss & miss.le(0).fillna(False)).sum()),
            'nonordinary_description_measurements': _counts(desc.loc[finite_miss & ~desc.isin(WHIFFS)]),
            'policy': 'Primary experiment uses only lagged positive finite miss distance after ordinary non-bunt whiffs; unusual foul-tip/bunt measurements are audited, not silently treated as comparable misses.'},
        'timing_candidate_fields_present': suspected_timing,
        'alignment_candidate_fields_present': suspected_alignment,
        'timing_status': 'requires_documented_field_verification' if suspected_timing else 'unavailable_in_current_pitch_source',
        'alignment_status': 'requires_documented_field_verification' if suspected_alignment else 'unavailable_in_current_pitch_source',
        'hypotheses': {
            'A_mistiming_changes_pitch_repetition': {'status': 'not_testable_with_verified_current_fields',
                'reason': 'No verified pitch-level timing error or early/on-time/late classification; scalar miss distance is not a timing measurement.'},
            'B_miss_distance_alignment_improves_next_result': {'status': 'scalar_distance_component_testable' if eligible_miss.any() else 'blocked_no_usable_measurements',
                'reason': 'Measured scalar distance is available for a lagged ordinary-whiff experiment; signed over/under and horizontal ball-to-bat alignment are unavailable.'},
            'C_timing_adds_value_beyond_previous_pitch': {'status': 'not_testable_with_verified_current_fields',
                'reason': 'No verified timing measurement. Bat speed, attack direction and intercept position cannot establish early/late timing.'}},
        'profile_exports': profiles, 'official_sources': source_provenance or [],
        'official_metric_definitions': {'miss_distance_units': 'inches',
            'on_time_reference': 'Official leaderboard defines on-time as within +/-7 ms of perfect timing; this event-level quantity is not in the current source.',
            'centered_reference': 'Official leaderboard defines centered as within +/-4 inches horizontally.',
            'lined_up_reference': 'Official leaderboard defines lined-up as within +/-2 inches vertically.',
            'leaderboard_grain': 'Player/team/league, season and optional split aggregates, not a pitch-event table.',
            'leaderboard_url': TIMING_LEADERBOARD},
        'research_protocol': {'frozen_models_changed': False, 'core_loop_depends_on_tracking': False,
            'no_early_late_inference_from_outcome': True, 'no_timing_error_from_distance_divided_by_velocity': True,
            'no_observed_future_measurements_in_simulated_history': True,
            'experiment_splits': 'March-July training; August development comparison only. September is a reused diagnostic benchmark, never a fresh combined-model test.',
            'simulation_dependency': 'Any future timing/miss feature requires its own coherent generation mechanism before simulated use.'},
        'external_acquisition': {'new_pitch_data_downloaded': False,
            'official_reference_url': TIMING_LEADERBOARD,
            'needed': 'A documented official pitch-level timing and signed miss-alignment export with game_pk/at_bat_number/pitch_number, units, coverage and date provenance.',
            'method': 'Inspect the official Statcast Search CSV export and CSV documentation for supported event fields; obtain a documented event-level export if available. Aggregate leaderboard timing percentages cannot replace pitch measurements. Availability of a public event-level timing export has not been established.'}}


def write_swing_tracking_audit(events, output: str | Path, profile_paths=(), *, source_provenance=None) -> dict:
    """Write one new aggregate JSON report; preserve source and prior reports."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Preserve the existing audit: {output}')
    result = audit_swing_tracking(events, profile_paths, source_provenance=source_provenance)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return result
