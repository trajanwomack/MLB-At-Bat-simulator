"""Joint details are observed coherent vectors, with no held-out fallbacks."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from mlb_at_bat.conditional_generation import EmpiricalJointDetails, GenerationUnavailable, MEASUREMENT_COLUMNS
from mlb_at_bat.pitch_result_labels import DESCRIPTION_TO_RESULT
from mlb_at_bat.simulation_state import PAState


def source(rows):
    default = dict(game_date='2026-04-01', game_pk=1, pitcher=10, pitch_type='FF',
                   description='ball', events=None, balls=0, strikes=0,
                   p_throws='R', stand='R', release_speed=95., plate_x=.9,
                   plate_z=2., pfx_x=-.8, pfx_z=1.4)
    return pd.DataFrame([{**default, **row} for row in rows])


def state(**kwargs):
    return PAState(10, 20, **kwargs)


def test_joint_vectors_and_source_subtypes_are_sampled_together_reproducibly():
    rows = source([{}, {'description':'blocked_ball', 'release_speed':91.,
                       'plate_x':-1.3, 'plate_z':.5, 'pfx_x':-.4, 'pfx_z':1.1}])
    original = rows.copy(deep=True)
    generator = EmpiricalJointDetails(rows, min_support=1)
    def draw(seed):
        rng = np.random.default_rng(seed)
        return [generator.sample(state(), 'FF', 'ball', rng) for _ in range(20)]
    first, second = draw(41), draw(41)
    assert first == second
    observed = {tuple(getattr(row, n) for n in MEASUREMENT_COLUMNS) + (row.description,)
                for row in rows.itertuples()}
    for result in first:
        vector = tuple(getattr(result.characteristics, n) for n in MEASUREMENT_COLUMNS)
        assert vector + (result.source_description,) in observed
        assert result.donor_pitch_type == 'FF'
        assert DESCRIPTION_TO_RESULT[result.source_description] == 'ball'
        assert result.tier == 'pitcher_native_result_count_hands'
        assert result.support == 2 and not result.sparse_fallback
        assert result.generated and result.count_conditioned and result.pitcher_conditioned
        assert result.metadata['support'] == 2
        with pytest.raises(TypeError):
            result.metadata['support'] = 1000
    pd.testing.assert_frame_equal(rows, original)


def test_explicit_support_fallbacks_drop_only_documented_context():
    generator = EmpiricalJointDetails(source([{}, {'pitcher':11}]), min_support=2)
    result = generator.generate_details(state(), 'FF', 'ball', np.random.default_rng(1))
    assert result.tier == 'native_result_count_hands'
    assert result.count_conditioned and not result.pitcher_conditioned
    rows = source([{}, {'pitcher':11, 'balls':1}, {'pitcher':12, 'strikes':1}])
    result = EmpiricalJointDetails(rows, min_support=3).sample(state(), 'FF', 'ball', np.random.default_rng(1))
    assert result.tier == 'native_result_hands'
    assert not result.count_conditioned and result.batter_hand_conditioned
    result = generator.sample(state(batter_hand='L'), 'FF', 'ball', np.random.default_rng(1))
    assert result.tier == 'native_result_pitcher_hand'
    assert not result.batter_hand_conditioned and result.support == 2


def test_sparse_native_fallback_is_explicit_and_can_be_disabled():
    rows = source([{}])
    result = EmpiricalJointDetails(rows).sample(state(), 'FF', 'ball', np.random.default_rng(3))
    assert result.sparse_fallback and result.support == 1
    assert result.tier == 'native_result_pitcher_hand'
    with pytest.raises(GenerationUnavailable, match='support=1'):
        EmpiricalJointDetails(rows, allow_sparse=False).sample(state(), 'FF', 'ball', np.random.default_rng(3))


def test_no_cross_type_result_throwing_arm_or_constant_fallback():
    generator = EmpiricalJointDetails(source([{}]), min_support=1)
    for context, code, result in [(state(), 'SL', 'ball'), (state(), 'FF', 'hit_by_pitch'),
                                   (state(pitcher_hand='L'), 'FF', 'ball')]:
        with pytest.raises(GenerationUnavailable, match='No cross-type'):
            generator.sample(context, code, result, np.random.default_rng(1))


def test_training_and_query_cutoffs_exclude_future_dates_and_resumption():
    rows = source([{'game_date':'2026-07-30', 'release_speed':90.},
                   {'game_date':'2026-07-31', 'release_speed':91.},
                   {'game_date':'2026-08-01', 'release_speed':92.},
                   {'game_date':'2026-09-01', 'release_speed':93.},
                   {'game_date':'2026-06-16', 'game_pk':824912, 'release_speed':94.}])
    generator = EmpiricalJointDetails(rows, query_date='2026-09-10', min_support=1)
    assert generator.audit['complete_compatible_donor_rows'] == 2
    earlier = generator.sample(state(), 'FF', 'ball', np.random.default_rng(1), query_date='2026-07-31')
    assert earlier.support == 1 and earlier.characteristics.release_speed == 90.
    assert earlier.donor_cutoff_exclusive == '2026-07-31'
    for _ in range(5):
        result = generator.sample(state(), 'FF', 'ball', np.random.default_rng(_))
        assert result.characteristics.release_speed in {90.,91.}
    with pytest.raises(GenerationUnavailable):
        generator.sample(state(), 'FF', 'ball', np.random.default_rng(1), query_date='2026-07-30')
    constructed_earlier = EmpiricalJointDetails(rows, query_date='2026-07-31', min_support=1)
    assert constructed_earlier.audit['complete_compatible_donor_rows'] == 1


def test_incomplete_invalid_and_ambiguous_observations_are_not_donors():
    rows = source([{}, {'plate_x':np.nan}, {'release_speed':0.}, {'pfx_z':np.inf},
                   {'events':'catcher_interf'}, {'description':'automatic_ball'},
                   {'pitch_type':'PO', 'description':'pitchout'}, {'p_throws':None}])
    generator = EmpiricalJointDetails(rows, min_support=1)
    assert generator.audit['complete_compatible_donor_rows'] == 1
    assert generator.audit['excluded_incomplete_or_invalid_measurements'] == 3
    assert generator.audit['excluded_unknown_throwing_hand'] == 1
    assert generator.sample(state(), 'FF', 'ball', np.random.default_rng(1)).support == 1


def test_all_physical_results_have_compatible_raw_descriptions():
    descriptions = list(DESCRIPTION_TO_RESULT)
    generator = EmpiricalJointDetails(source([{'description':x} for x in descriptions]), min_support=1)
    for description in descriptions:
        outcome = DESCRIPTION_TO_RESULT[description]
        generated = generator.sample(state(), 'FF', outcome, np.random.default_rng(7))
        assert DESCRIPTION_TO_RESULT[generated.source_description] == outcome


def test_invalid_generation_inputs_fail_clearly():
    rows = source([{}])
    with pytest.raises(ValueError, match='columns'):
        EmpiricalJointDetails(rows.drop(columns='plate_x'))
    for minimum in [0, True, 1.5]:
        with pytest.raises(ValueError, match='min_support'):
            EmpiricalJointDetails(rows, min_support=minimum)
    with pytest.raises(ValueError, match='dates'):
        EmpiricalJointDetails(rows, query_date='2026-08-01T00:00Z')
    generator = EmpiricalJointDetails(rows)
    for code in ['OTHER','UN','PO','UNKNOWN','']:
        with pytest.raises(ValueError):
            generator.sample(state(), code, 'ball', np.random.default_rng(1))
    with pytest.raises(ValueError, match='physical result'):
        generator.sample(state(), 'FF', 'automatic_ball', np.random.default_rng(1))
    with pytest.raises(ValueError, match='Generator'):
        generator.sample(state(), 'FF', 'ball', None)
    with pytest.raises(ValueError, match='nonterminal'):
        generator.sample(replace(state(), balls=4, terminal_outcome='walk'), 'FF', 'ball', np.random.default_rng(1))
