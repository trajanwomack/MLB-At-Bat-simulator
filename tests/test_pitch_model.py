"""Probability mathematics, chronological contracts and trained artifact roundtrip."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mlb_at_bat.pitch_model import (
    PitchSelectionModel,
    TrainingConfig,
    align_class_probabilities,
    choose_feature_block,
    eligible_target_mask,
    evaluate_probabilities,
    fit_target_taxonomy,
    prepare_model_frame,
    train_pitch_model,
)


def test_probability_metrics_and_reliability_have_known_values():
    # Every top prediction has confidence .8; half are correct.
    metrics, top, classwise = evaluate_probabilities(
        ["FF", "SL"], [[.8, .2], [.8, .2]], ["FF", "SL"], bins=5)
    assert metrics["multiclass_log_loss"] == pytest.approx(-np.log(.8 * .2) / 2)
    assert metrics["accuracy"] == .5
    assert metrics["multiclass_brier"] == pytest.approx(.68)
    assert metrics["top_label_ece"] == pytest.approx(.3)
    assert metrics["macro_classwise_ece"] == pytest.approx(.3)
    assert top["count"].sum() == 2
    assert top.loc[top["count"].gt(0), "observed_frequency"].tolist() == [.5]
    assert classwise.groupby("class")["count"].sum().to_dict() == {"FF": 2, "SL": 2}
    assert top.loc[top["count"].eq(0), "mean_probability"].isna().all()


def test_zero_and_one_probabilities_are_valid_but_log_loss_clips_zero():
    metrics, top, _ = evaluate_probabilities(["SL"], [[1, 0]], ["FF", "SL"], bins=10)
    assert metrics["multiclass_log_loss"] == pytest.approx(-np.log(1e-15))
    assert metrics["multiclass_brier"] == 2
    assert metrics["top_label_ece"] == 1
    assert top.iloc[-1]["count"] == 1


@pytest.mark.parametrize("probabilities", [
    [[.6, .5]], [[-.1, 1.1]], [[np.nan, .5]], [[np.inf, 0]], [[.5, .5, 0]],
])
def test_invalid_probability_rows_are_rejected(probabilities):
    with pytest.raises(ValueError):
        evaluate_probabilities(["FF"], probabilities, ["FF", "SL"])


def test_unknown_target_labels_and_empty_metrics_rejected():
    with pytest.raises(ValueError, match="outside"):
        evaluate_probabilities(["CH"], [[.5, .5]], ["FF", "SL"])
    with pytest.raises(ValueError, match="Nonempty"):
        evaluate_probabilities([], np.empty((0, 2)), ["FF", "SL"])


def test_taxonomy_is_training_only_and_other_has_actual_support():
    frame = pd.DataFrame({
        "game_date": ["2026-07-31"] * 9 + ["2026-08-01"] * 20,
        "pitch_type": ["FF"] * 5 + ["SL"] * 3 + ["CS"] + ["CS"] * 10 + ["KN"] * 10,
    })
    taxonomy = fit_target_taxonomy(frame, min_count=3)
    assert taxonomy["classes"] == ["FF", "OTHER", "SL"]
    assert taxonomy["mapping"] == {"CS": "OTHER", "FF": "FF", "SL": "SL"}
    assert taxonomy["train_raw_counts"] == {"CS": 1, "FF": 5, "SL": 3}
    assert taxonomy["pooled_training_codes"] == ["CS"]
    assert not taxonomy["forced_pooling_for_other_support"]
    forced = fit_target_taxonomy(frame, min_count=1)
    assert forced["forced_pooling_for_other_support"]
    assert forced["mapping"]["CS"] == "OTHER"


def test_target_exclusions_preserve_valid_pitches_in_unfinished_pas():
    frame = pd.DataFrame({
        "pitch_type": ["FF", "PO", "UN", "UNKNOWN", None, "SL", "CH", "CU", "SI"],
        "description": ["ball", "pitchout", "ball", "ball", "ball", "automatic_ball",
                        "automatic_strike", "ball", "ball"],
        "is_automatic_event": [False] * 9,
        "count_transition_status": ["start"] * 7 + ["inconsistent", "unverified"],
        "pa_outcome_eligible": [False] * 9,
    })
    assert eligible_target_mask(frame).tolist() == [True, False, False, False, False,
                                                   False, False, False, True]


def test_feature_block_selection_uses_log_loss_and_simplicity_tolerance():
    assert choose_feature_block({"core": 1.1, "pitcher": 1.0, "sequence": .9995,
                                 "batter": .9994}) == "pitcher"
    assert choose_feature_block({"core": 1.1, "pitcher": 1.0, "sequence": .995,
                                 "batter": .9994}) == "sequence"
    with pytest.raises(ValueError):
        choose_feature_block({"core": np.nan})


def test_serving_schema_has_stable_missing_handling_and_class_alignment():
    raw = pd.DataFrame({"balls": pd.Series([1, None], dtype="Int64"),
                        "pitcher": pd.Series([123, None], dtype="Int64"), "extra": [7, 8]})
    original = raw.copy(deep=True)
    prepared = prepare_model_frame(raw, ["pitcher", "balls"], ["pitcher"])
    assert prepared.pitcher.tolist() == ["123", "__MISSING__"]
    assert prepared.balls.dtype == np.dtype("float32")
    assert np.isnan(prepared.balls.iloc[1])
    pd.testing.assert_frame_equal(raw, original)
    np.testing.assert_array_equal(
        align_class_probabilities([[.7, .3]], ["SL", "FF"], ["FF", "SL"]), [[.3, .7]])
    with pytest.raises(ValueError, match="Missing model"):
        prepare_model_frame(raw, ["missing"], [])
    with pytest.raises(ValueError, match="match"):
        align_class_probabilities([[.7, .3]], ["SL", "FF"], ["FF", "OTHER"])


def test_resource_and_date_contracts():
    for config in (TrainingConfig(threads=5), TrainingConfig(iterations=0),
                   TrainingConfig(train_end="2026-10-01")):
        with pytest.raises(ValueError):
            config.validate()


def test_small_training_artifact_roundtrip_and_all_four_blocks(tmp_path, monkeypatch):
    pytest.importorskip("catboost")
    labels = (["FF", "SL", "FF", "CS"] * 8 + ["FF", "SL", "CS", "FF"] * 3
              + ["SL", "CS", "FF", "FF"] * 3)
    events = pd.DataFrame({"pitch_type": labels,
                           "game_date": ["2026-07-31"] * 32 + ["2026-08-15"] * 12
                           + ["2026-09-15"] * 12})

    def feature_stub(events, *, pitch_classes, pitch_type_mapping, **kwargs):
        size = len(events)
        frame = pd.DataFrame({"balls": np.arange(size) % 3,
                              "stand": ["L", "R"] * (size // 2),
                              "prior": np.tile([.6, .2, .1, .5], size // 4),
                              "previous": ["FF", "SL", None, "CS"] * (size // 4),
                              "swing": np.arange(size) % 5 / 5})
        return SimpleNamespace(
            X=frame, y=events.pitch_type.map(pitch_type_mapping).rename("pitch_type"),
            metadata=events[["game_date"]].assign(game_pk=1, pitcher=123),
            blocks={"core": ["balls", "stand"], "pitcher": ["prior"],
                    "sequence": ["previous"], "batter": ["swing"]},
            categorical_columns=["stand", "previous"], feature_definitions={},
            baseline_probabilities=pd.DataFrame({label: np.repeat(1 / len(pitch_classes), size)
                                                 for label in pitch_classes}))

    monkeypatch.setitem(sys.modules, "mlb_at_bat.pitch_features",
                        SimpleNamespace(build_pitch_features=feature_stub))
    output = tmp_path / "experiment"
    result = train_pitch_model(events, output,
                               config=TrainingConfig(min_class_count=10, iterations=3,
                                                     early_stopping_rounds=2, depth=2, threads=1))
    assert set(result["validation"]["blocks"]) == {"core", "pitcher", "sequence", "batter"}
    assert result["protocol"]["final_test_evaluations"] == 1
    assert result["splits"]["train"]["n_rows"] == 32
    assert result["splits"]["validation"]["n_rows"] == 12
    assert result["splits"]["test"]["n_rows"] == 12
    fitted = PitchSelectionModel.load(output)
    prepared = feature_stub(events, pitch_classes=fitted.manifest["classes"],
                            pitch_type_mapping=fitted.manifest["taxonomy"]["mapping"]).X.iloc[-12:]
    probabilities = fitted.predict_proba(prepared)
    assert probabilities.columns.tolist() == fitted.manifest["classes"]
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    stored = pd.read_parquet(output / "test_predictions.parquet")
    np.testing.assert_allclose(probabilities.to_numpy(),
                               stored[[f"prob_{label}" for label in probabilities]].to_numpy())
    assert len(json.loads((output / "artifact_checksums.json").read_text())) >= 20
    with pytest.raises(ValueError, match="empty"):
        train_pitch_model(events, output)
    (output / "model.cbm").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        PitchSelectionModel.load(output)
