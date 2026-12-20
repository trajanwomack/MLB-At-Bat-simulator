"""Chronological CatBoost pitch selection and probability evaluation.

Feature construction lives in :mod:`pitch_features`. This module never joins
full-season profiles or uses held-out outcomes to fit the classifier. Observed
history can advance after each date, while model parameters remain frozen.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from numbers import Integral
import platform
import shutil
import time
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


BLOCK_ORDER = ("core", "pitcher", "sequence", "batter")
EXCLUDED_CODES = frozenset({"", "UN", "UNKNOWN", "PO"})
AUTOMATIC_DESCRIPTIONS = frozenset({"automatic_ball", "automatic_strike"})
MISSING_CATEGORY = "__MISSING__"


@dataclass(frozen=True)
class TrainingConfig:
    train_end: str = "2026-08-01"
    validation_end: str = "2026-09-01"
    min_class_count: int = 100
    iterations: int = 400
    early_stopping_rounds: int = 40
    learning_rate: float = 0.08
    depth: int = 6
    l2_leaf_reg: float = 8.0
    threads: int = 4
    seed: int = 42
    calibration_bins: int = 15
    simplicity_tolerance: float = 0.001
    smoothing: float = 20.0
    recent_window: int = 50

    def validate(self) -> None:
        if pd.Timestamp(self.train_end) >= pd.Timestamp(self.validation_end):
            raise ValueError("train_end must precede validation_end")
        for name in ("min_class_count", "iterations", "early_stopping_rounds", "depth",
                     "threads", "calibration_bins", "recent_window"):
            if isinstance(getattr(self, name), bool) or not isinstance(getattr(self, name), Integral) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.threads > 4:
            raise ValueError("threads must not exceed the four-CPU resource limit")
        if not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if self.simplicity_tolerance < 0 or self.smoothing <= 0 or self.l2_leaf_reg < 0:
            raise ValueError("Invalid tolerance, smoothing or regularization")


def eligible_target_mask(events: pd.DataFrame) -> pd.Series:
    """Physical pitch targets only; reject malformed known count transitions."""
    if "pitch_type" not in events:
        raise ValueError("events requires pitch_type")
    codes = events.pitch_type.astype("string").str.strip().str.upper()
    mask = codes.notna() & ~codes.isin(EXCLUDED_CODES)
    if "is_automatic_event" in events:
        mask &= ~events.is_automatic_event.fillna(False).astype(bool)
    if "description" in events:
        mask &= ~events.description.isin(AUTOMATIC_DESCRIPTIONS)
    if "pitch_type_eligible" in events:
        mask &= events.pitch_type_eligible.fillna(False).astype(bool)
    if "count_transition_status" in events:
        mask &= events.count_transition_status.ne("inconsistent").fillna(True)
    for column, maximum in (("balls", 3), ("strikes", 2)):
        if column in events:
            mask &= pd.to_numeric(events[column], errors="coerce").between(0, maximum)
    return mask.fillna(False)


def fit_target_taxonomy(
    events: pd.DataFrame, *, train_end: str = "2026-08-01", min_count: int = 100
) -> dict:
    """Use training labels alone to define native classes and OTHER.

    Unseen future valid pitch codes map to OTHER. When no training code is rare,
    the least frequent training code is deliberately pooled into OTHER to give
    the fallback actual training support. Ties resolve alphabetically.
    """
    if min_count < 1 or "game_date" not in events:
        raise ValueError("Positive min_count and game_date are required")
    dates = pd.to_datetime(events.game_date, errors="raise").dt.normalize()
    if dates.isna().any():
        raise ValueError("game_date cannot be missing")
    eligible = eligible_target_mask(events) & dates.lt(pd.Timestamp(train_end))
    codes = events.loc[eligible, "pitch_type"].astype("string").str.strip().str.upper()
    counts = codes.value_counts()
    if len(counts) < 2:
        raise ValueError("Training data must contain at least two physical pitch types")
    retained = sorted(counts[counts.ge(min_count)].index.tolist())
    pooled = sorted(counts[counts.lt(min_count)].index.tolist())
    forced_pooling = False
    if not pooled:
        rarest = sorted(counts.index, key=lambda code: (int(counts[code]), code))[0]
        retained.remove(rarest)
        pooled = [rarest]
        forced_pooling = True
    if not retained:
        raise ValueError("No native pitch classes meet min_count; lower min_class_count")
    mapping = {str(code): (str(code) if code in retained else "OTHER") for code in counts.index}
    return {
        "classes": sorted(retained + ["OTHER"]),
        "mapping": dict(sorted(mapping.items())),
        "train_raw_counts": {str(k): int(v) for k, v in sorted(counts.items())},
        "pooled_training_codes": pooled,
        "forced_pooling_for_other_support": forced_pooling,
        "unseen_valid_code_policy": "OTHER",
        "excluded_codes": sorted(EXCLUDED_CODES),
        "train_end_exclusive": str(pd.Timestamp(train_end).date()),
        "min_class_count": min_count,
    }


def _checked_probabilities(probabilities, *, classes: Sequence[str], n_rows: int) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.shape != (n_rows, len(classes)):
        raise ValueError("Probability shape does not match rows and ordered classes")
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
        raise ValueError("Probabilities must be finite values in [0, 1]")
    if not np.allclose(probs.sum(axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("Each probability row must sum to one")
    return probs


def evaluate_probabilities(
    y_true: Sequence[str], probabilities, classes: Sequence[str], *, bins: int = 15
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Return log loss, accuracy, Brier, ECE and populated/empty reliability bins.

    Brier is the mean sum over classes (range 0..2). Top-label ECE bins the
    highest assigned probability. Classwise ECE is reported per class and as an
    unweighted class mean. Empty reliability bins retain count zero and NaNs.
    """
    labels = np.asarray(y_true, dtype=str)
    classes = list(classes)
    if not len(labels) or len(classes) < 2 or len(set(classes)) != len(classes) or bins < 1:
        raise ValueError("Nonempty labels, unique classes and positive bins are required")
    lookup = {label: index for index, label in enumerate(classes)}
    if set(labels) - set(classes):
        raise ValueError("y_true contains labels outside the fixed class taxonomy")
    probs = _checked_probabilities(probabilities, classes=classes, n_rows=len(labels))
    targets = np.array([lookup[label] for label in labels], dtype=np.int64)
    true_probs = probs[np.arange(len(labels)), targets]
    predicted = probs.argmax(axis=1)
    correct = predicted == targets
    confidence = probs.max(axis=1)
    onehot = np.eye(len(classes))[targets]

    def reliability(values, outcomes, class_name):
        indices = np.minimum((values * bins).astype(int), bins - 1)
        rows = []
        ece = 0.0
        for index in range(bins):
            subset = indices == index
            count = int(subset.sum())
            mean_probability = float(values[subset].mean()) if count else np.nan
            observed_frequency = float(outcomes[subset].mean()) if count else np.nan
            gap = abs(mean_probability - observed_frequency) if count else np.nan
            if count:
                ece += count / len(labels) * gap
            rows.append({"class": class_name, "bin": index, "lower": index / bins,
                         "upper": (index + 1) / bins, "count": count,
                         "mean_probability": mean_probability,
                         "observed_frequency": observed_frequency, "absolute_gap": gap})
        return rows, float(ece)

    top_rows, top_ece = reliability(confidence, correct, "top_label")
    class_rows = []
    class_ece = {}
    for index, label in enumerate(classes):
        rows, ece = reliability(probs[:, index], targets == index, label)
        class_rows.extend(rows)
        class_ece[label] = ece
    metrics = {
        "n_rows": len(labels),
        "multiclass_log_loss": float(-np.log(np.clip(true_probs, 1e-15, 1)).mean()),
        "accuracy": float(correct.mean()),
        "multiclass_brier": float(np.square(probs - onehot).sum(axis=1).mean()),
        "top_label_ece": top_ece,
        "macro_classwise_ece": float(np.mean(list(class_ece.values()))),
        "classwise_ece": class_ece,
        "calibration_bins": bins,
        "class_counts": {label: int((targets == index).sum()) for index, label in enumerate(classes)},
    }
    return metrics, pd.DataFrame(top_rows), pd.DataFrame(class_rows)


def prepare_model_frame(
    frame: pd.DataFrame, feature_columns: Sequence[str], categorical_columns: Sequence[str]
) -> pd.DataFrame:
    """Enforce the serving schema without fitting any data-dependent transforms."""
    columns = list(feature_columns)
    if len(set(columns)) != len(columns) or frame.columns.duplicated().any():
        raise ValueError("Feature column names must be unique")
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f"Missing model features: {sorted(missing)}")
    categorical = set(categorical_columns)
    if categorical - set(columns):
        raise ValueError("Categorical columns must be model features")
    result = frame.loc[:, columns].copy()
    for name in columns:
        if name in categorical:
            result[name] = result[name].astype("string").fillna(MISSING_CATEGORY).astype(str)
        else:
            numeric = pd.to_numeric(result[name], errors="raise")
            result[name] = numeric.to_numpy(dtype=np.float32, na_value=np.nan)
            if np.isinf(result[name]).any():
                raise ValueError(f"Infinite numeric feature: {name}")
    return result


def align_class_probabilities(probabilities, model_classes, classes) -> np.ndarray:
    """Reorder CatBoost output using label names; never assume class positions."""
    model_classes = [str(label) for label in model_classes]
    classes = list(classes)
    if set(model_classes) != set(classes) or len(model_classes) != len(classes):
        raise ValueError("Model classes do not match the manifest taxonomy")
    probs = np.asarray(probabilities)
    result = probs[:, [model_classes.index(label) for label in classes]]
    return _checked_probabilities(result, classes=classes, n_rows=len(result))


def choose_feature_block(validation_log_losses: Mapping[str, float], *, tolerance=0.001) -> str:
    """Choose the simplest cumulative block within tolerance of the best loss."""
    if not validation_log_losses or tolerance < 0 or set(validation_log_losses) - set(BLOCK_ORDER):
        raise ValueError("Invalid validation scores or simplicity tolerance")
    if not all(np.isfinite(value) for value in validation_log_losses.values()):
        raise ValueError("Validation scores must be finite")
    best = min(validation_log_losses.values())
    return next(block for block in BLOCK_ORDER
                if block in validation_log_losses and validation_log_losses[block] <= best + tolerance)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _catboost():
    try:
        import catboost
    except ImportError as exc:
        raise RuntimeError("Install the model dependencies: pip install -e '.[model]'") from exc
    return catboost


@dataclass
class PitchSelectionModel:
    """Frozen model for already prepared, strictly pre-pitch feature rows."""
    model: object
    manifest: dict

    @classmethod
    def load(cls, directory: str | Path) -> "PitchSelectionModel":
        directory = Path(directory)
        manifest = json.loads((directory / "model_manifest.json").read_text())
        model_path = directory / manifest["model_file"]
        if _sha256(model_path) != manifest["model_sha256"]:
            raise ValueError("Model SHA-256 does not match the manifest")
        model = _catboost().CatBoostClassifier()
        model.load_model(str(model_path))
        return cls(model, manifest)

    def predict_proba(self, prepared_features: pd.DataFrame) -> pd.DataFrame:
        frame = prepare_model_frame(prepared_features, self.manifest["feature_columns"],
                                    self.manifest["categorical_columns"])
        if frame.empty:
            return pd.DataFrame(index=frame.index, columns=self.manifest["classes"], dtype=float)
        probs = align_class_probabilities(self.model.predict_proba(frame), self.model.classes_,
                                          self.manifest["classes"])
        return pd.DataFrame(probs, index=frame.index, columns=self.manifest["classes"])


def _selection_classifier(classes, config):
    return _catboost().CatBoostClassifier(
        loss_function="MultiClass", eval_metric="MultiClass", class_names=classes,
        iterations=config.iterations, depth=config.depth, learning_rate=config.learning_rate,
        l2_leaf_reg=config.l2_leaf_reg, random_seed=config.seed, thread_count=config.threads,
        task_type="CPU", boosting_type="Plain", bootstrap_type="Bernoulli", subsample=0.8,
        max_ctr_complexity=1, counter_calc_method="SkipTest", allow_writing_files=False,
    )


def train_pitch_model(
    events: pd.DataFrame, output: str | Path, *, config: TrainingConfig | None = None,
    source_metadata: dict | None = None,
) -> dict:
    """Run cumulative-block validation, then score one frozen model on final test."""
    from .pitch_features import build_pitch_features

    config = config or TrainingConfig()
    config.validate()
    catboost = _catboost()
    output = Path(output)
    # Reusing an experiment directory could mingle artifacts/protocols.
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    timestamp_utc = datetime.now(timezone.utc).isoformat()
    taxonomy = fit_target_taxonomy(events, train_end=config.train_end,
                                   min_count=config.min_class_count)
    classes = taxonomy["classes"]
    print(f"Building historical features; classes={classes}", flush=True)
    bundle = build_pitch_features(events, pitch_classes=classes,
                                  pitch_type_mapping=taxonomy["mapping"],
                                  smoothing=config.smoothing, recent_window=config.recent_window)
    dates = pd.to_datetime(bundle.metadata.game_date).dt.normalize()
    masks = {
        "train": dates.lt(pd.Timestamp(config.train_end)),
        "validation": dates.ge(pd.Timestamp(config.train_end)) & dates.lt(pd.Timestamp(config.validation_end)),
        "test": dates.ge(pd.Timestamp(config.validation_end)),
    }
    for label, mask in masks.items():
        if not mask.any():
            raise ValueError(f"Empty chronological split: {label}")
    if set(bundle.y.loc[masks["train"]].astype(str)) != set(classes):
        raise ValueError("Every target class must have training support")
    if set(bundle.y.astype(str)) - set(classes):
        raise ValueError("Feature labels violate the training-only taxonomy")
    if not (len(bundle.X) == len(bundle.y) == len(bundle.metadata)):
        raise ValueError("Feature bundle rows are not aligned")
    if not bundle.X.index.equals(bundle.y.index) or not bundle.X.index.equals(bundle.metadata.index):
        raise ValueError("Feature bundle indices are not aligned")
    split_summary = {
        name: {"n_rows": int(mask.sum()), "first_date": str(dates[mask].min().date()),
               "last_date": str(dates[mask].max().date())}
        for name, mask in masks.items()
    }
    print(f"Chronological splits: {split_summary}", flush=True)
    baseline = bundle.baseline_probabilities.loc[:, classes]
    _checked_probabilities(baseline, classes=classes, n_rows=len(bundle.y))
    validation_baseline, top, classwise = evaluate_probabilities(
        bundle.y.loc[masks["validation"]], baseline.loc[masks["validation"]], classes,
        bins=config.calibration_bins)
    top.to_csv(output / "validation_baseline_top_label_calibration.csv", index=False)
    classwise.to_csv(output / "validation_baseline_classwise_calibration.csv", index=False)
    validation_results = {}
    cumulative = []
    categorical = set(bundle.categorical_columns)
    feature_sets = {}
    models = {}
    for block in BLOCK_ORDER:
        if block not in bundle.blocks:
            raise ValueError(f"Missing feature block: {block}")
        for column in bundle.blocks[block]:
            if column not in cumulative:
                cumulative.append(column)
        feature_sets[block] = list(cumulative)
        cats = [column for column in cumulative if column in categorical]
        # Test rows never enter a Pool/eval_set or feature transform during tuning.
        train_frame = prepare_model_frame(bundle.X.loc[masks["train"]], cumulative, cats)
        validation_frame = prepare_model_frame(bundle.X.loc[masks["validation"]], cumulative, cats)
        train_pool = catboost.Pool(train_frame, label=bundle.y.loc[masks["train"]].astype(str),
                                   cat_features=cats)
        validation_pool = catboost.Pool(validation_frame,
                                        label=bundle.y.loc[masks["validation"]].astype(str),
                                        cat_features=cats)
        model = _selection_classifier(classes, config)
        block_started = time.monotonic()
        print(f"Training cumulative block {block}: {len(cumulative)} features", flush=True)
        model.fit(train_pool, eval_set=validation_pool, use_best_model=True,
                  early_stopping_rounds=config.early_stopping_rounds, verbose=50)
        probs = align_class_probabilities(model.predict_proba(validation_frame), model.classes_, classes)
        metrics, top, classwise = evaluate_probabilities(
            bundle.y.loc[masks["validation"]], probs, classes, bins=config.calibration_bins)
        metrics.update({"feature_count": len(cumulative), "tree_count": int(model.tree_count_),
                        "best_iteration_zero_based": int(model.get_best_iteration()),
                        "training_seconds": round(time.monotonic() - block_started, 3)})
        validation_results[block] = metrics
        top.to_csv(output / f"validation_{block}_top_label_calibration.csv", index=False)
        classwise.to_csv(output / f"validation_{block}_classwise_calibration.csv", index=False)
        model.save_model(str(output / f"{block}.cbm"))
        pd.DataFrame({"feature": cumulative, "importance": model.feature_importances_}).sort_values(
            "importance", ascending=False).to_csv(output / f"{block}_feature_importances.csv", index=False)
        models[block] = model
        _write_json(output / "validation_results.json", {
            "config": asdict(config), "taxonomy": taxonomy, "splits": split_summary,
            "baseline": validation_baseline, "blocks": validation_results})
        print(f"{block}: validation log loss={metrics['multiclass_log_loss']:.6f}, "
              f"accuracy={metrics['accuracy']:.4f}, ECE={metrics['top_label_ece']:.4f}", flush=True)
        del train_pool, validation_pool, train_frame, validation_frame

    selected = choose_feature_block(
        {block: metrics["multiclass_log_loss"] for block, metrics in validation_results.items()},
        tolerance=config.simplicity_tolerance)
    selected_features = feature_sets[selected]
    selected_cats = [column for column in selected_features if column in categorical]
    model = models[selected]
    shutil.copyfile(output / f"{selected}.cbm", output / "model.cbm")
    print(f"Selected {selected} using validation only; evaluating final test once", flush=True)
    test_frame = prepare_model_frame(bundle.X.loc[masks["test"]], selected_features, selected_cats)
    test_probs = align_class_probabilities(model.predict_proba(test_frame), model.classes_, classes)
    test_metrics, test_top, test_classes = evaluate_probabilities(
        bundle.y.loc[masks["test"]], test_probs, classes, bins=config.calibration_bins)
    baseline_metrics, baseline_top, baseline_classes = evaluate_probabilities(
        bundle.y.loc[masks["test"]], baseline.loc[masks["test"]], classes,
        bins=config.calibration_bins)
    test_top.to_csv(output / "test_model_top_label_calibration.csv", index=False)
    test_classes.to_csv(output / "test_model_classwise_calibration.csv", index=False)
    baseline_top.to_csv(output / "test_baseline_top_label_calibration.csv", index=False)
    baseline_classes.to_csv(output / "test_baseline_classwise_calibration.csv", index=False)
    test_metadata = bundle.metadata.loc[masks["test"]].reset_index(drop=True).copy()
    test_metadata["target_pitch_type"] = bundle.y.loc[masks["test"]].astype(str).to_numpy()
    for index, label in enumerate(classes):
        test_metadata[f"prob_{label}"] = test_probs[:, index]
        test_metadata[f"baseline_prob_{label}"] = baseline.loc[masks["test"], label].to_numpy()
    test_metadata.to_parquet(output / "test_predictions.parquet", index=False)
    manifest = {
        "created_at_utc": timestamp_utc,
        "format_version": 1, "model_type": "CatBoostClassifier", "model_file": "model.cbm",
        "model_sha256": _sha256(output / "model.cbm"), "selected_feature_block": selected,
        "feature_columns": selected_features, "categorical_columns": selected_cats,
        "classes": classes, "taxonomy": taxonomy, "config": asdict(config),
        "feature_blocks": {name: list(columns) for name, columns in bundle.blocks.items()},
        "feature_definitions": bundle.feature_definitions,
        "serving_input": "Prepared pre-pitch features from build_pitch_features; never raw outcomes",
        "history_protocol": "Daily-frozen histories from strictly earlier dates; within-game lags use preceding rows. Observed validation/test history advances after date end. Classifier remains frozen.",
        "refit_after_selection": False,
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "catboost": catboost.__version__},
        "source": source_metadata or {},
        "source_module_sha256": {
            "pitch_model.py": _sha256(Path(__file__)),
            "pitch_features.py": _sha256(Path(__file__).with_name("pitch_features.py")),
        },
    }
    _write_json(output / "model_manifest.json", manifest)
    results = {
        "created_at_utc": timestamp_utc,
        "protocol": {"selection_metric": "validation_multiclass_log_loss",
                     "simplicity_tolerance": config.simplicity_tolerance,
                     "final_test_evaluations": 1, "refit_after_selection": False,
                     "calibration": "Equal-width reliability and ECE; no post-hoc calibration fitted",
                     "baseline": "Strictly prior-date smoothed pitcher repertoire; league fallback"},
        "config": asdict(config), "taxonomy": taxonomy, "splits": split_summary,
        "validation": {"baseline": validation_baseline, "blocks": validation_results},
        "selected_feature_block": selected,
        "test": {"model": test_metrics, "baseline": baseline_metrics,
                 "log_loss_improvement": baseline_metrics["multiclass_log_loss"] - test_metrics["multiclass_log_loss"],
                 "accuracy_improvement": test_metrics["accuracy"] - baseline_metrics["accuracy"]},
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "source": source_metadata or {},
        "versions": manifest["versions"],
        "source_module_sha256": manifest["source_module_sha256"],
    }
    _write_json(output / "results.json", results)
    artifacts = {str(path.relative_to(output)): {"bytes": path.stat().st_size, "sha256": _sha256(path)}
                 for path in sorted(output.iterdir()) if path.is_file()}
    _write_json(output / "artifact_checksums.json", artifacts)
    print(json.dumps({"selected": selected, "test_model": test_metrics,
                      "test_baseline": baseline_metrics}, indent=2), flush=True)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train", help="Train and evaluate four cumulative feature blocks")
    train.add_argument("--input", type=Path, required=True, help="Cleaned pitch_events.parquet")
    train.add_argument("--output", type=Path, required=True, help="New/empty experiment directory")
    train.add_argument("--iterations", type=int, default=400)
    train.add_argument("--threads", type=int, default=4)
    train.add_argument("--train-end", default="2026-08-01")
    train.add_argument("--validation-end", default="2026-09-01")
    train.add_argument("--min-class-count", type=int, default=100)
    args = parser.parse_args(argv)
    config = TrainingConfig(iterations=args.iterations, threads=args.threads,
                            train_end=args.train_end, validation_end=args.validation_end,
                            min_class_count=args.min_class_count)
    config.validate()
    source = {"path": str(args.input), "bytes": args.input.stat().st_size,
              "sha256": _sha256(args.input)}
    events = pd.read_parquet(args.input)
    train_pitch_model(events, args.output, config=config, source_metadata=source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
