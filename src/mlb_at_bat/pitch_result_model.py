"""Private CatBoost pitch-result training with chronological block evaluation.

Training conditions on the observed pitch type. Simulation must supply the
sampled pitch type instead. No current measured pitch characteristics enter X.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
from numbers import Integral
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import pandas as pd

from .pitch_model import (
    _catboost, _checked_probabilities, _sha256, _write_json,
    align_class_probabilities, evaluate_probabilities, prepare_model_frame,
)


BLOCK_ORDER = ("context", "pitch", "pitcher", "batter", "sequence")


@dataclass(frozen=True)
class ResultTrainingConfig:
    train_end: str = "2026-08-01"
    validation_end: str = "2026-09-01"
    iterations: int = 200
    early_stopping_rounds: int = 30
    learning_rate: float = .10
    depth: int = 5
    border_count: int = 64
    one_hot_max_size: int = 32
    l2_leaf_reg: float = 8.
    threads: int = 4
    seed: int = 42
    calibration_bins: int = 15
    simplicity_tolerance: float = .001
    smoothing: float = 20.
    recent_window: int = 50

    def validate(self) -> None:
        boundaries = pd.to_datetime([self.train_end, self.validation_end], errors="raise")
        if boundaries.isna().any() or boundaries[0] >= boundaries[1]:
            raise ValueError("train_end must precede validation_end")
        for name in ("iterations", "early_stopping_rounds", "depth", "border_count",
                     "one_hot_max_size", "threads", "calibration_bins", "recent_window"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.depth > 10 or self.threads > 4:
            raise ValueError("This sprint supports depth <=10 and at most four CPU threads")
        if not np.isfinite(self.learning_rate) or not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be finite and in (0,1]")
        for name, minimum, inclusive in (("smoothing", 0, False),
                                         ("l2_leaf_reg", 0, True),
                                         ("simplicity_tolerance", 0, True)):
            value = getattr(self, name)
            if not np.isfinite(value) or (value < minimum if inclusive else value <= minimum):
                raise ValueError(f"Invalid {name}")


def select_result_block(scores: dict[str, float], tolerance: float = .001) -> str:
    if not scores or set(scores) - set(BLOCK_ORDER) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid feature block scores or tolerance")
    if not all(np.isfinite(value) for value in scores.values()):
        raise ValueError("Validation scores must be finite")
    best = min(scores.values())
    return next(name for name in BLOCK_ORDER if name in scores and scores[name] <= best + tolerance)


def outcome_performance(y_true, probabilities, classes) -> dict:
    """Aggregate performance; zero-support precision/recall is explicitly null."""
    y = np.asarray(y_true, dtype=str)
    p = _checked_probabilities(probabilities, classes=classes, n_rows=len(y))
    if not len(y) or set(y) - set(classes):
        raise ValueError("Nonempty known outcomes required")
    indices = {label: i for i, label in enumerate(classes)}
    actual = np.asarray([indices[label] for label in y])
    predicted = p.argmax(axis=1)
    performance = {}
    for i, label in enumerate(classes):
        positive, selected = actual == i, predicted == i
        support, prediction_count = int(positive.sum()), int(selected.sum())
        true_positive = int((positive & selected).sum())
        precision = true_positive / prediction_count if prediction_count else None
        recall = true_positive / support if support else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision is not None and recall is not None and precision + recall else
              (0. if support and prediction_count else None))
        performance[label] = {
            "support": support, "predicted_count": prediction_count,
            "true_positives": true_positive, "precision": precision,
            "recall": recall, "f1": f1,
            "conditional_log_loss": (float(-np.log(np.clip(p[positive, i], 1e-15, 1)).mean())
                                     if support else None),
            "binary_brier": float(np.square(p[:, i] - positive).mean()),
        }
    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(confusion, (actual, predicted), 1)
    return {"per_outcome": performance, "confusion_matrix": confusion.tolist(),
            "confusion_class_order": list(classes)}


def _evaluate(y, p, classes, bins):
    metrics, top, classwise = evaluate_probabilities(y, p, classes, bins=bins)
    metrics.update(outcome_performance(y, p, classes))
    return metrics, top, classwise


def _splits(bundle, config):
    dates = pd.to_datetime(bundle.metadata.game_date, errors="raise").dt.normalize()
    if dates.isna().any():
        raise ValueError("Feature dates cannot be missing")
    masks = {
        "train": dates.lt(pd.Timestamp(config.train_end)),
        "validation": dates.ge(pd.Timestamp(config.train_end)) & dates.lt(pd.Timestamp(config.validation_end)),
        "test": dates.ge(pd.Timestamp(config.validation_end)),
    }
    if not (bundle.X.index.equals(bundle.y.index) and bundle.X.index.equals(bundle.metadata.index)):
        raise ValueError("Feature/target/metadata rows are not aligned")
    for name, mask in masks.items():
        if not mask.any():
            raise ValueError(f"Empty chronological partition: {name}")
    summary = {
        name: {"n_rows": int(mask.sum()), "first_date": str(dates[mask].min().date()),
               "last_date": str(dates[mask].max().date())}
        for name, mask in masks.items()
    }
    return masks, summary


def _new_classifier(classes, config):
    return _catboost().CatBoostClassifier(
        loss_function="MultiClass", eval_metric="MultiClass", class_names=list(classes),
        iterations=config.iterations, depth=config.depth, border_count=config.border_count,
        one_hot_max_size=config.one_hot_max_size, learning_rate=config.learning_rate,
        l2_leaf_reg=config.l2_leaf_reg, random_seed=config.seed, thread_count=config.threads,
        task_type="CPU", boosting_type="Plain", bootstrap_type="Bernoulli", subsample=.8,
        max_ctr_complexity=1, counter_calc_method="SkipTest", allow_writing_files=False,
    )


class _Progress:
    def __init__(self, label):
        self.label = label

    def after_iteration(self, info):
        if info.iteration == 1 or info.iteration % 25 == 0:
            validation = info.metrics.get("validation", {}).get("MultiClass", [])
            suffix = f" validation_log_loss={validation[-1]:.6f}" if validation else ""
            print(f"{self.label}: iteration {info.iteration}{suffix}", flush=True)
        return True


def _feature_bundle(events, config):
    from .pitch_result_features import build_pitch_result_features
    from .pitch_result_labels import RESULT_CLASSES
    bundle = build_pitch_result_features(events, classes=RESULT_CLASSES,
                                         smoothing=config.smoothing,
                                         recent_window=config.recent_window)
    return bundle, list(RESULT_CLASSES)


def benchmark_pitch_result(events, *, config=None, train_rows=20000, validation_rows=5000,
                           iterations=20) -> dict:
    """Benchmark train/validation rows only; never evaluate September."""
    config = config or ResultTrainingConfig()
    config.validate()
    if min(train_rows, validation_rows, iterations) < 1:
        raise ValueError("Benchmark row and iteration limits must be positive")
    start = time.monotonic()
    bundle, classes = _feature_bundle(events, config)
    masks, _ = _splits(bundle, config)
    train_indices = bundle.y.loc[masks['train']].groupby(bundle.y.loc[masks['train']], sort=True).head(1).index
    extra = bundle.y.loc[masks['train']].drop(index=train_indices)
    extra = extra.sample(n=min(max(train_rows - len(train_indices), 0), len(extra)), random_state=config.seed)
    train_indices = train_indices.append(extra.index)
    val_indices = bundle.y.loc[masks['validation']].head(validation_rows).index
    columns = [name for block in BLOCK_ORDER for name in bundle.blocks[block]]
    cats = [name for name in columns if name in bundle.categorical_columns]
    train_x = prepare_model_frame(bundle.X.loc[train_indices], columns, cats)
    val_x = prepare_model_frame(bundle.X.loc[val_indices], columns, cats)
    if set(bundle.y.loc[train_indices]) != set(classes):
        raise ValueError("Benchmark training sample lacks required outcome classes")
    benchmark_config = replace(config, iterations=iterations)
    model = _new_classifier(classes, benchmark_config)
    fit_start = time.monotonic()
    model.fit(train_x, bundle.y.loc[train_indices].astype(str), cat_features=cats,
              eval_set=(val_x, bundle.y.loc[val_indices].astype(str)), verbose=False,
              callbacks=[_Progress('benchmark')])
    fit_seconds = time.monotonic() - fit_start
    return {"kind": "training_resource_benchmark", "test_evaluated": False,
            "train_rows": len(train_indices), "validation_rows": len(val_indices),
            "feature_count": len(columns), "iterations": iterations,
            "fit_seconds": round(fit_seconds, 3), "total_seconds": round(time.monotonic() - start, 3),
            "rough_full_five_block_minutes": round(fit_seconds * masks['train'].sum() /
                len(train_indices) * config.iterations / iterations * len(BLOCK_ORDER) / 60, 2),
            "estimate_note": "Rough linear upper planning estimate; block width, categories and early stopping change cost.",
            "config": asdict(config)}


@dataclass
class PitchResultModel:
    model: object
    manifest: dict

    @classmethod
    def load(cls, directory, *, project_root=None):
        from .artifact_security import require_private_model_directory
        directory = require_private_model_directory(directory, project_root=project_root)
        manifest = json.loads((directory / 'model_manifest.json').read_text())
        path = directory / manifest['model_file']
        if path.resolve().parent != directory.resolve():
            raise ValueError('Model filename must remain inside the private artifact directory')
        if _sha256(path) != manifest['model_sha256']:
            raise ValueError('Model SHA-256 does not match manifest')
        model = _catboost().CatBoostClassifier()
        model.load_model(str(path))
        return cls(model, manifest)

    def predict_proba(self, prepared_features):
        frame = prepare_model_frame(prepared_features, self.manifest['feature_columns'],
                                    self.manifest['categorical_columns'])
        if frame.empty:
            return pd.DataFrame(index=frame.index, columns=self.manifest['classes'], dtype=float)
        p = align_class_probabilities(self.model.predict_proba(frame), self.model.classes_,
                                      self.manifest['classes'])
        return pd.DataFrame(p, index=frame.index, columns=self.manifest['classes'])


def train_pitch_result_model(events, output, *, config=None, source_metadata=None, project_root=None):
    from .artifact_security import require_private_model_directory
    config = config or ResultTrainingConfig()
    config.validate()
    output = require_private_model_directory(output, project_root=project_root)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Output must be a new or empty private directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    print('Building chronological pitch-result features', flush=True)
    bundle, classes = _feature_bundle(events, config)
    masks, splits = _splits(bundle, config)
    if set(bundle.y.loc[masks['train']]) != set(classes):
        raise ValueError('Every semantic outcome requires training support; no future-dependent pooling is allowed')
    print(f'Chronological partitions: {splits}', flush=True)
    baseline = bundle.baseline_probabilities.loc[:, classes]
    _checked_probabilities(baseline, classes=classes, n_rows=len(bundle.y))
    baseline_val, top, classwise = _evaluate(bundle.y.loc[masks['validation']],
        baseline.loc[masks['validation']], classes, config.calibration_bins)
    top.to_csv(output / 'validation_baseline_top_label_calibration.csv', index=False)
    classwise.to_csv(output / 'validation_baseline_classwise_calibration.csv', index=False)
    validation, feature_sets, models = {}, {}, {}
    cumulative = []
    _write_json(output / 'label_audit.json', bundle.audit)
    for block in BLOCK_ORDER:
        cumulative.extend(bundle.blocks[block])
        if len(cumulative) != len(set(cumulative)):
            raise ValueError('Feature blocks must be disjoint')
        feature_sets[block] = list(cumulative)
        cats = [name for name in cumulative if name in bundle.categorical_columns]
        train_x = prepare_model_frame(bundle.X.loc[masks['train']], cumulative, cats)
        val_x = prepare_model_frame(bundle.X.loc[masks['validation']], cumulative, cats)
        model = _new_classifier(classes, config)
        block_start = time.monotonic()
        print(f'Training {block}: {len(cumulative)} features, at most {config.iterations} trees', flush=True)
        model.fit(train_x, bundle.y.loc[masks['train']].astype(str), cat_features=cats,
                  eval_set=(val_x, bundle.y.loc[masks['validation']].astype(str)),
                  use_best_model=True, early_stopping_rounds=config.early_stopping_rounds,
                  verbose=False, callbacks=[_Progress(block)])
        p = align_class_probabilities(model.predict_proba(val_x), model.classes_, classes)
        metrics, top, classwise = _evaluate(bundle.y.loc[masks['validation']], p, classes,
                                           config.calibration_bins)
        metrics.update(feature_count=len(cumulative), tree_count=int(model.tree_count_),
                       best_iteration_zero_based=int(model.get_best_iteration()),
                       training_seconds=round(time.monotonic() - block_start, 3))
        validation[block] = metrics
        models[block] = model
        model.save_model(str(output / f'{block}.cbm'))
        pd.DataFrame({'feature': cumulative, 'importance': model.feature_importances_}).sort_values(
            'importance', ascending=False).to_csv(output / f'{block}_feature_importances.csv', index=False)
        top.to_csv(output / f'validation_{block}_top_label_calibration.csv', index=False)
        classwise.to_csv(output / f'validation_{block}_classwise_calibration.csv', index=False)
        _write_json(output / 'validation_results.json', {'config': asdict(config), 'splits': splits,
                    'baseline': baseline_val, 'blocks': validation})
        print(f"{block}: validation log loss={metrics['multiclass_log_loss']:.6f}, "
              f"accuracy={metrics['accuracy']:.4f}", flush=True)
        del train_x, val_x
    selected = select_result_block({name: row['multiclass_log_loss'] for name, row in validation.items()},
                                   config.simplicity_tolerance)
    columns = feature_sets[selected]
    cats = [name for name in columns if name in bundle.categorical_columns]
    shutil.copyfile(output / f'{selected}.cbm', output / 'model.cbm')
    print(f'Selected {selected} on validation; scoring frozen model on September once', flush=True)
    test_x = prepare_model_frame(bundle.X.loc[masks['test']], columns, cats)
    model = models[selected]
    p = align_class_probabilities(model.predict_proba(test_x), model.classes_, classes)
    test_metrics, top, classwise = _evaluate(bundle.y.loc[masks['test']], p, classes,
                                           config.calibration_bins)
    top.to_csv(output / 'test_model_top_label_calibration.csv', index=False)
    classwise.to_csv(output / 'test_model_classwise_calibration.csv', index=False)
    baseline_test, top, classwise = _evaluate(bundle.y.loc[masks['test']], baseline.loc[masks['test']],
                                             classes, config.calibration_bins)
    top.to_csv(output / 'test_baseline_top_label_calibration.csv', index=False)
    classwise.to_csv(output / 'test_baseline_classwise_calibration.csv', index=False)
    predictions = bundle.metadata.loc[masks['test']].reset_index(drop=True).copy()
    predictions['target_pitch_result'] = bundle.y.loc[masks['test']].to_numpy()
    for i, label in enumerate(classes):
        predictions[f'prob_{label}'] = p[:, i]
        predictions[f'baseline_prob_{label}'] = baseline.loc[masks['test'], label].to_numpy()
    predictions.to_parquet(output / 'test_predictions.parquet', index=False)
    test_x.head(64).reset_index(drop=True).to_parquet(output / 'example_features.parquet', index=False)
    pd.DataFrame(p[:64], columns=classes).to_parquet(output / 'example_probabilities.parquet', index=False)
    versions = {'python': platform.python_version(), 'numpy': np.__version__,
                'pandas': pd.__version__, 'catboost': _catboost().__version__}
    module_hashes = {name: _sha256(Path(__file__).with_name(name)) for name in
                     ['pitch_result_model.py', 'pitch_result_labels.py', 'pitch_result_features.py']}
    manifest = {
        'format_version': 1, 'model_kind': 'pitch_result', 'model_file': 'model.cbm',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'model_sha256': _sha256(output / 'model.cbm'), 'classes': classes,
        'selected_feature_block': selected, 'feature_columns': columns, 'categorical_columns': cats,
        'feature_blocks': bundle.blocks, 'feature_definitions': bundle.feature_definitions,
        'config': asdict(config), 'versions': versions, 'source': source_metadata or {},
        'source_module_sha256': module_hashes,
        'serving_input': 'Prepared pre-pitch features including the selected pitch type',
        'history_protocol': 'Prior-date aggregates plus preceding same-game events. Resumed game824912 excluded from targets/histories. Observed held-out earlier dates advance histories; classifier frozen.',
        'simulation_dependency': 'Measured previous-pitch fields require a compatible pitch-characteristics generator; no automatic imputation for simulator readiness.',
        'refit_after_selection': False,
    }
    _write_json(output / 'model_manifest.json', manifest)
    results = {
        'model_kind': 'pitch_result', 'created_at_utc': manifest['created_at_utc'],
        'classes': classes, 'config': asdict(config), 'splits': splits,
        'selected_feature_block': selected,
        'validation': {'baseline': baseline_val, 'blocks': validation},
        'test': {'model': test_metrics, 'baseline': baseline_test,
                 'log_loss_improvement': baseline_test['multiclass_log_loss'] - test_metrics['multiclass_log_loss'],
                 'accuracy_improvement': test_metrics['accuracy'] - baseline_test['accuracy']},
        'protocol': {'selection_metric': 'validation_multiclass_log_loss',
                     'simplicity_tolerance': config.simplicity_tolerance,
                     'final_test_evaluations': 1, 'refit_after_selection': False,
                     'pitch_type_training': 'Actual observed type; simulation supplies sampled type',
                     'baseline': 'Prior-date league pitch-type/count result distribution with hierarchical shrinkage',
                     'calibration': '15 equal-width bins by default; no post-hoc calibrator fitted',
                     'combined_simulator_holdout': False,
                     'combined_simulator_holdout_note': 'September was previously examined for Model1; this is Model2 final evaluation only'},
        'elapsed_seconds': round(time.monotonic() - start, 3), 'versions': versions,
        'source': source_metadata or {}, 'source_module_sha256': module_hashes,
    }
    _write_json(output / 'results.json', results)
    files = {path.name: {'bytes': path.stat().st_size, 'sha256': _sha256(path)}
             for path in sorted(output.iterdir()) if path.is_file()}
    _write_json(output / 'artifact_checksums.json', files)
    print(json.dumps({'selected_feature_block': selected, 'test': results['test']}, indent=2), flush=True)
    return results


def run_train(input, output, *, config=None, project_root=None):
    """Read immutable source table, then train into a new private directory."""
    from .artifact_security import require_private_model_directory
    config = config or ResultTrainingConfig()
    config.validate()
    require_private_model_directory(output, project_root=project_root)
    path = Path(input)
    source = {'path': str(path), 'bytes': path.stat().st_size, 'sha256': _sha256(path)}
    return train_pitch_result_model(pd.read_parquet(path), output, config=config,
                                    source_metadata=source, project_root=project_root)


def export_pitch_result_report(experiment, output, *, project_root=None):
    """Whitelist aggregate reports only; never copy binaries, rows or examples."""
    from .artifact_security import require_private_model_directory
    experiment = require_private_model_directory(experiment, project_root=project_root)
    output = Path(output)
    if output.resolve() == experiment.resolve() or output.resolve().is_relative_to(experiment.resolve()):
        raise ValueError('Aggregate export directory must differ from private experiment directory')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Report export directory must be new or empty')
    output.mkdir(parents=True, exist_ok=True)
    result = json.loads((experiment / 'results.json').read_text())
    source = result.get('source', {})
    result['source'] = {key: source[key] for key in ['bytes', 'sha256'] if key in source}
    _write_json(output / 'results.json', result)
    manifest = json.loads((experiment / 'model_manifest.json').read_text())
    safe_keys = ['format_version', 'model_kind', 'created_at_utc', 'classes',
                 'selected_feature_block', 'feature_columns', 'categorical_columns',
                 'feature_blocks', 'feature_definitions', 'config', 'versions',
                 'source_module_sha256', 'history_protocol', 'serving_input',
                 'simulation_dependency', 'refit_after_selection']
    _write_json(output / 'model_summary.json', {key: manifest[key] for key in safe_keys})
    for filename in ['label_audit.json', 'validation_results.json']:
        shutil.copyfile(experiment / filename, output / filename)
    allowed_csv = [f'{block}_feature_importances.csv' for block in BLOCK_ORDER]
    for partition in ['validation', 'test']:
        names = ['baseline', *(BLOCK_ORDER if partition == 'validation' else ['model'])]
        allowed_csv.extend(f'{partition}_{name}_{kind}_calibration.csv'
                           for name in names for kind in ['top_label', 'classwise'])
    for filename in allowed_csv:
        path = experiment / filename
        if path.is_file():
            shutil.copyfile(path, output / filename)
