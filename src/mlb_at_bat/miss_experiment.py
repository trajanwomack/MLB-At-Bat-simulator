"""Isolated, development-only tests of preceding measured swing miss distance.

No timing or signed miss alignment is inferred. Frozen production weights and
schemas are not changed. Every variant uses the same prior-whiff cohort.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd

from .artifact_security import require_private_model_directory
from .model_reports import private_artifact_path
from .pitch_features import KEY
from .pitch_model import (_catboost, _sha256, _write_json, align_class_probabilities,
                          evaluate_probabilities, prepare_model_frame)

WHIFF_DESCRIPTIONS = frozenset({'swinging_strike', 'swinging_strike_blocked'})
VARIANTS = ('existing', 'miss_distance', 'distance_interactions')
MEASURED_COLUMN = 'previous_miss_distance_inches'
SOURCE_URL = 'https://baseballsavant.mlb.com/leaderboard/bat-tracking/swing-timing-miss-distance'


def lagged_tracking(events: pd.DataFrame) -> pd.DataFrame:
    """One preceding recorded event within the same PA, including automatic events.

    The experimental cohort requires an ordinary prior whiff with measured,
    nonnegative finite distance and unchanged pitcher/batter. Bunts, foul tips,
    takes and unmeasured swings are not mislabeled as zero-distance misses.
    """
    needed = {'game_date', *KEY, 'pitcher', 'batter', 'description', 'miss_distance'}
    if needed - set(events):
        raise ValueError(f'Missing tracking columns: {sorted(needed - set(events))}')
    frame = events[list(needed)].copy()
    if frame.duplicated(KEY).any():
        raise ValueError('Duplicate pitch keys')
    frame = frame.sort_values(['game_date', *KEY], kind='stable').reset_index(drop=True)
    groups = frame.groupby(['game_pk', 'at_bat_number'], sort=False)
    distance = pd.to_numeric(frame.miss_distance, errors='coerce').groupby(
        [frame.game_pk, frame.at_bat_number], sort=False).shift()
    description = groups.description.shift().astype('string').str.strip().str.lower()
    ordinary = description.isin(WHIFF_DESCRIPTIONS)
    same = groups.pitcher.shift().eq(frame.pitcher) & groups.batter.shift().eq(frame.batter)
    finite = pd.Series(np.isfinite(distance), index=frame.index) & distance.gt(0)
    result = frame[KEY].copy()
    result[MEASURED_COLUMN] = distance.astype('float32')
    result['shared_eligible'] = ordinary & same & finite
    return result.set_index(KEY)


def add_distance_interactions(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Measured-distance interactions with already known pre-pitch features."""
    result = frame.copy()
    names = []
    for name in ('previous_release_speed', 'previous_plate_x', 'previous_plate_z', 'balls', 'strikes'):
        if name not in result:
            raise ValueError(f'Existing frozen features lack required interaction input: {name}')
        column = f'miss_distance_x_{name}'
        result[column] = (result[MEASURED_COLUMN] * pd.to_numeric(result[name], errors='raise')).astype('float32')
        names.append(column)
    # Fixed inch boundaries, not held-out-derived quantiles or timing labels.
    bins = pd.cut(result[MEASURED_COLUMN], [-np.inf, .5, 1, 2, 3, 6, 12, np.inf], labels=False)
    name = 'previous_pitch_type_x_miss_distance_bin'
    result[name] = result.previous_pitch_type.astype(str) + ':' + bins.astype(str)
    names.append(name)
    return result, names, [name]


def shared_cohort(bundle, tracking: pd.DataFrame, frozen_manifest: dict) -> dict:
    keys = pd.MultiIndex.from_frame(bundle.metadata[KEY])
    aligned = tracking.reindex(keys).reset_index(drop=True)
    dates = pd.to_datetime(bundle.metadata.game_date).dt.normalize()
    chosen = aligned.shared_eligible.fillna(False) & dates.lt('2026-09-01')
    columns = frozen_manifest['feature_columns']
    X = bundle.X.loc[chosen, columns].reset_index(drop=True).copy()
    X[MEASURED_COLUMN] = aligned.loc[chosen, MEASURED_COLUMN].to_numpy()
    X, interactions, interaction_cats = add_distance_interactions(X)
    y = bundle.y.loc[chosen].astype(str).reset_index(drop=True)
    metadata = bundle.metadata.loc[chosen, ['game_date', *KEY]].reset_index(drop=True)
    train = metadata.game_date.lt(pd.Timestamp('2026-08-01'))
    counts = y.loc[train].value_counts()
    classes = frozen_manifest['classes']
    missing = set(classes) - set(counts.index)
    if missing:
        raise ValueError(f'Experimental training cohort lacks fixed target classes: {sorted(missing)}; no silent pooling/drop allowed')
    if not train.any() or train.all():
        raise ValueError('Training and August development rows required')
    return {'X': X, 'y': y, 'metadata': metadata, 'classes': classes,
            'categorical': list(frozen_manifest['categorical_columns']) + interaction_cats,
            'variants': {'existing': list(columns), 'miss_distance': [*columns, MEASURED_COLUMN],
                         'distance_interactions': [*columns, MEASURED_COLUMN, *interactions]},
            'train_class_support': {label: int(counts[label]) for label in classes}}


def paired_game_bootstrap(y, base, candidate, classes, game_ids, *, resamples=500, seed=42):
    """Positive differences favor candidate. Cluster-resample whole games."""
    lookup = {label: index for index, label in enumerate(classes)}
    target = np.array([lookup[str(label)] for label in y])
    rows = np.arange(len(target))
    difference = (-np.log(np.clip(base[rows, target], 1e-15, 1))
                  + np.log(np.clip(candidate[rows, target], 1e-15, 1)))
    groups = pd.DataFrame({'game': np.asarray(game_ids), 'difference': difference}).groupby('game').agg(
        total=('difference', 'sum'), count=('difference', 'size'))
    if groups.empty or resamples < 1:
        raise ValueError('Nonempty paired games and positive resample count required')
    rng = np.random.default_rng(seed)
    values = []
    total, count = groups.total.to_numpy(), groups['count'].to_numpy()
    for _ in range(resamples):
        sampled = rng.integers(0, len(groups), size=len(groups))
        values.append(float(total[sampled].sum() / count[sampled].sum()))
    return {'mean_log_loss_improvement': float(difference.mean()),
            'game_cluster_bootstrap_95_interval': np.quantile(values, [.025, .975]).tolist(),
            'games': len(groups), 'resamples': resamples,
            'interpretation': 'Descriptive August development uncertainty; not causal proof or a fresh final test. Multiple variants examined.'}


def _classifier(classes, *, iterations=100, threads=2):
    return _catboost().CatBoostClassifier(
        loss_function='MultiClass', class_names=list(classes), iterations=iterations,
        depth=4, border_count=32, one_hot_max_size=32, learning_rate=.1,
        l2_leaf_reg=8., random_seed=42, thread_count=threads, task_type='CPU',
        boosting_type='Plain', bootstrap_type='Bernoulli', subsample=.8,
        max_ctr_complexity=1, counter_calc_method='SkipTest', allow_writing_files=False)


def benchmark_cohort(cohort, *, iterations=100, threads=2) -> dict:
    """Small resource-only fit; training-supported sample and August eval only."""
    train = cohort['metadata'].game_date.lt(pd.Timestamp('2026-08-01'))
    targets = cohort['y'].loc[train]
    first = targets.groupby(targets, sort=True).head(1).index
    remaining = targets.drop(index=first)
    indices = first.append(remaining.sample(n=min(5000 - len(first), len(remaining)), random_state=42).index)
    val_indices = cohort['metadata'].loc[~train].head(1000).index
    columns = cohort['variants']['distance_interactions']
    cats = [name for name in columns if name in cohort['categorical']]
    x = prepare_model_frame(cohort['X'].loc[indices], columns, cats)
    val_x = prepare_model_frame(cohort['X'].loc[val_indices], columns, cats)
    model = _classifier(cohort['classes'], iterations=20, threads=threads)
    start = time.monotonic()
    model.fit(x, cohort['y'].loc[indices], cat_features=cats,
              eval_set=(val_x, cohort['y'].loc[val_indices]), verbose=False)
    elapsed = time.monotonic() - start
    estimate = elapsed * int(train.sum()) / len(indices) * iterations / 20 * 6 / 60
    return {'train_rows': len(indices), 'august_rows': len(val_indices), 'iterations': 20,
            'fit_seconds': round(elapsed, 3), 'rough_six_fit_minutes': round(estimate, 2),
            'note': 'Resource estimate only; fixed settings unchanged. No September evaluation.'}


def fit_variants(cohort, directory: Path, *, iterations=100, threads=2) -> dict:
    X, y, metadata, classes = (cohort[name] for name in ['X', 'y', 'metadata', 'classes'])
    train = metadata.game_date.lt(pd.Timestamp('2026-08-01'))
    validation = ~train
    if pd.to_datetime(metadata.game_date).ge('2026-09-01').any():
        raise ValueError('September is excluded from development experiments')
    base = None
    results = {}
    for variant in VARIANTS:
        columns = cohort['variants'][variant]
        cats = [name for name in columns if name in cohort['categorical']]
        train_x = prepare_model_frame(X.loc[train], columns, cats)
        validation_x = prepare_model_frame(X.loc[validation], columns, cats)
        model = _classifier(classes, iterations=iterations, threads=threads)
        start = time.monotonic()
        print(f'Experimental {directory.name}/{variant}: {len(train_x):,} train / {len(validation_x):,} August rows', flush=True)
        model.fit(train_x, y.loc[train], cat_features=cats,
                  eval_set=(validation_x, y.loc[validation]), verbose=False,
                  early_stopping_rounds=20, use_best_model=True)
        p = align_class_probabilities(model.predict_proba(validation_x), model.classes_, classes)
        metrics, top, classwise = evaluate_probabilities(y.loc[validation], p, classes, bins=15)
        metrics.update({'feature_count': len(columns), 'trees': int(model.tree_count_),
                        'fit_and_evaluation_seconds': round(time.monotonic() - start, 3)})
        if base is None:
            base = p
        metrics['paired_vs_existing'] = paired_game_bootstrap(
            y.loc[validation], base, p, classes, metadata.loc[validation, 'game_pk'])
        pd.DataFrame(p, columns=classes).to_parquet(directory / f'{variant}_august_probabilities.parquet', index=False)
        top.to_csv(directory / f'{variant}_top_calibration.csv', index=False)
        classwise.to_csv(directory / f'{variant}_class_calibration.csv', index=False)
        model.save_model(str(directory / f'{variant}.cbm'))
        results[variant] = metrics
        print(f'{variant}: August log loss={metrics["multiclass_log_loss"]:.6f}', flush=True)
    return {'training_rows': int(train.sum()), 'august_rows': int(validation.sum()),
            'classes': classes, 'training_class_support': cohort['train_class_support'],
            'target_pooling': 'None: fixed production taxonomy; every class has experimental training support.',
            'variants': results}


def run_miss_experiment(input_path, output, *, report_output=None, iterations=100,
                        threads=2, project_root=None):
    if isinstance(iterations, bool) or not isinstance(iterations, int) or not 1 <= iterations <= 200:
        raise ValueError('iterations must be an integer in 1..200')
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 4:
        raise ValueError('threads must be an integer in 1..4')
    output = require_private_model_directory(output, project_root=project_root)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose a new private experiment directory')
    output.mkdir(parents=True, exist_ok=True)
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[2]
    manifests = {
        'pitch_selection': root / 'data/models/pitch_selection_catboost/model_manifest.json',
        'pitch_result': root / 'data/models/pitch_result_catboost_2026_v1/model_manifest.json',
    }
    input_path = Path(input_path)
    started = time.monotonic()
    events = pd.read_parquet(input_path, filters=[('game_date', '<', pd.Timestamp('2026-09-01'))])
    events = events.loc[~events.game_pk.eq(824912)].copy()
    tracking = lagged_tracking(events)
    result = {'experiment_version': 'previous-miss-distance-v1',
              'source_sha256': _sha256(input_path), 'source_field': 'miss_distance', 'units': 'inches',
              'definition_source': SOURCE_URL,
              'cohort': 'Target follows an ordinary measured whiff in the same PA with unchanged pitcher/batter; finite positive miss distance. All variants share exactly these rows.',
              'chronology': 'March–July fit; August development evaluation only; September excluded before feature construction. Game824912 excluded from all histories/targets.',
              'hypotheses': {'A_timing_changes_repeated_pitch': 'Not testable: pitch-level swing timing unavailable.',
                             'B_measured_miss_distance': 'Tested as lagged unsigned distance; no measured signed alignment available.',
                             'C_timing_incremental_value': 'Not testable: pitch-level swing timing unavailable.'},
              'alignment_ablation': 'Not run: attack/intercept geometry is not measured signed bat-ball miss alignment.',
              'settings': {'max_iterations': iterations, 'depth': 4, 'border_count': 32,
                           'one_hot_max_size': 32, 'seed': 42, 'threads': threads}, 'models': {}}
    for name, path in manifests.items():
        manifest = json.loads(private_artifact_path(path, project_root=root).read_text())
        if name == 'pitch_selection':
            from .pitch_features import build_pitch_features
            bundle = build_pitch_features(events, pitch_classes=manifest['classes'],
                pitch_type_mapping=manifest['taxonomy']['mapping'],
                smoothing=manifest['config']['smoothing'], recent_window=manifest['config']['recent_window'])
        else:
            from .pitch_result_features import build_pitch_result_features
            bundle = build_pitch_result_features(events, classes=manifest['classes'],
                smoothing=manifest['config']['smoothing'], recent_window=manifest['config']['recent_window'])
        cohort = shared_cohort(bundle, tracking, manifest)
        del bundle
        gc.collect()
        directory = output / name
        directory.mkdir()
        cohort['X'].to_parquet(directory / 'features.parquet', index=False)
        pd.concat([cohort['metadata'], cohort['y'].rename('target')], axis=1).to_parquet(directory / 'targets.parquet', index=False)
        if name == 'pitch_selection':
            result['resource_benchmark'] = benchmark_cohort(cohort, iterations=iterations, threads=threads)
            print(json.dumps(result['resource_benchmark']), flush=True)
            if result['resource_benchmark']['rough_six_fit_minutes'] > 30:
                raise ValueError('Resource estimate exceeds the bounded 30-minute experiment budget; caches preserved privately for review.')
        result['models'][name] = fit_variants(cohort, directory, iterations=iterations, threads=threads)
        del cohort
        gc.collect()
    result['elapsed_seconds'] = round(time.monotonic() - started, 3)
    result['versions'] = {'python': platform.python_version(), 'numpy': np.__version__,
                          'pandas': pd.__version__, 'catboost': _catboost().__version__}
    result['source_module_sha256'] = _sha256(Path(__file__))
    result['limitations'] = ['August is development data, not an untouched final test.',
        'No early/late timing or signed miss alignment was measured; no timing-severity proxy is inferred.',
        'Previous-whiff tracked cohort does not represent all pitches.',
        'Experimental variants are not production replacements or integrated into simulation.',
        'A coherent miss-distance generator would be required before using these features in simulated histories.']
    _write_json(output / 'results.json', result)
    if report_output:
        report = Path(report_output)
        if report.exists():
            raise ValueError('Preserve existing experimental reports; choose a new report path')
        report.parent.mkdir(parents=True, exist_ok=True)
        _write_json(report, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report-output', type=Path)
    parser.add_argument('--iterations', type=int, default=100)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    summary = run_miss_experiment(args.input, args.output, report_output=args.report_output,
                                   iterations=args.iterations, threads=args.threads)
    print(json.dumps({'experiment_version': summary['experiment_version'], 'elapsed_seconds': summary['elapsed_seconds']}, indent=2))
