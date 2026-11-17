"""Read aggregate model reports without importing model libraries or weights."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS = ('n_rows', 'multiclass_log_loss', 'accuracy', 'multiclass_brier',
           'top_label_ece', 'macro_classwise_ece')
FORBIDDEN_KEYS = {'predictions', 'test_predictions', 'feature_rows', 'examples',
                  'raw_rows', 'per_row_predictions', 'records'}
SAFE_TOP_KEYS = {'created_at_utc', 'protocol', 'config', 'taxonomy', 'splits',
                 'validation', 'selected_feature_block', 'test', 'elapsed_seconds',
                 'versions', 'source', 'source_module_sha256', 'model_kind', 'classes'}


def private_artifact_path(path: str | Path, *, project_root: Path | None = None) -> Path:
    """Require private artifacts under the repository's ignored data/models/ tree.

    Resolving symlinks before containment checking prevents apparent private
    paths from referring to files in public or external directories.
    """
    root = (project_root or PROJECT_ROOT).resolve()
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    try:
        candidate.relative_to((root / 'data/models').resolve())
    except ValueError as exc:
        raise ValueError('Private model artifacts and predictions must be inside data/models/.') from exc
    # A symlink at data/models itself must not redefine the secure boundary.
    if not candidate.is_relative_to(root / 'data/models'):
        raise ValueError('Private artifact path escapes data/models/ through a symlink.')
    return candidate


def _reject_records(value):
    if isinstance(value, dict):
        if FORBIDDEN_KEYS.intersection(value):
            raise ValueError('Report contains per-row data; use an aggregate evaluation export.')
        for child in value.values():
            _reject_records(child)
    elif isinstance(value, list):
        for child in value:
            _reject_records(child)


@dataclass
class ModelReport:
    directory: Path
    results: dict
    metrics: pd.DataFrame
    splits: pd.DataFrame
    blocks: pd.DataFrame
    importance: pd.DataFrame
    top_calibration: pd.DataFrame
    class_calibration: pd.DataFrame
    outcome_counts: pd.DataFrame


def _aggregate_csv(folder: Path, name: str, columns: set[str]) -> pd.DataFrame:
    path = folder / name
    if not path.exists():
        return pd.DataFrame(columns=sorted(columns))
    if not path.resolve().is_relative_to(folder.resolve()):
        raise ValueError('Aggregate report asset escapes its report directory.')
    frame = pd.read_csv(path)
    if set(frame.columns) != columns:
        raise ValueError(f'Unexpected aggregate columns in {name}; raw examples are not reports.')
    return frame


def load_model_report(path: str | Path) -> ModelReport:
    """Load only whitelisted aggregate files, never manifests, binaries or examples."""
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    source = folder / 'results.json'
    if path.is_file() and path.name != 'results.json':
        raise ValueError('Select a report directory or its aggregate results.json.')
    try:
        results = json.loads(source.read_text())
    except FileNotFoundError as exc:
        raise ValueError(f'No aggregate results.json in {folder}; train/export the model report first.') from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f'Invalid JSON report: {source}') from exc
    if not isinstance(results, dict) or set(results) - SAFE_TOP_KEYS:
        raise ValueError('Unrecognized report fields; export a safe aggregate model report.')
    _reject_records(results)
    try:
        selected = results['selected_feature_block']
        if not isinstance(selected, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', selected):
            raise ValueError('Invalid selected feature block name.')
        test = results['test']
        metrics = pd.DataFrame({name: {metric: test[name][metric] for metric in METRICS}
                                for name in ['baseline', 'model']})
        splits = pd.DataFrame.from_dict(results['splits'], orient='index')
        blocks = pd.DataFrame.from_dict(results['validation']['blocks'], orient='index')
        counts = test['model']['class_counts']
        if not isinstance(counts, dict) or any(not isinstance(v, int) or v < 0 for v in counts.values()):
            raise ValueError('Class support must be nonnegative integer aggregate counts.')
    except (KeyError, TypeError) as exc:
        raise ValueError('Incomplete aggregate report: metrics, splits, blocks and class counts are required.') from exc
    if metrics.map(lambda x: not isinstance(x, (int, float))).to_numpy().any():
        raise ValueError('Evaluation metrics must be numeric aggregates.')
    reliability_columns = {'class', 'bin', 'lower', 'upper', 'count', 'mean_probability',
                           'observed_frequency', 'absolute_gap'}
    importance = _aggregate_csv(folder, f'{selected}_feature_importances.csv', {'feature', 'importance'})
    top = _aggregate_csv(folder, 'test_model_top_label_calibration.csv', reliability_columns)
    classes = _aggregate_csv(folder, 'test_model_classwise_calibration.csv', reliability_columns)
    outcome_counts = pd.DataFrame({'outcome': list(counts), 'count': list(counts.values())})
    return ModelReport(folder, results, metrics, splits, blocks, importance, top, classes, outcome_counts)


def discover_reports(root: str | Path) -> dict[str, Path]:
    root = Path(root)
    return {p.parent.name: p.parent for p in sorted(root.glob('*/results.json'))
            if p.is_file() and p.parent.resolve().is_relative_to(root.resolve())}


def inspect_private_models(path: str | Path = 'data/models', *, project_root: Path | None = None) -> list[dict]:
    root = private_artifact_path(path, project_root=project_root)
    records = []
    for directory in sorted(root.iterdir()) if root.exists() else []:
        if directory.is_symlink() or not directory.is_dir():
            continue
        manifest = directory / 'model_manifest.json'
        if not manifest.is_file() or manifest.is_symlink():
            continue
        try:
            data = json.loads(manifest.read_text())
            records.append({'name': directory.name,
                            'selected_feature_block': data.get('selected_feature_block'),
                            'classes': len(data.get('classes', [])),
                            'weights_available': ((directory / 'model.cbm').is_file()
                                and not (directory / 'model.cbm').is_symlink())})
        except (OSError, json.JSONDecodeError):
            records.append({'name': directory.name, 'status': 'invalid manifest'})
    return records
