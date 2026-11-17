"""Model workflows registered on the existing mlb-data command line."""
from __future__ import annotations

import json
from pathlib import Path
import time

import pandas as pd

from .model_reports import (PROJECT_ROOT, inspect_private_models, load_model_report,
                            private_artifact_path)


def register_model_commands(commands):
    audit = commands.add_parser('audit-pitch-results', help='Audit outcome labels; never alter input tables')
    audit.add_argument('--input', type=Path, required=True)
    audit.add_argument('--output', type=Path, help='New aggregate audit JSON file')
    audit.set_defaults(model_handler=_audit)
    train = commands.add_parser('train-pitch-result', help='Fit chronological CatBoost result feature blocks')
    train.add_argument('--input', type=Path, required=True)
    train.add_argument('--output', type=Path, required=True, help='New directory under data/models/')
    train.add_argument('--iterations', type=int, default=200)
    train.add_argument('--threads', type=int, default=4)
    train.add_argument('--train-end', default='2026-08-01')
    train.add_argument('--validation-end', default='2026-09-01')
    train.add_argument('--report-output', type=Path, help='Optional safe aggregate report export directory')
    train.add_argument('--benchmark', action='store_true', help='Benchmark train/validation samples without final-test scoring')
    train.set_defaults(model_handler=_train)
    selection = commands.add_parser('train-pitch-selection', help='Explicit Sprint 1 training wrapper; existing models preserved')
    selection.add_argument('--input', type=Path, required=True)
    selection.add_argument('--output', type=Path, required=True)
    selection.add_argument('--iterations', type=int, default=400)
    selection.add_argument('--threads', type=int, default=4)
    selection.set_defaults(model_handler=_train_selection)
    report = commands.add_parser('model-report', help='Display aggregate model metrics without loading weights')
    report.add_argument('--report', type=Path, required=True)
    report.set_defaults(model_handler=_report)
    inventory = commands.add_parser('models', help='Inspect private model availability without loading weights')
    inventory.add_argument('--models-root', type=Path, default=Path('data/models'))
    inventory.set_defaults(model_handler=_models)
    smoke = commands.add_parser('model-smoke', help='Exercise seeded two-model mocks; no weights required')
    smoke.add_argument('--seed', type=int, default=42)
    smoke.set_defaults(model_handler=_smoke)
    predict = commands.add_parser('predict-example', help='Predict explicit prepared historical feature rows in private storage')
    predict.add_argument('--model-kind', choices=['selection', 'result'], required=True)
    predict.add_argument('--model-dir', type=Path, required=True)
    predict.add_argument('--features', type=Path, required=True, help='Private prepared feature Parquet, not raw game logs')
    predict.add_argument('--output', type=Path, help='Optional private probability CSV under data/models/')
    predict.set_defaults(model_handler=_predict)


def _audit(args):
    from .pitch_result_labels import audit_pitch_result_labels
    if args.output and args.output.resolve() == args.input.resolve():
        raise ValueError('Audit output cannot overwrite the input table.')
    if args.output and args.output.exists():
        raise ValueError('Choose a new audit output; existing reports are preserved.')
    started = time.monotonic()
    print('Reading pitch events and auditing descriptions...', flush=True)
    result = audit_pitch_result_labels(pd.read_parquet(args.input))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f'Audit completed in {time.monotonic() - started:.2f}s; source unchanged.', flush=True)
    return 0


def _train(args):
    from .pitch_result_model import (ResultTrainingConfig, benchmark_pitch_result,
                                     export_pitch_result_report, run_train)
    from .artifact_security import require_private_model_directory
    output = require_private_model_directory(args.output)
    config = ResultTrainingConfig(iterations=args.iterations, threads=args.threads,
                                  train_end=args.train_end, validation_end=args.validation_end)
    config.validate()
    if args.benchmark:
        print('Benchmarking training/validation samples; no final test evaluation.', flush=True)
        result = benchmark_pitch_result(pd.read_parquet(args.input), config=config)
        print(json.dumps(result, indent=2))
        return 0
    print(f'Training pitch-result model in private storage: {output}', flush=True)
    result = run_train(args.input, output, config=config)
    if args.report_output:
        export_pitch_result_report(output, args.report_output)
    print(json.dumps({'selected_feature_block': result['selected_feature_block'],
                      'test': result['test']}, indent=2))
    return 0


def _train_selection(args):
    from .pitch_model import main
    from .artifact_security import require_private_model_directory
    output = require_private_model_directory(args.output)
    return main(['train', '--input', str(args.input), '--output', str(output),
                 '--iterations', str(args.iterations), '--threads', str(args.threads)])


def _report(args):
    report = load_model_report(args.report)
    print('Frozen selected block:', report.results['selected_feature_block'])
    print(report.metrics.to_string())
    print('\nChronological samples:')
    print(report.splits.to_string())
    print('Calibration: ECE is a probability gap; lower is better. Inspect bin counts, especially for rare outcomes.')
    return 0


def _models(args):
    print(json.dumps(inspect_private_models(args.models_root), indent=2))
    return 0


def _smoke(args):
    from .simulator import run_mock_smoke
    print(json.dumps(run_mock_smoke(seed=args.seed), indent=2))
    return 0


def predict_private_examples(model_kind, model_dir, features, output=None):
    """Explicit private historical prediction, shared by CLI and dashboard."""
    directory = private_artifact_path(model_dir)
    features_path = private_artifact_path(features)
    destination = private_artifact_path(output) if output else None
    if not directory.is_dir() or not (directory / 'model.cbm').is_file():
        raise ValueError('Private trained weights are unavailable. Use report-only mode; no download is attempted.')
    manifest_path = directory / 'model_manifest.json'
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError('A local private model manifest is required.')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('model_file') != 'model.cbm':
        raise ValueError('Model manifest must reference model.cbm inside its private directory.')
    weights = directory / manifest['model_file']
    if weights.is_symlink() or not weights.resolve().is_relative_to(directory):
        raise ValueError('Model weights must remain inside their private model directory.')
    if not features_path.is_file():
        raise ValueError('Prepared private feature history is unavailable. Raw logs cannot replace prepared feature rows.')
    if features_path.suffix.lower() != '.parquet':
        raise ValueError('Prepared feature examples must be Parquet files.')
    if destination and destination.exists():
        raise ValueError('Prediction output already exists; preserve it or choose another private path.')
    if model_kind == 'selection':
        from .pitch_model import PitchSelectionModel as Model
    elif model_kind == 'result':
        from .pitch_result_model import PitchResultModel as Model
    else:
        raise ValueError('Choose selection or result model kind.')
    probabilities = Model.load(directory).predict_proba(pd.read_parquet(features_path))
    if destination:
        destination.parent.mkdir(parents=True, exist_ok=True)
        probabilities.to_csv(destination, index=False)
    return probabilities


def _predict(args):
    probabilities = predict_private_examples(args.model_kind, args.model_dir, args.features, args.output)
    print(f'Actual model predictions for {len(probabilities):,} prepared historical rows:')
    print(probabilities.head(10).to_string(index=False))
    return 0
