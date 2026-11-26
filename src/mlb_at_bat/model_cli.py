"""Model workflows registered on the existing mlb-data command line."""
from __future__ import annotations

import json
from pathlib import Path
import time

import pandas as pd

from .model_reports import (PROJECT_ROOT, inspect_private_models, load_model_report,
                            private_artifact_path)


def register_model_commands(commands):
    expanded = commands.add_parser('validate-expanded', help='Sprint 2.2 frozen-model validation with private resumable checkpoints')
    expanded.add_argument('--input', type=Path, required=True)
    expanded.add_argument('--pa-input', type=Path, required=True)
    expanded.add_argument('--output', type=Path, required=True)
    expanded.add_argument('--contexts', type=int, default=3000)
    expanded.add_argument('--replicates', type=int, default=10)
    expanded.add_argument('--seed', type=int, default=20261126)
    expanded.add_argument('--workers', type=int, default=3)
    expanded.add_argument('--batch-size', type=int, default=50)
    expanded.add_argument('--max-events', type=int, default=100)
    expanded.add_argument('--limit', type=int)
    expanded.add_argument('--resume', action='store_true')
    expanded.set_defaults(model_handler=_validate_expanded)
    export = commands.add_parser('export-validation', help='Export completed Sprint 2.2 safe aggregates and figures')
    export.add_argument('--run', type=Path, required=True)
    export.add_argument('--output', type=Path, required=True)
    export.set_defaults(model_handler=_export_validation)
    validate = commands.add_parser('validate-pa-simulation', help='Reused historical diagnostics with private full traces')
    validate.add_argument('--input', type=Path, required=True)
    validate.add_argument('--pa-input', type=Path, required=True)
    validate.add_argument('--output', type=Path, required=True)
    validate.add_argument('--contexts', type=int, default=150)
    validate.add_argument('--replicates', type=int, default=20)
    validate.add_argument('--seed', type=int, default=20261121)
    validate.add_argument('--max-events', type=int, default=100)
    validate.add_argument('--report-output', type=Path)
    validate.set_defaults(model_handler=_validate_simulation)
    tracking = commands.add_parser('audit-swing-tracking', help='Audit measured timing/miss fields and aggregate profile limitations')
    tracking.add_argument('--input', type=Path, required=True)
    tracking.add_argument('--profiles', type=Path, nargs='*', default=[])
    tracking.add_argument('--output', type=Path, required=True, help='New safe aggregate JSON audit')
    tracking.set_defaults(model_handler=_audit_swing_tracking)
    simulate = commands.add_parser('simulate-pa', help='Run private trained-model repeated-pitch PAs')
    simulate.add_argument('--input', type=Path, required=True, help='Complete observed pitch_events.parquet')
    simulate.add_argument('--game-pk', type=int, required=True)
    simulate.add_argument('--at-bat-number', type=int, required=True)
    simulate.add_argument('--pitch-number', type=int, default=1)
    simulate.add_argument('--n', type=int, default=100)
    simulate.add_argument('--seed', type=int, default=42)
    simulate.add_argument('--max-events', type=int, default=100)
    simulate.add_argument('--min-support', type=int, default=20)
    simulate.add_argument('--selection-model', type=Path, default=Path('data/models/pitch_selection_catboost'))
    simulate.add_argument('--result-model', type=Path, default=Path('data/models/pitch_result_catboost_2026_v1'))
    simulate.add_argument('--output', type=Path, required=True, help='New private run directory under data/models/')
    simulate.set_defaults(model_handler=_simulate_pa)
    simulation_report = commands.add_parser('simulation-report', help='Read aggregate simulation summary without weights')
    simulation_report.add_argument('--report', type=Path, required=True)
    simulation_report.set_defaults(model_handler=_simulation_report)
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


def _validate_simulation(args):
    from .simulation_validation import run_simulation_validation
    if args.report_output and args.report_output.exists():
        raise ValueError('Preserve existing aggregate validation reports; choose a new path.')
    summary = run_simulation_validation(args.input, args.pa_input, args.output,
        n_contexts=args.contexts, replicates=args.replicates, seed=args.seed, max_events=args.max_events)
    if args.report_output:
        args.report_output.parent.mkdir(parents=True, exist_ok=True)
        args.report_output.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)+'\n')
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _simulate_pa(args):
    from .simulation_runner import TrainedSimulationWorkspace, save_simulation_batch
    from .artifact_security import require_private_model_directory
    output = require_private_model_directory(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Simulation output must be new or empty; preserve existing runs.')
    if args.n < 1 or args.max_events < 1 or args.min_support < 1:
        raise ValueError('n, max-events and min-support must be positive')
    print('Loading private trained models and complete observed history; no weights are downloaded.', flush=True)
    workspace = TrainedSimulationWorkspace.from_paths(args.input,
        selection_directory=args.selection_model, result_directory=args.result_model,
        min_support=args.min_support)
    print(f'Running {args.n} independent seeded PA replicates...', flush=True)
    batch = workspace.simulate((args.game_pk, args.at_bat_number, args.pitch_number),
                              n=args.n, seed=args.seed, max_events=args.max_events)
    save_simulation_batch(batch, output)
    print(json.dumps(batch.summary, indent=2, sort_keys=True))
    print(f'Full pitch traces remain private in {output}', flush=True)
    return 0


def _audit_swing_tracking(args):
    from .timing_audit import write_swing_tracking_audit
    result = write_swing_tracking_audit(args.input, args.output, profile_paths=args.profiles)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _simulation_report(args):
    from .simulation_runner import load_simulation_summary
    print(json.dumps(load_simulation_summary(args.report), indent=2, sort_keys=True))
    return 0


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


def _validate_expanded(args):
    from .expanded_validation import run_expanded_validation
    result = run_expanded_validation(args.input, args.pa_input, args.output,
        n_contexts=args.contexts, replicates=args.replicates, seed=args.seed,
        workers=args.workers, batch_size=args.batch_size, max_events=args.max_events,
        limit=args.limit, resume=args.resume)
    print(json.dumps({key: result[key] for key in ['complete', 'completed_contexts', 'target', 'selected_population', 'runtime'] if key in result}, indent=2))
    return 0


def _export_validation(args):
    from .validation_reporting import export_validation, render_figures
    summary = export_validation(args.run, args.output)
    render_figures(summary, args.output)
    print(f'Aggregate validation exported to {args.output}; weights and detailed traces stay private.')
    return 0
