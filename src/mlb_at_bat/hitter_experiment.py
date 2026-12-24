"""Opt-in 2026 single-block experiments. No replacement or automatic promotion."""
from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import pandas as pd

from .artifact_security import PROJECT_ROOT, require_private_model_directory
from .expanded_validation import digest, write_json
from .hitter_evaluation import compare, review_period, statistical_comparator
from .hitter_profiles import ARMS, SCREEN_ARMS, VERSION, HitterProfiles, contract, schema
from .pitch_features import build_pitch_features
from .pitch_model import (TrainingConfig, _catboost, _selection_classifier,
                          evaluate_probabilities, prepare_model_frame)
from .pitch_result_features import RESULT_SOURCE_COLUMNS, build_pitch_result_features
from .pitch_result_model import ResultTrainingConfig, _new_classifier
from .simulation_runner import DEFAULT_RESULT, DEFAULT_SELECTION
from .simulator import PreparedModelAdapter

LOGS = PROJECT_ROOT / 'data/processed/game_logs_2026'
EVENTS = LOGS / 'pitch_events.parquet'
SOURCE_COLUMNS = [*RESULT_SOURCE_COLUMNS, 'pa_outcome_eligible', 'is_terminal_pa_event']
PERIODS = ('august_reused_development', 'september_repeated_diagnostic')


def new_run(output):
    path = require_private_model_directory(output)
    if path.parent != PROJECT_ROOT / 'data/models':
        raise ValueError('Choose a new direct child of data/models')
    path.mkdir(exist_ok=False)
    return path


def frozen_models():
    models = dict(selection=PreparedModelAdapter.from_pitch_selection(DEFAULT_SELECTION),
                  result=PreparedModelAdapter.from_pitch_result(DEFAULT_RESULT))
    fingerprint = digest(EVENTS)
    for adapter in models.values():
        manifest = adapter.model.manifest
        if manifest['source']['sha256'] != fingerprint:
            raise ValueError('Source differs from frozen baseline')
        cfg = manifest['config']
        if (cfg['train_end'], cfg['validation_end']) != ('2026-08-01', '2026-09-01'):
            raise ValueError('Frozen date boundaries differ')
    return models


def partitions(dates):
    dates = pd.to_datetime(dates)
    if not dates.between('2026-03-01', '2026-09-30').all():
        raise ValueError('Only March–September 2026 is admitted')
    parts = dict(train=dates.lt('2026-08-01'), **{PERIODS[0]: dates.dt.month.eq(8),
                                                PERIODS[1]: dates.dt.month.eq(9)})
    if not all(mask.any() for mask in parts.values()):
        raise ValueError('Missing chronological partition')
    return parts


def build_bundle(events, kind, base, history='off'):
    partitions(events.game_date)
    common = dict(smoothing=base['config']['smoothing'], recent_window=base['config']['recent_window'])
    if kind == 'selection':
        from .prior_season import selection_seed
        bundle = build_pitch_features(events, pitch_classes=base['classes'],
            pitch_type_mapping=base['taxonomy']['mapping'], include_batter=False, pitcher_seed=selection_seed(base) if history in ("pitcher","both") else None, **common)
    else:
        bundle = build_pitch_result_features(events, classes=base['classes'], **common)
    parts = partitions(bundle.metadata.game_date)
    if set(bundle.y[parts['train']]) != set(base['classes']):
        raise ValueError('Every frozen class must have training support')
    return bundle, parts


def augment(events, bundle, spec):
    if spec['arm'] == 'identity':
        if spec['kind'] == 'result':
            return bundle.X.drop(columns='batter_id')
        return bundle.X.assign(batter_id=bundle.metadata.batter.astype('string').astype(str))
    profiles = HitterProfiles(events, spec)
    query = bundle.metadata.assign(p_throws=bundle.X.pitcher_hand)
    # Bound peak memory for the full selection vector.
    chunks = [profiles.transform(query.iloc[i:i+25000]) for i in range(0, len(query), 25000)]
    extra = pd.concat(chunks)
    if not extra.index.equals(bundle.X.index):
        raise ValueError('Misaligned hitter rows')
    result = pd.concat([bundle.X, extra], axis=1)
    if 'identity' in spec.get('groups', []):
        result['batter_id'] = bundle.metadata.batter.astype('string').astype(str)
    return result


def fit_candidate(frame, y, parts, base, spec, directory, threads, *, project_root=None, timings=None,
                  checkpoint=False, resume_from=None):
    directory = require_private_model_directory(directory, project_root=project_root)
    root = Path(project_root or PROJECT_ROOT).resolve()
    if directory.is_relative_to(root / DEFAULT_RESULT):
        raise ValueError('Preserve the frozen result model directory')
    if directory.exists():
        raise ValueError('Choose a new experiment path')
    selection = spec['kind'] == 'selection'
    cfg_class, factory = ((TrainingConfig, _selection_classifier) if selection else
                          (ResultTrainingConfig, _new_classifier))
    config = cfg_class(**dict(base['config'], threads=threads))
    config.validate()
    columns, cats = schema(base, spec)
    model = factory(base['classes'], config)

    if checkpoint:
        work = directory.parent / 'checkpoints'
        work.mkdir(mode=0o700)
        signature = dict(contract=spec, config=vars(config), baseline=base['model_sha256'],
                         source=base['source'], columns=columns, catboost=_catboost().__version__)
        write_json(work / 'signature.json', signature)
        if resume_from is not None:
            previous = require_private_model_directory(resume_from, project_root=root)
            saved = previous / 'checkpoints'
            snapshot = saved / 'training.cbsnapshot'
            if (previous.parent != root / 'data/models' or saved.is_symlink()
                    or snapshot.is_symlink() or (saved / 'signature.json').is_symlink()
                    or not snapshot.is_file() or not snapshot.stat().st_size
                    or (previous / 'profile').exists()
                    or (saved / 'signature.json').read_bytes() != (work / 'signature.json').read_bytes()):
                raise ValueError('Expected an interrupted private run with a matching snapshot')
            shutil.copyfile(snapshot, work / snapshot.name)
        model.set_params(allow_writing_files=True, train_dir=str(work), save_snapshot=True,
                         snapshot_file='training.cbsnapshot', snapshot_interval=300)
    elif resume_from is not None:
        raise ValueError('Resume requires checkpointing')

    def pool(mask):
        x = prepare_model_frame(frame.loc[mask], columns, cats)
        return _catboost().Pool(x, label=y.loc[mask].astype(str), cat_features=cats, thread_count=threads)

    train, development = pool(parts['train']), pool(parts[PERIODS[0]])
    started = perf_counter()
    model.fit(train, eval_set=development, use_best_model=True,
              early_stopping_rounds=config.early_stopping_rounds, verbose=50)
    if timings is not None:
        timings['fit_seconds'] = perf_counter() - started
    directory.mkdir()
    model.save_model(str(directory / 'model.cbm'))
    # Save only a small schema-matched example for private historical inference.
    example_index = y.loc[parts[PERIODS[1]]].index[:64]
    examples = prepare_model_frame(frame.loc[example_index], columns, cats)
    examples.to_parquet(directory / 'example_features.parquet', index=False)
    # Explicit allowlist avoids inheriting obsolete block definitions and provenance.
    manifest = {k: base[k] for k in ('classes', 'source', 'history_protocol')}
    if selection:
        manifest['taxonomy'] = base['taxonomy']
    manifest.update(format_version=2, model_kind='pitch_' + spec['kind'],
        model_file='model.cbm', model_sha256=digest(directory / 'model.cbm'),
        baseline_sha256=base['model_sha256'], config=vars(config), hitter_contract=spec,
        feature_columns=columns, categorical_columns=cats, selected_feature_block=spec['arm'],
        refit_after_selection=False, catboost_version=_catboost().__version__,
        implementation_sha256={name: digest(Path(__file__).with_name(name + '.py'))
            for name in ('hitter_experiment', 'hitter_profiles', 'hitter_context', 'feature_history',
                         'pitch_features', 'pitch_result_features', 'pitch_model', 'pitch_result_model', 'prior_season')})
    write_json(directory / 'model_manifest.json', manifest)
    loader = (PreparedModelAdapter.from_pitch_selection if selection else
              PreparedModelAdapter.from_pitch_result)
    return loader(directory, project_root=project_root)


def predict(adapter, frame, mask, threads):
    adapter = replace(adapter, inference_threads=threads)
    manifest = adapter.model.manifest
    x = prepare_model_frame(frame.loc[mask], manifest['feature_columns'], manifest['categorical_columns'])
    start = perf_counter()
    p = adapter.predict_proba(x)
    seconds = perf_counter() - start
    if not p.index.equals(x.index) or list(p) != manifest['classes']:
        raise ValueError('Prediction order differs from paired targets')
    return p.to_numpy(), seconds


def run_screen(kind, output, arms, threads):
    if 'speed' in arms:
        from .hitter_context import speed_table
        speed_table(20)  # Fail before fitting any arm if the private snapshot is unavailable.
    models = frozen_models()
    base = models[kind].model.manifest
    selection = models['selection'].model.manifest
    directory = new_run(output)
    events = pd.read_parquet(EVENTS, columns=SOURCE_COLUMNS)
    bundle, parts = build_bundle(events, kind, base)
    classes = base['classes']
    comparator, support = statistical_comparator(bundle, classes)
    report = dict(version=VERSION, kind=kind, comparator='earlier_observed_expected_ratio_100',
                  source_sha256=base['source']['sha256'], train_rows=int(parts['train'].sum()),
                  confirmation='reserved; no untouched data scored', threads=threads,
                  baseline_sha256=base['model_sha256'], periods={}, arms={})
    frozen = {}
    for period in PERIODS:
        mask = parts[period]
        p, elapsed = predict(models[kind], bundle.X, mask, threads)
        frozen[period] = p
        report['periods'][period] = dict(frozen=evaluate_probabilities(bundle.y[mask], p, classes)[0],
            frozen_batch_seconds=elapsed, statistical=compare(bundle.metadata[mask], bundle.y[mask],
                support[mask], p, comparator.loc[mask].to_numpy(), classes))
    write_json(directory / 'aggregate.json', report)
    for arm in arms:
        print(f'Screening {kind} / {arm}', flush=True)
        spec = contract(kind, arm, selection)
        start = perf_counter()
        frame = augment(events, bundle, spec)
        feature_seconds = perf_counter() - start
        candidate = fit_candidate(frame, bundle.y, parts, base, spec, directory / arm, threads)
        summary = dict(feature_seconds=feature_seconds, trees=candidate.model.model.tree_count_,
                       model_sha256=candidate.model.manifest['model_sha256'])
        for period in PERIODS:
            mask = parts[period]
            p, elapsed = predict(candidate, frame, mask, threads)
            metrics = compare(bundle.metadata[mask], bundle.y[mask], support[mask],
                              frozen[period], p, classes)
            summary[period] = dict(metrics, batch_seconds=elapsed)
        report['arms'][arm] = summary
        write_json(directory / 'aggregate.json', report)
        del frame, candidate
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    for mode in ('audit', 'screen'):
        cmd = modes.add_parser(mode)
        cmd.add_argument('kind', choices=['selection', 'result'])
        cmd.add_argument('output')
        cmd.add_argument('--threads', type=int, choices=range(1, 5), default=2)
        if mode == 'screen':
            cmd.add_argument('--arm', choices=ARMS)
    cmd = modes.add_parser('review')
    cmd.add_argument('candidate')
    thresholds = ('min_gain', 'max_ece_increase', 'max_group_loss', 'max_cost_ratio')
    for option in thresholds:
        cmd.add_argument('--' + option.replace('_', '-'), type=float, required=True)
    cmd = modes.add_parser('match')
    cmd.add_argument('candidate')
    cmd.add_argument('output')
    cmd.add_argument('--contexts', type=int, default=1000)
    cmd.add_argument('--replicates', type=int, default=10)
    cmd.add_argument('--seed', type=int, default=20261201)
    args = parser.parse_args(argv)
    if args.mode == 'review':
        candidate = require_private_model_directory(args.candidate)
        report = json.loads((candidate.parent / 'aggregate.json').read_text())
        limits = {name: getattr(args, name) for name in thresholds}
        arm = report['arms'][candidate.name]
        print(json.dumps(dict(thresholds=limits, promotion='requires fresh confirmation',
            development=review_period(report['periods'][PERIODS[0]], arm[PERIODS[0]], **limits)), indent=2))
        return
    if args.mode == 'match':
        from .hitter_match import run_match
        run_match(args.candidate, args.output, args.contexts, args.replicates, args.seed)
    else:
        arms = () if args.mode == 'audit' else ([args.arm] if args.arm else SCREEN_ARMS)
        run_screen(args.kind, args.output, arms, args.threads)
    print(f'Aggregate results in {args.output}/aggregate.json')


if __name__ == '__main__':
    main()
