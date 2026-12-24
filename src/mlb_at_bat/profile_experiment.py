"""One explicit Model 1 subset per run. Checkpoint before scoring."""
import argparse
from pathlib import Path
import resource
from time import perf_counter

import pandas as pd

from .expanded_validation import write_json
from .hitter_experiment import (EVENTS, SOURCE_COLUMNS, augment, build_bundle,
                                fit_candidate, frozen_models, new_run)
from .hitter_profiles import GROUPS, profile_contract, schema


def fit(output, groups, resume_from=None, history='off'):
    start = perf_counter()
    base = frozen_models()['selection'].model.manifest
    spec = profile_contract(base, groups, history)
    directory = new_run(output)
    benchmark = dict(groups=spec['groups'], threads=2, columns=len(schema(base, spec)[0]))
    events = pd.read_parquet(EVENTS, columns=SOURCE_COLUMNS)
    before = perf_counter()
    bundle, parts = build_bundle(events, 'selection', base, history)
    benchmark['base_features_seconds'] = perf_counter() - before
    print('Frozen features built', flush=True)
    before = perf_counter()
    frame = augment(events, bundle, spec)
    benchmark['profile_seconds'] = perf_counter() - before
    assert frame.index.equals(bundle.y.index)
    y = bundle.y
    del events, bundle
    benchmark['pre_fit_seconds'] = perf_counter() - start
    write_json(directory / 'benchmark.json', benchmark)
    print(benchmark, flush=True)
    candidate = fit_candidate(frame, y, parts, base, spec, directory / 'profile', 2, timings=benchmark,
                              checkpoint=True, resume_from=resume_from)
    benchmark.update(peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     wall_seconds=perf_counter()-start, trees=candidate.model.model.tree_count_,
                     model_bytes=(directory / 'profile/model.cbm').stat().st_size)
    write_json(directory / 'benchmark.json', benchmark)
    print(benchmark, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--groups', nargs='+', choices=GROUPS, default=GROUPS)
    parser.add_argument('--resume-from', type=Path, help='Interrupted private run with a matching snapshot')
    from .prior_season import MODES
    parser.add_argument("--history", choices=MODES, default="off")
    args = parser.parse_args()
    fit(args.output, args.groups, args.resume_from, args.history)
