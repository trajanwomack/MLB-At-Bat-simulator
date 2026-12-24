"""Build full combined features and fit at most 64 examples per class per split."""
from pathlib import Path
from time import perf_counter
import argparse
import resource

import numpy as np
import pandas as pd

from mlb_at_bat.hitter_experiment import (EVENTS, SOURCE_COLUMNS, build_bundle,
    frozen_models, fit_candidate, augment, new_run)
from mlb_at_bat.hitter_profiles import GROUPS, schema, profile_contract
from mlb_at_bat.pitch_features import KEY
from mlb_at_bat.prior_season import batting, pitches
from mlb_at_bat.model_cli import predict_private_examples
from mlb_at_bat.simulation_runner import TrainedSimulationWorkspace


def main(output):
    directory = new_run(output)
    models = frozen_models()
    base = models['selection'].model.manifest
    events = pd.read_parquet(EVENTS, columns=SOURCE_COLUMNS)
    start = perf_counter()
    spec = profile_contract(base,GROUPS,'both')
    b,parts = build_bundle(events,'selection',base,'both')
    frame = augment(events,b,spec)
    print('combined build seconds / process peak KiB',perf_counter()-start,
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    ref,_ = build_bundle(events,'selection',base)
    pd.testing.assert_frame_equal(ref.metadata,b.metadata)
    pd.testing.assert_series_equal(ref.y,b.y)
    for name,mask in [('all',b.y.notna()),('March-April',b.metadata.game_date.dt.month.le(4)),
                      ('pitcher under 100',ref.X.pitcher_prior_support.lt(100))]:
        m = b.metadata[mask]
        print(name,len(m), 'prior pitcher/hitter rows',
              m.pitcher.isin(pitches().pitcher.unique()).sum(),m.batter.isin(batting().query('pa>0').index).sum(),flush=True)
    del ref
    masks = {k:b.y.index.isin(b.y[v].groupby(b.y[v]).head(64).index) for k,v in parts.items()}
    small = dict(base,config=dict(base['config'],iterations=2,depth=3))
    model = fit_candidate(frame,b.y,masks,small,spec,directory/'profile',2,checkpoint=True)
    examples = directory / "profile/example_features.parquet"
    probabilities = predict_private_examples("selection",directory / "profile",examples)
    np.testing.assert_allclose(probabilities.sum(axis=1),1.)
    workspace = TrainedSimulationWorkspace.from_events(events,selection_directory=directory/'profile')
    for mask in parts.values():
        i = b.y[mask].index[0]
        key = tuple(b.metadata.loc[i,KEY])
        provider,state = workspace.store.from_observed_query(key)
        actual = provider.selection_features(state)
        cols,cats = schema(base,spec)
        for c in cats:
            assert str(actual[c].iloc[0])==str(frame[c].iloc[i]),c
        numeric = [c for c in cols if c not in cats]
        np.testing.assert_allclose(actual[numeric].to_numpy(float),frame.loc[[i],numeric].to_numpy(float),
                                   equal_nan=True,rtol=1e-5,atol=1e-6)
        np.testing.assert_allclose(model.predict_proba(actual),model.predict_proba(frame.loc[[i],cols]))
    print('PA smoke status', workspace.simulate(key,n=2,seed=42).summary['status_counts'],flush=True)
    print('Verified three observed prefixes through simulation store and private model reload',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output)
