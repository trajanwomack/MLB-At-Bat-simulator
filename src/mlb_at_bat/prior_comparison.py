"""Compare scored Phase 3B cells on identical observed pitches."""
import argparse
import json
import pandas as pd

from .artifact_security import require_private_model_directory
from .hitter_experiment import frozen_models
from .hitter_match import load_evaluated
from .hitter_profiles import GROUPS
from .pitch_features import KEY
from .prior_season import MODES
from .hitter_evaluation import paired_gain


def compare_cells(paths):
    models = frozen_models()
    gains = {}
    for mode, path in zip(MODES, paths, strict=True):
        path = require_private_model_directory(path)
        _, adapter = load_evaluated(path / 'profile', models)
        spec = adapter.model.manifest['hitter_contract']
        if tuple(spec['groups']) != GROUPS or spec.get('prior_season','off') != mode:
            raise ValueError('Expected complete profiles in off, pitcher, hitter, both order')
        series = pd.read_parquet(path / 'private_paired_gains.parquet').set_index(
            ['period', *KEY,'target'],verify_integrity=True).baseline_gain.sort_index()
        if gains and not series.index.equals(gains['off'].index):
            raise ValueError('Paired targets differ')
        gains[mode] = series
    contrasts = {mode+'_vs_frozen': g for mode,g in gains.items()}
    for left,right in [('both','off'),('pitcher','off'),('hitter','off'),('both','pitcher'),('both','hitter')]:
        contrasts[left+'_vs_'+right] = gains[left]-gains[right]
    contrasts['interaction'] = gains['both']-gains['pitcher']-gains['hitter']+gains['off']
    return {name:{period:paired_gain(s.index.get_level_values('game_pk'),s)
                  for period,s in v.groupby(level='period')} for name,v in contrasts.items()}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs=4)
    print(json.dumps(compare_cells(parser.parse_args().paths),indent=2))
