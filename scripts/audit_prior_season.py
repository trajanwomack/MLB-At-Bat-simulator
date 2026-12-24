"""Reconcile 2025 sources without exporting any player-level rows."""
import json
import pandas as pd

from mlb_at_bat.prior_season import ARCHIVE, ARCHIVE_HASH, PROJECT_ROOT, batting, verify
from mlb_at_bat.data import OUTCOMES
from mlb_at_bat.hitter_profiles import pa_counts
from mlb_at_bat.hitter_context import speed_table


def audit():
    verify(ARCHIVE,ARCHIVE_HASH)
    cols='game_pk at_bat_number pitch_number batter events description release_speed plate_x plate_z zone pitch_type'.split()
    f=pd.read_csv(ARCHIVE,usecols=cols).sort_values(cols[:3])
    schedule=ARCHIVE.parent/'mlb_schedule.json'
    verify(schedule,'a8e90faf13a67f04762e019c465e38c66def1d7c4fbc8621c47cb0785fac2948')
    games={g['gamePk'] for d in json.loads(schedule.read_bytes())['dates'] for g in d['games']
           if g['gameType']=='R' and g['status']['abstractGameState']=='Final'}
    assert len(f)==712528 and len(games)==2430 and games==set(f.game_pk)
    assert not f.duplicated(cols[:3]).any()
    groups=f.groupby(cols[:2])
    last=groups.tail(1).copy()
    last['is_terminal_pa_event']=True
    last['pa_outcome_eligible']=last.events.isin(OUTCOMES)
    logged=pa_counts(last).groupby(last.batter).sum()
    official=batting()
    diff=logged.subtract(official,fill_value=0)
    savant=PROJECT_ROOT/'data/raw/hitter_stats_2025/savant_discipline.csv'
    verify(savant,'22c51c01c24c4890ac0d79ea070ed65724ac0eb5717ef64f3dd54040ac9da3e1')
    s=pd.read_csv(savant)
    assert s.player_id.is_unique
    return dict(rows=len(f),games=len(games),appearances=len(last),
        unrecognized_terminal=int((~last.pa_outcome_eligible).sum()),
        multiple_batters=int(groups.batter.nunique().gt(1).sum()),
        pitch_number_gaps=int((groups.pitch_number.max()!=groups.size()).sum()),
        game_pa_number_gaps=int((last.groupby('game_pk').at_bat_number.max()!=last.groupby('game_pk').size()).sum()),
        missing=f[cols[5:]].isna().sum().to_dict(),
        automatic=int(f.description.isin(['automatic_ball','automatic_strike']).sum()),
        official_players=len(official),discipline_nonmissing=s.count().to_dict(),
        speed_players=len(speed_table(20)), logged_minus_official=diff.sum().astype(int).to_dict(),
        players_with_discrepancy=diff.ne(0).sum().to_dict())


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
