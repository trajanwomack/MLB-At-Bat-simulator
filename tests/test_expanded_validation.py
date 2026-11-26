"""Fixture-only execution tests: no private data or trained weights required."""
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
import gzip
import json
import pandas as pd
import pytest
import mlb_at_bat.expanded_validation as module
from mlb_at_bat.validation_metrics import trace_statistics


@pytest.fixture
def fake_run(tmp_path,monkeypatch):
    rows=[];pas=[]
    for game in [1,2,3]:
        rows.append(dict(game_pk=game,at_bat_number=1,pitch_number=1,game_date='2026-09-01',
            pitcher=10,batter=20,pitch_type='FF',description='hit_into_play',events='single',balls=0,strikes=0))
        pas.append(dict(game_pk=game,at_bat_number=1,game_date='2026-09-01',pitcher=10,batter=20,
            p_throws='R',stand='L',starting_pitch_number=1,terminal_event='single',
            sequence_complete=True,stable_matchup=True,outcome_eligible=True,starts_at_zero_count=True))
    source=tmp_path/'events.parquet';pa=tmp_path/'pa.parquet';out=tmp_path/'private'
    pd.DataFrame(rows).to_parquet(source);pd.DataFrame(pas).to_parquet(pa)
    real_digest=module.digest
    monkeypatch.setattr(module,'digest',lambda p:'fixture-only-model' if str(p).endswith('.cbm') else real_digest(p))
    monkeypatch.setattr(module,'require_private_model_directory',lambda p:Path(p))
    workspace=SimpleNamespace(selection=SimpleNamespace(classes=('FF','SL')),result=SimpleNamespace(classes=('in_play','ball')))
    monkeypatch.setattr(module.TrainedSimulationWorkspace,'from_events',lambda _:workspace)
    calls=[]
    def run(task):
        row,config,output=task;game=int(row['game_pk']);calls.append(game)
        pitch=dict(replicate=0,step=1,pre_balls=0,pre_strikes=0,post_balls=0,post_strikes=0,
            pitch_result='in_play',terminal_event='ball_in_play')
        obs=trace_statistics([pitch],1)
        sim=trace_statistics([dict(pitch,replicate=i) for i in range(config['replicates'])],config['replicates'])
        trace=Path(output)/f'{game}_1.trace.json.gz';trace.write_bytes(gzip.compress(b'fixture trace'))
        record=dict(game_pk=game,at_bat_number=1,pitcher=10,batter=20,handedness='R/L',game_date='2026-09-01',
            observed=obs,simulated=sim,statuses={'terminal':config['replicates']},failure_reasons={},
            trace_sha256=real_digest(trace),scoring={},prefix=None,elapsed_seconds=.1)
        for kind,label in [('selection','FF'),('result','in_play')]:
            record['scoring'][kind]=dict(y=[label],probabilities=[[.9,.1]],counts=['0-0'],pitch_numbers=[1])
        dest=Path(output)/f'{game}_1.json';module.write_json(dest,record);dest.with_suffix('.sha256').write_text(real_digest(dest))
        return record
    monkeypatch.setattr(module,'_run_context',run)
    class Inline:
        def __init__(self,**kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def submit(self,fn,task):
            f=Future();f.set_result(fn(task));return f
    monkeypatch.setattr(module,'ProcessPoolExecutor',Inline)
    return source,pa,out,calls


def test_checkpoint_resume_changes_batching_without_repeating_contexts(fake_run):
    source,pa,out,calls=fake_run
    first=module.run_expanded_validation(source,pa,out,n_contexts=3,replicates=2,limit=1,batch_size=1)
    assert not first['complete'] and len(calls)==1
    with pytest.raises(ValueError,match='requires --resume'):
        module.run_expanded_validation(source,pa,out,n_contexts=3,replicates=2)
    final=module.run_expanded_validation(source,pa,out,n_contexts=3,replicates=2,resume=True,batch_size=2)
    assert len(calls)==3 and len(set(calls))==3
    assert final['simulated']['attempts']==6
    again=module.run_expanded_validation(source,pa,out,n_contexts=3,replicates=2,resume=True,batch_size=3)
    assert len(calls)==3
    assert again['primary_paired_intervals']==final['primary_paired_intervals']
    assert final['coverage']['excluded']==0


def test_resume_rejects_changed_configuration_and_corrupted_trace(fake_run):
    source,pa,out,calls=fake_run
    module.run_expanded_validation(source,pa,out,n_contexts=3,replicates=2,limit=1)
    with pytest.raises(ValueError,match='mismatch'):
        module.run_expanded_validation(source,pa,out,n_contexts=3,replicates=3,resume=True)
    trace=next((out/'contexts').glob('*.gz'));trace.write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='trace checksum'):
        module.run_expanded_validation(source,pa,out,n_contexts=3,replicates=2,resume=True)


def test_observed_rows_preserve_foul_subtypes_and_terminal_boundaries():
    source=pd.DataFrame(dict(release_speed=[95.,94.],plate_x=[.1,.2],plate_z=[2.,3.],pfx_x=[0.,0.],pfx_z=[1.,1.],description=['foul_tip','hit_into_play'],balls=[0,0],strikes=[0,1],pitch_type=['FF','SL']))
    rows=module.observed_rows(source,'ball_in_play')
    assert rows[0]['pitch_result']=='foul_tip'
    assert rows[0]['post_strikes']==1 and rows[0]['terminal_event'] is None
    assert rows[1]['terminal_event']=='ball_in_play'


def test_cli_invalid_validation_limits_are_actionable(capsys,tmp_path):
    from mlb_at_bat.cli import main
    result=main(['validate-expanded','--input','missing.parquet','--pa-input','missing.parquet',
        '--output',str(tmp_path),'--workers','0'])
    assert result==1
    assert 'Positive execution limits' in capsys.readouterr().err
