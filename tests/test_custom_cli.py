from mlb_at_bat.cli import main


def test_cli_rejects_nonfresh_context_without_history_before_loading_weights(tmp_path,capsys):
    code=main(['simulate-matchup','--input','missing.parquet','--pitcher-id','1','--batter-id','2',
        '--as-of','2026-09-01','--workload','60','--output','data/models/fixture_cli_no_write'])
    assert code==1 and 'Non-fresh starts require --history' in capsys.readouterr().err


def test_cli_validates_limits_and_request_dates_before_loading_weights(capsys):
    args=['simulate-matchup','--input','missing.parquet','--pitcher-id','1','--batter-id','2',
        '--as-of','2026-09-01','--output','data/models/fixture_cli_no_write']
    assert main(args+['--n','0'])==1
    assert 'must be positive' in capsys.readouterr().err
    assert main(args+['--as-of','bad-date'])==1
    assert 'Error:' in capsys.readouterr().err
