"""Optional Streamlit custom scenarios; weights load only on explicit action."""
from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from .custom_matchup import MatchupRequest, independent_player_choices
from .player_catalog import PlayerCatalog
from .pitch_visualization import DISPLAY_NOTICE, display_pitches, pitch_scene


@st.cache_data(show_spinner='Reading pre-date player availability...')
def _choices(input_path, source_mtime, catalog_path, catalog_mtime, as_of, schema_path, schema_mtime, project_root):
    import pyarrow.parquet as pq
    wanted=['game_date','game_pk','at_bat_number','pitch_number','pitcher','batter','pitch_type','description',
        'stand','p_throws','events','balls','strikes','is_automatic_event','pitch_type_eligible','count_transition_status']
    columns=set(pq.read_schema(input_path).names)
    events=pd.read_parquet(input_path,columns=[k for k in wanted if k in columns])
    catalog=PlayerCatalog.load(catalog_path,project_root=Path(project_root))
    manifest=json.loads(Path(schema_path).read_text())
    return independent_player_choices(events,catalog,as_of,manifest)


@st.cache_data(show_spinner=False)
def _history_bounds(path,mtime):
    dates=pd.read_parquet(path,columns=['game_date']).game_date
    return pd.Timestamp(dates.min()).date(),pd.Timestamp(dates.max()).date()


def render_custom_matchup(project_root, load_workspace):
    root=Path(project_root)
    source=root/'data/processed/game_logs_2026/pitch_events.parquet'
    with st.expander('Local metadata settings'):
        catalog_value=st.text_input('Verified player catalog',str(root/'data/models/player_catalog_2026_v1/catalog.json'))
    catalog_path=Path(catalog_value)
    if not catalog_path.is_absolute():catalog_path=root/catalog_path
    schema=root/'reports/pitch-model-2026/model_manifest.json'
    st.subheader('Custom matchup · independent pitcher and hitter')
    st.write('Choose two supported players independently. A recorded matchup or prior meeting is not required. '
        'This mode begins a fresh 0–0 PA with zero pitches thrown in the hypothetical game and no earlier encounters in that game.')
    if not source.is_file() or not catalog_path.is_file() or not schema.is_file():
        st.info('Custom matchup needs complete local event history, a private verified player catalog, and the saved model schema. '
            'Run build-player-catalog explicitly to prepare metadata. No weights, metadata or predictions are fetched automatically.')
        return
    try:
        _,last=_history_bounds(str(source),source.stat().st_mtime_ns)
        train_end=date.fromisoformat(json.loads(schema.read_text())['config']['train_end'])
        if last+timedelta(days=1)<train_end:
            st.info('Available history ends before the trained-model forecast window. Install later complete history.');return
        as_of=st.date_input('Profiles as of (exclusive cutoff)',value=last+timedelta(days=1),min_value=train_end,max_value=last+timedelta(days=1))
        if as_of is None:
            st.info('Choose an explicit historical cutoff date.');return
        choices=_choices(str(source),source.stat().st_mtime_ns,str(catalog_path),catalog_path.stat().st_mtime_ns,
            as_of.isoformat(),str(schema),schema.stat().st_mtime_ns,str(root))
        catalog=PlayerCatalog.load(catalog_path,project_root=root)
        if as_of<date.fromisoformat(json.loads(schema.read_text())['config']['validation_end']):
            st.warning('This date falls in the frozen models’ model-selection period. Treat it as a retrospective scenario, not an honest historical test.')
    except (ValueError,OSError,ImportError) as exc:
        st.error(str(exc));return
    st.caption(f'Historical stats use dates strictly before {as_of}. Available source ends {last}. '
        'This is a dated scenario projection, not a live-data forecast. Identity traits come from the current verified registry, '
        'not a point-in-time historical trait registry.')
    if not choices['pitchers'] or not choices['hitters']:
        st.info('No independently supported players are available before this cutoff. Choose a later supported date.');return
    pitchers={p['player_id']:p for p in choices['pitchers']};hitters={p['player_id']:p for p in choices['hitters']}
    left,right=st.columns(2)
    with left:
        pitcher=st.selectbox('Custom pitcher',list(pitchers),format_func=lambda x:f"{pitchers[x]['name']} · {x}")
    with right:
        # Deliberately independent: do not filter hitters to the selected pitcher's opponents.
        batter=st.selectbox('Custom hitter',list(hitters),format_func=lambda x:f"{hitters[x]['name']} · {x}")
    st.write('Pre-date modeled pitch support:',pitchers[pitcher]['prior_pitch_support'],'for pitcher; ',hitters[batter]['prior_pitch_support'],'for hitter.')
    if pitchers[pitcher]['weak_support'] or hitters[batter]['weak_support']:
        st.warning('At least one player has fewer than 100 prior modeled pitches. Support is limited; this flag is not a calibration guarantee.')
    batter_identity=catalog.player(batter);throwing=catalog.player(pitcher).throws
    side=None
    if batter_identity.bats=='S':
        policy=st.selectbox('Switch-hitter batting-side policy',['Conventional opposite hand','Explicit left','Explicit right'])
        side={'Explicit left':'L','Explicit right':'R'}.get(policy)
    stand=side or (('L' if throwing=='R' else 'R') if batter_identity.bats=='S' else batter_identity.bats)
    st.caption(f'Throwing hand: {throwing}; batting side: {stand}. Switch hitters conventionally bat opposite the throwing hand; '
        'an explicit compatible side is an assumption, not a predicted tactical decision.')
    left,right=st.columns(2)
    with left:
        inning=st.number_input('Scenario inning',min_value=1,max_value=30,value=1,step=1)
        half=st.selectbox('Inning half',['Top','Bot'])
        outs=st.selectbox('Scenario outs',[0,1,2])
    with right:
        score=st.number_input('Pitching team score lead',min_value=-30,max_value=30,value=0,step=1)
        if st.button('Bases empty preset'):
            st.session_state['custom_bases']=[]
        bases=st.multiselect('Occupied bases',[1,2,3],default=[],key='custom_bases')
    st.caption('At the same initial state, the frozen pitch-selection model distinguishes hitters by batting side, '
        'not identity. The pitch-result model also uses hitter identity and pitch-type history; later sequences can diverge.')
    st.caption('Fresh appearance policy: count 0–0; workload 0; earlier encounters this game 0; no PA prefix. '
        'Rest and recent usage derive from each model’s prior-date history. '
        'Nonzero workload or intermediate counts require genuine history through the advanced API/CLI. '
        'Bases, outs and score stay fixed within the simulated PA. Each repetition resets the same initial scenario; '
        'fatigue and history do not accumulate across independent repetitions.')
    n=st.number_input('Custom PA simulations',min_value=1,max_value=250,value=100,step=1)
    seed=st.number_input('Custom random seed',min_value=0,value=42,step=1)
    try:
        request=MatchupRequest(int(pitcher),int(batter),as_of,inning=int(inning),inning_half=half,outs=int(outs),
            occupied_bases=tuple(i in bases for i in (1,2,3)),pitcher_score_lead=int(score),batter_hand=side)
    except ValueError as exc:
        st.error(str(exc));return
    signature=(json.dumps(request.to_dict(),sort_keys=True),int(n),int(seed),source.stat().st_mtime_ns,
        catalog.fingerprint,schema.stat().st_mtime_ns)
    if st.button('Simulate custom matchup',type='primary'):
        st.session_state.pop('custom_matchup_result',None)
        try:
            with st.spinner('Preparing profiles and sampling the frozen models...'):
                workspace=load_workspace(str(source),str(root/'data/models/pitch_selection_catboost'),
                    str(root/'data/models/pitch_result_catboost_2026_v1'),source.stat().st_mtime_ns,20)
                batch=workspace.simulate_matchup(request,catalog,n=int(n),seed=int(seed))
            st.session_state['custom_matchup_result']=(signature,batch)
        except (ValueError,OSError,RuntimeError,ImportError) as exc:
            st.error(str(exc))
    saved=st.session_state.get('custom_matchup_result')
    if not saved or saved[0]!=signature:
        st.info('Run this scenario to inspect actual model samples. Changed settings hide stale results.');return
    batch=saved[1]
    st.write(f"Completed {batch.summary['completed_replicates']} / {int(n)} attempts")
    st.bar_chart(pd.DataFrame.from_dict(batch.summary['terminal_event_probabilities'],orient='index',columns=['probability / all attempts']))
    st.caption('Sampled scenario probabilities are not measured matchup accuracy. Finite repetitions add Monte Carlo noise; '
        'model and scenario uncertainty remain. Ball in play has no predicted hit/out result; failures leave missing mass.')
    with st.expander('Historical support and initialization provenance'):
        st.json(batch.summary['historical_support'])
        st.json(batch.summary['query_provenance'])
    replicate=st.selectbox('Inspect custom simulated PA',list(range(int(n))),format_func=lambda r:f'PA {r+1}')
    trace=batch.traces.loc[batch.traces.replicate.eq(replicate)]
    shown=display_pitches(trace,seed=int(seed)+replicate,batter_hand=stand)
    st.info(DISPLAY_NOTICE)
    if not shown.empty:
        maximum=int(shown.pitch.max())
        through=st.slider('Custom pitches through number',1,maximum,maximum) if maximum>1 else 1
        st.plotly_chart(pitch_scene(shown,batter_hand=stand,through=through),width='stretch',key='custom-matchup-scene')
        st.dataframe(shown.loc[shown.pitch.le(through),['pitch','pitch_type','result','pre_count','terminal']],hide_index=True,width='stretch')
    else:
        st.warning('This attempt failed before an applied pitch. No display location is invented.')
    last_row=trace.iloc[-1]
    st.write('Attempt status:',str(last_row['status']),' · ending:',str(last_row.get('terminal_event') or 'unresolved'))
    if pd.notna(last_row.get('error')):st.warning(str(last_row['error']))
    with st.expander('Private custom pitch trace'):
        st.dataframe(trace,width='stretch')
        st.caption('Local/private trace. Schematic positions never enter the two model feature rows.')
