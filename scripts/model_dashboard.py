"""Optional local model report dashboard; launch with Streamlit, not Python."""
import json

import pandas as pd
import streamlit as st

from mlb_at_bat.model_reports import PROJECT_ROOT, discover_reports, load_model_report
from mlb_at_bat.model_cli import predict_private_examples
from mlb_at_bat.local_artifacts import render_settings, stamp
from mlb_at_bat.player_catalog import PlayerCatalog


def _sprint21_diagnostics():
    with st.expander('Sprint 2.1 tracking research and simulation diagnostics'):
        audit_path = PROJECT_ROOT / 'reports/swing-timing-audit.json'
        if audit_path.exists():
            audit = json.loads(audit_path.read_text())
            st.write('Pitch-level tracking audit')
            st.json({key: audit[key] for key in ['timing_status', 'alignment_status', 'hypotheses']})
            st.dataframe(pd.DataFrame([{'field': name, 'units': item.get('units'),
                'finite observations': item.get('finite'), 'interpretation': item.get('classification')}
                for name, item in audit['measurements'].items()]), width='stretch')
            st.caption('Measured miss distance is unsigned inches. It does not identify early/late timing or signed swing alignment. Missing tracking is not a take or a measured zero.')
        experiment_path = PROJECT_ROOT / 'reports/miss-distance-experiment.json'
        if experiment_path.exists():
            experiment = json.loads(experiment_path.read_text())
            rows = []
            for model_name, model in experiment['models'].items():
                for name, metrics in model['variants'].items():
                    rows.append({'model': model_name, 'variant': name, 'August rows': model['august_rows'],
                        'paired gain 95% game interval': str(metrics['paired_vs_existing']['game_cluster_bootstrap_95_interval']),
                        **{k: metrics[k] for k in ['multiclass_log_loss', 'multiclass_brier', 'accuracy', 'top_label_ece', 'macro_classwise_ece']}})
            st.dataframe(pd.DataFrame(rows), width='stretch')
            st.caption('Separate experimental refits on the same measured prior-whiff cohort; August development comparisons, not frozen-model replacements or a fresh final test. Research features are not part of the simulation loop.')
        validation_path = PROJECT_ROOT / 'reports/sprint-21-simulation-validation.json'
        if validation_path.exists():
            validation = json.loads(validation_path.read_text())
            st.write('Trained-model reused historical diagnostic')
            st.write('Completed attempts:', validation['completed'], '/', validation['attempts'])
            st.dataframe(pd.DataFrame({
                'observed matched contexts': validation['observed_terminal_probabilities'],
                'simulated / all attempts': validation['simulated_terminal_probabilities_all_attempts']}), width='stretch')
            st.json(validation['paired_discrepancy_intervals'])
            st.caption('September was examined previously. Noncompletion remains missing mass; completed-only lengths can be biased. Ball in play is unresolved, and empirical details are not validated physical trajectories.')


@st.cache_resource(max_entries=1, show_spinner='Loading private models and historical snapshots...')
def _simulation_workspace(input_path, selection_dir, result_dir, file_stamps, min_support):
    # Only called after the explicit trained-simulation button is pressed.
    from mlb_at_bat.simulation_runner import TrainedSimulationWorkspace
    return TrainedSimulationWorkspace.from_paths(input_path,
        selection_directory=selection_dir, result_directory=result_dir, min_support=min_support)


def _trained_simulation_panel(settings):
    st.subheader('Private trained-model PA simulation')
    st.write('This mode samples the actual available frozen models and empirical training-only detail donors. '
             'Ball in play remains unresolved. It is a diagnostic statistical simulation, not a validated physical model.')
    game_pk = st.number_input('Game ID', min_value=1, value=1, step=1)
    at_bat = st.number_input('PA number', min_value=1, value=1, step=1)
    pitch_number = st.number_input('Starting pitch number', min_value=1, value=1, step=1)
    n = st.number_input('Independent PA replicates', min_value=1, max_value=1000, value=20, step=1)
    seed = st.number_input('Simulation seed', min_value=0, value=42, step=1)
    max_events = st.number_input('Maximum events per PA', min_value=1, max_value=200, value=100, step=1)
    min_support = st.number_input('Preferred donor support', min_value=1, value=20, step=1)
    if st.button('Run trained-model PA simulation'):
        try:
            source = settings.table('events')
            if not source.is_file():
                raise ValueError('Observed history is unavailable; supply the private event table. No download is attempted.')
            workspace = _simulation_workspace(*settings.workspace_args(), int(min_support))
            batch = workspace.simulate((int(game_pk), int(at_bat), int(pitch_number)),
                                       n=int(n), seed=int(seed), max_events=int(max_events))
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            st.error(str(exc))
        else:
            st.write('Run mode:', batch.summary['mode'])
            st.json(batch.summary)
            st.bar_chart(pd.DataFrame.from_dict(batch.summary['terminal_event_probabilities'],
                                               orient='index', columns=['probability']))
            st.write('Mean remaining PA length among completed attempts:', batch.summary['mean_remaining_pa_length_completed'])
            st.bar_chart(pd.DataFrame.from_dict(batch.summary['remaining_pa_length_counts_completed'],
                                               orient='index', columns=['completed PAs']))
            st.bar_chart(pd.DataFrame.from_dict(batch.summary['pre_pitch_count_counts'],
                                               orient='index', columns=['applied pitches']))
            st.subheader('Private pitch-by-pitch trace')
            st.dataframe(batch.traces, width='stretch')
            st.caption('Failed and capped attempts remain in the denominator. Generated details and fallback tiers are in the trace. '
                       'No hit/out resolution, runner advancement or scoring is performed. This trace stays in the local secure session.')



@st.cache_data(show_spinner='Reading local matchup catalog...')
def _matchup_catalog(pa_path, mtime):
    from mlb_at_bat.pitch_visualization import matchup_catalog
    return matchup_catalog(pd.read_parquet(pa_path))


def _player_labels(kind):
    path = PROJECT_ROOT / f'datasets/2026/views/{kind}.csv'
    if not path.exists():
        return {}
    names = pd.read_csv(path, usecols=['player_id', 'player_name'])
    return {int(row.player_id): str(row.player_name) for row in names.itertuples()}


def _matchup_explorer(settings):
    from mlb_at_bat.pitch_visualization import DISPLAY_NOTICE, display_pitches, pitch_scene
    st.subheader('Pitcher versus hitter · pitch-by-pitch explorer')
    st.write('Choose a supported historical matchup and starting context, then sample the frozen models. '
             'Selecting players does not measure accuracy; accuracy requires comparison with observed outcomes over many pitches.')
    source, pa_path = settings.table('events'), settings.table('pa')
    catalog_path = settings.private('catalog')
    if not pa_path.is_file() or not source.is_file():
        st.info('Install the season game tables locally to browse matchups. Private models are also required to simulate; no predictions are fabricated.')
        return
    catalog = _matchup_catalog(str(pa_path), stamp(pa_path))
    if catalog.empty:
        st.info('No supported September matchup contexts are available.')
        return
    if catalog_path.is_file():
        verified = PlayerCatalog.load(catalog_path, project_root=settings.root)
        pitchers = hitters = {k: v.name for k, v in verified.players.items()}
    else:
        st.caption('Verified catalog unavailable. Historical labels use local player exports and IDs.')
        pitchers, hitters = _player_labels('pitchers'), _player_labels('hitters')
    def label(identity, names):
        return f'{names.get(int(identity), "Player")} · {int(identity)}'
    left, right = st.columns(2)
    with left:
        pitcher = st.selectbox('Pitcher', sorted(catalog.pitcher.astype(int).unique()), format_func=lambda x: label(x, pitchers))
    matches = catalog.loc[catalog.pitcher.eq(pitcher)]
    with right:
        batter = st.selectbox('Hitter', sorted(matches.batter.astype(int).unique()), format_func=lambda x: label(x, hitters))
    matches = matches.loc[matches.batter.eq(batter)].reset_index(drop=True)
    index = st.selectbox('Historical starting context', list(range(len(matches))),
        format_func=lambda i: f"{str(matches.iloc[i].game_date)[:10]} · game {int(matches.iloc[i].game_pk)} · PA {int(matches.iloc[i].at_bat_number)}")
    row = matches.iloc[index]
    st.caption('Only observed pitcher–hitter pairs are offered. This interface does not construct unsupported hypothetical matchups. '
               'September is reused diagnostic data. Complete physical-pitch eligibility is checked again at execution.')
    st.write(f"Count 0–0 · inning {int(row.inning)} ({row.inning_topbot}) · outs {int(row.outs_when_up)} · "
             f"throwing/batting hand {row.p_throws}/{row.stand}")
    st.write('Occupied bases:', ', '.join(str(i) for i in (1,2,3) if pd.notna(row[f'on_{i}b']) and row[f'on_{i}b'] != 0) or 'none',
             ' · pitching team score lead:', int(row.fld_score-row.bat_score))
    st.caption('Date, workload, rest, count, sequence and prior player histories are derived from this recorded context. '
               'No current-pitch location input is needed or permitted for these predictions.')
    n = st.number_input('PA simulations', min_value=1, max_value=250, value=20, step=1)
    seed = st.number_input('Random seed', min_value=0, value=42, step=1)
    workspace_args = settings.workspace_args()
    signature = (int(row.game_pk), int(row.at_bat_number), int(row.starting_pitch_number),
                 int(n), int(seed), workspace_args, stamp(pa_path), stamp(catalog_path))
    if st.button('Simulate selected matchup', type='primary'):
        try:
            st.session_state.pop('matchup_run', None)
            workspace = _simulation_workspace(*workspace_args, 20)
            # Primary explorer starts at the actual 0–0 context; never invent a prefix.
            provider, state = workspace.store.from_observed_query(signature[:3])
            if (state.pitcher_id, state.batter_id) != (int(row.pitcher), int(row.batter)):
                raise ValueError('Player identities disagree between the PA and pitch-event tables.')
            if provider is not None and pd.Timestamp(provider.query_date) != pd.Timestamp(row.game_date):
                raise ValueError('Game dates disagree between the PA and pitch-event tables.')
            observed = workspace.store._games[int(row.game_pk)]
            observed = observed.loc[observed.at_bat_number.eq(int(row.at_bat_number))]
            from mlb_at_bat.pitch_result_labels import engineer_pitch_result_labels
            if not engineer_pitch_result_labels(observed).result_eligible.all():
                raise ValueError('This recorded PA has exceptional/excluded events. Choose another historical context.')
            batch = workspace.simulate(signature[:3], n=int(n), seed=int(seed))
            st.session_state['matchup_run'] = (signature, batch)
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            st.error(str(exc))
    saved = st.session_state.get('matchup_run')
    if not saved or saved[0] != signature:
        st.info('Run the selected matchup to view actual model samples. Changing settings clears the displayed result.')
        return
    batch = saved[1]
    st.write(f"Completed {batch.summary['completed_replicates']} / {int(n)} attempts")
    st.bar_chart(pd.DataFrame.from_dict(batch.summary['terminal_event_probabilities'], orient='index', columns=['probability / all attempts']))
    st.caption('These are sampled PA-ending probabilities, not measured matchup accuracy. Ball in play has no predicted hit/out result; failures remain missing mass.')
    replicate = st.selectbox('Inspect simulated PA', list(range(int(n))), format_func=lambda r: f'PA {r+1}')
    trace = batch.traces.loc[batch.traces.replicate.eq(replicate)]
    displayed = display_pitches(trace, seed=int(seed)+replicate, batter_hand=str(row.stand))
    st.info(DISPLAY_NOTICE)
    if displayed.empty:
        st.warning('This attempt failed before an applied pitch; no pitch location is invented.')
    else:
        maximum = int(displayed.pitch.max())
        through = st.slider('Show pitches through number', 1, maximum, maximum) if maximum > 1 else 1
        st.plotly_chart(pitch_scene(displayed, batter_hand=str(row.stand), through=through), width='stretch', key='matchup-scene')
        st.caption('Drag to rotate; scroll to zoom. Pitch numbers show sequence order. Display coordinates never feed the models.')
        st.dataframe(displayed.loc[displayed.pitch.le(through), ['pitch','pitch_type','result','pre_count','terminal']], hide_index=True, width='stretch')
    last = trace.iloc[-1]
    st.write('Attempt status:', str(last['status']), ' · ending:', str(last.get('terminal_event') or 'unresolved'))
    if pd.notna(last.get('error')):
        st.warning(str(last['error']))
    with st.expander('Selected pitch probabilities and private trace'):
        st.dataframe(trace, width='stretch')
        st.caption('Model probabilities and donor measurements are separate from schematic display coordinates. This local session provides no trace export.')
    report_path = PROJECT_ROOT / 'reports/sprint-22/validation.json'
    if report_path.exists():
        with st.expander('Expanded validation across historical matchups'):
            report = json.loads(report_path.read_text())
            st.write('Validation contexts:', report['selected_population']['pas'])
            st.json(report['primary_paired_intervals'])
            st.caption('Reused September diagnostic, not a fresh test or player-specific accuracy estimate.')


def _historical_predictions(settings):
    st.subheader('Prepared historical examples')
    st.write('Choose a model and use compatible pre-pitch features. Raw game logs cannot replace prepared examples.')
    kind = st.selectbox('Private model kind', ['selection', 'result'])
    directory, features = settings.model(kind), settings.prepared(kind)
    st.caption(f'Model · {directory.relative_to(settings.root)}')
    st.caption(f'Prepared features · {features.relative_to(settings.root)}')
    if st.button('Run actual historical predictions'):
        settings.manifest(kind)
        probabilities = predict_private_examples(kind, directory, features)
        st.dataframe(probabilities.head(100), width='stretch')
        st.caption(f'Displaying up to 100 of {len(probabilities):,} pitch-event predictions.')


def main():
    st.set_page_config(page_title='MLB Model Evaluation', layout='wide')
    st.title('MLB pitch model evaluation')
    st.caption('Historical model evaluation and private repeated-pitch PA simulation. Balls in play remain unresolved; combined predictive quality requires further validation.')
    mode = st.sidebar.radio('Mode', ['Report only', 'Matchup explorer', 'Custom matchup', 'Private historical predictions', 'Private trained PA simulation'])
    settings = render_settings(st, PROJECT_ROOT)
    if mode != 'Report only':
        try:
            if mode == 'Custom matchup':
                from mlb_at_bat.custom_dashboard import render_custom_matchup
                render_custom_matchup(settings, _simulation_workspace)
            elif mode == 'Matchup explorer':
                _matchup_explorer(settings)
            elif mode == 'Private trained PA simulation':
                _trained_simulation_panel(settings)
            else:
                _historical_predictions(settings)
        except (ValueError, OSError, RuntimeError, ImportError, TypeError, KeyError, AttributeError) as exc:
            st.error(f'Check Local artifact settings. {exc}')
        return
    reports = discover_reports(PROJECT_ROOT / 'reports')
    if not reports:
        st.info('No aggregate reports found. Export evaluation summaries into reports/ first.')
        return
    options = {('Pitch Result' if 'result' in name else 'Pitch Selection') + f' · {name}': path
               for name, path in reports.items()}
    choice = st.sidebar.selectbox('Model report', list(options))
    try:
        report = load_model_report(options[choice])
    except (ValueError, OSError) as exc:
        st.error(str(exc))
        return
    st.write('Selected feature block:', report.results['selected_feature_block'])
    st.subheader('Model versus historical baseline')
    st.dataframe(report.metrics, width='stretch')
    st.caption('Lower log loss, Brier score and calibration error are better. Accuracy measures the most probable class. ECE uses probability units: 0.01 is a one-percentage-point average gap.')
    st.subheader('Chronological sample sizes')
    st.dataframe(report.splits, width='stretch')
    if report.results['test']['model'].get('per_outcome'):
        st.subheader('Per-outcome performance')
        st.dataframe(pd.DataFrame.from_dict(report.results['test']['model']['per_outcome'], orient='index'), width='stretch')
    st.subheader('Feature-block validation')
    cols = [c for c in ['feature_count', 'tree_count', 'multiclass_log_loss', 'accuracy', 'top_label_ece'] if c in report.blocks]
    st.dataframe(report.blocks[cols], width='stretch')
    left, right = st.columns(2)
    with left:
        st.subheader('Feature importance')
        if report.importance.empty:
            st.info('No aggregate importance file is available.')
        else:
            st.bar_chart(report.importance.nlargest(15, 'importance').set_index('feature'))
            st.caption('Fitted contribution, not a causal effect; correlated features can share importance.')
    with right:
        st.subheader('Observed outcome frequencies')
        st.bar_chart(report.outcome_counts.set_index('outcome'))
    st.subheader('Calibration')
    kind = st.selectbox('Reliability view', ['Most probable class', 'Individual outcome'])
    frame = report.top_calibration
    if kind == 'Individual outcome' and not report.class_calibration.empty:
        outcome = st.selectbox('Outcome', sorted(report.class_calibration['class'].unique()))
        frame = report.class_calibration.query('`class` == @outcome')
    if frame.empty:
        st.info('No reliability-bin file is available.')
    else:
        populated = frame.loc[frame['count'].gt(0)].copy()
        populated['perfect_calibration'] = populated['mean_probability']
        st.line_chart(populated.set_index('mean_probability')[['observed_frequency', 'perfect_calibration']])
        st.dataframe(frame[['lower', 'upper', 'count', 'mean_probability', 'observed_frequency', 'absolute_gap']], width='stretch')
    st.caption('Aggregate calibration does not guarantee calibration for rare outcomes or a particular matchup. Empty or small bins require care. Observed history advances between dates while model parameters stay frozen.')
    _sprint21_diagnostics()
    st.info('Private trained simulation uses explicit historical snapshots and training-only empirical joint details. It can stop on unsupported donor combinations; successful execution alone does not validate physical realism or future matchup accuracy.')


if __name__ == '__main__':
    main()
