"""Optional local model report dashboard; launch with Streamlit, not Python."""
from pathlib import Path
import json

import pandas as pd
import streamlit as st

from mlb_at_bat.model_reports import PROJECT_ROOT, discover_reports, load_model_report
from mlb_at_bat.model_cli import predict_private_examples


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


@st.cache_resource(show_spinner='Loading private models and historical snapshots...')
def _simulation_workspace(input_path, selection_dir, result_dir, source_mtime, min_support):
    # Only called after the explicit trained-simulation button is pressed.
    from mlb_at_bat.simulation_runner import TrainedSimulationWorkspace
    return TrainedSimulationWorkspace.from_paths(input_path,
        selection_directory=selection_dir, result_directory=result_dir, min_support=min_support)


def _trained_simulation_panel():
    st.subheader('Private trained-model PA simulation')
    st.write('This mode samples the actual available frozen models and empirical training-only detail donors. '
             'Ball in play remains unresolved. It is a diagnostic statistical simulation, not a validated physical model.')
    input_path = st.text_input('Complete observed event history', 'data/processed/game_logs_2026/pitch_events.parquet')
    selection_dir = st.text_input('Selection model directory', 'data/models/pitch_selection_catboost')
    result_dir = st.text_input('Result model directory', 'data/models/pitch_result_catboost_2026_v1')
    game_pk = st.number_input('Game ID', min_value=1, value=1, step=1)
    at_bat = st.number_input('PA number', min_value=1, value=1, step=1)
    pitch_number = st.number_input('Starting pitch number', min_value=1, value=1, step=1)
    n = st.number_input('Independent PA replicates', min_value=1, max_value=1000, value=20, step=1)
    seed = st.number_input('Simulation seed', min_value=0, value=42, step=1)
    max_events = st.number_input('Maximum events per PA', min_value=1, max_value=200, value=100, step=1)
    min_support = st.number_input('Preferred donor support', min_value=1, value=20, step=1)
    if st.button('Run trained-model PA simulation'):
        try:
            source = Path(input_path)
            if not source.is_file():
                raise ValueError('Observed history is unavailable; supply the private event table. No download is attempted.')
            workspace = _simulation_workspace(str(source.resolve()), selection_dir, result_dir,
                                             source.stat().st_mtime_ns, int(min_support))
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


def main():
    st.set_page_config(page_title='MLB Model Evaluation', layout='wide')
    st.title('MLB pitch model evaluation')
    st.caption('Historical model evaluation and private repeated-pitch PA simulation. Balls in play remain unresolved; combined predictive quality requires further validation.')
    reports = discover_reports(PROJECT_ROOT / 'reports')
    if not reports:
        st.info('No aggregate reports found. Export evaluation summaries into reports/ first.')
        return
    options = {('Pitch Result' if 'result' in name else 'Pitch Selection') + f' · {name}': path
               for name, path in reports.items()}
    choice = st.sidebar.selectbox('Model report', list(options))
    mode = st.sidebar.radio('Mode', ['Report only', 'Private historical predictions', 'Private trained PA simulation'])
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
    if mode == 'Private historical predictions':
        st.subheader('Prepared historical examples')
        st.write('This mode requires local private weights and already prepared pre-pitch feature rows. Missing history or weights produces an error, never invented predictions. Raw logs are not an interchangeable input.')
        model_kind = st.selectbox('Private model kind', ['selection', 'result'])
        default_name = 'pitch_selection_catboost' if model_kind == 'selection' else 'pitch_result_catboost_2026_v1'
        model_dir = st.text_input('Private model directory', f'data/models/{default_name}')
        features = st.text_input('Prepared feature Parquet', f'data/models/{default_name}/example_features.parquet')
        if st.button('Run actual historical predictions'):
            try:
                probabilities = predict_private_examples(model_kind, Path(model_dir), Path(features))
            except (ValueError, OSError, RuntimeError, ImportError) as exc:
                st.error(str(exc))
            else:
                st.dataframe(probabilities.head(100), width='stretch')
                st.caption(f'Displaying up to 100 of {len(probabilities):,} actual prediction rows. Probabilities describe pitch events; they are not PA-outcome forecasts.')
    elif mode == 'Private trained PA simulation':
        _trained_simulation_panel()
    _sprint21_diagnostics()
    st.info('Private trained simulation uses explicit historical snapshots and training-only empirical joint details. It can stop on unsupported donor combinations; successful execution alone does not validate physical realism or future matchup accuracy.')


if __name__ == '__main__':
    main()
