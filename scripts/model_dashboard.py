"""Optional local model report dashboard; launch with Streamlit, not Python."""
from pathlib import Path

import pandas as pd
import streamlit as st

from mlb_at_bat.model_reports import PROJECT_ROOT, discover_reports, load_model_report
from mlb_at_bat.model_cli import predict_private_examples


def main():
    st.set_page_config(page_title='MLB Model Evaluation', layout='wide')
    st.title('MLB pitch model evaluation')
    st.caption('Historical evaluation of pitch selection and pitch results. Complete PA simulation is a later stage.')
    reports = discover_reports(PROJECT_ROOT / 'reports')
    if not reports:
        st.info('No aggregate reports found. Export evaluation summaries into reports/ first.')
        return
    options = {('Pitch Result' if 'result' in name else 'Pitch Selection') + f' · {name}': path
               for name, path in reports.items()}
    choice = st.sidebar.selectbox('Model report', list(options))
    mode = st.sidebar.radio('Mode', ['Report only', 'Private historical predictions'])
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
    st.info('Simulation dependencies: online feature history, compatible previous-pitch measurements, raw-description subtypes, and native pitch-type resolution must be supplied explicitly. State transitions and mock integration alone do not establish trained-model simulator readiness.')


if __name__ == '__main__':
    main()
