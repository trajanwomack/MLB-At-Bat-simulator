"""Render a pitch-result report from safe aggregate exports; never load weights.

Run from the repository root after export_pitch_result_report(). This command
reads only whitelisted metrics, importances and reliability bins. It does not
train, predict, or read private per-pitch artifacts.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from mlb_at_bat.model_reports import load_model_report


BLOCK_ORDER = ('context', 'pitch', 'pitcher', 'batter', 'sequence')


def _figure(fig, directory, name):
    fig.savefig(directory / f'{name}.png', dpi=180)
    svg = directory / f'{name}.svg'
    fig.savefig(svg)
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    plt.close(fig)


def _number(value, style='.3f'):
    return '—' if value is None else format(value, style)


def generate_report(directory: Path) -> Path:
    report = load_model_report(directory)
    r = report.results
    if r.get('model_kind') != 'pitch_result':
        raise ValueError('This renderer requires a safe pitch-result aggregate report.')
    directory = report.directory
    selected = r['selected_feature_block']
    model, baseline = r['test']['model'], r['test']['baseline']
    classes = r['classes']
    bins = r['config']['calibration_bins']
    common = sorted(classes, key=lambda name: model['class_counts'][name], reverse=True)[:3]
    by_class_baseline_path = directory / 'test_baseline_classwise_calibration.csv'
    top_baseline_path = directory / 'test_baseline_top_label_calibration.csv'
    import pandas as pd
    baseline_class = pd.read_csv(by_class_baseline_path)
    baseline_top = pd.read_csv(top_baseline_path)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for ax, label in zip(axes.flat, ['top_label', *common]):
        ax.plot([0, 1], [0, 1], color='.6', linestyle=':', linewidth=1, label='Perfect calibration')
        for name, table, color, marker in (
            ('CatBoost', report.top_calibration if label == 'top_label' else report.class_calibration, '#2563a6', 'o'),
            ('Historical baseline', baseline_top if label == 'top_label' else baseline_class, '#c16816', 's'),
        ):
            rows = table.loc[table['class'].eq(label) & table['count'].gt(0)]
            if not rows.empty:
                ax.plot(rows.mean_probability, rows.observed_frequency, color=color, linewidth=1.2, label=name)
                ax.scatter(rows.mean_probability, rows.observed_frequency,
                    s=12 + 90 * np.sqrt(rows['count'] / rows['count'].max()),
                    color=color, marker=marker, alpha=.8)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Mean predicted probability',
               ylabel='Observed accuracy' if label == 'top_label' else 'Observed frequency',
               title='Most probable pitch result' if label == 'top_label' else label.replace('_', ' ').title())
        ax.grid(alpha=.15)
    axes.flat[0].legend(loc='upper left', fontsize=8)
    fig.suptitle(f'Final-test pitch-result calibration\n{bins} equal-width bins; marker size indicates bin support')
    _figure(fig, directory, 'calibration')

    labels = [name for name in BLOCK_ORDER if name in r['validation']['blocks']]
    losses = [r['validation']['blocks'][name]['multiclass_log_loss'] for name in labels]
    colors = ['#2563a6' if name == selected else '#9bb6cf' for name in labels]
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.bar(labels, losses, color=colors)
    ax.axhline(r['validation']['baseline']['multiclass_log_loss'], color='#c16816',
               linestyle='--', label='Pitch-type/count historical baseline')
    ax.set(ylabel='Validation multiclass log loss (lower is better)',
           title='Cumulative feature-block comparison')
    ax.grid(axis='y', alpha=.2)
    ax.legend()
    _figure(fig, directory, 'feature_blocks')

    split_rows = []
    for name in ('train', 'validation', 'test'):
        value = r['splits'][name]
        split_rows.append(f"| {name.title()} | {value['first_date']}–{value['last_date']} | {value['n_rows']:,} |")
    block_rows = []
    for name in labels:
        v = r['validation']['blocks'][name]
        block_rows.append(f"| {name} | {v['feature_count']} | {v['tree_count']} | {v['multiclass_log_loss']:.6f} | {v['accuracy']:.2%} | {v['top_label_ece']:.4f} |")
    metric_rows = []
    for title, key, style in (
        ('Multiclass log loss ↓', 'multiclass_log_loss', '.6f'),
        ('Top-class accuracy ↑', 'accuracy', '.2%'),
        ('Multiclass Brier ↓', 'multiclass_brier', '.6f'),
        ('Top-label ECE ↓', 'top_label_ece', '.4f'),
        ('Mean classwise ECE ↓', 'macro_classwise_ece', '.4f'),
    ):
        metric_rows.append(f'| {title} | {format(baseline[key], style)} | {format(model[key], style)} |')
    outcome_rows = []
    for name in classes:
        v = model['per_outcome'][name]
        outcome_rows.append(f"| {name} | {v['support']:,} | {v['predicted_count']:,} | {_number(v['precision'], '.2%')} | {_number(v['recall'], '.2%')} | {_number(v['f1'])} | {_number(v['conditional_log_loss'])} | {model['classwise_ece'][name]:.5f} |")
    importance_rows = [f'| `{row.feature}` | {row.importance:.3f} |'
                       for row in report.importance.head(15).itertuples()]
    confusion = model['confusion_matrix']
    confusion_order = model['confusion_class_order']
    confusion_rows = ['| Actual / predicted | ' + ' | '.join(confusion_order) + ' |',
                      '| --- | ' + ' | '.join(['---:'] * len(confusion_order)) + ' |']
    confusion_rows += ['| ' + name + ' | ' + ' | '.join(f'{count:,}' for count in row) + ' |'
                       for name, row in zip(confusion_order, confusion)]
    relative = r['test']['log_loss_improvement'] / baseline['multiclass_log_loss']
    prefix = directory.name
    source = r.get('source', {})
    source_hash = source.get('sha256', 'not recorded')
    block_count = r['validation']['blocks'][selected]['feature_count']
    text = f"""# Sprint 2: pitch-result model evaluation

The validation-selected **{selected}** cumulative block uses **{block_count} features**.
On **{model['n_rows']:,} held-out pitch events**, its multiclass log loss is
**{model['multiclass_log_loss']:.6f}**, versus **{baseline['multiclass_log_loss']:.6f}**
for the statistical baseline ({relative:.2%} relative reduction). Top-class
accuracy is **{model['accuracy']:.2%}**. This is pitch-result forecasting with
observed history; complete trained-model PA simulation remains a later stage.

## Data and target

Input pitch-event SHA-256: `{source_hash}`.
The original season tables and Sprint 1 model are preserved. The derived
Sprint 2 pipeline removes all 310 source rows from resumed game `824912`, from
both targets and history. This conservative exclusion prevents the 226 resumed
June 17 pitches, officially dated June 16, entering June 17 histories too early.
It also avoids interpreting workload across the interruption as one day's load.

There are eight fixed, mutually exclusive semantic classes: `ball`,
`called_strike`, `swinging_strike`, `foul`, `foul_bunt`, `foul_tip`, `in_play`,
and `hit_by_pitch`. Their rule meanings are fixed rather than pooled using
held-out frequencies. Blocked balls map to ball; blocked swinging strikes and
missed bunts map to swinging strike. A caught foul tip, including
`bunt_foul_tip`, is a strike even with two strikes. A foul bunt with two strikes
also produces strike three; an ordinary foul does not.

Automatic count events, pitchouts, unknown/missing descriptions or pitch types,
catcher interference, invalid counts, and contradictory terminal metadata are
explicitly audited/excluded from supervised targets. Excluded events remain
in sequence context where appropriate; ambiguous outcomes are never invented.
See the [complete label audit]({prefix}/label_audit.json) for source counts,
mapping, class balance, missingness and exclusion reasons.

## Chronological protocol

| Partition | Inclusive dates | Pitch targets |
| --- | --- | ---: |
{chr(10).join(split_rows)}

The selected pitch type is the **actual observed historical type** during
training. At simulation time it must be supplied by Model 1's sampled type.
Current release speed, location, movement, launch angle, exit velocity and
resulting event metadata are not input predictors. Previous-pitch measurements
are permitted only from preceding events. Cross-game aggregates are frozen
before each date; same-game counters and lags use preceding events only.
Observed earlier validation/test dates advance history while the classifier
remains frozen. Full-season player summaries are not joined as past predictors.

## Validation feature-block comparison

| Cumulative block | Features | Trees | Log loss ↓ | Accuracy ↑ | Top-label ECE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(block_rows)}

![Validation feature blocks]({prefix}/feature_blocks.png)

Context contains count/inning/outs/base/score/handedness inputs. The pitch block
adds the selected pitch type; pitcher history adds identity, repertoire,
workload, prior results and support. Batter history adds identity, historical
rates and supported tendency interactions. Sequence adds preceding pitch
context/measurements and recent form. These cumulative comparisons measure
block contributions in this order, not all combinations or causal effects.

The baseline is a strictly earlier-date result distribution conditional on
pitch type/count, with hierarchical shrinkage. It is intentionally a stronger
information baseline than the context-only ablation, which omits pitch type.
Each model uses the same examples/seed and at most {r['config']['iterations']}
depth-{r['config']['depth']} trees, {r['config']['border_count']} numeric borders,
and {r['config']['threads']} CPU threads. Selection minimizes validation log
loss and retains the simplest block within {r['config']['simplicity_tolerance']}
of the best. No model is refit on August after selection.

## Final held-out evaluation

| Metric | Historical baseline | CatBoost |
| --- | ---: | ---: |
{chr(10).join(metric_rows)}

September enters no training Pool, category statistics, early stopping, or
block selection. Only the selected frozen Model 2 is scored on it. September
was already examined for Model 1, so this is not an untouched end-to-end test
of the eventual two-model simulator. Training runtime was
{r['elapsed_seconds'] / 60:.2f} minutes.

![Final-test calibration]({prefix}/calibration.png)

Reliability uses {bins} equal-width bins with sample counts retained in the
CSV files. ECE is an absolute probability gap: 0.01 means one percentage point
of average discrepancy. Top-label ECE compares confidence against accuracy;
classwise ECE compares each outcome's predicted probability against its observed
frequency. Brier sums squared errors over all classes (range 0–2). No post-hoc
calibrator was fitted. Rare outcomes and small high-probability bins require
separate inspection; aggregate calibration is not a matchup guarantee.

## Per-outcome performance

| Outcome | Actual support | Predicted top class | Precision | Recall | F1 | Conditional log loss | Classwise ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(outcome_rows)}

Conditional log loss averages only rows whose actual outcome is that class.
Undefined precision/recall/F1 values are shown as a dash. All rare observations
remain visible; lack of top-class predictions is not the same as zero assigned
probability. The following confusion matrix contains aggregate counts only.

{chr(10).join(confusion_rows)}

## Selected feature importance

| Feature | CatBoost importance |
| --- | ---: |
{chr(10).join(importance_rows)}

Importances describe this fitted model. Correlated predictors may share
importance; the values do not establish causal effects.

## Integration and private artifacts

The typed integration harness samples pitch type, predicts/samples pitch result,
and applies separately tested count/state transitions with a seeded generator.
Walk, strikeout, HBP and in-play are PA terminal states. Batted-ball hit/out,
runner advancement and uncaught-third-strike batter/runner resolution are
separate responsibilities. Automatic events are explicit state transitions,
not ordinary physical pitches sampled from this result classifier.

Real-model prediction accepts already prepared feature rows. Maintaining a
compatible historical feature snapshot and generating realistic simulated
velocity/location/movement remain dependencies for a complete closed loop.
Missing physical measurements cause explicit readiness errors rather than
fabricated inputs. Independent Monte Carlo replicates keep separate simulated
histories and never update observed historical player statistics.

Weights, manifests and full prediction/example tables remain in private ignored
`data/models/` directories. This report and its assets contain safe aggregate
statistics only. Model weights are not committed, uploaded, released or copied
into version-controlled directories. Sprint 1 is not retrained or overwritten.

- [Complete aggregate metrics]({prefix}/results.json)
- [Label mapping, balance and exclusions]({prefix}/label_audit.json)
- [Safe feature/configuration summary]({prefix}/model_summary.json)
- [All classwise reliability bins]({prefix}/test_model_classwise_calibration.csv)
- [Top-label reliability bins]({prefix}/test_model_top_label_calibration.csv)
- [Standalone vector calibration figure]({prefix}/calibration.svg)
- [Training and local evaluation instructions](../docs/pitch-result-model.md)
"""
    output = directory.with_suffix('.md')
    output.write_text(text)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', type=Path, default=Path('reports/pitch-result-2026'))
    args = parser.parse_args()
    print(generate_report(args.report_dir))
