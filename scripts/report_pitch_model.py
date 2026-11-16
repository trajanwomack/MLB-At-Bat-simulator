"""Export a compact, shareable report from an existing pitch-model experiment.

This reads saved evaluation artifacts; it never trains or changes the model.
Run from the repository root with the optional model dependencies installed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def export_report(experiment: Path, report_path: Path) -> None:
    results = json.loads((experiment / "results.json").read_text())
    manifest = json.loads((experiment / "model_manifest.json").read_text())
    assets = report_path.with_suffix("")
    assets.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(experiment / "results.json", assets / "results.json")
    shutil.copyfile(experiment / "model_manifest.json", assets / "model_manifest.json")
    selected = results["selected_feature_block"]
    for name in (
        "test_model_top_label_calibration.csv", "test_model_classwise_calibration.csv",
        "test_baseline_top_label_calibration.csv", "test_baseline_classwise_calibration.csv",
        f"{selected}_feature_importances.csv",
    ):
        shutil.copyfile(experiment / name, assets / name)

    model = results["test"]["model"]
    baseline = results["test"]["baseline"]
    bins = results['config']['calibration_bins']
    year = results['splits']['test']['first_date'][:4]
    pooled = ', '.join(
        f"`{code}` ({manifest['taxonomy']['train_raw_counts'][code]:,})"
        for code in manifest['taxonomy']['pooled_training_codes']
    )
    common = sorted(model["class_counts"], key=model["class_counts"].get, reverse=True)[:3]
    top_model = pd.read_csv(experiment / "test_model_top_label_calibration.csv")
    top_baseline = pd.read_csv(experiment / "test_baseline_top_label_calibration.csv")
    by_class_model = pd.read_csv(experiment / "test_model_classwise_calibration.csv")
    by_class_baseline = pd.read_csv(experiment / "test_baseline_classwise_calibration.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for ax, label in zip(axes.flat, ["top_label", *common]):
        ax.plot([0, 1], [0, 1], color="0.6", linewidth=1, linestyle=":", label="Perfect calibration")
        for name, table, color, marker in (
            ("CatBoost", top_model if label == "top_label" else by_class_model, "#2563a6", "o"),
            ("Historical repertoire", top_baseline if label == "top_label" else by_class_baseline, "#c16816", "s"),
        ):
            rows = table.loc[(table["class"] == label) & table["count"].gt(0)]
            ax.plot(rows.mean_probability, rows.observed_frequency, color=color,
                    linewidth=1.2, label=name)
            sizes = 12 + 90 * np.sqrt(rows["count"] / rows["count"].max())
            ax.scatter(rows.mean_probability, rows.observed_frequency, s=sizes,
                       color=color, marker=marker, alpha=.8)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
               ylabel="Observed frequency" if label != "top_label" else "Observed accuracy",
               title="Most probable pitch" if label == "top_label" else f"Pitch class: {label}")
        ax.grid(alpha=.15)
    axes.flat[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(f"{year} final-test pitch-selection calibration\n{bins} equal-width bins; marker sizes indicate bin support")
    fig.savefig(assets / "calibration.png", dpi=180)
    svg_path = assets / "calibration.svg"
    fig.savefig(svg_path)
    svg_path.write_text('\n'.join(line.rstrip() for line in svg_path.read_text().splitlines()) + '\n')
    plt.close(fig)

    split_rows = []
    for name in ['train', 'validation', 'test']:
        info = results['splits'][name]
        split_rows.append(f"| {name.title()} | {info['first_date']}–{info['last_date']} | {info['n_rows']:,} |")
    validation_rows = []
    for name in ['core', 'pitcher', 'sequence', 'batter']:
        info = results['validation']['blocks'][name]
        validation_rows.append(
            f"| {name} | {info['feature_count']} | {info['tree_count']} | "
            f"{info['multiclass_log_loss']:.6f} | {info['accuracy']:.2%} | {info['top_label_ece']:.4f} |")
    baseline_validation = results["validation"]["baseline"]
    validation_rows.append(
        f"| Historical repertoire | — | — | {baseline_validation['multiclass_log_loss']:.6f} | "
        f"{baseline_validation['accuracy']:.2%} | {baseline_validation['top_label_ece']:.4f} |")
    test_rows = []
    for label, key, style in (
        ("Multiclass log loss ↓", "multiclass_log_loss", ".6f"),
        ("Accuracy ↑", "accuracy", ".2%"),
        ("Top-label ECE ↓", "top_label_ece", ".4f"),
        ("Macro classwise ECE ↓", "macro_classwise_ece", ".4f"),
        ("Multiclass Brier ↓", "multiclass_brier", ".6f"),
    ):
        test_rows.append(f"| {label} | {format(baseline[key], style)} | {format(model[key], style)} |")
    importance = pd.read_csv(experiment / f"{selected}_feature_importances.csv").head(12)
    importance_rows = [f"| `{row.feature}` | {row.importance:.3f} |" for row in importance.itertuples()]
    counts_rows = [f"| {code} | {model['class_counts'][code]:,} | {model['classwise_ece'][code]:.5f} |"
                   for code in manifest["classes"]]
    relative = results["test"]["log_loss_improvement"] / baseline["multiclass_log_loss"]
    batter_gain = (results['validation']['blocks']['sequence']['multiclass_log_loss']
                   - results['validation']['blocks']['batter']['multiclass_log_loss'])
    selection_note = (
        f"The batter block changed validation log loss by only {batter_gain:.8f} relative "
        f"to the sequence block. The selection rule retains {len(manifest['feature_columns'])} "
        "features. Batter history remains available for analysis and future pitch-result work."
    )
    ff_rows = by_class_model.loc[(by_class_model['class'] == 'FF') &
                                 by_class_model['bin'].eq(int(.6 * bins)) &
                                 by_class_model['count'].gt(0)]
    ff_note = ''
    if not ff_rows.empty:
        row = ff_rows.iloc[0]
        ff_note = (f"For example, four-seam (FF) forecasts in the {row.lower:.1%}–{row.upper:.1%} "
                   f"bin average {row.mean_probability:.2%} predicted versus "
                   f"{row.observed_frequency:.2%} observed across {int(row['count']):,} pitches.")
    prefix = assets.name
    text = f"""# {year} CatBoost pitch-selection evaluation

The validation-selected **{selected}** cumulative block was evaluated on
**{model['n_rows']:,} final-test pitches**. Its test log loss is
**{model['multiclass_log_loss']:.6f}**, compared with
**{baseline['multiclass_log_loss']:.6f}** for the earlier-date historical repertoire
({relative:.2%} relative reduction). Accuracy is **{model['accuracy']:.2%}**.

## Data and time split

| Partition | Inclusive dates | Pitch targets |
| --- | --- | ---: |
{chr(10).join(split_rows)}

The unchanged pitch-event input SHA-256 is
`{results['source']['sha256']}`. Automatic events, pitchouts/unknown types, and
one inconsistent-count target are excluded; context from prior events remains.
Incomplete PA outcomes do not remove otherwise eligible pitch targets.
The training-only taxonomy has {len(manifest['classes'])} classes. Pooled
training codes and their counts are {pooled}; the minimum class support is
{results['config']['min_class_count']}. Future unseen valid types map to `OTHER`.

## Feature-block experiment: August only

| Cumulative block | Features | Trees | Log loss ↓ | Accuracy ↑ | Top-label ECE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(validation_rows)}

Selection uses validation log loss and picks the simplest block within
{results['protocol']['simplicity_tolerance']} of the best. Four cumulative blocks
use the same split, seed and training settings. Each permits at most
{results['config']['iterations']} trees with validation early stopping.
The selected model is retained without an August refit. September never enters
training, early stopping, category statistics, or block selection.

{selection_note}

## Final held-out test

| Metric | Historical repertoire | CatBoost |
| --- | ---: | ---: |
{chr(10).join(test_rows)}

The baseline and classifier use identical rows and class order. The baseline is
the pitcher's strictly earlier-date usage, shrunk toward earlier-date league
usage; it does not use the full-season pitcher percentage exports.

![Final-test calibration]({prefix}/calibration.png)

Calibration uses {bins} equal-width probability bins with counts retained in the
CSV files. The figure shows top-label calibration and the three most common
test classes; all classes are in the CSV. ECE is an absolute probability gap,
not a percentage score. The Brier score sums squared errors over all classes
(range 0–2). No post-hoc calibrator was fitted. Rare classes and small high-
probability bins need separate inspection; aggregate ECE cannot guarantee
calibration for a particular pitcher/batter matchup.

Calibration results are mixed: mean classwise ECE improves, while top-label ECE
increases slightly. The log-loss improvement does not imply improvement in
every calibration measure.

{ff_note}

| Pitch class | Test support | Classwise ECE |
| --- | ---: | ---: |
{chr(10).join(counts_rows)}

## Selected-model feature importance

| Feature | CatBoost importance |
| --- | ---: |
{chr(10).join(importance_rows)}

Importances describe this fitted model and are not causal estimates. Correlated
features can share importance. Cumulative ablations measure contributions in
this order, rather than every possible combination.

## Reproducibility and limits

Historical aggregates are frozen before each official game date. The current game's counters
and PA lags use only preceding rows. History advances using observed earlier
validation/test dates while the trained classifier remains frozen. The result
is a forecast with observed game history, not a season forecast made once in
July. Same-day other games are excluded from recent histories when their order
cannot be established.

An independent schedule/live-feed check reconciles all 2,429 source games. It
also identifies one chronology limitation: game `824912` is officially June 16,
but 226 of its 310 pitches were played after a June 17 resumption (84 on June
16). Both dates lie inside training; no resumed game crosses the validation/test
boundaries. The input tables retain official dates, so histories/rest/workload
around this interruption approximate actual event time: resumed June 17 pitches
can enter June 17 prior-date histories prematurely. Timestamp reconciliation
is a later data refinement; see the [audit]({prefix}/chronology-audit.json).

Automated tests cover current/future outcome perturbations, same-day game
isolation, rare-class mapping, probability metrics, schema validation and
saved-model inference roundtrip. The original game tables
remain unchanged. Runtime was {results['elapsed_seconds'] / 60:.2f} minutes on
{results['config']['threads']} CPU threads. See the manifest for versions,
code/input hashes and parameters.

Prediction currently accepts prepared pre-pitch feature rows. An online history
updater and unlabeled next-event query builder remain to be implemented.
Using previous pitch measurements in a closed-loop simulation will also require
the pitch-result/measurement model. The PA-outcome model is a later sprint.

- [Complete metrics]({prefix}/results.json)
- [Model schema, parameters and source hashes]({prefix}/model_manifest.json)
- [All pitch-class reliability bins]({prefix}/test_model_classwise_calibration.csv)
- [Top-label reliability bins]({prefix}/test_model_top_label_calibration.csv)
- [Integrity and saved-prediction parity checks]({prefix}/verification.json)
- [Vector calibration figure]({prefix}/calibration.svg)
- [Training, inference and feature definitions](../docs/pitch-model.md)
"""
    report_path.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("reports/pitch-model-2026.md"))
    args = parser.parse_args()
    export_report(args.experiment, args.report)
    print(args.report)
