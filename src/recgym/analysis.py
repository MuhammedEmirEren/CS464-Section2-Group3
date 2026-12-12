"""Tables for the cross-model sensor experiments.

Reads the shared results table and the save_evaluation folders it points to.
Scores are averaged over training seeds (std with ddof=0, as in
scripts/cnn_experiments.py). Confusion matrices are pooled by summing counts
over seeds before normalizing.
"""

from pathlib import Path

import pandas as pd

GROUP_KEYS = (
    "experiment",
    "model",
    "modality",
    "position",
    "window_seconds",
    "stride_seconds",
    "split_protocol",
    "test_condition",
)
METRICS = ("test_macro_f1", "test_accuracy", "val_macro_f1")
MODEL_ORDER = ("svm", "cnn", "lstm", "gru")
# The setting each experiment compares, as a results-table column.
EXPERIMENT_ROWS = {
    "modality": "modality",
    "placement": "position",
    "window": "window_seconds",
    "split": "split_protocol",
    "robustness": "test_condition",
}


def summarize(table):
    """Mean, std and count over seeds for each setting, model and condition."""
    grouped = table.groupby(list(GROUP_KEYS), sort=False, dropna=False)[list(METRICS)]
    means = grouped.mean().add_suffix("_mean")
    stds = grouped.std(ddof=0).add_suffix("_std")
    summary = means.join(stds)
    summary.insert(0, "n", grouped.size())
    ordered = ["n"] + [f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "std")]
    return summary[ordered].reset_index()


def pivot_scores(summary, experiment, rows, metric="test_macro_f1", condition="clean"):
    """Report table: one row per setting, one column per model, 'mean ± std' cells.

    A single run (the SVM) shows only its score, since it has no spread over seeds.
    """
    selected = summary[summary["experiment"] == experiment]
    if condition is not None:
        selected = selected[selected["test_condition"] == condition]
    cells = selected.assign(
        cell=[
            f"{mean:.3f}" if n == 1 else f"{mean:.3f} ± {std:.3f}"
            for mean, std, n in zip(
                selected[f"{metric}_mean"], selected[f"{metric}_std"], selected["n"]
            )
        ]
    )
    pivot = cells.pivot(index=rows, columns="model", values="cell")
    models = [model for model in MODEL_ORDER if model in pivot.columns]
    order = list(dict.fromkeys(selected[rows]))
    return pivot.reindex(index=order, columns=models).fillna("")


def clean_baseline_dirs(table, model):
    """Evaluation folders of one model's baseline runs on the clean test set."""
    selected = table[
        (table["experiment"] == "robustness")
        & (table["model"] == model)
        & (table["test_condition"] == "clean")
    ]
    return [Path(path) for path in selected["output_dir"]]


def per_class_table(dirs):
    """Per-class precision, recall and F1 averaged over runs."""
    frames = [pd.read_csv(Path(directory) / "per_class.csv") for directory in dirs]
    combined = pd.concat(frames, ignore_index=True)
    grouped = combined.groupby(["label_id", "activity"], sort=False)
    table = grouped["support"].first().to_frame()
    for metric in ("precision", "recall", "f1"):
        table[f"{metric}_mean"] = grouped[metric].mean()
        table[f"{metric}_std"] = grouped[metric].std(ddof=0)
    return table.reset_index()


def pooled_confusion(dirs):
    """Confusion counts summed over runs (true rows, predicted columns)."""
    total = None
    for directory in dirs:
        counts = pd.read_csv(Path(directory) / "confusion_matrix.csv", index_col=0)
        total = counts if total is None else total + counts
    total.index.name = "true_activity"
    return total


def row_normalize(counts):
    """Divide each row by its support; rows without support stay zero."""
    support = counts.sum(axis=1)
    return counts.div(support.where(support != 0), axis=0).fillna(0.0)


def most_confused(counts, top=5):
    """The off-diagonal (true -> predicted) pairs with the highest row-normalized rate."""
    rates = row_normalize(counts)
    pairs = [
        {
            "true_activity": true,
            "predicted_activity": predicted,
            "rate": float(rates.loc[true, predicted]),
            "count": int(counts.loc[true, predicted]),
        }
        for true in counts.index
        for predicted in counts.columns
        if true != predicted and counts.loc[true, predicted] > 0
    ]
    columns = ["true_activity", "predicted_activity", "rate", "count"]
    table = pd.DataFrame(pairs, columns=columns)
    table = table.sort_values(["rate", "count"], ascending=False, kind="stable")
    return table.head(top).reset_index(drop=True)


def shared_confusions(per_model, min_models=3):
    """Confusion pairs that appear in the top lists of at least min_models models."""
    combined = pd.concat(
        [pairs.assign(model=model) for model, pairs in per_model.items()], ignore_index=True
    )
    grouped = combined.groupby(["true_activity", "predicted_activity"], sort=False)
    shared = pd.DataFrame({
        "n_models": grouped["model"].nunique(),
        "models": grouped["model"].agg(lambda models: ", ".join(sorted(set(models)))),
        "mean_rate": grouped["rate"].mean(),
    }).reset_index()
    shared = shared[shared["n_models"] >= min_models]
    shared = shared.sort_values(["n_models", "mean_rate"], ascending=False, kind="stable")
    return shared.reset_index(drop=True)


def to_markdown(table, digits=3):
    """A pipe table for pasting into the report; floats are rounded."""
    def cell(value):
        if isinstance(value, float):
            return "" if pd.isna(value) else f"{value:.{digits}f}"
        return str(value)

    header = [str(column) for column in table.columns]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for values in table.itertuples(index=False):
        lines.append("| " + " | ".join(cell(value) for value in values) + " |")
    return "\n".join(lines)


def _write(table, out_dir, name, markdown=True):
    table.to_csv(out_dir / f"{name}.csv", index=False)
    if markdown:
        (out_dir / f"{name}.md").write_text(to_markdown(table) + "\n", encoding="utf-8")


def write_analysis(table, out_dir, top=5, min_models=3):
    """Write every analysis table; return pooled clean-baseline counts per model."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(table)
    _write(summary, out_dir, "summary")
    for experiment, rows in EXPERIMENT_ROWS.items():
        if (summary["experiment"] == experiment).any():
            condition = None if experiment == "robustness" else "clean"
            pivot = pivot_scores(summary, experiment, rows, condition=condition).reset_index()
            (out_dir / f"table_{experiment}.md").write_text(
                to_markdown(pivot) + "\n", encoding="utf-8"
            )

    counts, confused = {}, {}
    for model in MODEL_ORDER:
        dirs = clean_baseline_dirs(table, model)
        if not dirs:
            continue
        _write(per_class_table(dirs), out_dir, f"per_class_{model}")
        counts[model] = pooled_confusion(dirs)
        counts[model].to_csv(out_dir / f"confusion_{model}.csv")
        confused[model] = most_confused(counts[model], top=top)
    if confused:
        _write(
            pd.concat([pairs.assign(model=model) for model, pairs in confused.items()],
                      ignore_index=True),
            out_dir,
            "most_confused",
        )
        _write(shared_confusions(confused, min_models=min_models), out_dir, "shared_confusions")
    return counts
