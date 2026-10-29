
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .labels import CLASSES


def evaluate_predictions(y_true, y_pred, window_ids=None):
    """Evaluate encoded class IDs using the fixed 12-class order.

    Macro-F1 includes all 12 classes. Undefined per-class scores are zero;
    support reports absent classes. Confusion matrices use true rows and
    predicted columns, with unsupported normalized rows left at zero.
    Optional window IDs are preserved in the returned prediction table.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    for name, values in (("y_true", y_true), ("y_pred", y_pred)):
        if (
            values.ndim != 1
            or not values.size
            or not np.issubdtype(values.dtype, np.integer)
            or np.any(values < 0)
            or np.any(values >= len(CLASSES))
        ):
            raise ValueError(f"{name} must be a nonempty 1D array of integer class IDs 0-11.")
    if len(y_true) != len(y_pred):
        raise ValueError("True and predicted labels must have the same length.")

    predictions = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    if window_ids is not None:
        ids = np.asarray(window_ids, dtype=object)
        if ids.ndim != 1 or len(ids) != len(y_true):
            raise ValueError("Window IDs must be one-dimensional and match the prediction count.")
        if (
            any(not isinstance(value, str) or not value.strip() for value in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Window IDs must be unique, nonempty strings.")
        predictions.insert(0, "window_id", ids)

    labels = np.arange(len(CLASSES))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    counts = confusion_matrix(y_true, y_pred, labels=labels)
    row_support = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(
        counts,
        row_support,
        out=np.zeros_like(counts, dtype=np.float64),
        where=row_support != 0,
    )
    per_class = pd.DataFrame(
        {
            "label_id": labels,
            "activity": CLASSES,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1.mean()),
        "per_class": per_class,
        "confusion_matrix": counts,
        "confusion_matrix_normalized": normalized,
        "classes": CLASSES,
        "predictions": predictions,
    }


def plot_confusion_matrix(result, normalized=False, ax=None):
    """Plot an evaluation matrix and return its axis without showing/saving.

    Export explicitly with ax.figure.savefig(...). Normalized plots share
    a 0-1 color scale so plots from different models remain comparable.
    """
    import matplotlib.pyplot as plt

    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(10, 9))
    matrix = result["confusion_matrix_normalized" if normalized else "confusion_matrix"]
    display = ConfusionMatrixDisplay(matrix, display_labels=result["classes"])
    display.plot(
        ax=ax,
        cmap="Blues",
        values_format=".2f" if normalized else "d",
        xticks_rotation=45,
        im_kw={"vmin": 0, "vmax": 1} if normalized else None,
    )
    ax.set_title("Normalized confusion matrix" if normalized else "Confusion matrix (counts)")
    ax.set_xlabel("Predicted activity")
    ax.set_ylabel("True activity")
    if created:
        ax.figure.tight_layout()
    return ax


def save_evaluation(result, directory):
    """Export common metrics, predictions, per-class results, and both matrices."""
    import json
    from pathlib import Path
    from .config import ROOT

    if "window_id" not in result["predictions"]:
        raise ValueError("Saving project predictions requires window IDs.")
    directory = Path(directory)
    if not directory.is_absolute():
        directory = ROOT / directory
    filenames = (
        "metrics.json", "predictions.csv", "per_class.csv",
        "confusion_matrix.csv", "confusion_matrix_normalized.csv",
    )
    if any((directory / name).exists() for name in filenames):
        raise FileExistsError("Evaluation output already exists in this directory.")
    metrics = {
        "accuracy": result["accuracy"],
        "macro_f1": result["macro_f1"],
        "classes": list(result["classes"]),
    }
    for name in ("partition", "config", "dataset_sha256"):
        if name in result:
            metrics[name] = result[name]
    text = json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.json").write_text(text, encoding="utf-8")
    result["predictions"].to_csv(directory / "predictions.csv", index=False)
    result["per_class"].to_csv(directory / "per_class.csv", index=False)
    for name in ("confusion_matrix", "confusion_matrix_normalized"):
        matrix = pd.DataFrame(
            result[name], index=pd.Index(result["classes"], name="true_activity"),
            columns=result["classes"],
        )
        matrix.to_csv(directory / f"{name}.csv")
    return directory
