"""One shared results table for every cross-model experiment.

Each row is one model evaluated once on the test partition under one setting
and test condition. Settings are read from the prepared data, not typed by
hand, so rows always describe the split and preprocessing actually used.
"""

import csv
import json
from pathlib import Path

import pandas as pd

from .config import ROOT
from .sensor_configs import modality_of


# Settings that must match across rows unless an experiment varies them.
SETTING_COLUMNS = (
    "position",
    "channels",
    "window_seconds",
    "stride_seconds",
    "split_protocol",
    "split_seed",
    "dataset_sha256",
)
COLUMNS = (
    "experiment",
    "model",
    "modality",
    *SETTING_COLUMNS,
    "test_condition",
    "seed",
    "val_macro_f1",
    "test_accuracy",
    "test_macro_f1",
    "hparams",
    "output_dir",
)
# Deep models repeat each run with several training seeds; those are not duplicates.
_RUN_KEY = ("experiment", "model", "modality", *SETTING_COLUMNS, "test_condition", "seed")


def make_row(
    *,
    experiment,
    model,
    data,
    test_result,
    test_condition="clean",
    seed=None,
    val_macro_f1=None,
    hparams=None,
    output_dir=None,
):
    """Build a table row from prepared data and an evaluate_partition test result.

    seed is the model's training seed; leave it None for deterministic models.
    """
    if test_result.get("partition") != "test":
        raise ValueError("Only test-partition results belong in the results table.")
    config = data["config"]
    channels = list(config["data"]["channels"])
    position = config["data"]["position"]
    values = {
        "experiment": experiment,
        "model": model,
        "modality": modality_of(channels),
        "position": "calf" if position == "leg" else position,
        "channels": "+".join(channels),
        "window_seconds": config["window"]["duration_seconds"],
        "stride_seconds": config["window"]["stride_seconds"],
        "split_protocol": config["split"]["protocol"],
        "split_seed": config["split"]["seed"],
        "dataset_sha256": data["dataset_sha256"],
        "test_condition": test_condition,
        "seed": seed,
        "val_macro_f1": val_macro_f1,
        "test_accuracy": test_result["accuracy"],
        "test_macro_f1": test_result["macro_f1"],
        "hparams": json.dumps(hparams or {}, sort_keys=True),
        "output_dir": None if output_dir is None else str(output_dir),
    }
    return {column: values[column] for column in COLUMNS}


def _resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def append_result(path, row):
    """Append one row, creating the table with its header if needed."""
    path = _resolve(path)
    if path.exists() and path.stat().st_size:
        with path.open(newline="", encoding="utf-8") as handle:
            header = next(csv.reader(handle))
        if header != list(COLUMNS):
            raise ValueError(f"{path} has different columns than the shared results table.")
        new = False
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = True
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def load_results(path):
    return pd.read_csv(_resolve(path))


def check_comparable(table, vary=()):
    """Raise if rows differ in any setting other than those being varied.

    Also rejects duplicate runs of the same model, setting, and condition.
    """
    for column in SETTING_COLUMNS:
        if column in vary:
            continue
        values = table[column].unique()
        if len(values) > 1:
            raise ValueError(
                f"Rows differ in {column} ({', '.join(map(str, values))}), "
                f"which this comparison does not vary."
            )
    duplicates = table.duplicated(subset=list(_RUN_KEY), keep=False)
    if duplicates.any():
        raise ValueError(f"The table contains {int(duplicates.sum())} duplicate runs.")
