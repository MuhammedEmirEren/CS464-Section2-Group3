"""Shared data preparation and evaluation entry points for all model owners."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PARTITIONS, ROOT, load_config
from .data import load_dataset, select_data
from .evaluation import evaluate_predictions
from .labels import CLASSES, decode_labels
from .normalization import fit_normalizer, normalize_windows
from .splits import split_by_subject, split_random_windows
from .windows import build_windows


def _config_record(config):
    record = deepcopy(config)
    record["window"].pop("length_samples", None)
    record["window"].pop("stride_samples", None)
    path = Path(record["data"]["path"])
    try:
        path = path.relative_to(ROOT)
    except ValueError:
        pass
    record["data"]["path"] = path.as_posix()
    return record


def prepare_data(config=None, *, reference_dir=None):
    """Prepare identical raw/normalized partition structures for either protocol.

    Accepts a configuration path or dictionary. With reference_dir, verify the
    dataset, effective settings, regenerated assignments, and training statistics
    against a saved preparation, then reuse its statistics. No files are written.
    """
    reference = None
    if reference_dir is not None:
        reference_dir = Path(reference_dir)
        if not reference_dir.is_absolute():
            reference_dir = ROOT / reference_dir
        reference = json.loads((reference_dir / "preparation.json").read_text(encoding="utf-8"))
        if config is None:
            config = reference["config"]
    config = load_config(config)
    channels = tuple(config["data"]["channels"])

    if reference is not None:
        actual, expected = _config_record(config), deepcopy(reference["config"])
        actual["data"].pop("path")
        expected["data"].pop("path")
        if actual != expected or tuple(reference["classes"]) != CLASSES:
            raise ValueError("Saved preparation has different experiment settings or class ordering.")
    with Path(config["data"]["path"]).open("rb") as handle:
        dataset_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    if reference is not None and dataset_sha256 != reference["dataset_sha256"]:
        raise ValueError("The dataset does not match the saved preparation.")

    frame = load_dataset(config["data"]["path"])
    if config["split"]["protocol"] == "subject_independent":
        raw_parts = split_by_subject(
            select_data(frame, config["data"]["position"], channels),
            config["split"]["subjects"],
        )
        parts = {name: build_windows(samples, config) for name, samples in raw_parts.items()}
        del raw_parts
    else:
        X, y, metadata = build_windows(frame, config)
        parts = split_random_windows(X, y, metadata, config["split"])
        del X, y, metadata
    del frame

    training_labels = set(parts["train"][1].tolist())
    for name in PARTITIONS:
        X_raw, y, metadata = parts[name]
        unseen = set(y.tolist()) - training_labels
        if unseen:
            labels = decode_labels(np.asarray(sorted(unseen), dtype=np.int64)).tolist()
            raise ValueError(f"Activities in {name} absent from training after windowing: {labels}.")
        if config["split"]["protocol"] == "subject_independent":
            expected = set(config["split"]["subjects"][name])
            observed = set(metadata["Subject"].unique().tolist())
            if observed != expected:
                raise ValueError(f"Window settings removed participants from {name}: {sorted(expected - observed)}.")
        parts[name] = (X_raw, y, metadata.assign(partition=name))

    assignments = pd.concat(
        [parts[name][2][["window_id", "partition"]] for name in PARTITIONS], ignore_index=True
    ).sort_values("window_id").reset_index(drop=True)
    if not assignments["window_id"].is_unique:
        raise ValueError("A window is assigned to more than one partition.")
    normalizer = fit_normalizer(parts["train"][0], channels)

    if reference is not None:
        saved = pd.read_csv(
            reference_dir / "assignments.csv",
            usecols=["window_id", "partition"],
            dtype=str,
            keep_default_na=False,
        ).sort_values("window_id")
        if not np.array_equal(
            assignments.to_numpy(dtype=str), saved[["window_id", "partition"]].to_numpy(dtype=str)
        ):
            raise ValueError("Regenerated window assignments differ from the saved preparation.")
        saved_stats = reference["normalizer"]
        if tuple(saved_stats["channels"]) != channels:
            raise ValueError("Saved normalization channel order differs.")
        restored = {"channels": channels}
        for name in ("mean", "scale"):
            values = np.asarray(saved_stats[name], dtype=np.float64)
            if values.shape != normalizer[name].shape or not np.allclose(
                values, normalizer[name], rtol=1e-12, atol=1e-12
            ):
                raise ValueError("Saved normalization statistics differ from the training data.")
            values.setflags(write=False)
            restored[name] = values
        normalizer = restored

    prepared = {
        name: {
            "X_raw": parts[name][0],
            "X": normalize_windows(parts[name][0], normalizer, channels),
            "y": parts[name][1],
            "metadata": parts[name][2],
        }
        for name in PARTITIONS
    }
    prepared.update(
        config=config,
        classes=CLASSES,
        channels=channels,
        normalizer=normalizer,
        dataset_sha256=dataset_sha256,
        assignments=assignments,
        class_support=pd.DataFrame(
            {"activity": CLASSES, **{
                name: np.bincount(parts[name][1], minlength=len(CLASSES))
                for name in PARTITIONS
            }},
            index=pd.Index(range(len(CLASSES)), name="label_id"),
        ),
    )
    return prepared


def save_preparation(data, directory):
    """Save settings/statistics and window membership, without sensor arrays.

    Relative output paths resolve from the project root. Existing records are
    never overwritten; use prepare_data(reference_dir=...) to verify and reuse.
    """
    directory = Path(directory)
    if not directory.is_absolute():
        directory = ROOT / directory
    if any((directory / name).exists() for name in ("preparation.json", "assignments.csv")):
        raise FileExistsError("A preparation record already exists in this directory.")
    stats = data["normalizer"]
    record = {
        "config": _config_record(data["config"]),
        "dataset_sha256": data["dataset_sha256"],
        "classes": list(data["classes"]),
        "normalizer": {
            "channels": list(stats["channels"]),
            "mean": stats["mean"].tolist(),
            "scale": stats["scale"].tolist(),
        },
    }
    text = json.dumps(record, indent=2, allow_nan=False) + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "preparation.json").write_text(text, encoding="utf-8")
    data["assignments"].to_csv(directory / "assignments.csv", index=False)
    return directory


def evaluate_partition(data, y_pred, partition="validation"):
    """Evaluate model predictions in the prepared partition's window order."""
    if partition not in PARTITIONS:
        raise ValueError("Partition must be train, validation, or test.")
    selected = data[partition]
    result = evaluate_predictions(
        selected["y"], y_pred, window_ids=selected["metadata"]["window_id"].to_numpy()
    )
    result.update(
        partition=partition,
        config=_config_record(data["config"]),
        dataset_sha256=data["dataset_sha256"],
    )
    return result
