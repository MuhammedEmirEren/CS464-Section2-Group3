"""Load the shared RecGym experiment settings."""

import math
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
CHANNELS = ("A_x", "A_y", "A_z", "G_x", "G_y", "G_z", "C_1")
PARTITIONS = ("train", "validation", "test")


def _sample_count(seconds, rate, name):
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{name} must be a positive, finite number.")
    samples = seconds * rate
    if not math.isfinite(samples) or samples < 1:
        raise ValueError(f"{name} must contain at least one sample.")
    count = round(samples)
    if not math.isclose(samples, count, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"{name} must correspond to a whole number of samples.")
    return count


def load_config(path=None):
    """Read YAML; resolve paths from the repository root and validate settings."""
    path = ROOT / "configs" / "baseline.yaml" if path is None else Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    fields = {
        "data": {"path", "sample_rate_hz", "position", "channels"},
        "window": {"duration_seconds", "stride_seconds", "label_policy", "incomplete_policy"},
        "split": {"protocol", "seed", "subjects"},
    }
    if not isinstance(config, dict) or set(config) != set(fields):
        raise ValueError("Configuration must contain exactly: data, window, split.")
    for section, expected in fields.items():
        values = config[section]
        if not isinstance(values, dict) or set(values) != expected:
            raise ValueError(f"{section} must contain exactly: {', '.join(sorted(expected))}.")

    data, window, split = config["data"], config["window"], config["split"]
    if not isinstance(data["path"], str) or not data["path"].strip():
        raise ValueError("data.path must be a nonempty path string.")
    if type(data["sample_rate_hz"]) not in (int, float) or data["sample_rate_hz"] != 20:
        raise ValueError("RecGym uses 20 Hz; resampling is not implemented.")
    if data["position"] == "calf":
        data["position"] = "leg"
    if data["position"] not in ("wrist", "pocket", "leg"):
        raise ValueError("data.position must be wrist, pocket, leg, or calf.")
    channels = data["channels"]
    if not isinstance(channels, list) or not channels:
        raise ValueError("data.channels must be a nonempty list.")
    if any(channel not in CHANNELS for channel in channels) or len(set(channels)) != len(channels):
        raise ValueError("data.channels must contain unique, supported sensor channels.")

    window["length_samples"] = _sample_count(
        window["duration_seconds"], data["sample_rate_hz"], "window.duration_seconds"
    )
    window["stride_samples"] = _sample_count(
        window["stride_seconds"], data["sample_rate_hz"], "window.stride_seconds"
    )
    if window["label_policy"] != "homogeneous_runs":
        raise ValueError("Only windows generated within homogeneous activity runs are supported.")
    if window["incomplete_policy"] != "drop":
        raise ValueError("Only dropping incomplete windows is supported.")

    if split["protocol"] != "subject_independent":
        raise ValueError("Only the subject_independent protocol is configured at this stage.")
    if type(split["seed"]) is not int or not 0 <= split["seed"] < 2**32:
        raise ValueError("split.seed must be an integer between 0 and 2**32 - 1.")
    subjects = split["subjects"]
    if not isinstance(subjects, dict) or set(subjects) != set(PARTITIONS):
        raise ValueError("split.subjects must contain train, validation, and test.")
    for name, ids in subjects.items():
        if not isinstance(ids, list) or not ids or any(type(value) is not int for value in ids):
            raise ValueError(f"split.subjects.{name} must be a nonempty list of integer IDs.")
    ids = [value for name in PARTITIONS for value in subjects[name]]
    if len(ids) != 10 or set(ids) != set(range(1, 11)):
        raise ValueError("Assign each RecGym participant (1-10) to exactly one partition.")

    data["path"] = str((ROOT / data["path"]).resolve())
    return config