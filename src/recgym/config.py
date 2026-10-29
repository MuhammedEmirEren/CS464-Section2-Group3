"""Load the shared RecGym experiment settings."""

import math
from copy import deepcopy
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


def _validate_random_window(split):
    settings = split.get("random_window")
    if not isinstance(settings, dict) or set(settings) != {"fractions", "overlap_policy"}:
        raise ValueError("random_window must contain fractions and overlap_policy.")
    fractions = settings["fractions"]
    if not isinstance(fractions, dict) or set(fractions) != set(PARTITIONS):
        raise ValueError("Random-window fractions must contain train, validation, and test.")
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1
        for value in fractions.values()
    ):
        raise ValueError("Random-window fractions must be finite numbers between 0 and 1.")
    if not math.isclose(sum(fractions.values()), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Random-window fractions must sum to 1.")
    if type(split["seed"]) is not int or not 0 <= split["seed"] < 2**32:
        raise ValueError("split.seed must be an integer between 0 and 2**32 - 1.")
    if settings["overlap_policy"] != "reject":
        raise ValueError("The random-window comparison requires non-overlapping windows.")

def validate_config(config):
    """Validate a copy, resolving paths and recomputing derived sample counts."""
    config = deepcopy(config)
    if isinstance(config, dict) and isinstance(config.get("window"), dict):
        config["window"].pop("length_samples", None)
        config["window"].pop("stride_samples", None)
    fields = {
        "data": {"path", "sample_rate_hz", "position", "channels"},
        "window": {"duration_seconds", "stride_seconds", "label_policy", "incomplete_policy"},
        "split": {"protocol", "seed", "subjects"},
    }
    if not isinstance(config, dict) or set(config) != set(fields):
        raise ValueError("Configuration must contain exactly: data, window, split.")
    for section, expected in fields.items():
        values = config[section]
        if section == "split" and isinstance(values, dict) and "random_window" in values:
            expected = expected | {"random_window"}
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

    if split["protocol"] not in ("subject_independent", "random_window"):
        raise ValueError("split.protocol must be subject_independent or random_window.")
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

    if "random_window" in split or split["protocol"] == "random_window":
        _validate_random_window(split)
    if split["protocol"] == "random_window" and window["stride_samples"] < window["length_samples"]:
        raise ValueError("Random-window splitting requires stride >= duration to avoid shared samples.")

    data["path"] = str((ROOT / data["path"]).resolve())
    return config


def load_config(path=None):
    """Load a YAML path or validate a configuration dictionary."""
    if isinstance(path, dict):
        return validate_config(path)
    path = ROOT / "configs" / "baseline.yaml" if path is None else Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with path.open(encoding="utf-8") as handle:
        return validate_config(yaml.safe_load(handle))
