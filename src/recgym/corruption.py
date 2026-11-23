"""Test-time sensor corruption for robustness evaluation of every model.

These are NOT training augmentations (see augmentation.py). They simulate a
degraded deployment: noisy sensors or missing sensor channels. They are
deterministic for a given seed and operate on prepared NumPy partitions, so
every model (SVM, CNN, LSTM, GRU) can be evaluated on identical corrupted data.

Corruption is defined in normalized units (training standard deviations), so
noise of sigma=0.5 is equally severe for each channel. corrupt_partition()
keeps the normalized X and the raw X_raw consistent, so feature-based models
receive the same corruption as the deep models.
"""

import math

import numpy as np

from .config import PARTITIONS


SENSOR_GROUPS = {
    "accelerometer": ("A_x", "A_y", "A_z"),
    "gyroscope": ("G_x", "G_y", "G_z"),
    "capacitance": ("C_1",),
}


def _check_windows(X):
    X = np.asarray(X)
    if X.ndim != 3 or not np.issubdtype(X.dtype, np.floating):
        raise ValueError("Corruption expects float windows shaped (windows, timesteps, channels).")
    return X


def resolve_channels(names, channels):
    """Expand sensor-group names (e.g. "gyroscope") and return channel indices.

    Returns (indices, channel_names). Channels absent from the current input
    are rejected, so a condition cannot silently become "clean".
    """
    if isinstance(names, str):
        names = [names]
    channels = tuple(channels)
    expanded = []
    for name in names:
        for channel in SENSOR_GROUPS.get(name, (name,)):
            if channel not in channels:
                raise ValueError(f"Cannot drop {channel!r}; input channels are {list(channels)}.")
            if channel not in expanded:
                expanded.append(channel)
    return [channels.index(channel) for channel in expanded], expanded


def add_sensor_noise(X, sigma, seed=0):
    """Return a float32 copy of normalized windows plus N(0, sigma^2) noise."""
    X = _check_windows(X)
    if type(sigma) not in (int, float) or not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Noise sigma must be a nonnegative finite number.")
    rng = np.random.default_rng(seed)
    return (X + sigma * rng.standard_normal(X.shape)).astype(np.float32)


def drop_channels(X, channels, dropped):
    """Return a float32 copy with the dropped channels set to 0 (= training mean).

    channels gives the current channel order; dropped lists channel or group
    names. At least one channel must remain.
    """
    X = _check_windows(X)
    if X.shape[2] != len(channels):
        raise ValueError("Channel names do not match the window channel dimension.")
    indices, _ = resolve_channels(dropped, channels)
    if len(indices) == len(channels):
        raise ValueError("Cannot drop every channel.")
    X = X.astype(np.float32, copy=True)
    X[:, :, indices] = 0.0
    return X


def corrupt_partition(data, partition="test", *, noise_sigma=0.0, dropped=(), seed=0):
    """Return a copy of prepared data with one partition corrupted.

    Noise is added first, then dropped channels are set exactly to the
    training mean (a missing sensor reports nothing, not noise). The other
    partitions, labels, metadata, and window order are unchanged, so
    evaluate_partition(corrupted, y_pred, partition) works as usual.
    The corruption settings are recorded under corrupted["corruption"].
    """
    if partition not in PARTITIONS:
        raise ValueError("Partition must be train, validation, or test.")
    channels = data["channels"]
    X = data[partition]["X"]
    if noise_sigma:
        X = add_sensor_noise(X, noise_sigma, seed=seed)
    dropped_names = []
    if dropped:
        _, dropped_names = resolve_channels(dropped, channels)
        X = drop_channels(X, channels, dropped_names)
    if noise_sigma or dropped_names:
        stats = data["normalizer"]
        X_raw = X.astype(np.float64) * np.asarray(stats["scale"]) + np.asarray(stats["mean"])
    else:  # clean condition: keep the original arrays exactly
        X_raw = data[partition]["X_raw"]

    corrupted = dict(data)
    corrupted[partition] = {**data[partition], "X": X, "X_raw": X_raw}
    corrupted["corruption"] = {
        "partition": partition,
        "noise_sigma": float(noise_sigma),
        "dropped_channels": dropped_names,
        "seed": seed,
    }
    return corrupted
