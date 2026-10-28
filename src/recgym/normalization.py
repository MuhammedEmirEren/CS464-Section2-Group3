"""Per-channel normalization fitted on training sensor windows."""

import numpy as np

from .config import CHANNELS


def _validate_windows(X, channels):
    channels = tuple(channels)
    if (
        not channels
        or any(channel not in CHANNELS for channel in channels)
        or len(set(channels)) != len(channels)
    ):
        raise ValueError("Channels must be an ordered selection of unique sensor names.")
    X = np.asarray(X)
    if X.ndim != 3 or any(size == 0 for size in X.shape) or X.shape[2] != len(channels):
        raise ValueError("Windows must have nonempty (windows, timesteps, channels) dimensions.")
    if (
        not np.issubdtype(X.dtype, np.number)
        or np.issubdtype(X.dtype, np.complexfloating)
        or not np.isfinite(X).all()
    ):
        raise ValueError("Sensor windows must contain finite real numbers.")
    return X, channels


def fit_normalizer(X_train, channels):
    """Fit population statistics across training windows and timesteps only.

    Overlapping samples contribute once per appearance, matching the feasibility
    notebook. The scale is population std + 1e-6, including for constant channels.
    """
    X_train, channels = _validate_windows(X_train, channels)
    mean = X_train.mean(axis=(0, 1), dtype=np.float64, keepdims=True)
    scale = X_train.std(axis=(0, 1), dtype=np.float64, keepdims=True) + 1e-6
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("Training statistics are not finite.")
    mean.setflags(write=False)
    scale.setflags(write=False)
    return {"channels": channels, "mean": mean, "scale": scale}


def normalize_windows(X, stats, channels):
    """Apply fitted training statistics without refitting or changing inputs.

    Returns a new float32 array. Window count and length may differ from training;
    channel selection and order must match. Values are not clipped.
    """
    X, channels = _validate_windows(X, channels)
    if not isinstance(stats, dict) or set(stats) != {"channels", "mean", "scale"}:
        raise ValueError("Expected statistics returned by fit_normalizer.")
    if tuple(stats["channels"]) != channels:
        raise ValueError("Channel selection and order must match the fitted normalizer.")
    mean = np.asarray(stats["mean"], dtype=np.float64)
    scale = np.asarray(stats["scale"], dtype=np.float64)
    expected_shape = (1, 1, len(channels))
    if mean.shape != expected_shape or scale.shape != expected_shape:
        raise ValueError("Normalizer statistics do not match the selected channels.")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Normalizer statistics must be finite with positive scales.")
    normalized = ((X - mean) / scale).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("Normalized windows exceed the finite float32 range.")
    return normalized
