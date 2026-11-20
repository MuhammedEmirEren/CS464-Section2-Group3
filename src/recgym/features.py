"""
Emir -
This is where i will do feature engineering and extract the features required for the ML model taht we will use 
which is SVM.
"""
from collections.abc import Sequence

import numpy as np

_TIME_FEATURES = (
    "mean",
    "rms",
    "std",
    "median",
    "iqr",
    "peak_to_peak",
)
_FREQ_FEATURES = ("dominant_frequency_hz", "spectral_entropy")
_TRIPLES = (
    (("A_x", "A_y", "A_z"), "A_magnitude"),
    (("G_x", "G_y", "G_z"), "G_magnitude"),
)


def _select_signals(
    X: np.ndarray, channels: list[str], motion: str
) -> tuple[np.ndarray, list[str]]:
    if motion == "axes":
        return X, channels.copy()

    channel_to_index = {name: i for i, name in enumerate(channels)}
    magnitudes: dict[str, np.ndarray] = {}

    for triple, magnitude_name in _TRIPLES:
        present = [name for name in triple if name in channel_to_index]
        if len(present) == 3:
            indices = [channel_to_index[name] for name in triple]
            magnitudes[magnitude_name] = np.linalg.norm(X[:, :, indices], axis=2)
        elif present and motion == "magnitude_only":
            raise ValueError(
                f"motion='magnitude_only' requires the full {triple} "
                f"triple; found only {present}."
            )

    for name in magnitudes:
        if name in channel_to_index:
            raise ValueError(f"Derived signal name collision: {name}")

    if motion == "axes_plus_magnitude":
        if not magnitudes:
            return X, channels.copy()
        extra_signals = [values[:, :, None] for values in magnitudes.values()]
        return np.concatenate([X, *extra_signals], axis=2), channels + list(magnitudes)

    # magnitude_only: replace each full XYZ triple by ONE magnitude signal.
    axis_to_magnitude = {
        axis: magnitude_name
        for triple, magnitude_name in _TRIPLES
        for axis in triple
    }
    kept_arrays: list[np.ndarray] = []
    kept_names: list[str] = []
    added_magnitudes: set[str] = set()

    for i, channel in enumerate(channels):
        magnitude_name = axis_to_magnitude.get(channel)
        if magnitude_name is None:
            kept_arrays.append(X[:, :, i])  # Keep non-XYZ sensors, e.g. C_1
            kept_names.append(channel)
        elif magnitude_name not in added_magnitudes:
            kept_arrays.append(magnitudes[magnitude_name])
            kept_names.append(magnitude_name)
            added_magnitudes.add(magnitude_name)

    return np.stack(kept_arrays, axis=2), kept_names


def _extract_time_features(
    signals: np.ndarray, names: list[str]
) -> tuple[np.ndarray, list[str]]:
    mean = np.mean(signals, axis=1)
    rms = np.sqrt(np.mean(signals**2, axis=1))
    std = np.std(signals, axis=1, ddof=0)
    median = np.median(signals, axis=1)
    q25 = np.percentile(signals, 25, axis=1)
    q75 = np.percentile(signals, 75, axis=1)
    iqr = q75 - q25
    peak_to_peak = np.ptp(signals, axis=1)

    features = np.stack(
        (mean, rms, std, median, iqr, peak_to_peak), axis=-1
    ).reshape(signals.shape[0], len(names) * len(_TIME_FEATURES))
    feature_names = [
        f"{channel}__{feature}"
        for channel in names
        for feature in _TIME_FEATURES
    ]
    return features, feature_names


def _extract_frequency_features(
    signals: np.ndarray, names: list[str], sample_rate_hz: float
) -> tuple[np.ndarray, list[str]]:
    n_windows, n_samples, n_signals = signals.shape
    # A constant offset only affects DC. This also zeros flat signals exactly.
    centered = signals - signals[:, :1, :]

    spectrum = np.fft.rfft(centered, axis=1)[:, 1:, :]
    power = np.abs(spectrum) ** 2
    freqs_hz = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate_hz)[1:]

    dominant_hz = np.zeros((n_windows, n_signals), dtype=np.float64)
    entropy = np.zeros((n_windows, n_signals), dtype=np.float64)
    n_frequency_bins = power.shape[1]

    if n_frequency_bins > 0:
        total_power = power.sum(axis=1)  # (N, S)
        has_power = total_power > 0

        peak_index = np.argmax(power, axis=1)  # (N, S)
        dominant_hz = np.where(has_power, freqs_hz[peak_index], 0.0)

        p = np.divide(
            power,
            total_power[:, None, :],
            out=np.zeros_like(power),
            where=has_power[:, None, :],
        )
        log_p = np.zeros_like(p)
        np.log(p, out=log_p, where=p > 0)
        entropy = -np.sum(p * log_p, axis=1)

        if n_frequency_bins > 1:
            entropy /= np.log(n_frequency_bins)
        else:
            entropy[:] = 0.0
        entropy = np.clip(entropy, 0.0, 1.0)

    features = np.stack((dominant_hz, entropy), axis=-1).reshape(
        n_windows, len(names) * len(_FREQ_FEATURES)
    )
    feature_names = [
        f"{channel}__{feature}"
        for channel in names
        for feature in _FREQ_FEATURES
    ]
    return features, feature_names


def extract_features(
    X_raw: np.ndarray,
    channels: Sequence[str],
    sample_rate_hz: float,
    *,
    feature_set: str = "combined",
    motion: str = "axes",
) -> tuple[np.ndarray, list[str]]:

    if feature_set not in {"time", "frequency", "combined"}:
        raise ValueError("feature_set must be 'time', 'frequency', or 'combined'")
    if motion not in {"axes", "axes_plus_magnitude", "magnitude_only"}:
        raise ValueError(
            "motion must be 'axes', 'axes_plus_magnitude', or 'magnitude_only'"
        )
    if not np.isscalar(sample_rate_hz) or not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be a finite positive number")

    X = np.asarray(X_raw, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError("X_raw must have shape (N, T, C)")
    if X.shape[1] < 1 or X.shape[2] < 1:
        raise ValueError("X_raw must have at least one time sample and channel")
    if not np.all(np.isfinite(X)):
        raise ValueError("X_raw contains NaN or infinity")

    names = list(channels)
    if len(names) != X.shape[2]:
        raise ValueError("Number of channel names must match X_raw.shape[2]")
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Every channel name must be a nonempty string")
    if len(set(names)) != len(names):
        raise ValueError("Channel names must be unique")

    signals, signal_names = _select_signals(X, names, motion)
    feature_blocks: list[np.ndarray] = []
    feature_names: list[str] = []

    if feature_set in ("time", "combined"):
        matrix, labels = _extract_time_features(signals, signal_names)
        feature_blocks.append(matrix)
        feature_names.extend(labels)
    if feature_set in ("frequency", "combined"):
        matrix, labels = _extract_frequency_features(
            signals, signal_names, float(sample_rate_hz)
        )
        feature_blocks.append(matrix)
        feature_names.extend(labels)

    features = np.concatenate(feature_blocks, axis=1)
    if not np.all(np.isfinite(features)):
        raise ValueError("Feature computation produced NaN or infinity")
    return features, feature_names
