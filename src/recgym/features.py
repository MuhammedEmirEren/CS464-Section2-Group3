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

