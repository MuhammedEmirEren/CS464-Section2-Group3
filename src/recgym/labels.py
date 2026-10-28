"""Fixed activity IDs shared by all RecGym models and metrics."""

import numpy as np


CLASSES = (
    "Adductor",
    "ArmCurl",
    "BenchPress",
    "LegCurl",
    "LegPress",
    "Null",
    "Riding",
    "RopeSkipping",
    "Running",
    "Squat",
    "StairClimber",
    "Walking",
)
LABEL_TO_ID = {label: index for index, label in enumerate(CLASSES)}


def encode_labels(labels):
    """Convert a one-dimensional sequence of activity names to integer IDs."""
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("Activity labels must be one-dimensional.")
    try:
        return np.fromiter(
            (LABEL_TO_ID[label] for label in labels),
            dtype=np.int64,
            count=len(labels),
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Unknown activity label: {error.args[0]!r}.") from error


def decode_labels(ids):
    """Convert integer IDs back to activity names; reject invalid IDs."""
    ids = np.asarray(ids)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Activity IDs must be a one-dimensional integer array.")
    if np.any(ids < 0) or np.any(ids >= len(CLASSES)):
        raise ValueError(f"Activity IDs must be between 0 and {len(CLASSES) - 1}.")
    return np.asarray(CLASSES)[ids]
