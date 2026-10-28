"""Load RecGym samples without changing their temporal order or scaling."""

import numpy as np
import pandas as pd

from .config import CHANNELS
from .labels import CLASSES


METADATA = ("Subject", "Position", "Session", "Workout")


def _reject_rows(invalid, message):
    rows = np.flatnonzero(np.asarray(invalid))
    if rows.size:
        raise ValueError(f"{message}; zero-based source rows: {rows[:5].tolist()}.")


def load_dataset(path):
    """Load and validate all placements and channels, retaining literal Null.

    Returns metadata, seven float32 sensor columns, fixed label_id values, and
    _row_order (the original zero-based CSV data row). No rows are dropped,
    sorted, deduplicated, or normalized.
    """
    dtypes = {column: "string" for column in METADATA}
    dtypes.update({channel: "float32" for channel in CHANNELS})
    frame = pd.read_csv(
        path,
        dtype=dtypes,
        keep_default_na=False,
        skip_blank_lines=False,
        low_memory=False,
    )
    frame.columns = frame.columns.str.strip()
    required = set(METADATA) | set(CHANNELS)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Required RecGym columns missing: {sorted(missing)}.")
    if frame.columns.duplicated().any():
        raise ValueError("RecGym contains duplicate column names.")
    if frame.empty:
        raise ValueError("RecGym contains no samples.")

    frame = frame.loc[:, [*METADATA, *CHANNELS]]
    frame["_row_order"] = np.arange(len(frame), dtype=np.int64)
    for column in METADATA:
        frame[column] = frame[column].astype("string").str.strip()

    for column, maximum in (("Subject", 10), ("Session", 5)):
        values = pd.to_numeric(frame[column], errors="coerce")
        _reject_rows(
            ~values.isin(range(1, maximum + 1)),
            f"{column} must be an integer from 1 to {maximum}",
        )
        frame[column] = values.astype(np.int8)

    frame["Position"] = frame["Position"].replace({"calf": "leg"})
    _reject_rows(
        ~frame["Position"].isin(("wrist", "pocket", "leg")),
        "Unrecognized or missing sensor placement",
    )
    _reject_rows(
        ~frame["Workout"].isin(CLASSES),
        "Unrecognized or missing activity label",
    )

    for channel in CHANNELS:
        values = pd.to_numeric(frame[channel], errors="coerce").to_numpy(dtype=np.float32)
        _reject_rows(~np.isfinite(values), f"{channel} contains invalid sensor values")
        frame[channel] = values

    frame["Position"] = frame["Position"].astype("category")
    frame["Workout"] = pd.Categorical(frame["Workout"], categories=CLASSES, ordered=True)
    frame["label_id"] = frame["Workout"].cat.codes
    return frame


def select_data(frame, position, channels=CHANNELS):
    """Select one placement and ordered sensor channels, retaining metadata.

    Model inputs must use only the requested channels; participant/session IDs,
    activity labels, and _row_order remain metadata.
    """
    position = "leg" if position == "calf" else position
    if position not in ("wrist", "pocket", "leg"):
        raise ValueError("Position must be wrist, pocket, leg, or calf.")
    channels = list(channels)
    if (
        not channels
        or any(channel not in CHANNELS for channel in channels)
        or len(set(channels)) != len(channels)
    ):
        raise ValueError("Channels must be a nonempty selection of unique sensor names.")

    mask = frame["Position"].eq(position)
    if not mask.any():
        raise ValueError(f"No samples found for placement {position!r}.")
    columns = [*METADATA, "_row_order", "label_id", *channels]
    return frame.loc[mask, columns].copy()
