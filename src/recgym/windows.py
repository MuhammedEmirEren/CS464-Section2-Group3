"""Fixed-length sensor windows within continuous single-activity runs."""

import numpy as np
import pandas as pd

from .config import _sample_count
from .data import select_data
from .labels import encode_labels


def build_windows(frame, config):
    """Return (X, y, metadata) from validated RecGym samples.

    X is float32 with shape (windows, timesteps, channels); y is int64.
    Metadata identifies the recording and original CSV start_row/end_row,
    with an inclusive start and exclusive end. Window IDs are independent
    of channel selection. Short runs and incomplete trailing windows are
    discarded; input rows must retain their original order.
    """
    data, window = config["data"], config["window"]
    if data["sample_rate_hz"] != 20:
        raise ValueError("RecGym windowing uses its native 20 Hz sampling rate.")
    if window["label_policy"] != "homogeneous_runs" or window["incomplete_policy"] != "drop":
        raise ValueError("Windowing requires homogeneous_runs labels and drop incomplete windows.")
    length = _sample_count(
        window["duration_seconds"], data["sample_rate_hz"], "window.duration_seconds"
    )
    stride = _sample_count(
        window["stride_seconds"], data["sample_rate_hz"], "window.stride_seconds"
    )
    channels = list(data["channels"])
    selected = select_data(frame, data["position"], channels)
    row_order = selected["_row_order"]
    if (
        not pd.api.types.is_integer_dtype(row_order.dtype)
        or not row_order.is_unique
        or not row_order.is_monotonic_increasing
        or row_order.lt(0).any()
    ):
        raise ValueError("_row_order must contain unique, increasing, nonnegative integers.")

    rows = row_order.to_numpy(dtype=np.int64)
    values = selected.loc[:, channels].to_numpy(dtype=np.float32)
    keys = ["Subject", "Position", "Session", "Workout"]
    boundary = selected[keys].ne(selected[keys].shift()).any(axis=1).to_numpy(dtype=bool, copy=True)
    boundary[0] = True
    boundary[1:] |= np.diff(rows) != 1
    starts = np.flatnonzero(boundary)
    ends = np.r_[starts[1:], len(selected)]

    windows, records = [], []
    for run_start, run_end in zip(starts, ends):
        row = selected.iloc[run_start]
        subject, position, session = int(row["Subject"]), str(row["Position"]), int(row["Session"])
        label = str(row["Workout"])
        for start in range(run_start, run_end - length + 1, stride):
            end = start + length
            source_start, source_end = int(rows[start]), int(rows[end - 1]) + 1
            window_id = f"{subject}:{position}:{session}:{source_start}:{source_end}"
            windows.append(values[start:end])
            records.append(
                (window_id, subject, position, session, label, source_start, source_end)
            )

    if not windows:
        raise ValueError(f"No complete {length}-sample windows for placement {data['position']!r}.")
    metadata = pd.DataFrame.from_records(
        records,
        columns=["window_id", "Subject", "Position", "Session", "Workout", "start_row", "end_row"],
    )
    X = np.stack(windows)
    y = encode_labels(metadata["Workout"].to_numpy())
    return X, y, metadata
