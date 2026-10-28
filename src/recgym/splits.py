"""Participant-disjoint train, validation, and test partitions."""

from itertools import combinations

import numpy as np
from sklearn.model_selection import train_test_split

from .config import PARTITIONS, _validate_random_window
from .labels import encode_labels


def split_by_subject(frame, subjects):
    """Split validated samples using the explicit participant assignments.

    Returns train/validation/test DataFrames with their original indices and
    row order. Every configured participant must be present, and every input
    participant must be assigned. No rows are shuffled or removed.
    """
    missing_columns = {"Subject", "Workout"} - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Required split columns missing: {sorted(missing_columns)}.")
    if not isinstance(subjects, dict) or set(subjects) != set(PARTITIONS):
        raise ValueError("Subject assignments must contain train, validation, and test.")

    assigned = {}
    for name in PARTITIONS:
        ids = subjects[name]
        if not isinstance(ids, list) or not ids or any(type(value) is not int for value in ids):
            raise ValueError(f"{name} must have a nonempty list of integer participant IDs.")
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate participant IDs in {name}.")
        assigned[name] = set(ids)

    for left, right in combinations(PARTITIONS, 2):
        overlap = assigned[left] & assigned[right]
        if overlap:
            raise ValueError(f"Participant overlap between {left} and {right}: {sorted(overlap)}.")

    observed = set(frame["Subject"].unique().tolist())
    configured = set().union(*assigned.values())
    absent = configured - observed
    unassigned = observed - configured
    if absent or unassigned:
        raise ValueError(
            f"Participant assignments do not match the data. "
            f"Missing from data: {sorted(absent)}; unassigned: {sorted(unassigned)}."
        )

    partitions = {}
    for name in PARTITIONS:
        partition = frame.loc[frame["Subject"].isin(assigned[name])].copy()
        if partition.empty:
            raise ValueError(f"The {name} partition contains no samples.")
        partitions[name] = partition

    training_labels = set(partitions["train"]["Workout"].unique())
    for name in ("validation", "test"):
        unseen = set(partitions[name]["Workout"].unique()) - training_labels
        if unseen:
            raise ValueError(f"Activities in {name} absent from training: {sorted(unseen)}.")

    return partitions

def split_random_windows(X, y, metadata, settings):
    """Return train/validation/test (X, y, metadata) tuples, stratified by class.

    Assignments use sorted window IDs and the configured seed. Membership is
    independent of input order, while each output preserves the input's order.
    Metadata retains its index and gains a partition column for saving/reusing
    assignments. Participants may appear in more than one partition.
    """
    _validate_random_window(settings)
    X, y = np.asarray(X), np.asarray(y)
    if X.ndim != 3 or y.ndim != 1 or len(X) != len(y) or len(y) != len(metadata) or not len(y):
        raise ValueError("X, y, and metadata must contain the same nonzero number of windows.")
    required = {"window_id", "Subject", "Position", "Session", "Workout", "start_row", "end_row"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"Required window metadata missing: {sorted(missing)}.")
    if metadata["window_id"].isna().any() or not metadata["window_id"].is_unique:
        raise ValueError("Window IDs must be present and unique.")
    if not np.issubdtype(y.dtype, np.integer) or not np.array_equal(
        y, encode_labels(metadata["Workout"].to_numpy())
    ):
        raise ValueError("Encoded labels must match the activity labels in metadata.")
    if any(not np.issubdtype(metadata[column].dtype, np.integer) for column in ("start_row", "end_row")):
        raise ValueError("Window source bounds must be integers.")
    if metadata["start_row"].lt(0).any() or metadata["end_row"].sub(metadata["start_row"]).ne(X.shape[1]).any():
        raise ValueError("Window source bounds must match the sensor sequence length.")

    keys = ["Subject", "Position", "Session"]
    for recording, group in metadata.groupby(keys, sort=False, observed=True):
        ordered = group.sort_values("start_row")
        starts, ends = ordered["start_row"].to_numpy(), ordered["end_row"].to_numpy()
        if np.any(starts[1:] < np.maximum.accumulate(ends)[:-1]):
            raise ValueError(f"Overlapping source samples in recording {recording}; use non-overlapping windows.")

    fractions = settings["random_window"]["fractions"]
    order = np.argsort(metadata["window_id"].to_numpy(dtype=str), kind="stable")
    held_fraction = fractions["validation"] + fractions["test"]
    try:
        train, held = train_test_split(
            order, test_size=held_fraction, stratify=y[order], random_state=settings["seed"]
        )
        validation, test = train_test_split(
            held,
            test_size=fractions["test"] / held_fraction,
            stratify=y[held],
            random_state=settings["seed"],
        )
    except ValueError as error:
        raise ValueError(f"Cannot form the requested stratified window split: {error}") from error

    partitions = {}
    training_labels = set(y[train])
    for name, indices in zip(PARTITIONS, (train, validation, test)):
        indices = np.sort(indices)
        unseen = set(y[indices]) - training_labels
        if unseen:
            raise ValueError(f"Activities in {name} absent from training: {sorted(unseen)}.")
        part_metadata = metadata.iloc[indices].copy()
        part_metadata["partition"] = name
        partitions[name] = (X[indices], y[indices], part_metadata)
    return partitions
