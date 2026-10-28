"""Participant-disjoint train, validation, and test partitions."""

from itertools import combinations

from .config import PARTITIONS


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
