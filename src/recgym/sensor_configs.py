"""Sensor modality and placement presets for the cross-model experiments."""

from copy import deepcopy

from .config import load_config


ACC = ["A_x", "A_y", "A_z"]
GYRO = ["G_x", "G_y", "G_z"]
CAP = ["C_1"]

# The five sensor inputs promised in the proposal, in the shared channel order.
MODALITIES = {
    "acc": ACC,
    "gyro": GYRO,
    "cap": CAP,
    "imu": ACC + GYRO,
    "combined": ACC + GYRO + CAP,
}
POSITIONS = ("wrist", "pocket", "calf")


def make_config(
    base,
    *,
    position=None,
    modality=None,
    window_seconds=None,
    stride_seconds=None,
    protocol=None,
):
    """Return a validated copy of a base config with the requested settings.

    base is a YAML path or a configuration dictionary; it is never modified.
    Settings left as None keep the base value.
    """
    config = deepcopy(load_config(base))
    if position is not None:
        config["data"]["position"] = position
    if modality is not None:
        if modality not in MODALITIES:
            raise ValueError(
                f"Unknown modality {modality!r}; choose from {', '.join(MODALITIES)}."
            )
        config["data"]["channels"] = list(MODALITIES[modality])
    if window_seconds is not None:
        config["window"]["duration_seconds"] = window_seconds
    if stride_seconds is not None:
        config["window"]["stride_seconds"] = stride_seconds
    if protocol is not None:
        config["split"]["protocol"] = protocol
    return load_config(config)


def modality_of(channels):
    """Name the modality whose channels match exactly, or return 'custom'."""
    channels = list(channels)
    for name, members in MODALITIES.items():
        if channels == members:
            return name
    return "custom"
