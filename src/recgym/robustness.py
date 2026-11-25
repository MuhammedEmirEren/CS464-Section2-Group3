"""Shared clean/noisy/missing-sensor test conditions for every model.

The corruption itself lives in corruption.py. This module only decides which
conditions apply to a given sensor input, so all four models are evaluated
under the same list. Levels and seed match scripts/cnn_experiments.py.

Each condition is (name, kwargs) for
corrupt_partition(data, "test", seed=CORRUPTION_SEED, **kwargs).
"""

from .corruption import SENSOR_GROUPS


NOISE_LEVELS = (0.1, 0.25, 0.5, 1.0)
CORRUPTION_SEED = 0


def evaluation_conditions(channels):
    """Return the clean, noisy, and missing-sensor conditions for these channels.

    A sensor is only dropped when it is present and at least one other
    channel remains, so no condition is rejected by corrupt_partition.
    """
    channels = list(channels)
    conditions = [("clean", {})]
    conditions += [(f"noise_{sigma:g}", {"noise_sigma": sigma}) for sigma in NOISE_LEVELS]
    for group, members in SENSOR_GROUPS.items():
        present = [channel for channel in members if channel in channels]
        if present and len(present) < len(channels):
            conditions.append((f"missing_{group}", {"dropped": present}))
    return conditions
