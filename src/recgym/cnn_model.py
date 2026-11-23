"""1D convolutional classifier for normalized RecGym sensor windows.

Input has the same layout as the recurrent models: (batch, timesteps, channels).
The number of channels comes from the prepared data, and global average pooling
over time makes the classifier independent of the window length, so sensor,
placement, and window-length experiments need no architecture edits.
"""

import torch
import torch.nn as nn


class CNN1DClassifier(nn.Module):
    """Stacked Conv1d blocks -> global average pooling -> linear classifier.

    Each block is Conv1d (same padding) -> BatchNorm -> ReLU -> optional
    MaxPool(2). filters sets both the depth (number of blocks) and the width
    of each block, e.g. (64, 128, 128) is three blocks.
    """

    def __init__(
        self,
        in_channels,
        num_classes,
        filters=(64, 128, 128),
        kernel_size=5,
        dropout=0.3,
        pool=True,
    ):
        super().__init__()
        if type(in_channels) is not int or in_channels < 1:
            raise ValueError("in_channels must be a positive integer.")
        if type(num_classes) is not int or num_classes < 2:
            raise ValueError("num_classes must be an integer of at least 2.")
        filters = tuple(filters)
        if not filters or any(type(f) is not int or f < 1 for f in filters):
            raise ValueError("filters must be a nonempty sequence of positive integers.")
        if type(kernel_size) is not int or kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")
        if type(dropout) not in (int, float) or not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1).")

        # Saved with checkpoints so the exact model can be rebuilt.
        self.hparams = {
            "in_channels": in_channels,
            "num_classes": num_classes,
            "filters": list(filters),
            "kernel_size": kernel_size,
            "dropout": float(dropout),
            "pool": bool(pool),
        }

        blocks = []
        previous = in_channels
        for width in filters:
            blocks += [
                nn.Conv1d(previous, width, kernel_size, padding=kernel_size // 2, bias=False),
                nn.BatchNorm1d(width),
                nn.ReLU(inplace=True),
            ]
            if pool:
                # ceil_mode keeps at least one timestep even for very short windows.
                blocks.append(nn.MaxPool1d(2, ceil_mode=True))
            previous = width
        self.features = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(previous, num_classes)

    def forward(self, x):
        # x: (batch, timesteps, channels) -> Conv1d expects (batch, channels, timesteps)
        if x.ndim != 3 or x.shape[2] != self.hparams["in_channels"]:
            raise ValueError(
                f"Expected (batch, timesteps, {self.hparams['in_channels']}) input, got {tuple(x.shape)}."
            )
        x = self.features(x.transpose(1, 2))   # (batch, filters[-1], reduced timesteps)
        x = x.mean(dim=2)                      # global average pool -> (batch, filters[-1])
        return self.classifier(self.dropout(x))  # (batch, num_classes) logits


def build_cnn(data, **hparams):
    """Create a CNN sized for prepared data (its channels and the fixed classes)."""
    return CNN1DClassifier(len(data["channels"]), len(data["classes"]), **hparams)
