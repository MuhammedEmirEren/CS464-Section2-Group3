"""Training-time augmentation for the deep models (CNN, LSTM, GRU).

These transforms create random variations of TRAINING batches only, to test
whether they improve generalization. They are deliberately separate from the
fixed, reproducible test-time corruptions used for robustness evaluation.

Every function takes a float tensor of shape (batch, timesteps, channels),
returns a new tensor of the same shape, and never modifies its input.
Inputs are expected to be normalized windows (data[...]["X"]), so strengths
are expressed in training standard deviations and 0 is the training mean.
"""

import math

import torch


def _uniform(shape, x, generator):
    """Random U(0, 1) values on the generator's device, moved to x's device."""
    device = generator.device if generator is not None else x.device
    return torch.rand(shape, generator=generator, device=device).to(x.device)


def _normal(shape, x, generator):
    device = generator.device if generator is not None else x.device
    return torch.randn(shape, generator=generator, device=device).to(x.device, x.dtype)


def _selected(x, p, generator):
    """Boolean (batch,) mask choosing which windows receive an augmentation."""
    return _uniform((x.shape[0],), x, generator) < p


def _check_batch(x):
    if not isinstance(x, torch.Tensor) or x.ndim != 3 or not x.is_floating_point():
        raise ValueError("Augmentation expects a float tensor shaped (batch, timesteps, channels).")


def _check_probability(p):
    if type(p) not in (int, float) or not 0 <= p <= 1:
        raise ValueError("Augmentation probability p must be between 0 and 1.")


def gaussian_noise(x, sigma=0.05, p=1.0, generator=None):
    """Add independent N(0, sigma^2) noise to every sample of selected windows."""
    _check_batch(x)
    _check_probability(p)
    if type(sigma) not in (int, float) or not math.isfinite(sigma) or sigma < 0:
        raise ValueError("gaussian_noise sigma must be a nonnegative finite number.")
    mask = _selected(x, p, generator).view(-1, 1, 1)
    return x + mask * sigma * _normal(x.shape, x, generator)


def jitter(x, max_shift=2, p=1.0, generator=None):
    """Shift selected windows in time by a random integer in [-max_shift, max_shift].

    Simulates small timing/segmentation misalignment. Edges are padded by
    repeating the first/last sample, so no values wrap around the window.
    """
    _check_batch(x)
    _check_probability(p)
    timesteps = x.shape[1]
    if type(max_shift) is not int or not 0 <= max_shift < timesteps:
        raise ValueError("jitter max_shift must be an integer in [0, timesteps).")
    if max_shift == 0:
        return x.clone()
    shifts = (_uniform((x.shape[0],), x, generator) * (2 * max_shift + 1)).floor().long() - max_shift
    shifts = torch.where(_selected(x, p, generator), shifts, torch.zeros_like(shifts))
    # Output step t reads input step t - shift, clamped to the window edges.
    source = torch.arange(timesteps, device=x.device).view(1, -1) - shifts.view(-1, 1)
    source = source.clamp_(0, timesteps - 1)
    return torch.gather(x, 1, source.unsqueeze(-1).expand(-1, -1, x.shape[2]))


def amplitude_scaling(x, sigma=0.1, p=1.0, generator=None):
    """Multiply each channel of selected windows by its own N(1, sigma^2) factor."""
    _check_batch(x)
    _check_probability(p)
    if type(sigma) not in (int, float) or not math.isfinite(sigma) or sigma < 0:
        raise ValueError("amplitude_scaling sigma must be a nonnegative finite number.")
    factors = 1 + sigma * _normal((x.shape[0], 1, x.shape[2]), x, generator)
    mask = _selected(x, p, generator).view(-1, 1, 1)
    return torch.where(mask, x * factors, x)


def channel_dropout(x, rate=0.2, p=1.0, generator=None):
    """Zero (= training mean) each channel of selected windows with probability rate.

    At least one channel is always kept, so no window becomes entirely blank.
    """
    _check_batch(x)
    _check_probability(p)
    if type(rate) not in (int, float) or not 0 <= rate < 1:
        raise ValueError("channel_dropout rate must be in [0, 1).")
    batch, _, channels = x.shape
    drop = _uniform((batch, channels), x, generator) < rate
    # If every channel was dropped, keep one randomly chosen channel.
    all_dropped = drop.all(dim=1)
    if all_dropped.any():
        keep = (_uniform((batch,), x, generator) * channels).floor().long().clamp_(max=channels - 1)
        drop[all_dropped, keep[all_dropped]] = False
    drop &= _selected(x, p, generator).view(-1, 1)
    return x.masked_fill(drop.unsqueeze(1), 0.0)


# Fixed application order (name -> function, default parameters): timing shift,
# per-channel gain, missing channels, then additive noise last. Noise after
# dropout means a dropped channel reads as noise around the mean, like a
# disconnected but noisy sensor.
AUGMENTATIONS = {
    "jitter": (jitter, {"max_shift": 2, "p": 0.5}),
    "amplitude_scaling": (amplitude_scaling, {"sigma": 0.1, "p": 0.5}),
    "channel_dropout": (channel_dropout, {"rate": 0.2, "p": 0.5}),
    "gaussian_noise": (gaussian_noise, {"sigma": 0.05, "p": 0.5}),
}


class Augmenter:
    """Compose configured augmentations; call only on training batches.

    Configuration maps augmentation names to parameter overrides, e.g.
        {"gaussian_noise": {"sigma": 0.1}, "channel_dropout": {}}
    Missing parameters use the defaults in AUGMENTATIONS. Augmentations are
    applied in the fixed AUGMENTATIONS order, regardless of dictionary order.
    """

    def __init__(self, config, seed=None, device="cpu"):
        if not isinstance(config, dict) or not config:
            raise ValueError("Augmenter needs a nonempty {name: parameters} dictionary.")
        unknown = set(config) - set(AUGMENTATIONS)
        if unknown:
            raise ValueError(f"Unknown augmentations: {sorted(unknown)}; use {list(AUGMENTATIONS)}.")
        self.steps = []
        for name, (function, defaults) in AUGMENTATIONS.items():
            if name not in config:
                continue
            overrides = config[name] or {}
            if not isinstance(overrides, dict) or set(overrides) - set(defaults):
                raise ValueError(f"{name} accepts only: {', '.join(defaults)}.")
            params = {**defaults, **overrides}
            # Validate parameters once now instead of failing mid-training.
            function(torch.zeros(1, max(2, params.get("max_shift", 0) + 1), 2), **params)
            self.steps.append((name, function, params))
        self.generator = None
        if seed is not None:
            self.generator = torch.Generator(device=device).manual_seed(seed)

    @classmethod
    def from_config(cls, config, seed=None, device="cpu"):
        """Return an Augmenter, or None when config is None/empty (no augmentation)."""
        return cls(config, seed=seed, device=device) if config else None

    def __call__(self, x):
        for _, function, params in self.steps:
            x = function(x, **params, generator=self.generator)
        return x

    def describe(self):
        """Effective settings, for experiment records."""
        return {name: dict(params) for name, _, params in self.steps}

    def __repr__(self):
        return f"Augmenter({self.describe()})"
