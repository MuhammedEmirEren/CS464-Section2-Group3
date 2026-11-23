"""Checks for the CNN, training augmentation, and test-time corruption.

Uses small synthetic arrays only (no dataset, CPU, a few seconds):
    python scripts/test_cnn.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recgym.augmentation import (
    Augmenter,
    amplitude_scaling,
    channel_dropout,
    gaussian_noise,
    jitter,
)
from recgym.cnn_model import CNN1DClassifier, build_cnn
from recgym.corruption import add_sensor_noise, corrupt_partition, drop_channels
from recgym.recurrent_training import class_weights_from_data, predict, train_one_epoch


CHANNELS = ("A_x", "A_y", "A_z", "G_x", "G_y", "G_z", "C_1")
ALL_AUGMENTATIONS = {"jitter": {}, "amplitude_scaling": {}, "channel_dropout": {}, "gaussian_noise": {}}


def raises(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError:
        return True
    return False


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    print(f"  ok  {name}")


def test_cnn():
    print("CNN model")
    for timesteps in (3, 20, 40, 80, 120, 160):
        for channels in (1, 3, 6, 7):
            out = CNN1DClassifier(channels, 12)(torch.randn(4, timesteps, channels))
            assert out.shape == (4, 12), (timesteps, channels, out.shape)
    check("any window length and channel count gives (batch, 12)", True)
    check("wrong channel count is rejected", raises(CNN1DClassifier(7, 12), torch.randn(2, 80, 3)))
    check("even kernel size is rejected", raises(CNN1DClassifier, 7, 12, kernel_size=4))

    data = {"channels": ("A_x", "A_y", "A_z"), "classes": tuple(range(12))}
    model = build_cnn(data, filters=(16, 32), kernel_size=3).eval()
    check("build_cnn sizes input from data channels", model.hparams["in_channels"] == 3)
    rebuilt = CNN1DClassifier(**model.hparams).eval()
    rebuilt.load_state_dict(model.state_dict())
    x = torch.randn(5, 40, 3)
    check("hparams + state_dict rebuild an identical model", torch.equal(model(x), rebuilt(x)))


def test_augmentation():
    print("Training augmentation")
    x = torch.randn(64, 80, 7)
    original = x.clone()
    generator = lambda: torch.Generator().manual_seed(0)
    functions = (gaussian_noise, jitter, amplitude_scaling, channel_dropout)

    outputs = [f(x, generator=generator()) for f in functions]
    check("shape preserved", all(o.shape == x.shape for o in outputs))
    check("input never modified", torch.equal(x, original))
    check("p=0 leaves batch unchanged", all(torch.equal(f(x, p=0.0), x) for f in functions))
    check("zero strength leaves batch unchanged", torch.equal(gaussian_noise(x, sigma=0), x)
          and torch.equal(jitter(x, max_shift=0), x) and torch.equal(amplitude_scaling(x, sigma=0), x)
          and torch.equal(channel_dropout(x, rate=0), x))

    shifted = jitter(x, max_shift=3, generator=generator())
    check("jitter is a time shift within +-max_shift", all(
        any(torch.equal(shifted[i, 5:-5], x[i, 5 - s:75 - s]) for s in range(-3, 4)) for i in range(64)))
    dropped = channel_dropout(x, rate=0.99, generator=generator())
    check("channel dropout keeps at least one channel", ((dropped != 0).any(1).sum(1) >= 1).all())
    ratio = amplitude_scaling(x, generator=generator()) / x
    check("amplitude scaling is constant over time", torch.allclose(ratio, ratio[:, :1], atol=1e-4))

    a = Augmenter(ALL_AUGMENTATIONS, seed=7)
    b = Augmenter(ALL_AUGMENTATIONS, seed=7)
    check("seeded Augmenter is reproducible", torch.equal(a(x), b(x)))
    check("dictionary order does not change application order",
          [s[0] for s in Augmenter(dict(reversed(list(ALL_AUGMENTATIONS.items())))).steps]
          == [s[0] for s in a.steps])
    check("empty config means no augmentation",
          Augmenter.from_config(None) is None and Augmenter.from_config({}) is None)
    check("unknown augmentation rejected", raises(Augmenter, {"blur": {}}))
    check("unknown parameter rejected", raises(Augmenter, {"jitter": {"sigma": 1}}))
    check("invalid strength rejected", raises(Augmenter, {"channel_dropout": {"rate": 1.0}}))


class CountingAugmenter:
    """Records how often it is called, so we can prove where augmentation runs."""

    def __init__(self):
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return x


def test_training_hook():
    print("Training hook and prediction")
    torch.manual_seed(0)
    X = torch.randn(40, 20, 7)
    y = torch.randint(0, 12, (40,))
    loader = DataLoader(TensorDataset(X, y), batch_size=10)
    model = CNN1DClassifier(7, 12, filters=(8,))
    optimizer = torch.optim.Adam(model.parameters())
    counter = CountingAugmenter()
    train_one_epoch(model, loader, optimizer, torch.nn.CrossEntropyLoss(), "cpu", augmenter=counter)
    check("augmenter called once per training batch", counter.calls == 4)
    train_one_epoch(model, loader, optimizer, torch.nn.CrossEntropyLoss(), "cpu")
    check("training without augmenter still works (default None)", True)

    first = predict(model, X.numpy(), "cpu", batch_size=7)
    second = predict(model, X.numpy(), "cpu", batch_size=40)
    check("predict is deterministic (eval mode) and batch-size independent", np.array_equal(first, second))
    check("predict returns one class ID per window in order", first.shape == (40,)
          and np.array_equal(first, model(X).argmax(1).numpy()))

    data = {"train": {"y": np.array([0, 0, 0, 1])}, "classes": tuple(range(3))}
    weights = class_weights_from_data(data).numpy()
    check("class weights: inverse frequency, absent class 0, mean 1 over present",
          np.allclose(weights, [2 / 3, 2.0, 0.0]) and np.isclose(weights[:2].mean(), 1 + 1 / 3))


def fake_data(rng):
    mean = np.arange(7, dtype=np.float64).reshape(1, 1, 7)
    scale = np.full((1, 1, 7), 2.0)
    X = rng.standard_normal((30, 40, 7)).astype(np.float32)
    partition = {"X": X, "X_raw": X * scale + mean, "y": np.zeros(30, dtype=np.int64)}
    return {
        "train": dict(partition), "validation": dict(partition), "test": dict(partition),
        "channels": CHANNELS, "normalizer": {"channels": CHANNELS, "mean": mean, "scale": scale},
    }


def test_corruption():
    print("Test-time corruption")
    data = fake_data(np.random.default_rng(0))
    X = data["test"]["X"]
    original = X.copy()

    noisy = corrupt_partition(data, "test", noise_sigma=0.5, seed=0)
    check("same seed gives identical corruption",
          np.array_equal(noisy["test"]["X"], corrupt_partition(data, "test", noise_sigma=0.5, seed=0)["test"]["X"]))
    check("different seed gives different corruption",
          not np.array_equal(noisy["test"]["X"], add_sensor_noise(X, 0.5, seed=1)))
    check("original data untouched", np.array_equal(X, original) and "corruption" not in data)
    check("other partitions untouched", noisy["validation"] is data["validation"])
    check("X_raw consistent with corrupted X", np.allclose(
        noisy["test"]["X_raw"], noisy["test"]["X"] * 2.0 + data["normalizer"]["mean"], atol=1e-5))

    missing = corrupt_partition(data, "test", noise_sigma=1.0, dropped=["gyroscope"])
    check("dropped sensor group is exactly 0 (training mean) even with noise",
          (missing["test"]["X"][..., 3:6] == 0).all() and (missing["test"]["X"][..., :3] != X[..., :3]).all())
    check("settings recorded", missing["corruption"]["dropped_channels"] == ["G_x", "G_y", "G_z"])
    clean = corrupt_partition(data, "test")
    check("clean condition returns original arrays", clean["test"]["X_raw"] is data["test"]["X_raw"])
    check("unknown sensor rejected", raises(corrupt_partition, data, "test", dropped=["magnetometer"]))
    check("dropping every channel rejected", raises(drop_channels, X, CHANNELS, ["accelerometer", "gyroscope", "C_1"]))
    check("channel absent from input rejected", raises(drop_channels, X[..., :3], CHANNELS[:3], ["gyroscope"]))
    check("negative noise rejected", raises(add_sensor_noise, X, -0.1))


if __name__ == "__main__":
    test_cnn()
    test_augmentation()
    test_training_hook()
    test_corruption()
    print("All CNN checks passed.")
