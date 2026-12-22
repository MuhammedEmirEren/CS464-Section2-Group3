import argparse
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from recgym.config import ROOT, load_config
from recgym.pipeline import prepare_data
from recgym.recurrent_models import (
    LSTMClassifier,
    GRUClassifier,
)
from recgym.recurrent_training import (
    create_dataloaders,
    fit_model,
)
from recgym.augmentation import Augmenter

# The shared Augmenter handles the actual transformations.
AUGMENTATION_SETTINGS = {
    "none": None,
    "noise": {"gaussian_noise": {}},
    "jitter": {"jitter": {}},
    "scaling": {"amplitude_scaling": {}},
    "channel_dropout": {"channel_dropout": {}},
    "all": {
        "jitter": {},
        "amplitude_scaling": {},
        "channel_dropout": {},
        "gaussian_noise": {},
    },
    "noise_strong": {
        "gaussian_noise": {"sigma": 0.2},
    },
}


def run_directory(root, model, augmentation, seed, seconds, epochs=30):
    folder = Path(root)
    if seconds == 4:
        folder = folder / model / augmentation
    else:
        folder = folder / "window_length" / model / augmentation / f"{seconds:g}s"
    return folder / f"seed_{seed}_epochs_{epochs}"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["lstm", "gru"],
        required=True,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
    )

    # Select the augmentation configuration
    parser.add_argument(
        "--augmentation",
        choices=list(AUGMENTATION_SETTINGS),
        default="none",
    )

    # Allow different random seeds for future experiments
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--window-seconds",
        type=float,
        choices=[2.0, 3.0, 4.0, 6.0, 8.0],
        default=4.0,
    )
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    train(args.model, args.augmentation, args.seed, args.window_seconds, args.epochs)


def train(model_name, augmentation, seed, window_seconds, epochs=30, root=ROOT / "outputs/recurrent"):
    """Train one run with the same settings for the CLI and experiment matrix."""
    # Reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Model:", model_name.upper())
    print("Augmentation:", augmentation)
    print("Seed:", seed)

    run_dir = run_directory(root, model_name, augmentation, seed, window_seconds, epochs)
    if run_dir.exists():
        raise FileExistsError(
            f"Run directory already exists: {run_dir}. "
            "Use a different setting or seed to avoid overwriting results."
        )

    # Shared dataset preparation

    config = load_config("configs/baseline.yaml")
    config["window"]["duration_seconds"] = window_seconds
    config["window"]["stride_seconds"] = window_seconds / 2

    data = prepare_data(config)

    print(f"Window duration: {window_seconds:g}s")
    print(f"Train windows: {len(data['train']['y'])}")
    print(f"Input shape: {data['train']['X'].shape}")

    loaders = create_dataloaders(
        data,
        batch_size=64,
        seed=seed,
    )

    input_size = len(data["channels"])
    num_classes = len(data["classes"])

    # Select architecture
    if model_name == "lstm":
        model = LSTMClassifier(
            input_size=input_size,
            num_classes=num_classes,
        )
    else:
        model = GRUClassifier(
            input_size=input_size,
            num_classes=num_classes,
        )

    model = model.to(device)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters()),
    )

    aug_config = AUGMENTATION_SETTINGS[augmentation]

    augmenter = Augmenter.from_config(
        aug_config,
        seed=seed,
        device=device.type,
    )

    if augmenter is not None:
        print("Augmentation settings:", augmenter.describe())

    run_dir.mkdir(parents=True, exist_ok=False)

    # Train using the existing shared training function.
    history = fit_model(
        model=model,
        data=data,
        loaders=loaders,
        device=device,
        epochs=epochs,
        patience=5,
        learning_rate=0.001,
        augmenter=augmenter,
        checkpoint_path=run_dir / "checkpoint.pt",
    )

    # Save history for later comparisons
    history_path = run_dir / "history.csv"

    pd.DataFrame(history).to_csv(
        history_path,
        index=False,
    )

    print(f"Training history saved: {history_path}")
    print(f"Completed {len(history)} epochs.")


if __name__ == "__main__":
    main()
