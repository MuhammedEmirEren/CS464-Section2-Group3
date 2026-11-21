import argparse
import random
import numpy as np
from pathlib import Path
import pandas as pd
import torch
from recgym.pipeline import prepare_data
from recgym.recurrent_models import (
    LSTMClassifier,
    GRUClassifier,
)
from recgym.recurrent_training import (
    create_dataloaders,
    fit_model,
)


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

    args = parser.parse_args()

    # Reproducibility
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Shared dataset preparation
    data = prepare_data("configs/baseline.yaml")

    loaders = create_dataloaders(
        data,
        batch_size=64,
        seed=seed,
    )

    input_size = len(data["channels"])
    num_classes = len(data["classes"])

    # Select architecture
    if args.model == "lstm":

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

    print("Model:", args.model.upper())
    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    # Train and save best model
    history = fit_model(
        model=model,
        data=data,
        loaders=loaders,
        device=device,
        epochs=args.epochs,
        patience=5,
        learning_rate=0.001,
        checkpoint_path=(
            f"outputs/recurrent/{args.model}_best.pt"
        ),
    )
    
    # Save training history for later analysis
    output_dir = Path("outputs/recurrent")
    output_dir.mkdir(parents=True, exist_ok=True)

    history_path = output_dir / f"{args.model}_baseline_history.csv"

    pd.DataFrame(history).to_csv(
        history_path,
        index=False,
    )

    print(f"Training history saved: {history_path}")
    print(f"Completed {len(history)} epochs.")


if __name__ == "__main__":
    main()
