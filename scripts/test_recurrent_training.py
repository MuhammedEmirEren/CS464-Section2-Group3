import torch
from recgym.pipeline import evaluate_partition
from recgym.pipeline import prepare_data
from recgym.recurrent_models import (
    LSTMClassifier,
    GRUClassifier,
)
from recgym.recurrent_training import (
    create_dataloaders,
    train_one_epoch,
    evaluate_one_epoch,
)

def main():
    # Reproducible initialization
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Shared RecGym preprocessing
    data = prepare_data("configs/baseline.yaml")

    loaders = create_dataloaders(
        data,
        batch_size=64,
        seed=42,
    )

    input_size = len(data["channels"])
    num_classes = len(data["classes"])

    models = {
        "LSTM": LSTMClassifier(
            input_size=input_size,
            num_classes=num_classes,
        ),
        "GRU": GRUClassifier(
            input_size=input_size,
            num_classes=num_classes,
        ),
    }

    for name, model in models.items():

        model = model.to(device)

        criterion = torch.nn.CrossEntropyLoss()

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=0.001,
        )

        # Train only five batches as a smoke test
        loss = train_one_epoch(
            model,
            loaders["train"],
            optimizer,
            criterion,
            device,
            max_batches=5,
        )

        print(f"{name} training loss: {loss:.4f}")
        
        # Evaluate on validation participants
        val_loss, predictions = evaluate_one_epoch(
            model,
            loaders["validation"],
            criterion,
            device,
        )

        # Use Person 1's shared evaluation infrastructure
        results = evaluate_partition(
            data,
            predictions,
            partition="validation",
        )

        print(f"{name} validation loss: {val_loss:.4f}")
        print(f"Predictions generated: {len(predictions)}")
        print("Evaluation result fields:", list(results.keys()))


    print("Training smoke test completed.")


if __name__ == "__main__":
    main()
