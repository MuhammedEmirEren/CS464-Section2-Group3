import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from copy import deepcopy
from pathlib import Path
from recgym.pipeline import evaluate_partition

def create_dataloaders(data, batch_size=64, seed=42):
    """
    Convert prepared RecGym data into PyTorch DataLoaders.

    Uses the shared preprocessing pipeline from Person 1.
    """

    loaders = {}

    # Generator makes training shuffling reproducible
    generator = torch.Generator().manual_seed(seed)

    for partition in ("train", "validation", "test"):

        # Get normalized windows and labels
        X = data[partition]["X"]
        y = data[partition]["y"]

        # Convert NumPy arrays into PyTorch tensors
        X = torch.from_numpy(
            np.ascontiguousarray(X, dtype=np.float32)
        )
        y = torch.from_numpy(
            np.ascontiguousarray(y, dtype=np.int64)
        )

        # Combine each sensor window with its label
        dataset = TensorDataset(X, y)

        # Shuffle only the training data
        loaders[partition] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(partition == "train"),
            generator=generator if partition == "train" else None,
            pin_memory=torch.cuda.is_available(),
        )

    return loaders


def train_one_epoch(
    model,
    train_loader,
    optimizer,
    criterion,
    device,
    max_batches=None,
    augmenter=None,
):
    """
    Train a model for one epoch.

    max_batches is optional and is used for quick testing.
    augmenter (recgym.augmentation.Augmenter) is applied to training batches only.
    """

    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_idx, (X, y) in enumerate(train_loader):

        if max_batches is not None and batch_idx >= max_batches:
            break

        # Move the batch to CPU or GPU
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        # Training-only augmentation (validation/test never pass through here)
        if augmenter is not None:
            X = augmenter(X)

        # Reset gradients from the previous batch
        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        logits = model(X)

        # Calculate classification loss
        loss = criterion(logits, y)

        # Backpropagation
        loss.backward()

        # Prevent excessively large recurrent gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )

        # Update model parameters
        optimizer.step()

        # Accumulate sample-weighted loss
        batch_size = X.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Training loader contains no batches.")

    return total_loss / total_samples


@torch.no_grad()
def evaluate_one_epoch(model, loader, criterion, device):
    """
    Evaluate the model without updating its parameters.

    Returns average loss and predictions in loader order.
    """

    model.eval()

    total_loss = 0.0
    total_samples = 0
    predictions = []

    for X, y in loader:

        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        # Forward pass
        logits = model(X)

        # Calculate loss
        loss = criterion(logits, y)

        batch_size = X.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        # Select the class with the highest score
        predicted_classes = logits.argmax(dim=1)

        # Move predictions back to CPU
        predictions.append(
            predicted_classes.cpu().numpy()
        )

    if total_samples == 0:
        raise ValueError("Evaluation loader is empty.")

    average_loss = total_loss / total_samples

    predictions = np.concatenate(predictions)

    return average_loss, predictions


@torch.no_grad()
def predict(model, X, device, batch_size=256):
    """
    Predict class IDs for a NumPy array (windows, timesteps, channels).

    Predictions keep the row order of X, so they align with the partition's
    labels and metadata. Use with corrupted partitions from recgym.corruption.
    """

    model.eval()

    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 3 or len(X) == 0:
        raise ValueError("predict expects a nonempty (windows, timesteps, channels) array.")

    predictions = []
    for start in range(0, len(X), batch_size):
        batch = torch.from_numpy(
            np.ascontiguousarray(X[start:start + batch_size])
        ).to(device, non_blocking=True)
        predictions.append(model(batch).argmax(dim=1).cpu().numpy())

    return np.concatenate(predictions)


def class_weights_from_data(data):
    """
    Inverse-frequency class weights from the training partition.

    Classes absent from training get weight 0. Mean weight over present
    classes is 1, so the loss scale stays comparable to unweighted training.
    """

    counts = np.bincount(data["train"]["y"], minlength=len(data["classes"])).astype(np.float64)
    weights = np.zeros_like(counts)
    present = counts > 0
    weights[present] = counts[present].sum() / (present.sum() * counts[present])
    return torch.tensor(weights, dtype=torch.float32)


def fit_model(
    model,
    data,
    loaders,
    device,
    epochs=30,
    patience=5,
    learning_rate=0.001,
    checkpoint_path=None,
    augmenter=None,
    class_weights=None,
    weight_decay=0.0,
):
    """
    Train a deep model (LSTM, GRU, or CNN) and select the best epoch
    using validation macro-F1.

    augmenter: optional recgym.augmentation.Augmenter for training batches.
    class_weights: optional (num_classes,) tensor for weighted cross-entropy,
        e.g. class_weights_from_data(data). Validation loss stays unweighted.
    weight_decay: L2 regularization strength for Adam.
    """

    criterion = torch.nn.CrossEntropyLoss()
    train_criterion = criterion
    if class_weights is not None:
        train_criterion = torch.nn.CrossEntropyLoss(
            weight=torch.as_tensor(class_weights, dtype=torch.float32).to(device)
        )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_f1 = -float("inf")
    best_epoch = 0
    best_weights = None

    epochs_without_improvement = 0
    history = []

    for epoch in range(1, epochs + 1):

        # Train using all training batches
        train_loss = train_one_epoch(
            model,
            loaders["train"],
            optimizer,
            train_criterion,
            device,
            augmenter=augmenter,
        )

        # Evaluate on validation data
        val_loss, predictions = evaluate_one_epoch(
            model,
            loaders["validation"],
            criterion,
            device,
        )

        # Use Person 1's evaluation function
        results = evaluate_partition(
            data,
            predictions,
            partition="validation",
        )

        val_accuracy = float(results["accuracy"])
        val_f1 = float(results["macro_f1"])

        # Save results for later analysis
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_f1,
        })

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"Val F1: {val_f1:.4f}"
        )

        # Check if validation performance improved
        if val_f1 > best_f1 + 1e-4:

            best_f1 = val_f1
            best_epoch = epoch

            # Preserve independent copies of the weights
            best_weights = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        # Early stopping
        if epochs_without_improvement >= patience:
            print("Early stopping triggered.")
            break

    # Restore best-performing model
    model.load_state_dict(best_weights)

    # Save best weights if a path was provided
    if checkpoint_path is not None:

        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        torch.save({
            "model_state_dict": best_weights,
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_f1,
            "channels": list(data["channels"]),
            "classes": list(data["classes"]),
            "model_hparams": getattr(model, "hparams", None),
            "augmentation": augmenter.describe() if augmenter is not None else None,
            "class_weighted": class_weights is not None,
            "weight_decay": weight_decay,
        }, checkpoint_path)

        print(f"Checkpoint saved: {checkpoint_path}")

    print(
        f"Best epoch: {best_epoch} | "
        f"Best validation macro-F1: {best_f1:.4f}"
    )

    return history
