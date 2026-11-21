from recgym.pipeline import prepare_data
from recgym.recurrent_training import create_dataloaders


# Use the existing shared preprocessing pipeline
data = prepare_data("configs/baseline.yaml")

# Create PyTorch DataLoaders
loaders = create_dataloaders(data, batch_size=64)

print("Classes:", len(data["classes"]))
print("Channels:", len(data["channels"]))

for partition in ("train", "validation", "test"):

    loader = loaders[partition]

    X_batch, y_batch = next(iter(loader))

    print(f"\n{partition}:")
    print("Total windows:", len(loader.dataset))
    print("Input shape:", X_batch.shape)
    print("Label shape:", y_batch.shape)
    print("Input dtype:", X_batch.dtype)
    print("Label dtype:", y_batch.dtype)
