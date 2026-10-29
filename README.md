# CS464, Section 2, Group 3 term project

Shared RecGym preprocessing and evaluation for SVM, CNN, LSTM, and GRU.

## Setup

Use Python 3.12 or later (validated with 3.13). Run these commands from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install setuptools wheel
.\.venv\Scripts\python.exe -m pip install -e . --no-deps --no-build-isolation
```

Run scripts with `.\.venv\Scripts\python.exe`, or activate the environment first.
On Linux use `.venv/bin/python`. In Colab, skip venv creation and use the kernel's Python (`%pip` for installation).
Place the complete dataset at `data/raw/RecGym.csv`; downloaded data is excluded from Git.

## Prepare and evaluate

```python
from recgym import (
    load_config, prepare_data, evaluate_partition,
    save_preparation, save_evaluation, plot_confusion_matrix,
)

data = prepare_data("configs/baseline.yaml")
X_train = data["train"]["X"]          # normalized sequences for deep models
X_train_raw = data["train"]["X_raw"]  # original windows for engineered features
y_train = data["train"]["y"]

# y_pred must come from your model: one encoded class ID per validation window.
result = evaluate_partition(data, y_pred)  # defaults to validation
```

Each partition contains `X_raw`, `X`, `y`, and `metadata`. Arrays use `(windows, timesteps, channels)`.
Other returned keys are `config`, `classes`, `channels`, `normalizer`, `class_support`, `dataset_sha256`, and `assignments`.
Normalization is fitted only on training windows. Original windows remain available for Person 2.
Select hyperparameters using validation macro-F1. Use `partition="test"` only for final evaluation, with predictions aligned to the test rows.

## Configurations

The baseline uses wrist/all seven channels, 4-second windows, 2-second stride, and subjects 1-6 / 7-8 / 9-10 for train/validation/test.
The split comparison uses 4-second windows and a 4-second stride under both protocols. Random splitting is stratified 60/20/20 with seed 42.

```python
config = load_config("configs/baseline.yaml")
config["data"]["position"] = "calf"  # alias for the CSV's leg placement
config["data"]["channels"] = ["A_x", "A_y", "A_z"]
config["window"]["duration_seconds"] = 6
variant = prepare_data(config)       # copied, revalidated, sample counts recomputed

comparison = load_config("configs/split_comparison.yaml")
comparison["split"]["protocol"] = "subject_independent"  # paired participant run
paired = prepare_data(comparison)
```

Windows restart at activity changes, recording boundaries, and source-row gaps. Short runs and incomplete tails are discarded; `Null` is retained.
Inspect `class_support` when changing window lengths. Evaluation activities must be represented in training after windowing.

## Optional exports and reuse

```python
save_preparation(data, "outputs/shared_baseline")
restored = prepare_data(reference_dir="outputs/shared_baseline")

save_evaluation(result, "outputs/model_validation")
ax = plot_confusion_matrix(result, normalized=True)
ax.figure.savefig("outputs/model_validation/confusion_matrix.png")
```

Preparation export writes only `preparation.json` and `assignments.csv`, including settings, dataset hash, split membership, and normalization statistics.
Reuse verifies the dataset, settings, regenerated assignments, and statistics, then applies the saved statistics. Sensor arrays are regenerated.
Evaluation export writes `metrics.json`, `per_class.csv`, `predictions.csv`, and both confusion-matrix CSVs. Window IDs are required.
Exports are explicit and refuse overwriting existing artifacts. Paths resolve from the repository root; run the plotting example there too.
Macro-F1 averages all 12 fixed classes. Undefined scores are zero, support is returned, and normalized confusion matrices use true-class rows.
