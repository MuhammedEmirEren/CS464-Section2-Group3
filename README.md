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
Place an existing copy of `RecGym.csv` at `data/raw/RecGym.csv`. If you need the dataset, download it once from the [authors' Kaggle page](https://www.kaggle.com/datasets/zhaxidelebsz/10-gym-exercises-with-615-abstracted-features/data), or run this from PowerShell after setup:

```powershell
if (!(Test-Path -LiteralPath 'data/raw/RecGym.csv')) {
    New-Item -ItemType Directory -Force -Path 'data/raw' | Out-Null
    curl.exe -fL 'https://www.kaggle.com/api/v1/datasets/download/zhaxidelebsz/10-gym-exercises-with-615-abstracted-features' -o 'data/raw/RecGym.zip'
    if ($LASTEXITCODE -ne 0) { throw 'RecGym download failed.' }
    .\.venv\Scripts\python.exe -m zipfile -e 'data/raw/RecGym.zip' 'data/raw'
    if ($LASTEXITCODE -ne 0) { throw 'RecGym extraction failed.' }
    Remove-Item -LiteralPath 'data/raw/RecGym.zip'
}
```

The CSV is excluded from Git and can be reused across all model runs. The tested CSV has SHA-256 `2031c077a57e93d6b5c39da198470cb6c9b1a3c0652ab57cfc5d6a39bfa840e9`. RecGym is distributed under CC BY 4.0. [Bian and Lukowicz, 2025](https://doi.org/10.24432/C5PW4K)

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

## RBF-SVM experiments

```powershell
.\.venv\Scripts\python.exe scripts/svm_experiments.py --output outputs/svm_baseline
```

The runner tunes `C` and `gamma` on validation macro-F1 for each feature or reduction setting, then evaluates the selected models on test. `--quick` uses a single `C` and `gamma` per setting. Use `--jobs 4` to tune four settings in parallel and time the selected models one at a time. Each run writes `summary.csv` with accuracy, macro-F1, feature counts, retained variance or output feature names, and timings. The per-setting folders contain the shared test evaluation exports.

## 1D CNN experiments

Run the modes in this order; later modes read earlier results from `outputs/cnn/`:

```powershell
.\.venv\Scripts\python.exe scripts/cnn_experiments.py --mode tune          # architecture + training grid, top 3 confirmed with 3 seeds
.\.venv\Scripts\python.exe scripts/cnn_experiments.py --mode augmentation  # none / each augmentation / all / strong noise, 3 seeds
.\.venv\Scripts\python.exe scripts/cnn_experiments.py --mode robustness    # trained models on noisy / missing-sensor test data
.\.venv\Scripts\python.exe scripts/cnn_experiments.py --mode window        # 2, 3, 4, 6, 8 s windows (stride = half window)
.\.venv\Scripts\python.exe scripts/cnn_experiments.py --mode final         # no augmentation vs best augmentation on test
.\.venv\Scripts\python.exe scripts/test_cnn.py                             # fast synthetic checks, no dataset needed
```

Selection always uses validation macro-F1; test metrics are reported for fixed settings only. Training is deterministic for a given seed, including on CUDA. `--quick` (2 epochs, 1 seed, reduced grids) checks the plumbing in a few minutes. `--config` runs the same experiments for another placement or sensor set. Each run folder holds `checkpoint.pt`, `history.csv`, and shared evaluation exports; each mode writes `runs.csv` and `summary.csv` (mean and std over seeds). Robustness also writes `macro_f1_table.csv` and `noise_curve.png`; final writes `per_class_mean.csv` and confusion matrices summed over seeds.

### CNN results

The results of every CNN experiment are written up in [`docs/cnn/`](docs/cnn/README.md). This covers all five modes above and the CNN part of the sensor experiments. [`docs/cnn/MASTER_RESULTS.md`](docs/cnn/MASTER_RESULTS.md) lists every configuration with all of its results in one table. After rerunning the experiments, rebuild that table and its seed-level CSV:

```powershell
.\.venv\Scripts\python.exe scripts/build_cnn_master_table.py
```

### Reusing the CNN, augmentation, and corruption

The modules work with any prepared data and any model taking `(batch, timesteps, channels)`, including the LSTM and GRU:

```python
from recgym.augmentation import Augmenter
from recgym.cnn_model import build_cnn
from recgym.corruption import corrupt_partition
from recgym.recurrent_training import create_dataloaders, fit_model, predict

model = build_cnn(data, filters=(64, 128, 128, 256), kernel_size=5).to(device)  # channels from data
augmenter = Augmenter({"jitter": {}, "channel_dropout": {"rate": 0.2}}, seed=42, device=device.type)
fit_model(model, data, create_dataloaders(data), device, augmenter=augmenter)   # training batches only

noisy = corrupt_partition(data, "test", noise_sigma=0.5, seed=0)                # identical for every model
result = evaluate_partition(noisy, predict(model, noisy["test"]["X"], device), "test")
missing = corrupt_partition(data, "test", dropped=["gyroscope"])                # or "accelerometer", "capacitance", "G_x", ...
```

Training augmentation (`augmentation.py`) and test-time corruption (`corruption.py`) are deliberately separate. Augmentation draws fresh random changes for every training batch: Gaussian noise, jitter (a time shift of up to ±2 samples), per-channel amplitude scaling, and channel dropout, each applied to a window with probability 0.5 by default. Corruption is fixed by its seed and is defined in training standard deviations. A dropped channel is set to the training mean. `corrupt_partition` also rebuilds `X_raw`, so the SVM can be evaluated under the same conditions. `fit_model` accepts `augmenter`, `class_weights` (see `class_weights_from_data`), and `weight_decay`; all default to the previous behaviour.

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
