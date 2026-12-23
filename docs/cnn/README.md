# 1D CNN experiments: results report

This report covers every CNN experiment in the repository, run end to end on 2026-12-20:

- the five modes of `scripts/cnn_experiments.py` (tune, augmentation, robustness, window, final)
- the CNN part of the cross-model `scripts/sensor_experiments.py` (modality, placement, window, split, robustness)
- the synthetic checks in `scripts/test_cnn.py`, which all passed

All numbers are **macro-F1 over the 12 fixed classes** unless stated otherwise, given as mean ± std over seeds 42, 43 and 44. Settings were chosen on **validation** only. Test numbers are reported for fixed settings and were never used to choose between them.

## Contents

| # | Report | Question |
| - | ------ | -------- |
| 1 | [Hyperparameter tuning](01_tuning.md) | Which architecture and training settings? |
| 2 | [Training augmentation](02_augmentation.md) | Does augmentation improve clean performance? |
| 3 | [Robustness](03_robustness.md) | How do the trained models handle noisy or missing sensors at test time? |
| 4 | [Window length](04_window_length.md) | Which window length works best (2 to 8 s)? |
| 5 | [Final test report](05_final_test.md) | No augmentation vs the best augmentation, per class |
| 6 | [Sensor experiments (CNN)](06_sensor_experiments.md) | Sensor type, placement, window, split protocol, robustness |

**[MASTER_RESULTS.md](MASTER_RESULTS.md)** puts every configuration and every result in one table. Raw summaries are in [`data/`](data/) and figures in [`figures/`](figures/). Everything else, including checkpoints and per-run predictions, is under `outputs/`, which Git ignores.

## Main results

| Finding | Evidence |
| ------- | -------- |
| **The final CNN is small.** Three blocks of 32-64-64 filters, kernel 3, dropout 0.5: 20,204 parameters | Validation 0.970 ± 0.001 (3 seeds); the default 127k-parameter model scored 0.966 ± 0.003 |
| **Test macro-F1 is 0.942 ± 0.013, accuracy 0.964 ± 0.001** | Subject-independent test set (subjects 9 and 10), 6,480 windows |
| **No augmentation is best on clean data.** Every augmentation lowered validation macro-F1 | none 0.970, scaling 0.965, jitter 0.960, channel dropout 0.956, noise 0.953, all 0.948 |
| **Augmentation does help robustness.** Each kind helps against a different failure | Strong noise (σ = 0.2): 0.798 vs 0.665 at test noise σ = 0.25. Channel dropout: 0.581 vs 0.279 with the accelerometer missing |
| **Adductor and RopeSkipping are the weak classes.** Both are mostly misread as `Null` | Adductor F1 0.70 (44 % predicted as Null), RopeSkipping F1 0.86 |
| **A 4 s window is a good choice.** 3 to 6 s are close; 8 s falls to 0.881 on test | At 8 s only 10 RopeSkipping test windows remain (F1 0.17) |
| **The wrist IMU carries the signal.** IMU alone 0.952 ≥ IMU + capacitance 0.944; capacitance alone 0.414 | Sensor experiments, default CNN |
| **Random splitting overstates performance** by about 3.7 points | random-window 0.971 vs subject-independent 0.934 |

## Setup

| Item | Value |
| ---- | ----- |
| Data | `RecGym.csv`, SHA-256 `2031c077…bfa840e9` (verified) |
| Baseline config | `configs/baseline.yaml`: wrist, 7 channels (A_xyz, G_xyz, C_1), 20 Hz, 4 s windows, 2 s stride |
| Split | Subject-independent: train 1–6 (22,901 windows), validation 7–8 (7,140), test 9–10 (6,480) |
| Training | Adam, batch 64, up to 50 epochs, early stopping with patience 8 on validation macro-F1 |
| Seeds | 42, 43, 44; training is deterministic (cuDNN deterministic, `CUBLAS_WORKSPACE_CONFIG=:4096:8`) |
| Hardware | NVIDIA RTX 3050 Ti Laptop GPU (4 GB), 16 CPU threads; Python 3.12.3, PyTorch 2.15.0+cu132 |
| Runtime | `cnn_experiments.py`: 71 training runs, 43 min total. Sensor experiments (CNN): 39 trainings, about 23 min, run at the same time |

**Determinism check.** Identical settings and seeds gave exactly the same numbers in different modes. Tuning `model_01`, `train_00` and `confirm_00/seed_42` all scored 0.97027. The 4 s window runs matched the no-augmentation runs exactly. This means differences between settings are real and not GPU nondeterminism. They can still fall within seed-to-seed variance, which is why the std is reported.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e . --no-deps
# place RecGym.csv at data/raw/RecGym.csv
.venv/bin/python scripts/test_cnn.py
for m in tune augmentation robustness window final; do
  .venv/bin/python scripts/cnn_experiments.py --mode $m
done
S=outputs/sensor_experiments_cnn
.venv/bin/python scripts/sensor_experiments.py run --experiment all --model cnn --device cuda --store $S
.venv/bin/python scripts/sensor_experiments.py collect --store $S
.venv/bin/python scripts/sensor_experiments.py analyze --store $S
```

The CNN sensor runs went to a separate store (`outputs/sensor_experiments_cnn`), so they do not mix with SVM, LSTM or GRU runs in the shared `outputs/sensor_experiments` store.
