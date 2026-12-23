# 1. Hyperparameter tuning

`python scripts/cnn_experiments.py --mode tune` · output `outputs/cnn/tune/` · raw data [`data/tune_runs.csv`](data/tune_runs.csv), [`data/best_config.json`](data/best_config.json)

Tuning used validation macro-F1 on the baseline configuration and ran in three stages:

1. **Architecture grid** (seed 42): filters × kernel size × dropout = 3 × 3 × 2 = 18 runs, with the default training settings (lr 1e-3, no weight decay, no class weights).
2. **Training grid** (seed 42) on the best architecture: learning rate × weight decay × class weights = 2 × 2 × 2 = 8 runs.
3. **Confirmation**: the 3 best distinct candidates from stages 1–2, each rerun with all 3 seeds. The highest mean wins.

The CNN is a stack of Conv1d → BatchNorm → ReLU → MaxPool(2) blocks, then global average pooling, dropout and a linear layer (`src/recgym/cnn_model.py`).

## Stage 1: architecture (validation macro-F1, seed 42)

| Filters | Params (k = 3 / 5 / 7) | k = 3, d = 0.3 | k = 3, d = 0.5 | k = 5, d = 0.3 | k = 5, d = 0.5 | k = 7, d = 0.3 | k = 7, d = 0.5 |
| ------- | ---------------------- | ----: | ----: | ----: | ----: | ----: | ----: |
| 32-64-64 | 20k / 33k / 46k | 0.953 | **0.970** | 0.959 | 0.951 | 0.966 | 0.951 |
| 64-128-128 | 77k / 127k / 177k | 0.950 | 0.960 | 0.960 | **0.970** | 0.960 | 0.950 |
| 64-128-128-256 | 178k / 293k / 409k | 0.953 | 0.968 | 0.955 | 0.962 | 0.956 | 0.969 |

- All 18 settings fall between 0.950 and 0.970. That spread is the same size as seed-to-seed variation: the third confirmation candidate ranges from 0.933 to 0.969 across seeds. Single-seed architecture differences are mostly noise, which is why stage 3 exists.
- Dropout 0.5 beat 0.3 in 6 of the 9 filter/kernel pairs.
- More capacity did not help. The smallest network tied the best score.
- Early stopping usually triggered well before 50 epochs (best epoch 6–32).

## Stage 2: training settings on 32-64-64, k = 3, d = 0.5 (seed 42)

| Learning rate | Weight decay | Class weights | Val macro-F1 | Best epoch |
| ------------: | -----------: | :-----------: | -----------: | ---------: |
| 1e-3 | 0 | no | **0.970** | 27 |
| 1e-3 | 0 | yes | 0.956 | 16 |
| 1e-3 | 1e-4 | no | 0.958 | 13 |
| 1e-3 | 1e-4 | yes | 0.962 | 27 |
| 3e-4 | 0 | no | 0.967 | 27 |
| 3e-4 | 0 | yes | 0.953 | 34 |
| 3e-4 | 1e-4 | no | 0.961 | 27 |
| 3e-4 | 1e-4 | yes | 0.941 | 19 |

The default training settings were best. Inverse-frequency class weights lowered the score in 3 of 4 pairs, even though `Null` makes up about half the windows. Weight decay did not help either.

## Stage 3: confirmation with 3 seeds

| Candidate | Params | Seed 42 | Seed 43 | Seed 44 | Mean ± std |
| --------- | -----: | ------: | ------: | ------: | ---------: |
| **32-64-64, k = 3, d = 0.5** | 20,204 | 0.970 | 0.970 | 0.969 | **0.970 ± 0.001** |
| 64-128-128, k = 5, d = 0.5 | 127,308 | 0.970 | 0.964 | 0.964 | 0.966 ± 0.003 |
| 64-128-128-256, k = 7, d = 0.5 | 408,780 | 0.969 | 0.963 | 0.933 | 0.955 ± 0.016 |

All three use lr 1e-3, no weight decay and no class weights.

## Selected configuration

```json
{"model": {"filters": [32, 64, 64], "kernel_size": 3, "dropout": 0.5},
 "train": {"learning_rate": 0.001, "weight_decay": 0.0, "class_weights": false}}
```

The selected model has the highest and most stable validation score and the fewest parameters: about 6× fewer than the default 64-128-128/k5 model and 20× fewer than the largest. Larger models were also less stable across seeds. Training one model takes 30–55 s on the RTX 3050.

All later modes in `cnn_experiments.py` use this configuration. The sensor experiments ([report 6](06_sensor_experiments.md)) use the shared default from `configs/models.yaml` instead.
