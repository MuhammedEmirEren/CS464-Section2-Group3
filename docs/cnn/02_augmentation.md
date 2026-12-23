# 2. Training augmentation

`python scripts/cnn_experiments.py --mode augmentation` · output `outputs/cnn/augmentation/` · raw data [`data/augmentation_summary.csv`](data/augmentation_summary.csv)

The tuned CNN was retrained with each augmentation setting, using 3 seeds per setting. Augmentation applies only to training batches. Each transform is applied to a window with probability 0.5 (`src/recgym/augmentation.py`).

| Setting | What it does (normalized units) |
| ------- | ------------------------------- |
| none | Baseline |
| noise | Gaussian noise, σ = 0.05 |
| jitter | Time shift of up to ±2 samples (±0.1 s) |
| scaling | Per-channel amplitude × N(1, 0.1²) |
| channel_dropout | Each channel zeroed (set to the training mean) with rate 0.2 |
| all | jitter + scaling + channel_dropout + noise |
| noise_strong | Gaussian noise, σ = 0.2 |

## Results

| Augmentation | Val macro-F1 | Val accuracy | Test macro-F1 | Test accuracy | Best epoch |
| ------------ | -----------: | -----------: | ------------: | ------------: | ---------: |
| **none** | **0.970 ± 0.001** | **0.974 ± 0.002** | **0.942 ± 0.013** | **0.964 ± 0.001** | 20 ± 5 |
| scaling | 0.965 ± 0.001 | 0.970 ± 0.000 | 0.937 ± 0.015 | 0.962 ± 0.001 | 23 ± 3 |
| jitter | 0.960 ± 0.002 | 0.967 ± 0.002 | 0.938 ± 0.006 | 0.959 ± 0.002 | 14 ± 3 |
| channel_dropout | 0.956 ± 0.008 | 0.963 ± 0.008 | 0.941 ± 0.005 | 0.962 ± 0.004 | 22 ± 8 |
| noise | 0.953 ± 0.005 | 0.964 ± 0.005 | 0.926 ± 0.013 | 0.955 ± 0.006 | 22 ± 7 |
| all | 0.948 ± 0.010 | 0.960 ± 0.006 | 0.927 ± 0.017 | 0.957 ± 0.003 | 24 ± 7 |
| noise_strong | 0.930 ± 0.009 | 0.954 ± 0.005 | 0.923 ± 0.008 | 0.953 ± 0.006 | 34 ± 7 |

## Findings

- **No augmentation improved clean performance.** On validation, every augmentation scored below `none`, and stronger augmentation scored lower still (`all`, `noise_strong`). On test, `channel_dropout` (0.941) and `jitter` (0.938) are within one std of `none` (0.942) but not better.
- **The best augmentation on validation is `scaling` (0.965).** [Report 5](05_final_test.md) therefore compares it with `none` on test.
- **The validation-to-test gap is about 0.03 for every setting.** Test subjects 9 and 10 are harder than validation subjects 7 and 8. Seed variance is also about 10× larger on test (std 0.013 vs 0.001 for `none`). Seed 42 is the weakest test seed in several settings (e.g. none 0.924, scaling 0.916). Test differences smaller than about 0.015 should not be treated as meaningful.
- **Augmentation slows convergence.** `noise_strong` needed about 34 epochs, and one seed used all 50.
- Augmentation is still worth using. It changes **robustness** a lot, in ways that clean scores do not show ([report 3](03_robustness.md)).
