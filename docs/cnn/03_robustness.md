# 3. Robustness to test-time corruption

`python scripts/cnn_experiments.py --mode robustness` · output `outputs/cnn/robustness/` · raw data [`data/robustness_macro_f1_table.csv`](data/robustness_macro_f1_table.csv), [`data/robustness_summary.csv`](data/robustness_summary.csv)

The 21 models from [report 2](02_augmentation.md) (7 augmentation settings × 3 seeds) were evaluated without retraining on corrupted copies of the test set. Corruption is fixed by seed 0, so every model sees the same corrupted data (`src/recgym/corruption.py`). Noise σ is in training standard deviations. A missing sensor group is set to the training mean.

## Test macro-F1 (mean over 3 seeds)

| Training augmentation | Clean | Noise 0.1 | Noise 0.25 | Noise 0.5 | Noise 1.0 | No accelerometer | No gyroscope | No capacitance |
| --------------------- | ----: | --------: | ---------: | --------: | --------: | ---------------: | -----------: | -------------: |
| none | **0.942** | 0.847 | 0.665 | 0.543 | 0.362 | 0.279 | 0.452 | 0.910 |
| noise (σ 0.05) | 0.926 | 0.880 | 0.653 | 0.541 | 0.346 | 0.275 | 0.418 | 0.872 |
| jitter | 0.938 | 0.840 | 0.665 | 0.567 | 0.376 | 0.263 | 0.431 | 0.903 |
| scaling | 0.937 | 0.850 | 0.651 | 0.535 | 0.344 | 0.278 | 0.441 | 0.908 |
| channel_dropout | 0.941 | 0.815 | 0.631 | 0.466 | 0.333 | 0.581 | **0.662** | **0.916** |
| all | 0.927 | 0.869 | 0.622 | 0.449 | 0.326 | **0.589** | 0.639 | 0.898 |
| noise_strong (σ 0.2) | 0.923 | **0.887** | **0.798** | **0.641** | **0.430** | 0.271 | 0.388 | 0.869 |

Bold marks the best value in each column. Per-seed std is in `data/robustness_summary.csv`. It is 0.003–0.045, and mostly below 0.03.

![Noise robustness](figures/noise_curve.png)

## Findings

- **Without augmentation, the CNN is fragile to noise.** Macro-F1 drops from 0.942 to 0.847 at σ = 0.1 and to 0.665 at σ = 0.25. Accuracy falls more slowly (0.964 → 0.836 at σ = 0.25) because the model falls back to the majority class `Null`: its share of predictions rises from 57 % on clean data to 68 % at σ = 0.25 (seed 42).
- **Strong training noise is the only setting that helps across the noise range.** It gains +0.13 at σ = 0.25 and +0.10 at σ = 0.5, at a cost of 0.019 clean macro-F1. Weak training noise (σ = 0.05) helps only at σ = 0.1 (+0.03). This confirms that the default noise strength was too weak to explain robustness at higher noise levels.
- **Channel dropout is what helps when a sensor is missing.** Without the accelerometer, macro-F1 roughly doubles (0.279 → 0.581). Without the gyroscope it rises from 0.452 to 0.662. This costs almost nothing on clean data (0.941), but channel dropout is the worst setting under heavy noise (0.466 at σ = 0.5).
- **`all` behaves like channel dropout.** It gets the missing-sensor benefit, but its noise is the weak σ = 0.05, so it only helps at σ = 0.1 and is below `none` from σ = 0.25.
- **The model barely needs capacitance.** Removing it costs only 0.01–0.05. Without augmentation it costs 0.032. The accelerometer is the most important sensor, then the gyroscope.
- **No single augmentation is best for every condition.** For an expected deployment problem, choose noise_strong for noisy sensors and channel_dropout for unreliable or missing sensors. Combining strong noise with channel dropout was not tested and is a natural next experiment.
