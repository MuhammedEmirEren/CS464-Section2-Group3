# 6. Cross-model sensor experiments: CNN results

`python scripts/sensor_experiments.py run --experiment all --model cnn --device cuda --store outputs/sensor_experiments_cnn`, then `collect` and `analyze` · output `outputs/sensor_experiments_cnn/` · raw data [`data/sensor_experiments_summary.csv`](data/sensor_experiments_summary.csv)

These are the CNN parts of the shared sensor experiments (`src/recgym/experiments.py`). They use the **shared default CNN** from `configs/models.yaml`, so results are directly comparable with the SVM, LSTM and GRU in the same framework: 64-128-128 filters, kernel 5, dropout 0.3, lr 1e-3, batch 64, up to 50 epochs, patience 8. That model has 127k parameters. It is not the tuned model from reports 1–5, although its clean wrist score (0.944) is almost the same as the tuned model's (0.942). Each setting ran 3 seeds; values are **test macro-F1**.

## Sensor modality (wrist, 4 s)

| Channels | Test macro-F1 | Val macro-F1 |
| -------- | ------------: | -----------: |
| Accelerometer (3) | 0.883 ± 0.017 | 0.866 |
| Gyroscope (3) | 0.844 ± 0.015 | 0.892 |
| Capacitance (1) | 0.414 ± 0.009 | 0.463 |
| **IMU (acc + gyro, 6)** | **0.952 ± 0.006** | 0.960 |
| Combined (IMU + capacitance, 7) | 0.944 ± 0.007 | 0.963 |

![Modality](figures/sensor_modality.png)

The accelerometer and gyroscope complement each other: together they score 0.952, against 0.88 and 0.84 alone. Capacitance alone is weak (0.414) and adds nothing on test (0.944 vs 0.952; the two are within about one std). This matches [report 3](03_robustness.md), where removing capacitance cost only about 0.03.

## Placement (all channels, 4 s)

| Position | Test macro-F1 | Val macro-F1 |
| -------- | ------------: | -----------: |
| **Wrist** | **0.944 ± 0.007** | 0.963 |
| Calf | 0.792 ± 0.010 | 0.863 |
| Pocket | 0.614 ± 0.024 | 0.673 |

![Placement](figures/sensor_placement.png)

The wrist works best by a wide margin. Most exercises in the dataset are distinguished by arm motion, while a pocket sensor barely moves during machine exercises.

## Window length (wrist, all channels, stride = half window)

| Window | 2 s | 3 s | 4 s | 6 s | 8 s |
| ------ | --: | --: | --: | --: | --: |
| Test macro-F1 | 0.931 ± 0.003 | **0.946 ± 0.004** | 0.944 ± 0.007 | 0.935 ± 0.020 | 0.934 ± 0.021 |
| Val macro-F1 | 0.939 | 0.945 | **0.963** | 0.960 | 0.943 |

![Window](figures/sensor_window.png)

This is the same pattern as [report 4](04_window_length.md): 3–6 s is a plateau, 4 s is best on validation, and variance grows at long windows as short activity bouts disappear.

## Split protocol (4 s window, 4 s stride, no overlap)

| Protocol | Test macro-F1 | Test accuracy |
| -------- | ------------: | ------------: |
| Subject-independent (train 1–6 / val 7–8 / test 9–10) | 0.934 ± 0.014 | 0.954 |
| Random window (stratified 60/20/20) | 0.971 ± 0.001 | 0.976 |

![Split](figures/sensor_split.png)

A random split puts windows from the same person and session in both train and test, which inflates macro-F1 by about 3.7 points and hides the variance between subjects (std 0.001 vs 0.014). The subject-independent numbers are the realistic ones.

## Robustness (default CNN, no augmentation)

| Condition | Clean | Noise 0.1 | Noise 0.25 | Noise 0.5 | Noise 1.0 | No acc | No gyro | No cap |
| --------- | ----: | --------: | ---------: | --------: | --------: | -----: | ------: | -----: |
| Test macro-F1 | 0.944 | 0.872 | 0.659 | 0.583 | 0.413 | 0.277 | 0.426 | 0.899 |

![Noise robustness](figures/sensor_robustness_noise.png)
![Missing sensors](figures/sensor_robustness_missing.png)

These are close to the tuned, non-augmented model in [report 3](03_robustness.md): 0.942 / 0.847 / 0.665 / 0.543 / 0.362 / 0.279 / 0.452 / 0.910. The larger default model is slightly more tolerant of heavy noise (0.413 vs 0.362 at σ = 1). Robustness is mostly set by training augmentation, not model size.

The other modality rows (in the summary CSV) show the same trend. Single-sensor models lose a third or more of their macro-F1 at σ = 0.25 (acc 0.883 → 0.565, gyro 0.844 → 0.559). The capacitance-only model falls to about 0.07 at σ ≥ 0.25.

## Errors (baseline wrist setting, summed over seeds)

| True | Predicted | Rate | Count |
| ---- | --------- | ---: | ----: |
| Adductor | Null | 0.379 | 226 |
| RopeSkipping | Running | 0.155 | 27 |
| LegCurl | Null | 0.066 | 29 |
| Walking | Null | 0.045 | 61 |
| Squat | StairClimber | 0.031 | 27 |

![Confusion matrix](figures/sensor_confusion_cnn.png)

Per-class test F1 for the default CNN: Adductor 0.741, RopeSkipping 0.863, LegCurl 0.941, Walking 0.945, and ≥ 0.961 for all other classes. These are the same weak classes as the tuned model ([report 5](05_final_test.md)).
