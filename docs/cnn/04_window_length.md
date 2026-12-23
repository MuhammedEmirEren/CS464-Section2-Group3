# 4. Window length

`python scripts/cnn_experiments.py --mode window` · output `outputs/cnn/window/` · raw data [`data/window_summary.csv`](data/window_summary.csv)

The tuned CNN was retrained without augmentation at 5 window lengths, with stride equal to half the window and 3 seeds each. Global average pooling lets the same architecture handle every length. No window length was skipped: every class stayed present at every length.

## Results

| Window | Timesteps | Train windows | Val macro-F1 | Test macro-F1 | Test accuracy |
| -----: | --------: | ------------: | -----------: | ------------: | ------------: |
| 2 s | 40 | 48,297 | 0.935 ± 0.004 | 0.922 ± 0.012 | 0.946 ± 0.004 |
| 3 s | 60 | 31,383 | 0.944 ± 0.006 | 0.926 ± 0.012 | 0.954 ± 0.004 |
| **4 s** | 80 | 22,901 | 0.970 ± 0.001 | **0.942 ± 0.013** | 0.964 ± 0.001 |
| 6 s | 120 | 14,477 | **0.971 ± 0.004** | 0.929 ± 0.021 | 0.966 ± 0.003 |
| 8 s | 160 | 10,299 | 0.925 ± 0.013 | 0.881 ± 0.013 | **0.970 ± 0.004** |

Test per-class F1 for selected lengths (mean over seeds; test support in brackets):

| Window | Adductor | RopeSkipping | LegCurl | Walking | Null |
| -----: | -------: | -----------: | ------: | ------: | ---: |
| 2 s | 0.643 (441) | 0.845 (160) | 0.914 | 0.929 | 0.954 |
| 4 s | 0.698 (199) | 0.858 (58) | 0.947 | 0.948 | 0.970 |
| 8 s | 0.545 (72) | **0.172 (10)** | 0.968 | 0.970 | 0.975 |

## Findings

- **4 s and 6 s tie on validation** (0.970 vs 0.971, within one std). 4 s is best on test and also gives the most stable results across seeds.
- **Short windows (2–3 s) lose about 0.03 on validation.** They contain less than one repetition of the slower exercises, so per-class F1 drops for most activities, even though there are twice as many training windows.
- **At 8 s, accuracy and macro-F1 move in opposite directions.** Accuracy is highest (0.970) but macro-F1 falls to 0.881. Long windows help most classes, but windowing restarts at every activity change, so short activity bouts disappear. Only 10 RopeSkipping test windows remain and RopeSkipping F1 collapses to 0.17. Adductor falls to 0.55. Macro-F1 weights every class equally, so it shows this loss.
- **Caveat:** the architecture and training settings were tuned at 4 s, which slightly favours 4 s in this comparison. The sensor experiments repeat the window sweep with the untuned default CNN ([report 6](06_sensor_experiments.md)). There, 3 s and 4 s tie (0.946 vs 0.944 test) and the same 8 s pattern appears.

**Recommendation:** keep the 4 s window and 2 s stride from the baseline.
