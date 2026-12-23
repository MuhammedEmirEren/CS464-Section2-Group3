# 5. Final test report

`python scripts/cnn_experiments.py --mode final` · output `outputs/cnn/final/` · raw data [`data/final_summary.csv`](data/final_summary.csv), [`data/final_per_class_mean.csv`](data/final_per_class_mean.csv)

This mode compares the no-augmentation CNN with the best augmented CNN, chosen by mean validation macro-F1. That was **`scaling`** (0.965). Both are the tuned 32-64-64 / k3 / d0.5 model. Results cover the subject-independent test set (subjects 9 and 10, 6,480 windows), 3 seeds each.

## Overall

| Model | Test macro-F1 | Test accuracy |
| ----- | ------------: | ------------: |
| **CNN, no augmentation** | **0.942 ± 0.013** | **0.964 ± 0.001** |
| CNN, amplitude scaling | 0.937 ± 0.015 | 0.962 ± 0.001 |

Per seed (no augmentation): 0.924, 0.953, 0.950.

## Per class (mean over seeds)

| Activity | Support | P (none) | R (none) | **F1 (none)** | F1 (scaling) |
| -------- | ------: | -------: | -------: | ------------: | -----------: |
| Adductor | 199 | 0.919 | 0.564 | **0.698** | 0.681 |
| ArmCurl | 211 | 0.977 | 1.000 | 0.988 | 0.990 |
| BenchPress | 172 | 0.996 | 0.994 | 0.995 | 0.993 |
| LegCurl | 146 | 0.939 | 0.954 | 0.947 | 0.947 |
| LegPress | 212 | 0.998 | 0.980 | 0.989 | 0.990 |
| Null | 3,551 | 0.957 | 0.983 | 0.970 | 0.968 |
| Riding | 434 | 0.972 | 0.976 | 0.974 | 0.971 |
| RopeSkipping | 58 | 0.994 | 0.793 | **0.858** | 0.820 |
| Running | 327 | 1.000 | 0.988 | 0.994 | 0.991 |
| Squat | 291 | 0.996 | 0.939 | 0.967 | 0.963 |
| StairClimber | 430 | 0.967 | 0.997 | 0.981 | 0.984 |
| Walking | 449 | 0.958 | 0.938 | 0.948 | 0.944 |

## Confusion matrix (no augmentation, row-normalized, summed over seeds)

![Confusion matrix, no augmentation](figures/confusion_none.png)

The matrix for the scaling model is in [`figures/confusion_scaling.png`](figures/confusion_scaling.png).

## Findings

- **Ten of the 12 classes have F1 ≥ 0.947.** The machine exercises (BenchPress, LegPress, ArmCurl) and cyclic cardio (Running, StairClimber) are almost perfect.
- **Most errors go to `Null`.** Adductor loses 44 % of its windows to `Null` and RopeSkipping 20 %. Precision for both stays above 0.9, so the model is not over-predicting these classes. It misses them. The likely cause is wrist motion: the adductor machine works the legs and moves the wrist very little, and short skipping bouts look like transitions.
- **Scaling slightly lowers the weakest classes** (RopeSkipping −0.04, Adductor −0.02) and changes little else. This is consistent with the validation choice of `none`.
- **Final CNN figure for the cross-model comparison:** test macro-F1 0.942 ± 0.013, accuracy 0.964 ± 0.001, with 20,204 parameters.
