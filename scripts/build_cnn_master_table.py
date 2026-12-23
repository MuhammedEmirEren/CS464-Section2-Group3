"""Build one master table of every CNN experiment result.

Reads the finished outputs of scripts/cnn_experiments.py (outputs/cnn/<mode>)
and of the CNN sensor experiments (outputs/sensor_experiments_cnn/results.csv)
and writes:

    docs/cnn/MASTER_RESULTS.md       one row per configuration and test condition,
                                     mean ± std over seeds plus per-seed test macro-F1
    docs/cnn/data/master_runs.csv    the same rows at seed level (one row per seed)

Run from the repository root after all experiments have finished:

    python scripts/build_cnn_master_table.py
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recgym.cnn_model import CNN1DClassifier  # noqa: E402

BASE = {"position": "wrist", "channels": "combined (7)", "window_seconds": 4,
        "stride_seconds": 2.0, "split": "subject_independent", "test_condition": "clean"}
CHANNEL_COUNT = {"acc": 3, "gyro": 3, "cap": 1, "imu": 6, "combined": 7}
CONFIG_COLUMNS = ["source", "experiment", "setting", "filters", "kernel_size", "dropout",
                  "learning_rate", "weight_decay", "class_weights", "augmentation",
                  "position", "channels", "window_seconds", "stride_seconds", "split",
                  "test_condition"]
METRICS = ["val_macro_f1", "val_accuracy", "test_macro_f1", "test_accuracy", "best_epoch"]


def parameters(filters, kernel_size, in_channels):
    model = CNN1DClassifier(in_channels, 12, filters=filters, kernel_size=kernel_size)
    return sum(p.numel() for p in model.parameters())


def filters_list(value):
    return [int(f) for f in str(value).split("-")] if not isinstance(value, list) else value


def cnn_script_rows(out):
    best = json.loads((out / "tune" / "best_config.json").read_text())
    tuned = {"filters": "-".join(map(str, best["model"]["filters"])),
             "kernel_size": best["model"]["kernel_size"], "dropout": best["model"]["dropout"],
             **best["train"]}
    rows = []

    tune = pd.read_csv(out / "tune" / "runs.csv")
    stage_name = {1: "tune: stage 1 architecture", 2: "tune: stage 2 training",
                  3: "tune: stage 3 confirmation"}
    for r in tune.to_dict("records"):
        rows.append({**BASE, "source": "cnn_experiments", "experiment": stage_name[r["stage"]],
                     "setting": r["run"], "augmentation": "none", **{k: r[k] for k in (
                         "filters", "kernel_size", "dropout", "learning_rate", "weight_decay",
                         "class_weights", "seed", "val_macro_f1", "val_accuracy", "best_epoch",
                         "epochs_run", "train_seconds")}})

    aug = pd.read_csv(out / "augmentation" / "runs.csv")
    for r in aug.to_dict("records"):
        rows.append({**BASE, **tuned, "source": "cnn_experiments", "experiment": "augmentation",
                     "setting": r["augmentation"], **r})

    rob = pd.read_csv(out / "robustness" / "runs.csv")
    for r in rob.to_dict("records"):
        rows.append({**BASE, **tuned, "source": "cnn_experiments", "experiment": "robustness",
                     "setting": r["augmentation"], "augmentation": r["augmentation"],
                     "test_condition": r["condition"], "seed": r["seed"],
                     "test_macro_f1": r["test_macro_f1"], "test_accuracy": r["test_accuracy"]})

    win = pd.read_csv(out / "window" / "runs.csv")
    for r in win.to_dict("records"):
        rows.append({**BASE, **tuned, **r, "source": "cnn_experiments", "experiment": "window",
                     "setting": f"{r['window_seconds']}s", "augmentation": "none"})

    final = pd.read_csv(out / "final" / "runs.csv")
    for r in final.to_dict("records"):
        rows.append({**BASE, **tuned, **r, "source": "cnn_experiments", "experiment": "final",
                     "setting": r["augmentation"]})
    return rows, tuned


def sensor_rows(path):
    table = pd.read_csv(path)
    rows = []
    for r in table.to_dict("records"):
        h = json.loads(r["hparams"])
        rows.append({
            "source": "sensor_experiments", "experiment": r["experiment"],
            "setting": f"{r['position']}-{r['modality']}-w{r['window_seconds']:g}-s{r['stride_seconds']:g}-{r['split_protocol']}",
            "filters": "-".join(map(str, h["model"]["filters"])),
            "kernel_size": h["model"]["kernel_size"], "dropout": h["model"]["dropout"],
            "learning_rate": h["train"]["learning_rate"], "weight_decay": h["train"]["weight_decay"],
            "class_weights": h["train"]["class_weights"], "augmentation": "none",
            "position": r["position"],
            "channels": f"{r['modality']} ({CHANNEL_COUNT[r['modality']]})",
            "window_seconds": r["window_seconds"], "stride_seconds": r["stride_seconds"],
            "split": r["split_protocol"], "test_condition": r["test_condition"],
            "seed": r["seed"], "val_macro_f1": r["val_macro_f1"],
            "test_macro_f1": r["test_macro_f1"], "test_accuracy": r["test_accuracy"],
        })
    frame = pd.DataFrame(rows)
    # The same run is listed under several experiments (e.g. the wrist baseline in
    # modality, placement, window and robustness): keep it once, naming them all.
    keys = [c for c in CONFIG_COLUMNS if c not in ("experiment", "setting")] + ["seed"]
    experiments = frame.groupby(keys, sort=False)["experiment"].agg(lambda s: " + ".join(dict.fromkeys(s)))
    frame = frame.drop_duplicates(keys).drop(columns="experiment").merge(
        experiments.reset_index(), on=keys)
    return frame.to_dict("records")


def fmt(mean, std, digits=3):
    if pd.isna(mean):
        return "—"
    return f"{mean:.{digits}f} ± {std:.{digits}f}" if pd.notna(std) and std > 0 else f"{mean:.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cnn", default="outputs/cnn")
    parser.add_argument("--sensor", default="outputs/sensor_experiments_cnn/results.csv")
    parser.add_argument("--markdown", default="docs/cnn/MASTER_RESULTS.md")
    parser.add_argument("--csv", default="docs/cnn/data/master_runs.csv")
    args = parser.parse_args()

    script_rows, tuned = cnn_script_rows(ROOT / args.cnn)
    runs = pd.DataFrame(script_rows + sensor_rows(ROOT / args.sensor))
    runs["parameters"] = [
        parameters(filters_list(r.filters), int(r.kernel_size), int(r.channels.split("(")[1][:-1]))
        for r in runs.itertuples()
    ]
    runs["class_weights"] = runs["class_weights"].astype(bool)
    for column in METRICS + ["epochs_run", "train_seconds", "timesteps", "train_windows"]:
        if column not in runs:
            runs[column] = pd.NA
    runs = runs[CONFIG_COLUMNS + ["parameters", "seed"] + METRICS + ["epochs_run", "train_seconds"]]
    csv_path = ROOT / args.csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(csv_path, index=False)

    group = CONFIG_COLUMNS + ["parameters"]
    grouped = runs.groupby(group, sort=False, dropna=False)
    summary = grouped[METRICS].agg(["mean", lambda s: s.std(ddof=0)])
    seeds = grouped["seed"].agg(lambda s: len(s))
    per_seed = grouped.apply(
        lambda g: " / ".join(f"{v:.3f}" for v in g.sort_values("seed")["test_macro_f1"])
        if g["test_macro_f1"].notna().any() else
        " / ".join(f"{v:.3f}" for v in g.sort_values("seed")["val_macro_f1"]) + " (val)",
        include_groups=False)

    prefixes = {"tune: stage 1 architecture": "T1", "tune: stage 2 training": "T2",
                "tune: stage 3 confirmation": "T3", "augmentation": "A", "robustness": "R",
                "window": "W", "final": "F"}
    counters, lines = {}, []
    header = ["ID", "Source / experiment", "Setting", "Filters", "k", "Drop", "LR", "WD", "CW",
              "Train aug.", "Position", "Channels", "Window / stride", "Split", "Test condition",
              "Params", "Seeds", "Val macro-F1", "Val acc.", "Test macro-F1", "Test acc.",
              "Best epoch", "Per-seed macro-F1 (42 / 43 / 44)", "Note"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    tuned_key = (tuned["filters"], tuned["kernel_size"], tuned["dropout"], tuned["learning_rate"],
                 tuned["weight_decay"], tuned["class_weights"])
    for index, row in summary.iterrows():
        cfg = dict(zip(group, index))
        prefix = prefixes[cfg["experiment"]] if cfg["source"] == "cnn_experiments" else "S"
        counters[prefix] = counters.get(prefix, 0) + 1
        note = ""
        key = (cfg["filters"], cfg["kernel_size"], cfg["dropout"], cfg["learning_rate"],
               cfg["weight_decay"], cfg["class_weights"])
        if prefix == "T3" and key == tuned_key:
            note = "**selected**"
        elif prefix == "F" and cfg["setting"] == "none":
            note = "**final CNN**"
        elif prefix == "F":
            note = "best aug. on val"
        source = "cnn" if cfg["source"] == "cnn_experiments" else "sensor"
        cells = [
            f"{prefix}-{counters[prefix]:02d}", f"{source}: {cfg['experiment']}", cfg["setting"],
            cfg["filters"], str(cfg["kernel_size"]), f"{cfg['dropout']:g}",
            f"{cfg['learning_rate']:g}", f"{cfg['weight_decay']:g}",
            "yes" if cfg["class_weights"] else "no", cfg["augmentation"], cfg["position"],
            cfg["channels"], f"{cfg['window_seconds']:g} s / {cfg['stride_seconds']:g} s",
            "subject" if cfg["split"] == "subject_independent" else "random window",
            cfg["test_condition"], f"{cfg['parameters']:,}", str(seeds[index]),
            *(fmt(row[(m, "mean")], row[(m, "<lambda_0>")]) for m in METRICS[:4]),
            fmt(row[("best_epoch", "mean")], row[("best_epoch", "<lambda_0>")], 1),
            per_seed[index], note,
        ]
        lines.append("| " + " | ".join(cells) + " |")

    intro = f"""# CNN master results table

Every CNN result in the repository, in one table: **{len(summary)} rows**, one per configuration and test condition, built from **{len(runs)} seed-level results**.
Regenerate with `python scripts/build_cnn_master_table.py`. The seed-level rows are in [`data/master_runs.csv`](data/master_runs.csv).

How to read it:

- **ID prefixes:** T1, T2 and T3 = tuning stages 1–3 · A = augmentation · R = robustness · W = window length · F = final test report (all from `scripts/cnn_experiments.py`) · S = cross-model sensor experiments (`scripts/sensor_experiments.py --model cnn`).
- **Metrics** are mean ± std over seeds, with a population std (ddof = 0). "—" means not measured. Tuning stages 1–2 are validation-only, and robustness and final rows only re-evaluate saved checkpoints on test. The per-seed column shows test macro-F1, or validation macro-F1 marked "(val)" when there is no test score.
- **Fixed for every row:** 20 Hz, 12 classes, Adam, batch 64, up to 50 epochs, early stopping with patience 8 on validation macro-F1. Subject split: train 1–6 / val 7–8 / test 9–10. Random split: stratified 60/20/20.
- **Test conditions:** `noise_σ` adds Gaussian noise in training standard deviations. `missing_<sensor>` sets that sensor group to the training mean. Corruption seed is 0.
- **Sensor (S) rows** use the shared default CNN from `configs/models.yaml`. When the same run belongs to several sensor experiments (e.g. the wrist baseline), it appears once and the experiment column lists them all.
- Selection uses validation only. Test numbers were never used to choose a setting.

"""
    (ROOT / args.markdown).write_text(intro + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(summary)} rows -> {args.markdown}; {len(runs)} seed rows -> {args.csv}")


if __name__ == "__main__":
    main()
