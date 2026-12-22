"""Recurrent experiments on RecGym wrist data, separate from the shared sensor study.

From the repository root, run python scripts/recurrent_experiments.py --mode MODE.
    --mode augmentation  # validation screening and repeats at four seconds
    --mode window        # validation at five durations, reusing four-second runs
    --mode robustness    # validation only, including missing sensors and noise
    --mode final         # clean test, fixed configurations and seeds
    --mode summary       # tables and figures from all existing results

Use --dry-run to list the plan without loading data or writing. For a fresh
study choose a new --source throughout and add --train-missing to augmentation
and then window. Existing checkpoints are reused. Keep the default report
locations for summary to find final and robustness exports automatically.
The original training device and library versions were not saved in checkpoints.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recgym.augmentation import AUGMENTATIONS
from recgym.corruption import corrupt_partition
from recgym.evaluation import plot_confusion_matrix, save_evaluation
from recgym.pipeline import evaluate_partition, prepare_data
from recgym.recurrent_models import GRUClassifier, LSTMClassifier
from recgym.recurrent_training import predict
from train_recurrent import AUGMENTATION_SETTINGS, run_directory, train

SEEDS = (42, 43, 44)
REPEATS = {
    "lstm": ("none", "jitter", "channel_dropout"),
    "gru": ("none", "noise_strong", "all"),
}
# Fixed by validation in the original study. Never select using the test scores.
SELECTED = {"lstm": "channel_dropout", "gru": "all"}
FINAL = {
    ("lstm", "none"): "LSTM baseline",
    ("lstm", "channel_dropout"): "LSTM dropout",
    ("gru", "none"): "GRU baseline",
    ("gru", "all"): "GRU all",
}
NOISE = (0.1, 0.25, 0.5, 1.0)
SENSORS = ("accelerometer", "gyroscope", "capacitance")
MODES = ("augmentation", "window", "robustness", "final", "summary")


def plan(mode):
    """Yield (model, augmentation, seed, seconds) in screening then repeat order."""
    for seed in SEEDS:
        if mode == "augmentation":
            for model, repeats in REPEATS.items():
                for aug in AUGMENTATION_SETTINGS if seed == 42 else repeats:
                    yield model, aug, seed, 4
        elif mode == "window":
            for model, aug in SELECTED.items():
                for seconds in (2, 3, 4, 6, 8):
                    # Include the existing four-second repeats for the paired comparison.
                    if seed == 42 or seconds in (4, 3 if model == "lstm" else 6):
                        yield model, aug, seed, seconds
        else:
            for model, aug in FINAL:
                yield model, aug, seed, 4


def conditions():
    yield "clean", {}
    for sigma in NOISE:
        yield f"noise_{sigma}", {"noise_sigma": sigma}
    for sensor in SENSORS:
        yield f"missing_{sensor}", {"dropped": [sensor]}


def checkpoint(folder):
    return torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)


def training_rows(root, mode, train_missing=False):
    rows = []
    for model, aug, seed, seconds in plan(mode):
        folder = run_directory(root, model, aug, seed, seconds)
        if not folder.exists() and train_missing and (mode == "augmentation" or seconds != 4):
            train(model, aug, seed, seconds, root=root)
        history = pd.read_csv(folder / "history.csv").set_index("epoch")
        saved = checkpoint(folder)
        # fit_model requires a gain > 1e-4, so idxmax can select a different epoch.
        best = history.loc[saved["best_epoch"]]
        if not np.isclose(best.val_macro_f1, saved["best_validation_macro_f1"]):
            raise ValueError(f"History and checkpoint disagree in {folder}")
        rows.append(dict(model=model, augmentation=aug, seed=seed, seconds=seconds,
                         best_epoch=saved["best_epoch"], val_accuracy=best.val_accuracy,
                         val_macro_f1=best.val_macro_f1))
    return pd.DataFrame(rows)


def load_model(folder, model, aug, data, device):
    saved = checkpoint(folder)
    for key in ("channels", "classes"):
        if tuple(saved[key]) != tuple(data[key]):
            raise ValueError(f"Unexpected {key} in {folder}")
    expected = {key: {**AUGMENTATIONS[key][1], **params}
                for key, params in (AUGMENTATION_SETTINGS[aug] or {}).items()}
    if (saved["augmentation"] or {}) != expected:
        raise ValueError(f"Unexpected augmentation in {folder}")
    cls = LSTMClassifier if model == "lstm" else GRUClassifier
    net = cls(len(data["channels"]), len(data["classes"]))
    net.load_state_dict(saved["model_state_dict"])
    return net.to(device).eval()


def evaluate(args):
    data = prepare_data("configs/baseline.yaml")
    final = args.mode == "final"
    partition = "test" if final else "validation"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for model, aug, seed, seconds in plan(args.mode):
        folder = run_directory(args.source, model, aug, seed, seconds)
        net = load_model(folder, model, aug, data, device)
        name = FINAL[model, aug]
        print(f"{partition}: {name}, seed {seed}", flush=True)
        if final:
            predictions = predict(net, data[partition]["X"], device)
            result = evaluate_partition(data, predictions, partition)
            save_evaluation(result, args.output / model / aug / f"seed_{seed}")
            rows.append(dict(model=name, seed=seed, test_accuracy=result["accuracy"],
                             test_macro_f1=result["macro_f1"]))
        else:
            for condition, kwargs in conditions():
                sample = corrupt_partition(data, partition, seed=args.noise_seed, **kwargs)
                predictions = predict(net, sample[partition]["X"], device)
                result = evaluate_partition(sample, predictions, partition)
                rows.append(dict(model=name, seed=seed, condition=condition,
                                 accuracy=result["accuracy"], macro_f1=result["macro_f1"]))
    runs = pd.DataFrame(rows)
    if not final:
        clean = runs[runs.condition == "clean"].set_index(["model", "seed"]).macro_f1
        runs = runs.join(clean.rename("clean_f1"), on=["model", "seed"])
        runs["f1_drop"] = runs.clean_f1 - runs.macro_f1
    return runs


def summarize(runs, keys, metrics):
    grouped = runs.groupby(keys, sort=False)[metrics]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=0).add_suffix("_std"))
    summary.insert(0, "seeds", grouped.size())
    return summary.reset_index()


def comparison(table, path, ylabel, kind="bar"):
    ax = Figure(figsize=(10, 5), layout="constrained").subplots()
    table.plot(kind=kind, ax=ax, rot=25 if kind == "bar" else 0)
    ax.set_ylabel(ylabel)
    ax.figure.savefig(path, dpi=150)


def final_details(source, out):
    """Pool confusion counts before normalization, average class scores by seed."""
    frames = []
    for (model, aug), name in FINAL.items():
        counts = []
        for seed in SEEDS:
            folder = source / model / aug / f"seed_{seed}"
            frame = pd.read_csv(folder / "per_class.csv")
            frames.append(frame.assign(model=name, seed=seed))
            counts.append(pd.read_csv(folder / "confusion_matrix.csv", index_col=0))
        total = sum(counts)
        normalized = total.div(total.sum(axis=1), axis=0).fillna(0)
        pooled = {"classes": list(total.index), "confusion_matrix": total.to_numpy(),
                  "confusion_matrix_normalized": normalized.to_numpy()}
        ax = plot_confusion_matrix(pooled, normalized=True)
        ax.set_title(f"{name} — clean test, seeds pooled")
        ax.figure.savefig(out / f"{model}_{aug}_confusion.png", dpi=150, bbox_inches="tight")
        plt.close(ax.figure)
    classes = pd.concat(frames, ignore_index=True)
    classes.to_csv(out / "test_per_class_runs.csv", index=False)
    means = summarize(classes, ["model", "label_id", "activity"], ["precision", "recall", "f1"])
    support = classes[["model", "label_id", "support"]].drop_duplicates()
    means = means.merge(support, on=["model", "label_id"], validate="one_to_one")
    means.to_csv(out / "test_per_class_summary.csv", index=False)
    comparison(means.pivot(index="activity", columns="model", values="f1_mean"),
               out / "per_class.png", "Mean test F1")


def report(mode, runs, out):
    keys, metrics = {
        "augmentation": (["model", "augmentation"], ["val_accuracy", "val_macro_f1"]),
        "window": (["model", "seconds"], ["val_accuracy", "val_macro_f1"]),
        "robustness": (["model", "condition"], ["accuracy", "macro_f1", "f1_drop"]),
        "final": (["model"], ["test_accuracy", "test_macro_f1"]),
    }[mode]
    summary = summarize(runs, keys, metrics)
    runs.to_csv(out / "runs.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False))
    if mode in ("augmentation", "window"):
        index = keys[1]
        screen = runs[runs.seed == 42].pivot(index=index, columns="model", values="val_macro_f1")
        comparison(screen, out / "screen.png", "Validation macro-F1 (seed 42)")
        repeated = summary[summary.seeds == len(SEEDS)]
        table = repeated.pivot(index=index, columns="model", values="val_macro_f1_mean")
        comparison(table, out / "repeated.png", "Mean validation macro-F1 (3 seeds, blanks untested)")
    elif mode == "robustness":
        table = summary.pivot(index="condition", columns="model", values="macro_f1_mean")
        table.to_csv(out / "macro_f1_table.csv")
        curve = table.loc[["clean"] + [f"noise_{s}" for s in NOISE]].copy()
        curve.index = pd.Index([0, *NOISE], name="Gaussian noise sigma")
        comparison(curve, out / "noise_curve.png", "Mean validation macro-F1", "line")
        comparison(table.loc[[f"missing_{s}" for s in SENSORS]], out / "missing_sensors.png",
                   "Mean validation macro-F1")
    else:
        comparison(summary.set_index("model")[["test_accuracy_mean", "test_macro_f1_mean"]],
                   out / "final.png", "Mean clean test score")


def run_summary(args):
    """Accept both the original recurrent exports and this runner's default layout."""
    for mode in ("augmentation", "window", "robustness", "final"):
        out = args.output / mode
        out.mkdir()
        if mode in ("augmentation", "window"):
            runs = training_rows(args.source, mode)
        else:
            path = args.source / mode / "runs.csv"
            if not path.exists():
                legacy = ("final_test/test_runs.csv" if mode == "final"
                          else "robustness_validation_3seeds.csv")
                path = args.source / legacy
            runs = pd.read_csv(path)
            if mode == "final":
                final_details(path.parent, out)
        report(mode, runs, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--source", type=Path, default=Path("outputs/recurrent"),
                        help="Root for checkpoints, histories and saved evaluation results")
    parser.add_argument("--output", type=Path, help="New report directory (default: SOURCE/MODE)")
    parser.add_argument("--train-missing", action="store_true",
                        help="Train missing runs only (augmentation/window). Existing runs are protected.")
    parser.add_argument("--noise-seed", type=int, default=0,
                        help="Fixed validation corruption seed. Original CSV did not record it. "
                             "Default 0 reproduced the saved validation metrics.")
    parser.add_argument("--dry-run", action="store_true", help="Print the matrix without executing it")
    args = parser.parse_args()
    if args.train_missing and args.mode not in ("augmentation", "window"):
        parser.error("--train-missing only applies to augmentation and window")
    args.source = ROOT / args.source
    args.output = ROOT / args.output if args.output else args.source / args.mode
    if args.dry_run:
        modes = MODES[:-1] if args.mode == "summary" else [args.mode]
        for mode in modes:
            for run in plan(mode):
                print(mode, *run)
            if mode == "robustness":
                print("Validation conditions:", [name for name, _ in conditions()])
        return

    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new --output directory.")
    # Check prerequisites before creating reports or starting any missing runs.
    modes = ("augmentation", "window") if args.mode == "summary" else (args.mode,)
    for mode in modes:
        for run in plan(mode):
            folder = run_directory(args.source, *run)
            if args.train_missing and not folder.exists() and (mode == "augmentation" or run[3] != 4):
                continue
            if not (folder / "checkpoint.pt").is_file():
                parser.error(f"Missing checkpoint in {folder}. Run augmentation before window.")
            if mode in ("augmentation", "window") and not (folder / "history.csv").is_file():
                parser.error(f"Missing history in {folder}")
    args.output.mkdir(parents=True, exist_ok=False)
    settings = {"mode": args.mode, "source": str(args.source), "seeds": SEEDS}
    if args.mode == "robustness":
        settings["noise_seed"] = args.noise_seed
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    if args.mode == "summary":
        run_summary(args)
        return
    if args.mode in ("augmentation", "window"):
        runs = training_rows(args.source, args.mode, args.train_missing)
    else:
        runs = evaluate(args)
    report(args.mode, runs, args.output)
    if args.mode == "final":
        final_details(args.output, args.output)


if __name__ == "__main__":
    main()
