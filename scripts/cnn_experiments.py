"""1D CNN experiments: tuning, augmentation, robustness, window length, final report.

Run from the repository root, in this order (later modes read earlier outputs):

    python scripts/cnn_experiments.py --mode tune
    python scripts/cnn_experiments.py --mode augmentation
    python scripts/cnn_experiments.py --mode robustness
    python scripts/cnn_experiments.py --mode window
    python scripts/cnn_experiments.py --mode final

Model selection uses validation macro-F1 only. Test metrics are recorded for the
fixed experiment settings, never used to choose among them. --quick runs a tiny
version (2 epochs, 1 seed, reduced grids) to check the plumbing.
"""

import argparse
import json
import os
import random
import sys

# Required by cuBLAS for deterministic GPU results; must be set before CUDA starts.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recgym import evaluate_partition, load_config, prepare_data, save_evaluation
from recgym.augmentation import Augmenter
from recgym.cnn_model import CNN1DClassifier, build_cnn
from recgym.corruption import corrupt_partition
from recgym.evaluation import plot_confusion_matrix
from recgym.labels import CLASSES
from recgym.recurrent_training import (
    class_weights_from_data,
    create_dataloaders,
    fit_model,
    predict,
)


SEEDS = (42, 43, 44)
BATCH_SIZE = 64
EPOCHS = 50
PATIENCE = 8

DEFAULT_MODEL = {"filters": [64, 128, 128], "kernel_size": 5, "dropout": 0.3}
DEFAULT_TRAIN = {"learning_rate": 1e-3, "weight_decay": 0.0, "class_weights": False}

TUNE_MODEL_GRID = [
    {"filters": filters, "kernel_size": kernel, "dropout": dropout}
    for filters in ([32, 64, 64], [64, 128, 128], [64, 128, 128, 256])
    for kernel in (3, 5, 7)
    for dropout in (0.3, 0.5)
]
TUNE_TRAIN_GRID = [
    {"learning_rate": lr, "weight_decay": wd, "class_weights": cw}
    for lr in (1e-3, 3e-4)
    for wd in (0.0, 1e-4)
    for cw in (False, True)
]

# Default strengths from recgym.augmentation.AUGMENTATIONS.
AUGMENTATION_SETTINGS = {
    "none": None,
    "noise": {"gaussian_noise": {}},
    "jitter": {"jitter": {}},
    "scaling": {"amplitude_scaling": {}},
    "channel_dropout": {"channel_dropout": {}},
    "all": {"jitter": {}, "amplitude_scaling": {}, "channel_dropout": {}, "gaussian_noise": {}},
    # Stronger training noise, to test whether weak training noise explains
    # poor robustness at high test-time noise. Last, so earlier colors stay fixed.
    "noise_strong": {"gaussian_noise": {"sigma": 0.2}},
}
# Tuning stage 3: re-run the best single-seed candidates with every seed.
TUNE_CONFIRM_TOP = 3

NOISE_LEVELS = (0.0, 0.1, 0.25, 0.5, 1.0)
MISSING_SENSORS = ("accelerometer", "gyroscope", "capacitance")
CORRUPTION_SEED = 0
WINDOW_SECONDS = (2, 3, 4, 6, 8)

# Categorical series colors (fixed order), one per augmentation setting.
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6")
SERIES_MARKERS = ("o", "s", "^", "D", "v", "P", "X")


# ---------------------------------------------------------------- helpers

def set_seed(seed):
    """Seed every generator and force deterministic GPU kernels.

    Without this, identical runs on CUDA differed by ~1.5 macro-F1 points.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def new_output_dir(path):
    """Create an output directory, refusing to mix with an earlier run."""
    path = resolve(path)
    if (path / "runs.csv").exists() or (path / "summary.csv").exists():
        raise FileExistsError(f"{path} already holds results; choose a new --output.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def summarize(runs, keys, metrics):
    """Mean and std over seeds for each setting."""
    grouped = runs.groupby(keys, sort=False)[metrics]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=0).add_suffix("_std"))
    summary.insert(0, "seeds", grouped.size())
    ordered = ["seeds"] + [f"{m}_{s}" for m in metrics for s in ("mean", "std")]
    return summary[ordered].reset_index()


def train_run(data, model_cfg, train_cfg, aug_cfg, seed, run_dir, args):
    """Train one CNN, save checkpoint/history/validation evaluation, return (model, row)."""
    set_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    loaders = create_dataloaders(data, batch_size=BATCH_SIZE, seed=seed)
    model = build_cnn(data, **model_cfg).to(args.device)
    augmenter = Augmenter.from_config(aug_cfg, seed=seed, device=args.device.type)
    weights = class_weights_from_data(data) if train_cfg["class_weights"] else None

    start = perf_counter()
    history = fit_model(
        model, data, loaders, args.device,
        epochs=args.epochs, patience=args.patience,
        learning_rate=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
        class_weights=weights,
        augmenter=augmenter,
        checkpoint_path=run_dir / "checkpoint.pt",
    )
    train_seconds = perf_counter() - start
    history = pd.DataFrame(history)
    history.to_csv(run_dir / "history.csv", index=False)

    validation = evaluate_partition(data, predict(model, data["validation"]["X"], args.device), "validation")
    save_evaluation(validation, run_dir / "validation")
    row = {
        "seed": seed,
        "val_accuracy": validation["accuracy"],
        "val_macro_f1": validation["macro_f1"],
        "best_epoch": int(history["val_macro_f1"].idxmax()) + 1,
        "epochs_run": len(history),
        "train_seconds": round(train_seconds, 2),
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_windows": len(data["train"]["y"]),
    }
    return model, row


def test_run(data, model, run_dir, args, name="test"):
    test = evaluate_partition(data, predict(model, data["test"]["X"], args.device), "test")
    save_evaluation(test, run_dir / name)
    return {"test_accuracy": test["accuracy"], "test_macro_f1": test["macro_f1"]}


def load_best_config(args):
    if args.quick and not resolve(args.tuned).exists():
        print("Quick run without tuning results: using default CNN settings.")
        return {"model": DEFAULT_MODEL, "train": DEFAULT_TRAIN}
    path = resolve(args.tuned)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run --mode tune first or pass --tuned.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(checkpoint_path, data, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if tuple(checkpoint["channels"]) != tuple(data["channels"]):
        raise ValueError(f"{checkpoint_path} was trained on channels {checkpoint['channels']}.")
    model = CNN1DClassifier(**checkpoint["model_hparams"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


# ---------------------------------------------------------------- modes

def run_tune(args):
    """Stage 1: architecture grid (1 seed). Stage 2: training grid on the best
    architecture (1 seed). Stage 3: the top candidates from stages 1-2 with
    every seed; the best mean validation macro-F1 is selected."""
    out = new_output_dir(args.output)
    data = prepare_data(args.config)
    seed = args.seeds[0]
    model_grid, train_grid = TUNE_MODEL_GRID, TUNE_TRAIN_GRID
    if args.quick:
        model_grid, train_grid = model_grid[:2], train_grid[:2]

    rows = []
    for i, model_cfg in enumerate(model_grid):
        print(f"\n[tune stage 1 {i + 1}/{len(model_grid)}] {model_cfg}")
        _, row = train_run(data, model_cfg, DEFAULT_TRAIN, None, seed, out / f"model_{i:02d}", args)
        rows.append({"stage": 1, "run": f"model_{i:02d}", **model_cfg, **DEFAULT_TRAIN, **row})
    best_model = model_grid[int(np.argmax([r["val_macro_f1"] for r in rows]))]

    stage2 = []
    for i, train_cfg in enumerate(train_grid):
        print(f"\n[tune stage 2 {i + 1}/{len(train_grid)}] {best_model} {train_cfg}")
        _, row = train_run(data, best_model, train_cfg, None, seed, out / f"train_{i:02d}", args)
        stage2.append({"stage": 2, "run": f"train_{i:02d}", **best_model, **train_cfg, **row})

    # Stage 3: confirm the top distinct candidates with every seed.
    candidates = []
    for row in sorted(rows + stage2, key=lambda r: -r["val_macro_f1"]):
        candidate = ({key: row[key] for key in DEFAULT_MODEL}, {key: row[key] for key in DEFAULT_TRAIN})
        if candidate not in candidates:
            candidates.append(candidate)
    candidates = candidates[:1 if args.quick else TUNE_CONFIRM_TOP]
    stage3, means = [], []
    for i, (model_cfg, train_cfg) in enumerate(candidates):
        scores = []
        for s in args.seeds:
            print(f"\n[tune stage 3 candidate {i + 1}/{len(candidates)}, seed {s}] {model_cfg} {train_cfg}")
            _, row = train_run(data, model_cfg, train_cfg, None, s, out / f"confirm_{i:02d}" / f"seed_{s}", args)
            stage3.append({"stage": 3, "run": f"confirm_{i:02d}", **model_cfg, **train_cfg, **row})
            scores.append(row["val_macro_f1"])
        means.append((float(np.mean(scores)), float(np.std(scores))))
    best_index = int(np.argmax([m for m, _ in means]))
    best_model, best_train = candidates[best_index]

    runs = pd.DataFrame(rows + stage2 + stage3)
    runs["filters"] = runs["filters"].map(lambda f: "-".join(map(str, f)))
    runs.to_csv(out / "runs.csv", index=False)
    result = {
        "model": best_model,
        "train": best_train,
        "validation_macro_f1_mean": means[best_index][0],
        "validation_macro_f1_std": means[best_index][1],
        "seeds": list(args.seeds),
        "candidates": [
            {"model": m, "train": t, "val_macro_f1_mean": mean, "val_macro_f1_std": std}
            for (m, t), (mean, std) in zip(candidates, means)
        ],
        "config": args.config,
    }
    write_json(out / "best_config.json", result)
    print(f"\nBest CNN: {result}\nSaved {out / 'best_config.json'}")


def run_augmentation(args):
    out = new_output_dir(args.output)
    data = prepare_data(args.config)
    best = load_best_config(args)
    rows = []
    for name, aug_cfg in AUGMENTATION_SETTINGS.items():
        for seed in args.seeds:
            print(f"\n[augmentation {name}, seed {seed}]")
            run_dir = out / name / f"seed_{seed}"
            model, row = train_run(data, best["model"], best["train"], aug_cfg, seed, run_dir, args)
            row.update(test_run(data, model, run_dir, args))
            rows.append({"augmentation": name, **row})
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    summary = summarize(
        runs, ["augmentation"],
        ["val_macro_f1", "val_accuracy", "test_macro_f1", "test_accuracy", "best_epoch"],
    )
    summary.to_csv(out / "summary.csv", index=False)
    write_json(out / "settings.json", {"best_config": best, "augmentations": AUGMENTATION_SETTINGS,
                                       "config": args.config, "seeds": list(args.seeds)})
    print(summary.to_string(index=False))


def run_robustness(args):
    """Evaluate trained augmentation-experiment models on corrupted test data."""
    out = new_output_dir(args.output)
    source = resolve(args.source)
    data = prepare_data(args.config)
    conditions = [("clean", {})]
    conditions += [(f"noise_{s:g}", {"noise_sigma": s}) for s in NOISE_LEVELS if s > 0]
    conditions += [(f"missing_{g}", {"dropped": [g]}) for g in MISSING_SENSORS]
    corrupted = {
        name: corrupt_partition(data, "test", seed=CORRUPTION_SEED, **kwargs)
        for name, kwargs in conditions
    }

    rows = []
    for name in AUGMENTATION_SETTINGS:
        for checkpoint in sorted((source / name).glob("seed_*/checkpoint.pt")):
            seed = int(checkpoint.parent.name.removeprefix("seed_"))
            model = load_model(checkpoint, data, args.device)
            for condition, kwargs in conditions:
                corrupted_data = corrupted[condition]
                y_pred = predict(model, corrupted_data["test"]["X"], args.device)
                result = evaluate_partition(corrupted_data, y_pred, "test")
                save_evaluation(result, out / name / f"seed_{seed}" / condition)
                rows.append({
                    "augmentation": name, "seed": seed, "condition": condition,
                    "noise_sigma": kwargs.get("noise_sigma", 0.0),
                    "dropped": "+".join(kwargs.get("dropped", [])),
                    "test_accuracy": result["accuracy"], "test_macro_f1": result["macro_f1"],
                })
            print(f"[robustness] {name} seed {seed}: {len(conditions)} conditions")
    if not rows:
        raise FileNotFoundError(f"No checkpoints under {source}; run --mode augmentation first.")

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    summary = summarize(runs, ["augmentation", "condition"], ["test_macro_f1", "test_accuracy"])
    summary.to_csv(out / "summary.csv", index=False)
    # Compact pivot for the report: rows = training augmentation, columns = test condition.
    pivot = summary.pivot(index="augmentation", columns="condition", values="test_macro_f1_mean")
    pivot = pivot.reindex(index=[a for a in AUGMENTATION_SETTINGS if a in pivot.index],
                          columns=[c for c, _ in conditions])
    pivot.round(4).to_csv(out / "macro_f1_table.csv")
    write_json(out / "settings.json", {"source": str(source), "conditions": dict(conditions),
                                       "corruption_seed": CORRUPTION_SEED, "config": args.config})
    plot_noise_curve(runs, out / "noise_curve.png")
    print(pivot.round(3).to_string())


def plot_noise_curve(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    noise = runs[runs["dropped"] == ""]
    stats = noise.groupby(["augmentation", "noise_sigma"])["test_macro_f1"].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, name in enumerate(a for a in AUGMENTATION_SETTINGS if a in stats.index.get_level_values(0)):
        series = stats.loc[name]
        ax.errorbar(
            series.index, series["mean"], yerr=series["std"].fillna(0),
            color=SERIES_COLORS[i], marker=SERIES_MARKERS[i], markersize=6,
            linewidth=2, capsize=3, label=name,
        )
    ax.set_xlabel("Test-time noise σ (training standard deviations)")
    ax.set_ylabel("Test macro-F1 (mean ± std over seeds)")
    ax.set_title("CNN robustness to sensor noise, by training augmentation")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e0e0e0", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Training augmentation", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_window(args):
    out = new_output_dir(args.output)
    best = load_best_config(args)
    lengths = WINDOW_SECONDS[:2] if args.quick else WINDOW_SECONDS
    rows, skipped = [], {}
    for seconds in lengths:
        config = load_config(args.config)
        config["window"]["duration_seconds"] = seconds
        config["window"]["stride_seconds"] = seconds / 2
        try:
            data = prepare_data(config)
        except ValueError as error:  # e.g. a class disappears at long windows
            skipped[f"{seconds}s"] = str(error)
            print(f"[window {seconds}s] skipped: {error}")
            continue
        for seed in args.seeds:
            print(f"\n[window {seconds}s, seed {seed}]")
            run_dir = out / f"{seconds}s" / f"seed_{seed}"
            model, row = train_run(data, best["model"], best["train"], None, seed, run_dir, args)
            row.update(test_run(data, model, run_dir, args))
            rows.append({"window_seconds": seconds, "stride_seconds": seconds / 2,
                         "timesteps": data["train"]["X"].shape[1], **row})
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    summary = summarize(
        runs, ["window_seconds", "timesteps"],
        ["val_macro_f1", "val_accuracy", "test_macro_f1", "test_accuracy", "train_windows"],
    )
    summary.to_csv(out / "summary.csv", index=False)
    write_json(out / "settings.json", {"best_config": best, "skipped": skipped,
                                       "config": args.config, "seeds": list(args.seeds)})
    print(summary.to_string(index=False))


def run_final(args):
    """Report no-augmentation vs best augmentation (chosen on validation) on test."""
    out = new_output_dir(args.output)
    source = resolve(args.source)
    summary = pd.read_csv(source / "summary.csv")
    augmented = summary[summary["augmentation"] != "none"]
    best_aug = augmented.loc[augmented["val_macro_f1_mean"].idxmax(), "augmentation"]
    data = prepare_data(args.config)

    rows, per_class = [], []
    for name in ("none", best_aug):
        total = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
        for checkpoint in sorted((source / name).glob("seed_*/checkpoint.pt")):
            seed = int(checkpoint.parent.name.removeprefix("seed_"))
            model = load_model(checkpoint, data, args.device)
            result = evaluate_partition(data, predict(model, data["test"]["X"], args.device), "test")
            save_evaluation(result, out / name / f"seed_{seed}")
            total += result["confusion_matrix"]
            rows.append({"augmentation": name, "seed": seed,
                         "test_accuracy": result["accuracy"], "test_macro_f1": result["macro_f1"]})
            per_class.append(result["per_class"].assign(augmentation=name, seed=seed))
        # Confusion matrix summed over seeds, plotted with the shared utility.
        support = total.sum(axis=1, keepdims=True)
        pooled = {"classes": CLASSES, "confusion_matrix": total,
                  "confusion_matrix_normalized": np.divide(total, support, out=np.zeros(total.shape),
                                                           where=support != 0)}
        ax = plot_confusion_matrix(pooled, normalized=True)
        ax.set_title(f"CNN ({name}) normalized confusion matrix, test, all seeds")
        ax.figure.savefig(out / f"confusion_{name}.png", dpi=150)

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    summarize(runs, ["augmentation"], ["test_macro_f1", "test_accuracy"]).to_csv(
        out / "summary.csv", index=False)
    per_class = pd.concat(per_class, ignore_index=True)
    per_class_mean = per_class.groupby(["augmentation", "label_id", "activity"], sort=False)[
        ["precision", "recall", "f1", "support"]].mean().reset_index()
    per_class_mean.to_csv(out / "per_class_mean.csv", index=False)
    write_json(out / "settings.json", {"source": str(source), "best_augmentation": best_aug,
                                       "selected_by": "validation macro-F1 mean"})
    print(f"Best augmentation on validation: {best_aug}")
    print(pd.read_csv(out / "summary.csv").to_string(index=False))


MODES = {
    "tune": run_tune,
    "augmentation": run_augmentation,
    "robustness": run_robustness,
    "window": run_window,
    "final": run_final,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--output", help="default: outputs/cnn[_quick]/<mode>")
    parser.add_argument("--tuned", help="best_config.json (default: <root>/tune/best_config.json)")
    parser.add_argument("--source", help="augmentation results (default: <root>/augmentation)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--quick", action="store_true", help="2 epochs, 1 seed, reduced grids")
    args = parser.parse_args()

    base = Path("outputs") / ("cnn_quick" if args.quick else "cnn")
    args.output = args.output or str(base / args.mode)
    args.tuned = args.tuned or str(base / "tune" / "best_config.json")
    args.source = args.source or str(base / "augmentation")
    args.epochs, args.patience = (2, 2) if args.quick else (EPOCHS, PATIENCE)
    if args.quick:
        args.seeds = args.seeds[:1]
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Mode: {args.mode} | device: {args.device} | seeds: {args.seeds} | output: {args.output}")
    MODES[args.mode](args)


if __name__ == "__main__":
    main()
