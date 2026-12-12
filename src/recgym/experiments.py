"""Run every model under the shared sensor, placement, window and split settings.

Each setting is one prepared dataset. Every model is trained on it with the
shared settings in configs/models.yaml, then evaluated on validation and on
every test condition from robustness.evaluation_conditions. Runs are stored
under outputs/ by setting, model settings hash and seed, so an interrupted
experiment resumes where it stopped and the baseline is trained only once.
"""

import hashlib
import json
import random
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml

from .cnn_model import build_cnn
from .config import ROOT
from .corruption import corrupt_partition
from .evaluation import save_evaluation
from .pipeline import _config_record, evaluate_partition, prepare_data
from .recurrent_models import GRUClassifier, LSTMClassifier
from .recurrent_training import class_weights_from_data, create_dataloaders, fit_model, predict
from .results import COLUMNS, check_comparable, make_row
from .robustness import CORRUPTION_SEED, evaluation_conditions
from .sensor_configs import MODALITIES, POSITIONS, make_config, modality_of
from .svm_model import fit_svm


BASELINE = "configs/baseline.yaml"
SPLIT_BASE = "configs/split_comparison.yaml"
MODEL_SETTINGS = "configs/models.yaml"

MODELS = ("svm", "cnn", "lstm", "gru")
DEEP_MODELS = ("cnn", "lstm", "gru")
SEEDS = (42, 43, 44)
WINDOW_SECONDS = (2, 3, 4, 6, 8)

# Each experiment varies only the listed results-table columns.
EXPERIMENTS = {
    "modality": {
        "base": BASELINE,
        "vary": ("channels",),
        "settings": [{"modality": name} for name in MODALITIES],
    },
    "placement": {
        "base": BASELINE,
        "vary": ("position",),
        "settings": [{"position": position} for position in POSITIONS],
    },
    "window": {
        "base": BASELINE,
        "vary": ("window_seconds", "stride_seconds"),
        "settings": [
            {"window_seconds": seconds, "stride_seconds": seconds / 2} for seconds in WINDOW_SECONDS
        ],
    },
    "split": {
        "base": SPLIT_BASE,
        "vary": ("split_protocol",),
        "settings": [{"protocol": protocol} for protocol in ("subject_independent", "random_window")],
    },
    "robustness": {"base": BASELINE, "vary": (), "settings": [{}]},
}


def _resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def experiment_configs(name):
    """Return the validated configurations of one experiment, in order."""
    experiment = EXPERIMENTS[name]
    return [make_config(experiment["base"], **kwargs) for kwargs in experiment["settings"]]


def setting_id(config):
    """Readable folder name for one setting, e.g. wrist-combined-w4-s2-subject_independent."""
    position = config["data"]["position"]
    window = config["window"]
    return "-".join((
        "calf" if position == "leg" else position,
        modality_of(config["data"]["channels"]),
        f"w{window['duration_seconds']:g}",
        f"s{window['stride_seconds']:g}",
        config["split"]["protocol"],
    ))


def load_model_settings(path=MODEL_SETTINGS):
    with _resolve(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def settings_hash(block):
    """Short, order-independent fingerprint of one model's settings."""
    text = json.dumps(block, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def set_seed(seed):
    """Seed every generator and force deterministic cuDNN (as in cnn_experiments.py)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_best(grid):
    """Best grid point by validation macro-F1, then accuracy; earlier points win full ties."""
    best = None
    for row in grid:
        if best is None or (row["val_macro_f1"], row["val_accuracy"]) > (
            best["val_macro_f1"], best["val_accuracy"]
        ):
            best = row
    return best


def _train_svm(data, block, run_dir, quick):
    channels = data["channels"]
    c_grid, gamma_grid = ([1.0], ["scale"]) if quick else (block["C_grid"], block["gamma_grid"])
    grid, models = [], {}
    for C in c_grid:
        for gamma in gamma_grid:
            model = fit_svm(
                data, feature_set=block["feature_set"], motion=block["motion"], C=C, gamma=gamma
            )
            y_pred = model.predict(data["validation"]["X_raw"], channels=channels)
            result = evaluate_partition(data, y_pred, "validation")
            grid.append({
                "C": C,
                "gamma": gamma,
                "val_macro_f1": result["macro_f1"],
                "val_accuracy": result["accuracy"],
            })
            models[(C, gamma)] = model
    pd.DataFrame(grid).to_csv(run_dir / "svm_grid.csv", index=False)
    best = select_best(grid)
    model = models[(best["C"], best["gamma"])]
    hparams = {
        "feature_set": block["feature_set"],
        "motion": block["motion"],
        "C": best["C"],
        "gamma": best["gamma"],
    }
    return (lambda partition: model.predict(partition["X_raw"], channels=channels)), {
        "hparams": hparams,
        "best_epoch": None,
    }


def _train_deep(name, data, block, seed, device, run_dir, quick):
    model_cfg, train_cfg = block["model"], block["train"]
    device = torch.device(device)
    set_seed(seed)
    loaders = create_dataloaders(data, batch_size=train_cfg["batch_size"], seed=seed)
    if name == "cnn":
        model = build_cnn(data, **model_cfg)
    else:
        recurrent = {"lstm": LSTMClassifier, "gru": GRUClassifier}[name]
        model = recurrent(len(data["channels"]), len(data["classes"]), **model_cfg)
    model = model.to(device)
    checkpoint_path = run_dir / "checkpoint.pt"
    history = fit_model(
        model,
        data,
        loaders,
        device,
        epochs=1 if quick else train_cfg["epochs"],
        patience=train_cfg["patience"],
        learning_rate=train_cfg["learning_rate"],
        checkpoint_path=checkpoint_path,
        augmenter=None,
        class_weights=class_weights_from_data(data) if train_cfg["class_weights"] else None,
        weight_decay=train_cfg["weight_decay"],
    )
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    best_epoch = int(torch.load(checkpoint_path, map_location="cpu")["best_epoch"])
    return (lambda partition: predict(model, partition["X"], device)), {
        "hparams": block,
        "best_epoch": best_epoch,
    }


def train_model(name, data, settings, *, seed, device, run_dir, quick=False):
    """Train one model with its shared settings; return (predictor, info).

    The predictor maps a partition dictionary (clean or corrupted) to class
    IDs in its window order. info holds the hyperparameters actually used
    (the SVM's selected C and gamma) and the deep models' best epoch.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if name == "svm":
        return _train_svm(data, settings["svm"], run_dir, quick)
    if name in DEEP_MODELS:
        return _train_deep(name, data, settings[name], seed, device, run_dir, quick)
    raise ValueError(f"Unknown model {name!r}; choose from {', '.join(MODELS)}.")


def run_dir_for(store, config, model, settings, seed):
    """runs/<setting>/<model>-<settings hash>/<seed_N | once> inside the store."""
    folder = f"{model}-{settings_hash(settings[model])}"
    leaf = "once" if seed is None else f"seed_{seed}"
    return _resolve(store) / "runs" / setting_id(config) / folder / leaf


def run_one(data, model, settings, *, seed, run_dir, device="cpu", quick=False):
    """Train one model, evaluate it on validation and every test condition.

    Work happens in <run_dir>.partial, which is renamed to run_dir only after
    done.json is written, so a run folder without .partial is always complete.
    """
    run_dir = Path(run_dir)
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists.")
    partial = run_dir.with_name(run_dir.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    start = perf_counter()
    predict_fn, info = train_model(
        model, data, settings, seed=seed, device=device, run_dir=partial, quick=quick
    )
    validation = evaluate_partition(data, predict_fn(data["validation"]), "validation")
    save_evaluation(validation, partial / "validation")
    for name, kwargs in evaluation_conditions(data["channels"]):
        corrupted = corrupt_partition(data, "test", seed=CORRUPTION_SEED, **kwargs)
        result = evaluate_partition(corrupted, predict_fn(corrupted["test"]), "test")
        save_evaluation(result, partial / "test" / name)
    done = {
        "model": model,
        "seed": seed,
        "hparams": info["hparams"],
        "best_epoch": info["best_epoch"],
        "val_macro_f1": validation["macro_f1"],
        "seconds": round(perf_counter() - start, 1),
    }
    (partial / "done.json").write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8")
    partial.rename(run_dir)
    return done


def _check_stored_runs(store, config, data, settings):
    """Refuse to add runs to a setting whose finished runs used other data or settings."""
    record = json.loads(json.dumps(_config_record(data["config"])))
    for model in MODELS:
        model_dir = run_dir_for(store, config, model, settings, None).parent
        for metrics_path in model_dir.glob("*/validation/metrics.json"):
            if metrics_path.parent.parent.name.endswith(".partial"):
                continue
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics["config"] != record or metrics["dataset_sha256"] != data["dataset_sha256"]:
                raise ValueError(
                    f"Stored runs for {setting_id(config)} used a different dataset or "
                    f"configuration ({metrics_path.parent.parent}). Move that setting's "
                    "folder aside before running it again."
                )


def run_experiment(
    name,
    *,
    store,
    settings,
    models=MODELS,
    seeds=SEEDS,
    device="cpu",
    quick=False,
    prepare=prepare_data,
    log=print,
):
    """Run every missing (model, seed) of an experiment; finished runs are skipped."""
    for config in experiment_configs(name):
        sid = setting_id(config)
        todo = [
            (model, seed, run_dir_for(store, config, model, settings, seed))
            for model in models
            for seed in ((None,) if model == "svm" else seeds)
        ]
        todo = [run for run in todo if not (run[2] / "done.json").exists()]
        if not todo:
            log(f"[{name}] {sid}: all runs finished")
            continue
        try:
            data = prepare(config)
        except ValueError as error:
            log(f"[{name}] {sid}: skipped, data could not be prepared ({error})")
            continue
        _check_stored_runs(store, config, data, settings)
        for model, seed, run_dir in todo:
            label = model if seed is None else f"{model} seed {seed}"
            log(f"[{name}] {sid}: training {label}")
            done = run_one(
                data, model, settings, seed=seed, run_dir=run_dir, device=device, quick=quick
            )
            log(
                f"[{name}] {sid}: {label} done, validation macro-F1 "
                f"{done['val_macro_f1']:.4f} ({done['seconds']:.0f} s)"
            )


def _finished_runs(store, config, model, settings):
    model_dir = run_dir_for(store, config, model, settings, None).parent
    return sorted(
        path.parent for path in model_dir.glob("*/done.json")
        if not path.parent.name.endswith(".partial")
    )


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(store, settings, experiments=tuple(EXPERIMENTS)):
    """Rebuild <store>/results.csv from finished runs under the current settings.

    A run shared by several experiments (the baseline) gives rows in each.
    Each experiment's rows must differ only in the settings it varies.
    """
    store = _resolve(store)
    rows = []
    for name in experiments:
        experiment_rows = []
        for config in experiment_configs(name):
            for model in MODELS:
                for run_dir in _finished_runs(store, config, model, settings):
                    done = _read_json(run_dir / "done.json")
                    for condition, _ in evaluation_conditions(config["data"]["channels"]):
                        # metrics.json records the config and dataset hash make_row needs.
                        metrics = _read_json(run_dir / "test" / condition / "metrics.json")
                        experiment_rows.append(make_row(
                            experiment=name,
                            model=model,
                            data=metrics,
                            test_result=metrics,
                            test_condition=condition,
                            seed=done["seed"],
                            val_macro_f1=done["val_macro_f1"],
                            hparams=done["hparams"],
                            output_dir=run_dir / "test" / condition,
                        ))
        if experiment_rows:
            check_comparable(pd.DataFrame(experiment_rows), vary=EXPERIMENTS[name]["vary"])
        rows += experiment_rows
    table = pd.DataFrame(rows, columns=list(COLUMNS))
    store.mkdir(parents=True, exist_ok=True)
    table.to_csv(store / "results.csv", index=False)
    return table
