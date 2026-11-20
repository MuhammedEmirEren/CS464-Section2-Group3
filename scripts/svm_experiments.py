import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recgym.features import extract_features
from recgym.svm_model import fit_svm


def experiment_settings():
    """Feature representation, motion, and dimensionality experiments."""
    settings = []

    # Compare time, frequency, and combined information (original axes).
    for feature_set in ("time", "frequency", "combined"):
        settings.append({
            "name": f"features_{feature_set}",
            "feature_set": feature_set,
            "motion": "axes",
            "reduction": "none",
        })

    # Hold feature domain fixed; change motion representation.
    for motion in ("axes_plus_magnitude", "magnitude_only"):
        settings.append({
            "name": f"motion_{motion}",
            "feature_set": "combined",
            "motion": motion,
            "reduction": "none",
        })

    # Hold feature domain and motion representation fixed.
    for variance in (0.90, 0.95, 0.99):
        settings.append({
            "name": f"pca_{int(variance * 100)}",
            "feature_set": "combined",
            "motion": "axes",
            "reduction": "pca",
            "retained_variance": variance,
        })

    for k in (10, 20, 30):
        settings.append({
            "name": f"selection_{k}",
            "feature_set": "combined",
            "motion": "axes",
            "reduction": "selection",
            "k": k,
        })

    return settings


def classification_scores(y_true, y_pred):
    """Use all 12 RecGym classes, including Null, in macro-F1."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true, y_pred, labels=list(range(12)),
                average="macro", zero_division=0,
            )
        ),
    }


def evaluate_model(model, partition, channels):
    """Time feature extraction and SVM prediction separately."""
    if list(channels) != model.channels:
        raise ValueError("Sensor channels must match the training names and order")
    start = perf_counter()
    features, names = extract_features(
        partition["X_raw"],
        channels,
        model.sample_rate_hz,
        feature_set=model.feature_set,
        motion=model.motion,
    )
    extraction_seconds = perf_counter() - start

    if names != model.feature_names:
        raise ValueError("Feature order differs from training")

    start = perf_counter()
    predictions = model.pipeline.predict(features)
    prediction_seconds = perf_counter() - start

    scores = classification_scores(partition["y"], predictions)
    n_windows = len(predictions)

    return predictions, {
        **scores,
        "extraction_seconds": extraction_seconds,
        "prediction_seconds": prediction_seconds,
        "prediction_ms_per_window": 1000 * prediction_seconds / n_windows,
        "end_to_end_ms_per_window": 1000 * (extraction_seconds + prediction_seconds) / n_windows,
    }


def run_experiments(data, output_dir, *, quick=False, jobs=1, save_evaluation_fn=None,
                    evaluate_partition_fn=None):
    """Select C/gamma on validation; test only after decisions are locked."""
    if jobs < 1:
        raise ValueError("jobs must be at least 1")
    output_dir = ROOT / output_dir
    summary_path = output_dir / "summary.csv"
    if summary_path.exists():
        raise FileExistsError(f"Choose a new output directory; {summary_path} already exists")
    output_dir.mkdir(parents=True, exist_ok=True)
    channels = list(data["channels"])

    if quick:
        c_values = (1.0,)
        gamma_values = ("scale",)
    else:
        c_values = (0.1, 1.0, 10.0)
        gamma_values = ("scale", 0.01, 0.1)

    # PHASE 1: Tune every experimental arm on training/validation only.
    def tune_setting(settings):
        # Some sensor subsets have fewer than 30 engineered features.
        feature_example, _ = extract_features(
            data["train"]["X_raw"][:1],
            channels,
            data["config"]["data"]["sample_rate_hz"],
            feature_set=settings["feature_set"],
            motion=settings["motion"],
        )
        if settings.get("k", 0) > feature_example.shape[1]:
            print(f"Skipping {settings['name']}: not enough features")
            return None

        fit_params = {key: value for key, value in settings.items() if key != "name"}
        best = None
        for C in c_values:
            for gamma in gamma_values:
                model = fit_svm(data, C=C, gamma=gamma, **fit_params)
                _, metrics = evaluate_model(model, data["validation"], channels)

                # Primary criterion: validation macro-F1. Accuracy breaks ties.
                rank = (metrics["macro_f1"], metrics["accuracy"])
                if best is None or rank > best["rank"]:
                    best = {
                        "rank": rank,
                        "model": model,
                        "C": C,
                        "gamma": gamma,
                        "fit_params": fit_params,
                        "validation": metrics,
                    }

        print(
            f"{settings['name']}: validation macro-F1 "
            f"{best['validation']['macro_f1']:.4f}, "
            f"C={best['C']}, gamma={best['gamma']}"
        )
        return settings, best

    if jobs == 1:
        selected = list(map(tune_setting, experiment_settings()))
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            selected = list(pool.map(tune_setting, experiment_settings()))

    # PHASE 2: All hyperparameters are fixed. Evaluate test partitions.
    results = []
    for settings, choice in filter(None, selected):
        model = choice["model"]
        validation = choice["validation"]
        if jobs > 1:
            # Benchmark the chosen models one at a time after parallel tuning.
            model = fit_svm(data, C=choice["C"], gamma=choice["gamma"], **choice["fit_params"])
            _, validation = evaluate_model(model, data["validation"], channels)
            if (validation["macro_f1"], validation["accuracy"]) != choice["rank"]:
                raise RuntimeError(f"Validation results changed when refitting {settings['name']}")
        predictions, test = evaluate_model(model, data["test"], channels)
        details = model.reduction_info()

        result = {
            **settings,
            "C": choice["C"],
            "gamma": choice["gamma"],
            "original_features": details["original_count"],
            "retained_features": details["retained_count"],
            "variance_retained": details.get("explained_variance_ratio"),
            "output_features": json.dumps(details["output_names"]),
            "train_extraction_seconds": model.extraction_seconds,
            "svm_pipeline_fit_seconds": model.fit_seconds,
            **{f"validation_{key}": value
               for key, value in validation.items()},
            **{f"test_{key}": value for key, value in test.items()},
        }
        results.append(result)

        if evaluate_partition_fn is not None and save_evaluation_fn is not None:
            official_result = evaluate_partition_fn(
                data, predictions, partition="test"
            )
            save_evaluation_fn(
                official_result, output_dir / settings["name"]
            )

    with summary_path.open("x", newline="", encoding="utf-8") as f:
        fieldnames = list(dict.fromkeys(key for row in results for key in row))
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved {len(results)} experiments to {summary_path}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--output", default="outputs/svm")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--jobs", type=int, default=1, help="parallel feature settings during tuning")
    args = parser.parse_args()

    from recgym.config import load_config
    from recgym.pipeline import prepare_data, evaluate_partition
    from recgym.evaluation import save_evaluation

    cfg = load_config(args.config)
    data = prepare_data(cfg)

    run_experiments(
        data,
        args.output,
        quick=args.quick,
        jobs=args.jobs,
        evaluate_partition_fn=evaluate_partition,
        save_evaluation_fn=save_evaluation,
    )


if __name__ == "__main__":
    main()
