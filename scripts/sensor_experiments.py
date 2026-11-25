"""Cross-model sensor experiments: modality, placement, window, split, robustness.

Run from the repository root:

    python scripts/sensor_experiments.py run --experiment all --model all
    python scripts/sensor_experiments.py collect
    python scripts/sensor_experiments.py analyze

run trains every (setting, model, seed) that has not finished yet and skips the
rest, so an interrupted run picks up where it stopped. Model settings come from
configs/models.yaml; changing a model's block there starts new run folders for
that model. collect rebuilds <store>/results.csv from the finished runs under
the current settings. analyze writes the report tables and figures to
<store>/analysis.

--quick checks the plumbing: 1 epoch, seed 42 only, the SVM at C=1 and
gamma=scale, and a separate store so quick runs never mix with real ones.
"""

import argparse
import os
import sys

# Required by cuBLAS for deterministic GPU results; must be set before CUDA starts.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recgym.analysis import summarize, write_analysis
from recgym.experiments import (
    EXPERIMENTS,
    MODEL_SETTINGS,
    MODELS,
    SEEDS,
    collect,
    load_model_settings,
    run_experiment,
)
from recgym.results import load_results
from recgym.sensor_figures import save_confusion_figure, save_figures

STORE = "outputs/sensor_experiments"
QUICK_STORE = "outputs/sensor_experiments_quick"
QUICK_SEEDS = (42,)


def _store(args):
    if args.store:
        return ROOT / args.store
    return ROOT / (QUICK_STORE if args.quick else STORE)


def _choices(value, allowed):
    return tuple(allowed) if value == "all" else (value,)


def run(args):
    settings = load_model_settings(ROOT / args.settings)
    seeds = tuple(args.seeds) if args.seeds else (QUICK_SEEDS if args.quick else SEEDS)
    store = _store(args)
    print(f"Store: {store}")
    for name in _choices(args.experiment, EXPERIMENTS):
        run_experiment(
            name,
            store=store,
            settings=settings,
            models=_choices(args.model, MODELS),
            seeds=seeds,
            device=args.device,
            quick=args.quick,
        )


def collect_results(args):
    store = _store(args)
    table = collect(store, load_model_settings(ROOT / args.settings))
    print(f"{len(table)} rows written to {store / 'results.csv'}")


def analyze(args):
    store = _store(args)
    path = store / "results.csv"
    if not path.exists():
        sys.exit(f"{path} not found; run 'collect' first.")
    table = load_results(path)
    if table.empty:
        sys.exit(f"{path} has no rows; finish some runs and 'collect' again.")
    out_dir = store / "analysis"
    counts = write_analysis(table, out_dir)
    written = save_figures(summarize(table), out_dir)
    for model, model_counts in counts.items():
        written.append(save_confusion_figure(model_counts, model, out_dir / f"confusion_{model}.png"))
    print(f"Tables and {len(written)} figures written to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--quick", action="store_true", help="plumbing check; separate store")
    common.add_argument("--store", help=f"store folder (default {STORE}, or {QUICK_STORE} with --quick)")
    common.add_argument("--settings", default=MODEL_SETTINGS, help="model settings YAML")

    run_parser = commands.add_parser("run", parents=[common], help="train and evaluate missing runs")
    run_parser.add_argument("--experiment", default="all", choices=["all", *EXPERIMENTS])
    run_parser.add_argument("--model", default="all", choices=["all", *MODELS])
    run_parser.add_argument("--seeds", type=int, nargs="+",
                            help="deep-model seeds (default 42 43 44, or 42 with --quick)")
    run_parser.add_argument("--device", default="cpu", help="torch device, e.g. cpu, cuda, mps")
    run_parser.set_defaults(func=run)

    commands.add_parser("collect", parents=[common], help="rebuild results.csv from finished runs") \
        .set_defaults(func=collect_results)
    commands.add_parser("analyze", parents=[common], help="write tables and figures") \
        .set_defaults(func=analyze)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
