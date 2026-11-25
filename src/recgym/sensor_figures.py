"""Report figures for the cross-model sensor experiments.

Static PNGs for the printed report, on a light surface. Each model keeps one
fixed hue in the order SVM, CNN, LSTM, GRU (validated for colorblind-safe
separation between neighbors). The same numbers are in the Markdown tables,
which serve as the table view for the two lighter hues.
"""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath

from .analysis import MODEL_ORDER, row_normalize
from .evaluation import plot_confusion_matrix

MODEL_COLORS = {"svm": "#2a78d6", "cnn": "#eb6834", "lstm": "#1baf7a", "gru": "#eda100"}
MODEL_LABELS = {"svm": "SVM", "cnn": "1D CNN", "lstm": "LSTM", "gru": "GRU"}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

DPI = 200
PX = 1 / 96  # one CSS pixel in inches
LEFT, RIGHT, BOTTOM, TOP = 0.8, 0.3, 0.6, 0.85
PLOT_WIDTH = 6.5  # every figure is LEFT + PLOT_WIDTH + RIGHT = 7.6 in wide
PLOT_HEIGHT = 2.4
BAR_INCHES = 0.2  # about 19 px per bar, under the 24 px cap
LABEL_ROOM = 0.6  # extra right margin on line charts for end labels
END_LABEL_GAP = 0.045  # smallest vertical gap (in F1) at which end labels do not collide

FIGURES = (
    "modality",
    "placement",
    "window",
    "split",
    "robustness_noise",
    "robustness_missing",
)
NOISE = {"clean": 0.0, "noise_0.1": 0.1, "noise_0.25": 0.25, "noise_0.5": 0.5, "noise_1": 1.0}
BAR_SPECS = {
    "modality": {
        "experiment": "modality",
        "column": "modality",
        "categories": {
            "acc": "Accelerometer", "gyro": "Gyroscope", "cap": "Capacitance",
            "imu": "IMU (acc + gyro)", "combined": "All sensors",
        },
        "title": "Test macro-F1 by sensor input (wrist, 4 s windows)",
    },
    "placement": {
        "experiment": "placement",
        "column": "position",
        "categories": {"wrist": "Wrist", "pocket": "Pocket", "calf": "Calf"},
        "title": "Test macro-F1 by sensor placement (all sensors, 4 s windows)",
    },
    "split": {
        "experiment": "split",
        "column": "split_protocol",
        "categories": {
            "subject_independent": "Subject-independent", "random_window": "Random windows",
        },
        "title": "Random vs subject-independent split (4 s windows, no overlap)",
    },
    "robustness_missing": {
        "experiment": "robustness",
        "column": "test_condition",
        "categories": {
            "clean": "Clean", "missing_accelerometer": "No accelerometer",
            "missing_gyroscope": "No gyroscope", "missing_capacitance": "No capacitance",
        },
        "title": "Test macro-F1 with one sensor missing (baseline models)",
    },
}


def _figure(plot_width, right=RIGHT):
    """A figure with a fixed plot area, so pixel sizes map exactly to data units."""
    width = LEFT + plot_width + right
    height = BOTTOM + PLOT_HEIGHT + TOP
    fig = Figure(figsize=(width, height), facecolor=SURFACE)
    ax = fig.add_axes((LEFT / width, BOTTOM / height, plot_width / width, PLOT_HEIGHT / height))
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.yaxis.grid(True, color=GRID, linewidth=0.75, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED, labelcolor=INK_2, labelsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Test macro-F1", color=INK_2, fontsize=9)
    return fig, ax


def _header(fig, title, models):
    width, height = fig.get_size_inches()
    fig.text(LEFT / width, 1 - 0.3 / height, title, color=INK, fontsize=11, weight="bold")
    handles = [Patch(facecolor=MODEL_COLORS[model], label=MODEL_LABELS[model]) for model in models]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(LEFT / width - 0.01, 1 - 0.42 / height),
        ncol=len(handles), frameon=False, fontsize=9, labelcolor=INK_2,
        handlelength=0.9, handleheight=0.9, columnspacing=1.4,
    )


def _rounded_bar(ax, x0, width, height, color, rx, ry):
    """A bar with rounded corners at its data end and square corners at the baseline."""
    rx, ry = min(rx, width / 2), min(ry, height)
    x1 = x0 + width
    vertices = [
        (x0, 0), (x0, height - ry), (x0, height), (x0 + rx, height),
        (x1 - rx, height), (x1, height), (x1, height - ry), (x1, 0), (x0, 0),
    ]
    codes = [
        MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
        MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor="none"))


def bar_scores(summary, name):
    """{(category, model): (mean, std, n)} of test macro-F1 for one bar figure.

    Every setting is stored with all test conditions, so setting comparisons
    keep only the clean test set; the robustness figure compares conditions.
    """
    spec = BAR_SPECS[name]
    column = spec["column"]
    selected = summary[summary["experiment"] == spec["experiment"]]
    if spec["experiment"] != "robustness":
        selected = selected[selected["test_condition"] == "clean"]
    selected = selected[selected[column].isin(list(spec["categories"]))]
    return {
        (row[column], row["model"]): (row["test_macro_f1_mean"], row["test_macro_f1_std"], row["n"])
        for _, row in selected.iterrows()
    }


def _bar_figure(summary, name):
    spec = BAR_SPECS[name]
    scores = bar_scores(summary, name)
    categories = [c for c in spec["categories"] if any(key[0] == c for key in scores)]
    models = [m for m in MODEL_ORDER if any(key[1] == m for key in scores)]
    if not categories:
        return None
    fig, ax = _figure(PLOT_WIDTH)
    ax.set_xlim(-0.5, len(categories) - 0.5)
    category_inches = PLOT_WIDTH / len(categories)  # one data unit along x
    bar = BAR_INCHES / category_inches
    rx = 4 * PX / category_inches
    ry = 4 * PX / PLOT_HEIGHT
    gap = 2 * PX / category_inches
    for i, category in enumerate(categories):
        for j, model in enumerate(models):
            if (category, model) not in scores:
                continue
            mean, std, n = scores[(category, model)]
            x0 = i + (j - len(models) / 2) * bar + gap / 2
            _rounded_bar(ax, x0, bar - gap, mean, MODEL_COLORS[model], rx, ry)
            if n > 1:
                center = x0 + (bar - gap) / 2
                ax.errorbar(center, mean, yerr=std, fmt="none", ecolor=INK_2,
                            elinewidth=0.8, capsize=0)
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels([spec["categories"][c] for c in categories])
    _header(fig, spec["title"], models)
    return fig


def _line_figure(series, title, xlabel, xticks):
    """series: {model: [(x, mean, std, n), ...]} sorted by x."""
    models = [m for m in MODEL_ORDER if m in series]
    if not models:
        return None
    fig, ax = _figure(PLOT_WIDTH - LABEL_ROOM, right=RIGHT + LABEL_ROOM)
    ends = []
    for model in models:
        points = series[model]
        xs = [p[0] for p in points]
        means = [p[1] for p in points]
        color = MODEL_COLORS[model]
        ax.plot(xs, means, color=color, linewidth=1.5, solid_capstyle="round",
                solid_joinstyle="round", marker="o", markersize=6,
                markerfacecolor=color, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        with_std = [p for p in points if p[3] > 1]
        if with_std:
            ax.errorbar([p[0] for p in with_std], [p[1] for p in with_std],
                        yerr=[p[2] for p in with_std], fmt="none", ecolor=color,
                        elinewidth=0.8, capsize=0, zorder=2)
        ends.append((means[-1], xs[-1], model))
    ends.sort()
    if all(b[0] - a[0] >= END_LABEL_GAP for a, b in zip(ends, ends[1:])):
        for y, x, model in ends:
            ax.annotate(MODEL_LABELS[model], (x, y), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK_2, annotation_clip=False)
    ax.set_xticks([tick for tick, _ in xticks])
    ax.set_xticklabels([label for _, label in xticks])
    ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    _header(fig, title, models)
    return fig


def _window_figure(summary):
    selected = summary[(summary["experiment"] == "window") & (summary["test_condition"] == "clean")]
    series = {}
    for model, group in selected.groupby("model", sort=False):
        group = group.sort_values("window_seconds")
        series[model] = list(zip(group["window_seconds"], group["test_macro_f1_mean"],
                                 group["test_macro_f1_std"], group["n"]))
    windows = sorted(selected["window_seconds"].unique())
    return _line_figure(
        series,
        "Test macro-F1 by window length (wrist, all sensors, 50% overlap)",
        "Window length",
        [(w, f"{w:g} s") for w in windows],
    )


def _noise_figure(summary):
    selected = summary[
        (summary["experiment"] == "robustness") & summary["test_condition"].isin(list(NOISE))
    ]
    series = {}
    for model, group in selected.groupby("model", sort=False):
        points = sorted(
            (NOISE[c], m, s, n) for c, m, s, n in zip(
                group["test_condition"], group["test_macro_f1_mean"],
                group["test_macro_f1_std"], group["n"],
            )
        )
        series[model] = points
    levels = sorted({NOISE[c] for c in selected["test_condition"]})
    return _line_figure(
        series,
        "Test macro-F1 under Gaussian sensor noise (baseline models)",
        "Noise σ (in training standard deviations)",
        [(level, "clean" if level == 0 else f"{level:g}") for level in levels],
    )


def save_figures(summary, out_dir):
    """Write every figure that has rows; return the written paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "modality": lambda: _bar_figure(summary, "modality"),
        "placement": lambda: _bar_figure(summary, "placement"),
        "window": lambda: _window_figure(summary),
        "split": lambda: _bar_figure(summary, "split"),
        "robustness_noise": lambda: _noise_figure(summary),
        "robustness_missing": lambda: _bar_figure(summary, "robustness_missing"),
    }
    paths = []
    for name in FIGURES:
        fig = builders[name]()
        if fig is None:
            continue
        path = out_dir / f"{name}.png"
        fig.savefig(path, dpi=DPI, facecolor=SURFACE)
        paths.append(path)
    return paths


def save_confusion_figure(counts, model, path):
    """Row-normalized pooled confusion matrix, drawn with the shared plot function."""
    fig = Figure(figsize=(9, 8), facecolor=SURFACE)
    ax = fig.add_subplot()
    result = {
        "confusion_matrix_normalized": row_normalize(counts).to_numpy(),
        "classes": list(counts.columns),
    }
    plot_confusion_matrix(result, normalized=True, ax=ax)
    ax.set_title(
        f"{MODEL_LABELS[model]}: normalized confusion matrix (baseline, clean test, seeds pooled)",
        color=INK, fontsize=11,
    )
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    return path
