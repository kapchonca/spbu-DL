"""Figures for the homework notebook."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.stats import binom

# Categorical colors in a fixed order; every entity keeps its color.
METHOD_COLORS = {
    "MV": "#2a78d6",
    "WMV (agreement)": "#eb6834",
    "WMV (control)": "#1baf7a",
    "DS": "#eda100",
    "DS + control": "#e87ba4",
}
DATASET_COLORS = {"relevance-2": "#2a78d6", "synthetic": "#eb6834"}
REFERENCE_COLOR = "#898781"


def apply_style() -> None:
    """Light grid, thin lines and no top/right spines."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#fcfcfb",
            "axes.facecolor": "#fcfcfb",
            "axes.edgecolor": "#898781",
            "axes.labelcolor": "#0b0b0b",
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#e4e3df",
            "grid.linewidth": 0.8,
            "xtick.color": "#52514e",
            "ytick.color": "#52514e",
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
        }
    )


def _ccdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points (x, share of values >= x) for a log-log tail plot."""
    sorted_values = np.sort(values)
    shares = 1.0 - np.arange(len(sorted_values)) / len(sorted_values)
    return sorted_values, shares


def _ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sorted_values = np.sort(values)
    shares = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
    return sorted_values, shares


def plot_realism(
    labels_per_worker: dict[str, np.ndarray],
    correct_votes: dict[str, pd.Series],
    worker_accuracy: dict[str, np.ndarray],
    single_label_accuracy: float,
) -> Figure:
    """Three views comparing real and synthetic data.

    Every argument except the last maps a dataset name to its values;
    `single_label_accuracy` defines the binomial reference (independent
    labels of equal quality).
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    activity_ax, votes_ax, accuracy_ax = axes

    for name, values in labels_per_worker.items():
        x, y = _ccdf(values)
        activity_ax.step(x, y, where="post", color=DATASET_COLORS[name],
                         label=name)
    activity_ax.set(
        xscale="log", yscale="log",
        title="Хвост активности исполнителей",
        xlabel="оценок у исполнителя, x",
        ylabel="доля исполнителей с ≥ x оценками",
    )

    overlap = len(next(iter(correct_votes.values()))) - 1
    positions = np.arange(overlap + 1)
    width = 0.38
    for shift, (name, shares) in zip((-0.2, 0.2), correct_votes.items()):
        votes_ax.bar(positions + shift, shares.to_numpy(), width=width,
                     color=DATASET_COLORS[name], label=name)
    reference = binom.pmf(positions, overlap, single_label_accuracy)
    votes_ax.plot(positions, reference, color=REFERENCE_COLOR, linestyle="--",
                  marker="o", label="если ошибки независимы")
    votes_ax.set(
        title=f"Верных голосов из {overlap} на эталонной задаче",
        xlabel="число верных голосов", ylabel="доля задач",
        xticks=positions,
    )

    for name, values in worker_accuracy.items():
        x, y = _ecdf(values)
        accuracy_ax.step(x, y, where="post", color=DATASET_COLORS[name],
                         label=f"{name} ({len(values)} исп.)")
    accuracy_ax.set(
        title="Точность активных исполнителей",
        xlabel="точность на эталоне", ylabel="доля исполнителей ≤ x",
    )

    activity_ax.legend(fontsize=9)
    # Upper left is free: few tasks have 0-1 correct votes.
    votes_ax.legend(fontsize=9, loc="upper left")
    accuracy_ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_quality_vs_overlap(
    results: dict[str, pd.DataFrame], metric: str
) -> Figure:
    """Metric (mean ± std over seeds) against the number of labels per task.

    One panel per dataset, one line per method, shared y axis.
    """
    fig, axes = plt.subplots(1, len(results), figsize=(12, 4.2), sharey=True)
    for ax, (dataset, frame) in zip(np.atleast_1d(axes), results.items()):
        stats = frame.groupby(["method", "overlap"])[metric].agg(
            ["mean", "std"]
        )
        for method, color in METHOD_COLORS.items():
            method_stats = stats.loc[method]
            ax.errorbar(
                method_stats.index, method_stats["mean"],
                yerr=method_stats["std"], color=color, marker="o",
                capsize=3, label=method,
            )
        ax.set(
            title=dataset, xlabel="оценок на задачу (перекрытие)",
            xticks=sorted(frame["overlap"].unique()),
        )
    np.atleast_1d(axes)[0].set_ylabel(metric)
    np.atleast_1d(axes)[-1].legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_parameter_recovery(
    actual: pd.DataFrame, estimated: pd.DataFrame, columns: list[str]
) -> Figure:
    """Scatter of estimated against actual worker parameters."""
    fig, axes = plt.subplots(1, len(columns), figsize=(10, 4.4))
    for ax, column in zip(np.atleast_1d(axes), columns):
        _scatter_with_diagonal(ax, actual[column], estimated[column])
        error = (estimated[column] - actual[column]).abs().mean()
        ax.set(
            title=f"{column}: средняя ошибка {error:.3f}",
            xlabel="фактическое значение (по истинным меткам)",
            ylabel="оценка Dawid–Skene",
        )
    fig.tight_layout()
    return fig


def _scatter_with_diagonal(ax: Axes, x: pd.Series, y: pd.Series) -> None:
    ax.plot([0, 1], [0, 1], color=REFERENCE_COLOR, linestyle="--",
            linewidth=1.0)
    ax.scatter(x, y, s=14, alpha=0.6, color=METHOD_COLORS["DS"],
               edgecolors="none")
    ax.set(xlim=(0, 1.02), ylim=(0, 1.02), aspect="equal")
