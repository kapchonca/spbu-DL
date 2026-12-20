"""Plots used in the notebook."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.container import BarContainer
from sklearn.metrics import ConfusionMatrixDisplay

from src.augmentations import AUGMENTATION_LEVEL_NAMES, build_transform
from src.data import ImageCollection
from src.experiment import RunResult

# Identity normalization keeps pixel values in [0, 1] for display
_DISPLAY_MEAN = (0.0, 0.0, 0.0)
_DISPLAY_STD = (1.0, 1.0, 1.0)


def _to_numpy_image(image: torch.Tensor) -> np.ndarray:
    """Convert a (3, H, W) tensor to an (H, W, 3) array for imshow."""
    if image.dtype == torch.uint8:
        image = image.float() / 255
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def plot_class_examples(
    collection: ImageCollection, indices: np.ndarray, per_class: int
) -> None:
    """Show `per_class` images of every class taken from `indices`."""
    class_names = collection.class_names
    figure, axes = plt.subplots(
        per_class,
        len(class_names),
        figsize=(1.2 * len(class_names), 1.3 * per_class),
    )
    for class_id, class_name in enumerate(class_names):
        class_indices = indices[collection.labels[indices] == class_id]
        for row in range(per_class):
            axis = axes[row, class_id]
            axis.imshow(_to_numpy_image(collection.images[class_indices[row]]))
            axis.axis("off")
        axes[0, class_id].set_title(class_name, fontsize=8)
    figure.tight_layout()
    plt.show()


def plot_augmentation_levels(
    image: torch.Tensor, image_size: int, samples_per_level: int
) -> None:
    """Show random augmentations of one image for every level."""
    num_levels = len(AUGMENTATION_LEVEL_NAMES)
    figure, axes = plt.subplots(
        num_levels,
        samples_per_level,
        figsize=(1.3 * samples_per_level, 1.4 * num_levels),
    )
    for level, level_name in enumerate(AUGMENTATION_LEVEL_NAMES):
        transform = build_transform(
            level, image_size, _DISPLAY_MEAN, _DISPLAY_STD
        )
        for column in range(samples_per_level):
            axes[level, column].imshow(_to_numpy_image(transform(image)))
            axes[level, column].axis("off")
        axes[level, 0].set_title(
            f"level {level}: {level_name}", fontsize=9, loc="left"
        )
    figure.tight_layout()
    plt.show()


def _mark_stages(axis: plt.Axes, history: pd.DataFrame) -> None:
    """Draw dashed lines where a new training stage starts."""
    stage_starts = history.loc[history["stage"].diff() > 0, "epoch"]
    for epoch in stage_starts:
        axis.axvline(epoch - 0.5, color="gray", linestyle="--", linewidth=1)


def plot_run(result: RunResult, class_names: list[str]) -> None:
    """Loss curves, accuracy curves and test confusion matrix of a run."""
    history = result.history
    figure, axes = plt.subplots(
        1, 3, figsize=(18, 5.6), gridspec_kw={"width_ratios": [1, 1, 1.1]}
    )

    for axis, metric in zip(axes[:2], ("loss", "accuracy"), strict=True):
        axis.plot(
            history["epoch"],
            history[f"train_{metric}"],
            marker="o",
            label="train (augmented batches)",
        )
        axis.plot(
            history["epoch"],
            history[f"val_{metric}"],
            marker="o",
            label="validation",
        )
        _mark_stages(axis, history)
        axis.set_xlabel("epoch (dashed line = next unfreezing stage)")
        axis.set_ylabel(metric)
        axis.set_title(metric.capitalize())
        axis.grid(alpha=0.3)
        axis.legend()

    ConfusionMatrixDisplay.from_predictions(
        result.test_labels,
        result.test_predictions,
        display_labels=class_names,
        xticks_rotation="vertical",
        cmap="Blues",
        colorbar=False,
        ax=axes[2],
    )
    axes[2].set_title("Confusion matrix (test)")
    figure.suptitle(
        f"{result.title}: test accuracy {result.test_accuracy:.4f}, "
        f"macro F1 {result.test_macro_f1:.4f}"
    )
    figure.tight_layout()
    plt.show()


def plot_runs(
    results: list[RunResult], class_names: list[str], seed: int
) -> None:
    """Plot all runs of one seed with the largest training budget."""
    steps = max(result.steps for result in results)
    for result in results:
        if result.seed == seed and result.steps == steps:
            plot_run(result, class_names)


def plot_summary(frame: pd.DataFrame) -> None:
    """Mean test accuracy over seeds with std error bars, panel per budget.

    `frame` has one row per run (see `results_to_frame`).
    """
    budgets = frame["steps"].unique()
    run_order = frame["run"].unique()
    figure, axes = plt.subplots(
        1,
        len(budgets),
        figsize=(7.5 * len(budgets), 4.8),
        sharey=True,
        squeeze=False,
    )
    statistics = frame.groupby(["steps", "run", "model"])["test accuracy"]
    statistics = statistics.agg(["mean", "std"])
    lowest = (statistics["mean"] - statistics["std"].fillna(0)).min()

    for axis, steps in zip(axes[0], budgets, strict=True):
        budget = statistics.loc[steps].unstack("model").reindex(run_order)
        budget["mean"].plot.bar(
            yerr=budget["std"], capsize=3, rot=0, ax=axis, legend=False
        )
        for container in axis.containers:
            if isinstance(container, BarContainer):
                axis.bar_label(container, fmt="%.3f", fontsize=8)
        axis.set_title(f"{steps} steps per run")
        axis.set_xlabel("")
        axis.set_ylabel("test accuracy (mean ± std over seeds)")
        axis.set_ylim(max(0.0, lowest - 0.03), 1.0)
        axis.grid(axis="y", alpha=0.3)

    axes[0, 0].legend(title="model", loc="lower left")
    figure.tight_layout()
    plt.show()
