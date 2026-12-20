"""Selection and quality analysis of pseudo-labels."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch


@dataclass
class PseudoLabelConfig:
    """Settings of pseudo-labeling.

    per_class_limits: max number of pseudo-labels per class, one value per
        round (the number of values is the number of rounds).
    threshold: minimal softmax confidence of a pseudo-label.
    labeled_share: share of every student batch drawn from labeled images.
    """

    per_class_limits: list[int]
    threshold: float
    labeled_share: float


@dataclass
class PseudoLabels:
    """Pseudo-labeled images selected from the unlabeled pool.

    true_labels are the hidden ground-truth labels. They are never used for
    training, only to measure how good the pseudo-labels are.
    """

    indices: np.ndarray
    labels: np.ndarray
    confidences: np.ndarray
    true_labels: np.ndarray

    @property
    def accuracy(self) -> float:
        return float((self.labels == self.true_labels).mean())


def select_pseudo_labels(
    probabilities: torch.Tensor,
    unlabeled_indices: np.ndarray,
    true_labels: np.ndarray,
    per_class_limit: int,
    threshold: float,
) -> PseudoLabels:
    """Keep confident predictions, at most `per_class_limit` per class.

    For every predicted class the most confident images with confidence
    >= threshold are taken. The per-class limit keeps the pseudo-labeled
    set balanced: otherwise easy classes (e.g. Forest) would dominate it.
    """
    confidences, predictions = probabilities.max(dim=1)
    selected = []
    for class_id in range(probabilities.shape[1]):
        is_candidate = (predictions == class_id) & (confidences >= threshold)
        candidates = torch.nonzero(is_candidate).flatten()
        order = torch.argsort(confidences[candidates], descending=True)
        selected.append(candidates[order[:per_class_limit]])

    positions = torch.cat(selected).numpy()
    return PseudoLabels(
        indices=unlabeled_indices[positions],
        labels=predictions[positions].numpy(),
        confidences=confidences[positions].numpy(),
        true_labels=true_labels[positions],
    )


def describe_pseudo_labels(
    pseudo_labels: PseudoLabels, class_names: list[str]
) -> pd.DataFrame:
    """Per-class number of pseudo-labels and their accuracy (precision)."""
    frame = pd.DataFrame(
        {
            "class": [class_names[label] for label in pseudo_labels.labels],
            "correct": pseudo_labels.labels == pseudo_labels.true_labels,
        }
    )
    stats = frame.groupby("class")["correct"].agg(["size", "mean"])
    stats = stats.reindex(class_names)
    return stats.rename(columns={"size": "selected", "mean": "accuracy"})


def make_sample_weights(
    num_labeled: int, num_pseudo_labeled: int, labeled_share: float
) -> np.ndarray:
    """Sampling weights that give labeled images a fixed share of a batch.

    The labeled images come first, then the pseudo-labeled ones. Without
    such weights 1000 labeled images would be lost among thousands of easy
    pseudo-labeled ones and would be seen several times less often than
    during the teacher's training.
    """
    return np.concatenate(
        [
            np.full(num_labeled, labeled_share / num_labeled),
            np.full(
                num_pseudo_labeled, (1 - labeled_share) / num_pseudo_labeled
            ),
        ]
    )


def summarize_pseudo_labels(statistics: pd.DataFrame) -> pd.DataFrame:
    """Per-class pseudo-label statistics averaged over seeds.

    Rows are classes, columns are (budget in steps, round, metric), where
    the metric is the number of selected images or their accuracy.
    """
    frame = statistics.rename_axis("class").reset_index()
    table = frame.groupby(["steps", "round", "class"])[
        ["selected", "accuracy"]
    ].mean()
    return (
        table.unstack(["steps", "round"])
        .reorder_levels([1, 2, 0], axis=1)
        .sort_index(axis=1)
    )
