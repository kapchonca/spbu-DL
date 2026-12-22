"""Descriptive statistics of a crowd labelling dataset."""
import numpy as np
import pandas as pd

from crowd_utils.aggregation import majority_vote


def vote_counts(answers: pd.DataFrame) -> pd.DataFrame:
    """Matrix tasks x classes with the number of votes for every class."""
    return answers.groupby(["task", "label"]).size().unstack(fill_value=0)


def gini(values: np.ndarray) -> float:
    """Gini coefficient: 0 is perfect equality, 1 is maximal inequality."""
    sorted_values = np.sort(values)
    n = len(sorted_values)
    ranks = np.arange(1, n + 1)
    return float(
        (2 * ranks - n - 1).dot(sorted_values) / (n * sorted_values.sum())
    )


def pairwise_agreement(answers: pd.DataFrame) -> float:
    """Share of agreeing pairs among all pairs of labels on the same task."""
    counts = vote_counts(answers).to_numpy()
    n_labels = counts.sum(axis=1)
    agreeing_pairs = (counts * (counts - 1)).sum()
    all_pairs = (n_labels * (n_labels - 1)).sum()
    return float(agreeing_pairs / all_pairs)


def krippendorff_alpha_nominal(answers: pd.DataFrame) -> float:
    """Krippendorff's alpha for nominal labels.

    alpha = 1 - D_o / D_e, where D_o is the observed disagreement inside
    tasks and D_e is the disagreement expected from the overall label
    distribution. Tasks with a single label are not pairable and skipped.
    """
    counts = vote_counts(answers).to_numpy().astype(float)
    n_labels = counts.sum(axis=1)
    counts = counts[n_labels >= 2]
    n_labels = n_labels[n_labels >= 2]
    n_total = n_labels.sum()

    # Number of ordered pairs of different labels in each task.
    disagreeing = n_labels ** 2 - (counts ** 2).sum(axis=1)
    observed = (disagreeing / (n_labels - 1)).sum() / n_total

    class_totals = counts.sum(axis=0)
    expected = (n_total ** 2 - (class_totals ** 2).sum()) / (
        n_total * (n_total - 1)
    )
    return float(1.0 - observed / expected)


def worker_gold_quality(
    answers: pd.DataFrame, gold: pd.Series
) -> pd.DataFrame:
    """Number of gold labels, accuracy, sensitivity and specificity."""
    merged = answers.merge(
        gold.rename("true_label"), left_on="task", right_index=True
    )
    merged["correct"] = merged["label"] == merged["true_label"]
    grouped = merged.groupby("worker")
    quality = pd.DataFrame(
        {
            "n_gold": grouped.size(),
            "accuracy": grouped["correct"].mean(),
            "sensitivity": merged[merged["true_label"] == 1]
            .groupby("worker")["correct"]
            .mean(),
            "specificity": merged[merged["true_label"] == 0]
            .groupby("worker")["correct"]
            .mean(),
        }
    )
    return quality


def correct_votes_distribution(
    answers: pd.DataFrame, gold: pd.Series, overlap: int
) -> pd.Series:
    """Distribution of the number of correct votes on gold tasks.

    Only tasks with exactly `overlap` labels are used.
    """
    merged = answers.merge(
        gold.rename("true_label"), left_on="task", right_index=True
    )
    merged["correct"] = merged["label"] == merged["true_label"]
    per_task = merged.groupby("task")["correct"].agg(["size", "sum"])
    per_task = per_task[per_task["size"] == overlap]
    distribution = per_task["sum"].value_counts(normalize=True)
    return distribution.reindex(range(overlap + 1), fill_value=0.0)


def accuracy_by_activity(
    answers: pd.DataFrame, gold: pd.Series, bins: list[float]
) -> pd.Series:
    """Label accuracy on gold tasks for workers grouped by activity.

    Activity is the total number of labels of a worker; `bins` are the
    edges of the groups, e.g. [0, 20, 40, inf].
    """
    activity = answers.groupby("worker").size()
    gold_answers = answers[answers["task"].isin(gold.index)]
    is_correct = (
        gold_answers["label"].to_numpy()
        == gold.reindex(gold_answers["task"]).to_numpy()
    )
    names = [
        f"{low + 1:.0f}+" if np.isinf(high) else f"{low + 1:.0f}-{high:.0f}"
        for low, high in zip(bins[:-1], bins[1:])
    ]
    groups = pd.cut(
        activity.reindex(gold_answers["worker"]).to_numpy(), bins, labels=names
    )
    return pd.Series(is_correct).groupby(groups, observed=False).mean()


def dataset_statistics(
    answers: pd.DataFrame,
    gold: pd.Series,
    min_gold_labels: int,
    rng: np.random.Generator,
) -> pd.Series:
    """Summary statistics used to compare synthetic and real datasets."""
    labels_per_task = answers.groupby("task").size()
    labels_per_worker = answers.groupby("worker").size().sort_values(
        ascending=False
    )
    top_count = max(1, len(labels_per_worker) // 10)

    gold_answers = answers[answers["task"].isin(gold.index)]
    gold_labels = gold.reindex(gold_answers["task"]).to_numpy()
    is_correct = gold_answers["label"].to_numpy() == gold_labels

    quality = worker_gold_quality(answers, gold)
    active = quality[quality["n_gold"] >= min_gold_labels]
    mv_labels = majority_vote(answers, rng).reindex(gold.index)

    stats = {
        "tasks": len(labels_per_task),
        "workers": len(labels_per_worker),
        "labels": len(answers),
        "labels per task, mean": labels_per_task.mean(),
        "share of tasks with max overlap": (
            labels_per_task == labels_per_task.max()
        ).mean(),
        "labels per worker, median": labels_per_worker.median(),
        "labels per worker, mean": labels_per_worker.mean(),
        "labels per worker, p90": labels_per_worker.quantile(0.9),
        "labels per worker, p99": labels_per_worker.quantile(0.99),
        "labels per worker, Gini": gini(labels_per_worker.to_numpy()),
        "share of labels by top 10% workers": (
            labels_per_worker.iloc[:top_count].sum() / len(answers)
        ),
        "share of '1' in gold": gold.mean(),
        "share of '1' in crowd labels": answers["label"].mean(),
        "share of '1' in crowd labels on gold": gold_answers["label"].mean(),
        "label accuracy on gold": is_correct.mean(),
        "label sensitivity on gold": is_correct[gold_labels == 1].mean(),
        "label specificity on gold": is_correct[gold_labels == 0].mean(),
        "gold labels per worker, median": quality["n_gold"].median(),
        f"workers with >= {min_gold_labels} gold labels": len(active),
        "their accuracy, p10": active["accuracy"].quantile(0.1),
        "their accuracy, median": active["accuracy"].median(),
        "their accuracy, p90": active["accuracy"].quantile(0.9),
        "pairwise agreement": pairwise_agreement(answers),
        "Krippendorff's alpha": krippendorff_alpha_nominal(answers),
        "MV accuracy on gold": (mv_labels == gold).mean(),
    }
    return pd.Series(stats)
