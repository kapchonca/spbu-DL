"""Running aggregation methods and measuring their quality."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

from crowd_utils.aggregation import (
    DawidSkene,
    accuracy_on_control,
    accuracy_to_weight,
    agreement_with_others,
    majority_vote,
    weighted_majority_vote,
)
from crowd_utils.generation import GeneratorConfig, generate_crowd_dataset

METRICS = ("accuracy", "macro F1", "recall of 0", "recall of 1")


def split_gold(
    gold: pd.Series, control_size: int, rng: np.random.Generator
) -> tuple[pd.Series, pd.Series]:
    """Random split of tasks with known answers into control and test."""
    order = rng.permutation(len(gold))
    control = gold.iloc[np.sort(order[:control_size])]
    test = gold.iloc[np.sort(order[control_size:])]
    return control, test


def limit_overlap(
    answers: pd.DataFrame, max_overlap: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Keep at most `max_overlap` random labels for every task."""
    shuffled = answers.sample(frac=1.0, random_state=rng)
    keep = shuffled.groupby("task").cumcount() < max_overlap
    return shuffled[keep].sort_index()


def aggregate_all(
    answers: pd.DataFrame,
    control: pd.Series,
    prior_strength: float,
    rng: np.random.Generator,
) -> dict[str, pd.Series]:
    """Aggregated labels of every method, keyed by method name."""
    n_classes = int(answers["label"].max()) + 1
    agreement_weights = accuracy_to_weight(
        agreement_with_others(answers, rng, prior_strength), n_classes
    )
    control_weights = accuracy_to_weight(
        accuracy_on_control(answers, control, prior_strength), n_classes
    )
    return {
        "MV": majority_vote(answers, rng),
        "WMV (agreement)": weighted_majority_vote(
            answers, agreement_weights, rng
        ),
        "WMV (control)": weighted_majority_vote(answers, control_weights, rng),
        "DS": DawidSkene().fit_predict(answers),
        "DS + control": DawidSkene().fit_predict(answers, control),
    }


def quality(predicted: pd.Series, truth: pd.Series) -> dict[str, float]:
    """Accuracy, macro F1 and recall of both classes on the test tasks."""
    predicted = predicted.reindex(truth.index)
    if predicted.isna().any():
        raise ValueError("Some test tasks have no aggregated label.")

    recalls = recall_score(truth, predicted, labels=[0, 1], average=None)
    return {
        "accuracy": accuracy_score(truth, predicted),
        "macro F1": f1_score(truth, predicted, average="macro"),
        "recall of 0": recalls[0],
        "recall of 1": recalls[1],
    }


def evaluate_overlaps(
    answers: pd.DataFrame,
    control: pd.Series,
    test: pd.Series,
    overlaps: list[int],
    prior_strength: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Quality of every method for every limit on labels per task."""
    rows = []
    for overlap in overlaps:
        limited = limit_overlap(answers, overlap, rng)
        predictions = aggregate_all(limited, control, prior_strength, rng)
        for method, labels in predictions.items():
            rows.append(
                {"overlap": overlap, "method": method}
                | quality(labels, test)
            )
    return pd.DataFrame(rows)


def run_synthetic_experiment(
    config: GeneratorConfig,
    seeds: list[int],
    control_share: float,
    overlaps: list[int],
    prior_strength: float,
) -> pd.DataFrame:
    """Generate a new crowd for every seed and evaluate all methods.

    Control tasks are a random `control_share` of all tasks; all other
    tasks are used for testing because the truth is known for them.
    """
    results = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        dataset = generate_crowd_dataset(config, seed)
        control_size = round(control_share * config.n_tasks)
        control, test = split_gold(dataset.truth, control_size, rng)
        result = evaluate_overlaps(
            dataset.answers, control, test, overlaps, prior_strength, rng
        )
        results.append(result.assign(seed=seed))
    return pd.concat(results, ignore_index=True)


def run_real_experiment(
    answers: pd.DataFrame,
    gold: pd.Series,
    seeds: list[int],
    control_share: float,
    overlaps: list[int],
    prior_strength: float,
) -> pd.DataFrame:
    """Evaluate all methods on real data with random control/test splits.

    `control_share` is a share of all tasks, as in the synthetic experiment;
    the remaining gold tasks are used for testing.
    """
    control_size = round(control_share * answers["task"].nunique())
    results = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        control, test = split_gold(gold, control_size, rng)
        result = evaluate_overlaps(
            answers, control, test, overlaps, prior_strength, rng
        )
        results.append(result.assign(seed=seed))
    return pd.concat(results, ignore_index=True)


def summarize(results: pd.DataFrame, overlap: int) -> pd.DataFrame:
    """Table "mean ± std over seeds" for the given overlap."""
    selected = results[results["overlap"] == overlap]
    grouped = selected.groupby("method", sort=False)[list(METRICS)]
    means, stds = grouped.mean(), grouped.std()
    return means.combine(
        stds, lambda mean, std: mean.map("{:.3f}".format)
        + " ± " + std.map("{:.3f}".format)
    )
