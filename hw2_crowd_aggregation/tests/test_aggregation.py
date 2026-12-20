"""Tests of the aggregation methods and data statistics."""
import numpy as np
import pandas as pd
import pytest
from crowdkit.aggregation import DawidSkene as CrowdKitDawidSkene
from crowdkit.metrics.data import alpha_krippendorff

from crowd_utils.aggregation import (
    DawidSkene,
    accuracy_to_weight,
    agreement_with_others,
    majority_vote,
    weighted_majority_vote,
)
from crowd_utils.generation import (
    CrowdDataset,
    GeneratorConfig,
    generate_crowd_dataset,
)
from crowd_utils.statistics import krippendorff_alpha_nominal


def make_answers(rows: list[tuple[str, str, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["task", "worker", "label"])


@pytest.fixture(scope="module")
def small_dataset() -> CrowdDataset:
    config = GeneratorConfig(n_tasks=2_000, n_workers=150)
    return generate_crowd_dataset(config, seed=0)


def test_majority_vote_and_random_ties() -> None:
    answers = make_answers(
        [
            ("a", "w1", 1), ("a", "w2", 1), ("a", "w3", 0),
            ("b", "w1", 0), ("b", "w2", 0), ("b", "w3", 1),
            ("c", "w1", 0), ("c", "w2", 1),
        ]
    )
    tie_labels = set()
    for seed in range(20):
        labels = majority_vote(answers, np.random.default_rng(seed))
        assert labels["a"] == 1
        assert labels["b"] == 0
        tie_labels.add(labels["c"])
    assert tie_labels == {0, 1}


def test_weighted_vote_follows_heavy_worker() -> None:
    answers = make_answers([("a", "w1", 1), ("a", "w2", 0), ("a", "w3", 0)])
    weights = pd.Series({"w1": 3.0, "w2": 1.0, "w3": 1.0})
    labels = weighted_majority_vote(answers, weights, np.random.default_rng(0))
    assert labels["a"] == 1


def test_weighted_vote_requires_all_weights() -> None:
    answers = make_answers([("a", "w1", 1), ("a", "w2", 0)])
    with pytest.raises(ValueError):
        weighted_majority_vote(
            answers, pd.Series({"w1": 1.0}), np.random.default_rng(0)
        )


def test_accuracy_to_weight() -> None:
    accuracy = pd.Series([0.3, 0.5, 0.75, 0.9])
    weights = accuracy_to_weight(accuracy, n_classes=2)
    expected = [0.0, 0.0, np.log(3.0), np.log(9.0)]
    np.testing.assert_allclose(weights, expected, atol=1e-9)
    # With 3 classes a random worker has accuracy 1/3 and zero weight.
    three_class = accuracy_to_weight(pd.Series([1.0 / 3.0]), n_classes=3)
    np.testing.assert_allclose(three_class, [0.0], atol=1e-9)


def test_agreement_ignores_own_vote() -> None:
    # w1 always disagrees with w2, w3 and w4, who always agree.
    answers = make_answers(
        [
            ("a", "w1", 1), ("a", "w2", 0), ("a", "w3", 0), ("a", "w4", 0),
            ("b", "w1", 0), ("b", "w2", 1), ("b", "w3", 1), ("b", "w4", 1),
        ]
    )
    agreement = agreement_with_others(
        answers, np.random.default_rng(0), prior_strength=0.0
    )
    expected = pd.Series({"w1": 0.0, "w2": 1.0, "w3": 1.0, "w4": 1.0})
    pd.testing.assert_series_equal(
        agreement, expected, check_names=False, check_index_type=False
    )


def test_agreement_needs_two_labels_per_task() -> None:
    answers = make_answers([("a", "w1", 1), ("b", "w2", 0)])
    with pytest.raises(ValueError):
        agreement_with_others(
            answers, np.random.default_rng(0), prior_strength=1.0
        )


def test_dawid_skene_likelihood_grows(small_dataset: CrowdDataset) -> None:
    model = DawidSkene().fit(small_dataset.answers)
    log_likelihoods = np.array(model.log_likelihoods_)
    assert np.all(np.diff(log_likelihoods) > -1e-6)


def test_dawid_skene_beats_majority_vote(small_dataset: CrowdDataset) -> None:
    truth = small_dataset.truth
    ds_labels = DawidSkene().fit_predict(small_dataset.answers)
    mv_labels = majority_vote(small_dataset.answers, np.random.default_rng(0))
    ds_accuracy = (ds_labels.reindex(truth.index) == truth).mean()
    mv_accuracy = (mv_labels.reindex(truth.index) == truth).mean()
    assert ds_accuracy > mv_accuracy


def test_dawid_skene_keeps_known_labels(small_dataset: CrowdDataset) -> None:
    known = 1 - small_dataset.truth.iloc[:50]
    model = DawidSkene().fit(small_dataset.answers, known)
    assert (model.labels_.reindex(known.index) == known).all()


def test_dawid_skene_matches_crowd_kit(small_dataset: CrowdDataset) -> None:
    # Fixed number of iterations: crowd-kit uses another stopping rule.
    n_iter = 20
    ours = DawidSkene(n_iter=n_iter, tol=-np.inf).fit(small_dataset.answers)
    reference = CrowdKitDawidSkene(n_iter=n_iter, tol=-np.inf).fit(
        small_dataset.answers
    )
    reference_probas = reference.probas_.reindex(ours.probas_.index)
    np.testing.assert_allclose(
        ours.probas_[1], reference_probas[1], atol=1e-3
    )


def test_krippendorff_alpha_matches_crowd_kit(
    small_dataset: CrowdDataset,
) -> None:
    answers = small_dataset.answers
    np.testing.assert_allclose(
        krippendorff_alpha_nominal(answers),
        alpha_krippendorff(answers),
        atol=1e-6,
    )
