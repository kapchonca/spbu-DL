"""Aggregation of crowd labels: Majority Vote, Weighted MV, Dawid-Skene.

All functions take answers as a DataFrame with columns `task`, `worker`,
`label`, where labels are integers 0..K-1, and return labels per task as a
Series indexed by task.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

# Smallest probability used under a logarithm.
MIN_PROBABILITY = 1e-12


@dataclass
class EncodedAnswers:
    """Answers with tasks and workers replaced by integer indices."""

    task_idx: np.ndarray
    worker_idx: np.ndarray
    label: np.ndarray
    tasks: pd.Index
    workers: pd.Index
    n_classes: int

    @property
    def n_tasks(self) -> int:
        return len(self.tasks)

    @property
    def n_workers(self) -> int:
        return len(self.workers)


def encode_answers(
    answers: pd.DataFrame, n_classes: Optional[int] = None
) -> EncodedAnswers:
    """Replace task and worker names by integer indices."""
    task_idx, tasks = pd.factorize(answers["task"], sort=True)
    worker_idx, workers = pd.factorize(answers["worker"], sort=True)
    labels = answers["label"].to_numpy()
    if n_classes is None:
        n_classes = int(labels.max()) + 1
    return EncodedAnswers(
        task_idx=task_idx,
        worker_idx=worker_idx,
        label=labels,
        tasks=pd.Index(tasks, name="task"),
        workers=pd.Index(workers, name="worker"),
        n_classes=n_classes,
    )


def class_scores(encoded: EncodedAnswers, weights: np.ndarray) -> np.ndarray:
    """Sum of label weights for every pair (task, class)."""
    n_classes = encoded.n_classes
    flat_idx = encoded.task_idx * n_classes + encoded.label
    scores = np.bincount(
        flat_idx, weights=weights, minlength=encoded.n_tasks * n_classes
    )
    return scores.reshape(encoded.n_tasks, n_classes)


def argmax_random_ties(
    scores: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Row-wise argmax; ties between classes are broken at random."""
    is_max = np.isclose(scores, scores.max(axis=1, keepdims=True))
    random_keys = np.where(is_max, rng.random(scores.shape), -1.0)
    return random_keys.argmax(axis=1)


def weighted_majority_vote(
    answers: pd.DataFrame,
    worker_weights: pd.Series,
    rng: np.random.Generator,
) -> pd.Series:
    """Class with the largest total weight of votes for every task."""
    encoded = encode_answers(answers)
    weights = worker_weights.reindex(encoded.workers).to_numpy()
    if np.isnan(weights).any():
        raise ValueError("Every worker in answers must have a weight.")

    scores = class_scores(encoded, weights[encoded.worker_idx])
    labels = argmax_random_ties(scores, rng)
    return pd.Series(labels, index=encoded.tasks, name="agg_label")


def majority_vote(
    answers: pd.DataFrame, rng: np.random.Generator
) -> pd.Series:
    """Weighted majority vote with equal weights of all workers."""
    workers = answers["worker"].unique()
    equal_weights = pd.Series(1.0, index=workers)
    return weighted_majority_vote(answers, equal_weights, rng)


def shrink_accuracy(
    n_correct: pd.Series,
    n_total: pd.Series,
    prior_mean: float,
    prior_strength: float,
) -> pd.Series:
    """Accuracy estimate pulled to the population mean.

    A worker with few checked answers gets an estimate close to
    `prior_mean`; `prior_strength` is the number of pseudo-answers.
    """
    return (n_correct + prior_strength * prior_mean) / (
        n_total + prior_strength
    )


def accuracy_on_control(
    answers: pd.DataFrame, control: pd.Series, prior_strength: float
) -> pd.Series:
    """Worker accuracy estimated on control tasks with known answers."""
    workers = pd.Index(answers["worker"].unique(), name="worker")
    checked = answers[answers["task"].isin(control.index)]
    is_correct = pd.Series(
        checked["label"].to_numpy()
        == control.reindex(checked["task"]).to_numpy(),
        index=checked["worker"].to_numpy(),
    )
    by_worker = is_correct.groupby(level=0)
    n_correct = by_worker.sum().reindex(workers, fill_value=0)
    n_total = by_worker.size().reindex(workers, fill_value=0)
    return shrink_accuracy(
        n_correct, n_total, is_correct.mean(), prior_strength
    )


def agreement_with_others(
    answers: pd.DataFrame, rng: np.random.Generator, prior_strength: float
) -> pd.Series:
    """Share of worker labels equal to the majority of the other workers.

    The worker's own vote is removed from the task before voting, otherwise
    every label would partly agree with itself.
    """
    encoded = encode_answers(answers)
    votes = class_scores(encoded, np.ones(len(encoded.label)))
    own_vote = np.eye(encoded.n_classes)[encoded.label]
    others = votes[encoded.task_idx] - own_vote

    has_others = others.sum(axis=1) > 0
    if not has_others.any():
        raise ValueError("Agreement needs tasks with at least two labels.")
    agrees = (argmax_random_ties(others, rng) == encoded.label) & has_others
    n_agree = np.bincount(
        encoded.worker_idx, weights=agrees, minlength=encoded.n_workers
    )
    n_total = np.bincount(
        encoded.worker_idx, weights=has_others, minlength=encoded.n_workers
    )
    return shrink_accuracy(
        pd.Series(n_agree, index=encoded.workers),
        pd.Series(n_total, index=encoded.workers),
        n_agree.sum() / n_total.sum(),
        prior_strength,
    )


def accuracy_to_weight(accuracy: pd.Series, n_classes: int) -> pd.Series:
    """Vote weight log(p * (K - 1) / (1 - p)) of a worker with accuracy p.

    If workers are independent and spread their mistakes uniformly over the
    other classes, every vote for class k adds exactly this value to the
    log-posterior of k, so the weighted vote is the Bayes-optimal decision.
    Workers not better than random get zero weight.
    """
    accuracy = accuracy.clip(MIN_PROBABILITY, 1.0 - MIN_PROBABILITY)
    weights = np.log(accuracy * (n_classes - 1) / (1.0 - accuracy))
    return weights.clip(lower=0.0)


def _softmax_rows(log_scores: np.ndarray) -> np.ndarray:
    shifted = np.exp(log_scores - log_scores.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def _logsumexp_rows(log_scores: np.ndarray) -> np.ndarray:
    row_max = log_scores.max(axis=1)
    shifted = np.exp(log_scores - row_max[:, None])
    return row_max + np.log(shifted.sum(axis=1))


class DawidSkene:
    """Dawid-Skene model fitted with the EM algorithm.

    Every worker w has a confusion matrix confusion[w, k, l] =
    P(worker answers l | true class is k); labels of different workers are
    independent given the true class. Tasks with known labels (control
    tasks) can be passed to `fit`: their posteriors stay fixed.
    """

    def __init__(self, n_iter: int = 100, tol: float = 1e-7) -> None:
        self.n_iter = n_iter
        self.tol = tol

    def fit(
        self,
        answers: pd.DataFrame,
        known_labels: Optional[pd.Series] = None,
    ) -> "DawidSkene":
        encoded = encode_answers(answers)
        n_classes = encoded.n_classes

        # Start from the soft majority vote: shares of votes per class.
        votes = class_scores(encoded, np.ones(len(encoded.label)))
        posteriors = votes / votes.sum(axis=1, keepdims=True)

        known = np.zeros(encoded.n_tasks, dtype=bool)
        known_one_hot = np.zeros_like(posteriors)
        if known_labels is not None:
            known_labels = known_labels.reindex(encoded.tasks)
            known = known_labels.notna().to_numpy()
            known_one_hot[known] = np.eye(n_classes)[
                known_labels[known].astype(int).to_numpy()
            ]
            posteriors[known] = known_one_hot[known]

        self.log_likelihoods_: list[float] = []
        for _ in range(self.n_iter):
            priors, confusion = self._m_step(encoded, posteriors)
            log_joint = self._log_joint(encoded, priors, confusion)

            # Marginal log-likelihood; known tasks use their true class.
            task_ll = _logsumexp_rows(log_joint)
            task_ll[known] = (log_joint * known_one_hot).sum(axis=1)[known]
            self.log_likelihoods_.append(float(task_ll.sum()))

            posteriors = _softmax_rows(log_joint)
            posteriors[known] = known_one_hot[known]
            if self._converged():
                break

        self.n_iter_ = len(self.log_likelihoods_)
        self.priors_ = priors
        self.confusion_ = confusion
        self.workers_ = encoded.workers
        self.probas_ = pd.DataFrame(posteriors, index=encoded.tasks)
        self.labels_ = pd.Series(
            posteriors.argmax(axis=1), index=encoded.tasks, name="agg_label"
        )
        return self

    def fit_predict(
        self,
        answers: pd.DataFrame,
        known_labels: Optional[pd.Series] = None,
    ) -> pd.Series:
        return self.fit(answers, known_labels).labels_

    def _converged(self) -> bool:
        if len(self.log_likelihoods_) < 2:
            return False
        previous, current = self.log_likelihoods_[-2:]
        return current - previous < self.tol * abs(previous)

    @staticmethod
    def _m_step(
        encoded: EncodedAnswers, posteriors: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        n_classes = encoded.n_classes
        n_workers = encoded.n_workers
        priors = posteriors.mean(axis=0)

        # confusion[w, k, l]: expected number of labels l given by worker w
        # on tasks of true class k, normalized over l.
        flat_idx = encoded.worker_idx * n_classes + encoded.label
        confusion = np.empty((n_workers, n_classes, n_classes))
        for true_class in range(n_classes):
            confusion[:, true_class, :] = np.bincount(
                flat_idx,
                weights=posteriors[encoded.task_idx, true_class],
                minlength=n_workers * n_classes,
            ).reshape(n_workers, n_classes)

        row_sums = confusion.sum(axis=2, keepdims=True)
        # A worker without (expected) tasks of some class gets a uniform row.
        confusion = np.where(
            row_sums > 0,
            confusion / np.where(row_sums > 0, row_sums, 1.0),
            1.0 / n_classes,
        )
        return priors, confusion

    @staticmethod
    def _log_joint(
        encoded: EncodedAnswers, priors: np.ndarray, confusion: np.ndarray
    ) -> np.ndarray:
        """log P(true class = k) + sum of log P(label | k) for every task."""
        log_confusion = np.log(np.maximum(confusion, MIN_PROBABILITY))
        log_joint = np.empty((encoded.n_tasks, encoded.n_classes))
        for true_class in range(encoded.n_classes):
            label_terms = log_confusion[
                encoded.worker_idx, true_class, encoded.label
            ]
            log_joint[:, true_class] = np.bincount(
                encoded.task_idx,
                weights=label_terms,
                minlength=encoded.n_tasks,
            )
        log_joint += np.log(np.maximum(priors, MIN_PROBABILITY))
        return log_joint
