"""Experiment helpers shared by the notebooks: build, fit and score."""

import time
from dataclasses import dataclass

import numpy as np

from quantizers import (
    AdditiveQuantizer,
    ProductQuantizer,
    Quantizer,
    TreeQuantizer,
)


METHODS = ("PQ", "AQ", "TQ")


@dataclass(frozen=True)
class QuantizerSettings:
    """Hyperparameters shared by all runs of an experiment."""

    codebook_size: int = 256
    n_iterations: int = 3
    beam_width: int = 16
    ilp_time_limit: float = 60.0
    ilp_gap: float = 1e-3


def build_quantizer(
    method: str,
    n_codebooks: int,
    settings: QuantizerSettings,
    seed: int,
) -> Quantizer:
    """Create an unfitted quantizer by its short name (PQ, AQ or TQ)."""
    if method == "PQ":
        return ProductQuantizer(n_codebooks, settings.codebook_size, seed)
    if method == "AQ":
        return AdditiveQuantizer(
            n_codebooks, settings.codebook_size, seed,
            beam_width=settings.beam_width,
            n_iterations=settings.n_iterations)
    if method == "TQ":
        return TreeQuantizer(
            n_codebooks, settings.codebook_size, seed,
            n_iterations=settings.n_iterations,
            ilp_time_limit=settings.ilp_time_limit,
            ilp_gap=settings.ilp_gap)
    raise ValueError(f"Unknown method: {method}")


def evaluate_quantizer(
    quantizer: Quantizer,
    x_train: np.ndarray,
    x_test: np.ndarray,
) -> dict[str, float | list[float]]:
    """Fit on x_train, measure relative errors and timings.

    The relative error is the squared reconstruction error divided by the
    squared distance to the training mean (0 is perfect, 1 is as bad as
    replacing every vector by the mean).
    """
    mean = x_train.mean(axis=0)
    train_variance = ((x_train - mean) ** 2).sum(axis=1).mean()
    test_variance = ((x_test - mean) ** 2).sum(axis=1).mean()

    start = time.perf_counter()
    quantizer.fit(x_train, x_test)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    quantizer.encode(x_test)
    encode_seconds = time.perf_counter() - start

    # Histories hold the mean squared error after every iteration,
    # the last element is the error of the final model.
    train_curve = np.array(quantizer.train_history) / train_variance
    test_curve = np.array(quantizer.val_history) / test_variance
    return {
        "train error": train_curve[-1],
        "test error": test_curve[-1],
        "fit, s": fit_seconds,
        "encode 1000 vectors, ms": 1e6 * encode_seconds / len(x_test),
        "train curve": train_curve.tolist(),
        "test curve": test_curve.tolist(),
    }


def shannon_bound(bits: int, dim: int) -> float:
    """Distortion-rate bound for a Gaussian source, relative to variance."""
    return 2.0 ** (-2 * bits / dim)


def class_center_error(
    x_train: np.ndarray,
    x_test: np.ndarray,
    labels_train: np.ndarray,
    labels_test: np.ndarray,
) -> float:
    """Relative test error if every vector is replaced by its class mean."""
    classes = np.unique(labels_train)
    centers = np.stack([x_train[labels_train == label].mean(axis=0)
                        for label in classes])
    x_hat = centers[np.searchsorted(classes, labels_test)]
    variance = ((x_test - x_train.mean(axis=0)) ** 2).sum()
    return ((x_test - x_hat) ** 2).sum() / variance
