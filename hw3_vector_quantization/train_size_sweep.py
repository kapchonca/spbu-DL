"""How the errors of PQ, AQ and TQ depend on the size of the training set.

Every job (dataset, seed, training size) is independent, so jobs run in
parallel processes. The training sets of one dataset and seed are nested:
the first n vectors of one shuffled pool, so a larger set contains a
smaller one.
"""

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from data_utils import make_noisy_centers, make_random_vectors
from experiment import (
    METHODS,
    QuantizerSettings,
    build_quantizer,
    class_center_error,
    evaluate_quantizer,
    shannon_bound,
)


@dataclass(frozen=True)
class DataSettings:
    """How the pool of vectors of every dataset is built."""

    pool_size: int  # vectors available for training (the largest set)
    n_test: int
    dim: int
    n_clusters: int
    noise_std: float
    text_cache: Path  # embeddings saved by data_utils.load_text_embeddings


@dataclass(frozen=True)
class Job:
    dataset: str
    seed: int
    n_train: int


def make_split(
    dataset: str,
    seed: int,
    settings: DataSettings,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Shuffled training pool and test set of one dataset.

    Returns (x_pool, x_test, labels_pool, labels_test); labels are None for
    the random dataset. The seed changes the vectors of the random and
    synthetic datasets and the split of the (fixed) text sample.
    """
    rng = np.random.default_rng(seed)
    n_total = settings.pool_size + settings.n_test
    if dataset == "random":
        x, labels = make_random_vectors(n_total, settings.dim, rng), None
    elif dataset == "synthetic":
        x, labels = make_noisy_centers(n_total, settings.dim,
                                       settings.n_clusters,
                                       settings.noise_std, rng)
    elif dataset == "text":
        cached = np.load(settings.text_cache, allow_pickle=False)
        x, labels = cached["embeddings"], cached["labels"]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    if labels is None:
        x_pool, x_test = train_test_split(
            x, test_size=settings.n_test, random_state=seed)
        return x_pool, x_test, None, None
    x_pool, x_test, labels_pool, labels_test = train_test_split(
        x, labels, test_size=settings.n_test, stratify=labels,
        random_state=seed)
    return x_pool, x_test, labels_pool, labels_test


def run_job(
    job: Job,
    data_settings: DataSettings,
    quantizer_settings: QuantizerSettings,
    n_codebooks: int,
    n_threads: int,
) -> list[dict[str, float | int | str | list[float]]]:
    """Fit PQ, AQ and TQ on the first job.n_train vectors of the pool.

    Every result row also holds the reference error of the dataset: the
    Shannon bound for random data, the class-center error otherwise.
    """
    start = time.perf_counter()
    # Several jobs share the machine, so each one gets a few BLAS threads.
    with threadpool_limits(limits=n_threads):
        x_pool, x_test, labels_pool, labels_test = make_split(
            job.dataset, job.seed, data_settings)
        if job.n_train > len(x_pool):
            raise ValueError(f"Pool has only {len(x_pool)} vectors.")
        x_train = x_pool[:job.n_train]

        rows = []
        for method in METHODS:
            quantizer = build_quantizer(method, n_codebooks,
                                        quantizer_settings, job.seed)
            rows.append({
                "dataset": job.dataset,
                "seed": job.seed,
                "n_train": job.n_train,
                "method": method,
                **evaluate_quantizer(quantizer, x_train, x_test),
            })

        if labels_pool is None:
            bits = n_codebooks * int(np.log2(quantizer_settings.codebook_size))
            reference = shannon_bound(bits, x_train.shape[1])
        else:
            reference = class_center_error(
                x_train, x_test, labels_pool[:job.n_train], labels_test)
    for row in rows:
        row["reference error"] = reference
        row["job, s"] = time.perf_counter() - start
    return rows
