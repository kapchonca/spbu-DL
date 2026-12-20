"""Datasets for the vector quantization experiments."""

from pathlib import Path

import numpy as np


DBPEDIA_DATASET = "fancyzhx/dbpedia_14"


def make_random_vectors(
    n_samples: int,
    dim: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample vectors from the standard normal distribution N(0, I)."""
    return rng.standard_normal((n_samples, dim))


def make_noisy_centers(
    n_samples: int,
    dim: int,
    n_clusters: int,
    noise_std: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample points as random cluster centers plus isotropic Gaussian noise.

    Centers are drawn from N(0, I), so the distance between two centers is
    about sqrt(2 * dim), while the noise norm is about noise_std * sqrt(dim).
    With noise_std << 1 the clusters are well separated by construction.
    """
    centers = rng.standard_normal((n_clusters, dim))
    labels = rng.integers(0, n_clusters, size=n_samples)
    noise = noise_std * rng.standard_normal((n_samples, dim))
    return centers[labels] + noise, labels


def load_text_embeddings(
    n_per_class: int,
    model_name: str,
    cache_path: Path,
    seed: int,
    split: str = "test",
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Embed a class-balanced sample of DBpedia-14 texts.

    DBpedia-14 has 14 non-overlapping topics (Company, Artist, Animal, ...),
    so the embeddings of its texts are expected to form topic clusters.
    The "test" split has 5000 texts per topic, the "train" split 40 000.
    device=None lets sentence-transformers use a GPU when there is one.
    The result is cached in a .npz file because encoding is slow on CPU.
    """
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        return (
            cached["embeddings"],
            cached["labels"],
            cached["class_names"].tolist(),
        )

    # Heavy imports are kept local: they are needed only to build the cache.
    from datasets import load_dataset
    from datasets.utils import logging as datasets_logging
    from huggingface_hub.utils import logging as hub_logging
    from sentence_transformers import SentenceTransformer
    from transformers.utils import logging as transformers_logging

    # The Hub answers anonymous requests with a server-side warning that
    # suggests setting HF_TOKEN for higher rate limits. The dataset and the
    # model are public, so no token is needed: the Hub logger shows errors
    # only. Download and loading progress bars would only clutter the output.
    hub_logging.set_verbosity_error()
    datasets_logging.disable_progress_bar()
    transformers_logging.disable_progress_bar()

    dataset = load_dataset(DBPEDIA_DATASET, split=split)
    class_names = dataset.features["label"].names
    all_labels = np.array(dataset["label"])

    rng = np.random.default_rng(seed)
    indices = np.concatenate([
        rng.choice(np.flatnonzero(all_labels == label), n_per_class,
                   replace=False)
        for label in range(len(class_names))
    ])
    texts = [text.strip() for text in dataset.select(indices)["content"]]

    model = SentenceTransformer(model_name, device=device)
    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float64)
    labels = all_labels[indices]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        embeddings=embeddings,
        labels=labels,
        class_names=np.array(class_names),
    )
    return embeddings, labels, class_names
