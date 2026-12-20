"""EuroSAT loading, semi-supervised split and an in-memory dataset."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import (
    DataLoader,
    Dataset,
    RandomSampler,
    Sampler,
    WeightedRandomSampler,
)
from torchvision.datasets import EuroSAT
from torchvision.io import ImageReadMode, decode_image


@dataclass
class ImageCollection:
    """All images of a dataset kept in memory as one uint8 tensor."""

    images: torch.Tensor
    labels: np.ndarray
    class_names: list[str]


@dataclass
class SemiSupervisedSplit:
    """Indices of four disjoint parts of the dataset."""

    labeled: np.ndarray
    val: np.ndarray
    test: np.ndarray
    unlabeled: np.ndarray


class IndexedImageDataset(Dataset):
    """A subset of in-memory images with its own labels and transform."""

    def __init__(
        self,
        images: torch.Tensor,
        indices: np.ndarray,
        labels: np.ndarray,
        transform: Callable[[torch.Tensor], torch.Tensor],
        sample_weights: np.ndarray | None = None,
    ) -> None:
        self.images = images
        self.indices = torch.as_tensor(indices)
        self.labels = torch.as_tensor(labels)
        self.transform = transform
        # Relative chance of every image to be drawn into a training batch;
        # None means that all images are drawn equally often
        self.sample_weights = sample_weights

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.images[self.indices[item]]
        return self.transform(image), self.labels[item]


def load_eurosat(root: Path) -> ImageCollection:
    """Download EuroSAT RGB if needed and decode all images into one tensor."""
    dataset = EuroSAT(root=str(root), download=True)
    first_image = decode_image(dataset.samples[0][0], mode=ImageReadMode.RGB)
    images = torch.empty((len(dataset), *first_image.shape), dtype=torch.uint8)

    # Fill a preallocated tensor instead of stacking a list:
    # this keeps peak memory at one copy of the dataset (~330 MB)
    for position, (path, _) in enumerate(dataset.samples):
        images[position] = decode_image(path, mode=ImageReadMode.RGB)

    return ImageCollection(images, np.array(dataset.targets), dataset.classes)


def make_semi_supervised_split(
    labels: np.ndarray,
    test_fraction: float,
    val_per_class: int,
    labeled_per_class: int,
    seed: int,
) -> SemiSupervisedSplit:
    """Split indices into labeled / validation / test / unlabeled parts.

    The test part is a stratified fraction of the whole dataset. From the
    rest, every class gives `val_per_class` validation images and
    `labeled_per_class` labeled training images; all other images go to
    the unlabeled pool (their labels are used only for analysis).
    """
    train_pool, test = train_test_split(
        np.arange(len(labels)),
        test_size=test_fraction,
        stratify=labels,
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    val, labeled, unlabeled = [], [], []
    labeled_end = val_per_class + labeled_per_class

    for class_id in np.unique(labels):
        class_indices = rng.permutation(
            train_pool[labels[train_pool] == class_id]
        )
        val.append(class_indices[:val_per_class])
        labeled.append(class_indices[val_per_class:labeled_end])
        unlabeled.append(class_indices[labeled_end:])

    return SemiSupervisedSplit(
        labeled=np.sort(np.concatenate(labeled)),
        val=np.sort(np.concatenate(val)),
        test=np.sort(test),
        unlabeled=np.sort(np.concatenate(unlabeled)),
    )


def make_train_loader(
    dataset: IndexedImageDataset,
    batch_size: int,
    num_steps: int,
    generator: torch.Generator,
    num_workers: int,
) -> DataLoader:
    """Build a loader that yields exactly `num_steps` shuffled batches.

    Without sample weights the sampler goes through the dataset in random
    order as many times as needed, so the length of an epoch does not
    depend on the dataset size. With sample weights images are drawn with
    replacement, proportionally to their weights.
    """
    num_samples = batch_size * num_steps
    sampler: Sampler
    if dataset.sample_weights is None:
        sampler = RandomSampler(
            dataset,
            replacement=False,
            num_samples=num_samples,
            generator=generator,
        )
    else:
        sampler = WeightedRandomSampler(
            torch.as_tensor(dataset.sample_weights, dtype=torch.double),
            num_samples=num_samples,
            replacement=True,
            generator=generator,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        drop_last=True,
        num_workers=num_workers,
        # Page-locked memory speeds up copying batches to the GPU
        pin_memory=torch.cuda.is_available(),
    )


def make_eval_loader(
    dataset: Dataset, batch_size: int, num_workers: int
) -> DataLoader:
    """Build a loader for evaluation and inference (fixed order).

    Worker processes prepare images here too. In the main process PyTorch
    uses one thread per physical core of the host; in a rented container
    this can be far more threads than the cores it may use (96 vs ~23 on
    my GPU machine), and per-image operations become about 9 times slower.
    Workers run with one thread each.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
