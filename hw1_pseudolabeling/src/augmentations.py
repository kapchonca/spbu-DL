"""Augmentation levels for iterative (progressively stronger) augmentation."""

from collections.abc import Sequence

import torch
from torch import nn
from torchvision.transforms import v2

# Level k contains all augmentations of level k - 1 plus new ones
AUGMENTATION_LEVEL_NAMES = (
    "no augmentation",
    "flips + 90-degree rotations",
    "+ random resized crop + color jitter",
    "+ RandAugment + random erasing",
)


class RandomRotation90(nn.Module):
    """Rotate an image by a random multiple of 90 degrees.

    Satellite images have no fixed "up" direction, so such rotations
    do not change the class. Rotation by 90 degrees is exact (no
    interpolation and no black corners).
    """

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        turns = int(torch.randint(0, 4, (1,)))
        return torch.rot90(image, turns, dims=(-2, -1))


def build_transform(
    level: int,
    image_size: int,
    mean: Sequence[float],
    std: Sequence[float],
) -> v2.Compose:
    """Build the transform of a given augmentation level.

    Level 0 is also the evaluation transform. Input is a uint8 tensor of
    shape (3, H, W), output is a normalized float tensor.
    """
    if not 0 <= level < len(AUGMENTATION_LEVEL_NAMES):
        raise ValueError(f"Unknown augmentation level: {level}")

    if level >= 2:
        transforms = [
            v2.RandomResizedCrop(image_size, scale=(0.5, 1.0), antialias=True)
        ]
    else:
        transforms = [v2.Resize(image_size, antialias=True)]

    if level >= 1:
        transforms += [
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            RandomRotation90(),
        ]
    if level >= 2:
        transforms.append(
            v2.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02
            )
        )
    if level >= 3:
        transforms.append(v2.RandAugment(num_ops=2, magnitude=7))

    transforms += [
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=list(mean), std=list(std)),
    ]
    if level >= 3:
        transforms.append(v2.RandomErasing(p=0.25))

    return v2.Compose(transforms)
