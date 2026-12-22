"""Training with gradual unfreezing, layer-wise learning rates and
iterative augmentation."""

import copy
import itertools
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from src.augmentations import AUGMENTATION_LEVEL_NAMES
from src.data import IndexedImageDataset, make_train_loader
from src.models import (
    count_parameters,
    freeze_batchnorm_statistics,
    set_trainable_groups,
)


@dataclass
class StageConfig:
    """One stage of training.

    unfrozen_fraction: share of backbone layer groups that are trainable,
        counted from the head (the classifier is always trainable).
    lr: learning rate of the classifier; a group at depth d gets
        lr * layer_decay ** d.
    augmentation_level: index in AUGMENTATION_LEVEL_NAMES.
    """

    unfrozen_fraction: float
    epochs: int
    lr: float
    augmentation_level: int


@dataclass
class TrainConfig:
    """Training schedule: stages and optimizer settings.

    The length of an epoch (number of optimizer steps) is not part of the
    schedule: it is the training budget and is passed to `fit` separately.
    """

    stages: list[StageConfig]
    batch_size: int
    layer_decay: float
    weight_decay: float
    warmup_fraction: float


def get_num_trainable(stage: StageConfig, num_groups: int) -> int:
    """Number of trainable layer groups (classifier included) at a stage."""
    return 1 + round(stage.unfrozen_fraction * (num_groups - 1))


def describe_schedule(
    layer_groups: list[list[nn.Parameter]], config: TrainConfig
) -> pd.DataFrame:
    """Table: trainable groups, weights and learning rates of every stage."""
    total_parameters = count_parameters(layer_groups, len(layer_groups))
    rows = []
    for stage_id, stage in enumerate(config.stages):
        num_trainable = get_num_trainable(stage, len(layer_groups))
        trainable_parameters = count_parameters(layer_groups, num_trainable)
        rows.append(
            {
                "stage": stage_id,
                "epochs": stage.epochs,
                "trainable groups": f"{num_trainable} / {len(layer_groups)}",
                "trainable weights": trainable_parameters / total_parameters,
                "classifier lr": stage.lr,
                "deepest trainable lr": (
                    stage.lr * config.layer_decay ** (num_trainable - 1)
                ),
                "augmentation": AUGMENTATION_LEVEL_NAMES[
                    stage.augmentation_level
                ],
            }
        )
    return pd.DataFrame(rows).set_index("stage")


def build_optimizer(
    layer_groups: list[list[nn.Parameter]],
    num_trainable: int,
    lr: float,
    layer_decay: float,
    weight_decay: float,
) -> AdamW:
    """AdamW with a smaller learning rate for deeper (earlier) layers."""
    param_groups = [
        {"params": group, "lr": lr * layer_decay**depth}
        for depth, group in enumerate(layer_groups[:num_trainable])
    ]
    return AdamW(param_groups, weight_decay=weight_decay)


def build_scheduler(
    optimizer: AdamW, total_steps: int, warmup_fraction: float
) -> LambdaLR:
    """Linear warmup, then cosine decay to zero.

    LambdaLR multiplies the initial lr of every parameter group by the same
    factor, so the ratios between layer groups are preserved.
    """
    warmup_steps = max(1, int(total_steps * warmup_fraction))

    def lr_factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_factor)


def train_epoch(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    optimizer: AdamW,
    scheduler: LambdaLR,
    device: torch.device,
) -> tuple[float, float]:
    """Train on the given batches; return mean loss and accuracy on them."""
    model.train()
    freeze_batchnorm_statistics(model)
    # Sums stay on the device: calling .item() at every step would make
    # the CPU wait for the GPU after each batch
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    seen = 0

    for images, labels in batches:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.detach() * len(labels)
        correct += (logits.argmax(dim=1) == labels).sum()
        seen += len(labels)

    return total_loss.item() / seen, correct.item() / seen


@torch.inference_mode()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return logits and labels for the whole loader (on CPU)."""
    model.eval()
    all_logits, all_labels = [], []
    for images, labels in loader:
        all_logits.append(model(images.to(device)).cpu())
        all_labels.append(labels)
    return torch.cat(all_logits), torch.cat(all_labels)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Return loss and accuracy on the loader."""
    logits, labels = predict(model, loader, device)
    accuracy = (logits.argmax(dim=1) == labels).float().mean().item()
    return criterion(logits, labels).item(), accuracy


def fit(
    model: nn.Module,
    layer_groups: list[list[nn.Parameter]],
    train_dataset: IndexedImageDataset,
    make_transform: Callable[[int], Callable],
    val_loader: DataLoader,
    config: TrainConfig,
    steps_per_epoch: int,
    num_workers: int,
    device: torch.device,
    seed: int,
) -> pd.DataFrame:
    """Train the model stage by stage and return the per-epoch history.

    One epoch is `steps_per_epoch` optimizer steps (not one pass over the
    data), so runs with the same budget get the same number of updates
    whatever the size of their training set. At every stage more layer
    groups are unfrozen, a new optimizer with layer-wise learning rates is
    created and the augmentation gets stronger. In the end the weights with
    the best validation accuracy are loaded back into the model.
    """
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    history = []
    best_val_accuracy, best_state = -1.0, None

    for stage_id, stage in enumerate(config.stages):
        num_trainable = get_num_trainable(stage, len(layer_groups))
        set_trainable_groups(layer_groups, num_trainable)
        optimizer = build_optimizer(
            layer_groups,
            num_trainable,
            stage.lr,
            config.layer_decay,
            config.weight_decay,
        )
        stage_steps = stage.epochs * steps_per_epoch
        scheduler = build_scheduler(
            optimizer, stage_steps, config.warmup_fraction
        )
        # The dataset is shared by all stages, only its transform changes
        train_dataset.transform = make_transform(stage.augmentation_level)
        # One loader per stage, so that worker processes start once per
        # stage; epochs take consecutive slices of its batches
        batches = iter(
            make_train_loader(
                train_dataset,
                config.batch_size,
                stage_steps,
                generator,
                num_workers,
            )
        )

        for _ in range(stage.epochs):
            train_loss, train_accuracy = train_epoch(
                model,
                itertools.islice(batches, steps_per_epoch),
                criterion,
                optimizer,
                scheduler,
                device,
            )
            val_loss, val_accuracy = evaluate(
                model, val_loader, criterion, device
            )
            history.append(
                {
                    "epoch": len(history) + 1,
                    "stage": stage_id,
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "val_loss": val_loss,
                    "val_accuracy": val_accuracy,
                }
            )
            # ">=" keeps the later epoch when validation accuracy ties
            if val_accuracy >= best_val_accuracy:
                best_val_accuracy = val_accuracy
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return pd.DataFrame(history)
