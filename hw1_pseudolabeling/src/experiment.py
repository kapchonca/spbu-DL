"""Full experiment runs: supervised training and pseudo-labeling rounds."""

import random
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from timm.data import resolve_model_data_config
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from src.augmentations import build_transform
from src.data import (
    ImageCollection,
    IndexedImageDataset,
    SemiSupervisedSplit,
    make_eval_loader,
)
from src.models import ModelSpec, create_model, get_layer_groups
from src.pseudo_labeling import (
    PseudoLabelConfig,
    describe_pseudo_labels,
    make_sample_weights,
    select_pseudo_labels,
)
from src.training import TrainConfig, fit, predict


@dataclass
class DataContext:
    """Data shared by all runs.

    num_workers: worker processes that prepare batches for training and
        evaluation (0 means the main process does it).
    """

    collection: ImageCollection
    split: SemiSupervisedSplit
    image_size: int
    eval_batch_size: int
    num_workers: int


@dataclass
class RunResult:
    """History and test predictions of one training run."""

    model: str
    run: str
    steps: int
    seed: int
    history: pd.DataFrame
    test_labels: np.ndarray
    test_predictions: np.ndarray
    test_accuracy: float
    test_macro_f1: float

    @property
    def title(self) -> str:
        return (
            f"{self.model}, {self.run}, {self.steps} steps, seed {self.seed}"
        )


def seed_everything(seed: int) -> None:
    """Fix all random generators so that a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_transform_builder(
    model: nn.Module, image_size: int
) -> Callable[[int], v2.Compose]:
    """Return a function: augmentation level -> transform for this model.

    Normalization statistics are taken from the model's pretrained config
    (ImageNet mean/std for MobileNetV4, 0.5/0.5 for ViT).
    """
    data_config = resolve_model_data_config(model)
    return partial(
        build_transform,
        image_size=image_size,
        mean=data_config["mean"],
        std=data_config["std"],
    )


def make_subset_loader(
    model: nn.Module, data: DataContext, indices: np.ndarray
) -> DataLoader:
    """Evaluation loader (no augmentation) for a subset of images."""
    make_transform = get_transform_builder(model, data.image_size)
    dataset = IndexedImageDataset(
        data.collection.images,
        indices,
        data.collection.labels[indices],
        make_transform(0),
    )
    return make_eval_loader(dataset, data.eval_batch_size, data.num_workers)


def train_and_evaluate(
    spec: ModelSpec,
    run: str,
    data: DataContext,
    train_indices: np.ndarray,
    train_labels: np.ndarray,
    config: TrainConfig,
    steps_per_epoch: int,
    device: torch.device,
    seed: int,
    sample_weights: np.ndarray | None = None,
) -> tuple[nn.Module, RunResult]:
    """Train a fresh pretrained model and evaluate it on the test set."""
    seed_everything(seed)
    model = create_model(spec, len(data.collection.class_names)).to(device)
    make_transform = get_transform_builder(model, data.image_size)
    train_dataset = IndexedImageDataset(
        data.collection.images,
        train_indices,
        train_labels,
        make_transform(0),
        sample_weights,
    )
    history = fit(
        model,
        get_layer_groups(model),
        train_dataset,
        make_transform,
        make_subset_loader(model, data, data.split.val),
        config,
        steps_per_epoch,
        data.num_workers,
        device,
        seed,
    )

    test_loader = make_subset_loader(model, data, data.split.test)
    logits, labels = predict(model, test_loader, device)
    predictions = logits.argmax(dim=1).numpy()
    result = RunResult(
        model=spec.display_name,
        run=run,
        steps=len(history) * steps_per_epoch,
        seed=seed,
        history=history,
        test_labels=labels.numpy(),
        test_predictions=predictions,
        test_accuracy=accuracy_score(labels, predictions),
        test_macro_f1=f1_score(labels, predictions, average="macro"),
    )
    return model, result


def run_pseudo_labeling(
    spec: ModelSpec,
    teacher: nn.Module,
    data: DataContext,
    train_config: TrainConfig,
    steps_per_epoch: int,
    pseudo_label_config: PseudoLabelConfig,
    device: torch.device,
    seed: int,
) -> tuple[list[RunResult], pd.DataFrame]:
    """Run several rounds of pseudo-labeling (self-training).

    In every round the current teacher labels the unlabeled pool, the most
    confident pseudo-labels are added to the labeled set and a new student
    is trained from the ImageNet weights on this bigger set (a fixed share
    of every batch is taken from the labeled images). The student becomes
    the teacher of the next round; the per-class limit grows from round to
    round, so later rounds take less confident images too.
    Returns the students' results and per-class pseudo-label statistics.
    """
    labeled = data.split.labeled
    results, statistics = [], []
    limits = pseudo_label_config.per_class_limits

    for round_id, per_class_limit in enumerate(limits, start=1):
        # Hidden labels of the unlabeled pool are returned by the loader,
        # but they are used only to measure pseudo-label accuracy
        unlabeled_loader = make_subset_loader(
            teacher, data, data.split.unlabeled
        )
        logits, hidden_labels = predict(teacher, unlabeled_loader, device)
        pseudo_labels = select_pseudo_labels(
            logits.softmax(dim=1),
            data.split.unlabeled,
            hidden_labels.numpy(),
            per_class_limit,
            pseudo_label_config.threshold,
        )
        round_statistics = describe_pseudo_labels(
            pseudo_labels, data.collection.class_names
        )
        statistics.append(round_statistics.assign(round=round_id))

        teacher, result = train_and_evaluate(
            spec,
            f"student, round {round_id}",
            data,
            np.concatenate([labeled, pseudo_labels.indices]),
            np.concatenate(
                [data.collection.labels[labeled], pseudo_labels.labels]
            ),
            train_config,
            steps_per_epoch,
            device,
            seed,
            make_sample_weights(
                len(labeled),
                len(pseudo_labels.indices),
                pseudo_label_config.labeled_share,
            ),
        )
        results.append(result)

    return results, pd.concat(statistics)


def run_model_experiments(
    spec: ModelSpec,
    data: DataContext,
    baseline_config: TrainConfig,
    gradual_config: TrainConfig,
    pseudo_label_config: PseudoLabelConfig,
    steps_per_epoch_options: list[int],
    seeds: list[int],
    device: torch.device,
) -> tuple[list[RunResult], pd.DataFrame]:
    """Train baseline, teacher and students of one model.

    Everything is repeated for every training budget (steps per epoch) and
    every seed. Prints one line per budget and seed. Returns results of all
    runs and per-class pseudo-label statistics of every round.
    """
    labeled = data.split.labeled
    labeled_targets = data.collection.labels[labeled]
    results, statistics = [], []

    for steps_per_epoch in steps_per_epoch_options:
        for seed in seeds:
            _, baseline = train_and_evaluate(
                spec,
                "baseline",
                data,
                labeled,
                labeled_targets,
                baseline_config,
                steps_per_epoch,
                device,
                seed,
            )
            teacher_model, teacher = train_and_evaluate(
                spec,
                "teacher",
                data,
                labeled,
                labeled_targets,
                gradual_config,
                steps_per_epoch,
                device,
                seed,
            )
            students, pseudo_label_stats = run_pseudo_labeling(
                spec,
                teacher_model,
                data,
                gradual_config,
                steps_per_epoch,
                pseudo_label_config,
                device,
                seed,
            )
            runs = [baseline, teacher, *students]
            results += runs
            statistics.append(
                pseudo_label_stats.assign(steps=teacher.steps, seed=seed)
            )
            print(
                f"{teacher.steps} steps, seed {seed}: "
                + ", ".join(f"{r.run} {r.test_accuracy:.4f}" for r in runs)
            )

    return results, pd.concat(statistics)


def results_to_frame(results: list[RunResult]) -> pd.DataFrame:
    """One row per run: model, budget, run, seed and test metrics."""
    return pd.DataFrame(
        [
            {
                "model": result.model,
                "steps": result.steps,
                "run": result.run,
                "seed": result.seed,
                "test accuracy": result.test_accuracy,
                "test macro F1": result.test_macro_f1,
            }
            for result in results
        ]
    )


def summarize_runs(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of test metrics over seeds."""
    metrics = ["test accuracy", "test macro F1"]
    groups = frame.groupby(["model", "steps", "run"], sort=False)
    return groups[metrics].agg(["mean", "std"])


def compare_runs(
    frame: pd.DataFrame, comparisons: list[tuple[str, str]]
) -> pd.DataFrame:
    """Paired differences of test accuracy, run A minus run B, over seeds.

    Runs with the same model, budget and seed are compared, so the
    difference does not depend on how lucky a particular seed was.
    """
    accuracy = frame.pivot_table(
        index=["model", "steps", "seed"],
        columns="run",
        values="test accuracy",
    )
    rows = []
    for (model, steps), table in accuracy.groupby(level=["model", "steps"]):
        for run_a, run_b in comparisons:
            differences = 100 * (table[run_a] - table[run_b])
            rows.append(
                {
                    "model": model,
                    "steps": steps,
                    "comparison": f"{run_a} vs {run_b}",
                    "mean difference, p.p.": differences.mean(),
                    "std, p.p.": differences.std(),
                    "seeds where A is better": (
                        f"{(differences > 0).sum()} of {len(differences)}"
                    ),
                }
            )
    return pd.DataFrame(rows).set_index(["model", "steps", "comparison"])
