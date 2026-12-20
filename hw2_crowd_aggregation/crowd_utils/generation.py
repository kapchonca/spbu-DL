"""Generator of synthetic binary relevance labels made by assessors.

Label model (logit of the probability that worker w answers "relevant"
on task i with true label y_i):

    logit P(label = 1) = bias_w + clarity_i * skill_w * (2 * y_i - 1)

* skill_w > 0 makes the worker answer correctly more often;
* bias_w > 0 pushes the worker towards "relevant" regardless of the truth;
* clarity_i in [-1, 1] scales the skill on a given task: 1 is an easy task,
  0 is a coin flip, negative values describe misleading tasks where most
  workers make the same mistake.

Spammers have zero skill: they answer at random or almost always the same.
Workers are drawn into tasks with probability proportional to their
activity, which has a log-normal distribution and is correlated with skill.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def _default_overlap_probs() -> dict[int, float]:
    # Share of tasks with 1..5 labels, copied from the relevance-2 dataset.
    return {1: 0.014, 2: 0.017, 3: 0.016, 4: 0.073, 5: 0.880}


@dataclass(frozen=True)
class GeneratorConfig:
    """Parameters of the synthetic crowd.

    Defaults are fitted to the relevance-2 dataset (Toloka, 2016).
    """

    n_tasks: int = 20_000
    n_workers: int = 1_450
    positive_share: float = 0.405
    overlap_probs: dict[int, float] = field(
        default_factory=_default_overlap_probs
    )
    activity_sigma: float = 1.0
    skill_activity_corr: float = 0.7
    skill_mean: float = 2.2
    skill_std: float = 1.2
    bias_mean: float = 0.55
    bias_std: float = 1.0
    spammer_share: float = 0.04
    spammer_bias: float = 3.0
    clarity_beta_a: float = 1.2
    clarity_beta_b: float = 3.6


@dataclass
class CrowdDataset:
    """Generated labels together with the hidden ground truth."""

    answers: pd.DataFrame
    truth: pd.Series
    workers: pd.DataFrame


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _sample_workers(
    config: GeneratorConfig, rng: np.random.Generator
) -> pd.DataFrame:
    n_workers = config.n_workers
    is_spammer = rng.random(n_workers) < config.spammer_share

    skill = rng.normal(config.skill_mean, config.skill_std, n_workers)
    bias = rng.normal(config.bias_mean, config.bias_std, n_workers)
    # Spammers: half click at random (bias 0), half almost always answer
    # the same class (large bias of a random sign).
    is_constant = is_spammer & (rng.random(n_workers) < 0.5)
    constant_sign = rng.choice([-1.0, 1.0], n_workers)
    skill[is_spammer] = 0.0
    bias[is_spammer] = 0.0
    bias[is_constant] = config.spammer_bias * constant_sign[is_constant]

    # Activity is log-normal. For honest workers it is correlated with
    # skill: experienced workers are better on average. Spammers get the
    # same log-normal activity without this correlation.
    honest = ~is_spammer
    skill_z = np.zeros(n_workers)
    skill_z[honest] = (skill[honest] - skill[honest].mean()) / skill[
        honest
    ].std()
    noise = rng.normal(size=n_workers)
    corr = config.skill_activity_corr
    standard_activity = np.where(
        honest, corr * skill_z + np.sqrt(1.0 - corr ** 2) * noise, noise
    )
    log_activity = config.activity_sigma * standard_activity

    return pd.DataFrame(
        {
            "worker": [f"w{i:05d}" for i in range(n_workers)],
            "skill": skill,
            "bias": bias,
            "is_spammer": is_spammer,
            "activity": np.exp(log_activity),
        }
    )


def _assign_workers(
    overlaps: np.ndarray, activity: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Pick distinct workers for every task, more active ones more often."""
    probs = activity / activity.sum()
    task_idx = np.repeat(np.arange(len(overlaps)), overlaps)
    worker_idx = np.concatenate(
        [
            rng.choice(len(activity), size=k, replace=False, p=probs)
            for k in overlaps
        ]
    )
    return task_idx, worker_idx


def generate_crowd_dataset(
    config: GeneratorConfig, seed: int
) -> CrowdDataset:
    """Generate labels of a synthetic crowd for binary relevance tasks."""
    rng = np.random.default_rng(seed)
    workers = _sample_workers(config, rng)

    truth = (rng.random(config.n_tasks) < config.positive_share).astype(int)
    clarity = 1.0 - 2.0 * rng.beta(
        config.clarity_beta_a, config.clarity_beta_b, config.n_tasks
    )
    overlap_values = np.array(list(config.overlap_probs.keys()))
    overlap_probs = np.array(list(config.overlap_probs.values()))
    overlaps = rng.choice(
        overlap_values,
        size=config.n_tasks,
        p=overlap_probs / overlap_probs.sum(),
    )
    task_idx, worker_idx = _assign_workers(
        overlaps, workers["activity"].to_numpy(), rng
    )

    sign = 2 * truth[task_idx] - 1
    logit = (
        workers["bias"].to_numpy()[worker_idx]
        + clarity[task_idx] * workers["skill"].to_numpy()[worker_idx] * sign
    )
    labels = (rng.random(len(logit)) < _sigmoid(logit)).astype(int)

    task_names = np.array([f"t{i:06d}" for i in range(config.n_tasks)])
    answers = pd.DataFrame(
        {
            "task": task_names[task_idx],
            "worker": workers["worker"].to_numpy()[worker_idx],
            "label": labels,
        }
    )
    truth_series = pd.Series(
        truth, index=pd.Index(task_names, name="task"), name="true_label"
    )
    return CrowdDataset(answers=answers, truth=truth_series, workers=workers)
