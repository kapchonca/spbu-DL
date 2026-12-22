"""Model creation and layer groups for gradual unfreezing."""

import logging
from dataclasses import dataclass, field
from typing import Any

import timm
from timm.models import group_parameters
from torch import nn


@dataclass
class ModelSpec:
    """Which pretrained timm model to use and how to build it."""

    display_name: str
    timm_name: str
    create_kwargs: dict[str, Any] = field(default_factory=dict)


def hide_hub_token_notice() -> None:
    """Hide the Hugging Face Hub notice about downloads without a token.

    On some networks the Hub server asks the client to print "You are
    sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN
    to enable higher rate limits and faster downloads." The pretrained
    weights are public, so no token is needed. Only this message is
    hidden; all other messages of huggingface_hub are kept.
    """
    logging.getLogger("huggingface_hub.utils._http").addFilter(
        lambda record: "unauthenticated requests" not in record.getMessage()
    )


def create_model(spec: ModelSpec, num_classes: int) -> nn.Module:
    """Create an ImageNet-pretrained model with a zero-initialized classifier.

    timm initializes the new MobileNetV4 classifier with large random
    weights (std ~0.18): the first loss is ~9 instead of ln(10) ~ 2.3, and
    the head-only stage does not converge in time. With zero weights all
    classes start equally likely; gradients of the head are still non-zero
    because its input features are non-zero.
    """
    model = timm.create_model(
        spec.timm_name,
        pretrained=True,
        num_classes=num_classes,
        **spec.create_kwargs,
    )
    classifier = model.get_classifier()
    nn.init.zeros_(classifier.weight)
    nn.init.zeros_(classifier.bias)
    return model


def get_layer_groups(model: nn.Module) -> list[list[nn.Parameter]]:
    """Split model parameters into groups ordered from the head to the stem.

    Group 0 is the new classifier. The backbone is split with timm's coarse
    group matcher: stem, stages (CNN) or transformer blocks (ViT), and the
    last pre-classifier layers. The groups are reversed so that a bigger
    index means a layer that is farther from the output.
    """
    named_parameters = dict(model.named_parameters())
    classifier = list(model.get_classifier().parameters())
    classifier_ids = {id(parameter) for parameter in classifier}

    backbone_groups = []
    grouped_names = group_parameters(model, model.group_matcher(coarse=True))
    for names in grouped_names.values():
        group = [
            named_parameters[name]
            for name in names
            if id(named_parameters[name]) not in classifier_ids
        ]
        if group:
            backbone_groups.append(group)

    return [classifier] + backbone_groups[::-1]


def set_trainable_groups(
    layer_groups: list[list[nn.Parameter]], num_trainable: int
) -> None:
    """Unfreeze the first `num_trainable` groups, freeze all the others."""
    for depth, group in enumerate(layer_groups):
        for parameter in group:
            parameter.requires_grad = depth < num_trainable


def freeze_batchnorm_statistics(model: nn.Module) -> None:
    """Switch BatchNorm layers with frozen weights to eval mode.

    In train mode BatchNorm updates its running mean and variance even if
    its weights are frozen. This would silently change the "frozen" part
    of the network, so such layers keep their pretrained statistics.
    Must be called after every `model.train()`.
    """
    for module in model.modules():
        is_frozen = not any(p.requires_grad for p in module.parameters())
        if isinstance(module, nn.BatchNorm2d) and is_frozen:
            module.eval()


def count_parameters(
    layer_groups: list[list[nn.Parameter]], num_groups: int
) -> int:
    """Count parameters in the first `num_groups` layer groups."""
    return sum(
        parameter.numel()
        for group in layer_groups[:num_groups]
        for parameter in group
    )
