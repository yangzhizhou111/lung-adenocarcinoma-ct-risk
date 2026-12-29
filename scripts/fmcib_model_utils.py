"""Canonical FMCIB model-loading and partial-fine-tuning utilities.

These definitions preserve the module structure used by the locked FMCIB
checkpoints while removing the final workflow's dependency on an archived
experiment script.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from torch import nn


FMCIB_ARCHITECTURE_ONLY = "__architecture_only__"


class FMCIBHead(nn.Module):
    def __init__(self, in_dim: int = 4096, dropout: float = 0.30) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 1),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.net(feats).squeeze(1)


def build_fmcib_backbone(weights_path: str | None) -> nn.Module:
    """FMCIB 1.0.0's MONAI trunk and empty head, with the original state keys."""
    from monai.networks.nets import resnet50

    trunk = resnet50(
        pretrained=False,
        n_input_channels=1,
        widen_factor=2,
        conv1_t_stride=2,
        feed_forward=False,
        bias_downsample=True,
    )
    # The frozen inference package already includes the fully fine-tuned trunk.
    if weights_path != FMCIB_ARCHITECTURE_ONLY:
        path = Path(weights_path or "model_weights.torch")
        if not path.is_file():
            raise FileNotFoundError("Provide the original FMCIB model_weights.torch (see THIRD_PARTY_NOTICES.md).")
        state = torch.load(path, weights_only=True, map_location="cpu")
        trunk.load_state_dict(state["trunk_state_dict"], strict=True)
    return nn.Sequential(OrderedDict([("trunk", trunk), ("heads", nn.Identity())]))


def coerce_features(feats: Any) -> torch.Tensor:
    if isinstance(feats, dict):
        for key in ("features", "feats", "embedding", "embeddings", "x"):
            if key in feats:
                feats = feats[key]
                break
        else:
            raise RuntimeError(f"FMCIB backbone returned dict without a feature key: {sorted(feats)}")
    if isinstance(feats, (tuple, list)):
        feats = feats[0]
    if not torch.is_tensor(feats):
        raise RuntimeError(f"FMCIB backbone returned unsupported type: {type(feats)!r}")
    if feats.ndim > 2:
        feats = torch.flatten(torch.nn.functional.adaptive_avg_pool3d(feats, 1), 1)
    if feats.ndim != 2:
        raise RuntimeError(f"FMCIB features must be rank-2 after coercion; got shape={tuple(feats.shape)}")
    return feats


NORM_LAYER_TYPES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
    nn.LayerNorm,
    nn.GroupNorm,
)


def count_total_params(module: nn.Module) -> int:
    return int(sum(param.numel() for param in module.parameters()))


def count_trainable_params(module: nn.Module) -> int:
    return int(sum(param.numel() for param in module.parameters() if param.requires_grad))


def freeze_norm_layers(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, NORM_LAYER_TYPES):
            child.eval()
            for param in child.parameters(recurse=False):
                param.requires_grad = False


def set_norm_layers_eval(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, NORM_LAYER_TYPES):
            child.eval()


def find_resnet_style_stages(backbone: nn.Module) -> list[tuple[str, nn.Module]]:
    found: dict[int, tuple[str, nn.Module]] = {}
    for name, module in backbone.named_modules():
        match = re.search(r"(^|\.)layer([1-4])$", name)
        if match and any(True for _ in module.parameters(recurse=True)):
            found[int(match.group(2))] = (name, module)
    return [found[index] for index in sorted(found)]


def find_last_parameterized_children(backbone: nn.Module, n_stages: int) -> list[tuple[str, nn.Module]]:
    prefix = ""
    container = backbone
    while True:
        children = [
            (f"{prefix}{name}", child)
            for name, child in container.named_children()
            if any(True for _ in child.parameters(recurse=True))
        ]
        if len(children) == 1:
            child_name, child = children[0]
            grandchildren = [
                (f"{child_name}.{name}", grandchild)
                for name, grandchild in child.named_children()
                if any(True for _ in grandchild.parameters(recurse=True))
            ]
            if grandchildren:
                prefix = f"{child_name}."
                container = child
                continue
        return children[-max(1, int(n_stages)) :]


def unfreeze_last_backbone_stages(backbone: nn.Module, n_stages: int = 2) -> list[str]:
    for param in backbone.parameters():
        param.requires_grad = False

    stages = find_resnet_style_stages(backbone)
    if not stages:
        stages = find_last_parameterized_children(backbone, n_stages=n_stages)
    if not stages:
        raise RuntimeError("Could not identify FMCIB backbone stages to unfreeze.")

    selected = stages[-max(1, int(n_stages)) :]
    names: list[str] = []
    for name, module in selected:
        for param in module.parameters():
            param.requires_grad = True
        names.append(name)
    return names


class FMCIBStage1Classifier(nn.Module):
    def __init__(
        self,
        weights_path: str | None,
        in_dim: int,
        dropout: float,
        fine_tune_mode: str,
        unfreeze_last_n: int = 2,
        freeze_norm: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = build_fmcib_backbone(weights_path)
        self.head = FMCIBHead(in_dim=in_dim, dropout=dropout)
        self.fine_tune_mode = fine_tune_mode
        self.freeze_norm = bool(freeze_norm)
        self.unfrozen_backbone_modules: list[str] = []
        if fine_tune_mode == "frozen":
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()
        elif fine_tune_mode in {"lastn", "last2"}:
            self.unfrozen_backbone_modules = unfreeze_last_backbone_stages(
                self.backbone,
                n_stages=int(unfreeze_last_n),
            )
            if self.freeze_norm:
                freeze_norm_layers(self.backbone)

    def train(self, mode: bool = True) -> "FMCIBStage1Classifier":
        super().train(mode)
        if self.fine_tune_mode == "frozen":
            self.backbone.eval()
        elif self.freeze_norm:
            set_norm_layers_eval(self.backbone)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fine_tune_mode == "frozen":
            with torch.no_grad():
                feats = coerce_features(self.backbone(x))
        else:
            feats = coerce_features(self.backbone(x))
        return self.head(feats)
