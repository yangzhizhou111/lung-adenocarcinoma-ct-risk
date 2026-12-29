#!/usr/bin/env python3
"""Benchmark the published EMV-3D-CNN Task-2 architecture on our Stage-I cohort.

This is intentionally separate from the locked manuscript models.  It uses the
authors' released Task-2 selected view settings:

  Inception: 60/40/20 voxels, input grid 40
  VGG:       80/60/40 voxels, input grid 60
  ResNet:    60/40/20 voxels, input grid 40

Their voxels were 0.625 mm.  Our raw-HU patches are 0.78125 mm isotropic, so
the physical crop sizes are preserved by multiplying by 0.8 before center crop.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from gross_size_fusion_utils import (
    SIZE_CM_COLUMN,
    SIZE_Z_COLUMN,
    SizeFusionHead,
    attach_gross_total_tumor_size,
    resolve_tumor_size_audit,
    standardize_gross_size,
    uses_gross_size_fusion,
)
from train_stage1_resnet18_recent import (
    DEFAULT_FOLDS,
    DEFAULT_RAW_PATCHES,
    DEFAULT_SCANS,
    DEFAULT_SPACING,
    auc,
    average_precision,
    blur_axis,
    metrics,
    read_recent_views,
    resample,
    resolve_device,
    rotate_in_plane,
    safe_part,
    sample_shift,
    shift_patch,
)


PAPER_VOXEL_MM = 0.625
OUR_PATCH_MM = 0.78125
EMV_WINDOW_HU = (-1400.0, 400.0)

TASK2_SETTINGS = {
    "inception": {"paper_views": [60, 40, 20], "input_size": 40, "paper_batch_size": 30},
    "vgg": {"paper_views": [80, 60, 40], "input_size": 60, "paper_batch_size": 15},
    "resnet": {"paper_views": [60, 40, 20], "input_size": 40, "paper_batch_size": 15},
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True)
    ap.add_argument("--scan-manifest", default="")
    ap.add_argument("--folds-csv", default="")
    ap.add_argument("--patch-root", default="")
    ap.add_argument("--native-spacing-csv", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--task", choices=["stage1", "stage2", "direct_high_risk"], default="stage1")
    ap.add_argument("--recent-days", type=int, default=180)
    ap.add_argument("--backbone", choices=sorted(TASK2_SETTINGS), required=True)
    ap.add_argument(
        "--custom-view-crop-voxels",
        type=int,
        nargs="+",
        default=[],
        help=(
            "Optional center-crop sizes in our 0.78125 mm patch voxels. "
            "Overrides paper Task-2 crop sizes while retaining the selected backbone architecture."
        ),
    )
    ap.add_argument(
        "--input-size-override",
        type=int,
        default=0,
        help="Optional per-view resampled input grid size. Default uses the paper Task-2 setting.",
    )
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--size-fusion-mode", choices=["none", "concat", "film"], default="none")
    ap.add_argument("--size-fusion-hidden-dim", type=int, default=32)
    ap.add_argument("--tumor-size-audit", default="")
    ap.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    ap.add_argument("--loss-mode", choices=["weighted", "unweighted"], default="unweighted")
    ap.add_argument("--selection-metric", choices=["auc", "nll"], default="auc")
    ap.add_argument("--auc-selection-tolerance", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--min-epochs", type=int, default=10)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260625)
    ap.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    ap.add_argument("--amp", type=int, choices=[0, 1], default=1)
    ap.add_argument("--spatial-shift-vox", type=int, default=4)
    ap.add_argument("--spatial-shift-prob", type=float, default=1.0)
    ap.add_argument("--native-resolution-prob", type=float, default=0.45)
    ap.add_argument("--native-xy-max-mm", type=float, default=1.0)
    ap.add_argument("--native-z-max-mm", type=float, default=1.25)
    ap.add_argument("--patch-spacing-mm", type=float, default=OUR_PATCH_MM)
    ap.add_argument("--patch-vox", type=int, default=64)
    ap.add_argument("--rotation-prob", type=float, default=0.50)
    ap.add_argument("--rotation-max-degrees", type=float, default=7.5)
    ap.add_argument("--spatial-filter-prob", type=float, default=0.40)
    ap.add_argument("--noise-prob", type=float, default=0.65)
    ap.add_argument("--evaluate-external", type=int, choices=[0, 1], default=1)
    return ap.parse_args()


def probability_column(args: argparse.Namespace) -> str:
    task = str(args.task)
    if task == "stage2":
        return "prob_high_risk_conditional"
    if task == "direct_high_risk":
        return "prob_high_risk_end_to_end"
    return "prob_invasive"


def prepare_task_views(recent: pd.DataFrame, audit: dict[str, Any], args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    if str(args.task) == "stage1":
        audit.update(
            {
                "task": "stage1_mia_ais_vs_invasive",
                "target": "stage1_target; 0=MIA_AIS, 1=invasive",
                "training_filter": "recent preoperative scan within recent_days",
            }
        )
        return recent, audit

    if str(args.task) == "direct_high_risk":
        required = ["risk_group"]
        missing = [column for column in required if column not in recent.columns]
        if missing:
            raise SystemExit(f"Recent-scan table missing direct high-risk columns: {missing}")
        known_groups = {"MIA_AIS", "low_risk_invasive", "high_risk_invasive"}
        out = recent.rename(columns={"target": "stage1_target", "label": "stage1_label"}).copy()
        out = out.loc[out["risk_group"].astype(str).isin(known_groups)].copy()
        out["target"] = (out["risk_group"].astype(str) == "high_risk_invasive").astype(int)
        out["label"] = out["risk_group"].astype(str)
        if set(out["target"].unique()) != {0, 1}:
            raise SystemExit(
                f"Direct high-risk cohort must contain targets 0 and 1, found {sorted(out['target'].unique())}."
            )
        audit.update(
            {
                "task": "direct_end_to_end_high_risk",
                "training_filter": "risk_group in {MIA_AIS, low_risk_invasive, high_risk_invasive}",
                "target": "0=MIA_AIS or low_risk_invasive, 1=high_risk_invasive",
                "classifiable_patients": int(len(out)),
                "classifiable_by_split": out["split"].value_counts().sort_index().astype(int).to_dict(),
                "classifiable_by_split_label": out.groupby(["split", "risk_group"]).size().rename("n").reset_index().to_dict(orient="records"),
                "classifiable_internal_by_fold": (
                    out.loc[out["split"] == "training_internal", "fold"].value_counts().sort_index().astype(int).to_dict()
                ),
            }
        )
        return out, audit

    required = ["stage2_loss_mask", "stage2_target", "stage2_label", "risk_group"]
    missing = [column for column in required if column not in recent.columns]
    if missing:
        raise SystemExit(f"Recent-scan table missing Stage-II columns: {missing}")

    out = recent.rename(columns={"target": "stage1_target", "label": "stage1_label"}).copy()
    out["stage2_loss_mask"] = out["stage2_loss_mask"].astype(str)
    out = out.loc[out["stage2_loss_mask"] == "1"].copy()
    out["target"] = pd.to_numeric(out["stage2_target"], errors="raise").astype(int)
    out["label"] = out["stage2_label"].astype(str)
    if set(out["target"].unique()) != {0, 1}:
        raise SystemExit(f"Stage-II training cohort must contain targets 0 and 1, found {sorted(out['target'].unique())}.")

    audit.update(
        {
            "task": "conditional_stage2_high_vs_low_invasive",
            "training_filter": "stage2_loss_mask == 1",
            "target": "stage2_target; 0=low_risk_invasive, 1=high_risk_invasive",
            "conditional_patients": int(len(out)),
            "conditional_by_split": out["split"].value_counts().sort_index().astype(int).to_dict(),
            "conditional_by_split_label": out.groupby(["split", "stage2_label"]).size().rename("n").reset_index().to_dict(orient="records"),
            "conditional_internal_by_fold": (
                out.loc[out["split"] == "training_internal", "fold"].value_counts().sort_index().astype(int).to_dict()
            ),
        }
    )
    return out, audit


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def window_hu(hu: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.clip((hu - low) / (high - low), 0.0, 1.0).astype(np.float32)


def convert_paper_view_to_patch_vox(paper_vox: int, patch_spacing_mm: float) -> int:
    physical_mm = float(paper_vox) * PAPER_VOXEL_MM
    crop_vox = int(round(physical_mm / float(patch_spacing_mm)))
    if crop_vox % 2:
        crop_vox += 1
    return crop_vox


def center_crop(image: np.ndarray, crop_vox: int) -> np.ndarray:
    full_vox = int(image.shape[-1])
    if image.shape != (1, full_vox, full_vox, full_vox):
        raise RuntimeError(f"Expected cubic 1-channel patch, got {image.shape}.")
    if crop_vox <= 0 or crop_vox > full_vox:
        raise RuntimeError(f"Invalid crop size {crop_vox} for patch shape {image.shape}.")
    start = (full_vox - crop_vox) // 2
    return image[:, start : start + crop_vox, start : start + crop_vox, start : start + crop_vox]


def augment_raw_hu(x: np.ndarray, row: pd.Series, args: argparse.Namespace) -> np.ndarray:
    x = rotate_in_plane(x, float(args.rotation_max_degrees), float(args.rotation_prob))
    x = shift_patch(x, sample_shift(int(args.spatial_shift_vox), float(args.spatial_shift_prob)))
    if np.random.rand() < float(args.native_resolution_prob):
        stored = float(args.patch_spacing_mm)
        xy_lower = max(stored, float(row["sx_mm"]), float(row["sy_mm"]))
        z_lower = max(stored, float(row["sz_mm"]))
        xy_target = np.random.uniform(xy_lower, max(xy_lower, float(args.native_xy_max_mm)))
        z_target = np.random.uniform(z_lower, max(z_lower, float(args.native_z_max_mm)))
        shape = x.shape[1:]
        degraded = (
            max(8, min(shape[0], round(shape[0] * stored / xy_target))),
            max(8, min(shape[1], round(shape[1] * stored / xy_target))),
            max(8, min(shape[2], round(shape[2] * stored / z_target))),
        )
        if degraded != shape:
            x = resample(resample(x, degraded), shape)
    if np.random.rand() < float(args.spatial_filter_prob):
        blurred = x
        for axis in (1, 2, 3):
            blurred = blur_axis(blurred, axis)
        x = x + np.random.uniform(0.12, 0.30) * (x - blurred) if np.random.rand() < 0.5 else blurred
    if np.random.rand() < float(args.noise_prob):
        x = x + np.random.normal(0, np.random.uniform(18.0, 77.0), x.shape).astype(np.float32)
    return x.astype(np.float32, copy=False)


def emv_input_from_patch(image: np.ndarray, backbone: str, args: argparse.Namespace) -> np.ndarray:
    input_size = model_input_size(args)
    channels = []
    for crop_vox in view_crop_voxels(args):
        view = center_crop(image, crop_vox)
        view = resample(view, (input_size, input_size, input_size))
        channels.append(window_hu(view[0], *EMV_WINDOW_HU))
    return np.stack(channels, axis=0).astype(np.float32, copy=False)


class EMVDataset(Dataset):
    def __init__(self, df: pd.DataFrame, args: argparse.Namespace, train: bool) -> None:
        self.df = df.reset_index(drop=True)
        self.args = args
        self.train = train

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        image = np.load(row["patch_path"]).astype(np.float32)
        expected = (1, int(self.args.patch_vox), int(self.args.patch_vox), int(self.args.patch_vox))
        if image.shape != expected:
            raise RuntimeError(f"Expected patch shape {expected}, got {image.shape}: {row['patch_path']}")
        if not np.isfinite(image).all():
            raise RuntimeError(f"Patch contains non-finite values: {row['patch_path']}")
        if self.train:
            image = augment_raw_hu(image, row, self.args)
        image = emv_input_from_patch(image, str(self.args.backbone), self.args)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)),
            "target": torch.tensor(float(int(row["target"])), dtype=torch.float32),
            **(
                {"gross_total_size_z": torch.tensor(float(row[SIZE_Z_COLUMN]), dtype=torch.float32)}
                if uses_gross_size_fusion(self.args)
                else {}
            ),
            "meta": {key: row[key] for key in ["mrn", "patient_id", "split", "accession", "scan_date", "timepoint", "tau_days", "target", "label"]},
        }


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "target": torch.stack([item["target"] for item in batch]),
        **(
            {"gross_total_size_z": torch.stack([item["gross_total_size_z"] for item in batch])}
            if "gross_total_size_z" in batch[0]
            else {}
        ),
        "meta": [item["meta"] for item in batch],
    }


def make_loader(df: pd.DataFrame, args: argparse.Namespace, train: bool) -> DataLoader:
    return DataLoader(
        EMVDataset(df, args, train),
        batch_size=int(args.batch_size),
        shuffle=train,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(args.num_workers) > 0,
        collate_fn=collate,
    )


def same_pool(stride: int = 2) -> nn.MaxPool3d:
    return nn.MaxPool3d(kernel_size=3, stride=stride, padding=1, ceil_mode=True)


class InceptionModule3D(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.branch1 = nn.Sequential(nn.Conv3d(in_channels, 64, 1), nn.BatchNorm3d(64), nn.ReLU(inplace=True))
        self.branch3 = nn.Sequential(
            nn.Conv3d(in_channels, 96, 1),
            nn.BatchNorm3d(96),
            nn.ReLU(inplace=True),
            nn.Conv3d(96, 128, 3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
        )
        self.branch5 = nn.Sequential(
            nn.Conv3d(in_channels, 16, 1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 32, 5, padding=2),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )
        self.branch_pool = nn.Sequential(same_pool(1), nn.Conv3d(in_channels, 32, 1), nn.BatchNorm3d(32), nn.ReLU(inplace=True))
        self.out_channels = 64 + 128 + 32 + 32

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.branch1(x), self.branch3(x), self.branch5(x), self.branch_pool(x)], dim=1)


class EMVInception3D(nn.Module):
    def __init__(self, dropout: float, size_fusion_mode: str = "none", size_fusion_hidden_dim: int = 32) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(3, 64, 7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.BatchNorm3d(64),
            same_pool(2),
            nn.Conv3d(64, 192, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm3d(192),
            same_pool(2),
        )
        modules = []
        channels = 192
        for _ in range(9):
            block = InceptionModule3D(channels)
            modules.append(block)
            modules.append(same_pool(2))
            channels = block.out_channels
        self.features = nn.Sequential(*modules)
        self.feature_dim = 2048
        self.head = SizeFusionHead(
            self.feature_dim,
            dropout=float(dropout),
            mode=str(size_fusion_mode),
            hidden_dim=int(size_fusion_hidden_dim),
            layer_norm=False,
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(self.stem(x))
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor, gross_total_size_z: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.extract_features(x), gross_total_size_z)


class EMVVGG3D(nn.Module):
    def __init__(self, dropout: float, size_fusion_mode: str = "none", size_fusion_hidden_dim: int = 32) -> None:
        super().__init__()
        channels = [64, 128, 256, 512, 512]
        convs = [2, 2, 3, 3, 3]
        in_channels = 3
        blocks = [nn.BatchNorm3d(3)]
        for out_channels, n_convs in zip(channels, convs):
            for _ in range(n_convs):
                blocks.extend(
                    [
                        nn.Conv3d(in_channels, out_channels, 3, padding=1),
                        nn.BatchNorm3d(out_channels),
                        nn.ReLU(inplace=True),
                    ]
                )
                in_channels = out_channels
            blocks.append(same_pool(2))
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.feature_dim = int(channels[-1])
        self.head = SizeFusionHead(
            self.feature_dim,
            dropout=float(dropout),
            mode=str(size_fusion_mode),
            hidden_dim=int(size_fusion_hidden_dim),
            layer_norm=False,
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return torch.flatten(self.pool(x), 1)

    def forward(self, x: torch.Tensor, gross_total_size_z: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.extract_features(x), gross_total_size_z)


class EMVResidualBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm3d(in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, stride=stride, padding=1)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.shortcut = nn.Conv3d(in_channels, out_channels, 1, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = F.relu(self.bn1(x), inplace=True)
        out = self.conv1(out)
        out = F.relu(self.bn2(out), inplace=True)
        out = self.conv2(out)
        return F.relu(out + residual, inplace=True)


class EMVResNet3D(nn.Module):
    def __init__(self, dropout: float, size_fusion_mode: str = "none", size_fusion_hidden_dim: int = 32) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.BatchNorm3d(3),
            nn.Conv3d(3, 64, 7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            same_pool(2),
        )
        blocks = []
        in_channels = 64
        for i, out_channels in enumerate([64, 64, 128, 128, 256, 256, 512, 512]):
            stride = 2 if i in {2, 4, 6} else 1
            blocks.append(EMVResidualBlock3D(in_channels, out_channels, stride))
            in_channels = out_channels
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.feature_dim = 512
        self.head = SizeFusionHead(
            self.feature_dim,
            dropout=float(dropout),
            mode=str(size_fusion_mode),
            hidden_dim=int(size_fusion_hidden_dim),
            layer_norm=False,
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self.stem(x))
        return torch.flatten(self.pool(x), 1)

    def forward(self, x: torch.Tensor, gross_total_size_z: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.extract_features(x), gross_total_size_z)


def make_model(args: argparse.Namespace) -> nn.Module:
    if args.backbone == "inception":
        return EMVInception3D(float(args.dropout), str(args.size_fusion_mode), int(args.size_fusion_hidden_dim))
    if args.backbone == "vgg":
        return EMVVGG3D(float(args.dropout), str(args.size_fusion_mode), int(args.size_fusion_hidden_dim))
    if args.backbone == "resnet":
        return EMVResNet3D(float(args.dropout), str(args.size_fusion_mode), int(args.size_fusion_hidden_dim))
    raise ValueError(f"Unsupported backbone: {args.backbone}")


def materialize_model(model: nn.Module, args: argparse.Namespace, device: torch.device) -> None:
    was_training = model.training
    model.eval()
    size = model_input_size(args)
    with torch.no_grad():
        image = torch.zeros((1, 3, size, size, size), dtype=torch.float32, device=device)
        gross_size = torch.zeros((1,), dtype=torch.float32, device=device) if uses_gross_size_fusion(args) else None
        _ = model(image, gross_size)
    model.train(was_training)


def view_crop_voxels(args: argparse.Namespace) -> list[int]:
    custom = [int(value) for value in getattr(args, "custom_view_crop_voxels", [])]
    if custom:
        if len(custom) != 3:
            raise SystemExit("--custom-view-crop-voxels must provide exactly three crop sizes.")
        return custom
    return [
        convert_paper_view_to_patch_vox(int(paper_vox), float(args.patch_spacing_mm))
        for paper_vox in TASK2_SETTINGS[str(args.backbone)]["paper_views"]
    ]


def model_input_size(args: argparse.Namespace) -> int:
    override = int(getattr(args, "input_size_override", 0))
    return override if override > 0 else int(TASK2_SETTINGS[str(args.backbone)]["input_size"])


def make_optimizer(model: nn.Module, args: argparse.Namespace) -> torch.optim.Optimizer:
    if str(args.optimizer) == "adamw":
        decay, no_decay = [], []
        for name, parameter in model.named_parameters():
            if parameter.ndim > 1 and not name.endswith(".bias"):
                decay.append(parameter)
            else:
                no_decay.append(parameter)
        return torch.optim.AdamW(
            [{"params": decay, "weight_decay": float(args.weight_decay)}, {"params": no_decay, "weight_decay": 0.0}],
            lr=float(args.lr),
        )
    return torch.optim.Adam(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))


def class_weights(df: pd.DataFrame, device: torch.device) -> torch.Tensor:
    counts = torch.bincount(torch.as_tensor(df["target"].astype(int).to_numpy(), dtype=torch.long), minlength=2).float()
    if (counts == 0).any():
        raise SystemExit(f"Training data must contain both classes, found counts={counts.tolist()}.")
    return (len(df) / (2.0 * counts)).to(device)


def evaluate(model: nn.Module, df: pd.DataFrame, args: argparse.Namespace, device: torch.device) -> tuple[pd.DataFrame, dict[str, float | int]]:
    model.eval()
    rows, y, p = [], [], []
    with torch.no_grad():
        for batch in make_loader(df, args, False):
            gross_size = batch["gross_total_size_z"].to(device, non_blocking=True) if uses_gross_size_fusion(args) else None
            probability = torch.sigmoid(model(batch["image"].to(device, non_blocking=True), gross_size)).cpu().numpy().astype(float)
            target = batch["target"].numpy().astype(int)
            for meta, value in zip(batch["meta"], probability):
                rows.append({**meta, probability_column(args): float(value)})
            y.extend(target.tolist())
            p.extend(probability.tolist())
    return pd.DataFrame(rows), metrics(np.asarray(y), np.asarray(p))


@dataclass
class FitResult:
    best_epoch: int
    stopped_epoch: int
    checkpoint: Path


def earliest_auc_record_within_tolerance(records: list[dict[str, Any]], tolerance: float) -> tuple[dict[str, Any], float, float]:
    maximum = max(float(record["auc"]) for record in records)
    threshold = maximum - float(tolerance)
    selected = min((record for record in records if float(record["auc"]) >= threshold), key=lambda record: int(record["epoch"]))
    return selected, maximum, threshold


def train_one(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    out_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    epochs: int | None = None,
) -> FitResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = make_model(args).to(device)
    materialize_model(model, args, device)
    optimizer = make_optimizer(model, args)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and bool(args.amp))
    loader = make_loader(train_df, args, True)
    weights = class_weights(train_df, device)
    best_path = out_dir / "best.pt"
    best_auc, best_nll, best_epoch, no_improve = float("-inf"), float("inf"), 0, 0
    robust_auc_selection = val_df is not None and args.selection_metric == "auc" and float(args.auc_selection_tolerance) > 0
    record_dir = out_dir / ".auc_record_checkpoints"
    auc_records: list[dict[str, Any]] = []
    if robust_auc_selection:
        shutil.rmtree(record_dir, ignore_errors=True)
        record_dir.mkdir()
    history: list[dict[str, Any]] = []

    for epoch in range(1, int(args.epochs if epochs is None else epochs) + 1):
        model.train()
        total_loss, total_n = 0.0, 0
        started = time.time()
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            gross_size = batch["gross_total_size_z"].to(device, non_blocking=True) if uses_gross_size_fusion(args) else None
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda" and bool(args.amp)):
                raw_loss = F.binary_cross_entropy_with_logits(model(image, gross_size), target, reduction="none")
                loss = (raw_loss * weights[target.long()]).mean() if str(args.loss_mode) == "weighted" else raw_loss.mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu()) * len(target)
            total_n += len(target)

        _, train_metrics = evaluate(model, train_df, args, device)
        row: dict[str, Any] = {
            "epoch": epoch,
            "train_optimization_bce": total_loss / max(total_n, 1),
            "train_nll": train_metrics["nll"],
            "train_auc": train_metrics["auc"],
            "seconds": round(time.time() - started, 3),
        }
        if val_df is None:
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(args)}, best_path)
        else:
            _, val_metrics = evaluate(model, val_df, args, device)
            row.update({f"val_{key}": value for key, value in val_metrics.items()})
            val_auc = float(val_metrics["auc"])
            val_nll = float(val_metrics["nll"])
            if robust_auc_selection and val_auc > best_auc:
                record_path = record_dir / f"epoch_{epoch:03d}.pt"
                torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(args)}, record_path)
                auc_records.append({"epoch": epoch, "auc": val_auc, "nll": val_nll, "path": record_path})
            improved = (
                val_auc > best_auc or (val_auc == best_auc and val_nll < best_nll)
                if args.selection_metric == "auc"
                else val_nll < best_nll or (val_nll == best_nll and val_auc > best_auc)
            )
            if improved:
                best_auc = val_auc
                best_nll = val_nll
                best_epoch = epoch
                no_improve = 0
                if not robust_auc_selection:
                    torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(args)}, best_path)
            else:
                no_improve += 1
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        print(json.dumps({"output": out_dir.name, **row}, sort_keys=True), flush=True)
        if val_df is not None and epoch >= int(args.min_epochs) and no_improve >= int(args.patience):
            break
    if robust_auc_selection:
        if not auc_records:
            raise RuntimeError("No AUC-record checkpoints were captured.")
        selected, maximum, threshold = earliest_auc_record_within_tolerance(auc_records, float(args.auc_selection_tolerance))
        best_epoch = int(selected["epoch"])
        shutil.copyfile(selected["path"], best_path)
        (out_dir / "checkpoint_selection.json").write_text(
            json.dumps(
                {
                    "rule": "earliest AUC-record checkpoint within tolerance of maximum validation AUC",
                    "auc_selection_tolerance": float(args.auc_selection_tolerance),
                    "maximum_val_auc": maximum,
                    "eligibility_threshold": threshold,
                    "selected_epoch": best_epoch,
                    "selected_val_auc": float(selected["auc"]),
                    "selected_val_nll": float(selected["nll"]),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        shutil.rmtree(record_dir)
    return FitResult(best_epoch, int(history[-1]["epoch"]), best_path)


def load_model(path: Path, args: argparse.Namespace, device: torch.device) -> nn.Module:
    model = make_model(args).to(device)
    materialize_model(model, args, device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
    model.eval()
    return model


def main() -> int:
    args = parse_args()
    if int(args.batch_size) <= 0:
        args.batch_size = int(TASK2_SETTINGS[str(args.backbone)]["paper_batch_size"])
    if int(args.patch_vox) != 64 or abs(float(args.patch_spacing_mm) - OUR_PATCH_MM) > 1e-6:
        raise SystemExit("This benchmark expects the validated 64^3, 0.78125 mm raw-HU patch substrate.")
    crop_voxels = view_crop_voxels(args)
    if len(crop_voxels) != 3:
        raise SystemExit(f"Expected three crop views, found {crop_voxels}.")
    for crop_vox in crop_voxels:
        if crop_vox > int(args.patch_vox):
            raise SystemExit(f"Crop {crop_vox} vox is larger than patch {args.patch_vox}.")
        if crop_vox <= 0:
            raise SystemExit(f"Crop voxels must be positive, found {crop_voxels}.")
    input_size = model_input_size(args)
    if input_size <= 0:
        raise SystemExit(f"Input size must be positive, got {input_size}.")
    set_seed(int(args.seed))
    device = resolve_device(str(args.device))
    cohort_root = Path(args.cohort_root).expanduser().resolve()
    scan_path = Path(args.scan_manifest).expanduser().resolve() if args.scan_manifest else cohort_root / DEFAULT_SCANS
    folds_path = Path(args.folds_csv).expanduser().resolve() if args.folds_csv else cohort_root / DEFAULT_FOLDS
    patch_root = Path(args.patch_root).expanduser().resolve() if args.patch_root else cohort_root / DEFAULT_RAW_PATCHES
    spacing_path = Path(args.native_spacing_csv).expanduser().resolve() if args.native_spacing_csv else cohort_root / DEFAULT_SPACING
    tumor_size_path = resolve_tumor_size_audit(cohort_root, str(args.tumor_size_audit))
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    recent, audit = read_recent_views(scan_path, folds_path, patch_root, spacing_path, int(args.recent_days))
    recent, audit = prepare_task_views(recent, audit, args)
    if uses_gross_size_fusion(args):
        recent = attach_gross_total_tumor_size(recent, tumor_size_path)
        audit["gross_size_fusion"] = {
            "mode": str(args.size_fusion_mode),
            "size_column": SIZE_CM_COLUMN,
            "size_source": str(tumor_size_path),
            "standardization": "fold-specific training split for CV; full internal training split for external evaluation",
        }
    internal = recent.loc[recent["split"] == "training_internal"].copy()
    external = recent.loc[recent["split"] == "validation_BWH"].copy()
    preview = make_model(args).to(device)
    materialize_model(preview, args, device)
    settings = TASK2_SETTINGS[str(args.backbone)]
    crop_mm = [round(float(value) * float(args.patch_spacing_mm), 4) for value in crop_voxels]
    custom_views = bool(getattr(args, "custom_view_crop_voxels", []))
    config = {
        "args": vars(args),
        "scan_manifest": str(scan_path),
        "folds_csv": str(folds_path),
        "patch_root": str(patch_root),
        "native_spacing_csv": str(spacing_path),
        "tumor_size_audit": str(tumor_size_path) if uses_gross_size_fusion(args) else None,
        "benchmark_source": (
            "Zhou et al. EMV-3D-CNN backbone with custom recent-scan crop/input settings"
            if custom_views or int(args.input_size_override) > 0
            else "Zhou et al. EMV-3D-CNN released Task-2 selected settings"
        ),
        "backbone": str(args.backbone),
        "paper_view_voxels_at_0p625mm": settings["paper_views"],
        "our_center_crop_voxels_at_0p78125mm": crop_voxels,
        "our_center_crop_mm": crop_mm,
        "input_size": int(input_size),
        "window_hu": list(EMV_WINDOW_HU),
        "gross_size_fusion": {
            "mode": str(args.size_fusion_mode),
            "hidden_dim": int(args.size_fusion_hidden_dim),
            "source": str(tumor_size_path) if uses_gross_size_fusion(args) else None,
            "mechanism": (
                "none"
                if not uses_gross_size_fusion(args)
                else (
                    "gross-size MLP embedding concatenated with visual embedding"
                    if str(args.size_fusion_mode) == "concat"
                    else "gross-size MLP predicts per-feature FiLM gamma/beta; final FiLM layer zero-initialized"
                )
            ),
        },
        "model_parameters": int(sum(parameter.numel() for parameter in preview.parameters())),
        "task": str(args.task),
        "probability_column": probability_column(args),
        "loss": "unweighted binary cross-entropy with logits" if str(args.loss_mode) == "unweighted" else "fold-balanced weighted binary cross-entropy with logits",
        "optimizer": str(args.optimizer),
        "checkpoint_selection": (
            f"earliest AUC-record checkpoint within {float(args.auc_selection_tolerance):g} of maximum validation AUC"
            if args.selection_metric == "auc" and float(args.auc_selection_tolerance) > 0
            else "maximum validation AUC; lower validation NLL tie-breaker"
        ),
        "augmentations": (
            f"in-plane rotation up to {float(args.rotation_max_degrees):g} degrees with probability {float(args.rotation_prob):g}, "
            "triangular spatial shift, native-resolution degradation restored to 64^3, blur/sharpen, and HU noise; no flips"
        ),
    }
    del preview
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    (out_dir / "cohort_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    recent.drop(columns=["patch_path"]).to_csv(out_dir / "recent_views.csv", index=False)
    print(json.dumps({**audit, "model_parameters": config["model_parameters"]}, indent=2, sort_keys=True), flush=True)

    fold_rows, best_epochs, oof_predictions = [], [], []
    for fold in ["0", "1", "2", "3", "4"]:
        train_df = internal.loc[internal["fold"] != fold].copy()
        val_df = internal.loc[internal["fold"] == fold].copy()
        fold_dir = out_dir / f"fold_{fold}"
        if uses_gross_size_fusion(args):
            train_df, standardized, size_stats = standardize_gross_size(train_df, val_df)
            val_df = standardized[0]
            (fold_dir / "gross_size_standardization.json").parent.mkdir(parents=True, exist_ok=True)
            (fold_dir / "gross_size_standardization.json").write_text(json.dumps(size_stats, indent=2, sort_keys=True) + "\n")
        result = train_one(train_df, val_df, fold_dir, args, device)
        best_epochs.append(result.best_epoch)
        model = load_model(result.checkpoint, args, device)
        predictions, val_metrics = evaluate(model, val_df, args, device)
        predictions["fold"] = int(fold)
        predictions.to_csv(fold_dir / "val_predictions.csv", index=False)
        oof_predictions.append(predictions)
        _, train_metrics = evaluate(model, train_df, args, device)
        fold_rows.append(
            {
                "fold": int(fold),
                "best_epoch": result.best_epoch,
                "stopped_epoch": result.stopped_epoch,
                "train_auc_at_selection": train_metrics["auc"],
                "train_nll_at_selection": train_metrics["nll"],
                "auc_gap_at_selection": float(train_metrics["auc"]) - float(val_metrics["auc"]),
                "nll_gap_at_selection": float(val_metrics["nll"]) - float(train_metrics["nll"]),
                **val_metrics,
            }
        )
        pd.DataFrame(fold_rows).to_csv(out_dir / "cv_fold_metrics.csv", index=False)

    oof = pd.concat(oof_predictions, ignore_index=True)
    oof.to_csv(out_dir / "internal_oof_predictions.csv", index=False)
    fold_metrics = pd.DataFrame(fold_rows)
    oof_y = oof["target"].astype(int).to_numpy()
    oof_p = oof[probability_column(args)].astype(float).to_numpy()
    summary = {
        "checkpoint_selection": config["checkpoint_selection"],
        "pooled_oof_auc": auc(oof_y, oof_p),
        "pooled_oof_average_precision": average_precision(oof_y, oof_p),
        "pooled_oof_nll": float(-(oof_y * np.log(np.clip(oof_p, 1e-7, 1 - 1e-7)) + (1 - oof_y) * np.log(1 - np.clip(oof_p, 1e-7, 1 - 1e-7))).mean()),
        "mean_auc": float(fold_metrics["auc"].mean()),
        "std_auc": float(fold_metrics["auc"].std(ddof=1)),
        "mean_average_precision": float(fold_metrics["average_precision"].mean()),
        "mean_nll": float(fold_metrics["nll"].mean()),
        "mean_train_auc_at_selection": float(fold_metrics["train_auc_at_selection"].mean()),
        "mean_auc_gap_at_selection": float(fold_metrics["auc_gap_at_selection"].mean()),
        "mean_nll_gap_at_selection": float(fold_metrics["nll_gap_at_selection"].mean()),
        "best_epochs": best_epochs,
        "median_best_epoch": int(np.median(best_epochs)),
    }
    (out_dir / "cv_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("[CV]", json.dumps(summary, indent=2, sort_keys=True), flush=True)

    if int(args.evaluate_external):
        final_dir = out_dir / "final_train_all"
        final_internal = internal.copy()
        final_external = external.copy()
        if uses_gross_size_fusion(args):
            final_internal, standardized, size_stats = standardize_gross_size(final_internal, final_external)
            final_external = standardized[0]
            final_dir.mkdir(parents=True, exist_ok=True)
            (final_dir / "gross_size_standardization.json").write_text(json.dumps(size_stats, indent=2, sort_keys=True) + "\n")
        result = train_one(final_internal, None, final_dir, args, device, epochs=int(summary["median_best_epoch"]))
        model = load_model(result.checkpoint, args, device)
        predictions, external_metrics = evaluate(model, final_external, args, device)
        predictions.to_csv(out_dir / "external_predictions.csv", index=False)
        (out_dir / "external_metrics.json").write_text(json.dumps(external_metrics, indent=2, sort_keys=True) + "\n")
        print("[EXTERNAL]", json.dumps(external_metrics, indent=2, sort_keys=True), flush=True)
    else:
        print("[EXTERNAL] skipped by --evaluate-external 0", flush=True)
    print(f"[OK] wrote outputs to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
