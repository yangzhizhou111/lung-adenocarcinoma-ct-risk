#!/usr/bin/env python3
"""Train a time-aware Stage-I 3D ResNet18 on the latest scan within 180 days."""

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

from stage1_time_encoding import SurgeryTimeConditioning


DEFAULT_SCANS = "metadata/model_scan_manifest_clean_20260604.csv"
DEFAULT_FOLDS = "metadata/cascade_canonical_5fold_clean_20260604.csv"
DEFAULT_PATCHES = "patches/final_roi50_0p781mm_64"
DEFAULT_RAW_PATCHES = "patches/final_roi50_0p781mm_64_rawhu"
DEFAULT_SPACING = "reports/native_ct_spacing_clean_20260604/native_ct_spacing_per_scan.csv"
LUNG_WINDOW_HU = (-1350.0, 150.0)
MEDIASTINAL_WINDOW_HU = (-160.0, 240.0)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True)
    ap.add_argument("--scan-manifest", default="")
    ap.add_argument("--folds-csv", default="")
    ap.add_argument("--patch-root", default="")
    ap.add_argument("--native-spacing-csv", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--recent-days", type=int, default=180)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--loss-mode", choices=["weighted", "unweighted"], default="unweighted")
    ap.add_argument("--base-channels", type=int, default=32)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.40)
    ap.add_argument(
        "--input-mode",
        choices=["broad_1ch", "window_2ch", "multiview_window_2ch"],
        default="broad_1ch",
    )
    ap.add_argument("--local-crop-vox", type=int, default=40)
    ap.add_argument("--view-dropout", type=float, default=0.0)
    ap.add_argument("--selection-metric", choices=["auc", "nll"], default="auc")
    ap.add_argument("--auc-selection-tolerance", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--min-epochs", type=int, default=20)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260625)
    ap.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    ap.add_argument("--amp", type=int, choices=[0, 1], default=1)
    ap.add_argument("--spatial-shift-vox", type=int, default=4)
    ap.add_argument("--spatial-shift-prob", type=float, default=1.0)
    ap.add_argument("--native-resolution-prob", type=float, default=0.45)
    ap.add_argument("--native-xy-max-mm", type=float, default=1.0)
    ap.add_argument("--native-z-max-mm", type=float, default=1.25)
    ap.add_argument("--patch-spacing-mm", type=float, default=0.78125)
    ap.add_argument("--patch-vox", type=int, default=64)
    ap.add_argument("--rotation-prob", type=float, default=0.0)
    ap.add_argument("--rotation-max-degrees", type=float, default=0.0)
    ap.add_argument("--time-mode", choices=["sinusoidal", "none"], default="sinusoidal")
    ap.add_argument("--time-min-period-days", type=float, default=7.0)
    ap.add_argument("--time-max-period-days", type=float, default=3652.5)
    ap.add_argument("--spatial-filter-prob", type=float, default=0.40)
    ap.add_argument("--noise-prob", type=float, default=0.65)
    ap.add_argument("--evaluate-external", type=int, choices=[0, 1], default=1)
    return ap.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable.")
    return torch.device(choice)


def safe_part(value: object, fallback: str) -> str:
    text = str(value or "").strip() or fallback
    return "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in text).strip("._") or fallback


def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = y.astype(np.int64)
    pos = y == 1
    neg = y == 0
    if not pos.any() or not neg.any():
        return float("nan")
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=np.float64)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and p[order[j + 1]] == p[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2.0) / (pos.sum() * neg.sum()))


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    if not (y == 1).any():
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    ranked_y = y[order]
    ranked_p = p[order]
    true_positives = np.cumsum(ranked_y == 1)
    false_positives = np.cumsum(ranked_y == 0)
    threshold_ends = np.r_[np.flatnonzero(np.diff(ranked_p)), len(ranked_p) - 1]
    precision = true_positives[threshold_ends] / (
        true_positives[threshold_ends] + false_positives[threshold_ends]
    )
    recall = true_positives[threshold_ends] / true_positives[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float | int]:
    y = y.astype(np.int64)
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    pred = (p >= 0.5).astype(np.int64)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "n": int(len(y)),
        "n_positive": int((y == 1).sum()),
        "n_negative": int((y == 0).sum()),
        "auc": auc(y, p),
        "average_precision": average_precision(y, p),
        "balanced_accuracy": float(np.nanmean([sensitivity, specificity])),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "nll": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def read_recent_views(
    scan_path: Path,
    folds_path: Path,
    patch_root: Path,
    spacing_path: Path,
    recent_days: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    scans = pd.read_csv(scan_path, dtype=str).fillna("")
    required = ["mrn", "patient_id", "split", "stage1_target", "stage1_label", "accession", "scan_date", "timepoint", "tau_days"]
    missing = [col for col in required if col not in scans.columns]
    if missing:
        raise SystemExit(f"Scan manifest missing columns: {missing}")
    scans["tau_days"] = pd.to_numeric(scans["tau_days"], errors="raise").astype(int)
    if scans.duplicated(["patient_id", "accession"]).any() or (scans["tau_days"] < 0).any():
        raise SystemExit("Invalid duplicate keys or negative tau_days in scan manifest.")

    recent = (
        scans.loc[scans["tau_days"].between(0, int(recent_days))]
        .sort_values(["patient_id", "tau_days", "scan_date", "accession"])
        .groupby("patient_id", sort=False, as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    recent = recent.rename(columns={"stage1_target": "target", "stage1_label": "label"})
    recent["patch_path"] = recent.apply(
        lambda row: str(patch_root / safe_part(row["mrn"], "missing_mrn") / safe_part(row["accession"], "missing_accession") / "patch50.npy"),
        axis=1,
    )
    missing_patches = recent.loc[~recent["patch_path"].map(lambda value: Path(value).is_file())]
    if not missing_patches.empty:
        raise SystemExit(f"Missing recent-scan patches:\n{missing_patches[['patient_id', 'accession', 'patch_path']].head(20).to_string(index=False)}")

    spacing = pd.read_csv(spacing_path, dtype=str).fillna("")
    spacing_required = ["mrn", "accession", "sx_mm", "sy_mm", "sz_mm"]
    missing = [col for col in spacing_required if col not in spacing.columns]
    if missing:
        raise SystemExit(f"Native spacing table missing columns: {missing}")
    spacing = spacing[spacing_required].drop_duplicates(["mrn", "accession"])
    recent = recent.merge(spacing, on=["mrn", "accession"], how="left", validate="one_to_one")
    for col in ["sx_mm", "sy_mm", "sz_mm"]:
        recent[col] = pd.to_numeric(recent[col], errors="coerce")
    if recent[["sx_mm", "sy_mm", "sz_mm"]].isna().any().any():
        raise SystemExit("Recent-scan cohort has missing native spacing.")

    folds = pd.read_csv(folds_path, dtype=str).fillna("")
    if folds.duplicated("patient_id").any():
        raise SystemExit("Fold file has duplicate patients.")
    recent = recent.merge(folds[["patient_id", "fold"]], on="patient_id", how="left", validate="one_to_one")
    internal = recent["split"] == "training_internal"
    observed = set(recent.loc[internal, "fold"].astype(str))
    if observed != {"0", "1", "2", "3", "4"}:
        raise SystemExit(f"Expected canonical folds 0-4, found {sorted(observed)}")

    all_patients = scans[["patient_id", "split", "stage1_label"]].drop_duplicates("patient_id")
    excluded = all_patients.loc[~all_patients["patient_id"].isin(set(recent["patient_id"]))]
    audit = {
        "model_scan_rows": int(len(scans)),
        "model_patients": int(scans["patient_id"].nunique()),
        "recent_days": int(recent_days),
        "recent_patients": int(len(recent)),
        "recent_by_split": recent["split"].value_counts().sort_index().astype(int).to_dict(),
        "recent_by_split_label": recent.groupby(["split", "label"]).size().rename("n").reset_index().to_dict(orient="records"),
        "excluded_patients": int(len(excluded)),
        "internal_by_fold": recent.loc[internal, "fold"].value_counts().sort_index().astype(int).to_dict(),
    }
    return recent, audit


def sample_shift(max_shift: int, probability: float) -> tuple[int, int, int]:
    if max_shift <= 0 or np.random.rand() >= probability:
        return (0, 0, 0)
    return tuple(int(value) for value in np.random.randint(0, max_shift + 1, 3) - np.random.randint(0, max_shift + 1, 3))


def shift_patch(x: np.ndarray, shift: tuple[int, int, int]) -> np.ndarray:
    if shift == (0, 0, 0):
        return x
    padded = np.pad(x, [(0, 0)] + [(abs(delta), abs(delta)) for delta in shift], mode="edge")
    source: list[slice] = [slice(None)]
    for axis, delta in enumerate(shift, start=1):
        pad = abs(delta)
        start = pad - delta
        source.append(slice(start, start + x.shape[axis]))
    return padded[tuple(source)].astype(np.float32, copy=False)


def blur_axis(x: np.ndarray, axis: int, weight: float = 0.12) -> np.ndarray:
    pad = [(0, 0)] * x.ndim
    pad[axis] = (1, 1)
    padded = np.pad(x, pad, mode="edge")
    center = [slice(None)] * x.ndim
    left = [slice(None)] * x.ndim
    right = [slice(None)] * x.ndim
    center[axis], left[axis], right[axis] = slice(1, -1), slice(0, -2), slice(2, None)
    return ((1 - 2 * weight) * padded[tuple(center)] + weight * padded[tuple(left)] + weight * padded[tuple(right)]).astype(np.float32)


def resample(x: np.ndarray, size: tuple[int, int, int]) -> np.ndarray:
    with torch.no_grad():
        return F.interpolate(torch.from_numpy(x[None]), size=size, mode="trilinear", align_corners=False)[0].numpy().astype(np.float32)


def rotate_in_plane(x: np.ndarray, max_degrees: float, probability: float) -> np.ndarray:
    if max_degrees <= 0 or np.random.rand() >= probability:
        return x
    angle = np.deg2rad(np.random.uniform(-max_degrees, max_degrees))
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    theta = torch.tensor(
        [[[cosine, -sine, 0.0, 0.0], [sine, cosine, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]],
        dtype=torch.float32,
    )
    tensor = torch.from_numpy(x[None])
    with torch.no_grad():
        grid = F.affine_grid(theta, tensor.shape, align_corners=False)
        rotated = F.grid_sample(
            tensor,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
    return rotated[0].numpy().astype(np.float32, copy=False)


def augment(x: np.ndarray, row: pd.Series, args: argparse.Namespace) -> np.ndarray:
    raw_hu = str(args.input_mode) != "broad_1ch"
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
        if not raw_hu:
            x = np.clip(x, 0, 1)
    if np.random.rand() < float(args.noise_prob):
        sigma = np.random.uniform(18.0, 77.0) if raw_hu else np.random.uniform(0.006, 0.025)
        x = x + np.random.normal(0, sigma, x.shape).astype(np.float32)
        if not raw_hu:
            x = np.clip(x, 0, 1)
    return x.astype(np.float32, copy=False)


def window_hu(hu: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.clip((hu - float(low)) / (float(high) - float(low)), 0.0, 1.0).astype(np.float32)


def window_channels(image: np.ndarray) -> np.ndarray:
    hu = image[0]
    return np.stack(
        [
            window_hu(hu, *LUNG_WINDOW_HU),
            window_hu(hu, *MEDIASTINAL_WINDOW_HU),
        ],
        axis=0,
    )


def center_crop_resample(image: np.ndarray, crop_vox: int) -> np.ndarray:
    full_vox = int(image.shape[-1])
    if image.shape[1:] != (full_vox, full_vox, full_vox):
        raise RuntimeError(f"Expected cubic input, got {image.shape}.")
    if crop_vox <= 0 or crop_vox > full_vox or (full_vox - crop_vox) % 2:
        raise RuntimeError(f"local_crop_vox must be a centered even-margin crop within {full_vox}, got {crop_vox}.")
    start = (full_vox - crop_vox) // 2
    local = image[:, start : start + crop_vox, start : start + crop_vox, start : start + crop_vox]
    return resample(local, (full_vox, full_vox, full_vox))


def make_model_input(image: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    mode = str(args.input_mode)
    if mode == "broad_1ch":
        return image
    context = window_channels(image)
    if mode == "window_2ch":
        return context
    local = window_channels(center_crop_resample(image, int(args.local_crop_vox)))
    return np.concatenate([context, local], axis=0)


class ScanDataset(Dataset):
    def __init__(self, df: pd.DataFrame, args: argparse.Namespace, train: bool) -> None:
        self.df = df.reset_index(drop=True)
        self.args = args
        self.train = train

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        image = np.load(row["patch_path"]).astype(np.float32)
        expected_vox = int(self.args.patch_vox)
        expected_shape = (1, expected_vox, expected_vox, expected_vox)
        if image.shape != expected_shape:
            raise RuntimeError(f"Expected patch shape {expected_shape}, got {image.shape}: {row['patch_path']}")
        if not np.isfinite(image).all():
            raise RuntimeError(f"Patch contains non-finite values: {row['patch_path']}")
        if str(self.args.input_mode) == "broad_1ch" and (image.min() < -1e-4 or image.max() > 1.0001):
            raise RuntimeError(f"Broad one-channel patch is not normalized to [0,1]: {row['patch_path']}")
        if self.train:
            image = augment(image, row, self.args)
        image = make_model_input(image, self.args)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)),
            "tau_days": torch.tensor(float(row["tau_days"]), dtype=torch.float32),
            "target": torch.tensor(float(int(row["target"])), dtype=torch.float32),
            "meta": {key: row[key] for key in ["mrn", "patient_id", "split", "accession", "scan_date", "timepoint", "tau_days", "target", "label"]},
        }


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "tau_days": torch.stack([item["tau_days"] for item in batch]),
        "target": torch.stack([item["target"] for item in batch]),
        "meta": [item["meta"] for item in batch],
    }


def group_norm(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class Block3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.norm1 = group_norm(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = group_norm(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(nn.Conv3d(in_channels, out_channels, 1, stride=stride, bias=False), group_norm(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        x = F.relu(self.norm1(self.conv1(x)), inplace=True)
        x = self.norm2(self.conv2(x))
        return F.relu(x + identity, inplace=True)


class ResNet18Encoder(nn.Module):
    def __init__(self, base: int, in_channels: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, base, 7, stride=2, padding=3, bias=False),
            group_norm(base),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(3, stride=2, padding=1),
        )
        self.layer1 = self.layer(base, base, 2, 1)
        self.layer2 = self.layer(base, base * 2, 2, 2)
        self.layer3 = self.layer(base * 2, base * 4, 2, 2)
        self.layer4 = self.layer(base * 4, base * 8, 2, 2)
        self.pool = nn.AdaptiveAvgPool3d(1)

    @staticmethod
    def layer(in_channels: int, out_channels: int, blocks: int, stride: int) -> nn.Sequential:
        return nn.Sequential(Block3D(in_channels, out_channels, stride), *[Block3D(out_channels, out_channels) for _ in range(1, blocks)])

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(image)))))
        return torch.flatten(self.pool(x), 1)


class TimeAwareResNet18(nn.Module):
    def __init__(
        self,
        base: int,
        d_model: int,
        dropout: float,
        input_mode: str,
        view_dropout: float = 0.0,
        time_mode: str = "sinusoidal",
        time_min_period_days: float = 7.0,
        time_max_period_days: float = 3652.5,
    ) -> None:
        super().__init__()
        self.input_mode = str(input_mode)
        self.view_dropout = float(view_dropout)
        self.time_mode = str(time_mode)
        if self.time_mode not in {"sinusoidal", "none"}:
            raise ValueError(f"Unsupported time_mode: {self.time_mode}")
        if not 0.0 <= self.view_dropout < 1.0:
            raise ValueError(f"view_dropout must be in [0,1), got {self.view_dropout}.")
        if self.input_mode != "multiview_window_2ch" and self.view_dropout:
            raise ValueError("view_dropout is only supported for multiview_window_2ch.")
        in_channels = 1 if self.input_mode == "broad_1ch" else 2
        self.encoder = ResNet18Encoder(base, in_channels)
        feature_dim = base * 8
        if self.input_mode == "multiview_window_2ch":
            feature_dim *= 2
        self.visual_projection = nn.Sequential(
            nn.Linear(feature_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        self.time_conditioning = (
            SurgeryTimeConditioning(
                d_model,
                time_min_period_days,
                time_max_period_days,
            )
            if self.time_mode == "sinusoidal"
            else None
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, image: torch.Tensor, tau_days: torch.Tensor) -> torch.Tensor:
        if self.input_mode == "multiview_window_2ch":
            context, local = image[:, :2], image[:, 2:]
            context_features = self.encoder(context)
            local_features = self.encoder(local)
            if self.training and self.view_dropout:
                draw = torch.rand((len(image), 1), device=image.device)
                drop_context = draw < self.view_dropout / 2.0
                drop_local = (draw >= self.view_dropout / 2.0) & (draw < self.view_dropout)
                context_scale = torch.where(drop_context, 0.0, torch.where(drop_local, 2.0, 1.0))
                local_scale = torch.where(drop_local, 0.0, torch.where(drop_context, 2.0, 1.0))
                context_features = context_features * context_scale
                local_features = local_features * local_scale
            features = torch.cat([context_features, local_features], dim=1)
        else:
            features = self.encoder(image)
        visual_token = self.visual_projection(features)
        scan_token = (
            self.time_conditioning(visual_token, tau_days)
            if self.time_conditioning is not None
            else visual_token
        )
        return self.head(scan_token).squeeze(1)


def make_loader(df: pd.DataFrame, args: argparse.Namespace, train: bool) -> DataLoader:
    return DataLoader(
        ScanDataset(df, args, train),
        batch_size=int(args.batch_size),
        shuffle=train,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(args.num_workers) > 0,
        collate_fn=collate,
    )


def make_optimizer(model: nn.Module, args: argparse.Namespace) -> torch.optim.Optimizer:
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


def class_weights(df: pd.DataFrame, device: torch.device) -> torch.Tensor:
    counts = torch.bincount(
        torch.as_tensor(df["target"].astype(int).to_numpy(), dtype=torch.long),
        minlength=2,
    ).float()
    if (counts == 0).any():
        raise SystemExit(f"Training data must contain both classes, found counts={counts.tolist()}.")
    return (len(df) / (2.0 * counts)).to(device)


def evaluate(model: nn.Module, df: pd.DataFrame, args: argparse.Namespace, device: torch.device) -> tuple[pd.DataFrame, dict[str, float | int]]:
    model.eval()
    rows, y, p = [], [], []
    with torch.no_grad():
        for batch in make_loader(df, args, False):
            probability = torch.sigmoid(
                model(
                    batch["image"].to(device, non_blocking=True),
                    batch["tau_days"].to(device, non_blocking=True),
                )
            ).cpu().numpy().astype(float)
            target = batch["target"].numpy().astype(int)
            for meta, value in zip(batch["meta"], probability):
                rows.append({**meta, "prob_invasive": float(value)})
            y.extend(target.tolist())
            p.extend(probability.tolist())
    return pd.DataFrame(rows), metrics(np.asarray(y), np.asarray(p))


@dataclass
class FitResult:
    best_epoch: int
    stopped_epoch: int
    checkpoint: Path


def earliest_auc_record_within_tolerance(
    records: list[dict[str, Any]],
    tolerance: float,
) -> tuple[dict[str, Any], float, float]:
    maximum = max(float(record["auc"]) for record in records)
    threshold = maximum - float(tolerance)
    selected = min(
        (record for record in records if float(record["auc"]) >= threshold),
        key=lambda record: int(record["epoch"]),
    )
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
    model = TimeAwareResNet18(
        int(args.base_channels),
        int(args.d_model),
        float(args.dropout),
        str(args.input_mode),
        float(args.view_dropout),
        str(args.time_mode),
        float(args.time_min_period_days),
        float(args.time_max_period_days),
    ).to(device)
    optimizer = make_optimizer(model, args)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and bool(args.amp))
    loader = make_loader(train_df, args, True)
    weights = class_weights(train_df, device)
    best_path = out_dir / "best.pt"
    best_auc, best_nll, best_epoch, no_improve = float("-inf"), float("inf"), 0, 0
    robust_auc_selection = (
        val_df is not None
        and args.selection_metric == "auc"
        and float(args.auc_selection_tolerance) > 0
    )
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
            tau_days = batch["tau_days"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda" and bool(args.amp)):
                raw_loss = F.binary_cross_entropy_with_logits(model(image, tau_days), target, reduction="none")
                loss = (
                    (raw_loss * weights[target.long()]).mean()
                    if str(args.loss_mode) == "weighted"
                    else raw_loss.mean()
                )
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
        selected, maximum, threshold = earliest_auc_record_within_tolerance(
            auc_records,
            float(args.auc_selection_tolerance),
        )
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
    model = TimeAwareResNet18(
        int(args.base_channels),
        int(args.d_model),
        float(args.dropout),
        str(args.input_mode),
        float(args.view_dropout),
        str(args.time_mode),
        float(args.time_min_period_days),
        float(args.time_max_period_days),
    ).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
    model.eval()
    return model


def main() -> int:
    args = parse_args()
    if int(args.patch_vox) < 16:
        raise SystemExit("--patch-vox must be at least 16.")
    if not 0.0 <= float(args.rotation_prob) <= 1.0:
        raise SystemExit("--rotation-prob must be in [0,1].")
    if float(args.rotation_max_degrees) < 0:
        raise SystemExit("--rotation-max-degrees must be nonnegative.")
    if int(args.d_model) <= 0 or int(args.d_model) % 2:
        raise SystemExit("--d-model must be a positive even integer.")
    set_seed(int(args.seed))
    device = resolve_device(str(args.device))
    cohort_root = Path(args.cohort_root).expanduser().resolve()
    scan_path = Path(args.scan_manifest).expanduser().resolve() if args.scan_manifest else cohort_root / DEFAULT_SCANS
    folds_path = Path(args.folds_csv).expanduser().resolve() if args.folds_csv else cohort_root / DEFAULT_FOLDS
    default_patch_root = DEFAULT_PATCHES if str(args.input_mode) == "broad_1ch" else DEFAULT_RAW_PATCHES
    patch_root = Path(args.patch_root).expanduser().resolve() if args.patch_root else cohort_root / default_patch_root
    spacing_path = Path(args.native_spacing_csv).expanduser().resolve() if args.native_spacing_csv else cohort_root / DEFAULT_SPACING
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    recent, audit = read_recent_views(scan_path, folds_path, patch_root, spacing_path, int(args.recent_days))
    internal = recent.loc[recent["split"] == "training_internal"].copy()
    external = recent.loc[recent["split"] == "validation_BWH"].copy()
    preview = TimeAwareResNet18(
        int(args.base_channels),
        int(args.d_model),
        float(args.dropout),
        str(args.input_mode),
        float(args.view_dropout),
        str(args.time_mode),
        float(args.time_min_period_days),
        float(args.time_max_period_days),
    )
    input_description = {
        "broad_1ch": (
            f"one {int(args.patch_vox) * float(args.patch_spacing_mm):g} mm broad normalized-HU crop "
            f"on a {int(args.patch_vox)}^3 grid"
        ),
        "window_2ch": (
            f"one {int(args.patch_vox) * float(args.patch_spacing_mm):g} mm raw-HU view on a "
            f"{int(args.patch_vox)}^3 grid with lung [-1350,150] HU and mediastinal [-160,240] HU channels"
        ),
        "multiview_window_2ch": (
            f"shared-encoder {int(args.patch_vox) * float(args.patch_spacing_mm):g} mm context and "
            f"{int(args.local_crop_vox) * float(args.patch_spacing_mm):g} mm local views; "
            "each raw-HU view has lung [-1350,150] HU and mediastinal [-160,240] HU channels; "
            "the two view embeddings are directly concatenated before classification"
        ),
    }[str(args.input_mode)]
    config = {
        "args": vars(args),
        "scan_manifest": str(scan_path),
        "folds_csv": str(folds_path),
        "patch_root": str(patch_root),
        "native_spacing_csv": str(spacing_path),
        "model": (
            "3D ResNet18 with GroupNorm, shared encoder across views, optional surgery-relative "
            "sinusoidal positional encoding, and a small classification head"
        ),
        "model_parameters": int(sum(parameter.numel() for parameter in preview.parameters())),
        "input": input_description,
        "loss": (
            "fold-balanced weighted binary cross-entropy with logits"
            if str(args.loss_mode) == "weighted"
            else "unweighted binary cross-entropy with logits"
        ),
        "time_conditioning": (
            f"tau_days before surgery; fixed {int(args.d_model)}-dimensional sinusoidal positional encoding "
            f"with periods {float(args.time_min_period_days):g}-{float(args.time_max_period_days):g} days; "
            "direct visual-token addition followed by LayerNorm; no gate"
            if str(args.time_mode) == "sinusoidal"
            else "none; visual token is passed directly to the classification head"
        ),
        "checkpoint_selection": (
            (
                f"earliest AUC-record checkpoint within {float(args.auc_selection_tolerance):g} "
                "of maximum validation AUC"
            )
            if args.selection_metric == "auc" and float(args.auc_selection_tolerance) > 0
            else "maximum validation AUC; lower validation NLL tie-breaker"
            if args.selection_metric == "auc"
            else "minimum unweighted validation NLL; higher validation AUC tie-breaker"
        ),
        "augmentations": (
            f"in-plane rotation up to {float(args.rotation_max_degrees):g} degrees with probability "
            f"{float(args.rotation_prob):g}, triangular spatial shift, native-resolution degradation restored to "
            f"{int(args.patch_vox)}^3, blur/sharpen, noise, multiview feature dropout={float(args.view_dropout):g}; "
            "no flips"
        ),
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    (out_dir / "cohort_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    recent.drop(columns=["patch_path"]).to_csv(out_dir / "recent_views.csv", index=False)
    print(json.dumps({**audit, "model_parameters": config["model_parameters"]}, indent=2, sort_keys=True), flush=True)

    fold_rows, best_epochs = [], []
    for fold in ["0", "1", "2", "3", "4"]:
        train_df = internal.loc[internal["fold"] != fold].copy()
        val_df = internal.loc[internal["fold"] == fold].copy()
        fold_dir = out_dir / f"fold_{fold}"
        result = train_one(train_df, val_df, fold_dir, args, device)
        best_epochs.append(result.best_epoch)
        model = load_model(result.checkpoint, args, device)
        predictions, val_metrics = evaluate(model, val_df, args, device)
        predictions.to_csv(fold_dir / "val_predictions.csv", index=False)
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

    fold_metrics = pd.DataFrame(fold_rows)
    summary = {
        "checkpoint_selection": config["checkpoint_selection"],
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
        result = train_one(internal, None, final_dir, args, device, epochs=int(summary["median_best_epoch"]))
        model = load_model(result.checkpoint, args, device)
        predictions, external_metrics = evaluate(model, external, args, device)
        predictions.to_csv(out_dir / "external_predictions.csv", index=False)
        (out_dir / "external_metrics.json").write_text(json.dumps(external_metrics, indent=2, sort_keys=True) + "\n")
        print("[EXTERNAL]", json.dumps(external_metrics, indent=2, sort_keys=True), flush=True)
    else:
        print("[EXTERNAL] skipped by --evaluate-external 0", flush=True)
    print(f"[OK] wrote outputs to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
