#!/usr/bin/env python3
"""Fine-tune the FMCIB image backbone on the canonical recent-scan Stage-I task.

This is separate from the frozen-feature FMCIB runs.  It reads the same
validated raw-HU recent-scan patches used by EMV/ResNet, applies the same
training-time CT augmentations, then converts to the FMCIB-compatible 50 mm
crop at 1 mm spacing with (HU + 1024) / 3072 clipping before forwarding through
the pretrained FMCIB image backbone.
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
from fmcib_model_utils import (
    FMCIBStage1Classifier,
    coerce_features,
    count_total_params,
    count_trainable_params,
    set_norm_layers_eval,
)
from train_stage1_emv3dcnn_benchmark import augment_raw_hu
from train_stage1_resnet18_recent import (
    DEFAULT_FOLDS,
    DEFAULT_RAW_PATCHES,
    DEFAULT_SCANS,
    DEFAULT_SPACING,
    auc,
    average_precision,
    metrics,
    read_recent_views,
    resample,
    resolve_device,
)


FMCIB_INPUT_VOX = 50
FMCIB_NORMALIZATION = "(HU + 1024) / 3072 clipped to [0, 1]"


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
    ap.add_argument("--fmcib-weights", default="")
    ap.add_argument("--fine-tune-mode", choices=["frozen", "lastn", "last2", "full"], default="lastn")
    ap.add_argument("--unfreeze-last-n", type=int, default=1)
    ap.add_argument("--freeze-norm", type=int, choices=[0, 1], default=1)
    ap.add_argument("--in-dim", type=int, default=4096)
    ap.add_argument(
        "--crop-voxels",
        type=int,
        nargs="+",
        default=[64],
        help=(
            "Center-crop sizes from the 64^3, 0.78125 mm raw-HU patch before FMCIB normalization. "
            "One value gives the original single-crop FMCIB model; multiple values use shared-backbone feature fusion."
        ),
    )
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--backbone-lr", type=float, default=3e-7)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.50)
    ap.add_argument("--size-fusion-mode", choices=["none", "concat", "film"], default="none")
    ap.add_argument("--size-fusion-hidden-dim", type=int, default=32)
    ap.add_argument("--tumor-size-audit", default="")
    ap.add_argument("--optimizer", choices=["adamw"], default="adamw")
    ap.add_argument("--loss-mode", choices=["weighted", "unweighted"], default="unweighted")
    ap.add_argument("--selection-metric", choices=["auc", "nll"], default="auc")
    ap.add_argument("--auc-selection-tolerance", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--min-epochs", type=int, default=10)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260625)
    ap.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    ap.add_argument("--amp", type=int, choices=[0, 1], default=1)
    ap.add_argument("--evaluate-external", type=int, choices=[0, 1], default=1)

    # Same augmentation contract as EMV/ResNet raw-HU recent-scan training.
    ap.add_argument("--spatial-shift-vox", type=int, default=4)
    ap.add_argument("--spatial-shift-prob", type=float, default=1.0)
    ap.add_argument("--native-resolution-prob", type=float, default=0.45)
    ap.add_argument("--native-xy-max-mm", type=float, default=1.0)
    ap.add_argument("--native-z-max-mm", type=float, default=1.25)
    ap.add_argument("--patch-spacing-mm", type=float, default=0.78125)
    ap.add_argument("--patch-vox", type=int, default=64)
    ap.add_argument("--rotation-prob", type=float, default=0.50)
    ap.add_argument("--rotation-max-degrees", type=float, default=7.5)
    ap.add_argument("--spatial-filter-prob", type=float, default=0.40)
    ap.add_argument("--noise-prob", type=float, default=0.65)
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


def class_weights(df: pd.DataFrame, device: torch.device) -> torch.Tensor:
    y = torch.as_tensor(df["target"].astype(int).to_numpy(), dtype=torch.long, device=device)
    counts = torch.bincount(y, minlength=2).float()
    if (counts == 0).any():
        raise SystemExit(f"Training data must contain both classes, found counts={counts.tolist()}.")
    return y.numel() / (2.0 * counts.clamp_min(1.0))


def center_crop_raw_hu(image: np.ndarray, crop_vox: int) -> np.ndarray:
    if image.ndim != 4 or image.shape[0] != 1:
        raise RuntimeError(f"Expected raw-HU patch shape (1,H,W,D), got {image.shape}.")
    full_vox = int(image.shape[-1])
    if image.shape[1:] != (full_vox, full_vox, full_vox):
        raise RuntimeError(f"Expected cubic raw-HU patch, got {image.shape}.")
    if int(crop_vox) <= 0 or int(crop_vox) > full_vox:
        raise RuntimeError(f"Invalid crop size {crop_vox} for patch shape {image.shape}.")
    start = (full_vox - int(crop_vox)) // 2
    return image[:, start : start + int(crop_vox), start : start + int(crop_vox), start : start + int(crop_vox)]


def fmcib_input_from_raw_hu(image: np.ndarray, crop_vox: int = 64) -> np.ndarray:
    image = center_crop_raw_hu(image, int(crop_vox))
    image = resample(image.astype(np.float32, copy=False), (FMCIB_INPUT_VOX, FMCIB_INPUT_VOX, FMCIB_INPUT_VOX))
    image = np.clip((image + 1024.0) / 3072.0, 0.0, 1.0).astype(np.float32, copy=False)
    return image


def fmcib_multicrop_input_from_raw_hu(image: np.ndarray, crop_voxels: list[int]) -> np.ndarray:
    crops = [fmcib_input_from_raw_hu(image, int(crop_vox)) for crop_vox in crop_voxels]
    if len(crops) == 1:
        return crops[0]
    return np.stack(crops, axis=0).astype(np.float32, copy=False)


class FMCIBImageRecentDataset(Dataset):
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
            raise RuntimeError(f"Expected raw-HU patch shape {expected}, got {image.shape}: {row['patch_path']}")
        if not np.isfinite(image).all():
            raise RuntimeError(f"Patch contains non-finite values: {row['patch_path']}")
        if self.train:
            image = augment_raw_hu(image, row, self.args)
        image = fmcib_multicrop_input_from_raw_hu(image, [int(value) for value in self.args.crop_voxels])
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
        FMCIBImageRecentDataset(df, args, train),
        batch_size=int(args.batch_size),
        shuffle=train,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(args.num_workers) > 0,
        collate_fn=collate,
    )


class FMCIBMultiCropStage1Classifier(nn.Module):
    def __init__(
        self,
        weights_path: str | None,
        in_dim: int,
        dropout: float,
        fine_tune_mode: str,
        n_crops: int,
        unfreeze_last_n: int = 1,
        freeze_norm: bool = True,
    ) -> None:
        super().__init__()
        base = FMCIBStage1Classifier(
            weights_path=weights_path,
            in_dim=int(in_dim),
            dropout=float(dropout),
            fine_tune_mode=fine_tune_mode,
            unfreeze_last_n=int(unfreeze_last_n),
            freeze_norm=bool(freeze_norm),
        )
        self.backbone = base.backbone
        self.fine_tune_mode = str(fine_tune_mode)
        self.freeze_norm = bool(freeze_norm)
        self.unfrozen_backbone_modules = list(base.unfrozen_backbone_modules)
        self.n_crops = int(n_crops)
        self.head = SizeFusionHead(
            int(in_dim) * self.n_crops,
            dropout=float(dropout),
            mode="none",
            hidden_dim=32,
            layer_norm=True,
        )

    def train(self, mode: bool = True) -> "FMCIBMultiCropStage1Classifier":
        super().train(mode)
        if self.fine_tune_mode == "frozen":
            self.backbone.eval()
        elif self.freeze_norm:
            set_norm_layers_eval(self.backbone)
        return self

    def forward(self, x: torch.Tensor, gross_total_size_z: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim == 5:
            x = x[:, None]
        if x.ndim != 6:
            raise RuntimeError(f"Expected FMCIB multi-crop tensor rank 5 or 6, got shape={tuple(x.shape)}")
        batch, n_crops = int(x.shape[0]), int(x.shape[1])
        if n_crops != self.n_crops:
            raise RuntimeError(f"Expected {self.n_crops} crops, got {n_crops}.")
        flat = x.reshape(batch * n_crops, *x.shape[2:])
        if self.fine_tune_mode == "frozen":
            with torch.no_grad():
                feats = coerce_features(self.backbone(flat))
        else:
            feats = coerce_features(self.backbone(flat))
        feats = feats.reshape(batch, n_crops, -1).reshape(batch, -1)
        return self.head(feats, gross_total_size_z)


class FMCIBMultiCropGrossSizeClassifier(FMCIBMultiCropStage1Classifier):
    def __init__(
        self,
        weights_path: str | None,
        in_dim: int,
        dropout: float,
        fine_tune_mode: str,
        n_crops: int,
        size_fusion_mode: str,
        size_fusion_hidden_dim: int,
        unfreeze_last_n: int = 1,
        freeze_norm: bool = True,
    ) -> None:
        super().__init__(
            weights_path=weights_path,
            in_dim=in_dim,
            dropout=dropout,
            fine_tune_mode=fine_tune_mode,
            n_crops=n_crops,
            unfreeze_last_n=unfreeze_last_n,
            freeze_norm=freeze_norm,
        )
        self.head = SizeFusionHead(
            int(in_dim) * int(n_crops),
            dropout=float(dropout),
            mode=str(size_fusion_mode),
            hidden_dim=int(size_fusion_hidden_dim),
            layer_norm=True,
        )


def make_model(args: argparse.Namespace, device: torch.device) -> FMCIBStage1Classifier:
    fine_tune_mode = str(args.fine_tune_mode)
    if fine_tune_mode == "last2":
        fine_tune_mode = "lastn"
        args.unfreeze_last_n = 2
    crop_voxels = [int(value) for value in args.crop_voxels]
    if len(crop_voxels) == 1 and not uses_gross_size_fusion(args):
        model = FMCIBStage1Classifier(
            weights_path=args.fmcib_weights or None,
            in_dim=int(args.in_dim),
            dropout=float(args.dropout),
            fine_tune_mode=fine_tune_mode,
            unfreeze_last_n=int(args.unfreeze_last_n),
            freeze_norm=bool(args.freeze_norm),
        ).to(device)
    else:
        if uses_gross_size_fusion(args):
            model = FMCIBMultiCropGrossSizeClassifier(
                weights_path=args.fmcib_weights or None,
                in_dim=int(args.in_dim),
                dropout=float(args.dropout),
                fine_tune_mode=fine_tune_mode,
                n_crops=len(crop_voxels),
                size_fusion_mode=str(args.size_fusion_mode),
                size_fusion_hidden_dim=int(args.size_fusion_hidden_dim),
                unfreeze_last_n=int(args.unfreeze_last_n),
                freeze_norm=bool(args.freeze_norm),
            ).to(device)
        else:
            model = FMCIBMultiCropStage1Classifier(
                weights_path=args.fmcib_weights or None,
                in_dim=int(args.in_dim),
                dropout=float(args.dropout),
                fine_tune_mode=fine_tune_mode,
                n_crops=len(crop_voxels),
                unfreeze_last_n=int(args.unfreeze_last_n),
                freeze_norm=bool(args.freeze_norm),
            ).to(device)
    print(
        "[INFO] fmcib_image_model "
        f"fine_tune_mode={args.fine_tune_mode} unfreeze_last_n={args.unfreeze_last_n} "
        f"freeze_norm={args.freeze_norm} "
        f"crop_voxels={crop_voxels} "
        f"trainable_total={count_trainable_params(model)}/{count_total_params(model)} "
        f"trainable_backbone={count_trainable_params(model.backbone)}/{count_total_params(model.backbone)} "
        f"unfrozen_modules={model.unfrozen_backbone_modules}",
        flush=True,
    )
    return model


def make_optimizer(model: FMCIBStage1Classifier, args: argparse.Namespace) -> torch.optim.Optimizer:
    if str(args.fine_tune_mode) == "frozen":
        return torch.optim.AdamW(
            [p for p in model.head.parameters() if p.requires_grad],
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
        )
    return torch.optim.AdamW(
        [
            {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": float(args.backbone_lr)},
            {"params": [p for p in model.head.parameters() if p.requires_grad], "lr": float(args.lr)},
        ],
        weight_decay=float(args.weight_decay),
    )


def evaluate(model: nn.Module, df: pd.DataFrame, args: argparse.Namespace, device: torch.device) -> tuple[pd.DataFrame, dict[str, float | int]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    y: list[int] = []
    p: list[float] = []
    with torch.no_grad():
        for batch in make_loader(df, args, False):
            gross_size = batch["gross_total_size_z"].to(device, non_blocking=True) if uses_gross_size_fusion(args) else None
            image = batch["image"].to(device, non_blocking=True)
            logits = model(image, gross_size) if uses_gross_size_fusion(args) else model(image)
            prob = torch.sigmoid(logits).detach().cpu().numpy().astype(float)
            target = batch["target"].numpy().astype(int)
            for meta, value in zip(batch["meta"], prob):
                rows.append({**meta, probability_column(args): float(value)})
            y.extend(target.tolist())
            p.extend(prob.tolist())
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


def save_checkpoint(path: Path, model: FMCIBStage1Classifier, epoch: int, args: argparse.Namespace) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "epoch": int(epoch),
            "args": vars(args),
            "fmcib_weights": args.fmcib_weights or None,
            "fine_tune_mode": str(args.fine_tune_mode),
            "unfreeze_last_n": int(args.unfreeze_last_n),
            "freeze_norm": bool(args.freeze_norm),
        },
        path,
    )


def train_one(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    out_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    epochs: int | None = None,
) -> FitResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = make_model(args, device)
    optimizer = make_optimizer(model, args)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and bool(args.amp))
    loader = make_loader(train_df, args, True)
    weights = class_weights(train_df, device)
    best_path = out_dir / "best.pt"
    best_auc, best_nll, best_epoch, no_improve = float("-inf"), float("inf"), 0, 0
    max_epochs = int(args.epochs if epochs is None else epochs)
    robust_auc_selection = val_df is not None and args.selection_metric == "auc" and float(args.auc_selection_tolerance) > 0
    record_dir = out_dir / ".auc_record_checkpoints"
    auc_records: list[dict[str, Any]] = []
    if robust_auc_selection:
        shutil.rmtree(record_dir, ignore_errors=True)
        record_dir.mkdir()
    history: list[dict[str, Any]] = []

    for epoch in range(1, max_epochs + 1):
        started = time.time()
        model.train()
        total_loss, total_n = 0.0, 0
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            gross_size = batch["gross_total_size_z"].to(device, non_blocking=True) if uses_gross_size_fusion(args) else None
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda" and bool(args.amp)):
                logits = model(image, gross_size) if uses_gross_size_fusion(args) else model(image)
                raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
                loss = (raw * weights[target.long()]).mean() if str(args.loss_mode) == "weighted" else raw.mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu()) * len(target)
            total_n += len(target)

        _, train_metrics = evaluate(model, train_df, args, device)
        row: dict[str, Any] = {
            "epoch": int(epoch),
            "train_optimization_bce": total_loss / max(total_n, 1),
            "train_auc": train_metrics["auc"],
            "train_nll": train_metrics["nll"],
            "seconds": round(time.time() - started, 3),
        }
        if val_df is None:
            best_epoch = epoch
            save_checkpoint(best_path, model, epoch, args)
        else:
            _, val_metrics = evaluate(model, val_df, args, device)
            row.update({f"val_{key}": value for key, value in val_metrics.items()})
            val_auc = float(val_metrics["auc"])
            val_nll = float(val_metrics["nll"])
            if robust_auc_selection and val_auc > best_auc:
                record_path = record_dir / f"epoch_{epoch:03d}.pt"
                save_checkpoint(record_path, model, epoch, args)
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
                    save_checkpoint(best_path, model, epoch, args)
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


def load_model(path: Path, device: torch.device) -> FMCIBStage1Classifier:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    ns = argparse.Namespace(**checkpoint["args"])
    model = make_model(ns, device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model


def main() -> int:
    args = parse_args()
    if int(args.patch_vox) != 64 or abs(float(args.patch_spacing_mm) - 0.78125) > 1e-6:
        raise SystemExit("This trainer expects the validated raw-HU 64^3, 0.78125 mm patch substrate.")
    args.crop_voxels = [int(value) for value in args.crop_voxels]
    if not args.crop_voxels:
        raise SystemExit("--crop-voxels must contain at least one crop size.")
    if any(value <= 0 or value > int(args.patch_vox) for value in args.crop_voxels):
        raise SystemExit(f"All --crop-voxels must be within 1..{int(args.patch_vox)}, got {args.crop_voxels}.")
    if float(args.auc_selection_tolerance) < 0:
        raise SystemExit("--auc-selection-tolerance must be nonnegative.")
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
    crop_mm = [round(float(value) * float(args.patch_spacing_mm), 4) for value in args.crop_voxels]
    config = {
        "args": vars(args),
        "scan_manifest": str(scan_path),
        "folds_csv": str(folds_path),
        "patch_root": str(patch_root),
        "native_spacing_csv": str(spacing_path),
        "tumor_size_audit": str(tumor_size_path) if uses_gross_size_fusion(args) else None,
        "task": str(args.task),
        "probability_column": probability_column(args),
        "model": (
            "FMCIB image backbone with trainable stage-I head; raw-HU 64^3 patch is augmented, "
            "center-cropped at the configured scale(s), resampled to 50^3 per crop, normalized, "
            "and forwarded through a shared FMCIB backbone"
        ),
        "crop_voxels_at_0p78125mm": args.crop_voxels,
        "crop_mm": crop_mm,
        "fusion": "single crop" if len(args.crop_voxels) == 1 else "shared FMCIB backbone per crop with concatenated crop embeddings",
        "gross_size_fusion": {
            "mode": str(args.size_fusion_mode),
            "hidden_dim": int(args.size_fusion_hidden_dim),
            "source": str(tumor_size_path) if uses_gross_size_fusion(args) else None,
            "mechanism": (
                "none"
                if not uses_gross_size_fusion(args)
                else (
                    "gross-size MLP embedding concatenated with FMCIB crop embedding"
                    if str(args.size_fusion_mode) == "concat"
                    else "gross-size MLP predicts per-feature FiLM gamma/beta; final FiLM layer zero-initialized"
                )
            ),
        },
        "input_normalization": FMCIB_NORMALIZATION,
        "loss": "unweighted binary cross-entropy with logits" if str(args.loss_mode) == "unweighted" else "fold-balanced weighted binary cross-entropy with logits",
        "optimizer": "AdamW with separate head/backbone learning rates",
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
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    (out_dir / "cohort_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    recent.drop(columns=["patch_path"]).to_csv(out_dir / "recent_views.csv", index=False)
    print(json.dumps(audit, indent=2, sort_keys=True), flush=True)

    fold_rows, best_epochs, oof_predictions = [], [], []
    for fold in ["0", "1", "2", "3", "4"]:
        train_df = internal.loc[internal["fold"] != fold].copy()
        val_df = internal.loc[internal["fold"] == fold].copy()
        fold_dir = out_dir / f"fold_{fold}"
        if uses_gross_size_fusion(args):
            train_df, standardized, size_stats = standardize_gross_size(train_df, val_df)
            val_df = standardized[0]
            fold_dir.mkdir(parents=True, exist_ok=True)
            (fold_dir / "gross_size_standardization.json").write_text(json.dumps(size_stats, indent=2, sort_keys=True) + "\n")
        result = train_one(train_df, val_df, fold_dir, args, device)
        best_epochs.append(result.best_epoch)
        model = load_model(result.checkpoint, device)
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
    y = oof["target"].astype(int).to_numpy()
    p = oof[probability_column(args)].astype(float).to_numpy()
    summary = {
        "checkpoint_selection": config["checkpoint_selection"],
        "pooled_oof_auc": auc(y, p),
        "pooled_oof_average_precision": average_precision(y, p),
        "pooled_oof_nll": metrics(y, p)["nll"],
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
        model = load_model(result.checkpoint, device)
        predictions, external_metrics = evaluate(model, final_external, args, device)
        predictions.to_csv(out_dir / "external_predictions.csv", index=False)
        (out_dir / "external_metrics.json").write_text(json.dumps(external_metrics, indent=2, sort_keys=True) + "\n")
        print("[EXTERNAL]", json.dumps(external_metrics, indent=2, sort_keys=True), flush=True)
    print(f"[OK] wrote outputs to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
