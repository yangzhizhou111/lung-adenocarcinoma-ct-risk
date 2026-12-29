#!/usr/bin/env python3
"""Train TeViT heads from frozen all-scan visual embeddings.

The model follows the paper's Time-Encoding ViT design at the feature-token
level: each scan contributes one visual token, a fixed sinusoidal time-distance
encoding is added, and a transformer encoder predicts Stage-I invasiveness.

This script intentionally does not train image encoders.

For endpoint=stage2, optimization is conditional high-risk versus low-risk
among invasive tumors only, but fold-safe predictions are emitted for the full
classifiable cascade cohort so that end-to-end high-risk AUC can be selected
after multiplying by the locked Stage-I probability. For
endpoint=direct_high_risk, optimization directly separates high-risk invasive
tumors from MIA/AIS and low-risk invasive tumors.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from ensemble_stage1_emv_fmcib import metrics


COMPONENT_ORDER = ["emv_inception", "emv_resnet", "emv_vgg", "fmcib"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--feature-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--endpoint", choices=["stage1", "stage2", "direct_high_risk"], default="stage1")
    ap.add_argument("--candidate-ids", nargs="*", default=[])
    ap.add_argument("--components", nargs="*", default=[])
    ap.add_argument("--residual-modes", choices=["direct", "residual"], nargs="+", default=["direct", "residual"])
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-5, 3e-5, 1e-4])
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--embed-dim", type=int, default=64)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dim-head", type=int, default=64)
    ap.add_argument("--mlp-ratio", type=float, default=4.0)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--pooling", choices=["cls", "mean"], default="mean")
    ap.add_argument("--max-scans", type=int, default=3)
    ap.add_argument("--time-scale-days", type=float, default=30.33)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--warmup-epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--min-epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20260625)
    ap.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    ap.add_argument(
        "--probability-column",
        default="",
        help=(
            "Default is prob_invasive for stage1, prob_high_risk_conditional for stage2, "
            "and prob_high_risk_end_to_end for direct_high_risk."
        ),
    )
    return ap.parse_args()


def probability_column_for_endpoint(endpoint: str, explicit: str = "") -> str:
    if str(explicit).strip():
        return str(explicit).strip()
    if str(endpoint) == "stage2":
        return "prob_high_risk_conditional"
    if str(endpoint) == "direct_high_risk":
        return "prob_high_risk_end_to_end"
    return "prob_invasive"


def safe_float(value: float) -> str:
    return f"{float(value):g}".replace("-", "m").replace(".", "p")


def normalize_fold(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available.")
    return torch.device(name)


@dataclass(frozen=True)
class TeViTConfig:
    candidate_id: str
    component: str
    geometry_key: str
    lr: float
    residual_mode: str
    embed_dim: int
    depth: int
    heads: int
    dim_head: int
    mlp_ratio: float
    dropout: float
    pooling: str
    time_scale_days: float

    @property
    def method_id(self) -> str:
        return (
            f"{self.candidate_id}__tevit_{self.residual_mode}"
            f"_d{self.embed_dim}_h{self.heads}_dh{self.dim_head}_L{self.depth}_do{safe_float(self.dropout)}"
            f"_lr{safe_float(self.lr)}"
        )


class FeatureStandardizer:
    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, x: np.ndarray, mask: np.ndarray) -> "FeatureStandardizer":
        tokens = np.asarray(x, dtype=np.float32)[np.asarray(mask, dtype=bool)]
        if tokens.ndim != 2 or tokens.shape[0] == 0:
            raise RuntimeError("Cannot fit feature standardizer on empty token set.")
        self.mean = tokens.mean(axis=0).astype(np.float32)
        self.scale = tokens.std(axis=0).astype(np.float32)
        self.scale[self.scale < 1e-6] = 1.0
        return self

    def transform(self, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if self.mean is None or self.scale is None:
            raise RuntimeError("FeatureStandardizer has not been fitted.")
        out = ((np.asarray(x, dtype=np.float32) - self.mean) / self.scale).astype(np.float32)
        out[~np.asarray(mask, dtype=bool)] = 0.0
        return out

    def save(self, path: Path) -> None:
        if self.mean is None or self.scale is None:
            raise RuntimeError("FeatureStandardizer has not been fitted.")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, mean=self.mean.astype(np.float32), scale=self.scale.astype(np.float32))

    @classmethod
    def load(cls, path: Path) -> "FeatureStandardizer":
        if not path.is_file():
            raise SystemExit(f"Missing feature standardizer: {path}")
        payload = np.load(str(path))
        out = cls()
        out.mean = payload["mean"].astype(np.float32)
        out.scale = payload["scale"].astype(np.float32)
        if out.mean.shape != out.scale.shape:
            raise SystemExit(f"Invalid feature standardizer shapes in {path}: {out.mean.shape} vs {out.scale.shape}")
        return out

    def to_dict(self) -> dict[str, Any]:
        if self.mean is None or self.scale is None:
            raise RuntimeError("FeatureStandardizer has not been fitted.")
        return {
            "feature_dim": int(self.mean.shape[0]),
            "mean_preview": self.mean[:8].astype(float).tolist(),
            "scale_preview": self.scale[:8].astype(float).tolist(),
        }


class PatientTensorSet:
    def __init__(
        self,
        frame: pd.DataFrame,
        features: np.ndarray,
        logits: np.ndarray,
        max_scans: int,
        time_scale_days: float,
    ) -> None:
        self.max_scans = int(max_scans)
        self.feature_dim = int(features.shape[1])
        self.time_scale_days = float(time_scale_days)
        feature_by_row = {str(row_id): features[index] for index, row_id in enumerate(frame["row_id"].astype(str))}
        logit_by_row = {str(row_id): float(logits[index]) for index, row_id in enumerate(frame["row_id"].astype(str))}

        rows: list[dict[str, Any]] = []
        x_list, t_list, mask_list = [], [], []
        for patient_id, group in frame.groupby("patient_id", sort=False):
            group = group.sort_values(["tau_days", "scan_date", "accession"], ascending=[True, False, True]).head(self.max_scans)
            recent = group.iloc[0]
            tau_recent = float(recent["tau_days"])
            x = np.zeros((self.max_scans, self.feature_dim), dtype=np.float32)
            t = np.zeros((self.max_scans,), dtype=np.float32)
            mask = np.zeros((self.max_scans,), dtype=bool)
            logits_seq: list[float] = []
            row_ids: list[str] = []
            raw_days_seq: list[float] = []
            for slot, (_, scan) in enumerate(group.iterrows()):
                row_id = str(scan["row_id"])
                raw_days = float(scan["tau_days"]) - tau_recent
                x[slot] = feature_by_row[row_id]
                t[slot] = raw_days / self.time_scale_days
                mask[slot] = True
                logits_seq.append(logit_by_row[row_id])
                row_ids.append(row_id)
                raw_days_seq.append(raw_days)
            rows.append(
                {
                    "patient_id": str(patient_id),
                    "split": str(recent["split"]),
                    "fold": normalize_fold(recent["fold"]),
                    "target": int(recent["target"]),
                    "label": str(recent["label"]),
                    "stage2_loss_mask": str(recent.get("stage2_loss_mask", "")),
                    "stage2_target": str(recent.get("stage2_target", "")),
                    "stage2_label": str(recent.get("stage2_label", "")),
                    "risk_group": str(recent.get("risk_group", "")),
                    "n_scans": int(mask.sum()),
                    "recent_accession": str(recent["accession"]),
                    "recent_scan_date": str(recent["scan_date"]),
                    "recent_tau_days": tau_recent,
                    "recent_logit": float(logits_seq[0]),
                    "recent_prob": float(1.0 / (1.0 + math.exp(-float(logits_seq[0])))),
                    "scan_row_ids": "|".join(row_ids),
                    "time_distance_days": "|".join(str(int(round(value))) for value in raw_days_seq),
                    "time_distance_units_for_model": "fractional_months_since_most_recent_scan",
                    "time_scale_days": float(self.time_scale_days),
                }
            )
            x_list.append(x)
            t_list.append(t)
            mask_list.append(mask)

        self.meta = pd.DataFrame(rows)
        self.x = np.stack(x_list, axis=0).astype(np.float32)
        self.time_days = np.stack(t_list, axis=0).astype(np.float32)
        self.mask = np.stack(mask_list, axis=0).astype(bool)
        self.y = self.meta["target"].to_numpy(dtype=np.float32)
        self.anchor_logit = self.meta["recent_logit"].to_numpy(dtype=np.float32)

    def subset(self, mask: np.ndarray) -> "TensorSubset":
        mask = np.asarray(mask, dtype=bool)
        return TensorSubset(
            meta=self.meta.loc[mask].reset_index(drop=True),
            x=self.x[mask],
            time_days=self.time_days[mask],
            mask=self.mask[mask],
            y=self.y[mask],
            anchor_logit=self.anchor_logit[mask],
        )


@dataclass
class TensorSubset:
    meta: pd.DataFrame
    x: np.ndarray
    time_days: np.ndarray
    mask: np.ndarray
    y: np.ndarray
    anchor_logit: np.ndarray


class TimeDistanceEncoding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        if int(dim) % 2:
            raise ValueError("TeViT sinusoidal time encoding requires an even embedding dimension.")
        div = torch.exp(torch.arange(0, int(dim), 2, dtype=torch.float32) * (-math.log(10000.0) / int(dim)))
        self.register_buffer("div_term", div, persistent=False)

    def forward(self, time_days: torch.Tensor) -> torch.Tensor:
        pe = torch.zeros((*time_days.shape, int(self.div_term.numel()) * 2), dtype=time_days.dtype, device=time_days.device)
        angles = time_days.unsqueeze(-1) * self.div_term.to(dtype=time_days.dtype, device=time_days.device)
        pe[..., 0::2] = torch.sin(angles)
        pe[..., 1::2] = torch.cos(angles)
        return pe


class OriginalAttention(nn.Module):
    """TeViT-style pre-norm multi-head self-attention.

    The public implementation projects each 64-D token to heads * dim_head
    rather than forcing dim_head = dim / heads as PyTorch's stock encoder does.
    """

    def __init__(self, dim: int, heads: int, dim_head: int, dropout: float, qkv_bias: bool = False) -> None:
        super().__init__()
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        inner_dim = self.heads * self.dim_head
        self.norm = nn.LayerNorm(int(dim))
        self.to_qkv = nn.Linear(int(dim), inner_dim * 3, bias=bool(qkv_bias))
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(float(dropout))
        self.to_out = nn.Sequential(nn.Linear(inner_dim, int(dim), bias=bool(qkv_bias)), nn.Dropout(float(dropout)))
        self.scale = self.dim_head ** -0.5

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (
            item.view(bsz, seq_len, self.heads, self.dim_head).transpose(1, 2).contiguous()
            for item in qkv
        )
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        if padding_mask is not None:
            key_mask = padding_mask.bool().unsqueeze(1).unsqueeze(2)
            fill_value = -1e4 if dots.dtype in (torch.float16, torch.bfloat16) else -1e9
            dots = dots.masked_fill(key_mask, fill_value)
        attn = self.dropout(self.attend(dots))
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.heads * self.dim_head)
        return self.to_out(out)


class OriginalFeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(int(dim)),
            nn.Linear(int(dim), int(hidden_dim)),
            nn.Dropout(float(dropout)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(dim)),
            nn.Dropout(float(dropout)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OriginalTransformer(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int, dim_head: int, mlp_dim: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        OriginalAttention(dim, heads, dim_head, dropout),
                        OriginalFeedForward(dim, mlp_dim, dropout),
                    ]
                )
                for _ in range(int(depth))
            ]
        )

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        for attn, ff in self.layers:
            x = attn(x, padding_mask=padding_mask) + x
            x = ff(x) + x
        return x


class FeatureTeViT(nn.Module):
    def __init__(self, in_dim: int, config: TeViTConfig) -> None:
        super().__init__()
        self.config = config
        self.proj = nn.Linear(int(in_dim), int(config.embed_dim))
        self.time_encoding = TimeDistanceEncoding(int(config.embed_dim))
        self.token_dropout = nn.Dropout(float(config.dropout))
        self.pooling = str(config.pooling)
        self.cls = nn.Parameter(torch.zeros(1, 1, int(config.embed_dim))) if self.pooling == "cls" else None
        self.encoder = OriginalTransformer(
            dim=int(config.embed_dim),
            depth=int(config.depth),
            heads=int(config.heads),
            dim_head=int(config.dim_head),
            mlp_dim=int(round(float(config.mlp_ratio) * int(config.embed_dim))),
            dropout=float(config.dropout),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(int(config.embed_dim)),
            nn.Linear(int(config.embed_dim), int(config.embed_dim)),
            nn.Linear(int(config.embed_dim), 1),
        )
        if str(config.residual_mode) == "residual":
            final = self.head[-1]
            if isinstance(final, nn.Linear):
                nn.init.zeros_(final.weight)
                nn.init.zeros_(final.bias)

    def forward(
        self,
        x: torch.Tensor,
        time_days: torch.Tensor,
        valid_mask: torch.Tensor,
        anchor_logit: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self.token_dropout(self.proj(x) + self.time_encoding(time_days))
        padding_mask = ~valid_mask.bool()
        if self.pooling == "cls":
            cls = self.cls.expand(tokens.shape[0], -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)
            padding_mask = torch.cat([torch.zeros((tokens.shape[0], 1), dtype=torch.bool, device=tokens.device), padding_mask], dim=1)
        encoded = self.encoder(tokens, padding_mask=padding_mask)
        if self.pooling == "cls":
            pooled = encoded[:, 0]
        else:
            valid = valid_mask.to(dtype=encoded.dtype).unsqueeze(-1)
            pooled = (encoded * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        delta = self.head(pooled).squeeze(1)
        if str(self.config.residual_mode) == "residual":
            return anchor_logit + delta
        return delta


def batches(n: int, batch_size: int, shuffle: bool, rng: np.random.Generator) -> list[np.ndarray]:
    index = np.arange(n)
    if shuffle:
        rng.shuffle(index)
    return [index[start : start + int(batch_size)] for start in range(0, n, int(batch_size))]


def tensors(subset: TensorSubset, idx: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.from_numpy(subset.x[idx]).to(device),
        torch.from_numpy(subset.time_days[idx]).to(device),
        torch.from_numpy(subset.mask[idx]).to(device),
        torch.from_numpy(subset.anchor_logit[idx]).to(device),
        torch.from_numpy(subset.y[idx]).to(device),
    )


def predict(model: FeatureTeViT, subset: TensorSubset, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    pred = np.zeros(len(subset.y), dtype=np.float64)
    with torch.no_grad():
        for idx in batches(len(subset.y), batch_size, False, np.random.default_rng(0)):
            x, time_days, mask, anchor, _ = tensors(subset, idx, device)
            logits = model(x, time_days, mask, anchor)
            pred[idx] = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float64)
    return pred


def lr_for_epoch(base_lr: float, epoch: int, epochs: int, warmup_epochs: int) -> float:
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return float(base_lr) * float(epoch) / float(max(warmup_epochs, 1))
    progress = (epoch - warmup_epochs) / float(max(epochs - warmup_epochs, 1))
    return float(base_lr) * 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def train_model(
    train: TensorSubset,
    val: TensorSubset | None,
    config: TeViTConfig,
    epochs: int,
    warmup_epochs: int,
    patience: int,
    min_epochs: int,
    batch_size: int,
    weight_decay: float,
    device: torch.device,
    seed: int,
    out_dir: Path,
) -> tuple[FeatureTeViT, dict[str, Any], np.ndarray | None]:
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = FeatureTeViT(train.x.shape[-1], config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.lr), weight_decay=float(weight_decay))
    rng = np.random.default_rng(int(seed))
    best_auc, best_nll, best_epoch, best_state, no_improve = -1.0, float("inf"), 0, None, 0
    history: list[dict[str, Any]] = []

    if val is not None and str(config.residual_mode) == "residual":
        train_pred = predict(model, train, int(batch_size), device)
        train_metrics = metrics(train.y.astype(int), train_pred)
        val_pred = predict(model, val, int(batch_size), device)
        val_metrics = metrics(val.y.astype(int), val_pred)
        best_auc = float(val_metrics["auc"])
        best_nll = float(val_metrics["nll"])
        best_epoch = 0
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        row: dict[str, Any] = {
            "epoch": 0,
            "lr": 0.0,
            "train_loss": float("nan"),
            "train_auc": train_metrics["auc"],
            "train_nll": train_metrics["nll"],
            "epoch0_residual_fallback": True,
        }
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    for epoch in range(1, int(epochs) + 1):
        lr = lr_for_epoch(float(config.lr), epoch, int(epochs), int(warmup_epochs))
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        total_loss, total_n = 0.0, 0
        for idx in batches(len(train.y), int(batch_size), True, rng):
            x, time_days, mask, anchor, y = tensors(train, idx, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, time_days, mask, anchor)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(idx)
            total_n += len(idx)

        train_pred = predict(model, train, int(batch_size), device)
        train_metrics = metrics(train.y.astype(int), train_pred)
        row: dict[str, Any] = {
            "epoch": int(epoch),
            "lr": lr,
            "train_loss": total_loss / max(total_n, 1),
            "train_auc": train_metrics["auc"],
            "train_nll": train_metrics["nll"],
        }
        if val is not None:
            val_pred = predict(model, val, int(batch_size), device)
            val_metrics = metrics(val.y.astype(int), val_pred)
            row.update({f"val_{key}": value for key, value in val_metrics.items()})
            val_auc = float(val_metrics["auc"])
            val_nll = float(val_metrics["nll"])
            improved = val_auc > best_auc or (val_auc == best_auc and val_nll < best_nll)
            if improved:
                best_auc = val_auc
                best_nll = val_nll
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        if val is not None and epoch >= int(min_epochs) and no_improve >= int(patience):
            break

    if val is not None:
        if best_state is None:
            raise RuntimeError(f"No best state captured for {config.method_id}.")
        model.load_state_dict(best_state)
        val_pred = predict(model, val, int(batch_size), device)
    else:
        best_epoch = int(epochs)
        val_pred = None

    info = {
        "best_epoch": int(best_epoch),
        "stopped_epoch": int(history[-1]["epoch"]) if history else 0,
        "epoch0_residual_fallback_enabled": str(config.residual_mode) == "residual",
        "best_val_auc": None if val is None else float(best_auc),
        "best_val_nll": None if val is None else float(best_nll),
    }
    torch.save({"model": model.state_dict(), "config": config.__dict__, "fit": info}, out_dir / "best.pt")
    return model, info, val_pred


def load_candidate_tensor_set(feature_dir: Path, candidate: pd.Series, max_scans: int, time_scale_days: float) -> PatientTensorSet:
    scan_meta = pd.read_csv(feature_dir / "scan_metadata.csv", dtype={"patient_id": str, "accession": str}).fillna("")
    scan_meta["row_id"] = scan_meta["patient_id"].astype(str) + "__" + scan_meta["accession"].astype(str)
    scan_meta["fold"] = scan_meta["fold"].map(normalize_fold)
    scan_meta["tau_days"] = pd.to_numeric(scan_meta["tau_days"], errors="raise").astype(float)
    scan_meta["target"] = pd.to_numeric(scan_meta["target"], errors="raise").astype(int)

    npz = np.load(str(candidate["features_npz"]), allow_pickle=True)
    row_ids = npz["row_id"].astype(str)
    features = npz["features"].astype(np.float32)
    logits = npz["logits"].astype(np.float32)
    feature_frame = pd.DataFrame({"row_id": row_ids, "feature_index": np.arange(len(row_ids))})
    merged = scan_meta.merge(feature_frame, on="row_id", how="inner", validate="one_to_one").sort_values("feature_index")
    if len(merged) != len(row_ids):
        raise SystemExit(f"Feature metadata mismatch for {candidate['candidate_id']}: {len(merged)} vs {len(row_ids)}")
    return PatientTensorSet(
        merged.reset_index(drop=True),
        features[merged["feature_index"].to_numpy()],
        logits[merged["feature_index"].to_numpy()],
        max_scans,
        time_scale_days,
    )


def standardize_splits(train: TensorSubset, others: list[TensorSubset]) -> tuple[TensorSubset, list[TensorSubset], FeatureStandardizer]:
    scaler = FeatureStandardizer().fit(train.x, train.mask)
    train_out = TensorSubset(train.meta, scaler.transform(train.x, train.mask), train.time_days, train.mask, train.y, train.anchor_logit)
    other_out = [
        TensorSubset(item.meta, scaler.transform(item.x, item.mask), item.time_days, item.mask, item.y, item.anchor_logit)
        for item in others
    ]
    return train_out, other_out, scaler


def prediction_frame(subset: TensorSubset, prob: np.ndarray, probability_column: str = "prob_invasive") -> pd.DataFrame:
    columns = [
        "patient_id",
        "fold",
        "target",
        "label",
        "stage2_loss_mask",
        "stage2_target",
        "stage2_label",
        "risk_group",
        "n_scans",
        "recent_accession",
        "recent_scan_date",
        "recent_tau_days",
        "recent_prob",
    ]
    out = subset.meta[[column for column in columns if column in subset.meta.columns]].copy()
    out[probability_column] = prob.astype(float)
    return out


def train_candidate_config(
    tensor_set: PatientTensorSet,
    candidate: pd.Series,
    config: TeViTConfig,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
) -> dict[str, Any]:
    method_dir = out_dir / "candidate_models" / config.method_id
    method_dir.mkdir(parents=True, exist_ok=True)
    endpoint = str(args.endpoint)
    probability_column = probability_column_for_endpoint(endpoint, str(args.probability_column))
    internal_mask = tensor_set.meta["split"].astype(str).to_numpy() == "training_internal"
    external_mask = tensor_set.meta["split"].astype(str).to_numpy() == "validation_BWH"
    internal = tensor_set.subset(internal_mask)
    external = tensor_set.subset(external_mask)
    fold_values = internal.meta["fold"].astype(str).to_numpy()
    if endpoint == "stage2":
        if "stage2_loss_mask" not in internal.meta.columns:
            raise SystemExit("Stage-II TeViT training requires stage2_loss_mask in scan_metadata.csv.")
        stage2_internal_loss_mask = internal.meta["stage2_loss_mask"].astype(str).to_numpy() == "1"
        stage2_external_loss_mask = external.meta["stage2_loss_mask"].astype(str).to_numpy() == "1"
    else:
        stage2_internal_loss_mask = np.ones(len(internal.y), dtype=bool)
        stage2_external_loss_mask = np.ones(len(external.y), dtype=bool)
    folds = sorted(internal.meta["fold"].astype(str).unique())
    if folds != ["0", "1", "2", "3", "4"]:
        raise SystemExit(f"Expected folds 0-4 for {config.method_id}, found {folds}")

    oof_prob = np.full(len(internal.y), np.nan, dtype=np.float64)
    fold_infos: list[dict[str, Any]] = []
    best_epochs: list[int] = []
    for fold in folds:
        if endpoint == "stage2":
            train_mask = (fold_values != fold) & stage2_internal_loss_mask
            val_mask = (fold_values == fold) & stage2_internal_loss_mask
            pred_mask = fold_values == fold
        else:
            train_mask = fold_values != fold
            val_mask = ~train_mask
            pred_mask = val_mask
        if not train_mask.any() or not val_mask.any() or not pred_mask.any():
            raise SystemExit(f"Empty train/validation/prediction split for {config.method_id} fold {fold}.")
        train_raw = TensorSubset(
            internal.meta.loc[train_mask].reset_index(drop=True),
            internal.x[train_mask],
            internal.time_days[train_mask],
            internal.mask[train_mask],
            internal.y[train_mask],
            internal.anchor_logit[train_mask],
        )
        val_raw = TensorSubset(
            internal.meta.loc[val_mask].reset_index(drop=True),
            internal.x[val_mask],
            internal.time_days[val_mask],
            internal.mask[val_mask],
            internal.y[val_mask],
            internal.anchor_logit[val_mask],
        )
        pred_raw = TensorSubset(
            internal.meta.loc[pred_mask].reset_index(drop=True),
            internal.x[pred_mask],
            internal.time_days[pred_mask],
            internal.mask[pred_mask],
            internal.y[pred_mask],
            internal.anchor_logit[pred_mask],
        )
        train, [val, pred_subset], scaler = standardize_splits(train_raw, [val_raw, pred_raw])
        scaler.save(method_dir / f"fold_{fold}" / "feature_standardizer.npz")
        model, info, val_pred = train_model(
            train,
            val,
            config,
            int(args.epochs),
            int(args.warmup_epochs),
            int(args.patience),
            int(args.min_epochs),
            int(args.batch_size),
            float(args.weight_decay),
            device,
            int(args.seed) + int(fold),
            method_dir / f"fold_{fold}",
        )
        if val_pred is None:
            raise RuntimeError(f"Missing validation predictions for fold {fold}.")
        pred_prob = predict(model, pred_subset, int(args.batch_size), device)
        oof_prob[pred_mask] = pred_prob
        info.update(
            {
                "fold": fold,
                "n_train": int(train_mask.sum()),
                "n_epoch_selection_val": int(val_mask.sum()),
                "n_oof_predicted": int(pred_mask.sum()),
                "standardizer": scaler.to_dict(),
            }
        )
        fold_infos.append(info)
        best_epochs.append(int(info["best_epoch"]))

    if not np.isfinite(oof_prob).all():
        raise RuntimeError(f"OOF predictions contain missing values for {config.method_id}.")
    internal_pred = prediction_frame(internal, oof_prob, probability_column)
    internal_pred.to_csv(method_dir / "internal_oof_predictions.csv", index=False)
    internal_metrics = metrics(internal.y.astype(int), oof_prob)
    internal_training_subset_metrics = metrics(internal.y[stage2_internal_loss_mask].astype(int), oof_prob[stage2_internal_loss_mask])

    final_epochs = max(0, int(round(float(np.median(best_epochs)))))
    final_train_raw = (
        TensorSubset(
            internal.meta.loc[stage2_internal_loss_mask].reset_index(drop=True),
            internal.x[stage2_internal_loss_mask],
            internal.time_days[stage2_internal_loss_mask],
            internal.mask[stage2_internal_loss_mask],
            internal.y[stage2_internal_loss_mask],
            internal.anchor_logit[stage2_internal_loss_mask],
        )
        if endpoint == "stage2"
        else internal
    )
    internal_train, [external_std], scaler = standardize_splits(final_train_raw, [external])
    scaler.save(method_dir / "final_train_all" / "feature_standardizer.npz")
    final_model, final_info, _ = train_model(
        internal_train,
        None,
        config,
        final_epochs,
        min(int(args.warmup_epochs), final_epochs),
        int(args.patience),
        int(args.min_epochs),
        int(args.batch_size),
        float(args.weight_decay),
        device,
        int(args.seed) + 100000,
        method_dir / "final_train_all",
    )
    external_prob = predict(final_model, external_std, int(args.batch_size), device)
    external_pred = prediction_frame(external, external_prob, probability_column)
    external_pred.to_csv(method_dir / "external_predictions.csv", index=False)
    external_metrics = metrics(external.y.astype(int), external_prob)
    external_training_subset_metrics = metrics(external.y[stage2_external_loss_mask].astype(int), external_prob[stage2_external_loss_mask])

    summary = {
        "method_id": config.method_id,
        "endpoint": endpoint,
        "probability_column": probability_column,
        "candidate_id": config.candidate_id,
        "component": config.component,
        "geometry_key": config.geometry_key,
        "source_run": str(candidate["run"]),
        "source_run_dir": str(candidate["run_dir"]),
        "architecture": {
            "name": "TeViT",
            "feature_tokens": "one frozen visual embedding token per scan",
            "time_encoding": "fixed sinusoidal relative time-distance encoding added to scan tokens",
            "relative_time": "(tau_days - most_recent_tau_days) / time_scale_days; most recent scan is 0",
            "time_scale_days": float(config.time_scale_days),
            "residual_anchor": str(config.residual_mode) == "residual",
            "pooling": str(config.pooling),
            "embed_dim": int(config.embed_dim),
            "heads": int(config.heads),
            "dim_head": int(config.dim_head),
            "depth": int(config.depth),
            "mlp_ratio": float(config.mlp_ratio),
            "dropout": float(config.dropout),
            "transformer": "original TeViT-style pre-norm residual attention and feed-forward blocks",
        },
        "optimization": {
            "optimizer": "AdamW",
            "lr": float(config.lr),
            "weight_decay": float(args.weight_decay),
            "loss": "binary cross-entropy with logits",
            "training_subset": "stage2_loss_mask == 1" if endpoint == "stage2" else "all endpoint patients",
            "lr_schedule": "linear warmup followed by cosine decay",
            "epochs": int(args.epochs),
            "final_train_all_epochs": int(final_epochs),
        },
        "folds": fold_infos,
        "final_train_all": {**final_info, "standardizer": scaler.to_dict()},
        "internal_oof": internal_metrics,
        "internal_epoch_selection_subset": internal_training_subset_metrics,
        "external_validation": external_metrics,
        "external_stage2_loss_mask_subset_reporting_only": external_training_subset_metrics,
    }
    (method_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return {
        "method_id": config.method_id,
        "candidate_id": config.candidate_id,
        "component": config.component,
        "geometry_key": config.geometry_key,
        "run": str(candidate["run"]),
        "run_dir": str(candidate["run_dir"]),
        "residual_mode": config.residual_mode,
        "lr": float(config.lr),
        "embed_dim": int(config.embed_dim),
        "depth": int(config.depth),
        "heads": int(config.heads),
        "dropout": float(config.dropout),
        "median_best_epoch": int(final_epochs),
        "best_epochs": "|".join(str(value) for value in best_epochs),
        **{f"internal_{key}": value for key, value in internal_metrics.items()},
        **{f"external_{key}": value for key, value in external_metrics.items()},
        "method_dir": str(method_dir),
    }


def build_configs(args: argparse.Namespace, candidates: pd.DataFrame) -> list[tuple[pd.Series, TeViTConfig]]:
    selected = candidates.copy()
    if args.candidate_ids:
        selected = selected.loc[selected["candidate_id"].astype(str).isin(set(args.candidate_ids))].copy()
    if args.components:
        selected = selected.loc[selected["component"].astype(str).isin(set(args.components))].copy()
    if selected.empty:
        raise SystemExit("No TeViT candidates selected after filtering.")

    rows: list[tuple[pd.Series, TeViTConfig]] = []
    for _, candidate in selected.iterrows():
        for residual_mode in args.residual_modes:
            for lr in [float(value) for value in args.lrs]:
                rows.append(
                    (
                        candidate,
                        TeViTConfig(
                            candidate_id=str(candidate["candidate_id"]),
                            component=str(candidate["component"]),
                            geometry_key=str(candidate["geometry_key"]),
                            lr=lr,
                            residual_mode=str(residual_mode),
                            embed_dim=int(args.embed_dim),
                            depth=int(args.depth),
                            heads=int(args.heads),
                            dim_head=int(args.dim_head),
                            mlp_ratio=float(args.mlp_ratio),
                            dropout=float(args.dropout),
                            pooling=str(args.pooling),
                            time_scale_days=float(args.time_scale_days),
                        ),
                    )
                )
    return rows


def main() -> int:
    args = parse_args()
    set_seed(int(args.seed))
    feature_dir = Path(args.feature_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    endpoint = str(args.endpoint)
    probability_column = probability_column_for_endpoint(endpoint, str(args.probability_column))
    if int(args.embed_dim) % 2 != 0:
        raise SystemExit("--embed-dim must be even for sinusoidal time-distance encoding.")
    if int(args.heads) <= 0 or int(args.dim_head) <= 0:
        raise SystemExit("--heads and --dim-head must be positive.")

    candidates = pd.read_csv(feature_dir / "tevit_feature_inventory.csv").fillna("")
    candidates["component"] = pd.Categorical(candidates["component"], categories=COMPONENT_ORDER, ordered=True)
    candidates = candidates.sort_values(["component", "geometry_key", "candidate_id"]).reset_index(drop=True)
    candidates["component"] = candidates["component"].astype(str)
    configs = build_configs(args, candidates)
    device = resolve_device(str(args.device))

    rows: list[dict[str, Any]] = []
    cache: dict[str, PatientTensorSet] = {}
    for index, (candidate, config) in enumerate(configs):
        candidate_id = str(candidate["candidate_id"])
        if candidate_id not in cache:
            cache[candidate_id] = load_candidate_tensor_set(feature_dir, candidate, int(args.max_scans), float(args.time_scale_days))
        print(f"[INFO] training {index + 1}/{len(configs)} {config.method_id}", flush=True)
        rows.append(train_candidate_config(cache[candidate_id], candidate, config, args, device, out_dir))

    # External validation is reporting-only. A deterministic method ID is the
    # final tie-breaker so no external metric can influence method selection.
    results = pd.DataFrame(rows).sort_values(
        ["internal_auc", "internal_nll", "method_id"],
        ascending=[False, True, True],
    )
    results_csv = out_dir / f"tevit_{endpoint}_candidate_results.csv"
    selected_csv = out_dir / f"tevit_{endpoint}_selected_method_per_geometry.csv"
    results.to_csv(results_csv, index=False)
    selected = (
        results.sort_values(
            ["component", "geometry_key", "internal_auc", "internal_nll", "method_id"],
            ascending=[True, True, False, True, True],
        )
        .groupby(["component", "geometry_key"], as_index=False, sort=False)
        .head(1)
        .reset_index(drop=True)
    )
    selected.to_csv(selected_csv, index=False)
    summary = {
        "feature_dir": str(feature_dir),
        "endpoint": endpoint,
        "probability_column": probability_column,
        "selection_data": "internal pooled OOF only",
        "external_used_for_selection": False,
        "paper_mapping": {
            "model_family": "Time-Encoding ViT over frozen visual feature tokens",
            "embedding_dim": int(args.embed_dim),
            "heads": int(args.heads),
            "dim_head": int(args.dim_head),
            "depth": int(args.depth),
            "pooling": str(args.pooling),
            "time_encoding": "sinusoidal time-distance embedding added to visual tokens",
            "time_scale_days": float(args.time_scale_days),
            "transformer": "original TeViT-style custom pre-norm residual transformer",
        },
        "n_methods": int(len(results)),
        "results_csv": str(results_csv),
        "selected_per_geometry_csv": str(selected_csv),
    }
    (out_dir / f"tevit_{endpoint}_training_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
