#!/usr/bin/env python3
"""Utilities for gross-total-tumor-size fusion experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn


DEFAULT_TUMOR_SIZE_AUDIT = (
    "reports/pathology_size_audit_20260621/"
    "final_study_cohort_all_tumors_size_after_legacy_ground_truth_all_rows_manual_filled_20260629.csv"
)
SIZE_MM_COLUMN = "final_total_tumor_size_mm_after_legacy"
SIZE_CM_COLUMN = "gross_total_tumor_size_cm"
SIZE_Z_COLUMN = "gross_total_tumor_size_z"


def uses_gross_size_fusion(args: Any) -> bool:
    return str(getattr(args, "size_fusion_mode", "none")).lower() != "none"


def resolve_tumor_size_audit(cohort_root: Path, path: str) -> Path:
    return Path(path).expanduser().resolve() if path else cohort_root / DEFAULT_TUMOR_SIZE_AUDIT


def attach_gross_total_tumor_size(df: pd.DataFrame, audit_path: Path) -> pd.DataFrame:
    """Attach final gross total tumor size in cm by patient_id."""
    audit = pd.read_csv(audit_path)
    required = {"patient_id", SIZE_MM_COLUMN}
    missing = required - set(audit.columns)
    if missing:
        raise SystemExit(f"{audit_path} missing required columns: {sorted(missing)}")
    size = audit[["patient_id", SIZE_MM_COLUMN]].copy()
    size[SIZE_CM_COLUMN] = pd.to_numeric(size[SIZE_MM_COLUMN], errors="coerce") / 10.0
    size = size[["patient_id", SIZE_CM_COLUMN]].drop_duplicates("patient_id")
    out = df.merge(size, on="patient_id", how="left")
    missing_size = out.loc[out[SIZE_CM_COLUMN].isna(), "patient_id"].drop_duplicates().tolist()
    if missing_size:
        preview = ", ".join(map(str, missing_size[:10]))
        raise SystemExit(
            f"Missing gross total tumor size for {len(missing_size)} patients after merging {audit_path}: {preview}"
        )
    return out


def standardize_gross_size(
    train_df: pd.DataFrame,
    *frames: pd.DataFrame,
) -> tuple[pd.DataFrame, list[pd.DataFrame], dict[str, float]]:
    """Standardize size using train_df only, then apply to train and supplied frames."""
    values = pd.to_numeric(train_df[SIZE_CM_COLUMN], errors="raise").astype(float)
    mean = float(values.mean())
    std = float(values.std(ddof=0))
    if not np.isfinite(std) or std <= 0:
        raise SystemExit(f"Gross total tumor size has invalid training-fold std={std}.")

    def apply(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out[SIZE_Z_COLUMN] = (pd.to_numeric(out[SIZE_CM_COLUMN], errors="raise").astype(float) - mean) / std
        return out

    stats = {
        "gross_total_tumor_size_cm_mean": mean,
        "gross_total_tumor_size_cm_std": std,
    }
    return apply(train_df), [apply(frame) for frame in frames], stats


class SizeFusionHead(nn.Module):
    """Classifier head with optional gross-size concat or FiLM modulation."""

    def __init__(
        self,
        in_dim: int,
        dropout: float,
        mode: str = "none",
        hidden_dim: int = 32,
        layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.mode = str(mode).lower()
        if self.mode not in {"none", "concat", "film"}:
            raise ValueError(f"Unsupported size fusion mode: {mode}")
        self.visual_norm = nn.LayerNorm(self.in_dim) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(float(dropout))
        hidden_dim = int(hidden_dim)
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")

        if self.mode == "concat":
            self.size_encoder = nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(float(dropout)),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(inplace=True),
            )
            self.classifier = nn.Linear(self.in_dim + hidden_dim, 1)
        elif self.mode == "film":
            self.size_to_film = nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(float(dropout)),
                nn.Linear(hidden_dim, 2 * self.in_dim),
            )
            last = self.size_to_film[-1]
            if isinstance(last, nn.Linear):
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)
            self.classifier = nn.Linear(self.in_dim, 1)
        else:
            self.classifier = nn.Linear(self.in_dim, 1)

    def forward(self, visual: torch.Tensor, size_z: torch.Tensor | None = None) -> torch.Tensor:
        visual = self.visual_norm(visual)
        if self.mode == "concat":
            if size_z is None:
                raise RuntimeError("size_z is required for concat size fusion.")
            size_emb = self.size_encoder(size_z.reshape(-1, 1).to(dtype=visual.dtype, device=visual.device))
            visual = torch.cat([visual, size_emb], dim=1)
        elif self.mode == "film":
            if size_z is None:
                raise RuntimeError("size_z is required for FiLM size fusion.")
            gamma_beta = self.size_to_film(size_z.reshape(-1, 1).to(dtype=visual.dtype, device=visual.device))
            gamma, beta = gamma_beta.chunk(2, dim=1)
            visual = visual * (1.0 + gamma) + beta
        return self.classifier(self.dropout(visual)).squeeze(1)
