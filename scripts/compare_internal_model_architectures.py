#!/usr/bin/env python3
"""Compare simple and complex architectures using internal pooled OOF data only.

This command implements the locked manuscript decision rule without accepting
an external-validation input. Stage I is evaluated over all internally modeled
patients. Conditional Stage II is evaluated only where ``stage2_loss_mask`` is
one. If AUCs are equal at the requested decimal precision, the explicitly
named simpler architecture is selected.
"""

from __future__ import annotations

import argparse
import math
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ENDPOINTS = {
    "stage1": {
        "default_file": "internal_oof_predictions.csv",
        "probability_candidates": ("prob_invasive", "prob_selected_ensemble"),
        "target_candidates": ("stage1_target", "target"),
        "filter_column": None,
    },
    "stage2": {
        "default_file": "cascade_internal_oof_predictions.csv",
        "probability_candidates": ("prob_high_risk_conditional",),
        "target_candidates": ("stage2_target",),
        "filter_column": "stage2_loss_mask",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", choices=sorted(ENDPOINTS), required=True)
    parser.add_argument("--simple-dir", required=True)
    parser.add_argument("--complex-dir", required=True)
    parser.add_argument("--simple-name", default="cross-sectional")
    parser.add_argument("--complex-name", default="residual longitudinal")
    parser.add_argument("--simple-file", default="")
    parser.add_argument("--complex-file", default="")
    parser.add_argument("--precision-decimals", type=int, default=3)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def first_column(frame: pd.DataFrame, candidates: tuple[str, ...], path: Path) -> str:
    for column in candidates:
        if column in frame.columns:
            return column
    raise SystemExit(f"None of {list(candidates)} found in {path}; columns={frame.columns.tolist()}")


def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    positive = y == 1
    negative = y == 0
    n_positive = int(positive.sum())
    n_negative = int(negative.sum())
    if n_positive == 0 or n_negative == 0:
        raise ValueError("AUC requires both classes.")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1, dtype=np.float64)
    sorted_probability = p[order]
    start = 0
    while start < len(p):
        end = start + 1
        while end < len(p) and sorted_probability[end] == sorted_probability[start]:
            end += 1
        if end - start > 1:
            ranks[order[start:end]] = np.mean(np.arange(start + 1, end + 1, dtype=np.float64))
        start = end
    rank_sum = float(ranks[positive].sum())
    return float((rank_sum - n_positive * (n_positive + 1) / 2.0) / (n_positive * n_negative))


def paired_delong_p(y, a, b):
    """Two-sided paired DeLong test on one aligned pair of OOF scores per patient."""
    y = np.asarray(y)
    p = np.asarray([a, b], dtype=float)
    if y.ndim != 1 or p.shape != (2, len(y)) or not np.isfinite(p).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary outcomes and two aligned finite score vectors")
    pos, neg = p[:, y == 1], p[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    if min(m, n) < 2:
        raise ValueError("DeLong requires at least two patients per class")
    placements = (pos[:, :, None] > neg[:, None, :]).astype(float)
    placements += 0.5 * (pos[:, :, None] == neg[:, None, :])
    covariance = np.cov(placements.mean(axis=2)) / m + np.cov(placements.mean(axis=1)) / n
    diff = placements[0].mean() - placements[1].mean()
    contrast = np.array([1., -1.])
    variance = float(contrast @ covariance @ contrast)
    if variance < -1e-14:
        raise ValueError("Negative paired variance")
    if variance <= 0:
        return 1.0 if abs(diff) < 1e-14 else float("nan")
    return math.erfc(abs(diff) / math.sqrt(2 * variance))


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    n_positive = int((y == 1).sum())
    if n_positive == 0:
        raise ValueError("Average precision requires a positive class.")
    order = np.argsort(-p, kind="mergesort")
    sorted_target = y[order]
    sorted_probability = p[order]
    true_positive = np.cumsum(sorted_target == 1)
    false_positive = np.cumsum(sorted_target == 0)
    threshold_ends = np.r_[np.flatnonzero(np.diff(sorted_probability)), len(sorted_probability) - 1]
    precision = true_positive[threshold_ends] / np.maximum(
        true_positive[threshold_ends] + false_positive[threshold_ends], 1
    )
    recall = true_positive[threshold_ends] / n_positive
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float | int]:
    clipped = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    target = np.asarray(y, dtype=np.int64)
    return {
        "n": int(len(target)),
        "n_positive": int((target == 1).sum()),
        "n_negative": int((target == 0).sum()),
        "auc": auc(target, clipped),
        "average_precision": average_precision(target, clipped),
        "nll": float(-(target * np.log(clipped) + (1 - target) * np.log(1 - clipped)).mean()),
        "brier": float(np.mean((clipped - target) ** 2)),
    }


def normalize_fold(value: Any) -> str:
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text


def load_prediction(directory: Path, filename: str, endpoint: str) -> tuple[pd.DataFrame, str, str]:
    path = directory / filename
    if not path.is_file():
        raise SystemExit(f"Missing internal OOF prediction file: {path}")
    frame = pd.read_csv(path, dtype={"patient_id": str}).fillna("")
    required = {"patient_id"}
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"{path} missing columns: {sorted(missing)}")
    if "fold" in frame.columns:
        frame["fold"] = frame["fold"].map(normalize_fold)
    config = ENDPOINTS[endpoint]
    probability_column = first_column(frame, config["probability_candidates"], path)
    target_column = first_column(frame, config["target_candidates"], path)
    filter_column = config["filter_column"]
    if filter_column is not None:
        if filter_column not in frame.columns:
            raise SystemExit(f"{path} missing conditional endpoint mask: {filter_column}")
        frame = frame.loc[frame[filter_column].astype(str) == "1"].copy()
    frame["target_for_comparison"] = pd.to_numeric(frame[target_column], errors="raise").astype(int)
    frame["probability_for_comparison"] = pd.to_numeric(frame[probability_column], errors="raise").astype(float)
    if frame["patient_id"].duplicated().any():
        raise SystemExit(f"Duplicate patient IDs after endpoint filtering: {path}")
    return frame, probability_column, target_column


def main() -> int:
    args = parse_args()
    endpoint = str(args.endpoint)
    config = ENDPOINTS[endpoint]
    simple_file = str(args.simple_file or config["default_file"])
    complex_file = str(args.complex_file or config["default_file"])
    simple_dir = Path(args.simple_dir).expanduser().resolve()
    complex_dir = Path(args.complex_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    simple, simple_probability, simple_target = load_prediction(simple_dir, simple_file, endpoint)
    complex_frame, complex_probability, complex_target = load_prediction(complex_dir, complex_file, endpoint)
    keys = ["patient_id"] + (["fold"] if "fold" in simple.columns and "fold" in complex_frame.columns else [])
    aligned = simple[keys + ["target_for_comparison", "probability_for_comparison"]].merge(
        complex_frame[keys + ["target_for_comparison", "probability_for_comparison"]],
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("_simple", "_complex"),
    )
    if set(aligned["_merge"].astype(str)) != {"both"}:
        raise SystemExit(f"Architecture prediction cohorts do not align: {aligned['_merge'].value_counts().to_dict()}")
    if not np.array_equal(
        aligned["target_for_comparison_simple"].to_numpy(dtype=int),
        aligned["target_for_comparison_complex"].to_numpy(dtype=int),
    ):
        raise SystemExit("Target mismatch between architecture prediction files.")

    target = aligned["target_for_comparison_simple"].to_numpy(dtype=int)
    rows = [
        {
            "endpoint": endpoint,
            "architecture": str(args.simple_name),
            "complexity_role": "simple",
            **metrics(target, aligned["probability_for_comparison_simple"].to_numpy(dtype=float)),
            "prediction_file": f"{simple_dir.name}/{simple_file}",
            "probability_column": simple_probability,
            "target_column": simple_target,
        },
        {
            "endpoint": endpoint,
            "architecture": str(args.complex_name),
            "complexity_role": "complex",
            **metrics(target, aligned["probability_for_comparison_complex"].to_numpy(dtype=float)),
            "prediction_file": f"{complex_dir.name}/{complex_file}",
            "probability_column": complex_probability,
            "target_column": complex_target,
        },
    ]
    comparison = pd.DataFrame(rows)
    decimals = int(args.precision_decimals)
    simple_auc = float(comparison.iloc[0]["auc"])
    complex_auc = float(comparison.iloc[1]["auc"])
    simple_rounded = round(simple_auc, decimals)
    complex_rounded = round(complex_auc, decimals)
    if complex_rounded > simple_rounded:
        selected = str(args.complex_name)
        reason = f"higher internal pooled OOF AUC at {decimals}-decimal precision"
    elif simple_rounded > complex_rounded:
        selected = str(args.simple_name)
        reason = f"higher internal pooled OOF AUC at {decimals}-decimal precision"
    else:
        selected = str(args.simple_name)
        reason = f"AUC equal at {decimals}-decimal precision; selected simpler architecture"
    comparison["auc_rounded_for_selection"] = comparison["auc"].round(decimals)
    comparison["selected"] = comparison["architecture"] == selected
    comparison.to_csv(out_dir / f"{endpoint}_internal_architecture_comparison.csv", index=False)

    decision = {
        "endpoint": endpoint,
        "selection_data": "internal pooled out-of-fold predictions only",
        "external_data_read": False,
        "selection_metric": "AUC",
        "paired_delong_p": paired_delong_p(
            target, aligned["probability_for_comparison_simple"], aligned["probability_for_comparison_complex"]
        ),
        "precision_decimals": decimals,
        "simple_architecture": str(args.simple_name),
        "complex_architecture": str(args.complex_name),
        "simple_auc": simple_auc,
        "complex_auc": complex_auc,
        "simple_auc_rounded": simple_rounded,
        "complex_auc_rounded": complex_rounded,
        "selected_architecture": selected,
        "selection_reason": reason,
    }
    (out_dir / f"{endpoint}_architecture_selection.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(comparison.to_string(index=False))
    print(json.dumps(decision, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
