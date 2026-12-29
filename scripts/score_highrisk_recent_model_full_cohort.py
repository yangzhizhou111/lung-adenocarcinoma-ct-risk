#!/usr/bin/env python3
"""Score a recent-scan EMV/FMCIB checkpoint over all classifiable patients.

For conditional Stage-II models this creates full-cohort prediction files needed
for cascade end-to-end high-risk evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

import train_stage1_emv3dcnn_benchmark as emv
import train_stage1_fmcib_image_finetune_recent as fmcib


KNOWN_RISK_GROUPS = {"MIA_AIS", "low_risk_invasive", "high_risk_invasive"}
LABEL_COLUMNS = [
    "patient_id",
    "mrn",
    "stage1_target",
    "stage1_label",
    "stage2_loss_mask",
    "stage2_target",
    "stage2_label",
    "risk_group",
    "split",
    "fold",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model-kind", choices=["emv", "fmcib"], required=True)
    ap.add_argument("--out-prefix", default="", help="Default: <run_dir>/{internal_oof_full,external_full}_predictions.csv")
    ap.add_argument("--recent-days", type=int, default=180)
    ap.add_argument("--batch-size", type=int, default=0, help="Override checkpoint batch size if >0")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", choices=["cuda", "cpu", "auto"], default="auto")
    return ap.parse_args()


def checkpoint_args(path: Path) -> argparse.Namespace:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return argparse.Namespace(**checkpoint["args"])


def probability_column(ns: argparse.Namespace, model_kind: str) -> str:
    return emv.probability_column(ns) if model_kind == "emv" else fmcib.probability_column(ns)


def load_model(path: Path, ns: argparse.Namespace, model_kind: str, device: torch.device) -> torch.nn.Module:
    if model_kind == "emv":
        return emv.load_model(path, ns, device)
    return fmcib.load_model(path, device)


def evaluate(model: torch.nn.Module, frame: pd.DataFrame, ns: argparse.Namespace, model_kind: str, device: torch.device) -> pd.DataFrame:
    if model_kind == "emv":
        predictions, _metrics = emv.evaluate(model, frame, ns, device)
    else:
        predictions, _metrics = fmcib.evaluate(model, frame, ns, device)
    label_cols = [col for col in LABEL_COLUMNS if col in frame.columns]
    return predictions.merge(
        frame[label_cols].drop_duplicates("patient_id"),
        on="patient_id",
        how="left",
        suffixes=("", "_source"),
    )


def add_end_to_end_target(recent: pd.DataFrame) -> pd.DataFrame:
    out = recent.rename(columns={"target": "stage1_target", "label": "stage1_label"}).copy()
    out = out.loc[out["risk_group"].astype(str).isin(KNOWN_RISK_GROUPS)].copy()
    out["target"] = (out["risk_group"].astype(str) == "high_risk_invasive").astype(int)
    out["label"] = out["risk_group"].astype(str)
    return out


def internal_score(run_dir: Path, recent: pd.DataFrame, model_kind: str, device: torch.device, batch_size: int, num_workers: int) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for fold in range(5):
        checkpoint = run_dir / f"fold_{fold}" / "best.pt"
        if not checkpoint.is_file():
            raise SystemExit(f"Missing fold checkpoint: {checkpoint}")
        ns = checkpoint_args(checkpoint)
        if batch_size > 0:
            ns.batch_size = int(batch_size)
        ns.num_workers = int(num_workers)
        ns.augment = 0
        fold_values = pd.to_numeric(recent["fold"], errors="coerce")
        frame = recent.loc[(recent["split"] == "training_internal") & (fold_values == fold)].copy()
        if frame.empty:
            raise SystemExit(f"No internal full-cohort rows for fold {fold}.")
        model = load_model(checkpoint, ns, model_kind, device)
        pred = evaluate(model, frame, ns, model_kind, device)
        pred["fold"] = int(fold)
        pred["full_cohort_score_source"] = "canonical_heldout_fold_checkpoint"
        rows.append(pred)
    out = pd.concat(rows, ignore_index=True)
    if out.duplicated("patient_id").any():
        raise SystemExit("Internal full-cohort predictions contain duplicate patient IDs.")
    return out.sort_values(["fold", "patient_id"]).reset_index(drop=True)


def external_score(run_dir: Path, recent: pd.DataFrame, model_kind: str, device: torch.device, batch_size: int, num_workers: int) -> pd.DataFrame:
    checkpoint = run_dir / "final_train_all" / "best.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"Missing final checkpoint: {checkpoint}")
    ns = checkpoint_args(checkpoint)
    if batch_size > 0:
        ns.batch_size = int(batch_size)
    ns.num_workers = int(num_workers)
    ns.augment = 0
    frame = recent.loc[recent["split"] == "validation_BWH"].copy()
    if frame.empty:
        raise SystemExit("No external full-cohort rows.")
    model = load_model(checkpoint, ns, model_kind, device)
    pred = evaluate(model, frame, ns, model_kind, device)
    pred["full_cohort_score_source"] = "final_train_all_checkpoint"
    return pred.sort_values("patient_id").reset_index(drop=True)


def endpoint_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    return emv.metrics(np.asarray(y, dtype=np.int64), np.asarray(p, dtype=np.float64))


def main() -> int:
    args = parse_args()
    cohort_root = Path(args.cohort_root).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"Missing run dir: {run_dir}")
    scan_path = cohort_root / emv.DEFAULT_SCANS
    folds_path = cohort_root / emv.DEFAULT_FOLDS
    patch_root = cohort_root / emv.DEFAULT_RAW_PATCHES
    spacing_path = cohort_root / emv.DEFAULT_SPACING
    recent, audit = emv.read_recent_views(scan_path, folds_path, patch_root, spacing_path, int(args.recent_days))
    recent = add_end_to_end_target(recent)

    device = emv.resolve_device(str(args.device))
    internal = internal_score(run_dir, recent, str(args.model_kind), device, int(args.batch_size), int(args.num_workers))
    external = external_score(run_dir, recent, str(args.model_kind), device, int(args.batch_size), int(args.num_workers))

    out_prefix = Path(args.out_prefix).expanduser().resolve() if args.out_prefix else run_dir
    if out_prefix.suffix:
        internal_path = out_prefix.with_name(out_prefix.name + "_internal_oof_full_predictions.csv")
        external_path = out_prefix.with_name(out_prefix.name + "_external_full_predictions.csv")
    else:
        internal_path = out_prefix / "internal_oof_full_predictions.csv"
        external_path = out_prefix / "external_full_predictions.csv"
    internal_path.parent.mkdir(parents=True, exist_ok=True)
    external_path.parent.mkdir(parents=True, exist_ok=True)
    internal.to_csv(internal_path, index=False)
    external.to_csv(external_path, index=False)

    prob_col = probability_column(checkpoint_args(run_dir / "final_train_all" / "best.pt"), str(args.model_kind))
    report = {
        "run_dir": str(run_dir),
        "model_kind": str(args.model_kind),
        "probability_column": prob_col,
        "target": "end_to_end_high_risk_target used only for full-cohort cascade evaluation",
        "internal_file": str(internal_path),
        "external_file": str(external_path),
        "internal_n": int(len(internal)),
        "external_n": int(len(external)),
        "internal_full_target_metrics": endpoint_metrics(internal["target"].astype(int).to_numpy(), internal[prob_col].astype(float).to_numpy()),
        "external_full_target_metrics": endpoint_metrics(external["target"].astype(int).to_numpy(), external[prob_col].astype(float).to_numpy()),
        "cohort_audit": {k: audit.get(k) for k in ["eligible_patients", "patients_by_split"] if k in audit},
    }
    report_path = internal_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
