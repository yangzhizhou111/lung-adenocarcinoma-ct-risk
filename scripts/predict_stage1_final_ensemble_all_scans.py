#!/usr/bin/env python3
"""Score every eligible CT scan with the finalized Stage-I visual ensemble.

Internal predictions use each patient's held-out fold checkpoints. External
predictions use the final_train_all checkpoints. This keeps downstream
longitudinal modeling fold-safe at the patient level.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from train_stage1_emv3dcnn_benchmark import TASK2_SETTINGS
from train_stage1_emv3dcnn_benchmark import evaluate as evaluate_emv
from train_stage1_emv3dcnn_benchmark import make_model as make_emv_model
from train_stage1_emv3dcnn_benchmark import materialize_model as materialize_emv_model
from train_stage1_fmcib_image_finetune_recent import evaluate as evaluate_fmcib
from train_stage1_fmcib_image_finetune_recent import make_model as make_fmcib_model
from train_stage1_resnet18_recent import (
    DEFAULT_FOLDS,
    DEFAULT_RAW_PATCHES,
    DEFAULT_SCANS,
    DEFAULT_SPACING,
    resolve_device,
    safe_part,
)


DEFAULT_VISUAL_ENSEMBLE_DIR = "reports/stage1_emv_mixedbest_fmcib_papersmall_b8_simplex001_pure_20260629"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True)
    ap.add_argument("--visual-ensemble-dir", default="")
    ap.add_argument("--scan-manifest", default="")
    ap.add_argument("--folds-csv", default="")
    ap.add_argument("--patch-root", default="")
    ap.add_argument("--native-spacing-csv", default="")
    ap.add_argument("--recent-days", type=int, default=180)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=0, help="Override component batch size when >0.")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    ap.add_argument("--check-only", type=int, choices=[0, 1], default=0, help="Load all checkpoints and exit before prediction.")
    return ap.parse_args()


def read_all_eligible_scan_views(
    scan_path: Path,
    folds_path: Path,
    patch_root: Path,
    spacing_path: Path,
    recent_days: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    scans = pd.read_csv(scan_path, dtype=str).fillna("")
    required = [
        "mrn",
        "patient_id",
        "split",
        "stage1_target",
        "stage1_label",
        "accession",
        "scan_date",
        "timepoint",
        "tau_days",
    ]
    missing = [column for column in required if column not in scans.columns]
    if missing:
        raise SystemExit(f"Scan manifest missing columns: {missing}")
    if scans.duplicated(["patient_id", "accession"]).any():
        raise SystemExit("Scan manifest has duplicate patient/accession rows.")
    scans["tau_days"] = pd.to_numeric(scans["tau_days"], errors="raise").astype(int)
    if (scans["tau_days"] < 0).any():
        raise SystemExit("Scan manifest contains negative tau_days.")

    recent_patients = set(scans.loc[scans["tau_days"].between(0, int(recent_days)), "patient_id"])
    views = scans.loc[scans["patient_id"].isin(recent_patients)].copy()
    views = views.rename(columns={"stage1_target": "target", "stage1_label": "label"})
    views["patch_path"] = views.apply(
        lambda row: str(
            patch_root
            / safe_part(row["mrn"], "missing_mrn")
            / safe_part(row["accession"], "missing_accession")
            / "patch50.npy"
        ),
        axis=1,
    )
    missing_patches = views.loc[~views["patch_path"].map(lambda value: Path(value).is_file())]
    if not missing_patches.empty:
        raise SystemExit(
            "Missing all-scan patches:\n"
            + missing_patches[["patient_id", "accession", "patch_path"]].head(30).to_string(index=False)
        )

    spacing = pd.read_csv(spacing_path, dtype=str).fillna("")
    spacing_required = ["mrn", "accession", "sx_mm", "sy_mm", "sz_mm"]
    missing = [column for column in spacing_required if column not in spacing.columns]
    if missing:
        raise SystemExit(f"Native spacing table missing columns: {missing}")
    spacing = spacing[spacing_required].drop_duplicates(["mrn", "accession"])
    views = views.merge(spacing, on=["mrn", "accession"], how="left", validate="one_to_one")
    for column in ["sx_mm", "sy_mm", "sz_mm"]:
        views[column] = pd.to_numeric(views[column], errors="coerce")
    if views[["sx_mm", "sy_mm", "sz_mm"]].isna().any().any():
        raise SystemExit("All-scan cohort has missing native spacing.")

    folds = pd.read_csv(folds_path, dtype=str).fillna("")
    if folds.duplicated("patient_id").any():
        raise SystemExit("Fold file has duplicate patients.")
    views = views.merge(folds[["patient_id", "fold"]], on="patient_id", how="left", validate="many_to_one")
    internal = views["split"] == "training_internal"
    observed = set(views.loc[internal, "fold"].astype(str))
    if observed != {"0", "1", "2", "3", "4"}:
        raise SystemExit(f"Expected canonical folds 0-4 for internal patients, found {sorted(observed)}")

    views = views.sort_values(["patient_id", "tau_days", "scan_date", "accession"], ascending=[True, False, True, True])
    audit = {
        "scan_manifest": str(scan_path),
        "folds_csv": str(folds_path),
        "patch_root": str(patch_root),
        "native_spacing_csv": str(spacing_path),
        "recent_days": int(recent_days),
        "eligible_patients": int(views["patient_id"].nunique()),
        "scan_rows": int(len(views)),
        "patients_by_split": views.drop_duplicates("patient_id")["split"].value_counts().sort_index().astype(int).to_dict(),
        "scans_by_split": views["split"].value_counts().sort_index().astype(int).to_dict(),
        "sequence_length_counts": views.groupby("patient_id").size().value_counts().sort_index().astype(int).to_dict(),
    }
    return views.reset_index(drop=True), audit


def set_missing(namespace: argparse.Namespace, defaults: dict[str, Any]) -> argparse.Namespace:
    for key, value in defaults.items():
        if not hasattr(namespace, key):
            setattr(namespace, key, value)
    return namespace


def normalize_legacy_emv_args(ns: argparse.Namespace) -> argparse.Namespace:
    """Add inference-time defaults for checkpoints saved by older trainer code."""
    if not hasattr(ns, "backbone"):
        raise SystemExit("Legacy EMV checkpoint is missing required field: backbone")
    defaults: dict[str, Any] = {
        "task": "stage1",
        "batch_size": int(TASK2_SETTINGS[str(ns.backbone)]["paper_batch_size"]),
        "num_workers": 4,
        "patch_vox": 64,
        "patch_spacing_mm": 0.78125,
        "custom_view_crop_voxels": [],
        "input_size_override": 0,
        "dropout": 0.5,
        "size_fusion_mode": "none",
        "size_fusion_hidden_dim": 32,
        "tumor_size_audit": "",
    }
    set_missing(ns, defaults)
    if int(getattr(ns, "batch_size")) <= 0:
        ns.batch_size = int(TASK2_SETTINGS[str(ns.backbone)]["paper_batch_size"])
    return ns


def normalize_legacy_fmcib_args(ns: argparse.Namespace) -> argparse.Namespace:
    """Add inference-time defaults for older FMCIB image checkpoints."""
    defaults: dict[str, Any] = {
        "task": "stage1",
        "fmcib_weights": "",
        "fine_tune_mode": "frozen",
        "unfreeze_last_n": 1,
        "freeze_norm": True,
        "in_dim": 4096,
        "crop_voxels": [64],
        "batch_size": 4,
        "num_workers": 4,
        "patch_vox": 64,
        "patch_spacing_mm": 0.78125,
        "dropout": 0.5,
        "size_fusion_mode": "none",
        "size_fusion_hidden_dim": 32,
        "tumor_size_audit": "",
    }
    return set_missing(ns, defaults)


def load_emv_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, argparse.Namespace]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    ns = normalize_legacy_emv_args(argparse.Namespace(**checkpoint["args"]))
    model = make_emv_model(ns).to(device)
    materialize_emv_model(model, ns, device)
    state = dict(checkpoint["model"])
    # Older visual-only EMV checkpoints stored the final linear layer directly
    # under head.*, before SizeFusionHead introduced head.classifier.*.
    if "head.weight" in state and "head.classifier.weight" not in state:
        state["head.classifier.weight"] = state.pop("head.weight")
    if "head.bias" in state and "head.classifier.bias" not in state:
        state["head.classifier.bias"] = state.pop("head.bias")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, ns


def load_fmcib_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, argparse.Namespace]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    ns = normalize_legacy_fmcib_args(argparse.Namespace(**checkpoint["args"]))
    model = make_fmcib_model(ns, device)
    state = dict(checkpoint["model"])
    # Older multi-crop FMCIB runs used nn.Sequential(LayerNorm, Dropout, Linear)
    # as head.0/head.2. Current visual-only multi-crop runs use SizeFusionHead
    # with the identical operation but named visual_norm/classifier.
    sequential_to_size_fusion = {
        "head.0.weight": "head.visual_norm.weight",
        "head.0.bias": "head.visual_norm.bias",
        "head.2.weight": "head.classifier.weight",
        "head.2.bias": "head.classifier.bias",
    }
    for old_key, new_key in sequential_to_size_fusion.items():
        if old_key in state and new_key not in state:
            state[new_key] = state.pop(old_key)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, ns


def prediction_key(df: pd.DataFrame) -> pd.DataFrame:
    return df[["patient_id", "accession"]].astype(str)


def predict_component(
    component: str,
    run_dir: Path,
    views: pd.DataFrame,
    device: torch.device,
    batch_size_override: int,
    num_workers: int,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for fold in ["0", "1", "2", "3", "4"]:
        subset = views.loc[(views["split"] == "training_internal") & (views["fold"].astype(str) == fold)].copy()
        if subset.empty:
            continue
        checkpoint = run_dir / f"fold_{fold}" / "best.pt"
        if component == "fmcib":
            model, args = load_fmcib_model(checkpoint, device)
            if batch_size_override > 0:
                args.batch_size = int(batch_size_override)
            args.num_workers = int(num_workers)
            pred, _ = evaluate_fmcib(model, subset, args, device)
        else:
            model, args = load_emv_model(checkpoint, device)
            if batch_size_override > 0:
                args.batch_size = int(batch_size_override)
            args.num_workers = int(num_workers)
            pred, _ = evaluate_emv(model, subset, args, device)
        pred["prediction_source"] = f"fold_{fold}"
        frames.append(pred)

    external = views.loc[views["split"] == "validation_BWH"].copy()
    if not external.empty:
        checkpoint = run_dir / "final_train_all" / "best.pt"
        if component == "fmcib":
            model, args = load_fmcib_model(checkpoint, device)
            if batch_size_override > 0:
                args.batch_size = int(batch_size_override)
            args.num_workers = int(num_workers)
            pred, _ = evaluate_fmcib(model, external, args, device)
        else:
            model, args = load_emv_model(checkpoint, device)
            if batch_size_override > 0:
                args.batch_size = int(batch_size_override)
            args.num_workers = int(num_workers)
            pred, _ = evaluate_emv(model, external, args, device)
        pred["prediction_source"] = "final_train_all"
        frames.append(pred)

    out = pd.concat(frames, ignore_index=True)
    if out.duplicated(["patient_id", "accession"]).any():
        raise SystemExit(f"Duplicate scan predictions for component={component}.")
    probability_column = "prob_invasive"
    if probability_column not in out.columns:
        raise SystemExit(f"Component={component} predictions missing {probability_column}.")
    return out[["patient_id", "accession", probability_column, "prediction_source"]].rename(
        columns={probability_column: f"prob_{component}", "prediction_source": f"prediction_source_{component}"}
    )


def check_component_loads(components: dict[str, Path], device: torch.device) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for component, run_dir in components.items():
        for source in [*(f"fold_{fold}" for fold in range(5)), "final_train_all"]:
            checkpoint = run_dir / source / "best.pt"
            if not checkpoint.is_file():
                raise SystemExit(f"Missing checkpoint for {component} {source}: {checkpoint}")
            if component == "fmcib":
                _, ns = load_fmcib_model(checkpoint, device)
            else:
                _, ns = load_emv_model(checkpoint, device)
            rows.append(
                {
                    "component": component,
                    "source": source,
                    "checkpoint": str(checkpoint),
                    "task": str(getattr(ns, "task", "")),
                    "batch_size": int(getattr(ns, "batch_size", 0)),
                    "num_workers": int(getattr(ns, "num_workers", 0)),
                }
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return {"n_checkpoints_loaded": len(rows), "checkpoints": rows}


def main() -> int:
    args = parse_args()
    cohort_root = Path(args.cohort_root).expanduser().resolve()
    visual_dir = (
        Path(args.visual_ensemble_dir).expanduser().resolve()
        if args.visual_ensemble_dir
        else cohort_root / DEFAULT_VISUAL_ENSEMBLE_DIR
    )
    summary_path = visual_dir / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"Missing visual ensemble summary: {summary_path}")
    visual_summary = json.loads(summary_path.read_text())
    components = {name: Path(path).expanduser().resolve() for name, path in visual_summary["components"].items()}
    weights = {name: float(weight) for name, weight in visual_summary["final_simplex_weights"].items()}
    if set(components) != set(weights):
        raise SystemExit(f"Component/weight mismatch: components={sorted(components)}, weights={sorted(weights)}")
    if abs(sum(weights.values()) - 1.0) > 1e-6:
        raise SystemExit(f"Final simplex weights must sum to 1, got {sum(weights.values())}")

    scan_path = Path(args.scan_manifest).expanduser().resolve() if args.scan_manifest else cohort_root / DEFAULT_SCANS
    folds_path = Path(args.folds_csv).expanduser().resolve() if args.folds_csv else cohort_root / DEFAULT_FOLDS
    patch_root = Path(args.patch_root).expanduser().resolve() if args.patch_root else cohort_root / DEFAULT_RAW_PATCHES
    spacing_path = Path(args.native_spacing_csv).expanduser().resolve() if args.native_spacing_csv else cohort_root / DEFAULT_SPACING
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    views, audit = read_all_eligible_scan_views(scan_path, folds_path, patch_root, spacing_path, int(args.recent_days))
    device = resolve_device(str(args.device))

    if int(args.check_only):
        check = check_component_loads(components, device)
        check.update(
            {
                "visual_ensemble_dir": str(visual_dir),
                "final_simplex_weights": weights,
                "device": str(device),
            }
        )
        (out_dir / "stage1_final_ensemble_all_scan_checkpoint_check.json").write_text(
            json.dumps(check, indent=2, sort_keys=True) + "\n"
        )
        print(json.dumps(check, indent=2, sort_keys=True))
        return 0

    base_cols = [
        "mrn",
        "patient_id",
        "split",
        "fold",
        "accession",
        "scan_date",
        "timepoint",
        "tau_days",
        "target",
        "label",
    ]
    output = views[base_cols].copy()
    for component, run_dir in components.items():
        print(f"[INFO] scoring component={component} run_dir={run_dir}", flush=True)
        pred = predict_component(component, run_dir, views, device, int(args.batch_size), int(args.num_workers))
        output = output.merge(pred, on=["patient_id", "accession"], how="left", validate="one_to_one")
        prob_col = f"prob_{component}"
        if output[prob_col].isna().any():
            raise SystemExit(f"Missing predictions after merging component={component}.")

    output["prob_selected_ensemble"] = 0.0
    for component, weight in weights.items():
        output["prob_selected_ensemble"] += float(weight) * output[f"prob_{component}"].astype(float)
    output["ensemble_logit"] = np.log(np.clip(output["prob_selected_ensemble"].astype(float), 1e-6, 1 - 1e-6) / np.clip(1 - output["prob_selected_ensemble"].astype(float), 1e-6, 1 - 1e-6))
    output.to_csv(out_dir / "stage1_final_ensemble_all_scan_predictions.csv", index=False)
    audit.update(
        {
            "visual_ensemble_dir": str(visual_dir),
            "component_runs": {name: str(path) for name, path in components.items()},
            "final_simplex_weights": weights,
            "output": str(out_dir / "stage1_final_ensemble_all_scan_predictions.csv"),
        }
    )
    (out_dir / "stage1_final_ensemble_all_scan_predictions_summary.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
