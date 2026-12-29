#!/usr/bin/env python3
"""Materialize the locked final cascade model into one canonical package.

This script creates a single deployment/publication artifact directory from the
locked model-selection outputs. It copies the exact final checkpoints and writes
a machine-readable manifest so downstream scoring never has to infer missing
paths from scattered experiment folders.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from train_stage1_tevit_from_allscan_features import FeatureStandardizer, load_candidate_tensor_set


COMPONENT_ORDER = ["emv_inception", "emv_resnet", "emv_vgg", "fmcib"]
DEFAULT_STAGE1_DIR = "reports/stage1_tevit_ensemble_seed0625_residual_lr3em5_trainseed20260625_epoch0fallback_20260704"
DEFAULT_STAGE2_DIR = "reports/stage2_combo_locked_longstage1_crosssectional_stage2_oof_selection_20260705"
DEFAULT_LOCK = "reference/FinalModelLock.json"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort-root", required=True)
    ap.add_argument("--project-root", default=".", help=f"Checkout containing {DEFAULT_LOCK}")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage1-dir", default="")
    ap.add_argument("--stage2-dir", default="")
    ap.add_argument("--lock-file", default="", help="Explicit release-native final model lock JSON.")
    ap.add_argument("--source-feature-dir", default="", help="Canonical Stage-I residual-longitudinal feature directory. Auto-discovered if omitted.")
    ap.add_argument("--max-scans", type=int, default=3)
    ap.add_argument("--time-scale-days", type=float, default=30.33)
    ap.add_argument("--overwrite", action="store_true", help="Replace a package previously created by this script.")
    return ap.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"Missing required CSV: {path}")
    with path.open(newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_file(src: Path, dst: Path, package_root: Path) -> dict[str, Any]:
    if not src.is_file():
        raise SystemExit(f"Missing artifact: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return {
        "path": dst.resolve().relative_to(package_root.resolve()).as_posix(),
        "bytes": int(dst.stat().st_size),
        "sha256": sha256_file(dst),
    }


def resolve_lock_path(project_root: Path, explicit: str) -> Path:
    path = Path(explicit).expanduser().resolve() if explicit else project_root / DEFAULT_LOCK
    if not path.is_file():
        raise SystemExit(f"Missing final model lock: {path}")
    return path


def lock_values(lock: dict[str, Any]) -> tuple[dict[str, float], dict[str, Any], int | None]:
    if "thresholds" in lock:
        thresholds = {
            "stage1_invasive": float(lock["thresholds"]["stage1_invasive"]),
            "end_to_end_high_risk": float(lock["thresholds"]["end_to_end_high_risk"]),
        }
    else:
        thresholds = {
            "stage1_invasive": float(lock["stage1_external_selected"]["threshold"]),
            "end_to_end_high_risk": float(lock["final_external_end_to_end_highrisk"]["threshold"]),
        }
    model = lock.get("model") or lock.get("final_model")
    if not isinstance(model, dict) or "end_to_end_formula" not in model:
        raise SystemExit("Final model lock is missing model.end_to_end_formula")
    candidate_seed = lock.get("candidate_training_seed", lock.get("candidate_seed"))
    return thresholds, model, int(candidate_seed) if candidate_seed is not None else None


def inventory_contains_candidates(feature_dir: Path, candidate_ids: set[str]) -> bool:
    path = feature_dir / "tevit_feature_inventory.csv"
    if not path.is_file() or not (feature_dir / "scan_metadata.csv").is_file():
        return False
    try:
        df = pd.read_csv(path).fillna("")
    except Exception:
        return False
    return "candidate_id" in df.columns and candidate_ids.issubset(set(df["candidate_id"].astype(str)))


def resolve_source_feature_dir(cohort_root: Path, explicit: str, candidate_ids: set[str]) -> Path:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not inventory_contains_candidates(path, candidate_ids):
            raise SystemExit(f"--source-feature-dir does not contain all selected candidates: {path}")
        return path
    candidates = sorted(
        [p.parent for p in (cohort_root / "reports").glob("stage1_tevit_allscan_features*/tevit_feature_inventory.csv")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for path in candidates:
        if inventory_contains_candidates(path, candidate_ids):
            return path
    raise SystemExit("Could not locate canonical Stage-I residual-longitudinal feature directory; pass --source-feature-dir.")


def rebuild_standardizer(
    source_feature_dir: Path,
    candidate_id: str,
    out_path: Path,
    package_root: Path,
    max_scans: int,
    time_scale_days: float,
) -> dict[str, Any]:
    inventory = pd.read_csv(source_feature_dir / "tevit_feature_inventory.csv").fillna("")
    row = inventory.loc[inventory["candidate_id"].astype(str) == str(candidate_id)]
    if len(row) != 1:
        raise SystemExit(f"Expected one source-feature row for {candidate_id}, found {len(row)}")
    tensor_set = load_candidate_tensor_set(source_feature_dir, row.iloc[0], int(max_scans), float(time_scale_days))
    internal_mask = tensor_set.meta["split"].astype(str).to_numpy() == "training_internal"
    if not internal_mask.any():
        raise SystemExit(f"No internal rows available to rebuild standardizer for {candidate_id}")
    scaler = FeatureStandardizer().fit(tensor_set.x[internal_mask], tensor_set.mask[internal_mask])
    scaler.save(out_path)
    return {
        "path": out_path.resolve().relative_to(package_root.resolve()).as_posix(),
        "bytes": int(out_path.stat().st_size),
        "sha256": sha256_file(out_path),
        "rebuilt": True,
    }


def stage2_weights(stage2_dir: Path) -> dict[str, float]:
    combo_path = stage2_dir / "selected_stage2_combination.csv"
    if combo_path.is_file():
        rows = read_csv(combo_path)
        if len(rows) != 1:
            raise SystemExit(f"Expected one selected Stage-II combination row in {combo_path}, found {len(rows)}")
        row = rows[0]
        return {component: float(row[f"weight_{component}"]) for component in COMPONENT_ORDER}
    summary_path = stage2_dir / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        for key in ["selected_stage2_weights", "selected_weights"]:
            value = summary.get(key)
            if isinstance(value, dict) and all(component in value for component in COMPONENT_ORDER):
                return {component: float(value[component]) for component in COMPONENT_ORDER}
    raise SystemExit(f"Could not find selected Stage-II ensemble weights in {stage2_dir}")


def main() -> int:
    args = parse_args()
    cohort_root = Path(args.cohort_root).expanduser().resolve()
    project_root = Path(args.project_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    stage1_dir = Path(args.stage1_dir).expanduser().resolve() if args.stage1_dir else cohort_root / DEFAULT_STAGE1_DIR
    stage2_dir = Path(args.stage2_dir).expanduser().resolve() if args.stage2_dir else cohort_root / DEFAULT_STAGE2_DIR
    lock_path = resolve_lock_path(project_root, str(args.lock_file))
    lock = json.loads(lock_path.read_text())
    thresholds, model_definition, candidate_seed = lock_values(lock)

    marker = out_dir / ".final_model_package"
    if out_dir.exists() and any(out_dir.iterdir()):
        if not marker.is_file():
            raise SystemExit(f"Refusing to replace an unmarked nonempty output directory: {out_dir}")
        if not args.overwrite:
            raise SystemExit(f"Model package already exists; pass --overwrite to rebuild: {out_dir}")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text("Generated by materialize_final_model_package.py\n", encoding="utf-8")
    copy_file(lock_path, out_dir / "FinalModelLock.json", out_dir)

    selected_stage1 = read_csv(stage1_dir / "selected_tevit_stage1_components.csv")
    selected_stage1_by_component = {row["component"]: row for row in selected_stage1}
    missing = [component for component in COMPONENT_ORDER if component not in selected_stage1_by_component]
    if missing:
        raise SystemExit(f"Stage-I selected components missing: {missing}")
    source_feature_dir = resolve_source_feature_dir(
        cohort_root,
        str(args.source_feature_dir),
        {row["candidate_id"] for row in selected_stage1},
    )

    stage1_manifest: dict[str, Any] = {
        "type": "stage1_longitudinal_residual_transformer_ensemble",
        "threshold": thresholds["stage1_invasive"],
        "max_scans": int(args.max_scans),
        "time_scale_days": float(args.time_scale_days),
        "components": {},
    }
    for component in COMPONENT_ORDER:
        row = selected_stage1_by_component[component]
        component_dir = out_dir / "stage1_longitudinal" / "components" / component
        visual_run_dir = Path(row["run_dir"]).expanduser()
        method_dir = Path(row["method_dir"]).expanduser()
        visual_artifact = copy_file(
            visual_run_dir / "final_train_all" / "best.pt",
            component_dir / "visual_encoder_best.pt",
            out_dir,
        )
        transformer_artifact = copy_file(
            method_dir / "final_train_all" / "best.pt",
            component_dir / "residual_longitudinal_transformer_best.pt",
            out_dir,
        )
        scaler_src = method_dir / "final_train_all" / "feature_standardizer.npz"
        scaler_dst = component_dir / "feature_standardizer.npz"
        if scaler_src.is_file():
            scaler_artifact = copy_file(scaler_src, scaler_dst, out_dir)
            scaler_artifact["rebuilt"] = False
        else:
            scaler_artifact = rebuild_standardizer(
                source_feature_dir,
                row["candidate_id"],
                scaler_dst,
                out_dir,
                int(args.max_scans),
                float(args.time_scale_days),
            )
        component_manifest = {
            "component": component,
            "candidate_id": row["candidate_id"],
            "geometry_key": row["geometry_key"],
            "selected_weight": float(row["selected_weight"]),
            "visual_encoder": visual_artifact,
            "residual_longitudinal_transformer": transformer_artifact,
            "feature_standardizer": scaler_artifact,
        }
        (component_dir / "component_manifest.json").write_text(json.dumps(component_manifest, indent=2, sort_keys=True) + "\n")
        stage1_manifest["components"][component] = component_manifest
    (out_dir / "stage1_longitudinal" / "ensemble.json").write_text(json.dumps(stage1_manifest, indent=2, sort_keys=True) + "\n")

    selected_stage2 = read_csv(stage2_dir / "selected_stage2_components.csv")
    selected_stage2_by_component = {row["component"]: row for row in selected_stage2}
    missing = [component for component in COMPONENT_ORDER if component not in selected_stage2_by_component]
    if missing:
        raise SystemExit(f"Stage-II selected components missing: {missing}")
    weights = stage2_weights(stage2_dir)
    stage2_manifest: dict[str, Any] = {
        "type": "stage2_crosssectional_conditional_highrisk_ensemble",
        "components": {},
    }
    for component in COMPONENT_ORDER:
        row = selected_stage2_by_component[component]
        component_dir = out_dir / "stage2_conditional" / "components" / component
        run_dir = Path(row["run_dir"]).expanduser()
        checkpoint_artifact = copy_file(
            run_dir / "final_train_all" / "best.pt",
            component_dir / "conditional_stage2_best.pt",
            out_dir,
        )
        component_manifest = {
            "component": component,
            "candidate_id": row.get("candidate_id", ""),
            "geometry_key": row.get("geometry_key", ""),
            "selected_weight": float(weights[component]),
            "checkpoint": checkpoint_artifact,
        }
        (component_dir / "component_manifest.json").write_text(json.dumps(component_manifest, indent=2, sort_keys=True) + "\n")
        stage2_manifest["components"][component] = component_manifest
    (out_dir / "stage2_conditional" / "ensemble.json").write_text(json.dumps(stage2_manifest, indent=2, sort_keys=True) + "\n")

    (out_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2, sort_keys=True) + "\n")

    manifest = {
        "schema_version": 1,
        "package_name": "final_hybrid_cascade_model",
        "created_from_lock_date": lock.get("lock_date"),
        "candidate_seed": candidate_seed,
        "selection_data": lock.get("selection_data"),
        "external_used_for_selection": lock.get("external_used_for_selection"),
        "stage1": stage1_manifest,
        "stage2": stage2_manifest,
        "thresholds": thresholds,
        "end_to_end_formula": model_definition["end_to_end_formula"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"ok": True, "out_dir": str(out_dir), "manifest": str(out_dir / "manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
