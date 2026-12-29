#!/usr/bin/env python3
"""Select complete seed-20260625 component models for one endpoint.

This is a reporting/selection utility for the final consistency pass.  It does
not train models.  It audits that each endpoint has the intended candidate pool:

  - 3D-CNN inception, resnet, vgg
  - FMCIB
  - large geometry: 50.0/37.5/25.0 mm crops, 60^3 grid for 3D-CNN
  - small geometry: 37.5/25.0/12.5 mm crops, 40^3 grid for 3D-CNN
  - seed 20260625

Selection is internal pooled OOF AUC only, with lower pooled OOF NLL as
tie-breaker.  External validation metrics are carried through for reporting
only and are never used for selection.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd


EXPECTED_MODELS = ["inception", "resnet", "vgg", "fmcib"]
EXPECTED_GEOMETRIES = ["large60_50_37p5_25", "small40_37p5_25_12p5"]
TASK2_PAPER_GEOMETRY = {
    "inception": {"crop_mm": [37.5, 25.0, 12.5], "input_size": 40.0},
    "resnet": {"crop_mm": [37.5, 25.0, 12.5], "input_size": 40.0},
    "vgg": {"crop_mm": [50.0, 37.5, 25.0], "input_size": 60.0},
}


ENDPOINTS: dict[str, dict[str, Any]] = {
    "stage1": {
        "label": "stage1_invasiveness",
        "emv_prefixes": [
            "stage1_emv3dcnn_geometrygrid_recent180_seed20260625",
            "stage1_emv3dcnn_task2_recent180_",
            "stage1_emv3dcnn_crops64_48_32_input60_recent180_paperbs_seed20260625_",
            "stage1_emv3dcnn_crops48_32_16_input40_recent180_seed20260625_",
        ],
        "fmcib_prefixes": [
            "stage1_fmcib_cropgrid_b8_seed20260625",
            "stage1_recent180_fmcib_imageft_paper_",
        ],
    },
    "stage2": {
        "label": "conditional_stage2_high_risk",
        "emv_prefixes": [
            "stage2_emv3dcnn_geometrygrid_recent180_seed20260625",
        ],
        "fmcib_prefixes": [
            "stage2_fmcib_cropgrid_b8_seed20260625",
        ],
    },
    "direct": {
        "label": "direct_end_to_end_high_risk",
        "emv_prefixes": [
            "direct_highrisk_emv3dcnn_geometrygrid_recent180_seed20260625",
        ],
        "fmcib_prefixes": [
            "direct_highrisk_fmcib_cropgrid_b8_seed20260625",
        ],
    },
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort-root", required=True)
    ap.add_argument("--endpoint", choices=sorted(ENDPOINTS), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20260625)
    ap.add_argument(
        "--allow-incomplete",
        type=int,
        choices=[0, 1],
        default=0,
        help="Write audit files but do not fail on missing model/geometry cells.",
    )
    return ap.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def listify(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def clean_float_list(values: list[Any]) -> list[float]:
    out: list[float] = []
    for value in values:
        if value == "" or value is None:
            continue
        try:
            out.append(float(value))
        except (TypeError, ValueError):
            continue
    return out


def format_crop(values: list[float]) -> str:
    if not values:
        return ""
    return "|".join(f"{value:.1f}" for value in values)


def infer_seed(run_name: str, args: dict[str, Any]) -> int | None:
    value = args.get("seed")
    if value not in [None, ""]:
        try:
            return int(value)
        except (TypeError, ValueError):
            pass
    match = re.search(r"seed(\d{8})", run_name)
    if match:
        return int(match.group(1))
    return None


def infer_backbone(run_name: str, config: dict[str, Any], family: str) -> str:
    if family == "fmcib":
        return "fmcib"
    value = str(config.get("backbone", "")).strip().lower()
    if value in {"inception", "resnet", "vgg"}:
        return value
    for candidate in ["inception", "resnet", "vgg"]:
        if f"_{candidate}_" in f"_{run_name}_":
            return candidate
    return value or "unknown"


def infer_backbone_from_name(run_name: str) -> str:
    for candidate in ["inception", "resnet", "vgg"]:
        if f"_{candidate}_" in f"_{run_name}_":
            return candidate
    return ""


def infer_crop_mm(run_name: str, config: dict[str, Any], args: dict[str, Any]) -> str:
    crop_mm = clean_float_list(listify(config.get("our_center_crop_mm")))
    if not crop_mm:
        crop_mm = clean_float_list(listify(config.get("crop_mm")))
    if not crop_mm:
        voxels = clean_float_list(listify(config.get("our_center_crop_voxels_at_0p78125mm")))
        if not voxels:
            voxels = clean_float_list(listify(args.get("crop_voxels")))
        if not voxels:
            voxels = clean_float_list(listify(args.get("custom_view_crop_voxels")))
        if voxels:
            spacing = float(args.get("patch_spacing_mm", config.get("patch_spacing_mm", 0.78125)))
            crop_mm = [round(value * spacing, 4) for value in voxels]
    if not crop_mm:
        lower = run_name.lower()
        if "_large" in lower or "crops64_48_32" in lower or "large60" in lower:
            crop_mm = [50.0, 37.5, 25.0]
        elif "_small" in lower or "crops48_32_16" in lower or "small40" in lower:
            crop_mm = [37.5, 25.0, 12.5]
        elif "stage1_emv3dcnn_task2_recent180" in lower:
            backbone = infer_backbone_from_name(run_name)
            crop_mm = TASK2_PAPER_GEOMETRY.get(backbone, {}).get("crop_mm", [])
    return format_crop(crop_mm)


def infer_input_size(run_name: str, config: dict[str, Any], args: dict[str, Any], family: str) -> float | None:
    if family == "fmcib":
        return None
    for key in ["input_size", "input_size_override"]:
        value = config.get(key, args.get(key))
        if value not in [None, "", 0, "0"]:
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    lower = run_name.lower()
    if "input60" in lower or "large60" in lower:
        return 60.0
    if "input40" in lower or "small40" in lower:
        return 40.0
    if "stage1_emv3dcnn_task2_recent180" in lower:
        backbone = infer_backbone_from_name(run_name)
        value = TASK2_PAPER_GEOMETRY.get(backbone, {}).get("input_size")
        if value is not None:
            return float(value)
    return None


def infer_geometry(crop_mm: str, input_size: float | None, family: str) -> str:
    compact = crop_mm.replace(".0", "")
    if compact == "50|37.5|25":
        if family == "fmcib" or (input_size is not None and abs(float(input_size) - 60.0) < 1e-6):
            return "large60_50_37p5_25"
    if compact == "37.5|25|12.5":
        if family == "fmcib" or (input_size is not None and abs(float(input_size) - 40.0) < 1e-6):
            return "small40_37p5_25_12p5"
    return "other"


def external_metrics(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "external_metrics.json"
    return read_json(path) if path.is_file() else {}


def discover_runs(modeling: Path, prefixes: list[str], family: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for prefix in prefixes:
        for run_dir in sorted(modeling.glob(f"{prefix}*")):
            if not run_dir.is_dir() or run_dir in seen:
                continue
            seen.add(run_dir)
            summary_path = run_dir / "cv_summary.json"
            config_path = run_dir / "run_config.json"
            if not summary_path.is_file() or not config_path.is_file():
                continue
            summary = read_json(summary_path)
            config = read_json(config_path)
            cfg_args = config.get("args", {})
            run_name = run_dir.name
            backbone = infer_backbone(run_name, config, family)
            crop_mm = infer_crop_mm(run_name, config, cfg_args)
            input_size = infer_input_size(run_name, config, cfg_args, family)
            ext = external_metrics(run_dir)
            rows.append(
                {
                    "family": family,
                    "model_key": backbone,
                    "backbone": backbone,
                    "geometry_key": infer_geometry(crop_mm, input_size, family),
                    "run": run_name,
                    "run_dir": str(run_dir),
                    "task": config.get("task", cfg_args.get("task", "")),
                    "lr": cfg_args.get("lr", cfg_args.get("head_lr")),
                    "head_lr": cfg_args.get("head_lr", cfg_args.get("lr")),
                    "backbone_lr": cfg_args.get("backbone_lr"),
                    "dropout": cfg_args.get("dropout"),
                    "batch_size": cfg_args.get("batch_size"),
                    "seed": infer_seed(run_name, cfg_args),
                    "crop_mm": crop_mm,
                    "input_size": input_size,
                    "pooled_oof_auc": float(summary["pooled_oof_auc"]),
                    "pooled_oof_nll": float(summary["pooled_oof_nll"]),
                    "mean_cv_auc": float(summary.get("mean_auc", float("nan"))),
                    "median_best_epoch": summary.get("median_best_epoch"),
                    "best_epochs": "|".join(str(x) for x in summary.get("best_epochs", [])),
                    "external_auc": ext.get("auc"),
                    "external_nll": ext.get("nll"),
                    "has_fold_val_predictions": all((run_dir / f"fold_{fold}" / "val_predictions.csv").is_file() for fold in range(5)),
                    "has_external_predictions": (run_dir / "external_predictions.csv").is_file(),
                }
            )
    return pd.DataFrame(rows)


def coverage_table(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_key in EXPECTED_MODELS:
        for geometry_key in EXPECTED_GEOMETRIES:
            sub = df.loc[
                (df["model_key"].astype(str).str.lower() == model_key)
                & (df["geometry_key"] == geometry_key)
                & (df["seed"] == seed)
            ].copy()
            rows.append(
                {
                    "model_key": model_key,
                    "geometry_key": geometry_key,
                    "n_complete_runs": int(len(sub)),
                    "best_pooled_oof_auc": float(sub["pooled_oof_auc"].max()) if len(sub) else math.nan,
                    "best_external_auc_reporting_only": float(sub["external_auc"].max()) if len(sub) and sub["external_auc"].notna().any() else math.nan,
                    "runs": ";".join(sub.sort_values(["pooled_oof_auc", "pooled_oof_nll"], ascending=[False, True])["run"].astype(str).tolist()),
                }
            )
    return pd.DataFrame(rows)


def select_components(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    usable = df.loc[
        df["model_key"].isin(EXPECTED_MODELS)
        & df["geometry_key"].isin(EXPECTED_GEOMETRIES)
        & (df["seed"] == seed)
        & df["has_fold_val_predictions"].astype(bool)
        & df["has_external_predictions"].astype(bool)
    ].copy()
    if usable.empty:
        raise SystemExit("No usable complete seed-20260625 runs after filtering.")
    selected = (
        usable.sort_values(["pooled_oof_auc", "pooled_oof_nll"], ascending=[False, True])
        .groupby("model_key", as_index=False, sort=False)
        .head(1)
        .sort_values("model_key")
        .reset_index(drop=True)
    )
    selected_emv = selected.loc[selected["family"] == "emv"].copy()
    selected_fmcib = selected.loc[selected["family"] == "fmcib"].copy()
    return selected_emv, selected_fmcib


def main() -> int:
    args = parse_args()
    cohort_root = Path(args.cohort_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    modeling = cohort_root / "modeling"
    config = ENDPOINTS[str(args.endpoint)]

    emv = discover_runs(modeling, config["emv_prefixes"], "emv")
    fmcib = discover_runs(modeling, config["fmcib_prefixes"], "fmcib")
    all_runs = pd.concat([emv, fmcib], ignore_index=True, sort=False) if not emv.empty or not fmcib.empty else pd.DataFrame()
    if all_runs.empty:
        raise SystemExit(f"No complete runs found for endpoint={args.endpoint}.")

    sort_cols = ["model_key", "geometry_key", "pooled_oof_auc", "pooled_oof_nll", "run"]
    all_runs = all_runs.sort_values(sort_cols, ascending=[True, True, False, True, True]).reset_index(drop=True)
    cov = coverage_table(all_runs, int(args.seed))

    all_runs.to_csv(out_dir / "all_component_sweep_runs.csv", index=False)
    cov.to_csv(out_dir / "coverage_by_model_geometry.csv", index=False)

    missing = cov.loc[cov["n_complete_runs"] <= 0].copy()
    if len(missing) and not int(args.allow_incomplete):
        (out_dir / "missing_required_cells.csv").write_text(missing.to_csv(index=False))
        raise SystemExit(
            "Incomplete seed-20260625 candidate pool. See "
            f"{out_dir / 'coverage_by_model_geometry.csv'} and {out_dir / 'missing_required_cells.csv'}"
        )

    selected_emv, selected_fmcib = select_components(all_runs, int(args.seed))
    if set(selected_emv["model_key"].astype(str)) != {"inception", "resnet", "vgg"}:
        raise SystemExit(f"Expected selected EMV inception/resnet/vgg, found {selected_emv['model_key'].tolist()}")
    if len(selected_fmcib) != 1:
        raise SystemExit(f"Expected exactly one selected FMCIB run, found {len(selected_fmcib)}")

    selected_emv.to_csv(out_dir / "selected_emv_component_runs.csv", index=False)
    selected_emv[["backbone", "run_dir"]].to_csv(out_dir / "stage1_emv3dcnn_task2_selected_backbones.csv", index=False)
    selected_fmcib.to_csv(out_dir / "selected_fmcib_component_run.csv", index=False)
    (out_dir / "selected_fmcib_run.txt").write_text(str(selected_fmcib.iloc[0]["run"]) + "\n")

    summary = {
        "endpoint": str(args.endpoint),
        "endpoint_label": config["label"],
        "selection_data": "internal pooled OOF predictions only",
        "selection_rule": "within the complete seed-20260625 candidate pool, select the highest pooled OOF AUC per model key; lower pooled OOF NLL tie-breaker",
        "external_used_for_selection": False,
        "expected_models": EXPECTED_MODELS,
        "expected_geometries": EXPECTED_GEOMETRIES,
        "seed": int(args.seed),
        "emv_prefixes": config["emv_prefixes"],
        "fmcib_prefixes": config["fmcib_prefixes"],
        "coverage_complete": bool((cov["n_complete_runs"] > 0).all()),
        "selected_emv": selected_emv[
            ["model_key", "run", "geometry_key", "crop_mm", "input_size", "lr", "pooled_oof_auc", "pooled_oof_nll", "external_auc"]
        ].to_dict(orient="records"),
        "selected_fmcib": selected_fmcib[
            ["model_key", "run", "geometry_key", "crop_mm", "input_size", "lr", "backbone_lr", "pooled_oof_auc", "pooled_oof_nll", "external_auc"]
        ].to_dict(orient="records"),
    }
    (out_dir / "selection_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print("=== Coverage by model and geometry ===")
    print(cov.to_string(index=False))
    print("\n=== Selected EMV components ===")
    print(selected_emv.to_string(index=False))
    print("\n=== Selected FMCIB component ===")
    print(selected_fmcib.to_string(index=False))
    print(f"\nWrote: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
