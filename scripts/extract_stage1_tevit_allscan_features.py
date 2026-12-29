#!/usr/bin/env python3
"""Extract all-scan visual embeddings for TeViT experiments.

This is an experimental longitudinal feature-export script. It keeps the image
models frozen and writes penultimate visual embeddings before the classifier.
Internal patients are scored with their held-out fold checkpoint; external
patients are scored with the final_train_all checkpoint.

For Stage II, features are extracted for the full classifiable end-to-end
high-risk cohort. The longitudinal Stage-II head is trained only on invasive
low/high-risk patients, but cascade evaluation still needs a conditional
Stage-II score for MIA/AIS patients. For direct_high_risk, all classifiable
patients are used to train one end-to-end high-risk model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from predict_stage1_final_ensemble_all_scans import (
    load_emv_model,
    load_fmcib_model,
    normalize_legacy_emv_args,
    normalize_legacy_fmcib_args,
    read_all_eligible_scan_views,
)
from select_seed0625_consistent_components import ENDPOINTS, discover_runs
from select_stage1_combo_by_oof_auc import discover_stage1_candidates
from train_stage1_emv3dcnn_benchmark import emv_input_from_patch, make_loader as make_emv_loader
from train_stage1_fmcib_image_finetune_recent import fmcib_multicrop_input_from_raw_hu, make_loader as make_fmcib_loader
from train_stage1_resnet18_recent import (
    DEFAULT_FOLDS,
    DEFAULT_RAW_PATCHES,
    DEFAULT_SCANS,
    DEFAULT_SPACING,
    resolve_device,
    shift_patch,
)
from fmcib_model_utils import coerce_features


COMPONENT_ORDER = ["emv_inception", "emv_resnet", "emv_vgg", "fmcib"]
KNOWN_RISK_GROUPS = {"MIA_AIS", "low_risk_invasive", "high_risk_invasive"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--endpoint", choices=["stage1", "stage2", "direct_high_risk"], default="stage1")
    ap.add_argument("--seed", type=int, default=20260625)
    ap.add_argument("--scan-manifest", default="")
    ap.add_argument("--folds-csv", default="")
    ap.add_argument("--patch-root", default="")
    ap.add_argument("--native-spacing-csv", default="")
    ap.add_argument("--recent-days", type=int, default=180)
    ap.add_argument("--candidate-mode", choices=["best_lr_per_geometry", "final_locked"], default="best_lr_per_geometry")
    ap.add_argument("--stage1-final-dir", default="")
    ap.add_argument("--stage2-final-dir", default="")
    ap.add_argument(
        "--candidate-ids",
        nargs="*",
        default=[],
        help="Optional candidate_id subset to extract. Use this for TTA on already selected model components only.",
    )
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--append", action="store_true", help="Append explicitly requested candidates to an existing feature inventory.")
    ap.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    ap.add_argument(
        "--checkpoint-source-mode",
        choices=["canonical", "final_train_all_only"],
        default="canonical",
        help="canonical uses held-out fold checkpoints for internal patients and final_train_all for external patients. final_train_all_only scores the requested split(s) with final_train_all only.",
    )
    ap.add_argument(
        "--final-train-all-splits",
        choices=["external", "internal", "all"],
        default="external",
        help="Rows to score when --checkpoint-source-mode final_train_all_only is used.",
    )
    ap.add_argument(
        "--tta-profile",
        choices=[
            "none",
            "identity",
            "rot_m10",
            "rot_p10",
            "shift_x_m4",
            "shift_x_p4",
            "shift_y_m4",
            "shift_y_p4",
            "axial7",
        ],
        default="none",
        help=(
            "Optional deterministic test-time augmentation for feature extraction. "
            "For probability-averaged TTA, run one output directory per single-transform profile: "
            "identity/none, rot_m10, rot_p10, shift_x_m4, shift_x_p4, shift_y_m4, shift_y_p4. "
            "axial7 is a legacy feature-averaging profile and should not be used for final TTA reporting. "
            "No flips, noise, blur, or native-resolution degradation are used."
        ),
    )
    return ap.parse_args()


def normalize_fold(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def canonical_geometry_key(row: pd.Series) -> str:
    value = str(row.get("geometry_key", "")).strip()
    if value:
        return value
    crop = str(row.get("crop_mm", "")).strip()
    grid = str(row.get("input_grid", "")).strip()
    if crop and grid:
        return f"grid{grid}_crop{crop}"
    return "unknown_geometry"


def component_from_model_key(value: str) -> str:
    key = str(value).strip().lower()
    return key if key == "fmcib" else f"emv_{key}"


def discover_seed0625_candidates(
    cohort_root: Path,
    endpoint: str,
    seed: int,
    candidate_mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if endpoint not in ENDPOINTS:
        raise SystemExit(f"Unsupported endpoint: {endpoint}")
    cfg = ENDPOINTS[endpoint]
    modeling = cohort_root / "modeling"
    emv = discover_runs(modeling, cfg["emv_prefixes"], "emv")
    fmcib = discover_runs(modeling, cfg["fmcib_prefixes"], "fmcib")
    all_runs = pd.concat([emv, fmcib], ignore_index=True, sort=False)
    if all_runs.empty:
        raise SystemExit(f"No {endpoint} candidate runs found.")

    usable = all_runs.loc[
        all_runs["model_key"].astype(str).isin(["inception", "resnet", "vgg", "fmcib"])
        & (all_runs["seed"].astype("Int64") == int(seed))
        & all_runs["has_fold_val_predictions"].astype(bool)
        & all_runs["has_external_predictions"].astype(bool)
    ].copy()
    if usable.empty:
        raise SystemExit(f"No usable complete {endpoint} seed-{seed} candidates after filtering.")
    usable["component"] = usable["model_key"].map(component_from_model_key)
    usable = usable.sort_values(
        ["component", "geometry_key", "pooled_oof_auc", "pooled_oof_nll", "run"],
        ascending=[True, True, False, True, True],
    ).reset_index(drop=True)
    usable["candidate_id"] = [
        f"{row.component}__{index:03d}" for index, row in enumerate(usable.itertuples(index=False), start=1)
    ]

    if candidate_mode != "best_lr_per_geometry":
        raise SystemExit(f"{endpoint} TeViT extraction supports --candidate-mode best_lr_per_geometry only.")
    candidates = (
        usable.sort_values(
            ["component", "geometry_key", "pooled_oof_auc", "pooled_oof_nll", "run"],
            ascending=[True, True, False, True, True],
        )
        .groupby(["component", "geometry_key"], as_index=False, sort=False)
        .head(1)
        .reset_index(drop=True)
    )
    counts = candidates.groupby("component").size().to_dict()
    bad = {component: int(counts.get(component, 0)) for component in COMPONENT_ORDER if int(counts.get(component, 0)) != 2}
    if bad:
        raise SystemExit(f"Expected two LR-selected crop/grid candidates per {endpoint} model family, found {bad}.")
    return usable, candidates


def discover_final_locked_candidates(cohort_root: Path, stage1_final_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_path = stage1_final_dir / "selected_stage1_components.csv"
    if not selected_path.is_file():
        raise SystemExit(f"Missing selected Stage-I component table: {selected_path}")
    selected = pd.read_csv(selected_path).fillna("")
    required = {"component", "run"}
    missing = required - set(selected.columns)
    if missing:
        raise SystemExit(f"{selected_path} missing columns: {sorted(missing)}")
    rows: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        component = str(row["component"])
        run = str(row["run"])
        run_dir = cohort_root / "modeling" / run
        if not run_dir.is_dir():
            run_dir = Path(str(row.get("run_dir", ""))).expanduser()
        if not run_dir.is_dir():
            raise SystemExit(f"Could not resolve run_dir for {component}: {run}")
        geometry_key = canonical_geometry_key(row)
        rows.append(
            {
                "component": component,
                "model_key": component.replace("emv_", ""),
                "geometry_key": geometry_key,
                "run": run,
                "run_dir": str(run_dir),
                "candidate_id": f"{component}__{geometry_key}",
            }
        )
    candidates = pd.DataFrame(rows)
    return candidates.copy(), candidates.copy()


def discover_stage2_final_locked_candidates(
    cohort_root: Path, stage2_final_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_path = stage2_final_dir / "selected_stage2_components.csv"
    if not selected_path.is_file():
        raise SystemExit(f"Missing selected Stage-II component table: {selected_path}")
    selected = pd.read_csv(selected_path).fillna("")
    required = {"component", "candidate_id", "geometry_key", "run_dir"}
    missing = required - set(selected.columns)
    if missing:
        raise SystemExit(f"{selected_path} missing columns: {sorted(missing)}")
    rows: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        component = str(row["component"])
        run_dir = Path(str(row["run_dir"])).expanduser()
        if not run_dir.is_dir():
            fallback = cohort_root / "modeling" / run_dir.name
            if fallback.is_dir():
                run_dir = fallback
        if not run_dir.is_dir():
            raise SystemExit(f"Could not resolve locked Stage-II run_dir for {component}: {row['run_dir']}")
        rows.append(
            {
                "component": component,
                "model_key": component.replace("emv_", ""),
                "geometry_key": str(row["geometry_key"]),
                "run": run_dir.name,
                "run_dir": str(run_dir.resolve()),
                "candidate_id": str(row["candidate_id"]),
            }
        )
    candidates = pd.DataFrame(rows)
    components = candidates["component"].astype(str).tolist()
    if sorted(components) != sorted(COMPONENT_ORDER):
        raise SystemExit(f"Locked Stage-II components do not match {COMPONENT_ORDER}: {components}")
    if candidates["candidate_id"].duplicated().any():
        raise SystemExit(f"Duplicate candidate IDs in {selected_path}")
    return candidates.copy(), candidates.copy()


def load_candidates(args: argparse.Namespace, cohort_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if str(args.endpoint) == "direct_high_risk":
        if str(args.candidate_mode) != "best_lr_per_geometry":
            raise SystemExit("Direct high-risk longitudinal extraction requires --candidate-mode best_lr_per_geometry.")
        return discover_seed0625_candidates(cohort_root, "direct", int(args.seed), str(args.candidate_mode))
    if str(args.endpoint) == "stage2":
        if str(args.candidate_mode) == "best_lr_per_geometry":
            return discover_seed0625_candidates(cohort_root, "stage2", int(args.seed), str(args.candidate_mode))
        stage2_final_dir = (
            Path(args.stage2_final_dir).expanduser().resolve()
            if args.stage2_final_dir
            else cohort_root / "reports" / "stage2_combo_locked_longstage1_crosssectional_stage2_oof_selection_20260705"
        )
        return discover_stage2_final_locked_candidates(cohort_root, stage2_final_dir)
    if str(args.candidate_mode) == "best_lr_per_geometry":
        return discover_stage1_candidates(cohort_root, int(args.seed), "best_lr_per_geometry")
    stage1_final_dir = (
        Path(args.stage1_final_dir).expanduser().resolve()
        if args.stage1_final_dir
        else cohort_root / "reports" / "seed0625_consistent_model_pool_20260703" / "stage1_combo_oof_selection"
    )
    return discover_final_locked_candidates(cohort_root, stage1_final_dir)


def prepare_views_for_endpoint(views: pd.DataFrame, endpoint: str) -> pd.DataFrame:
    if str(endpoint) == "stage1":
        return views.copy()
    if str(endpoint) not in {"stage2", "direct_high_risk"}:
        raise SystemExit(f"Unsupported endpoint: {endpoint}")
    required = ["risk_group"]
    if str(endpoint) == "stage2":
        required.extend(["stage2_loss_mask", "stage2_target", "stage2_label"])
    missing = [column for column in required if column not in views.columns]
    if missing:
        raise SystemExit(f"Scan manifest missing {endpoint} endpoint columns: {missing}")
    out = views.loc[views["risk_group"].astype(str).isin(KNOWN_RISK_GROUPS)].copy()
    out = out.rename(columns={"target": "stage1_target", "label": "stage1_label"})
    if "stage2_loss_mask" in out.columns:
        out["stage2_loss_mask"] = out["stage2_loss_mask"].astype(str)
    out["target"] = (out["risk_group"].astype(str) == "high_risk_invasive").astype(int)
    out["label"] = out["risk_group"].astype(str)
    if out.empty or set(out["target"].astype(int).unique()) != {0, 1}:
        raise SystemExit(f"{endpoint} longitudinal extraction requires both end-to-end high-risk classes.")
    return out.reset_index(drop=True)


def selected_views_for_source(views: pd.DataFrame, source: str, final_train_all_splits: str = "external") -> pd.DataFrame:
    if source == "final_train_all":
        if str(final_train_all_splits) == "internal":
            return views.loc[views["split"] == "training_internal"].copy()
        if str(final_train_all_splits) == "all":
            return views.loc[views["split"].isin(["training_internal", "validation_BWH"])].copy()
        return views.loc[views["split"] == "validation_BWH"].copy()
    fold = source.replace("fold_", "")
    return views.loc[
        (views["split"] == "training_internal") & (views["fold"].map(normalize_fold) == fold)
    ].copy()


def checkpoint_sources(mode: str = "canonical") -> list[str]:
    if str(mode) == "final_train_all_only":
        return ["final_train_all"]
    return [*(f"fold_{fold}" for fold in range(5)), "final_train_all"]


def tta_specs(profile: str) -> list[dict[str, Any]]:
    if str(profile) in {"none", "identity"}:
        return [{"name": "identity", "angle_degrees": 0.0, "shift_xyz": (0, 0, 0)}]
    if str(profile) == "rot_m10":
        return [{"name": "rot_m10", "angle_degrees": -10.0, "shift_xyz": (0, 0, 0)}]
    if str(profile) == "rot_p10":
        return [{"name": "rot_p10", "angle_degrees": 10.0, "shift_xyz": (0, 0, 0)}]
    if str(profile) == "shift_x_m4":
        return [{"name": "shift_x_m4", "angle_degrees": 0.0, "shift_xyz": (-4, 0, 0)}]
    if str(profile) == "shift_x_p4":
        return [{"name": "shift_x_p4", "angle_degrees": 0.0, "shift_xyz": (4, 0, 0)}]
    if str(profile) == "shift_y_m4":
        return [{"name": "shift_y_m4", "angle_degrees": 0.0, "shift_xyz": (0, -4, 0)}]
    if str(profile) == "shift_y_p4":
        return [{"name": "shift_y_p4", "angle_degrees": 0.0, "shift_xyz": (0, 4, 0)}]
    if str(profile) == "axial7":
        return [
            {"name": "identity", "angle_degrees": 0.0, "shift_xyz": (0, 0, 0)},
            {"name": "rot_m5", "angle_degrees": -5.0, "shift_xyz": (0, 0, 0)},
            {"name": "rot_p5", "angle_degrees": 5.0, "shift_xyz": (0, 0, 0)},
            {"name": "shift_x_m2", "angle_degrees": 0.0, "shift_xyz": (-2, 0, 0)},
            {"name": "shift_x_p2", "angle_degrees": 0.0, "shift_xyz": (2, 0, 0)},
            {"name": "shift_y_m2", "angle_degrees": 0.0, "shift_xyz": (0, -2, 0)},
            {"name": "shift_y_p2", "angle_degrees": 0.0, "shift_xyz": (0, 2, 0)},
        ]
    raise SystemExit(f"Unsupported TTA profile: {profile}")


def rotate_in_plane_degrees(x: np.ndarray, degrees: float) -> np.ndarray:
    if abs(float(degrees)) < 1e-8:
        return x
    angle = np.deg2rad(float(degrees))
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


def apply_tta_raw_hu(image: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    out = rotate_in_plane_degrees(image, float(spec["angle_degrees"]))
    out = shift_patch(out, tuple(int(value) for value in spec["shift_xyz"]))
    return out.astype(np.float32, copy=False)


class TTARawHUDataset(Dataset):
    def __init__(self, df: pd.DataFrame, args: argparse.Namespace, component: str, spec: dict[str, Any]) -> None:
        self.df = df.reset_index(drop=True)
        self.args = args
        self.component = str(component)
        self.spec = spec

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
        image = apply_tta_raw_hu(image, self.spec)
        if self.component == "fmcib":
            image = fmcib_multicrop_input_from_raw_hu(image, [int(value) for value in self.args.crop_voxels])
        else:
            image = emv_input_from_patch(image, str(self.args.backbone), self.args)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)),
            "target": torch.tensor(float(int(row["target"])), dtype=torch.float32),
            "meta": {
                key: row[key]
                for key in ["mrn", "patient_id", "split", "accession", "scan_date", "timepoint", "tau_days", "target", "label"]
            },
        }


def tta_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "target": torch.stack([item["target"] for item in batch]),
        "meta": [item["meta"] for item in batch],
    }


def make_tta_loader(
    df: pd.DataFrame,
    args: argparse.Namespace,
    component: str,
    spec: dict[str, Any],
) -> DataLoader:
    return DataLoader(
        TTARawHUDataset(df, args, component, spec),
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(args.num_workers) > 0,
        collate_fn=tta_collate,
    )


def extract_emv_batch(model: torch.nn.Module, batch: dict[str, Any], device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    image = batch["image"].to(device, non_blocking=True)
    features = model.extract_features(image)
    logits = model.head(features)
    return features.detach().cpu().numpy().astype(np.float32), logits.detach().cpu().numpy().astype(np.float32)


def extract_fmcib_features(model: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "n_crops"):
        if image.ndim == 5:
            image = image[:, None]
        if image.ndim != 6:
            raise RuntimeError(f"Expected FMCIB multi-crop tensor rank 5 or 6, got {tuple(image.shape)}")
        batch, n_crops = int(image.shape[0]), int(image.shape[1])
        if n_crops != int(model.n_crops):
            raise RuntimeError(f"Expected {model.n_crops} FMCIB crops, got {n_crops}.")
        flat = image.reshape(batch * n_crops, *image.shape[2:])
        feats = coerce_features(model.backbone(flat))
        return feats.reshape(batch, n_crops, -1).reshape(batch, -1)
    return coerce_features(model.backbone(image))


def extract_fmcib_batch(model: torch.nn.Module, batch: dict[str, Any], device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    image = batch["image"].to(device, non_blocking=True)
    features = extract_fmcib_features(model, image)
    logits = model.head(features)
    return features.detach().cpu().numpy().astype(np.float32), logits.detach().cpu().numpy().astype(np.float32)


def empty_output() -> dict[str, list[Any]]:
    return {
        "row_id": [],
        "patient_id": [],
        "accession": [],
        "prediction_source": [],
        "logit": [],
        "prob": [],
        "features": [],
    }


def append_batch(out: dict[str, list[Any]], batch: dict[str, Any], source: str, features: np.ndarray, logits: np.ndarray) -> None:
    probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    for meta, feature, logit, prob in zip(batch["meta"], features, logits, probs):
        patient_id = str(meta["patient_id"])
        accession = str(meta["accession"])
        out["row_id"].append(f"{patient_id}__{accession}")
        out["patient_id"].append(patient_id)
        out["accession"].append(accession)
        out["prediction_source"].append(source)
        out["logit"].append(float(logit))
        out["prob"].append(float(prob))
        out["features"].append(feature.astype(np.float32, copy=False))


def append_arrays(out: dict[str, list[Any]], meta: pd.DataFrame, source: str, features: np.ndarray, logits: np.ndarray) -> None:
    probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    for row, feature, logit, prob in zip(meta.to_dict(orient="records"), features, logits, probs):
        patient_id = str(row["patient_id"])
        accession = str(row["accession"])
        out["row_id"].append(f"{patient_id}__{accession}")
        out["patient_id"].append(patient_id)
        out["accession"].append(accession)
        out["prediction_source"].append(source)
        out["logit"].append(float(logit))
        out["prob"].append(float(prob))
        out["features"].append(feature.astype(np.float32, copy=False))


def collect_pass(
    model: torch.nn.Module,
    loader: DataLoader,
    extractor: Any,
    source: str,
    device: torch.device,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    out = empty_output()
    with torch.no_grad():
        for batch in loader:
            features, logits = extractor(model, batch, device)
            append_batch(out, batch, source, features, logits)
    features_array = np.stack(out.pop("features"), axis=0).astype(np.float32, copy=False)
    meta = pd.DataFrame({key: value for key, value in out.items() if key != "features"})
    logits = meta["logit"].astype(float).to_numpy(dtype=np.float32)
    return meta, features_array, logits


def extract_candidate(
    candidate: pd.Series,
    views: pd.DataFrame,
    out_dir: Path,
    device: torch.device,
    batch_size_override: int,
    num_workers: int,
    tta_profile: str,
    checkpoint_source_mode: str,
    final_train_all_splits: str,
) -> dict[str, Any]:
    component = str(candidate["component"])
    run_dir = Path(str(candidate["run_dir"]))
    candidate_id = str(candidate["candidate_id"])
    out = empty_output()
    feature_dim = None
    specs = tta_specs(str(tta_profile))

    for source in checkpoint_sources(str(checkpoint_source_mode)):
        subset = selected_views_for_source(views, source, str(final_train_all_splits))
        if subset.empty:
            continue
        checkpoint = run_dir / source / "best.pt"
        if not checkpoint.is_file():
            raise SystemExit(f"Missing checkpoint for {candidate_id} {source}: {checkpoint}")

        if component == "fmcib":
            model, ns = load_fmcib_model(checkpoint, device)
            ns = normalize_legacy_fmcib_args(ns)
            if batch_size_override > 0:
                ns.batch_size = int(batch_size_override)
            ns.num_workers = int(num_workers)
            extractor = extract_fmcib_batch
        else:
            model, ns = load_emv_model(checkpoint, device)
            ns = normalize_legacy_emv_args(ns)
            if batch_size_override > 0:
                ns.batch_size = int(batch_size_override)
            ns.num_workers = int(num_workers)
            extractor = extract_emv_batch

        model.eval()
        if len(specs) == 1 and specs[0]["name"] == "identity":
            loader = make_fmcib_loader(subset, ns, False) if component == "fmcib" else make_emv_loader(subset, ns, False)
            meta, features, logits = collect_pass(model, loader, extractor, source, device)
            append_arrays(out, meta, source, features, logits)
            feature_dim = int(features.shape[1])
        else:
            base_meta: pd.DataFrame | None = None
            feature_sum: np.ndarray | None = None
            logit_sum: np.ndarray | None = None
            for spec in specs:
                loader = make_tta_loader(subset, ns, component, spec)
                meta, features, logits = collect_pass(model, loader, extractor, source, device)
                if base_meta is None:
                    base_meta = meta
                    feature_sum = np.zeros_like(features, dtype=np.float32)
                    logit_sum = np.zeros_like(logits, dtype=np.float32)
                elif not np.array_equal(base_meta["row_id"].astype(str).to_numpy(), meta["row_id"].astype(str).to_numpy()):
                    raise SystemExit(f"TTA row-order mismatch for {candidate_id} {source} {spec['name']}")
                feature_sum += features.astype(np.float32, copy=False)
                logit_sum += logits.astype(np.float32, copy=False)
            if base_meta is None or feature_sum is None or logit_sum is None:
                raise RuntimeError(f"No TTA passes collected for {candidate_id} {source}.")
            features = (feature_sum / float(len(specs))).astype(np.float32, copy=False)
            logits = (logit_sum / float(len(specs))).astype(np.float32, copy=False)
            append_arrays(out, base_meta, source, features, logits)
            feature_dim = int(features.shape[1])
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not out["features"]:
        raise SystemExit(f"No features extracted for {candidate_id}.")
    features_array = np.stack(out.pop("features"), axis=0).astype(np.float32, copy=False)
    meta = pd.DataFrame({key: value for key, value in out.items() if key != "features"})
    if meta.duplicated(["patient_id", "accession"]).any():
        raise SystemExit(f"Duplicate extracted scan rows for {candidate_id}.")
    npz_path = out_dir / f"{candidate_id}.features.npz"
    np.savez_compressed(
        npz_path,
        row_id=meta["row_id"].astype(str).to_numpy(),
        features=features_array,
        logits=meta["logit"].astype(float).to_numpy(dtype=np.float32),
        probs=meta["prob"].astype(float).to_numpy(dtype=np.float32),
    )
    meta_path = out_dir / f"{candidate_id}.predictions.csv"
    meta.to_csv(meta_path, index=False)
    return {
        "candidate_id": candidate_id,
        "component": component,
        "model_key": str(candidate.get("model_key", "")),
        "geometry_key": str(candidate.get("geometry_key", "")),
        "run": str(candidate["run"]),
        "run_dir": str(run_dir),
        "feature_dim": int(feature_dim or features_array.shape[1]),
        "n_scan_rows": int(len(meta)),
        "features_npz": str(npz_path),
        "predictions_csv": str(meta_path),
        "tta_profile": str(tta_profile),
        "tta_n": int(len(specs)),
    }


def main() -> int:
    args = parse_args()
    cohort_root = Path(args.cohort_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    scan_path = Path(args.scan_manifest).expanduser().resolve() if args.scan_manifest else cohort_root / DEFAULT_SCANS
    folds_path = Path(args.folds_csv).expanduser().resolve() if args.folds_csv else cohort_root / DEFAULT_FOLDS
    patch_root = Path(args.patch_root).expanduser().resolve() if args.patch_root else cohort_root / DEFAULT_RAW_PATCHES
    spacing_path = Path(args.native_spacing_csv).expanduser().resolve() if args.native_spacing_csv else cohort_root / DEFAULT_SPACING
    views, audit = read_all_eligible_scan_views(scan_path, folds_path, patch_root, spacing_path, int(args.recent_days))
    views["fold"] = views["fold"].map(normalize_fold)
    views = prepare_views_for_endpoint(views, str(args.endpoint))
    views["row_id"] = views["patient_id"].astype(str) + "__" + views["accession"].astype(str)
    scan_metadata_path = out_dir / "scan_metadata.csv"
    if bool(args.append) and scan_metadata_path.is_file():
        existing_metadata = pd.read_csv(scan_metadata_path, dtype=str).fillna("")
        comparison_columns = [
            column
            for column in [
                "row_id",
                "patient_id",
                "accession",
                "split",
                "fold",
                "target",
                "stage2_loss_mask",
                "stage2_target",
                "risk_group",
            ]
            if column in views.columns
        ]
        missing_columns = [column for column in comparison_columns if column not in existing_metadata.columns]
        if missing_columns:
            raise SystemExit(f"Existing scan metadata is missing append-validation columns: {missing_columns}")
        existing_compare = existing_metadata[comparison_columns].astype(str).sort_values("row_id").reset_index(drop=True)
        new_compare = views[comparison_columns].fillna("").astype(str).sort_values("row_id").reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(existing_compare, new_compare, check_dtype=False)
        except AssertionError as exc:
            raise SystemExit(f"Refusing to append because scan metadata changed: {exc}") from exc
    else:
        views.to_csv(scan_metadata_path, index=False)

    all_runs, candidates = load_candidates(args, cohort_root)
    if args.candidate_ids:
        requested = {str(value) for value in args.candidate_ids}
        found = set(all_runs["candidate_id"].astype(str))
        missing = sorted(requested - found)
        if missing:
            raise SystemExit(f"Requested candidate_id values not found for feature extraction: {missing}")
        candidates = all_runs.loc[all_runs["candidate_id"].astype(str).isin(requested)].copy()
        if candidates.empty:
            raise SystemExit("No candidates remain after --candidate-ids filtering.")
    else:
        candidates = candidates.copy()
    candidates["component"] = pd.Categorical(candidates["component"], categories=COMPONENT_ORDER, ordered=True)
    candidates = candidates.sort_values(["component", "geometry_key", "run"]).reset_index(drop=True)
    candidates["component"] = candidates["component"].astype(str)
    inventory_path = out_dir / "tevit_feature_inventory.csv"
    existing_inventory = (
        pd.read_csv(inventory_path).fillna("")
        if bool(args.append) and inventory_path.is_file()
        else pd.DataFrame()
    )
    if not existing_inventory.empty:
        collisions = sorted(
            set(existing_inventory["candidate_id"].astype(str)) & set(candidates["candidate_id"].astype(str))
        )
        if collisions:
            raise SystemExit(f"Refusing to overwrite existing feature candidates during append: {collisions}")

    candidate_path = out_dir / "tevit_feature_candidates.csv"
    existing_candidates = (
        pd.read_csv(candidate_path).fillna("")
        if bool(args.append) and candidate_path.is_file()
        else pd.DataFrame()
    )
    combined_candidates = pd.concat([existing_candidates, candidates], ignore_index=True, sort=False)
    combined_candidates = combined_candidates.drop_duplicates("candidate_id", keep="last")
    combined_candidates.to_csv(candidate_path, index=False)

    discovered_path = out_dir / f"tevit_feature_all_discovered_{args.endpoint}_runs.csv"
    existing_discovered = (
        pd.read_csv(discovered_path).fillna("")
        if bool(args.append) and discovered_path.is_file()
        else pd.DataFrame()
    )
    combined_discovered = pd.concat([existing_discovered, all_runs], ignore_index=True, sort=False)
    combined_discovered = combined_discovered.drop_duplicates("candidate_id", keep="last")
    combined_discovered.to_csv(discovered_path, index=False)

    device = resolve_device(str(args.device))
    rows = []
    for _, candidate in candidates.iterrows():
        print(
            f"[INFO] extracting candidate_id={candidate['candidate_id']} component={candidate['component']} "
            f"run={candidate['run']}",
            flush=True,
        )
        rows.append(
            extract_candidate(
                candidate,
                views,
                out_dir,
                device,
                int(args.batch_size),
                int(args.num_workers),
                str(args.tta_profile),
                str(args.checkpoint_source_mode),
                str(args.final_train_all_splits),
            )
        )

    new_inventory = pd.DataFrame(rows)
    inventory = pd.concat([existing_inventory, new_inventory], ignore_index=True, sort=False)
    inventory.to_csv(inventory_path, index=False)
    summary = {
        "cohort_root": str(cohort_root),
        "endpoint": str(args.endpoint),
        "candidate_mode": str(args.candidate_mode),
        "append": bool(args.append),
        "extracted_candidate_ids": new_inventory["candidate_id"].astype(str).tolist(),
        "inventory_candidate_ids": inventory["candidate_id"].astype(str).tolist(),
        "seed": int(args.seed),
        "feature_definition": "penultimate visual embedding before classifier; image encoders frozen",
        "scan_metadata": str(out_dir / "scan_metadata.csv"),
        "candidate_table": str(out_dir / "tevit_feature_candidates.csv"),
        "feature_inventory": str(out_dir / "tevit_feature_inventory.csv"),
        "tta_profile": str(args.tta_profile),
        "tta_specs": tta_specs(str(args.tta_profile)),
        "checkpoint_source_mode": str(args.checkpoint_source_mode),
        "final_train_all_splits": str(args.final_train_all_splits),
        "audit": audit,
    }
    (out_dir / "tevit_feature_extraction_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
