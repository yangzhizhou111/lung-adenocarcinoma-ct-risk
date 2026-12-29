#!/usr/bin/env python3
"""Run the locked hybrid cascade directly from its portable model package.

The command reads one case JSON object from stdin by default and writes one
JSON prediction object to stdout. It is compatible with
``CT_CASCADE_INFERENCE_CMD`` in the single-case UI.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import torch

from extract_stage1_tevit_allscan_features import extract_fmcib_features
from fmcib_model_utils import FMCIB_ARCHITECTURE_ONLY
from predict_stage1_final_ensemble_all_scans import (
    load_emv_model,
    normalize_legacy_fmcib_args,
)
from train_stage1_emv3dcnn_benchmark import emv_input_from_patch
from train_stage1_fmcib_image_finetune_recent import (
    fmcib_multicrop_input_from_raw_hu,
    make_model as make_fmcib_model,
)
from train_stage1_tevit_from_allscan_features import (
    FeatureStandardizer,
    FeatureTeViT,
    TeViTConfig,
)
from validate_final_model_package import COMPONENT_ORDER, sha256_file, validate_package


SLOT_ORDER = ("preop", "earlier1", "earlier2")
_VISUAL_MODEL_CACHE: dict[tuple[str, str, str], tuple[torch.nn.Module, argparse.Namespace]] = {}
_TRANSFORMER_CACHE: dict[tuple[str, int, str], FeatureTeViT] = {}
_STANDARDIZER_CACHE: dict[str, FeatureStandardizer] = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument("--case-json", type=Path, help="Read a case from this file instead of stdin.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--skip-checksums", action="store_true")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return torch.device(name)


def package_path(package: Path, artifact: dict[str, Any]) -> Path:
    path = (package / str(artifact["path"])).resolve()
    try:
        path.relative_to(package.resolve())
    except ValueError as exc:
        raise RuntimeError(f"Artifact escapes model package: {artifact['path']}") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_fmcib_package_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, argparse.Namespace]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    args = normalize_legacy_fmcib_args(argparse.Namespace(**checkpoint["args"]))
    # The fine-tuned checkpoint contains the entire trunk. Reconstruct topology
    # without downloading or loading separate pretrained weights.
    args.fmcib_weights = FMCIB_ARCHITECTURE_ONLY
    with contextlib.redirect_stdout(sys.stderr):
        model = make_fmcib_model(args, device)
    state = dict(checkpoint["model"])
    compatibility_names = {
        "head.0.weight": "head.visual_norm.weight",
        "head.0.bias": "head.visual_norm.bias",
        "head.2.weight": "head.classifier.weight",
        "head.2.bias": "head.classifier.bias",
    }
    for old_key, new_key in compatibility_names.items():
        if old_key in state and new_key not in state:
            state[new_key] = state.pop(old_key)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, args


def load_patch(path: Path) -> np.ndarray:
    patch = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    if patch.shape != (1, 64, 64, 64):
        raise ValueError(f"Expected patch shape (1,64,64,64), got {patch.shape}: {path}")
    if not np.isfinite(patch).all():
        raise ValueError(f"Patch contains non-finite values: {path}")
    return patch


def parse_iso_date(value: Any) -> date | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def numeric_tau(slot: dict[str, Any]) -> float | None:
    value = slot.get("tau_days")
    if value in (None, ""):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def case_scans(payload: dict[str, Any]) -> list[dict[str, Any]]:
    patch_paths = {str(key): str(value) for key, value in dict(payload.get("patch_paths_by_scan") or {}).items()}
    slots = dict(payload.get("slots") or {})
    enabled = [str(value) for value in payload.get("enabled_slot_keys") or []]
    order = enabled or [slot for slot in SLOT_ORDER if slot in patch_paths]
    rows: list[dict[str, Any]] = []
    for position, slot_key in enumerate(order):
        path_text = patch_paths.get(slot_key) or str(dict(slots.get(slot_key) or {}).get("patch_path") or "")
        if not path_text:
            continue
        slot = dict(slots.get(slot_key) or {})
        path = Path(path_text).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing patch for {slot_key}: {path}")
        rows.append(
            {
                "slot_key": slot_key,
                "position": position,
                "path": path,
                "tau_days": numeric_tau(slot),
                "scan_date": parse_iso_date(slot.get("scan_date")),
            }
        )
    if not rows:
        raise ValueError("The case contains no generated patch paths.")
    if len(rows) > 3:
        raise ValueError(f"The locked model accepts at most three scans, found {len(rows)}.")

    if all(row["tau_days"] is not None for row in rows):
        rows.sort(key=lambda row: (float(row["tau_days"]), int(row["position"])))
        recent_tau = float(rows[0]["tau_days"])
        for row in rows:
            row["distance_days"] = float(row["tau_days"]) - recent_tau
    elif all(row["scan_date"] is not None for row in rows):
        rows.sort(key=lambda row: (row["scan_date"], -int(row["position"])), reverse=True)
        recent_date = rows[0]["scan_date"]
        for row in rows:
            row["distance_days"] = float((recent_date - row["scan_date"]).days)
    else:
        # Known-case bundles use preop/earlier1/earlier2 order. Refuse an
        # ambiguous arbitrary ordering rather than silently assigning times.
        if [row["slot_key"] for row in rows] != [slot for slot in SLOT_ORDER if slot in patch_paths]:
            raise ValueError("Each scan must provide tau_days or scan_date to establish longitudinal order.")
        for position, row in enumerate(rows):
            if position > 0:
                raise ValueError("Earlier scans require tau_days or scan_date for time-distance encoding.")
            row["distance_days"] = 0.0
    if any(float(row["distance_days"]) < 0 for row in rows):
        raise ValueError("Longitudinal time distances must be nonnegative.")
    return rows


def visual_features_and_logits(
    component: str,
    checkpoint_path: Path,
    patches: list[np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    cache_key = (str(component), str(checkpoint_path.expanduser().resolve()), str(device))
    cached = _VISUAL_MODEL_CACHE.get(cache_key)
    if cached is None:
        if component == "fmcib":
            cached = load_fmcib_package_model(checkpoint_path, device)
        else:
            cached = load_emv_model(checkpoint_path, device)
        _VISUAL_MODEL_CACHE[cache_key] = cached
    model, args = cached
    if component == "fmcib":
        arrays = [
            fmcib_multicrop_input_from_raw_hu(patch, [int(value) for value in args.crop_voxels])
            for patch in patches
        ]
        image = torch.from_numpy(np.stack(arrays).astype(np.float32, copy=False)).to(device)
        with torch.inference_mode():
            features = extract_fmcib_features(model, image)
            logits = model.head(features)
    else:
        arrays = [emv_input_from_patch(patch, str(args.backbone), args) for patch in patches]
        image = torch.from_numpy(np.stack(arrays).astype(np.float32, copy=False)).to(device)
        with torch.inference_mode():
            features = model.extract_features(image)
            logits = model.head(features)
    return (
        features.detach().cpu().numpy().astype(np.float32),
        logits.detach().cpu().numpy().reshape(-1).astype(np.float32),
    )


def load_transformer(path: Path, in_dim: int, device: torch.device) -> FeatureTeViT:
    cache_key = (str(path.expanduser().resolve()), int(in_dim), str(device))
    cached = _TRANSFORMER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = TeViTConfig(**dict(checkpoint["config"]))
    if config.residual_mode != "residual":
        raise ValueError(f"Locked Stage-I transformer is not residual: {path}")
    model = FeatureTeViT(int(in_dim), config).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    _TRANSFORMER_CACHE[cache_key] = model
    return model


def load_standardizer(path: Path) -> FeatureStandardizer:
    cache_key = str(path.expanduser().resolve())
    cached = _STANDARDIZER_CACHE.get(cache_key)
    if cached is None:
        cached = FeatureStandardizer.load(path)
        _STANDARDIZER_CACHE[cache_key] = cached
    return cached


def stage1_component_probability(
    package: Path,
    row: dict[str, Any],
    component: str,
    patches: list[np.ndarray],
    distances_days: np.ndarray,
    max_scans: int,
    time_scale_days: float,
    device: torch.device,
) -> float:
    visual_path = package_path(package, row["visual_encoder"])
    transformer_path = package_path(package, row["residual_longitudinal_transformer"])
    scaler_path = package_path(package, row["feature_standardizer"])
    features, logits = visual_features_and_logits(component, visual_path, patches, device)
    scaler = load_standardizer(scaler_path)
    if scaler.mean is None or scaler.scale is None or features.shape[1] != scaler.mean.shape[0]:
        raise ValueError(f"Feature dimension mismatch for Stage-I {component}")
    transformed = ((features - scaler.mean) / scaler.scale).astype(np.float32)
    x = np.zeros((1, max_scans, transformed.shape[1]), dtype=np.float32)
    time = np.zeros((1, max_scans), dtype=np.float32)
    valid = np.zeros((1, max_scans), dtype=bool)
    n = len(patches)
    x[0, :n] = transformed
    time[0, :n] = distances_days.astype(np.float32) / float(time_scale_days)
    valid[0, :n] = True
    model = load_transformer(transformer_path, transformed.shape[1], device)
    with torch.inference_mode():
        output = model(
            torch.from_numpy(x).to(device),
            torch.from_numpy(time).to(device),
            torch.from_numpy(valid).to(device),
            torch.tensor([float(logits[0])], dtype=torch.float32, device=device),
        )
        return float(torch.sigmoid(output)[0].detach().cpu())


def stage2_component_probability(
    package: Path,
    row: dict[str, Any],
    component: str,
    recent_patch: np.ndarray,
    device: torch.device,
) -> float:
    checkpoint = package_path(package, row["checkpoint"])
    _, logits = visual_features_and_logits(component, checkpoint, [recent_patch], device)
    return float(1.0 / (1.0 + math.exp(-float(logits[0]))))


def score_case(package: Path, payload: dict[str, Any], device: torch.device) -> dict[str, Any]:
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    scans = case_scans(payload)
    patches = [load_patch(row["path"]) for row in scans]
    distances = np.asarray([float(row["distance_days"]) for row in scans], dtype=np.float32)
    stage1_manifest = manifest["stage1"]
    max_scans = int(stage1_manifest.get("max_scans", 3))
    time_scale_days = float(stage1_manifest.get("time_scale_days", 30.33))

    stage1_components: dict[str, float] = {}
    stage2_components: dict[str, float] = {}
    for component in COMPONENT_ORDER:
        stage1_components[component] = stage1_component_probability(
            package,
            stage1_manifest["components"][component],
            component,
            patches,
            distances,
            max_scans,
            time_scale_days,
            device,
        )
        stage2_components[component] = stage2_component_probability(
            package,
            manifest["stage2"]["components"][component],
            component,
            patches[0],
            device,
        )

    prob_invasive = sum(
        float(stage1_manifest["components"][component]["selected_weight"]) * stage1_components[component]
        for component in COMPONENT_ORDER
    )
    prob_conditional = sum(
        float(manifest["stage2"]["components"][component]["selected_weight"]) * stage2_components[component]
        for component in COMPONENT_ORDER
    )
    prob_end_to_end = prob_invasive * prob_conditional
    thresholds = manifest["thresholds"]
    return {
        "status": "complete",
        "message": "Prediction complete using the locked hybrid cascade.",
        "prob_invasive": prob_invasive,
        "prob_high_risk_conditional": prob_conditional,
        "prob_high_risk_end_to_end": prob_end_to_end,
        "outputs": {
            "mia_ais_vs_invasive": {"mia_ais": 1.0 - prob_invasive, "invasive": prob_invasive},
            "high_risk_vs_low_risk_if_invasive": {
                "high_risk": prob_conditional,
                "low_risk": 1.0 - prob_conditional,
            },
            "end_to_end_high_risk": {"high_risk": prob_end_to_end},
        },
        "decisions": {
            "invasive": bool(prob_invasive >= float(thresholds["stage1_invasive"])),
            "high_risk": bool(prob_end_to_end >= float(thresholds["end_to_end_high_risk"])),
        },
        "thresholds": thresholds,
        "component_probabilities": {
            "stage1_longitudinal": stage1_components,
            "stage2_conditional_crosssectional": stage2_components,
        },
        "scan_order": [
            {"slot_key": row["slot_key"], "distance_days": float(row["distance_days"])}
            for row in scans
        ],
        "model_manifest_sha256": sha256_file(package / "manifest.json"),
    }


def main() -> int:
    args = parse_args()
    package = args.model_package.expanduser().resolve()
    if not args.skip_checksums:
        validate_package(package)
    device = resolve_device(str(args.device))
    if args.check_only:
        manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
        for component in COMPONENT_ORDER:
            stage1 = manifest["stage1"]["components"][component]
            visual = package_path(package, stage1["visual_encoder"])
            package_path(package, stage1["residual_longitudinal_transformer"])
            package_path(package, stage1["feature_standardizer"])
            if component == "fmcib":
                load_fmcib_package_model(visual, device)
            else:
                load_emv_model(visual, device)
            stage2 = package_path(package, manifest["stage2"]["components"][component]["checkpoint"])
            if component == "fmcib":
                load_fmcib_package_model(stage2, device)
            else:
                load_emv_model(stage2, device)
        print(json.dumps({"ok": True, "model_package": str(package), "device": str(device)}))
        return 0

    if args.case_json:
        payload = json.loads(args.case_json.read_text(encoding="utf-8"))
    else:
        payload = json.load(sys.stdin)
    result = score_case(package, payload, device)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Final model package inference failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
