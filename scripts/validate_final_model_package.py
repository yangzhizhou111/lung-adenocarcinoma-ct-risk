#!/usr/bin/env python3
"""Validate the portable locked-model package, checksums, and lock metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any


COMPONENT_ORDER = ("emv_inception", "emv_resnet", "emv_vgg", "fmcib")
ARTIFACT_KEYS = {
    "stage1": ("visual_encoder", "residual_longitudinal_transformer", "feature_standardizer"),
    "stage2": ("checkpoint",),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument("--lock-file", type=Path)
    parser.add_argument("--out-json", type=Path)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_artifact(package: Path, artifact: dict[str, Any], label: str) -> Path:
    required = {"path", "bytes", "sha256"}
    missing = required - set(artifact)
    if missing:
        raise ValueError(f"{label} missing artifact fields: {sorted(missing)}")
    relative = PurePosixPath(str(artifact["path"]))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} has nonportable path: {relative}")
    path = package.joinpath(*relative.parts)
    if not path.is_file():
        raise ValueError(f"{label} is missing: {path}")
    observed_bytes = path.stat().st_size
    if observed_bytes != int(artifact["bytes"]):
        raise ValueError(f"{label} byte count mismatch: {observed_bytes} != {artifact['bytes']}")
    observed_sha256 = sha256_file(path)
    if observed_sha256 != str(artifact["sha256"]).lower():
        raise ValueError(f"{label} SHA-256 mismatch")
    return path


def lock_thresholds(lock: dict[str, Any]) -> dict[str, float]:
    if "thresholds" in lock:
        return {
            "stage1_invasive": float(lock["thresholds"]["stage1_invasive"]),
            "end_to_end_high_risk": float(lock["thresholds"]["end_to_end_high_risk"]),
        }
    return {
        "stage1_invasive": float(lock["stage1_external_selected"]["threshold"]),
        "end_to_end_high_risk": float(lock["final_external_end_to_end_highrisk"]["threshold"]),
    }


def expected_weights(lock: dict[str, Any], stage: str) -> dict[str, float] | None:
    key = f"{stage}_components"
    if key not in lock:
        return None
    return {
        str(row["component"]): float(row["ensemble_weight"])
        for row in lock[key]
    }


def expected_component_specs(lock: dict[str, Any], stage: str) -> dict[str, dict[str, str]] | None:
    key = f"{stage}_components"
    if key not in lock:
        return None
    return {
        str(row["component"]): {
            "candidate_id": str(row["candidate_id"]),
            "geometry_key": str(row.get("geometry", row.get("geometry_key", ""))),
        }
        for row in lock[key]
    }


def validate_package(package: Path, lock_file: Path | None = None) -> dict[str, Any]:
    package = package.expanduser().resolve()
    manifest_path = package / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing package manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("package_name") != "final_hybrid_cascade_model":
        raise ValueError("Unexpected package_name in manifest.json")
    if manifest.get("end_to_end_formula") not in {
        "prob_invasive * prob_high_risk_conditional",
        "P(invasive) * P(high-risk | invasive)",
    }:
        raise ValueError("Unexpected end-to-end formula")

    artifact_count = 0
    referenced_artifacts: set[Path] = set()
    observed_weights: dict[str, dict[str, float]] = {}
    for manifest_key, stage_name in (("stage1", "stage1"), ("stage2", "stage2")):
        stage = manifest.get(manifest_key)
        if not isinstance(stage, dict) or not isinstance(stage.get("components"), dict):
            raise ValueError(f"Missing {manifest_key}.components")
        components = stage["components"]
        if tuple(components) != COMPONENT_ORDER and set(components) != set(COMPONENT_ORDER):
            raise ValueError(f"{manifest_key} components do not match {COMPONENT_ORDER}: {sorted(components)}")
        observed_weights[stage_name] = {}
        for component in COMPONENT_ORDER:
            row = components[component]
            if str(row.get("component")) != component:
                raise ValueError(f"{manifest_key}/{component} component label mismatch")
            weight = float(row["selected_weight"])
            if weight < 0 or weight > 1:
                raise ValueError(f"{manifest_key}/{component} invalid weight: {weight}")
            observed_weights[stage_name][component] = weight
            for artifact_key in ARTIFACT_KEYS[stage_name]:
                artifact = row.get(artifact_key)
                if not isinstance(artifact, dict):
                    raise ValueError(f"{manifest_key}/{component} missing {artifact_key}")
                referenced_artifacts.add(
                    resolve_artifact(package, artifact, f"{manifest_key}/{component}/{artifact_key}")
                )
                artifact_count += 1
        weight_sum = sum(observed_weights[stage_name].values())
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(f"{manifest_key} weights sum to {weight_sum}, not 1")

    thresholds_path = package / "thresholds.json"
    if not thresholds_path.is_file():
        raise ValueError(f"Missing thresholds: {thresholds_path}")
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
    for key in ("stage1_invasive", "end_to_end_high_risk"):
        if key not in thresholds or not 0 <= float(thresholds[key]) <= 1:
            raise ValueError(f"Invalid threshold: {key}")
        if abs(float(manifest["thresholds"][key]) - float(thresholds[key])) > 1e-12:
            raise ValueError(f"Manifest/thresholds.json mismatch for {key}")

    resolved_lock = lock_file.expanduser().resolve() if lock_file else package / "FinalModelLock.json"
    if not resolved_lock.is_file():
        raise ValueError(f"Missing final model lock: {resolved_lock}")
    lock = json.loads(resolved_lock.read_text(encoding="utf-8"))
    for key, value in lock_thresholds(lock).items():
        if abs(float(thresholds[key]) - value) > 1e-6:
            raise ValueError(f"Locked threshold mismatch for {key}")
    for stage_name in ("stage1", "stage2"):
        expected = expected_weights(lock, stage_name)
        if expected is None:
            continue
        for component in COMPONENT_ORDER:
            if abs(expected[component] - observed_weights[stage_name][component]) > 1e-6:
                raise ValueError(f"Locked weight mismatch for {stage_name}/{component}")
        specs = expected_component_specs(lock, stage_name)
        if specs is not None:
            manifest_key = "stage1" if stage_name == "stage1" else "stage2"
            for component in COMPONENT_ORDER:
                observed = manifest[manifest_key]["components"][component]
                expected_spec = specs[component]
                if str(observed.get("candidate_id", "")) != expected_spec["candidate_id"]:
                    raise ValueError(f"Locked candidate mismatch for {stage_name}/{component}")
                if str(observed.get("geometry_key", "")) != expected_spec["geometry_key"]:
                    raise ValueError(f"Locked geometry mismatch for {stage_name}/{component}")

    artifact_suffixes = {".pt", ".pth", ".ckpt", ".npz"}
    package_artifacts = {
        path.resolve()
        for path in package.rglob("*")
        if path.is_file() and path.suffix.lower() in artifact_suffixes
    }
    unreferenced = sorted(path.relative_to(package).as_posix() for path in package_artifacts - referenced_artifacts)
    if unreferenced:
        raise ValueError(f"Unreferenced model artifacts in package: {unreferenced}")

    return {
        "ok": True,
        "package_name": manifest["package_name"],
        "artifact_count": artifact_count,
        "stage1_weights": observed_weights["stage1"],
        "stage2_weights": observed_weights["stage2"],
        "thresholds": {key: float(value) for key, value in thresholds.items()},
    }


def main() -> int:
    args = parse_args()
    summary = validate_package(args.model_package, args.lock_file)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
