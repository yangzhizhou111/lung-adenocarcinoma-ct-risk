#!/usr/bin/env python3
"""Compare portable-package inference with saved locked-model predictions.

The patch manifest may be the deidentified public manifest or a controlled
equivalent. The expected prediction table must use the same subject key. No
labels are used for this numerical reconstruction check.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from run_final_model_package_inference import resolve_device, score_case
from validate_final_model_package import validate_package


PROBABILITY_COLUMNS = (
    "prob_invasive",
    "prob_high_risk_conditional",
    "prob_high_risk_end_to_end",
)
SLOT_KEYS = ("preop", "earlier1", "earlier2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument("--patch-manifest", type=Path, required=True)
    parser.add_argument("--patch-root", type=Path)
    parser.add_argument("--expected-predictions", type=Path, required=True)
    parser.add_argument("--manifest-id-column", default="subject_id")
    parser.add_argument("--expected-id-column", default="", help="Auto-detect subject_id or patient_id when omitted.")
    parser.add_argument(
        "--id-map",
        type=Path,
        help="Optional controlled map joining expected IDs to deidentified manifest IDs.",
    )
    parser.add_argument("--id-map-manifest-column", default="subject_id")
    parser.add_argument("--id-map-expected-column", default="patient_id")
    parser.add_argument("--split", default="", help="Optional patch-manifest split filter.")
    parser.add_argument("--subject-id", action="append", default=[], help="Limit to one or more IDs; repeat as needed.")
    parser.add_argument("--max-cases", type=int, default=0, help="Deterministic ID-sorted limit; 0 checks every aligned case.")
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--skip-checksums", action="store_true")
    parser.add_argument("--out-csv", type=Path)
    parser.add_argument("--out-json", type=Path)
    return parser.parse_args()


def numeric(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric {label}: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"Non-finite {label}: {value!r}")
    return result


def resolve_expected_id_column(frame: pd.DataFrame, explicit: str) -> str:
    if explicit:
        if explicit not in frame.columns:
            raise ValueError(f"Expected-prediction ID column is missing: {explicit}")
        return explicit
    for candidate in ("subject_id", "patient_id"):
        if candidate in frame.columns:
            return candidate
    raise ValueError("Expected predictions must contain subject_id or patient_id.")


def align_expected_ids(
    expected: pd.DataFrame,
    expected_id_column: str,
    id_map_path: Path | None,
    id_map_manifest_column: str,
    id_map_expected_column: str,
) -> pd.DataFrame:
    """Attach the patch-manifest identifier without exposing it in predictions."""
    aligned = expected.copy()
    if id_map_path is None:
        aligned["_manifest_id"] = aligned[expected_id_column].astype(str)
    else:
        mapping = pd.read_csv(id_map_path.expanduser().resolve(), dtype=str, keep_default_na=False)
        required = {id_map_manifest_column, id_map_expected_column}
        missing = sorted(required - set(mapping.columns))
        if missing:
            raise ValueError(f"Controlled ID map is missing columns: {missing}")
        pairs = mapping[[id_map_expected_column, id_map_manifest_column]].drop_duplicates()
        if pairs[id_map_expected_column].duplicated().any():
            raise ValueError(f"Controlled ID map assigns multiple manifest IDs to {id_map_expected_column}.")
        if pairs[id_map_manifest_column].duplicated().any():
            raise ValueError(f"Controlled ID map assigns multiple expected IDs to {id_map_manifest_column}.")
        lookup = pairs.set_index(id_map_expected_column)[id_map_manifest_column]
        aligned["_manifest_id"] = aligned[expected_id_column].astype(str).map(lookup)
        missing_ids = aligned.loc[aligned["_manifest_id"].isna(), expected_id_column].astype(str).tolist()
        if missing_ids:
            raise ValueError(
                f"Controlled ID map does not cover {len(missing_ids)} expected IDs; "
                f"first examples={missing_ids[:10]}"
            )
    aligned["_manifest_id"] = aligned["_manifest_id"].astype(str)
    if aligned["_manifest_id"].duplicated().any():
        raise ValueError("Expected predictions are not one-to-one after identifier mapping.")
    return aligned


def build_case_payload(rows: pd.DataFrame, patch_root: Path) -> dict[str, Any]:
    if "sequence_index" not in rows.columns or "patch_relpath" not in rows.columns:
        raise ValueError("Patch manifest requires sequence_index and patch_relpath.")
    ordered = rows.assign(_sequence=pd.to_numeric(rows["sequence_index"], errors="raise")).sort_values(
        ["_sequence", "patch_relpath"], kind="stable"
    )
    if len(ordered) < 1 or len(ordered) > 3:
        raise ValueError(f"Locked model requires one to three scans per subject; found {len(ordered)}.")
    expected_indices = list(range(len(ordered)))
    observed_indices = ordered["_sequence"].astype(int).tolist()
    if observed_indices != expected_indices:
        raise ValueError(f"sequence_index must be contiguous from zero; found {observed_indices}.")

    patch_paths: dict[str, str] = {}
    slots: dict[str, dict[str, Any]] = {}
    enabled: list[str] = []
    for slot_key, (_, row) in zip(SLOT_KEYS, ordered.iterrows()):
        path = (patch_root / str(row["patch_relpath"])).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        enabled.append(slot_key)
        patch_paths[slot_key] = str(path)
        tau_value = row.get("days_to_surgery", "")
        if str(tau_value).strip() == "":
            tau_value = row.get("relative_time_days", "")
        slots[slot_key] = {"tau_days": numeric(tau_value, f"{slot_key} time")}
    return {
        "enabled_slot_keys": enabled,
        "patch_paths_by_scan": patch_paths,
        "slots": slots,
    }


def main() -> int:
    args = parse_args()
    package = args.model_package.expanduser().resolve()
    patch_manifest = args.patch_manifest.expanduser().resolve()
    patch_root = (args.patch_root or patch_manifest.parent).expanduser().resolve()
    expected_path = args.expected_predictions.expanduser().resolve()
    if not args.skip_checksums:
        validate_package(package)

    patches = pd.read_csv(patch_manifest, dtype=str, keep_default_na=False)
    expected = pd.read_csv(expected_path, dtype=str, keep_default_na=False)
    manifest_id = str(args.manifest_id_column)
    if manifest_id not in patches.columns:
        raise SystemExit(f"Patch-manifest ID column is missing: {manifest_id}")
    expected_id = resolve_expected_id_column(expected, str(args.expected_id_column))
    missing_probabilities = sorted(set(PROBABILITY_COLUMNS) - set(expected.columns))
    if missing_probabilities:
        raise SystemExit(f"Expected predictions are missing columns: {missing_probabilities}")
    if expected[expected_id].duplicated().any():
        raise SystemExit(f"Expected predictions contain duplicate IDs in {expected_id}.")
    try:
        expected = align_expected_ids(
            expected,
            expected_id,
            args.id_map,
            str(args.id_map_manifest_column),
            str(args.id_map_expected_column),
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.split:
        if "split" not in patches.columns:
            raise SystemExit("--split requires a split column in the patch manifest.")
        patches = patches.loc[patches["split"].astype(str) == str(args.split)].copy()

    available = sorted(set(patches[manifest_id].astype(str)) & set(expected["_manifest_id"].astype(str)))
    requested = [str(value) for value in args.subject_id]
    if requested:
        missing_requested = sorted(set(requested) - set(available))
        if missing_requested:
            raise SystemExit(f"Requested IDs are not aligned between inputs: {missing_requested}")
        available = [value for value in available if value in set(requested)]
    if int(args.max_cases) > 0:
        available = available[: int(args.max_cases)]
    if not available:
        raise SystemExit("No aligned subjects were selected for package parity testing.")

    expected_by_id = expected.set_index("_manifest_id", verify_integrity=True)
    device = resolve_device(str(args.device))
    rows_out: list[dict[str, Any]] = []
    for subject_id in available:
        subject_patches = patches.loc[patches[manifest_id].astype(str) == subject_id].copy()
        payload = build_case_payload(subject_patches, patch_root)
        observed = score_case(package, payload, device)
        reference = expected_by_id.loc[subject_id]
        row_out: dict[str, Any] = {"subject_id": subject_id, "n_scans": len(subject_patches)}
        for column in PROBABILITY_COLUMNS:
            expected_value = numeric(reference[column], f"expected {column}")
            observed_value = numeric(observed[column], f"observed {column}")
            row_out[f"expected_{column}"] = expected_value
            row_out[f"observed_{column}"] = observed_value
            row_out[f"abs_diff_{column}"] = abs(observed_value - expected_value)
        rows_out.append(row_out)

    output = pd.DataFrame(rows_out)
    difference_columns = [f"abs_diff_{column}" for column in PROBABILITY_COLUMNS]
    maximum = float(output[difference_columns].to_numpy().max())
    passed = bool(maximum <= float(args.atol))
    summary = {
        "ok": passed,
        "n_cases": int(len(output)),
        "device": str(device),
        "absolute_tolerance": float(args.atol),
        "maximum_absolute_difference": maximum,
        "probability_columns": list(PROBABILITY_COLUMNS),
        "model_package": str(package),
        "patch_manifest": str(patch_manifest),
        "expected_predictions": str(expected_path),
    }
    if args.out_csv:
        args.out_csv.expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(args.out_csv.expanduser().resolve(), index=False)
    if args.out_json:
        args.out_json.expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        args.out_json.expanduser().resolve().write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
