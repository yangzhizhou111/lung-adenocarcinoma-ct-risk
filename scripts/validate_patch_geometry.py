#!/usr/bin/env python3
"""Validate patch tensor shape and metadata for a generated patch directory."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs


DEFAULT_PATCH_SUBDIR = "final_roi50_0p781mm_64"


def first_existing_col(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise SystemExit(f"Missing required {label} column. Tried: {', '.join(candidates)}")


def safe_part(value: object, fallback: str) -> str:
    text = str(value or "").strip() or fallback
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("._") or fallback


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True, help="Cohort output root.")
    ap.add_argument("--final-scan-list", default="", help="Default: <cohort_root>/metadata/final_scan_list.csv")
    ap.add_argument("--patch-root", default="", help=f"Default: <cohort_root>/patches/{DEFAULT_PATCH_SUBDIR}")
    ap.add_argument("--out-dir", default="", help="Default: <cohort_root>/reports/<patch_subdir>_geometry")
    ap.add_argument("--expected-shape", type=int, nargs=4, default=(1, 64, 64, 64), metavar=("C", "H", "W", "D"))
    ap.add_argument(
        "--expected-pixdim",
        type=float,
        nargs=3,
        default=(0.78125, 0.78125, 0.78125),
        metavar=("SX", "SY", "SZ"),
    )
    ap.add_argument("--pixdim-atol", type=float, default=1e-6)
    ap.add_argument(
        "--expected-intensity-mode",
        choices=["", "normalized_01", "raw_hu"],
        default="",
        help="Optional required saved-patch intensity mode from metadata.",
    )
    return ap.parse_args()


def load_meta(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def tuple_text(value: object) -> str:
    if isinstance(value, (list, tuple)):
        return "x".join(str(v) for v in value)
    return str(value)


def close_tuple(values: list[float], expected: tuple[float, float, float], atol: float) -> bool:
    if len(values) != len(expected):
        return False
    return all(abs(float(v) - float(e)) <= atol for v, e in zip(values, expected))


def main() -> int:
    args = parse_args()
    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)
    final_scan_list = resolve_path(args.final_scan_list) if args.final_scan_list else dirs["metadata"] / "final_scan_list.csv"
    patch_root = resolve_path(args.patch_root) if args.patch_root else dirs["patches"] / DEFAULT_PATCH_SUBDIR
    out_dir = resolve_path(args.out_dir) if args.out_dir else dirs["reports"] / f"{patch_root.name}_geometry"
    expected_shape = tuple(int(x) for x in args.expected_shape)
    expected_pixdim = tuple(float(x) for x in args.expected_pixdim)

    if not final_scan_list.exists():
        raise SystemExit(f"Missing final scan list: {final_scan_list}")
    df = pd.read_csv(final_scan_list, dtype=str).fillna("")
    mrn_col = first_existing_col(df, ["mrn", "patient_id"], "MRN/patient")
    accession_col = first_existing_col(df, ["original_accession", "accession"], "accession")

    rows: list[dict[str, Any]] = []
    for i, row in df.iterrows():
        mrn = str(row[mrn_col]).strip()
        accession = str(row[accession_col]).strip()
        case_dir = patch_root / safe_part(mrn, f"row{i}") / safe_part(accession, f"scan{i}")
        patch_path = case_dir / "patch50.npy"
        meta_path = case_dir / "meta.json"
        rec: dict[str, Any] = {
            "mrn": mrn,
            "patient_id": str(row.get("patient_id", "")).strip(),
            "accession": accession,
            "patch_path": str(patch_path),
            "patch_meta_path": str(meta_path),
            "patch_exists": int(patch_path.exists()),
            "patch_meta_exists": int(meta_path.exists()),
            "patch_shape": "",
            "meta_shape": "",
            "meta_pixdim_mm": "",
            "meta_roi_size_vox_hwd": "",
            "meta_intensity_mode": "",
            "shape_matches_expected": 0,
            "meta_shape_matches_expected": 0,
            "meta_pixdim_matches_expected": 0,
            "meta_roi_matches_expected": 0,
            "meta_intensity_mode_matches_expected": 0,
            "all_values_finite": 0,
            "ok": 0,
            "error": "",
        }
        try:
            if patch_path.exists():
                arr = np.load(patch_path, mmap_mode="r")
                shape = tuple(int(x) for x in arr.shape)
                rec["patch_shape"] = tuple_text(shape)
                rec["shape_matches_expected"] = int(shape == expected_shape)
                rec["all_values_finite"] = int(np.isfinite(arr).all())
            if meta_path.exists():
                meta = load_meta(meta_path)
                meta_shape = tuple(int(x) for x in meta.get("saved_patch", {}).get("shape_chwd", []))
                meta_pixdim = [float(x) for x in meta.get("pixdim_mm", [])]
                meta_roi = tuple(int(x) for x in meta.get("roi_size_vox_hwd", []))
                rec["meta_shape"] = tuple_text(meta_shape)
                rec["meta_pixdim_mm"] = tuple_text(meta_pixdim)
                rec["meta_roi_size_vox_hwd"] = tuple_text(meta_roi)
                intensity_mode = str(meta.get("normalization", {}).get("mode", "")).strip()
                rec["meta_intensity_mode"] = intensity_mode
                rec["meta_shape_matches_expected"] = int(meta_shape == expected_shape)
                rec["meta_pixdim_matches_expected"] = int(close_tuple(meta_pixdim, expected_pixdim, float(args.pixdim_atol)))
                rec["meta_roi_matches_expected"] = int(meta_roi == expected_shape[1:])
                rec["meta_intensity_mode_matches_expected"] = int(
                    not args.expected_intensity_mode or intensity_mode == str(args.expected_intensity_mode)
                )
            rec["ok"] = int(
                rec["patch_exists"] == 1
                and rec["patch_meta_exists"] == 1
                and rec["shape_matches_expected"] == 1
                and rec["meta_shape_matches_expected"] == 1
                and rec["meta_pixdim_matches_expected"] == 1
                and rec["meta_roi_matches_expected"] == 1
                and rec["meta_intensity_mode_matches_expected"] == 1
                and rec["all_values_finite"] == 1
            )
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}:{str(exc)[:300]}"
        rows.append(rec)

    out_df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "patch_geometry_status.csv"
    summary_json_path = out_dir / "patch_geometry_summary.json"
    summary_md_path = out_dir / "patch_geometry_summary.md"
    out_df.to_csv(status_path, index=False)

    shape_counts = Counter(str(x) for x in out_df["patch_shape"].fillna(""))
    pixdim_counts = Counter(str(x) for x in out_df["meta_pixdim_mm"].fillna(""))
    summary = {
        "final_scan_list": str(final_scan_list),
        "patch_root": str(patch_root),
        "expected_shape_chwd": list(expected_shape),
        "expected_pixdim_mm": list(expected_pixdim),
        "expected_intensity_mode": str(args.expected_intensity_mode),
        "n_scans": int(len(out_df)),
        "patch_exists": int(out_df["patch_exists"].sum()),
        "patch_meta_exists": int(out_df["patch_meta_exists"].sum()),
        "ok": int(out_df["ok"].sum()),
        "not_ok": int(len(out_df) - out_df["ok"].sum()),
        "shape_counts": dict(shape_counts),
        "meta_pixdim_counts": dict(pixdim_counts),
        "n_errors": int((out_df["error"].astype(str) != "").sum()),
    }
    summary_json_path.write_text(json.dumps(summary, indent=2, sort_keys=True))

    lines = [
        f"# Patch Geometry Validation: `{patch_root.name}`",
        "",
        f"- Patch root: `{patch_root}`",
        f"- Expected tensor shape: `{tuple_text(expected_shape)}`",
        f"- Expected pixdim mm: `{tuple_text(expected_pixdim)}`",
        f"- Expected intensity mode: `{args.expected_intensity_mode or '<not enforced>'}`",
        f"- Scans checked: {summary['n_scans']}",
        f"- Complete geometry pass: {summary['ok']}",
        f"- Not OK: {summary['not_ok']}",
        f"- Missing patch files: {summary['n_scans'] - summary['patch_exists']}",
        f"- Missing meta files: {summary['n_scans'] - summary['patch_meta_exists']}",
        f"- Load/meta errors: {summary['n_errors']}",
        "",
        "## Patch Shape Counts",
        "",
        "| shape | n |",
        "| --- | ---: |",
    ]
    for shape, count in sorted(shape_counts.items()):
        lines.append(f"| `{shape or '<missing>'}` | {count} |")
    lines.extend(["", "## Metadata Pixdim Counts", "", "| pixdim_mm | n |", "| --- | ---: |"])
    for pixdim, count in sorted(pixdim_counts.items()):
        lines.append(f"| `{pixdim or '<missing>'}` | {count} |")
    summary_md_path.write_text("\n".join(lines) + "\n")

    print(f"[OK] checked: {len(out_df)}")
    print(f"[OK] geometry pass: {summary['ok']}")
    print(f"[OK] not ok: {summary['not_ok']}")
    print(f"[OK] wrote: {status_path}")
    print(f"[OK] wrote: {summary_json_path}")
    print(f"[OK] wrote: {summary_md_path}")
    return 0 if summary["not_ok"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
