#!/usr/bin/env python3
"""Build patch extraction jobs from the finalized reviewed scan list."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs


DEFAULT_PATCH_SUBDIR = "final_roi50_1mm"
JOB_COLUMNS = [
    "mrn",
    "patient_id",
    "accession",
    "original_scan_date",
    "original_timepoint",
    "split",
    "MIA",
    "PathologicT",
    "reviewed_lesion_lobe",
    "reviewed_contrast_status",
    "nifti_path",
    "seed_json_path",
    "cube_mask_path",
    "patch_dir",
    "patch_path",
    "patch_meta_path",
]


def first_existing_col(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise SystemExit(f"Missing required {label} column. Tried: {', '.join(candidates)}")


def optional_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def safe_part(value: object, fallback: str) -> str:
    text = str(value or "").strip()
    if not text:
        text = fallback
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("._") or fallback


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True, help="Cohort output root.")
    ap.add_argument(
        "--final-scan-list",
        default="",
        help="Default: <cohort_root>/metadata/final_scan_list.csv",
    )
    ap.add_argument(
        "--out-root",
        default="",
        help=f"Default: <cohort_root>/patches/{DEFAULT_PATCH_SUBDIR}",
    )
    ap.add_argument(
        "--out",
        default="",
        help="Default: <cohort_root>/reports/final_patch_jobs.tsv",
    )
    ap.add_argument(
        "--overwrite-existing",
        type=int,
        default=0,
        help="If 1, emit jobs even when patch50.npy and meta.json already exist.",
    )
    ap.add_argument(
        "--strict-paths",
        type=int,
        default=1,
        help="If 1, fail if any required NIfTI/seed/cube path is missing.",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)
    final_scan_list = resolve_path(args.final_scan_list) if args.final_scan_list else dirs["metadata"] / "final_scan_list.csv"
    out_root = resolve_path(args.out_root) if args.out_root else dirs["patches"] / DEFAULT_PATCH_SUBDIR
    out_path = resolve_path(args.out) if args.out else dirs["reports"] / "final_patch_jobs.tsv"

    if not final_scan_list.exists():
        raise SystemExit(f"Missing final scan list: {final_scan_list}")

    df = pd.read_csv(final_scan_list, dtype=str).fillna("")
    if df.empty:
        raise SystemExit(f"Final scan list is empty: {final_scan_list}")

    mrn_col = first_existing_col(df, ["mrn", "patient_id"], "MRN/patient")
    accession_col = first_existing_col(df, ["original_accession", "accession"], "accession")
    nifti_col = first_existing_col(df, ["nifti_path"], "NIfTI path")
    seed_col = first_existing_col(df, ["seed_json_path"], "seed JSON path")
    cube_col = first_existing_col(df, ["cube_mask_path"], "cube mask path")
    date_col = optional_col(df, ["original_scan_date", "scan_date"])
    timepoint_col = optional_col(df, ["original_timepoint", "timepoint"])
    split_col = optional_col(df, ["split", "cohort_split"])
    lobe_col = optional_col(df, ["reviewed_lesion_lobe", "lesion_lobe"])
    contrast_col = optional_col(df, ["reviewed_contrast_status", "contrast_status"])

    required_path_cols = [nifti_col, seed_col, cube_col]
    if int(args.strict_paths) == 1:
        missing: list[tuple[int, str, str]] = []
        for idx, row in df.iterrows():
            for col in required_path_cols:
                path = Path(str(row[col]))
                if not path.exists():
                    missing.append((int(idx), col, str(path)))
                    if len(missing) >= 20:
                        break
            if len(missing) >= 20:
                break
        if missing:
            sample = "\n".join(f"row={idx} col={col} path={path}" for idx, col, path in missing)
            raise SystemExit(f"Missing required input paths; first problems:\n{sample}")

    rows = []
    existing = 0
    for i, row in df.iterrows():
        mrn = str(row[mrn_col]).strip()
        accession = str(row[accession_col]).strip()
        case_dir = out_root / safe_part(mrn, f"row{i}") / safe_part(accession, f"scan{i}")
        patch_path = case_dir / "patch50.npy"
        meta_path = case_dir / "meta.json"
        patch_complete = patch_path.exists() and meta_path.exists()
        if patch_complete:
            existing += 1
        if patch_complete and int(args.overwrite_existing) != 1:
            continue
        rows.append(
            {
                "mrn": mrn,
                "patient_id": str(row.get("patient_id", mrn)).strip(),
                "accession": accession,
                "original_scan_date": str(row[date_col]).strip() if date_col else "",
                "original_timepoint": str(row[timepoint_col]).strip() if timepoint_col else "",
                "split": str(row[split_col]).strip() if split_col else "",
                "MIA": str(row.get("MIA", "")).strip(),
                "PathologicT": str(row.get("PathologicT", "")).strip(),
                "reviewed_lesion_lobe": str(row[lobe_col]).strip() if lobe_col else "",
                "reviewed_contrast_status": str(row[contrast_col]).strip() if contrast_col else "",
                "nifti_path": str(row[nifti_col]).strip(),
                "seed_json_path": str(row[seed_col]).strip(),
                "cube_mask_path": str(row[cube_col]).strip(),
                "patch_dir": str(case_dir),
                "patch_path": str(patch_path),
                "patch_meta_path": str(meta_path),
            }
        )

    out_df = pd.DataFrame(rows, columns=JOB_COLUMNS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, sep="\t", index=False)

    print(f"[OK] final reviewed scans: {len(df)}")
    print(f"[OK] existing complete patches: {existing}")
    print(f"[OK] jobs written: {len(out_df)}")
    print(f"[OK] out_root: {out_root}")
    print(f"[OK] wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
