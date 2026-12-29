#!/usr/bin/env python3
"""Summarize final reviewed ROI patch extraction status."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs


DEFAULT_PATCH_SUBDIR = "final_roi50_1mm"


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
    ap.add_argument("--out-root", default="", help=f"Default: <cohort_root>/patches/{DEFAULT_PATCH_SUBDIR}")
    ap.add_argument("--out", default="", help="Default: <cohort_root>/reports/final_patch_status.csv")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)
    final_scan_list = resolve_path(args.final_scan_list) if args.final_scan_list else dirs["metadata"] / "final_scan_list.csv"
    out_root = resolve_path(args.out_root) if args.out_root else dirs["patches"] / DEFAULT_PATCH_SUBDIR
    out_path = resolve_path(args.out) if args.out else dirs["reports"] / "final_patch_status.csv"

    if not final_scan_list.exists():
        raise SystemExit(f"Missing final scan list: {final_scan_list}")
    df = pd.read_csv(final_scan_list, dtype=str).fillna("")
    mrn_col = first_existing_col(df, ["mrn", "patient_id"], "MRN/patient")
    accession_col = first_existing_col(df, ["original_accession", "accession"], "accession")

    rows = []
    for i, row in df.iterrows():
        mrn = str(row[mrn_col]).strip()
        accession = str(row[accession_col]).strip()
        case_dir = out_root / safe_part(mrn, f"row{i}") / safe_part(accession, f"scan{i}")
        patch_path = case_dir / "patch50.npy"
        meta_path = case_dir / "meta.json"
        rows.append(
            {
                "mrn": mrn,
                "accession": accession,
                "patch_path": str(patch_path),
                "patch_meta_path": str(meta_path),
                "patch_exists": int(patch_path.exists()),
                "patch_meta_exists": int(meta_path.exists()),
                "patch_complete": int(patch_path.exists() and meta_path.exists()),
            }
        )

    out_df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    complete = int(out_df["patch_complete"].sum()) if not out_df.empty else 0
    print(f"[OK] final reviewed scans: {len(out_df)}")
    print(f"[OK] patch_complete: {complete}")
    print(f"[OK] patch_missing: {len(out_df) - complete}")
    print(f"[OK] wrote: {out_path}")
    if len(out_df) - complete:
        print("[INFO] sample missing:")
        sample = out_df[out_df["patch_complete"] == 0].head(20)
        print(sample[["mrn", "accession", "patch_path"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
