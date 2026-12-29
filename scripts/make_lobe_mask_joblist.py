#!/usr/bin/env python3
"""
Stage 08a: Build a TotalSegmentator lobe-mask job list from the master manifest.

This stage selects scans that are structurally usable for downstream ROI work:
- scan_found == 1
- series_selected == 1
- nifti_created == 1
- nifti_lps_normalized == 1
- nifti_qc_pass == 1

It writes one TSV row per eligible accession:
mrn<TAB>accession<TAB>lobecode<TAB>roi_name<TAB>nifti_path<TAB>lobe_mask_path
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs


LOBE_TO_ROI = {
    "RUL": "lung_upper_lobe_right",
    "RML": "lung_middle_lobe_right",
    "RLL": "lung_lower_lobe_right",
    "LUL": "lung_upper_lobe_left",
    "LLL": "lung_lower_lobe_left",
}

LOBE_SYNONYMS = {
    "RIGHT UPPER LOBE": "RUL",
    "RIGHT MIDDLE LOBE": "RML",
    "RIGHT LOWER LOBE": "RLL",
    "LEFT UPPER LOBE": "LUL",
    "LEFT LOWER LOBE": "LLL",
}


def normalize_lobecode(value: object) -> str:
    text = str(value).strip().upper()
    if not text:
        return ""
    return LOBE_SYNONYMS.get(text, text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True, help="Cohort output root.")
    ap.add_argument(
        "--accession-list",
        default="",
        help="Optional text file containing one accession per line. If provided, only these accessions are considered.",
    )
    ap.add_argument(
        "--only-missing",
        type=int,
        default=1,
        help="If 1, keep only accessions whose canonical lobe_mask_path does not exist yet. Default: 1.",
    )
    ap.add_argument(
        "--out",
        default="",
        help="Optional output TSV path. Default: <cohort_root>/reports/lobe_mask_jobs.tsv",
    )
    args = ap.parse_args()

    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)
    manifest_path = dirs["metadata"] / "manifest_scan_status.csv"
    out_path = resolve_path(args.out) if args.out else (dirs["reports"] / "lobe_mask_jobs.tsv")

    if not manifest_path.exists():
        raise SystemExit(f"Missing master manifest: {manifest_path}")

    df = pd.read_csv(manifest_path, dtype=str).fillna("")
    work = df[
        (df["scan_found"] == "1")
        & (df["series_selected"] == "1")
        & (df["nifti_created"] == "1")
        & (df["nifti_lps_normalized"] == "1")
        & (df["nifti_qc_pass"] == "1")
    ].copy()

    if args.accession_list:
        accession_list_path = resolve_path(args.accession_list)
        with open(accession_list_path) as f:
            accessions = {line.strip() for line in f if line.strip()}
        work = work[work["original_accession"].isin(accessions)].copy()

    work["lobecode"] = work["lesion_lobe"].map(normalize_lobecode)
    work["roi_name"] = work["lobecode"].map(LOBE_TO_ROI).fillna("")
    work = work[work["roi_name"] != ""].copy()

    if int(args.only_missing) == 1:
        work = work[~work["lobe_mask_path"].map(lambda x: Path(str(x)).exists())].copy()

    work = work.sort_values(
        by=["mrn", "original_scan_date", "original_timepoint", "original_accession"],
        ascending=[True, True, True, True],
        na_position="last",
    ).copy()

    out_df = work[
        ["mrn", "original_accession", "lobecode", "roi_name", "nifti_path", "lobe_mask_path"]
    ].rename(columns={"original_accession": "accession"})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, sep="\t", index=False)

    print(f"[OK] eligible QC-passed scans: {len(df[(df['scan_found'] == '1') & (df['series_selected'] == '1') & (df['nifti_created'] == '1') & (df['nifti_lps_normalized'] == '1') & (df['nifti_qc_pass'] == '1')])}")
    print(f"[OK] jobs written: {len(out_df)}")
    print(f"[OK] wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
