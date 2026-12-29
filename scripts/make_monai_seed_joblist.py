#!/usr/bin/env python3
"""
Stage 09a: Build a MONAI seed-detection job list from the master manifest.

Eligibility:
- scan_found == 1
- series_selected == 1
- nifti_created == 1
- nifti_lps_normalized == 1
- nifti_qc_pass == 1
- lobe_mask_ok == 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs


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
        help="If 1, keep only accessions whose seed_json_path does not exist yet. Default: 1.",
    )
    ap.add_argument(
        "--out",
        default="",
        help="Optional output TSV path. Default: <cohort_root>/reports/monai_seed_jobs.tsv",
    )
    args = ap.parse_args()

    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)
    manifest_path = dirs["metadata"] / "manifest_scan_status.csv"
    out_path = resolve_path(args.out) if args.out else (dirs["reports"] / "monai_seed_jobs.tsv")

    if not manifest_path.exists():
        raise SystemExit(f"Missing master manifest: {manifest_path}")

    df = pd.read_csv(manifest_path, dtype=str).fillna("")
    work = df[
        (df["scan_found"] == "1")
        & (df["series_selected"] == "1")
        & (df["nifti_created"] == "1")
        & (df["nifti_lps_normalized"] == "1")
        & (df["nifti_qc_pass"] == "1")
        & (df["lobe_mask_ok"] == "1")
    ].copy()

    if args.accession_list:
        accession_list_path = resolve_path(args.accession_list)
        with open(accession_list_path) as f:
            accessions = {line.strip() for line in f if line.strip()}
        work = work[work["original_accession"].isin(accessions)].copy()

    if int(args.only_missing) == 1:
        work = work[~work["seed_json_path"].map(lambda x: Path(str(x)).exists())].copy()

    out_df = work[
        [
            "mrn",
            "original_accession",
            "nifti_path",
            "lobe_mask_path",
            "seed_json_path",
            "cube_mask_path",
        ]
    ].rename(columns={"original_accession": "accession"})

    out_df = out_df.sort_values(by=["mrn", "accession"]).copy()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, sep="\t", index=False)

    print(f"[OK] eligible lobe-mask scans: {len(work)}")
    print(f"[OK] jobs written: {len(out_df)}")
    print(f"[OK] wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
