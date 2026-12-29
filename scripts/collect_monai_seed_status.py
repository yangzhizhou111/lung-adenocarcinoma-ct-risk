#!/usr/bin/env python3
"""
Stage 09c: Collect MONAI seed outputs back into the master manifest.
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
    args = ap.parse_args()

    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)
    manifest_path = dirs["metadata"] / "manifest_scan_status.csv"
    report_path = dirs["reports"] / "monai_seed_status.csv"

    if not manifest_path.exists():
        raise SystemExit(f"Missing master manifest: {manifest_path}")

    df = pd.read_csv(manifest_path, dtype=str).fillna("")
    eligible = df[
        (df["scan_found"] == "1")
        & (df["series_selected"] == "1")
        & (df["nifti_created"] == "1")
        & (df["nifti_lps_normalized"] == "1")
        & (df["nifti_qc_pass"] == "1")
        & (df["lobe_mask_ok"] == "1")
    ].copy()

    rows = []
    for idx, row in eligible.iterrows():
        seed_json = Path(str(row["seed_json_path"]))
        cube_mask = Path(str(row["cube_mask_path"]))
        ok = seed_json.exists() and cube_mask.exists()
        rows.append(
            {
                "mrn": str(row["mrn"]),
                "accession": str(row["original_accession"]),
                "status": "ok" if ok else "missing",
                "seed_json_path": str(seed_json),
                "cube_mask_path": str(cube_mask),
            }
        )

    report_df = pd.DataFrame(rows)
    report_df.to_csv(report_path, index=False)
    print(f"[OK] eligible lobe-mask scans: {len(eligible)}")
    print(f"[OK] seed-present scans: {int((report_df['status'] == 'ok').sum()) if not report_df.empty else 0}")
    print(f"[OK] seed-missing scans: {int((report_df['status'] != 'ok').sum()) if not report_df.empty else 0}")
    print(f"[OK] wrote: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
