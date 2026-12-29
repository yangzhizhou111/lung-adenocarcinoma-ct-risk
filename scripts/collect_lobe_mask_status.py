#!/usr/bin/env python3
"""
Stage 08c: Collect canonical lobe-mask outputs back into the master manifest.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs


def ensure_lobe_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "lobe_mask_ok" not in out.columns:
        out["lobe_mask_ok"] = "0"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True, help="Cohort output root.")
    args = ap.parse_args()

    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)
    manifest_path = dirs["metadata"] / "manifest_scan_status.csv"
    report_path = dirs["reports"] / "lobe_mask_status.csv"

    if not manifest_path.exists():
        raise SystemExit(f"Missing master manifest: {manifest_path}")

    df = pd.read_csv(manifest_path, dtype=str).fillna("")
    df = ensure_lobe_columns(df)

    eligible = df[
        (df["scan_found"] == "1")
        & (df["series_selected"] == "1")
        & (df["nifti_created"] == "1")
        & (df["nifti_lps_normalized"] == "1")
        & (df["nifti_qc_pass"] == "1")
    ].copy()

    rows: list[dict[str, object]] = []
    for idx, row in eligible.iterrows():
        mask_path = Path(str(row["lobe_mask_path"]))
        ok = mask_path.exists()
        df.at[idx, "lobe_mask_ok"] = "1" if ok else "0"
        rows.append(
            {
                "mrn": str(row["mrn"]),
                "accession": str(row["original_accession"]),
                "status": "ok" if ok else "missing",
                "lobe_mask_path": str(mask_path),
            }
        )

    df.to_csv(manifest_path, index=False)
    pd.DataFrame(rows).to_csv(report_path, index=False)

    report_df = pd.DataFrame(rows)
    print(f"[OK] eligible QC-passed scans: {len(eligible)}")
    print(f"[OK] lobe-mask-present scans: {int((report_df['status'] == 'ok').sum()) if not report_df.empty else 0}")
    print(f"[OK] lobe-mask-missing scans: {int((report_df['status'] != 'ok').sum()) if not report_df.empty else 0}")
    print(f"[OK] updated: {manifest_path}")
    print(f"[OK] wrote: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
