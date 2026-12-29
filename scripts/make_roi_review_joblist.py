#!/usr/bin/env python3
"""
Stage 10a: Build a manual ROI review queue from the master manifest.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs


def review_status_from_seed_json(seed_json_path: Path, cube_mask_path: Path) -> tuple[str, bool]:
    seed_present = seed_json_path.exists() and cube_mask_path.exists()

    if seed_json_path.exists():
        try:
            payload = json.loads(seed_json_path.read_text())
        except Exception:
            payload = {}
        review = payload.get("review", {}) if isinstance(payload, dict) else {}
        if isinstance(review, dict):
            status = str(review.get("review_status", "")).strip()
            if status:
                return status, seed_present

    if not seed_present:
        return "pending_missing_seed", False
    return "pending_auto_seed", True


def review_sort_key(status: str) -> tuple[int, str]:
    order = {
        "pending_auto_seed": 0,
        "pending_missing_seed": 1,
        "accepted_existing": 2,
        "manual_click": 3,
        "discarded": 4,
    }
    return (order.get(status, 9), status)


def is_pending_status(status: str) -> bool:
    return status in {"pending_auto_seed", "pending_missing_seed"}


def timepoint_priority(value: str) -> int:
    v = str(value or "").strip().upper()
    order = {
        "CT2": 0,
        "PREOP": 0,
        "PRE-OP": 0,
        "CT1": 1,
        "CT0": 2,
    }
    return order.get(v, 9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True, help="Cohort output root.")
    ap.add_argument(
        "--only-unreviewed",
        type=int,
        default=0,
        help="If 1, emit only MRNs with at least one pending case. Default: 0.",
    )
    ap.add_argument(
        "--out",
        default="",
        help="Optional output TSV path. Default: <cohort_root>/reports/roi_review_jobs.tsv",
    )
    args = ap.parse_args()

    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)
    manifest_path = dirs["metadata"] / "manifest_scan_status.csv"
    lookup_path = dirs["metadata"] / "lookup_import.csv"
    out_path = resolve_path(args.out) if args.out else (dirs["reports"] / "roi_review_jobs.tsv")

    if not manifest_path.exists():
        raise SystemExit(f"Missing master manifest: {manifest_path}")
    if not lookup_path.exists():
        raise SystemExit(f"Missing lookup import: {lookup_path}")

    df = pd.read_csv(manifest_path, dtype=str).fillna("")
    lookup_df = pd.read_csv(lookup_path, dtype=str).fillna("")
    lookup_cols = [c for c in ["patient_id", "mrn", "MIA"] if c in lookup_df.columns]
    if "PathologicT" in lookup_df.columns:
        lookup_cols.append("PathologicT")
    if "MIA" not in lookup_cols:
        raise SystemExit(f"lookup_import.csv does not contain MIA: {lookup_path}")
    lookup_df = lookup_df[lookup_cols].copy()
    join_keys = [c for c in ["patient_id", "mrn"] if c in df.columns and c in lookup_df.columns]
    if not join_keys:
        raise SystemExit("No shared join key between manifest_scan_status.csv and lookup_import.csv.")
    lookup_df = lookup_df.drop_duplicates(subset=join_keys, keep="first")
    df = df.merge(lookup_df, on=join_keys, how="left")
    df["MIA"] = df.get("MIA", "").astype(str).fillna("")
    df["PathologicT"] = df.get("PathologicT", "").astype(str).fillna("")
    eligible = df[
        (df["scan_found"] == "1")
        & (df["series_selected"] == "1")
        & (df["nifti_created"] == "1")
        & (df["nifti_lps_normalized"] == "1")
        & (df["nifti_qc_pass"] == "1")
        & (df["lobe_mask_ok"] == "1")
    ].copy()

    rows = []
    for _, row in eligible.iterrows():
        seed_json_path = Path(str(row["seed_json_path"]))
        cube_mask_path = Path(str(row["cube_mask_path"]))
        review_status, seed_present = review_status_from_seed_json(seed_json_path, cube_mask_path)
        rows.append(
            {
                "mrn": str(row["mrn"]),
                "accession": str(row["original_accession"]),
                "original_scan_date": str(row.get("original_scan_date", "")),
                "original_timepoint": str(row.get("original_timepoint", "")),
                "lesion_lobe": str(row["lesion_lobe"]),
                "contrast_status": str(row.get("contrast_status", "unknown") or "unknown"),
                "contrast_needs_review": str(row.get("contrast_needs_review", "0") or "0"),
                "contrast_status_source": str(row.get("contrast_status_source", "")),
                "contrast_status_reason": str(row.get("contrast_status_reason", "")),
                "ground_truth_mismatch_flag": str(row.get("ground_truth_mismatch_flag", "0") or "0"),
                "ground_truth_mismatch_note": str(row.get("ground_truth_mismatch_note", "")),
                "MIA": str(row.get("MIA", "")),
                "PathologicT": str(row.get("PathologicT", "")),
                "review_status": review_status,
                "auto_seed_present": int(seed_present),
                "nifti_path": str(row["nifti_path"]),
                "lobe_mask_path": str(row["lobe_mask_path"]),
                "seed_json_path": str(seed_json_path),
                "cube_mask_path": str(cube_mask_path),
            }
        )

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df["_pending"] = out_df["review_status"].map(lambda x: int(is_pending_status(str(x))))
        if args.only_unreviewed:
            pending_mrns = set(out_df.loc[out_df["_pending"] == 1, "mrn"].astype(str))
            out_df = out_df[out_df["mrn"].astype(str).isin(pending_mrns)].copy()
        out_df["_sort"] = out_df["review_status"].map(lambda x: review_sort_key(str(x)))
        out_df["_tp_priority"] = out_df["original_timepoint"].map(lambda x: timepoint_priority(str(x)))
        out_df = out_df.sort_values(
            by=["mrn", "_tp_priority", "original_scan_date", "accession", "_sort"],
            ascending=[True, True, False, True, True],
            na_position="last",
        )
        out_df["patient_total_scans"] = out_df.groupby("mrn")["accession"].transform("count")
        out_df["patient_scan_rank"] = out_df.groupby("mrn").cumcount() + 1
        out_df = out_df.drop(columns=["_sort", "_pending", "_tp_priority"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, sep="\t", index=False)
    print(f"[OK] eligible reviewable scans: {len(eligible)}")
    print(f"[OK] jobs written: {len(out_df)}")
    print(f"[OK] wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
