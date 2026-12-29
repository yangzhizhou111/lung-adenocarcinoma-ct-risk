#!/usr/bin/env python3
"""
Stage 10c: Collect ROI review state back into the master manifest.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs


def infer_review_status(seed_json_path: Path, cube_mask_path: Path) -> str:
    if seed_json_path.exists():
        try:
            payload = json.loads(seed_json_path.read_text())
        except Exception:
            payload = {}
        review = payload.get("review", {}) if isinstance(payload, dict) else {}
        if isinstance(review, dict):
            status = str(review.get("review_status", "")).strip()
            if status:
                return status
    if not cube_mask_path.exists():
        return "pending_missing_seed"
    return "pending_auto_seed"


def read_review_payload(seed_json_path: Path) -> dict:
    try:
        payload = json.loads(seed_json_path.read_text())
    except Exception:
        return {}
    review = payload.get("review", {})
    return review if isinstance(review, dict) else {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True, help="Cohort output root.")
    args = ap.parse_args()

    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)
    manifest_path = dirs["metadata"] / "manifest_scan_status.csv"
    report_path = dirs["reports"] / "roi_review_status.csv"

    if not manifest_path.exists():
        raise SystemExit(f"Missing master manifest: {manifest_path}")

    df = pd.read_csv(manifest_path, dtype=str).fillna("")
    for col, default in {
        "reviewed_lesion_lobe": "",
        "lesion_lobe_discrepancy": "0",
        "contrast_status": "unknown",
        "contrast_needs_review": "1",
        "contrast_status_source": "",
        "contrast_status_reason": "",
        "reviewed_contrast_status": "",
        "contrast_status_discrepancy": "0",
        "ground_truth_mismatch_flag": "0",
        "ground_truth_mismatch_note": "",
    }.items():
        if col not in df.columns:
            df[col] = default
    eligible_mask = (
        (df["scan_found"] == "1")
        & (df["series_selected"] == "1")
        & (df["nifti_created"] == "1")
        & (df["nifti_lps_normalized"] == "1")
        & (df["nifti_qc_pass"] == "1")
        & (df["lobe_mask_ok"] == "1")
    )

    rows = []
    for idx, row in df[eligible_mask].iterrows():
        seed_json_path = Path(str(row["seed_json_path"]))
        cube_mask_path = Path(str(row["cube_mask_path"]))
        status = infer_review_status(seed_json_path, cube_mask_path)
        review = read_review_payload(seed_json_path) if seed_json_path.exists() else {}
        original_lobe = str(review.get("original_lesion_lobe", str(row.get("lesion_lobe", "")))).strip().upper()
        corrected_lobe = str(review.get("corrected_lesion_lobe", original_lobe)).strip().upper()
        original_contrast = str(
            review.get("original_contrast_status", str(row.get("contrast_status", "unknown")))
        ).strip().lower() or "unknown"
        corrected_contrast = str(review.get("corrected_contrast_status", original_contrast)).strip().lower() or "unknown"
        df.at[idx, "roi_review_status"] = status
        df.at[idx, "reviewed_lesion_lobe"] = corrected_lobe
        df.at[idx, "lesion_lobe_discrepancy"] = str(int(corrected_lobe != original_lobe))
        if corrected_lobe:
            df.at[idx, "lesion_lobe"] = corrected_lobe
        df.at[idx, "reviewed_contrast_status"] = corrected_contrast
        df.at[idx, "contrast_status_discrepancy"] = str(int(corrected_contrast != original_contrast))
        if corrected_contrast:
            df.at[idx, "contrast_status"] = corrected_contrast
        gt_mismatch_flag = str(int(str(review.get("ground_truth_mismatch_flag", row.get("ground_truth_mismatch_flag", "0"))).strip() in {"1", "true", "True"}))
        gt_mismatch_note = str(review.get("ground_truth_mismatch_note", row.get("ground_truth_mismatch_note", ""))).strip()
        df.at[idx, "ground_truth_mismatch_flag"] = gt_mismatch_flag
        df.at[idx, "ground_truth_mismatch_note"] = gt_mismatch_note
        source = str(review.get("contrast_status_source", "")).strip()
        if source:
            df.at[idx, "contrast_status_source"] = source
            if source == "manual":
                df.at[idx, "contrast_needs_review"] = "0"
        reason = str(review.get("contrast_status_reason", "")).strip()
        if reason:
            df.at[idx, "contrast_status_reason"] = reason
        if status == "discarded":
            df.at[idx, "exclude_from_use"] = "1"
            existing_reason = str(df.at[idx, "exclude_reason"]).strip() if "exclude_reason" in df.columns else ""
            if not existing_reason or existing_reason == "discarded_in_roi_review":
                df.at[idx, "exclude_reason"] = "discarded_in_roi_review"
        rows.append(
            {
                "mrn": str(row["mrn"]),
                "accession": str(row["original_accession"]),
                "status": status,
                "original_lesion_lobe": original_lobe,
                "reviewed_lesion_lobe": corrected_lobe,
                "lesion_lobe_discrepancy": int(corrected_lobe != original_lobe),
                "original_contrast_status": original_contrast,
                "reviewed_contrast_status": corrected_contrast,
                "contrast_status_discrepancy": int(corrected_contrast != original_contrast),
                "ground_truth_mismatch_flag": int(gt_mismatch_flag),
                "ground_truth_mismatch_note": gt_mismatch_note,
                "seed_json_path": str(seed_json_path),
                "cube_mask_path": str(cube_mask_path),
            }
        )

    df.to_csv(manifest_path, index=False)
    pd.DataFrame(rows).to_csv(report_path, index=False)
    print(f"[OK] eligible reviewable scans: {int(eligible_mask.sum())}")
    print(f"[OK] updated: {manifest_path}")
    print(f"[OK] wrote: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
