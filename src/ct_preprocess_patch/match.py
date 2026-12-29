"""Expected-scan to raw-CT matching and curation planning."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd


MASTER_MANIFEST_COLUMNS = [
    "cohort",
    "patient_id",
    "mrn",
    "lesion_lobe",
    "contrast_status",
    "contrast_needs_review",
    "contrast_status_source",
    "contrast_status_reason",
    "reviewed_lesion_lobe",
    "lesion_lobe_discrepancy",
    "reviewed_contrast_status",
    "contrast_status_discrepancy",
    "ground_truth_mismatch_flag",
    "ground_truth_mismatch_note",
    "date_of_surgery",
    "original_timepoint",
    "original_accession",
    "original_scan_date",
    "raw_source_path",
    "curated_ct_path",
    "selected_series_path",
    "selected_series_desc",
    "selected_series_thickness_mm",
    "selected_series_n_files",
    "selected_series_mixed_flag",
    "selected_series_nondom_count",
    "nifti_path",
    "lobe_mask_path",
    "seed_json_path",
    "cube_mask_path",
    "patch_path",
    "scan_found",
    "series_selected",
    "nifti_qc_pass",
    "lobe_mask_ok",
    "roi_review_status",
    "exclude_from_use",
    "exclude_reason",
    "patch_created",
    "final_include",
    "final_timepoint",
    "series_selection_status",
    "series_selection_reason",
]


def build_curated_manifest(
    expected_df: pd.DataFrame,
    found_df: pd.DataFrame,
    cohort_name: str,
    curated_root: Path,
    roi_root: Path,
    patches_root: Path,
    nifti_root: Path,
    lobe_masks_root: Path,
) -> pd.DataFrame:
    """Match expected scans to inventory and prepare the master manifest."""
    expected = expected_df.copy()
    found = found_df.copy()

    if found.empty:
        found = pd.DataFrame(columns=["accession", "raw_ct_path"])

    duplicates = found["accession"].value_counts()
    duplicate_accessions = set(duplicates[duplicates > 1].index.tolist())

    found_one = (
        found.sort_values(by=["accession", "raw_mrn_folder"])
        .drop_duplicates(subset=["accession"], keep="first")
        .set_index("accession", drop=False)
    )

    rows: list[dict[str, object]] = []
    for _, row in expected.iterrows():
        accession = row["original_accession"]
        matched = found_one.loc[accession] if accession in found_one.index else None

        mrn = str(row["mrn"])
        curated_ct_path = curated_root / mrn / accession / "CT"
        roi_dir = roi_root / mrn / accession
        patch_dir = patches_root / mrn / accession
        nifti_path = nifti_root / mrn / accession / "ct.nii.gz"
        lobe_mask_path = lobe_masks_root / mrn / accession / "lobe_mask.nii.gz"

        exclude_reason = ""
        if matched is None:
            exclude_reason = "missing_raw_scan"
        elif accession in duplicate_accessions:
            exclude_reason = "duplicate_accession_match"

        rows.append(
            {
                "cohort": cohort_name,
                "patient_id": row["patient_id"],
                "mrn": mrn,
                "lesion_lobe": row["lesion_lobe"],
                "contrast_status": "unknown",
                "contrast_needs_review": 1,
                "contrast_status_source": "",
                "contrast_status_reason": "",
                "reviewed_lesion_lobe": "",
                "lesion_lobe_discrepancy": 0,
                "reviewed_contrast_status": "",
                "contrast_status_discrepancy": 0,
                "ground_truth_mismatch_flag": 0,
                "ground_truth_mismatch_note": "",
                "date_of_surgery": row["date_of_surgery"],
                "original_timepoint": row["original_timepoint"],
                "original_accession": accession,
                "original_scan_date": row["original_scan_date"],
                "raw_source_path": "" if matched is None else str(matched["raw_ct_path"]),
                "curated_ct_path": str(curated_ct_path),
                "selected_series_path": "",
                "selected_series_desc": "",
                "selected_series_thickness_mm": "",
                "nifti_path": str(nifti_path),
                "lobe_mask_path": str(lobe_mask_path),
                "seed_json_path": str(roi_dir / "selected_candidate.json"),
                "cube_mask_path": str(roi_dir / "seed50mm_cube_mask.nii.gz"),
                "patch_path": str(patch_dir / "patch.npy"),
                "scan_found": int(matched is not None and accession not in duplicate_accessions),
                "series_selected": 0,
                "nifti_qc_pass": 0,
                "lobe_mask_ok": 0,
                "roi_review_status": "pending" if matched is not None else "unavailable",
                "exclude_from_use": int(bool(exclude_reason)),
                "exclude_reason": exclude_reason,
                "patch_created": 0,
                "final_include": 0,
                "final_timepoint": "",
            }
        )

    out = pd.DataFrame(rows, columns=MASTER_MANIFEST_COLUMNS)
    return out.sort_values(
        by=["mrn", "original_scan_date", "original_timepoint", "original_accession"],
        ascending=[True, True, True, True],
        na_position="last",
    ).reset_index(drop=True)


def copy_curated_cts(manifest_df: pd.DataFrame, copy_mode: str = "copy") -> pd.DataFrame:
    """Copy or symlink raw CT folders into corrected MRN/accession locations."""
    if copy_mode not in {"copy", "symlink", "none"}:
        raise ValueError(f"Unsupported copy_mode: {copy_mode}")

    updated = manifest_df.copy()
    work_df = updated[updated["scan_found"].astype(str) == "1"].copy().reset_index(drop=True)
    total = len(work_df)
    copied = 0
    skipped_existing = 0

    for i, row in enumerate(work_df.itertuples(index=False), start=1):
        src = Path(str(row.raw_source_path))
        dst = Path(str(row.curated_ct_path))
        dst.parent.mkdir(parents=True, exist_ok=True)

        if copy_mode == "none":
            continue

        if dst.exists():
            skipped_existing += 1
            print(
                f"[{i}/{total}] SKIP existing mrn={row.mrn} accession={row.original_accession}",
                flush=True,
            )
            continue

        if copy_mode == "copy":
            print(
                f"[{i}/{total}] COPY mrn={row.mrn} accession={row.original_accession}",
                flush=True,
            )
            shutil.copytree(src, dst)
        else:
            print(
                f"[{i}/{total}] SYMLINK mrn={row.mrn} accession={row.original_accession}",
                flush=True,
            )
            dst.symlink_to(src, target_is_directory=True)
        copied += 1

    if copy_mode != "none":
        print(
            f"[SUMMARY] mode={copy_mode} total_found={total} copied={copied} skipped_existing={skipped_existing}",
            flush=True,
        )

    return updated
