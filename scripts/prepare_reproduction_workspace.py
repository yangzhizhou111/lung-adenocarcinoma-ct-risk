#!/usr/bin/env python3
"""Adapt a public patch release to the unchanged locked training interface."""

from __future__ import annotations

import argparse
import csv
import math
import os
from datetime import date, timedelta
from pathlib import Path

from build_public_patient_manifest import SMOKING_LABELS, reader_smoking_label, smoking_code
from validate_patch_manifest import validate_manifest


SCAN_FIELDS = [
    "mrn",
    "patient_id",
    "split",
    "stage1_target",
    "stage1_label",
    "stage2_loss_mask",
    "stage2_target",
    "stage2_label",
    "risk_group",
    "accession",
    "scan_date",
    "timepoint",
    "tau_days",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--patient-manifest", type=Path)
    parser.add_argument("--patch-dataset-root", type=Path, required=True)
    parser.add_argument("--out-cohort-root", type=Path, required=True)
    parser.add_argument(
        "--allow-noncanonical-cohort",
        action="store_true",
        help="Permit subset/synthetic manifests; exact reproduction keeps this disabled.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.expanduser().resolve().open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def cm_to_mm(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        number = float(text) * 10.0
    except ValueError as exc:
        raise SystemExit(f"Invalid tumor size in public patient manifest: {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise SystemExit(f"Tumor size must be finite and positive: {value!r}")
    return f"{number:g}"


def write_patient_adapter(patient_manifest: Path, cohort_root: Path, scan_subjects: set[str]) -> None:
    rows = read_csv(patient_manifest)
    if not rows or "subject_id" not in rows[0]:
        raise SystemExit("Public patient manifest is empty or missing subject_id.")
    by_subject: dict[str, dict[str, str]] = {}
    for row in rows:
        subject = str(row.get("subject_id", "")).strip()
        if not subject or subject in by_subject:
            raise SystemExit(f"Blank or duplicate subject_id in public patient manifest: {subject!r}")
        by_subject[subject] = row
    if set(by_subject) != scan_subjects:
        raise SystemExit(
            "Public patient/patch subject mismatch: "
            f"patient_only={sorted(set(by_subject) - scan_subjects)[:20]}, "
            f"patch_only={sorted(scan_subjects - set(by_subject))[:20]}"
        )

    split_map = {"training_internal": "training_internal", "external_validation": "validation_BWH"}
    patient_fields = [
        "mrn", "patient_id", "split", "stage1_target", "stage1_label", "stage2_loss_mask",
        "stage2_target", "stage2_label", "risk_group", "Age", "age", "Sex", "sex",
        "Smoking", "smoking_history", "CigaretteSmokingHistory", "FEV1", "fev1",
        "FEV1Predicted", "PathologicT", "path_iaslc_grade", "STAS", "VPI", "LVI",
        "path_mucinous", "InvTumorSize",
    ]
    patient_rows: list[dict[str, object]] = []
    total_rows: list[dict[str, object]] = []
    invasive_rows: list[dict[str, object]] = []
    for subject in sorted(by_subject):
        row = by_subject[subject]
        split = split_map.get(str(row.get("split", "")), "")
        if not split:
            raise SystemExit(f"Unsupported public split for {subject}: {row.get('split')!r}")
        smoking = smoking_code(row["smoking_history"])
        fev1 = str(row.get("fev1_percent_predicted", ""))
        invasive_cm = str(row.get("invasive_tumor_size_cm", ""))
        patient_rows.append(
            {
                "mrn": subject,
                "patient_id": subject,
                "split": split,
                "stage1_target": row.get("stage1_target", ""),
                "stage1_label": row.get("stage1_label", ""),
                "stage2_loss_mask": row.get("stage2_eligible", ""),
                "stage2_target": row.get("stage2_target", ""),
                "stage2_label": row.get("stage2_label", ""),
                "risk_group": row.get("risk_group", ""),
                "Age": row.get("age_years", ""),
                "age": row.get("age_years", ""),
                "Sex": row.get("sex", ""),
                "sex": row.get("sex", ""),
                "Smoking": smoking,
                "smoking_history": SMOKING_LABELS[smoking],
                "CigaretteSmokingHistory": reader_smoking_label(smoking),
                "FEV1": fev1,
                "fev1": fev1,
                "FEV1Predicted": fev1,
                "PathologicT": row.get("pathologic_t_stage", ""),
                "path_iaslc_grade": row.get("iaslc_grade", ""),
                "STAS": row.get("stas", ""),
                "VPI": row.get("vpi", ""),
                "LVI": row.get("lvi", ""),
                "path_mucinous": row.get("mucinous_histology", ""),
                "InvTumorSize": invasive_cm,
            }
        )
        total_rows.append(
            {
                "patient_id": subject,
                "final_total_tumor_size_mm_after_legacy": cm_to_mm(row.get("total_tumor_size_cm", "")),
            }
        )
        if invasive_cm:
            invasive_rows.append(
                {
                    "patient_id": subject,
                    "final_invasive_tumor_size_mm_after_legacy": cm_to_mm(invasive_cm),
                }
            )
    write_csv(
        cohort_root / "metadata" / "model_patient_manifest_clean_20260604.csv",
        patient_fields,
        patient_rows,
    )
    write_csv(
        cohort_root / "metadata" / "public_total_tumor_size_audit.csv",
        ["patient_id", "final_total_tumor_size_mm_after_legacy"],
        total_rows,
    )
    write_csv(
        cohort_root / "metadata" / "public_invasive_tumor_size_audit.csv",
        ["patient_id", "final_invasive_tumor_size_mm_after_legacy"],
        invasive_rows,
    )


def main() -> int:
    args = parse_args()
    manifest = args.manifest.expanduser().resolve()
    dataset_root = args.patch_dataset_root.expanduser().resolve()
    cohort_root = args.out_cohort_root.expanduser().resolve()
    marker = cohort_root / ".public_patch_workspace"
    if cohort_root.exists() and any(cohort_root.iterdir()):
        if not marker.is_file():
            raise SystemExit(f"Refusing to modify a non-generated cohort root: {cohort_root}")
        if not args.overwrite:
            raise SystemExit(f"Generated workspace exists; pass --overwrite to rebuild: {cohort_root}")
    cohort_root.mkdir(parents=True, exist_ok=True)
    validate_manifest(
        manifest,
        dataset_root,
        True,
        not bool(args.allow_noncanonical_cohort),
    )
    with manifest.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))

    scan_rows: list[dict[str, object]] = []
    spacing_rows: list[dict[str, object]] = []
    fold_by_subject: dict[str, str] = {}
    patch_root = cohort_root / "patches" / "final_roi50_0p781mm_64_rawhu"
    synthetic_anchor = date(2000, 1, 1)
    split_map = {"training_internal": "training_internal", "external_validation": "validation_BWH"}
    risk_map = {"unclassifiable_invasive": "invasive_stage2_unlabeled"}
    for row in source_rows:
        subject_id = row["subject_id"]
        scan_id = row["scan_id"]
        relative_days = int(row["relative_time_days"])
        days_to_surgery = int(row["days_to_surgery"])
        source_patch = dataset_root / row["patch_relpath"]
        destination = patch_root / subject_id / scan_id / "patch50.npy"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() or destination.is_symlink():
            destination.unlink()
        os.symlink(source_patch, destination)
        if row["split"] == "training_internal":
            fold_by_subject[subject_id] = row["fold"]
        scan_rows.append(
            {
                "mrn": subject_id,
                "patient_id": subject_id,
                "split": split_map[row["split"]],
                "stage1_target": row["stage1_target"],
                "stage1_label": row["stage1_label"],
                "stage2_loss_mask": row["stage2_eligible"],
                "stage2_target": row["stage2_target"],
                "stage2_label": row["stage2_label"],
                "risk_group": risk_map.get(row["risk_group"], row["risk_group"]),
                "accession": scan_id,
                "scan_date": (synthetic_anchor - timedelta(days=relative_days)).isoformat(),
                "timepoint": f"SCAN{int(row['sequence_index'])}",
                "tau_days": days_to_surgery,
            }
        )
        spacing_rows.append(
            {
                "mrn": subject_id,
                "accession": scan_id,
                "sx_mm": row["native_spacing_x_mm"],
                "sy_mm": row["native_spacing_y_mm"],
                "sz_mm": row["native_spacing_z_mm"],
            }
        )

    write_csv(
        cohort_root / "metadata" / "model_scan_manifest_clean_20260604.csv",
        SCAN_FIELDS,
        scan_rows,
    )
    write_csv(
        cohort_root / "metadata" / "cascade_canonical_5fold_clean_20260604.csv",
        ["patient_id", "fold"],
        [{"patient_id": subject, "fold": fold} for subject, fold in sorted(fold_by_subject.items())],
    )
    write_csv(
        cohort_root / "reports" / "native_ct_spacing_clean_20260604" / "native_ct_spacing_per_scan.csv",
        ["mrn", "accession", "sx_mm", "sy_mm", "sz_mm"],
        spacing_rows,
    )
    (cohort_root / "modeling").mkdir(exist_ok=True)
    (cohort_root / "reports").mkdir(exist_ok=True)
    (cohort_root / "logs").mkdir(exist_ok=True)
    if args.patient_manifest:
        write_patient_adapter(
            args.patient_manifest.expanduser().resolve(),
            cohort_root,
            {str(row["patient_id"]) for row in scan_rows},
        )
    marker.write_text(
        "Generated from a deidentified public patch manifest. Synthetic dates encode relative time only.\n",
        encoding="utf-8",
    )
    print(f"Prepared reproduction cohort root: {cohort_root}")
    print(f"Patients: {len({row['patient_id'] for row in scan_rows})}")
    print(f"Scans: {len(scan_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
