#!/usr/bin/env python3
"""Validate the allowlisted public patient table against the patch manifest."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

from build_public_patient_manifest import FIELDS, SMOKING_LABELS


ALLOWED_SEX = {"female", "male", "unknown"}
ALLOWED_SMOKING = set(SMOKING_LABELS)
ALLOWED_BINARY = {"positive", "negative", "unknown"}
ALLOWED_T_STAGE = {"Tis", "T1mi", "T1a", "T1b", "T1c", "T2a"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient-manifest", type=Path, required=True)
    parser.add_argument("--patch-manifest", type=Path, required=True)
    parser.add_argument("--locked-cohort", action="store_true")
    parser.add_argument("--allow-reported-stage", action="store_true",
                        help="Validate a controlled working manifest before stage-free packaging")
    return parser.parse_args()


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.expanduser().resolve().open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), [dict(row) for row in reader]


def optional_number(value: str, label: str, *, positive: bool = False) -> float | None:
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be numeric or blank: {value!r}") from exc
    if not math.isfinite(number) or (positive and number <= 0):
        raise ValueError(f"{label} has invalid value: {value!r}")
    return number


def pathology_group(row: dict, invasive_size: float | None) -> str:
    if row["stage1_target"] == "0":
        return "MIA_AIS"
    if row["mucinous_histology"] == "positive":
        return "unclassifiable_invasive"
    features = [row[key] for key in ("stas", "vpi", "lvi")]
    if (invasive_size is not None and invasive_size > 2) or row["iaslc_grade"] == "3" or "positive" in features:
        return "high_risk_invasive"
    if invasive_size is None or row["iaslc_grade"] == "unknown" or "unknown" in features:
        return "unclassifiable_invasive"
    return "low_risk_invasive"


def validate_patients(patient_manifest: Path, patch_manifest: Path, *,
                      locked_cohort: bool = False, allow_reported_stage: bool = False) -> dict:
    columns, patients = read_rows(patient_manifest)
    released_fields = [field for field in FIELDS if field != "pathologic_t_stage"]
    if columns != released_fields and not (allow_reported_stage and columns == FIELDS):
        raise SystemExit(f"Patient manifest columns do not match the release schema: {columns}")
    _, scans = read_rows(patch_manifest)
    scan_context: dict[str, tuple[str, str]] = {}
    for row in scans:
        key = str(row["subject_id"])
        value = (str(row["split"]), str(row["risk_group"]))
        prior = scan_context.setdefault(key, value)
        if prior != value:
            raise SystemExit(f"Patch manifest has inconsistent context for {key}.")

    by_subject: dict[str, dict[str, str]] = {}
    for index, row in enumerate(patients, start=2):
        subject = str(row["subject_id"]).strip()
        if not subject or subject in by_subject:
            raise SystemExit(f"row {index}: blank or duplicate subject_id {subject!r}")
        by_subject[subject] = row
        if row["sex"] not in ALLOWED_SEX or row["smoking_history"] not in ALLOWED_SMOKING:
            raise SystemExit(f"row {index}: invalid demographic category")
        if "pathologic_t_stage" in row and row["pathologic_t_stage"] not in ALLOWED_T_STAGE:
            raise SystemExit(f"row {index}: invalid pathologic T stage")
        if row["iaslc_grade"] not in {"1", "2", "3", "unknown"}:
            raise SystemExit(f"row {index}: invalid IASLC grade")
        for field in ("stas", "vpi", "lvi", "mucinous_histology"):
            if row[field] not in ALLOWED_BINARY:
                raise SystemExit(f"row {index}: invalid {field}")
        age = optional_number(row["age_years"], "age_years")
        if age is None or not 18 <= age <= 120:
            raise SystemExit(f"row {index}: age_years must be between 18 and 120")
        optional_number(row["fev1_percent_predicted"], "fev1_percent_predicted")
        if optional_number(row["total_tumor_size_cm"], "total_tumor_size_cm", positive=True) is None:
            raise SystemExit(f"row {index}: total tumor size is required")
        invasive_size = optional_number(row["invasive_tumor_size_cm"], "invasive_tumor_size_cm", positive=True)
        if row["stage1_target"] == "1" and invasive_size is None:
            raise SystemExit(f"row {index}: invasive tumor size is required for invasive tumors")
        if row["stage1_target"] == "0" and invasive_size is not None:
            raise SystemExit(f"row {index}: invasive tumor size must be blank for MIA/AIS")
        expected = scan_context.get(subject)
        if expected != (row["split"], row["risk_group"]):
            raise SystemExit(f"row {index}: patient and patch manifests disagree for {subject}")
        if locked_cohort and row["risk_group"] != pathology_group(row, invasive_size):
            raise SystemExit(f"row {index}: risk group inconsistent with pathology for {subject}")

    if set(by_subject) != set(scan_context):
        missing = sorted(set(scan_context) - set(by_subject))[:20]
        extra = sorted(set(by_subject) - set(scan_context))[:20]
        raise SystemExit(f"Patient/patch subject sets differ: missing={missing}, extra={extra}")

    split_counts = Counter(row["split"] for row in patients)
    if locked_cohort and split_counts != Counter({"training_internal": 844, "external_validation": 308}):
        raise SystemExit(f"Locked patient counts do not match: {dict(split_counts)}")
    if locked_cohort:
        for split, expected in (
            ("training_internal", {"0": 112, "1": 138, "2": 482, "": 112}),
            ("external_validation", {"0": 83, "1": 33, "2": 187, "": 5}),
        ):
            counts = Counter(p["smoking_history"] for p in patients if p["split"] == split)
            if counts != expected:
                raise SystemExit(f"Smoking frequencies do not match the published {split} cohort")
    return {"n_subjects": len(patients), "split_counts": dict(sorted(split_counts.items())),
            "patient_manifest_valid": True}


def main() -> int:
    args = parse_args()
    summary = validate_patients(args.patient_manifest, args.patch_manifest,
                                locked_cohort=args.locked_cohort,
                                allow_reported_stage=args.allow_reported_stage)
    for key, value in summary.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
