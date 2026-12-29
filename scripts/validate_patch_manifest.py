#!/usr/bin/env python3
"""Validate a de-identified released-patch manifest and optional patch bytes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath


REQUIRED_COLUMNS = {
    "subject_id",
    "scan_id",
    "split",
    "fold",
    "sequence_index",
    "days_to_surgery",
    "relative_time_days",
    "patch_relpath",
    "patch_sha256",
    "native_spacing_x_mm",
    "native_spacing_y_mm",
    "native_spacing_z_mm",
    "stage1_target",
    "stage1_label",
    "stage2_eligible",
    "stage2_target",
    "stage2_label",
    "risk_group",
}
OPTIONAL_COLUMNS = {
    "analysis_order",
    "age_years",
    "sex",
    "smoking_history",
    "fev1_percent_predicted",
}
PROHIBITED_COLUMN_TOKENS = {
    "mrn",
    "accession",
    "patient_id",
    "medical_record",
    "date_of_birth",
    "dob",
    "scan_date",
    "surgery_date",
    "death_date",
    "recurrence_date",
    "source_path",
    "nifti_path",
    "dicom_path",
}
ALLOWED_SPLITS = {"training_internal", "external_validation"}
ALLOWED_RISK_GROUPS = {
    "MIA_AIS",
    "low_risk_invasive",
    "high_risk_invasive",
    "unclassifiable_invasive",
}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ABSOLUTE_PATH_RE = re.compile(
    r"(?:^|[\s=])(?:/auto" + r"fs/|/Us" + r"ers/|[A-Za-z]:[\\/])"
)


def published_risk_counts() -> Counter:
    """Derive the four pathology groups from the frozen cohort metadata."""
    config = Path(__file__).resolve().parents[1] / "config" / "analysis.json"
    locked = json.loads(config.read_text())["data"]["locked_counts"]
    counts = Counter()
    for split, prefix in (("training_internal", "internal"), ("external_validation", "external")):
        total = locked[f"{prefix}_subjects"]
        mia = locked[f"{prefix}_stage1_negative"]
        high = locked[f"{prefix}_stage2_positive"]
        low = locked[f"{prefix}_stage2_negative"]
        if (total != mia + locked[f"{prefix}_stage1_positive"] or
                locked[f"{prefix}_end_to_end_positive"] != high or
                locked[f"{prefix}_end_to_end_negative"] != mia + low or
                total < mia + high + low):
            raise ValueError(f"Inconsistent frozen cohort counts: {split}")
        counts.update({(split, "MIA_AIS"): mia, (split, "high_risk_invasive"): high,
                       (split, "low_risk_invasive"): low,
                       (split, "unclassifiable_invasive"): total - mia - high - low})
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--patch-root", type=Path)
    parser.add_argument("--verify-patches", action="store_true")
    parser.add_argument("--locked-cohort", action="store_true")
    return parser.parse_args()


def as_int(value: str, name: str, row_number: int) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"row {row_number}: {name} must be an integer, got {value!r}") from exc


def as_float(value: str, name: str, row_number: int) -> float:
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"row {row_number}: {name} must be numeric, got {value!r}") from exc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_patch(path: Path, expected_sha256: str) -> None:
    import numpy as np

    if not path.is_file():
        raise ValueError(f"missing patch: {path}")
    observed_sha256 = sha256_file(path)
    if observed_sha256 != expected_sha256:
        raise ValueError(f"patch checksum mismatch: {path}")
    patch = np.load(path, mmap_mode="r", allow_pickle=False)
    if patch.shape != (1, 64, 64, 64):
        raise ValueError(f"unexpected patch shape {patch.shape}: {path}")
    if patch.dtype != np.float32:
        raise ValueError(f"unexpected patch dtype {patch.dtype}: {path}")
    if not np.isfinite(patch).all():
        raise ValueError(f"patch contains non-finite values: {path}")


def validate_row(row: dict[str, str], row_number: int) -> dict[str, object]:
    analysis_order = as_int(row["analysis_order"], "analysis_order", row_number) if "analysis_order" in row else None
    if analysis_order is not None and analysis_order < 0:
        raise ValueError(f"row {row_number}: analysis_order must be nonnegative")
    subject_id = row["subject_id"].strip()
    scan_id = row["scan_id"].strip()
    if not subject_id or not scan_id:
        raise ValueError(f"row {row_number}: subject_id and scan_id are required")

    split = row["split"].strip()
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"row {row_number}: invalid split {split!r}")

    fold_text = row["fold"].strip()
    if split == "training_internal":
        fold = as_int(fold_text, "fold", row_number)
        if fold not in range(5):
            raise ValueError(f"row {row_number}: internal fold must be 0-4")
    else:
        if fold_text:
            raise ValueError(f"row {row_number}: external fold must be blank")
        fold = None

    sequence_index = as_int(row["sequence_index"].strip(), "sequence_index", row_number)
    days_to_surgery = as_float(row["days_to_surgery"].strip(), "days_to_surgery", row_number)
    if days_to_surgery < 0 or not float(days_to_surgery).is_integer():
        raise ValueError(f"row {row_number}: days_to_surgery must be a nonnegative whole number of days")
    relative_time_days = as_float(row["relative_time_days"].strip(), "relative_time_days", row_number)
    if relative_time_days < 0:
        raise ValueError(f"row {row_number}: relative_time_days must be nonnegative")
    if not float(relative_time_days).is_integer():
        raise ValueError(f"row {row_number}: relative_time_days must be a whole number of days")

    native_spacing = tuple(
        as_float(row[column].strip(), column, row_number)
        for column in ("native_spacing_x_mm", "native_spacing_y_mm", "native_spacing_z_mm")
    )
    if any(value <= 0 or value > 10 for value in native_spacing):
        raise ValueError(f"row {row_number}: native spacing values must be in (0, 10] mm")

    relpath = row["patch_relpath"].strip()
    posix_path = PurePosixPath(relpath)
    if not relpath or posix_path.is_absolute() or ".." in posix_path.parts or posix_path.suffix != ".npy":
        raise ValueError(f"row {row_number}: invalid patch_relpath {relpath!r}")
    patch_sha256 = row["patch_sha256"].strip().lower()
    if not SHA256_RE.fullmatch(patch_sha256):
        raise ValueError(f"row {row_number}: invalid patch_sha256")

    stage1_target = as_int(row["stage1_target"].strip(), "stage1_target", row_number)
    stage2_eligible = as_int(row["stage2_eligible"].strip(), "stage2_eligible", row_number)
    if stage1_target not in {0, 1} or stage2_eligible not in {0, 1}:
        raise ValueError(f"row {row_number}: binary targets and masks must be 0 or 1")

    risk_group = row["risk_group"].strip()
    if risk_group not in ALLOWED_RISK_GROUPS:
        raise ValueError(f"row {row_number}: invalid risk_group {risk_group!r}")

    expected_stage1 = 0 if risk_group == "MIA_AIS" else 1
    if stage1_target != expected_stage1:
        raise ValueError(f"row {row_number}: Stage I target conflicts with risk_group")
    expected_stage1_label = "MIA_AIS" if expected_stage1 == 0 else "invasive"
    if row["stage1_label"].strip() != expected_stage1_label:
        raise ValueError(f"row {row_number}: Stage I label conflicts with risk_group")

    classifiable = risk_group in {"low_risk_invasive", "high_risk_invasive"}
    if stage2_eligible != int(classifiable):
        raise ValueError(f"row {row_number}: Stage II eligibility conflicts with risk_group")
    stage2_target_text = row["stage2_target"].strip()
    stage2_label = row["stage2_label"].strip()
    if classifiable:
        expected_target = 1 if risk_group == "high_risk_invasive" else 0
        if as_int(stage2_target_text, "stage2_target", row_number) != expected_target:
            raise ValueError(f"row {row_number}: Stage II target conflicts with risk_group")
        expected_label = "high_risk_invasive" if expected_target else "low_risk_invasive"
        if stage2_label != expected_label:
            raise ValueError(f"row {row_number}: Stage II label conflicts with risk_group")
    elif stage2_target_text or stage2_label:
        raise ValueError(f"row {row_number}: ineligible Stage II fields must be blank")

    for value in row.values():
        if ABSOLUTE_PATH_RE.search(str(value)):
            raise ValueError(f"row {row_number}: institutional or absolute path detected")

    return {
        "analysis_order": analysis_order,
        "subject_id": subject_id,
        "scan_id": scan_id,
        "split": split,
        "fold": fold,
        "sequence_index": sequence_index,
        "days_to_surgery": days_to_surgery,
        "relative_time_days": relative_time_days,
        "patch_relpath": relpath,
        "patch_sha256": patch_sha256,
        "native_spacing": native_spacing,
        "risk_group": risk_group,
    }


def validate_manifest(path: Path, patch_root: Path | None, verify_patches: bool, locked_cohort: bool) -> dict[str, object]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = sorted(REQUIRED_COLUMNS - columns)
        unexpected = sorted(columns - REQUIRED_COLUMNS - OPTIONAL_COLUMNS)
        prohibited = sorted(
            column for column in columns if column.lower() in PROHIBITED_COLUMN_TOKENS
        )
        if missing or unexpected or prohibited:
            raise ValueError(
                f"invalid columns: missing={missing}, unexpected={unexpected}, prohibited={prohibited}"
            )
        rows = [validate_row(dict(row), index) for index, row in enumerate(reader, start=2)]

    if not rows:
        raise ValueError("manifest is empty")
    scan_ids = [str(row["scan_id"]) for row in rows]
    if len(scan_ids) != len(set(scan_ids)):
        raise ValueError("scan_id values must be globally unique")
    relpaths = [str(row["patch_relpath"]) for row in rows]
    if len(relpaths) != len(set(relpaths)):
        raise ValueError("patch_relpath values must be globally unique")

    by_subject: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_subject[str(row["subject_id"])].append(row)
    for subject_id, subject_rows in by_subject.items():
        if len({row["analysis_order"] for row in subject_rows}) != 1:
            raise ValueError(f"subject {subject_id}: analysis_order must be patient-level")
        splits = {str(row["split"]) for row in subject_rows}
        folds = {row["fold"] for row in subject_rows}
        risks = {str(row["risk_group"]) for row in subject_rows}
        if len(splits) != 1 or len(folds) != 1 or len(risks) != 1:
            raise ValueError(f"subject {subject_id}: split, fold, and labels must be patient-level")
        if not 1 <= len(subject_rows) <= 3:
            raise ValueError(f"subject {subject_id}: expected 1-3 scans, found {len(subject_rows)}")
        ordered = sorted(subject_rows, key=lambda row: int(row["sequence_index"]))
        if [int(row["sequence_index"]) for row in ordered] != list(range(len(ordered))):
            raise ValueError(f"subject {subject_id}: sequence_index must be contiguous from 0")
        times = [float(row["relative_time_days"]) for row in ordered]
        if times[0] != 0.0 or times != sorted(times):
            raise ValueError(f"subject {subject_id}: index 0 must be the most recent scan at day 0")
        surgery_intervals = [float(row["days_to_surgery"]) for row in ordered]
        expected_relative = [value - surgery_intervals[0] for value in surgery_intervals]
        if surgery_intervals != sorted(surgery_intervals) or times != expected_relative:
            raise ValueError(
                f"subject {subject_id}: relative_time_days must equal days_to_surgery minus the most recent interval"
            )

    if "analysis_order" in columns:
        orders = [items[0]["analysis_order"] for items in by_subject.values()]
        if len(set(orders)) != len(orders):
            raise ValueError("analysis_order must be unique between patients")

    if verify_patches:
        if patch_root is None:
            raise ValueError("--patch-root is required with --verify-patches")
        for row in rows:
            validate_patch(patch_root / str(row["patch_relpath"]), str(row["patch_sha256"]))

    subject_split = {subject: str(items[0]["split"]) for subject, items in by_subject.items()}
    split_counts = Counter(subject_split.values())
    risk_counts = Counter(str(items[0]["risk_group"]) for items in by_subject.values())
    if locked_cohort:
        expected_split_counts = Counter({"training_internal": 844, "external_validation": 308})
        if split_counts != expected_split_counts:
            raise ValueError(f"locked cohort split counts do not match: {dict(split_counts)}")
        if len(rows) != 2111:
            raise ValueError(f"locked cohort scan count does not match: {len(rows)}")
        expected_risk_by_split = published_risk_counts()
        observed_risk_by_split = Counter(
            (str(items[0]["split"]), str(items[0]["risk_group"]))
            for items in by_subject.values()
        )
        if observed_risk_by_split != Counter(expected_risk_by_split):
            raise ValueError(
                "locked cohort split/risk counts do not match: "
                f"{dict(sorted(observed_risk_by_split.items()))}"
            )

    return {
        "n_subjects": len(by_subject),
        "n_scans": len(rows),
        "split_subject_counts": dict(sorted(split_counts.items())),
        "risk_group_subject_counts": dict(sorted(risk_counts.items())),
        "patch_bytes_verified": bool(verify_patches),
    }


def main() -> int:
    args = parse_args()
    summary = validate_manifest(
        args.manifest.resolve(),
        args.patch_root.resolve() if args.patch_root else None,
        bool(args.verify_patches),
        bool(args.locked_cohort),
    )
    for key, value in summary.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
