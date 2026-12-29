#!/usr/bin/env python3
"""Freeze the accepted ROI-review cases into the final scan list.

This is the deterministic boundary between manual tumor localization and patch
extraction. Rows are retained only when review is accepted, all upstream image
products exist, and the case is not marked for exclusion.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


OUTPUT_FIELDS = [
    "patient_id",
    "mrn",
    "original_accession",
    "original_scan_date",
    "original_timepoint",
    "roi_review_status",
    "lesion_lobe",
    "reviewed_lesion_lobe",
    "contrast_status",
    "reviewed_contrast_status",
    "nifti_path",
    "lobe_mask_path",
    "seed_json_path",
    "cube_mask_path",
    "contrast_status_discrepancy",
]
REQUIRED_INPUT_FIELDS = {
    "patient_id",
    "mrn",
    "original_accession",
    "original_scan_date",
    "original_timepoint",
    "roi_review_status",
    "exclude_from_use",
    "nifti_path",
    "lobe_mask_path",
    "seed_json_path",
    "cube_mask_path",
}
ACCEPTED_REVIEW_STATUSES = {"accepted_existing", "manual_click"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--skip-path-checks", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), [dict(row) for row in reader]


def accepted_rows(rows: list[dict[str, str]], check_paths: bool = True) -> list[dict[str, str]]:
    selected: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row_number, row in enumerate(rows, start=2):
        status = str(row.get("roi_review_status", "")).strip()
        if status not in ACCEPTED_REVIEW_STATUSES or truthy(row.get("exclude_from_use")):
            continue
        key = (str(row.get("mrn", "")).strip(), str(row.get("original_accession", "")).strip())
        if not all(key):
            raise ValueError(f"row {row_number}: blank MRN or accession")
        if key in seen:
            raise ValueError(f"row {row_number}: duplicate accepted scan {key}")
        seen.add(key)
        if check_paths:
            for field in ("nifti_path", "lobe_mask_path", "seed_json_path", "cube_mask_path"):
                path = Path(str(row.get(field, "")).strip()).expanduser()
                if not path.is_file():
                    raise ValueError(f"row {row_number}: missing {field}: {path}")
        selected.append({field: str(row.get(field, "") or "").strip() for field in OUTPUT_FIELDS})
    selected.sort(key=lambda row: (row["patient_id"], row["original_scan_date"], row["original_accession"]))
    return selected


def main() -> int:
    args = parse_args()
    cohort_root = args.cohort_root.expanduser().resolve()
    manifest = (args.manifest or cohort_root / "metadata" / "manifest_scan_status.csv").expanduser().resolve()
    destination = (args.out or cohort_root / "metadata" / "final_scan_list.csv").expanduser().resolve()
    if destination.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite: {destination}")
    columns, rows = read_rows(manifest)
    missing = sorted(REQUIRED_INPUT_FIELDS - set(columns))
    if missing:
        raise SystemExit(f"Review manifest missing columns: {missing}")
    try:
        selected = accepted_rows(rows, check_paths=not args.skip_path_checks)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not selected:
        raise SystemExit("No accepted, nonexcluded scans were found.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(selected)
    status_counts = Counter(row["roi_review_status"] for row in selected)
    print(f"Wrote: {destination}")
    print(f"Accepted scans: {len(selected)}")
    print(f"Accepted subjects: {len({row['patient_id'] for row in selected})}")
    print(f"Review statuses: {dict(sorted(status_counts.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
