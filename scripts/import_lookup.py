#!/usr/bin/env python3
"""
Stage 01: Import and normalize the cohort lookup Excel.

Purpose
-------
This script converts the original patient-level Excel lookup into normalized
CSV metadata files that the downstream pipeline can use reproducibly.

What this script does
---------------------
1. Reads the input Excel lookup file.
2. Validates that the required columns are present.
3. Normalizes key fields:
   - MRN -> string
   - accession columns -> string
   - lesion lobe -> uppercase string
   - dates -> YYYY-MM-DD
   - blanks / #NULL! / invalid values -> empty string
4. Adds a stable local `patient_id` column.
5. Expands the patient-level lookup into one row per expected scan:
   - CT2
   - CT1
   - CT0
6. Automatically collapses exact duplicate scans within a patient when the
   accession and date are the same.
7. Builds a validation report for lookup issues that should be reviewed before
   raw CT matching.
8. Writes normalized metadata CSVs under the cohort output folder.

Expected input
--------------
- A cohort-specific Excel file with columns such as:
  `MRN`, `DateOfSurgery`, `CT2_Accession`, `CT2_Date`,
  `CT1_Accession`, `CT1_Date`, `CT0_Accession`, `CT0_Date`,
  `LesionLobe`

Outputs
-------
Written under `<cohort_root>/metadata/`:

- `lookup_import.csv`
  Normalized patient-level version of the original lookup.

- `manifest_expected_scans.csv`
  One row per expected scan accession for downstream matching against
  the raw CT filesystem. Exact duplicate scans within a patient are collapsed
  automatically if accession and date are the same.

- `lookup_validation_issues.csv`
  Validation findings such as duplicate accession within patient, missing MRN,
  missing lesion lobe, or accession present with missing scan date.

How to run
----------
Example:

```bash
PYTHONPATH=src python scripts/import_lookup.py \
  --lookup-xlsx /path/to/deidentified_lookup.xlsx \
  --cohort training_internal \
  --cohort-root /path/to/cohort
```

Recommended working pattern
---------------------------
Run this first for each cohort before touching raw CT data. This script defines
the expected scan list that all later stages will use.
"""

from __future__ import annotations

import argparse

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs
from ct_preprocess_patch.lookup import (
    build_lookup_validation_issues,
    expand_expected_scans,
    load_lookup_dataframe,
    normalize_lookup_dataframe,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookup-xlsx", required=True, help="Input Excel lookup file.")
    ap.add_argument("--cohort", required=True, help="Cohort name, e.g. training_internal.")
    ap.add_argument("--cohort-root", required=True, help="Output root for this cohort.")
    args = ap.parse_args()

    lookup_xlsx = resolve_path(args.lookup_xlsx)
    cohort_root = resolve_path(args.cohort_root)

    dirs = ensure_cohort_dirs(cohort_root)
    metadata_dir = dirs["metadata"]

    raw_df = load_lookup_dataframe(lookup_xlsx)
    norm_df = normalize_lookup_dataframe(raw_df)
    expected_df = expand_expected_scans(norm_df)
    issues_df = build_lookup_validation_issues(norm_df, expected_df)

    norm_df.to_csv(metadata_dir / "lookup_import.csv", index=False)
    expected_df.to_csv(metadata_dir / "manifest_expected_scans.csv", index=False)
    issues_df.to_csv(metadata_dir / "lookup_validation_issues.csv", index=False)

    print(f"[OK] cohort={args.cohort}")
    print(f"[OK] lookup rows: {len(norm_df)}")
    print(f"[OK] expected scans: {len(expected_df)}")
    print(f"[OK] validation issues: {len(issues_df)}")
    print(f"[OK] wrote: {metadata_dir / 'lookup_import.csv'}")
    print(f"[OK] wrote: {metadata_dir / 'manifest_expected_scans.csv'}")
    print(f"[OK] wrote: {metadata_dir / 'lookup_validation_issues.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
