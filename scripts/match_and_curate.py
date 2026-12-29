#!/usr/bin/env python3
"""
Stage 03: Match expected scans and build the curated CT tree.

Purpose
-------
This script joins the expected scan manifest from the lookup file with the raw
CT accession inventory found on disk. It then prepares a corrected curated tree
organized by the trusted lookup MRN and accession.

What this script does
---------------------
1. Reads:
   - `manifest_expected_scans.csv`
   - `manifest_found_accessions.csv`
2. Matches scans by accession number.
3. Detects missing accessions and simple duplicate accession matches.
4. Builds the scan-level master manifest that will drive downstream stages.
5. Precomputes standard output paths for each scan:
   - curated CT location
   - future NIfTI path
   - future lobe mask path
   - future ROI review files
   - future patch path
6. Materializes the curated CT folder tree using one of:
   - `copy`
   - `symlink`
   - `none`
7. Writes the master manifest and missing-scan report.

Expected inputs
---------------
Under `<cohort_root>/metadata/`:

- `manifest_expected_scans.csv`
- `manifest_found_accessions.csv`

Outputs
-------
Written under the cohort root:

- `metadata/manifest_scan_status.csv`
  Master scan-level tracking table for the pipeline.

- `metadata/manifest_curated_scans.csv`
  Same initial curated manifest written explicitly as a curation-stage output.

- `reports/missing_accessions.csv`
  Expected scans that were missing or ambiguous at match time.

- `raw_ct_curated/<MRN>/<ACCESSION>/CT/...`
  Corrected curated CT tree, if `--copy-mode` is `copy` or `symlink`.

How to run
----------
Example with physical copies:

```bash
PYTHONPATH=src python scripts/match_and_curate.py \
  --cohort training_internal \
  --cohort-root /path/to/cohort \
  --copy-mode copy
```

Example with symlinks during dry-run development:

```bash
PYTHONPATH=src python scripts/match_and_curate.py \
  --cohort training_internal \
  --cohort-root /path/to/cohort \
  --copy-mode symlink
```

Reproducibility notes
---------------------
- The lookup MRN is treated as authoritative.
- The accession is treated as the match key.
- Missing or ambiguous scans are recorded in the manifest instead of being
  silently dropped.
- Downstream stages should only rely on `manifest_scan_status.csv`, not on
  ad hoc directory guessing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs
from ct_preprocess_patch.match import build_curated_manifest, copy_curated_cts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="", help="Optional cohort name override.")
    ap.add_argument("--cohort-root", required=True, help="Output root for this cohort.")
    ap.add_argument(
        "--copy-mode",
        default="copy",
        choices=["copy", "symlink", "none"],
        help="How to materialize curated CT folders.",
    )
    args = ap.parse_args()

    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)
    metadata_dir = dirs["metadata"]

    expected_csv = metadata_dir / "manifest_expected_scans.csv"
    found_csv = metadata_dir / "manifest_found_accessions.csv"
    if not expected_csv.exists():
        raise SystemExit(f"Missing expected scan manifest: {expected_csv}")
    if not found_csv.exists():
        raise SystemExit(f"Missing found accession manifest: {found_csv}")

    expected_df = pd.read_csv(expected_csv, dtype=str).fillna("")
    found_df = pd.read_csv(found_csv, dtype=str).fillna("")
    if "n_series_dirs" in found_df.columns:
        found_df["n_series_dirs"] = found_df["n_series_dirs"].astype(str)

    cohort_name = args.cohort.strip() or Path(cohort_root).name
    manifest_df = build_curated_manifest(
        expected_df=expected_df,
        found_df=found_df,
        cohort_name=cohort_name,
        curated_root=dirs["raw_ct_curated"],
        roi_root=dirs["roi_review"],
        patches_root=dirs["patches"],
        nifti_root=dirs["nifti"],
        lobe_masks_root=dirs["lobe_masks"],
    )

    manifest_df = copy_curated_cts(manifest_df, copy_mode=args.copy_mode)

    manifest_path = metadata_dir / "manifest_scan_status.csv"
    missing_path = dirs["reports"] / "missing_accessions.csv"
    curated_path = metadata_dir / "manifest_curated_scans.csv"

    manifest_df.to_csv(manifest_path, index=False)
    manifest_df.to_csv(curated_path, index=False)
    manifest_df[manifest_df["scan_found"] != 1].to_csv(missing_path, index=False)

    print(f"[OK] cohort={cohort_name}")
    print(f"[OK] manifest rows: {len(manifest_df)}")
    print(f"[OK] found scans: {int((manifest_df['scan_found'] == 1).sum())}")
    print(f"[OK] missing or ambiguous scans: {int((manifest_df['scan_found'] != 1).sum())}")
    print(f"[OK] wrote: {manifest_path}")
    print(f"[OK] wrote: {missing_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
