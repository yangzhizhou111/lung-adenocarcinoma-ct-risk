#!/usr/bin/env python3
"""
Stage 02: Inventory raw CT folders by accession.

Purpose
-------
This script scans the raw CT directory tree and records which accession folders
actually exist on disk, independent of whether the raw MRN folder names are
correct.

What this script does
---------------------
1. Recursively inspects the raw CT root at the first two directory levels:
   - `<raw_ct_root>/<raw_mrn_folder>/<accession>/CT/...`
2. Keeps only accession folders that contain a `CT/` directory.
3. Ignores non-CT branches such as `PR` and `PT`.
4. Counts how many series directories exist under each accession's `CT/` folder.
5. Writes an accession inventory CSV for downstream matching.

Expected input
--------------
- A raw CT root organized roughly like:
  `<raw_ct_root>/<raw_mrn_folder>/<accession>/CT/<series_dirs...>`

Outputs
-------
Written under `<cohort_root>/metadata/`:

- `manifest_found_accessions.csv`
  Inventory of raw CT accessions found on disk, including:
  - raw MRN folder name
  - accession
  - raw accession path
  - raw CT path
  - number of series directories

How to run
----------
Example:

```bash
PYTHONPATH=src python scripts/inventory_raw_ct.py \
  --raw-ct-root /path/to/raw_ct \
  --cohort-root /path/to/cohort
```

Recommended working pattern
---------------------------
Run this after `import_lookup.py`. The resulting inventory is used to match the
expected accessions from the lookup to the scans that actually exist on disk.
"""

from __future__ import annotations

import argparse

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.inventory import found_accessions_dataframe
from ct_preprocess_patch.io_utils import ensure_cohort_dirs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-ct-root", required=True, help="Root raw CT directory.")
    ap.add_argument("--cohort-root", required=True, help="Output root for this cohort.")
    args = ap.parse_args()

    raw_ct_root = resolve_path(args.raw_ct_root)
    cohort_root = resolve_path(args.cohort_root)

    dirs = ensure_cohort_dirs(cohort_root)
    metadata_dir = dirs["metadata"]

    found_df = found_accessions_dataframe(raw_ct_root)
    out_csv = metadata_dir / "manifest_found_accessions.csv"
    found_df.to_csv(out_csv, index=False)

    print(f"[OK] inventoried accessions: {len(found_df)}")
    print(f"[OK] wrote: {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
