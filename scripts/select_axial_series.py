#!/usr/bin/env python3
"""
Stage 04: Select one thin axial CT series per accession.

Purpose
-------
This script examines all CT series folders under the curated CT tree and picks
one best axial series per accession for downstream conversion and preprocessing.

What this script does
---------------------
1. Reads the current master manifest and keeps matched scans only.
2. Looks under:
   `raw_ct_curated/<MRN>/<ACCESSION>/CT/<series_dir>/`
3. For each series, samples up to N evenly distributed DICOM headers
   (default: 20) to estimate:
   - modality
   - dominant orientation
   - axial-likeness
   - dominant slice thickness
   - series description
   - mixed-orientation flag in the sampled files
4. Excludes obvious non-diagnostic series by description, such as scout, MIP,
   coronal, sagittal, and dose-report series.
5. Selects one best series per accession using configurable hard criteria:
   - CT modality
   - axial geometry
   - minimum slice count
   - maximum slice thickness
6. Full-scans the chosen series to quantify non-dominant orientation burden.
   This can be disabled for a faster first-pass selection run.
7. Writes per-series and per-accession outputs and updates the master manifest.
8. Can optionally rerun only on currently unselected matched scans for targeted
   recovery after rule changes.

Selection defaults
------------------
- `max_thickness_mm = 1.5`
- `min_slices = 50`
- `sample_slices = 20`
- `fullscan_mixture_check = off` is reasonable for a fast first pass

These are intentionally strict and can be relaxed later if attrition is too high.

Outputs
-------
Written under `<cohort_root>/series_selection/`:

- `series_inventory.csv`
  One row per series inspected.

- `selected_series.csv`
  One selected series per accession when selection succeeds.

Also updates:

- `metadata/manifest_scan_status.csv`
  Populates selected-series fields and series-selection status/reason.

How to run
----------
Example:

```bash
PYTHONPATH=src python scripts/select_axial_series.py \
  --cohort-root /path/to/cohort \
  --max-thickness-mm 1.5 \
  --min-slices 50 \
  --sample-slices 20
```

Target only currently unselected scans:

```bash
PYTHONPATH=src python scripts/select_axial_series.py \
  --cohort-root /path/to/cohort \
  --max-thickness-mm 1.5 \
  --min-slices 50 \
  --sample-slices 5 \
  --fullscan-mixture-check 0 \
  --only-unselected 1
```
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs
from ct_preprocess_patch.series_selection import (
    DEFAULT_EXCLUDE_KEYWORDS,
    ct_tree_has_any_files,
    ensure_series_selection_columns,
    full_scan_mixture_metrics,
    select_best_series,
    summarize_series,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True, help="Cohort output root.")
    ap.add_argument("--max-thickness-mm", type=float, default=1.5, help="Hard slice-thickness cutoff.")
    ap.add_argument("--min-slices", type=int, default=50, help="Hard minimum slice count.")
    ap.add_argument("--sample-slices", type=int, default=20, help="Headers sampled evenly across a series.")
    ap.add_argument("--axial-thresh", type=float, default=0.80, help="Minimum axial score.")
    ap.add_argument(
        "--accession-list",
        default="",
        help="Optional text file containing one accession per line. If provided, only these accessions are processed.",
    )
    ap.add_argument(
        "--only-unselected",
        type=int,
        default=0,
        help="If 1, process only matched scans where series_selected != 1.",
    )
    ap.add_argument(
        "--fullscan-mixture-check",
        type=int,
        default=0,
        help="If 1, full-scan the selected series to quantify mixed-orientation burden. Default 0 for speed.",
    )
    ap.add_argument(
        "--checkpoint-every",
        type=int,
        default=25,
        help="Write manifest and series-selection outputs every N processed accessions.",
    )
    ap.add_argument(
        "--mixed-fullscan-nondom-threshold",
        type=int,
        default=10,
        help="Flag the selected series if more than this many full-scan slices are non-dominant orientation.",
    )
    args = ap.parse_args()

    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)

    manifest_path = dirs["metadata"] / "manifest_scan_status.csv"
    if not manifest_path.exists():
        raise SystemExit(f"Missing master manifest: {manifest_path}")

    manifest_df = pd.read_csv(manifest_path, dtype=str).fillna("")
    manifest_df = ensure_series_selection_columns(manifest_df)

    work_df = manifest_df[manifest_df["scan_found"] == "1"].copy()
    if args.accession_list:
        accession_list_path = resolve_path(args.accession_list)
        with open(accession_list_path) as f:
            accessions = {line.strip() for line in f if line.strip()}
        work_df = work_df[work_df["original_accession"].isin(accessions)].copy()
    if int(args.only_unselected) == 1:
        work_df = work_df[work_df["series_selected"] != "1"].copy()
    work_df = work_df.reset_index().rename(columns={"index": "manifest_row_index"})
    total = len(work_df)

    series_rows: list[dict[str, object]] = []
    selected_rows: list[dict[str, object]] = []
    inventory_path = dirs["series_selection"] / "series_inventory.csv"
    selected_path = dirs["series_selection"] / "selected_series.csv"

    def write_checkpoint(processed_count: int) -> None:
        inventory_df = pd.DataFrame(series_rows)
        selected_df = pd.DataFrame(selected_rows)

        # Incremental reruns replace rows for processed accessions while preserving
        # previously computed rows for untouched accessions.
        if inventory_path.exists():
            old_inventory_df = pd.read_csv(inventory_path, dtype=str).fillna("")
            if not inventory_df.empty:
                processed_keys = inventory_df[["mrn", "accession"]].drop_duplicates()
                old_inventory_df = old_inventory_df.merge(
                    processed_keys.assign(_drop="1"),
                    on=["mrn", "accession"],
                    how="left",
                )
                old_inventory_df = old_inventory_df[old_inventory_df["_drop"] != "1"].drop(columns=["_drop"])
            inventory_df = pd.concat([old_inventory_df, inventory_df], ignore_index=True)

        if selected_path.exists():
            old_selected_df = pd.read_csv(selected_path, dtype=str).fillna("")
            if not work_df.empty:
                processed_keys = work_df.iloc[:processed_count][["mrn", "original_accession"]].drop_duplicates().rename(
                    columns={"original_accession": "accession"}
                )
                old_selected_df = old_selected_df.merge(
                    processed_keys.assign(_drop="1"),
                    on=["mrn", "accession"],
                    how="left",
                )
                old_selected_df = old_selected_df[old_selected_df["_drop"] != "1"].drop(columns=["_drop"])
            selected_df = pd.concat([old_selected_df, selected_df], ignore_index=True)

        inventory_df.to_csv(inventory_path, index=False)
        selected_df.to_csv(selected_path, index=False)
        manifest_df.to_csv(manifest_path, index=False)
        print(f"[CHECKPOINT] wrote progress at {processed_count}/{total}", flush=True)

    for i, row in enumerate(work_df.itertuples(index=False), start=1):
        ct_root = Path(str(row.curated_ct_path))
        mrn = str(row.mrn)
        accession = str(row.original_accession)

        print(f"[{i}/{total}] Inspect mrn={mrn} accession={accession}", flush=True)

        manifest_idx = int(row.manifest_row_index)
        if not ct_root.is_dir():
            manifest_df.at[manifest_idx, "series_selected"] = "0"
            manifest_df.at[manifest_idx, "series_selection_status"] = "failed"
            manifest_df.at[manifest_idx, "series_selection_reason"] = "missing_curated_ct_dir"
            print(f"[{i}/{total}] FAIL missing_curated_ct_dir mrn={mrn} accession={accession}", flush=True)
            continue

        if not ct_tree_has_any_files(ct_root):
            manifest_df.at[manifest_idx, "series_selected"] = "0"
            manifest_df.at[manifest_idx, "series_selection_status"] = "failed"
            manifest_df.at[manifest_idx, "series_selection_reason"] = "empty_ct_tree"
            print(f"[{i}/{total}] FAIL empty_ct_tree mrn={mrn} accession={accession}", flush=True)
            continue

        series_dirs = sorted([p for p in ct_root.iterdir() if p.is_dir()], key=lambda p: p.name)
        per_acc_rows: list[dict[str, object]] = []

        for series_dir in series_dirs:
            summary = summarize_series(
                series_dir=series_dir,
                sample_n=args.sample_slices,
                axial_thresh=args.axial_thresh,
                exclude_keywords=DEFAULT_EXCLUDE_KEYWORDS,
            )
            summary["mrn"] = mrn
            summary["accession"] = accession
            per_acc_rows.append(summary)
            series_rows.append(summary)

        per_acc_df = pd.DataFrame(per_acc_rows)
        best, reason = select_best_series(
            series_df=per_acc_df,
            max_thickness_mm=args.max_thickness_mm,
            min_slices=args.min_slices,
        )

        manifest_df.at[manifest_idx, "series_selection_reason"] = reason
        if best is None:
            manifest_df.at[manifest_idx, "series_selected"] = "0"
            manifest_df.at[manifest_idx, "series_selection_status"] = "failed"
            print(f"[{i}/{total}] FAIL {reason} mrn={mrn} accession={accession}", flush=True)
            continue

        if int(args.fullscan_mixture_check) == 1:
            metrics = full_scan_mixture_metrics(Path(str(best["series_dir"])), str(best["dominant_iop"]))
            mixed_flag = int(metrics["full_nondom_iop"] > int(args.mixed_fullscan_nondom_threshold))
        else:
            metrics = {"full_n_ct": "", "full_n_iop_missing": "", "full_nondom_iop": ""}
            mixed_flag = 0

        manifest_df.at[manifest_idx, "series_selected"] = "1"
        manifest_df.at[manifest_idx, "series_selection_status"] = "selected"
        manifest_df.at[manifest_idx, "selected_series_path"] = str(best["series_dir"])
        manifest_df.at[manifest_idx, "selected_series_desc"] = str(best["series_description"])
        manifest_df.at[manifest_idx, "selected_series_thickness_mm"] = str(best["dominant_thickness_mm"])
        manifest_df.at[manifest_idx, "selected_series_n_files"] = str(best["n_files"])
        manifest_df.at[manifest_idx, "selected_series_mixed_flag"] = str(mixed_flag)
        manifest_df.at[manifest_idx, "selected_series_nondom_count"] = str(metrics["full_nondom_iop"])

        selected_rows.append(
            {
                "mrn": mrn,
                "accession": accession,
                "selected_series_path": str(best["series_dir"]),
                "selected_series_name": str(best["series_name"]),
                "selected_series_desc": str(best["series_description"]),
                "selected_series_thickness_mm": str(best["dominant_thickness_mm"]),
                "selected_series_n_files": str(best["n_files"]),
                "selected_series_axial_score": str(best["axial_score"]),
                "selected_series_mixed_sample_flag": str(best["mixed_sample_flag"]),
                "selected_series_mixed_fullscan_flag": str(mixed_flag),
                "selected_series_nondom_count": str(metrics["full_nondom_iop"]),
                "series_selection_reason": reason,
            }
        )
        print(
            f"[{i}/{total}] SELECT mrn={mrn} accession={accession} "
            f"thickness={best['dominant_thickness_mm']} n_files={best['n_files']} "
            f"series={best['series_name']}",
            flush=True,
        )
        if args.checkpoint_every > 0 and (i % args.checkpoint_every == 0):
            write_checkpoint(i)

    write_checkpoint(total)

    matched_df = manifest_df[manifest_df["scan_found"].astype(str) == "1"].copy()
    print(f"[OK] inspected scans: {total}")
    print(f"[OK] mode: {'only_unselected' if int(args.only_unselected) == 1 else 'full'}")
    print(f"[OK] selected scans: {int((matched_df['series_selected'].astype(str) == '1').sum())}")
    print(f"[OK] failed scans: {int((matched_df['series_selected'].astype(str) != '1').sum())}")
    print(f"[OK] wrote: {inventory_path}")
    print(f"[OK] wrote: {selected_path}")
    print(f"[OK] updated: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
