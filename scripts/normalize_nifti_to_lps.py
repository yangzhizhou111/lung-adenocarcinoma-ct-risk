#!/usr/bin/env python3
"""
Stage 06: Normalize converted CT NIfTIs to LPS orientation.

Purpose
-------
This script standardizes the orientation of converted CT NIfTIs to LPS,
matching the prior preprocessing workflow.

What this script does
---------------------
1. Reads the current master manifest.
2. Keeps scans with `nifti_created == 1`.
3. Checks each canonical CT NIfTI orientation.
4. If needed, reorients the image to LPS in place.
5. Updates the manifest incrementally so interrupted runs can resume.

Outputs
-------
- In-place orientation normalization of:
  `nifti/<MRN>/<ACCESSION>/ct.nii.gz`
- Updated `metadata/manifest_scan_status.csv`
- Orientation status CSV under `reports/`

How to run
----------
```bash
PYTHONPATH=src python scripts/normalize_nifti_to_lps.py \
  --cohort-root /path/to/cohort
```
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs


def ensure_lps_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    defaults = {
        "nifti_lps_normalized": "0",
        "nifti_lps_status": "",
        "nifti_lps_reason": "",
        "nifti_axcodes_before": "",
        "nifti_axcodes_after": "",
    }
    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default
    return out


def safe_axcodes(affine) -> str:
    """Return affine axis codes as a compact string, replacing unknown axes with '?'."""
    codes = nib.aff2axcodes(affine)
    return "".join(c if c is not None else "?" for c in codes)


def _write_nifti_inplace(nii_path: Path, img: nib.spatialimages.SpatialImage) -> None:
    if str(nii_path).endswith(".nii.gz"):
        tmp = nii_path.with_name(nii_path.name + ".tmp.nii.gz")
    elif str(nii_path).endswith(".nii"):
        tmp = nii_path.with_name(nii_path.name + ".tmp.nii")
    else:
        tmp = nii_path.with_name(nii_path.name + ".tmp.nii.gz")
    nib.save(img, str(tmp))
    tmp.replace(nii_path)


def salvage_4d_inplace(nii_path: Path, rel_tol: float = 1e-6, abs_tol: float = 1e-3) -> str:
    """Reduce clearly duplicate 4D CT exports to a 3D volume in place.

    Rules:
    - (X, Y, Z, 1): squeeze the singleton volume.
    - (X, Y, Z, 2): keep volume 0 only if the two volumes are numerically identical
      up to a very small tolerance.
    - all other 4D cases remain failures.
    """
    img = nib.load(str(nii_path))
    data = np.asarray(img.dataobj)

    if data.ndim != 4:
        return "not_4d"
    if data.shape[3] == 1:
        out = nib.Nifti1Image(data[..., 0], img.affine, header=img.header.copy())
        out.set_data_dtype(img.get_data_dtype())
        _write_nifti_inplace(nii_path, out)
        return "squeezed_4d_singleton"
    if data.shape[3] == 2:
        v0 = np.asarray(data[..., 0], dtype=np.float32)
        v1 = np.asarray(data[..., 1], dtype=np.float32)
        if np.allclose(v0, v1, rtol=rel_tol, atol=abs_tol, equal_nan=True):
            out = nib.Nifti1Image(v0, img.affine, header=img.header.copy())
            out.set_data_dtype(img.get_data_dtype())
            _write_nifti_inplace(nii_path, out)
            return "reduced_4d_duplicate_pair"
        return "4d_pair_nonduplicate"
    return f"4d_unsupported_t{data.shape[3]}"


def to_lps_inplace(nii_path: Path) -> tuple[bool, str, str, str]:
    img = nib.load(str(nii_path))
    if np.asarray(img.dataobj).ndim == 4:
        salvage_reason = salvage_4d_inplace(nii_path)
        if salvage_reason in {"squeezed_4d_singleton", "reduced_4d_duplicate_pair"}:
            img = nib.load(str(nii_path))
        else:
            raise ValueError(salvage_reason)
    else:
        salvage_reason = ""

    before = safe_axcodes(img.affine)
    if before == "LPS":
        return False, before, before, salvage_reason

    in_ornt = nib.orientations.io_orientation(img.affine)
    out_ornt = nib.orientations.axcodes2ornt(("L", "P", "S"))
    xfm = nib.orientations.ornt_transform(in_ornt, out_ornt)

    data = img.get_fdata(dtype=None)
    data2 = nib.orientations.apply_orientation(data, xfm)
    aff2 = img.affine @ nib.orientations.inv_ornt_aff(xfm, img.shape)

    out = nib.Nifti1Image(data2, aff2, header=img.header.copy())
    out.set_data_dtype(img.get_data_dtype())
    _write_nifti_inplace(nii_path, out)

    after = safe_axcodes(nib.load(str(nii_path)).affine)
    return True, before, after, salvage_reason


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True, help="Cohort output root.")
    ap.add_argument(
        "--accession-list",
        default="",
        help="Optional text file containing one accession per line. If provided, only these accessions are processed.",
    )
    ap.add_argument(
        "--only-unfinished",
        type=int,
        default=1,
        help="If 1, skip rows already marked nifti_lps_normalized == 1. Default: 1.",
    )
    ap.add_argument(
        "--checkpoint-every",
        type=int,
        default=25,
        help="Write manifest and status CSV every N processed accessions.",
    )
    args = ap.parse_args()

    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)

    manifest_path = dirs["metadata"] / "manifest_scan_status.csv"
    if not manifest_path.exists():
        raise SystemExit(f"Missing master manifest: {manifest_path}")

    manifest_df = pd.read_csv(manifest_path, dtype=str).fillna("")
    manifest_df = ensure_lps_columns(manifest_df)

    work_df = manifest_df[manifest_df["nifti_created"] == "1"].copy()
    if args.accession_list:
        accession_list_path = resolve_path(args.accession_list)
        with open(accession_list_path) as f:
            accessions = {line.strip() for line in f if line.strip()}
        work_df = work_df[work_df["original_accession"].isin(accessions)].copy()
    if int(args.only_unfinished) == 1:
        work_df = work_df[work_df["nifti_lps_normalized"] != "1"].copy()
    work_df = work_df.reset_index().rename(columns={"index": "manifest_row_index"})
    total = len(work_df)

    status_rows: list[dict[str, object]] = []
    status_path = dirs["reports"] / "nifti_lps_status.csv"

    def write_checkpoint(processed_count: int) -> None:
        status_df = pd.DataFrame(status_rows)
        if status_path.exists():
            old_status_df = pd.read_csv(status_path, dtype=str).fillna("")
            if not status_df.empty:
                processed_keys = status_df[["mrn", "accession"]].drop_duplicates()
                old_status_df = old_status_df.merge(
                    processed_keys.assign(_drop="1"),
                    on=["mrn", "accession"],
                    how="left",
                )
                old_status_df = old_status_df[old_status_df["_drop"] != "1"].drop(columns=["_drop"])
            status_df = pd.concat([old_status_df, status_df], ignore_index=True)

        manifest_df.to_csv(manifest_path, index=False)
        status_df.to_csv(status_path, index=False)
        print(f"[CHECKPOINT] wrote progress at {processed_count}/{total}", flush=True)

    for i, row in enumerate(work_df.itertuples(index=False), start=1):
        mrn = str(row.mrn)
        accession = str(row.original_accession)
        nifti_path = Path(str(row.nifti_path))
        manifest_idx = int(row.manifest_row_index)

        print(f"[{i}/{total}] Normalize mrn={mrn} accession={accession}", flush=True)

        if not nifti_path.exists():
            manifest_df.at[manifest_idx, "nifti_lps_normalized"] = "0"
            manifest_df.at[manifest_idx, "nifti_lps_status"] = "failed"
            manifest_df.at[manifest_idx, "nifti_lps_reason"] = "missing_nifti_path"
            status_rows.append(
                {
                    "mrn": mrn,
                    "accession": accession,
                    "status": "failed",
                    "reason": "missing_nifti_path",
                    "nifti_path": str(nifti_path),
                }
            )
            print(f"[{i}/{total}] FAIL missing_nifti_path mrn={mrn} accession={accession}", flush=True)
            if args.checkpoint_every > 0 and (i % args.checkpoint_every == 0):
                write_checkpoint(i)
            continue

        try:
            changed, before, after, salvage_reason = to_lps_inplace(nifti_path)
        except Exception as e:
            manifest_df.at[manifest_idx, "nifti_lps_normalized"] = "0"
            manifest_df.at[manifest_idx, "nifti_lps_status"] = "failed"
            manifest_df.at[manifest_idx, "nifti_lps_reason"] = f"exception:{e}"
            status_rows.append(
                {
                    "mrn": mrn,
                    "accession": accession,
                    "status": "failed",
                    "reason": f"exception:{e}",
                    "nifti_path": str(nifti_path),
                }
            )
            print(f"[{i}/{total}] FAIL exception mrn={mrn} accession={accession}", flush=True)
            if args.checkpoint_every > 0 and (i % args.checkpoint_every == 0):
                write_checkpoint(i)
            continue

        manifest_df.at[manifest_idx, "nifti_lps_normalized"] = "1"
        manifest_df.at[manifest_idx, "nifti_lps_status"] = "normalized" if changed else "already_lps"
        manifest_df.at[manifest_idx, "nifti_lps_reason"] = salvage_reason or "success"
        manifest_df.at[manifest_idx, "nifti_axcodes_before"] = before
        manifest_df.at[manifest_idx, "nifti_axcodes_after"] = after
        status_rows.append(
            {
                "mrn": mrn,
                "accession": accession,
                "status": "normalized" if changed else "already_lps",
                "reason": salvage_reason or "success",
                "nifti_path": str(nifti_path),
                "axcodes_before": before,
                "axcodes_after": after,
            }
        )
        print(f"[{i}/{total}] DONE mrn={mrn} accession={accession} {before}->{after}", flush=True)

        if args.checkpoint_every > 0 and (i % args.checkpoint_every == 0):
            write_checkpoint(i)

    write_checkpoint(total)

    nifti_df = manifest_df[manifest_df["nifti_created"] == "1"].copy()
    print(f"[OK] eligible nifti scans: {len(nifti_df)}")
    print(f"[OK] LPS-complete scans: {int((nifti_df['nifti_lps_normalized'].astype(str) == '1').sum())}")
    print(f"[OK] LPS-pending/failed scans: {int((nifti_df['nifti_lps_normalized'].astype(str) != '1').sum())}")
    print(f"[OK] updated: {manifest_path}")
    print(f"[OK] wrote: {status_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
