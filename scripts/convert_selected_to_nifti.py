#!/usr/bin/env python3
"""
Stage 05: Convert selected axial DICOM series to NIfTI.

Purpose
-------
This script converts one selected axial CT series per accession into a canonical
NIfTI output at:
`nifti/<MRN>/<ACCESSION>/ct.nii.gz`

What this script does
---------------------
1. Reads the current master manifest.
2. Keeps scans with `scan_found == 1` and `series_selected == 1`.
3. Runs `dcm2niix` on the selected series directory.
4. Requires exactly one NIfTI output from conversion.
5. Moves the converted image to the canonical output path:
   `nifti/<MRN>/<ACCESSION>/ct.nii.gz`
6. Copies any generated JSON sidecar to:
   `nifti/<MRN>/<ACCESSION>/ct.json`
7. Updates the manifest incrementally so interrupted runs can resume.

Outputs
-------
- Canonical NIfTI file per successfully converted accession.
- Updated `metadata/manifest_scan_status.csv`
- Conversion status CSV under `reports/`

How to run
----------
```bash
PYTHONPATH=src python scripts/convert_selected_to_nifti.py \
  --cohort-root /path/to/cohort
```
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs


def ensure_nifti_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    defaults = {
        "nifti_created": "0",
        "nifti_conversion_status": "",
        "nifti_conversion_reason": "",
        "nifti_json_path": "",
    }
    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default
    return out


def run_dcm2niix(series_dir: Path, temp_outdir: Path) -> tuple[list[Path], list[Path], str]:
    cmd = [
        "dcm2niix",
        "-z",
        "y",
        "-f",
        "ct",
        "-o",
        str(temp_outdir),
        str(series_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    nii_files = sorted(list(temp_outdir.glob("*.nii")) + list(temp_outdir.glob("*.nii.gz")))
    json_files = sorted(list(temp_outdir.glob("*.json")))
    stderr_tail = "\n".join((proc.stderr or "").strip().splitlines()[-20:])
    stdout_tail = "\n".join((proc.stdout or "").strip().splitlines()[-20:])
    tail = "\n".join(x for x in [stdout_tail, stderr_tail] if x).strip()
    return nii_files, json_files, tail


def needs_gdcmconv_fallback(log_tail: str) -> bool:
    text = str(log_tail)
    return (
        "Unable to decode 16-bit images with Transfer Syntax" in text
        or "decompress with dcmdjpg or gdcmconv" in text
    )


def decompress_series_with_gdcmconv(series_dir: Path, temp_root: Path) -> Path:
    """
    Decompress one DICOM series into a temporary directory using gdcmconv.
    """
    if shutil.which("gdcmconv") is None:
        raise RuntimeError("gdcmconv not found in PATH.")

    out_dir = temp_root / "gdcmconv_decompressed"
    out_dir.mkdir(parents=True, exist_ok=True)

    for src in sorted([p for p in series_dir.iterdir() if p.is_file()], key=lambda p: p.name):
        dst = out_dir / src.name
        cmd = ["gdcmconv", "--raw", str(src), str(dst)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            stderr_tail = "\n".join((proc.stderr or "").strip().splitlines()[-10:])
            raise RuntimeError(f"gdcmconv failed for {src.name}: {stderr_tail}")

    return out_dir


def choose_primary_nifti(nii_files: list[Path]) -> tuple[Path | None, str]:
    """
    Choose the primary CT NIfTI from dcm2niix outputs.

    Policy:
    - If exactly one NIfTI exists, use it.
    - If multiple exist, ignore ROI-labeled or equalization derivatives such as
      *_ROI1.nii.gz or *_Eq_1.nii.gz.
    - If exactly one non-ROI NIfTI remains, use it.
    - Otherwise fail and report how many candidates remain.
    """
    if len(nii_files) == 1:
        return nii_files[0], "single_output"

    primary = [
        p for p in nii_files
        if "_ROI" not in p.stem and "_ROI" not in p.name and "_Eq_" not in p.stem and "_Eq_" not in p.name
    ]
    if len(primary) == 1:
        return primary[0], "ignored_roi_eq_derivatives"

    return None, f"expected_1_primary_nifti_found_{len(primary) if primary else len(nii_files)}"


def _save_nifti_atomic(dst_path: Path, img: nib.spatialimages.SpatialImage) -> None:
    if str(dst_path).endswith(".nii.gz"):
        tmp = dst_path.with_name(dst_path.name + ".tmp.nii.gz")
    elif str(dst_path).endswith(".nii"):
        tmp = dst_path.with_name(dst_path.name + ".tmp.nii")
    else:
        tmp = dst_path.with_name(dst_path.name + ".tmp.nii.gz")
    nib.save(img, str(tmp))
    tmp.replace(dst_path)


def salvage_duplicate_4d_inplace(
    nii_path: Path,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-3,
) -> str:
    """
    Reduce clearly duplicate 4D CT exports to 3D in place.

    Rules:
    - 3D input: no-op
    - (X,Y,Z,1): squeeze to 3D
    - (X,Y,Z,2): keep volume 0 only if both volumes are numerically identical
    - all other 4D shapes: leave unchanged and report unsupported
    """
    img = nib.load(str(nii_path))
    data = np.asarray(img.dataobj)

    if data.ndim == 3:
        return "already_3d"
    if data.ndim != 4:
        return f"unsupported_ndim_{data.ndim}"
    if data.shape[3] == 1:
        out = nib.Nifti1Image(data[..., 0], img.affine, header=img.header.copy())
        out.set_data_dtype(img.get_data_dtype())
        _save_nifti_atomic(nii_path, out)
        return "squeezed_4d_singleton"
    if data.shape[3] == 2:
        v0 = np.asarray(data[..., 0], dtype=np.float32)
        v1 = np.asarray(data[..., 1], dtype=np.float32)
        if np.allclose(v0, v1, rtol=rel_tol, atol=abs_tol, equal_nan=True):
            out = nib.Nifti1Image(v0, img.affine, header=img.header.copy())
            out.set_data_dtype(img.get_data_dtype())
            _save_nifti_atomic(nii_path, out)
            return "reduced_4d_duplicate_pair"
        return "4d_pair_nonduplicate"
    return f"4d_unsupported_t{data.shape[3]}"


def split_series_dir_by_uid(series_dir: Path, temp_root: Path) -> tuple[Path, str, int]:
    """
    Return a directory containing one UID-specific subset if multiple SeriesInstanceUIDs exist.

    Policy:
    - one UID only: use original directory
    - multiple UIDs: choose the largest UID group
    - ties for largest group: choose lexicographically smallest UID for deterministic behavior
    """
    files = sorted([p for p in series_dir.iterdir() if p.is_file()], key=lambda p: p.name)
    uid_to_files: dict[str, list[Path]] = {}

    for file_path in files:
        try:
            ds = pydicom.dcmread(str(file_path), stop_before_pixels=True, force=True)
        except Exception:
            continue
        uid = str(getattr(ds, "SeriesInstanceUID", "")).strip()
        if not uid:
            uid = "__MISSING_UID__"
        uid_to_files.setdefault(uid, []).append(file_path)

    if not uid_to_files:
        return series_dir, "no_uid_grouping", 0

    if len(uid_to_files) == 1:
        only_uid = next(iter(uid_to_files))
        return series_dir, only_uid, len(uid_to_files[only_uid])

    counts = Counter({uid: len(paths) for uid, paths in uid_to_files.items()})
    max_count = max(counts.values())
    tied_uids = sorted([uid for uid, count in counts.items() if count == max_count])
    chosen_uid = tied_uids[0]

    chosen_dir = temp_root / "uid_subset"
    chosen_dir.mkdir(parents=True, exist_ok=True)
    for src in uid_to_files[chosen_uid]:
        shutil.copy2(src, chosen_dir / src.name)
    return chosen_dir, chosen_uid, len(uid_to_files[chosen_uid])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True, help="Cohort output root.")
    ap.add_argument(
        "--accession-list",
        default="",
        help="Optional text file containing one accession per line. If provided, only these accessions are processed.",
    )
    ap.add_argument(
        "--only-unconverted",
        type=int,
        default=1,
        help="If 1, skip rows already marked nifti_created == 1. Default: 1.",
    )
    ap.add_argument(
        "--overwrite-existing",
        type=int,
        default=0,
        help="If 1, reconvert targeted accessions even if ct.nii.gz already exists.",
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

    if shutil.which("dcm2niix") is None:
        raise SystemExit("dcm2niix not found in PATH.")

    manifest_df = pd.read_csv(manifest_path, dtype=str).fillna("")
    manifest_df = ensure_nifti_columns(manifest_df)

    work_df = manifest_df[
        (manifest_df["scan_found"] == "1") & (manifest_df["series_selected"] == "1")
    ].copy()
    if args.accession_list:
        accession_list_path = resolve_path(args.accession_list)
        with open(accession_list_path) as f:
            accessions = {line.strip() for line in f if line.strip()}
        work_df = work_df[work_df["original_accession"].isin(accessions)].copy()
    if int(args.only_unconverted) == 1:
        work_df = work_df[work_df["nifti_created"] != "1"].copy()
    work_df = work_df.reset_index().rename(columns={"index": "manifest_row_index"})
    total = len(work_df)

    status_rows: list[dict[str, object]] = []
    status_path = dirs["reports"] / "nifti_conversion_status.csv"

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
        series_dir = Path(str(row.selected_series_path))
        out_path = Path(str(row.nifti_path))
        out_dir = out_path.parent
        json_path = out_dir / "ct.json"
        manifest_idx = int(row.manifest_row_index)

        print(f"[{i}/{total}] Convert mrn={mrn} accession={accession}", flush=True)

        if out_path.exists() and int(args.overwrite_existing) != 1:
            manifest_df.at[manifest_idx, "nifti_created"] = "1"
            manifest_df.at[manifest_idx, "nifti_conversion_status"] = "converted"
            manifest_df.at[manifest_idx, "nifti_conversion_reason"] = "existing_output"
            manifest_df.at[manifest_idx, "nifti_json_path"] = str(json_path) if json_path.exists() else ""
            status_rows.append(
                {
                    "mrn": mrn,
                    "accession": accession,
                    "status": "converted",
                    "reason": "existing_output",
                    "series_dir": str(series_dir),
                    "nifti_path": str(out_path),
                }
            )
            print(f"[{i}/{total}] SKIP existing_output mrn={mrn} accession={accession}", flush=True)
            if args.checkpoint_every > 0 and (i % args.checkpoint_every == 0):
                write_checkpoint(i)
            continue

        if out_path.exists() and int(args.overwrite_existing) == 1:
            out_path.unlink()
        if json_path.exists() and int(args.overwrite_existing) == 1:
            json_path.unlink()

        if not series_dir.is_dir():
            manifest_df.at[manifest_idx, "nifti_created"] = "0"
            manifest_df.at[manifest_idx, "nifti_conversion_status"] = "failed"
            manifest_df.at[manifest_idx, "nifti_conversion_reason"] = "missing_selected_series_dir"
            status_rows.append(
                {
                    "mrn": mrn,
                    "accession": accession,
                    "status": "failed",
                    "reason": "missing_selected_series_dir",
                    "series_dir": str(series_dir),
                    "nifti_path": str(out_path),
                }
            )
            print(f"[{i}/{total}] FAIL missing_selected_series_dir mrn={mrn} accession={accession}", flush=True)
            if args.checkpoint_every > 0 and (i % args.checkpoint_every == 0):
                write_checkpoint(i)
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"dcm2niix_{accession}_") as tmpdir:
            temp_outdir = Path(tmpdir)
            convert_dir, chosen_uid, chosen_uid_count = split_series_dir_by_uid(series_dir, temp_outdir)
            nii_files, json_files, tail = run_dcm2niix(convert_dir, temp_outdir)

            if len(nii_files) == 0 and needs_gdcmconv_fallback(tail):
                try:
                    decompressed_dir = decompress_series_with_gdcmconv(convert_dir, temp_outdir)
                    nii_files, json_files, tail2 = run_dcm2niix(decompressed_dir, temp_outdir)
                    tail = "\n".join(x for x in [tail, "[gdcmconv fallback]", tail2] if x)
                except Exception as e:
                    tail = "\n".join(x for x in [tail, f"[gdcmconv fallback failed] {e}"] if x)

            chosen_nii, choose_reason = choose_primary_nifti(nii_files)
            if chosen_nii is None:
                manifest_df.at[manifest_idx, "nifti_created"] = "0"
                manifest_df.at[manifest_idx, "nifti_conversion_status"] = "failed"
                manifest_df.at[manifest_idx, "nifti_conversion_reason"] = choose_reason
                status_rows.append(
                    {
                        "mrn": mrn,
                        "accession": accession,
                        "status": "failed",
                        "reason": choose_reason,
                        "series_dir": str(series_dir),
                        "nifti_path": str(out_path),
                        "chosen_uid": chosen_uid,
                        "chosen_uid_count": chosen_uid_count,
                        "log_tail": tail,
                    }
                )
                print(
                    f"[{i}/{total}] FAIL {choose_reason} mrn={mrn} accession={accession}",
                    flush=True,
                )
                if args.checkpoint_every > 0 and (i % args.checkpoint_every == 0):
                    write_checkpoint(i)
                continue

            shutil.move(str(chosen_nii), str(out_path))
            salvage_reason = salvage_duplicate_4d_inplace(out_path)
            if json_files:
                shutil.move(str(json_files[0]), str(json_path))

        manifest_df.at[manifest_idx, "nifti_created"] = "1"
        manifest_df.at[manifest_idx, "nifti_conversion_status"] = "converted"
        manifest_df.at[manifest_idx, "nifti_conversion_reason"] = salvage_reason
        manifest_df.at[manifest_idx, "nifti_json_path"] = str(json_path) if json_path.exists() else ""
        status_rows.append(
            {
                "mrn": mrn,
                "accession": accession,
                "status": "converted",
                "reason": f"{choose_reason};{salvage_reason}",
                "series_dir": str(series_dir),
                "chosen_uid": chosen_uid,
                "chosen_uid_count": chosen_uid_count,
                "nifti_path": str(out_path),
            }
        )
        print(f"[{i}/{total}] DONE mrn={mrn} accession={accession}", flush=True)

        if args.checkpoint_every > 0 and (i % args.checkpoint_every == 0):
            write_checkpoint(i)

    write_checkpoint(total)

    selected_df = manifest_df[(manifest_df["scan_found"] == "1") & (manifest_df["series_selected"] == "1")].copy()
    print(f"[OK] eligible selected scans: {len(selected_df)}")
    print(f"[OK] converted NIfTI scans: {int((selected_df['nifti_created'].astype(str) == '1').sum())}")
    print(f"[OK] failed NIfTI scans: {int((selected_df['nifti_created'].astype(str) != '1').sum())}")
    print(f"[OK] updated: {manifest_path}")
    print(f"[OK] wrote: {status_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
