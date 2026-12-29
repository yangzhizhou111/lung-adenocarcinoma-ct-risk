#!/usr/bin/env python3
"""
Stage 07: QC for converted and LPS-normalized CT NIfTIs.

Purpose
-------
This script runs the project QC checks on usable CT NIfTIs before downstream
segmentation and ROI work.

Eligibility
-----------
Only scans with all of the following are QC-eligible:
- `scan_found == 1`
- `series_selected == 1`
- `nifti_created == 1`
- `nifti_lps_normalized == 1`

The malformed-conversion cases that failed LPS normalization are therefore
excluded from this QC stage by design.

QC criteria
-----------
1. NIfTI must be 3D
2. z spacing <= 3.0 mm
3. anisotropy ratio z / min(x,y) <= 3.0
4. affine finite and non-singular

The p01/p99 percentiles are still recorded for auditability, but they are not
used as hard exclusion criteria. In practice these thresholds were filtering
valid CTs by scanner/kernel/intensity style rather than by structural quality.

Outputs
-------
- `qc/nifti_qc_report.csv`
- `qc/nifti_qc_pass.txt`
- `qc/nifti_qc_fail.txt`
- updated `metadata/manifest_scan_status.csv`
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs


def ensure_qc_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    defaults = {
        "nifti_qc_status": "",
        "nifti_qc_reason": "",
    }
    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default
    return out


def fast_percentiles(arr: np.ndarray, max_vox: int = 2_000_000) -> tuple[float, float]:
    flat = arr.ravel()
    if flat.size == 0:
        return float("nan"), float("nan")
    if flat.size > max_vox:
        rng = np.random.default_rng(0)
        idx = rng.choice(flat.size, size=max_vox, replace=False)
        flat = flat[idx]
    p01, p99 = np.percentile(flat, [1, 99])
    return float(p01), float(p99)


def qc_one(path: Path) -> dict[str, object]:
    reasons: list[str] = []
    img = nib.load(str(path))
    data = img.get_fdata(dtype=np.float32)

    if data.ndim != 3:
        reasons.append(f"ndim={data.ndim}")

    try:
        sx, sy, sz = map(float, img.header.get_zooms()[:3])
        if sz > 3.0:
            reasons.append(f"z_mm={sz:.2f}>3.0")
        if sz / min(sx, sy) > 3.0:
            reasons.append("z_xy_ratio>3.0")
    except Exception as e:
        sx = sy = sz = np.nan
        reasons.append(f"spacing_err:{e}")

    try:
        aff = img.affine
        if not np.isfinite(aff).all():
            reasons.append("affine_nonfinite")
        if abs(np.linalg.det(aff[:3, :3])) < 1e-12:
            reasons.append("affine_singular")
    except Exception as e:
        reasons.append(f"affine_err:{e}")

    try:
        p01, p99 = fast_percentiles(data)
    except Exception as e:
        p01 = p99 = np.nan
        reasons.append(f"pct_err:{e}")

    ok = len(reasons) == 0
    return {
        "ok": ok,
        "shape": "x".join(map(str, data.shape)),
        "sx_mm": sx,
        "sy_mm": sy,
        "sz_mm": sz,
        "p01": p01,
        "p99": p99,
        "reasons": ";".join(reasons),
    }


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
        help="If 1, skip rows already marked nifti_qc_pass == 1. Default: 1.",
    )
    ap.add_argument(
        "--checkpoint-every",
        type=int,
        default=50,
        help="Write manifest and QC outputs every N processed accessions.",
    )
    args = ap.parse_args()

    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)

    manifest_path = dirs["metadata"] / "manifest_scan_status.csv"
    if not manifest_path.exists():
        raise SystemExit(f"Missing master manifest: {manifest_path}")

    manifest_df = pd.read_csv(manifest_path, dtype=str).fillna("")
    manifest_df = ensure_qc_columns(manifest_df)

    work_df = manifest_df[
        (manifest_df["scan_found"] == "1")
        & (manifest_df["series_selected"] == "1")
        & (manifest_df["nifti_created"] == "1")
        & (manifest_df["nifti_lps_normalized"] == "1")
    ].copy()
    if args.accession_list:
        accession_list_path = resolve_path(args.accession_list)
        with open(accession_list_path) as f:
            accessions = {line.strip() for line in f if line.strip()}
        work_df = work_df[work_df["original_accession"].isin(accessions)].copy()
    if int(args.only_unfinished) == 1:
        work_df = work_df[work_df["nifti_qc_pass"] != "1"].copy()
    work_df = work_df.reset_index().rename(columns={"index": "manifest_row_index"})
    total = len(work_df)

    rows: list[dict[str, object]] = []
    report_path = dirs["qc"] / "nifti_qc_report.csv"
    pass_txt = dirs["qc"] / "nifti_qc_pass.txt"
    fail_txt = dirs["qc"] / "nifti_qc_fail.txt"

    def write_checkpoint(processed_count: int) -> None:
        report_df = pd.DataFrame(rows)
        if report_path.exists():
            old_df = pd.read_csv(report_path, dtype=str).fillna("")
            if not report_df.empty:
                processed_keys = report_df[["mrn", "accession"]].drop_duplicates()
                old_df = old_df.merge(
                    processed_keys.assign(_drop="1"),
                    on=["mrn", "accession"],
                    how="left",
                )
                old_df = old_df[old_df["_drop"] != "1"].drop(columns=["_drop"])
            report_df = pd.concat([old_df, report_df], ignore_index=True)

        report_df.to_csv(report_path, index=False)
        manifest_df.to_csv(manifest_path, index=False)

        if not report_df.empty:
            pass_paths = report_df[report_df["ok"].astype(str).isin(["True", "true", "1"])][
                "filepath"
            ].tolist()
            fail_paths = report_df[~report_df["ok"].astype(str).isin(["True", "true", "1"])][
                "filepath"
            ].tolist()
        else:
            pass_paths = []
            fail_paths = []

        pass_txt.write_text("\n".join(pass_paths) + ("\n" if pass_paths else ""))
        fail_txt.write_text("\n".join(fail_paths) + ("\n" if fail_paths else ""))
        print(f"[CHECKPOINT] wrote progress at {processed_count}/{total}", flush=True)

    for i, row in enumerate(work_df.itertuples(index=False), start=1):
        mrn = str(row.mrn)
        accession = str(row.original_accession)
        nifti_path = Path(str(row.nifti_path))
        manifest_idx = int(row.manifest_row_index)

        print(f"[{i}/{total}] QC mrn={mrn} accession={accession}", flush=True)

        if not nifti_path.exists():
            manifest_df.at[manifest_idx, "nifti_qc_pass"] = "0"
            manifest_df.at[manifest_idx, "nifti_qc_status"] = "failed"
            manifest_df.at[manifest_idx, "nifti_qc_reason"] = "missing_nifti_path"
            rows.append(
                {
                    "mrn": mrn,
                    "accession": accession,
                    "filepath": str(nifti_path),
                    "ok": False,
                    "shape": "",
                    "sx_mm": np.nan,
                    "sy_mm": np.nan,
                    "sz_mm": np.nan,
                    "p01": np.nan,
                    "p99": np.nan,
                    "reasons": "missing_nifti_path",
                }
            )
            print(f"[{i}/{total}] FAIL missing_nifti_path mrn={mrn} accession={accession}", flush=True)
            if args.checkpoint_every > 0 and (i % args.checkpoint_every == 0):
                write_checkpoint(i)
            continue

        try:
            r = qc_one(nifti_path)
        except Exception as e:
            r = {
                "ok": False,
                "shape": "",
                "sx_mm": np.nan,
                "sy_mm": np.nan,
                "sz_mm": np.nan,
                "p01": np.nan,
                "p99": np.nan,
                "reasons": f"load_err:{e}",
            }

        manifest_df.at[manifest_idx, "nifti_qc_pass"] = "1" if r["ok"] else "0"
        manifest_df.at[manifest_idx, "nifti_qc_status"] = "passed" if r["ok"] else "failed"
        manifest_df.at[manifest_idx, "nifti_qc_reason"] = "" if r["ok"] else str(r["reasons"])

        rows.append(
            {
                "mrn": mrn,
                "accession": accession,
                "filepath": str(nifti_path),
                **r,
            }
        )
        print(f"[{i}/{total}] {'PASS' if r['ok'] else 'FAIL'} mrn={mrn} accession={accession}", flush=True)

        if args.checkpoint_every > 0 and (i % args.checkpoint_every == 0):
            write_checkpoint(i)

    write_checkpoint(total)

    eligible_df = manifest_df[
        (manifest_df["scan_found"] == "1")
        & (manifest_df["series_selected"] == "1")
        & (manifest_df["nifti_created"] == "1")
        & (manifest_df["nifti_lps_normalized"] == "1")
    ].copy()

    print(f"[OK] eligible nifti scans: {len(eligible_df)}")
    print(f"[OK] QC-passed scans: {int((eligible_df['nifti_qc_pass'].astype(str) == '1').sum())}")
    print(f"[OK] QC-failed scans: {int((eligible_df['nifti_qc_pass'].astype(str) != '1').sum())}")
    print(f"[OK] updated: {manifest_path}")
    print(f"[OK] wrote: {report_path}")
    print(f"[OK] wrote: {pass_txt}")
    print(f"[OK] wrote: {fail_txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
