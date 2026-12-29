#!/usr/bin/env python3
"""Run a robust TSV-preserving chunk of final patch extraction jobs."""

from __future__ import annotations

import argparse
import csv
import json
import traceback
from pathlib import Path

from ct_preprocess_patch.patches import extract_patch_from_review_seed


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--joblist", required=True)
    ap.add_argument("--start-row", type=int, required=True, help="1-based first data row, excluding header.")
    ap.add_argument("--end-row", type=int, required=True, help="1-based last data row, excluding header.")
    ap.add_argument("--fail-log", required=True)
    ap.add_argument("--job-id", default="")
    ap.add_argument("--array-task-id", default="")
    ap.add_argument("--pixdim", type=float, nargs=3, default=(1.0, 1.0, 1.0), metavar=("SX", "SY", "SZ"))
    ap.add_argument("--roi-size", type=int, nargs=3, default=(50, 50, 50), metavar=("H", "W", "D"))
    ap.add_argument("--intensity-mode", choices=["normalized_01", "raw_hu"], default="normalized_01")
    ap.add_argument("--overwrite-existing", type=int, default=0)
    ap.add_argument("--write-qc-png", type=int, default=0)
    return ap.parse_args()


def append_failure(
    fail_log: Path,
    job_id: str,
    array_task_id: str,
    row: dict[str, str],
    reason: str,
) -> None:
    fail_log.parent.mkdir(parents=True, exist_ok=True)
    if not fail_log.exists():
        fail_log.write_text("job_id\tarray_task_id\tmrn\taccession\tnifti_path\tpatch_path\treason\n")
    with fail_log.open("a", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                job_id,
                array_task_id,
                row.get("mrn", ""),
                row.get("accession", ""),
                row.get("nifti_path", ""),
                row.get("patch_path", ""),
                reason,
            ]
        )


def row_extra_meta(row: dict[str, str]) -> dict[str, str]:
    return {
        "mrn": row.get("mrn", ""),
        "patient_id": row.get("patient_id", ""),
        "accession": row.get("accession", ""),
        "original_scan_date": row.get("original_scan_date", ""),
        "original_timepoint": row.get("original_timepoint", ""),
        "split": row.get("split", ""),
        "MIA": row.get("MIA", ""),
        "PathologicT": row.get("PathologicT", ""),
        "reviewed_lesion_lobe": row.get("reviewed_lesion_lobe", ""),
        "reviewed_contrast_status": row.get("reviewed_contrast_status", ""),
    }


def main() -> int:
    args = parse_args()
    joblist = Path(args.joblist)
    fail_log = Path(args.fail_log)
    if not joblist.exists():
        raise SystemExit(f"Missing joblist: {joblist}")
    pixdim_mm = tuple(float(x) for x in args.pixdim)
    roi_size_vox = tuple(int(x) for x in args.roi_size)
    print(
        f"[CONFIG] pixdim_mm={pixdim_mm} roi_size_vox={roi_size_vox} intensity_mode={args.intensity_mode}",
        flush=True,
    )

    processed = 0
    succeeded = 0
    failed = 0
    with joblist.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row_number, row in enumerate(reader, start=1):
            if row_number < args.start_row or row_number > args.end_row:
                continue
            processed += 1
            mrn = row.get("mrn", "")
            accession = row.get("accession", "")
            patch_path = row.get("patch_path", "")
            print(f"[RUN {processed}] row={row_number} mrn={mrn} accession={accession} out={patch_path}", flush=True)
            try:
                res = extract_patch_from_review_seed(
                    ct_path=Path(row["nifti_path"]),
                    seed_json_path=Path(row["seed_json_path"]),
                    cube_mask_path=Path(row["cube_mask_path"]),
                    out_dir=Path(row["patch_dir"]),
                    pixdim_mm=pixdim_mm,
                    roi_size_vox=roi_size_vox,
                    extra_meta=row_extra_meta(row),
                    write_qc=bool(int(args.write_qc_png)),
                    overwrite=bool(int(args.overwrite_existing)),
                    intensity_mode=str(args.intensity_mode),
                )
                succeeded += 1
                print(f"[OK] {json.dumps(res, sort_keys=True)}", flush=True)
            except Exception as exc:
                failed += 1
                print(f"[FAIL] row={row_number} mrn={mrn} accession={accession}: {exc}", flush=True)
                traceback.print_exc()
                append_failure(
                    fail_log=fail_log,
                    job_id=args.job_id,
                    array_task_id=args.array_task_id,
                    row=row,
                    reason=f"python_exception:{type(exc).__name__}:{str(exc)[:300]}",
                )
            print(
                f"[PROGRESS] processed={processed} succeeded={succeeded} failed={failed}",
                flush=True,
            )

    print(f"[DONE] processed={processed} succeeded={succeeded} failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
