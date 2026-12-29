#!/usr/bin/env python3
"""
Stage 08b: Run TotalSegmentator for one accession's target lobe mask.

This script reads one QC-passed CT NIfTI and writes a canonical target-lobe mask:
  lobe_masks/<MRN>/<ACCESSION>/lobe_mask.nii.gz
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nifti-path", required=True, help="Canonical CT NIfTI path.")
    ap.add_argument("--lobe-mask-path", required=True, help="Canonical output lobe mask path.")
    ap.add_argument("--roi", required=True, help="TotalSegmentator ROI name, e.g. lung_lower_lobe_right.")
    ap.add_argument("--lobecode", required=True, help="RUL/RML/RLL/LUL/LLL")
    ap.add_argument("--overwrite-existing", type=int, default=0, help="If 1, replace an existing mask.")
    ap.add_argument("--robust", type=int, default=1, help="If 1, use TotalSegmentator -rsr. Default: 1.")
    ap.add_argument(
        "--device",
        default="",
        help="Optional TotalSegmentator device override: cpu, gpu, or gpu:<index>.",
    )
    args = ap.parse_args()

    if shutil.which("TotalSegmentator") is None:
        raise SystemExit("TotalSegmentator not found in PATH.")

    nifti_path = Path(args.nifti_path)
    out_path = Path(args.lobe_mask_path)
    roi = str(args.roi).strip()
    lobecode = str(args.lobecode).strip().upper()

    if not nifti_path.exists():
        raise SystemExit(f"Missing CT NIfTI: {nifti_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        if int(args.overwrite_existing) != 1:
            print(f"[SKIP] existing_output {out_path}")
            return 0
        out_path.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"totalseg_{lobecode}_") as tmpdir:
        temp_outdir = Path(tmpdir)
        cmd = ["TotalSegmentator", "-i", str(nifti_path), "-o", str(temp_outdir), "-ta", "total"]
        cmd += ["-rsr", roi] if int(args.robust) == 1 else ["-rs", roi]
        device = str(args.device or "").strip()
        if device:
            cmd += ["--device", device]
        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

        produced = temp_outdir / f"{roi}.nii.gz"
        if not produced.exists():
            produced_alt = temp_outdir / f"{roi}.nii"
            if produced_alt.exists():
                produced = produced_alt
            else:
                raise FileNotFoundError(f"Expected TotalSegmentator output not found for roi={roi}")

        shutil.move(str(produced), str(out_path))

    print(f"[OK] {lobecode} -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
