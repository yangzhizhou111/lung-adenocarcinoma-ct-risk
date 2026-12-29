#!/usr/bin/env python3
"""Score all selected Stage-II component runs over the full classifiable cohort."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True)
    ap.add_argument("--component-report-dir", required=True)
    ap.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument(
        "--selection-scope",
        choices=["best_per_family", "best_lr_per_geometry"],
        default="best_per_family",
        help="Score one best run per family or all eight LR-selected family-by-geometry runs.",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    report_dir = Path(args.component_report_dir).expanduser().resolve()
    runs: list[tuple[str, Path]] = []
    if args.selection_scope == "best_lr_per_geometry":
        all_runs_path = report_dir / "all_component_sweep_runs.csv"
        if not all_runs_path.is_file():
            raise SystemExit(f"Missing candidate sweep table: {all_runs_path}")
        candidates = pd.read_csv(all_runs_path).fillna("")
        candidates = candidates.loc[
            candidates["model_key"].astype(str).isin(["inception", "resnet", "vgg", "fmcib"])
            & candidates["geometry_key"].astype(str).isin(
                ["large60_50_37p5_25", "small40_37p5_25_12p5"]
            )
            & candidates["has_fold_val_predictions"].map(lambda value: str(value).strip().lower() in {"1", "true"})
            & candidates["has_external_predictions"].map(lambda value: str(value).strip().lower() in {"1", "true"})
        ].copy()
        selected = (
            candidates.sort_values(
                ["model_key", "geometry_key", "pooled_oof_auc", "pooled_oof_nll", "run"],
                ascending=[True, True, False, True, True],
            )
            .groupby(["model_key", "geometry_key"], as_index=False, sort=False)
            .head(1)
        )
        if len(selected) != 8:
            raise SystemExit(f"Expected eight LR-selected family-by-geometry runs, found {len(selected)}")
        for row in selected.itertuples():
            runs.append(("fmcib" if row.model_key == "fmcib" else "emv", Path(str(row.run_dir)).expanduser().resolve()))
    else:
        selected_emv_path = report_dir / "stage1_emv3dcnn_task2_selected_backbones.csv"
        selected_fmcib_path = report_dir / "selected_fmcib_run.txt"
        if not selected_emv_path.is_file():
            raise SystemExit(f"Missing selected EMV table: {selected_emv_path}")
        if not selected_fmcib_path.is_file():
            raise SystemExit(f"Missing selected FMCIB run: {selected_fmcib_path}")
        selected_emv = pd.read_csv(selected_emv_path)
        for row in selected_emv.itertuples():
            runs.append(("emv", Path(str(row.run_dir)).expanduser().resolve()))
        fmcib_run = selected_fmcib_path.read_text().strip()
        runs.append(("fmcib", Path(args.cohort_root).expanduser().resolve() / "modeling" / fmcib_run))

    for model_kind, run_dir in runs:
        print(f"[INFO] scoring model_kind={model_kind} run_dir={run_dir}", flush=True)
        cmd = [
            sys.executable,
            "scripts/score_highrisk_recent_model_full_cohort.py",
            "--cohort-root",
            str(args.cohort_root),
            "--run-dir",
            str(run_dir),
            "--model-kind",
            model_kind,
            "--device",
            str(args.device),
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
        ]
        subprocess.run(cmd, check=True)
    print("[OK] scored selected Stage-II components.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
