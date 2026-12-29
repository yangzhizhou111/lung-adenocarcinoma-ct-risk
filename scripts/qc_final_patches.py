#!/usr/bin/env python3
"""Numeric and visual QC for finalized reviewed ROI patches."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs


DEFAULT_PATCH_SUBDIR = "final_roi50_1mm"
EXPECTED_SHAPE = (1, 50, 50, 50)
AIR_LIKE_THRESHOLD = 124.0 / 3072.0  # HU <= -900 after (HU + 1024) / 3072.
SOFT_TISSUE_THRESHOLD = 724.0 / 3072.0  # HU >= -300 after (HU + 1024) / 3072.
STAGE_ORDER = ["Tis", "T1mi", "T1a", "T1b", "T1c", "T2a"]


def first_existing_col(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise SystemExit(f"Missing required {label} column. Tried: {', '.join(candidates)}")


def optional_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def safe_part(value: object, fallback: str) -> str:
    text = str(value or "").strip() or fallback
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("._") or fallback


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True, help="Cohort output root.")
    ap.add_argument("--final-scan-list", default="", help="Default: <cohort_root>/metadata/final_scan_list.csv")
    ap.add_argument(
        "--patient-list",
        default="",
        help="Default: <cohort_root>/metadata/final_patch_patient_list.csv; used for split/stage labels if absent in scan list.",
    )
    ap.add_argument("--out-root", default="", help=f"Default: <cohort_root>/patches/{DEFAULT_PATCH_SUBDIR}")
    ap.add_argument("--out", default="", help="Default: <cohort_root>/reports/final_patch_qc_metrics.csv")
    ap.add_argument("--flagged-out", default="", help="Default: <cohort_root>/reports/final_patch_qc_flagged.csv")
    ap.add_argument("--qc-dir", default="", help="Default: <cohort_root>/qc/final_patch_qc")
    ap.add_argument("--sample-n", type=int, default=96, help="Number of patches to sample for visual QC.")
    ap.add_argument("--seed", type=int, default=17, help="Random seed for QC visual sample.")
    ap.add_argument("--write-png", type=int, default=1, help="If 1, write visual QC PNGs.")
    ap.add_argument("--write-manuscript-montage", type=int, default=1)
    ap.add_argument("--manuscript-training-n", type=int, default=40)
    ap.add_argument("--manuscript-validation-n", type=int, default=20)
    ap.add_argument("--manuscript-cols", type=int, default=10)
    ap.add_argument("--manuscript-dpi", type=int, default=300)
    ap.add_argument(
        "--display-hu-min",
        type=float,
        default=-1000.0,
        help="Lower HU display limit for montage PNGs. Applies only to PNG rendering, not saved patches.",
    )
    ap.add_argument(
        "--display-hu-max",
        type=float,
        default=400.0,
        help="Upper HU display limit for montage PNGs. Default is lung-window-like.",
    )
    ap.add_argument("--low-std-threshold", type=float, default=0.01)
    ap.add_argument("--very-high-zero-frac", type=float, default=0.98)
    return ap.parse_args()


def read_meta(path: Path) -> dict[str, Any]:
    try:
        obj = json.loads(path.read_text())
    except Exception:
        return {}
    return obj if isinstance(obj, dict) else {}


def summarize_patch(arr: np.ndarray, low_std_threshold: float, very_high_zero_frac: float) -> tuple[dict[str, Any], list[str], list[str]]:
    flags: list[str] = []
    warnings: list[str] = []
    out: dict[str, Any] = {
        "shape": "x".join(str(x) for x in arr.shape),
        "dtype": str(arr.dtype),
    }

    if tuple(arr.shape) != EXPECTED_SHAPE:
        flags.append("bad_shape")
    if arr.dtype != np.float32:
        warnings.append("dtype_not_float32")

    finite = np.isfinite(arr)
    out["finite_frac"] = float(finite.mean()) if arr.size else 0.0
    if not bool(finite.all()):
        flags.append("nonfinite")

    x = arr.astype(np.float32, copy=False)
    x_finite = x[finite]
    if x_finite.size == 0:
        flags.append("no_finite_values")
        return out, flags, warnings

    mn = float(x_finite.min())
    mx = float(x_finite.max())
    mean = float(x_finite.mean())
    std = float(x_finite.std())
    p01, p50, p99 = [float(v) for v in np.percentile(x_finite, [1, 50, 99])]
    frac_zero = float((x_finite <= 0.0).mean())
    frac_one = float((x_finite >= 1.0).mean())
    frac_air_like = float((x_finite <= AIR_LIKE_THRESHOLD).mean())
    frac_soft_tissue = float((x_finite >= SOFT_TISSUE_THRESHOLD).mean())

    center = x[:, 21:30, 21:30, 21:30]
    center_finite = center[np.isfinite(center)]
    center_mean = float(center_finite.mean()) if center_finite.size else math.nan
    center_std = float(center_finite.std()) if center_finite.size else math.nan
    center_max = float(center_finite.max()) if center_finite.size else math.nan
    center_soft_tissue = float((center_finite >= SOFT_TISSUE_THRESHOLD).mean()) if center_finite.size else math.nan

    out.update(
        {
            "min": mn,
            "max": mx,
            "mean": mean,
            "std": std,
            "p01": p01,
            "p50": p50,
            "p99": p99,
            "frac_zero": frac_zero,
            "frac_one": frac_one,
            "frac_air_like": frac_air_like,
            "frac_soft_tissue": frac_soft_tissue,
            "center_mean": center_mean,
            "center_std": center_std,
            "center_max": center_max,
            "center_frac_soft_tissue": center_soft_tissue,
        }
    )

    if mn < -1e-6 or mx > 1.0 + 1e-6:
        flags.append("range_outside_0_1")
    if std == 0.0:
        flags.append("constant_patch")
    elif std < low_std_threshold:
        warnings.append("very_low_std")
    if frac_zero > very_high_zero_frac:
        warnings.append("very_high_zero_frac")
    if frac_soft_tissue == 0.0 and center_soft_tissue == 0.0:
        warnings.append("no_soft_tissue_like_voxels")

    return out, flags, warnings


def case_label(row: pd.Series) -> str:
    parts = [
        str(row.get("mrn", "")),
        str(row.get("accession", "")),
        str(row.get("original_timepoint", "")),
        str(row.get("split", "")),
        f"MIA={row.get('MIA', '')}",
        str(row.get("PathologicT", "")),
    ]
    return " | ".join(p for p in parts if p)


def stage_sort_key(stage: object) -> tuple[int, str]:
    text = str(stage or "").strip()
    if text in STAGE_ORDER:
        return STAGE_ORDER.index(text), text
    return len(STAGE_ORDER), text


def nonempty(value: object) -> str:
    return str(value or "").strip()


def build_patient_metadata_lookup(patient_list: Path) -> dict[str, dict[str, str]]:
    if not patient_list.exists():
        return {}
    df = pd.read_csv(patient_list, dtype=str).fillna("")
    lookup: dict[str, dict[str, str]] = {}
    wanted = ["split", "MIA", "PathologicT", "LesionLobe", "reviewed_lesion_lobe"]
    for _, row in df.iterrows():
        meta = {col: nonempty(row.get(col, "")) for col in wanted if col in df.columns}
        for key_col in ["mrn", "patient_id"]:
            key = nonempty(row.get(key_col, ""))
            if key:
                lookup[key] = meta
    return lookup


def patient_meta_for(row: pd.Series, lookup: dict[str, dict[str, str]]) -> dict[str, str]:
    for key_col in ["mrn", "patient_id"]:
        key = nonempty(row.get(key_col, ""))
        if key and key in lookup:
            return lookup[key]
    return {}


def timepoint_rank(value: object) -> int:
    text = str(value or "").strip().upper()
    match = re.search(r"CT\s*(\d+)", text)
    return int(match.group(1)) if match else -1


def latest_one_per_patient(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one representative scan per patient, preferring the latest scan."""
    if df.empty:
        return df.copy()
    work = df.copy()
    work["_date_sort"] = pd.to_datetime(work.get("original_scan_date", ""), errors="coerce")
    work["_timepoint_rank"] = [timepoint_rank(v) for v in work.get("original_timepoint", "")]
    work["_row_index_sort"] = pd.to_numeric(work.get("row_index", ""), errors="coerce").fillna(-1)
    work = work.sort_values(
        by=["mrn", "_date_sort", "_timepoint_rank", "_row_index_sort"],
        ascending=[True, False, False, False],
        kind="mergesort",
    )
    out = work.drop_duplicates(subset=["mrn"], keep="first").copy()
    return out.drop(columns=[c for c in ["_date_sort", "_timepoint_rank", "_row_index_sort"] if c in out.columns])


def round_robin_stage_sample(df: pd.DataFrame, target_n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Sample with broad PathologicT representation and deterministic randomness."""
    if target_n <= 0 or df.empty:
        return df.head(0).copy()
    stages = sorted([s for s in df["PathologicT"].dropna().astype(str).unique() if s], key=stage_sort_key)
    shuffled: dict[str, list[int]] = {}
    for stage in stages:
        idx = df.index[df["PathologicT"].astype(str) == stage].to_numpy()
        shuffled[stage] = rng.permutation(idx).tolist()

    chosen: list[int] = []
    while len(chosen) < target_n:
        added = False
        for stage in stages:
            if shuffled[stage]:
                chosen.append(shuffled[stage].pop(0))
                added = True
                if len(chosen) >= target_n:
                    break
        if not added:
            break
    return df.loc[chosen].copy()


def manuscript_split_sample(out_df: pd.DataFrame, split_name: str, target_n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Select clean, stage-balanced, one-patient-per-row montage candidates."""
    split_df = out_df[
        (out_df["split"].astype(str) == split_name)
        & (out_df["load_ok"].astype(int) == 1)
        & (out_df["qc_severity"].astype(str) == "ok")
        & (out_df["PathologicT"].astype(str).str.strip() != "")
    ].copy()
    split_df = latest_one_per_patient(split_df)
    return round_robin_stage_sample(split_df, target_n, rng)


def write_tripanel_png(
    arr: np.ndarray,
    row: pd.Series,
    out_path: Path,
    display_hu_min: float,
    display_hu_max: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = arr[0]
    x_hu = (x * 3072.0) - 1024.0
    h, w, d = x.shape
    ch, cw, cd = h // 2, w // 2, d // 2
    planes = [
        (x_hu[:, :, cd], f"Axial z={cd}"),
        (x_hu[:, cw, :], f"Coronal y={cw}"),
        (x_hu[ch, :, :], f"Sagittal x={ch}"),
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    fig.suptitle(case_label(row), fontsize=9)
    for ax, (plane, title) in zip(axes, planes):
        ax.imshow(plane.T, cmap="gray", origin="lower", vmin=display_hu_min, vmax=display_hu_max)
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_axial_montage(
    sample_df: pd.DataFrame,
    out_path: Path,
    display_hu_min: float,
    display_hu_max: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(sample_df)
    if n == 0:
        return
    cols = min(8, n)
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 2.25))
    axes_arr = np.array(axes).reshape(rows, cols)
    for ax in axes_arr.ravel():
        ax.axis("off")

    for i, (_, row) in enumerate(sample_df.iterrows()):
        ax = axes_arr.ravel()[i]
        arr = np.load(str(row["patch_path"]), mmap_mode="r")
        axial = np.asarray(arr[0, :, :, arr.shape[3] // 2])
        axial_hu = (axial * 3072.0) - 1024.0
        ax.imshow(axial_hu.T, cmap="gray", origin="lower", vmin=display_hu_min, vmax=display_hu_max)
        label = f"{row.get('mrn', '')}\n{row.get('accession', '')}"
        flags = str(row.get("qc_flags", "") or row.get("qc_warnings", ""))
        if flags:
            label += f"\n{flags[:28]}"
        ax.set_title(label, fontsize=6)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def write_manuscript_axial_montage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    out_path: Path,
    cols: int = 10,
    dpi: int = 300,
    display_hu_min: float = -1000.0,
    display_hu_max: float = 400.0,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sample_df = pd.concat(
        [
            train_df.assign(_figure_split_label="Training"),
            val_df.assign(_figure_split_label="BWH validation"),
        ],
        ignore_index=True,
    )
    if sample_df.empty:
        return

    cols = max(1, int(cols))
    rows = int(math.ceil(len(sample_df) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.45, rows * 1.7))
    axes_arr = np.array(axes).reshape(rows, cols)
    for ax in axes_arr.ravel():
        ax.axis("off")

    for i, (_, row) in enumerate(sample_df.iterrows()):
        ax = axes_arr.ravel()[i]
        arr = np.load(str(row["patch_path"]), mmap_mode="r")
        axial = np.asarray(arr[0, :, :, arr.shape[3] // 2])
        axial_hu = (axial * 3072.0) - 1024.0
        ax.imshow(axial_hu.T, cmap="gray", origin="lower", vmin=display_hu_min, vmax=display_hu_max)
        label = f"{row['_figure_split_label']}\n{row['PathologicT']}"
        ax.set_title(label, fontsize=5.5, pad=2.0)

    fig.suptitle(
        f"Representative 50 mm axial ROI patches: training n={len(train_df)}, validation n={len(val_df)}",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)
    final_scan_list = resolve_path(args.final_scan_list) if args.final_scan_list else dirs["metadata"] / "final_scan_list.csv"
    patient_list = resolve_path(args.patient_list) if args.patient_list else dirs["metadata"] / "final_patch_patient_list.csv"
    out_root = resolve_path(args.out_root) if args.out_root else dirs["patches"] / DEFAULT_PATCH_SUBDIR
    out_path = resolve_path(args.out) if args.out else dirs["reports"] / "final_patch_qc_metrics.csv"
    flagged_path = resolve_path(args.flagged_out) if args.flagged_out else dirs["reports"] / "final_patch_qc_flagged.csv"
    qc_dir = resolve_path(args.qc_dir) if args.qc_dir else dirs["qc"] / "final_patch_qc"

    if not final_scan_list.exists():
        raise SystemExit(f"Missing final scan list: {final_scan_list}")
    scans = pd.read_csv(final_scan_list, dtype=str).fillna("")
    if scans.empty:
        raise SystemExit(f"Final scan list is empty: {final_scan_list}")

    mrn_col = first_existing_col(scans, ["mrn", "patient_id"], "MRN/patient")
    accession_col = first_existing_col(scans, ["original_accession", "accession"], "accession")
    date_col = optional_col(scans, ["original_scan_date", "scan_date"])
    timepoint_col = optional_col(scans, ["original_timepoint", "timepoint"])
    patient_lookup = build_patient_metadata_lookup(patient_list)

    rows: list[dict[str, Any]] = []
    for i, row in scans.iterrows():
        mrn = str(row[mrn_col]).strip()
        accession = str(row[accession_col]).strip()
        patient_meta = patient_meta_for(row, patient_lookup)
        case_dir = out_root / safe_part(mrn, f"row{i}") / safe_part(accession, f"scan{i}")
        patch_path = case_dir / "patch50.npy"
        meta_path = case_dir / "meta.json"
        rec: dict[str, Any] = {
            "row_index": i,
            "mrn": mrn,
            "patient_id": str(row.get("patient_id", mrn)).strip(),
            "accession": accession,
            "original_scan_date": str(row[date_col]).strip() if date_col else "",
            "original_timepoint": str(row[timepoint_col]).strip() if timepoint_col else "",
            "split": nonempty(row.get("split", "")) or patient_meta.get("split", ""),
            "MIA": nonempty(row.get("MIA", "")) or patient_meta.get("MIA", ""),
            "PathologicT": nonempty(row.get("PathologicT", "")) or patient_meta.get("PathologicT", ""),
            "reviewed_lesion_lobe": (
                nonempty(row.get("reviewed_lesion_lobe", ""))
                or nonempty(row.get("lesion_lobe", ""))
                or patient_meta.get("reviewed_lesion_lobe", "")
                or patient_meta.get("LesionLobe", "")
            ),
            "reviewed_contrast_status": str(row.get("reviewed_contrast_status", row.get("contrast_status", ""))).strip(),
            "patch_path": str(patch_path),
            "patch_meta_path": str(meta_path),
            "patch_exists": int(patch_path.exists()),
            "patch_meta_exists": int(meta_path.exists()),
            "load_ok": 0,
        }
        flags: list[str] = []
        warnings: list[str] = []
        if not patch_path.exists():
            flags.append("missing_patch")
        if not meta_path.exists():
            flags.append("missing_meta")

        if patch_path.exists():
            try:
                arr = np.load(str(patch_path), mmap_mode="r")
                metrics, patch_flags, patch_warnings = summarize_patch(
                    np.asarray(arr), args.low_std_threshold, args.very_high_zero_frac
                )
                rec.update(metrics)
                flags.extend(patch_flags)
                warnings.extend(patch_warnings)
                rec["load_ok"] = 1
            except Exception as exc:
                flags.append(f"load_error:{type(exc).__name__}")
                rec["load_error"] = str(exc)[:500]

        meta = read_meta(meta_path) if meta_path.exists() else {}
        rec["meta_ct_path"] = str(meta.get("ct_path", ""))
        saved_patch = meta.get("saved_patch", {}) if isinstance(meta.get("saved_patch", {}), dict) else {}
        rec["meta_saved_shape"] = "x".join(str(x) for x in saved_patch.get("shape_chwd", []))
        rec["meta_saved_dtype"] = str(saved_patch.get("dtype", ""))

        rec["qc_flags"] = ";".join(sorted(set(flags)))
        rec["qc_warnings"] = ";".join(sorted(set(warnings)))
        rec["qc_severity"] = "fail" if flags else ("warn" if warnings else "ok")
        rows.append(rec)

    out_df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flagged_path.parent.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    flagged_df = out_df[out_df["qc_severity"].isin(["fail", "warn"])].copy()
    flagged_df.to_csv(flagged_path, index=False)

    if int(args.write_png) == 1:
        rng = np.random.default_rng(int(args.seed))
        flagged_idx = list(flagged_df.index)
        remaining = [idx for idx in out_df.index if idx not in set(flagged_idx) and int(out_df.at[idx, "load_ok"]) == 1]
        n_random = max(0, int(args.sample_n) - len(flagged_idx))
        if remaining and n_random:
            random_idx = rng.choice(remaining, size=min(n_random, len(remaining)), replace=False).tolist()
        else:
            random_idx = []
        sample_idx = (flagged_idx + random_idx)[: int(args.sample_n)]
        sample_df = out_df.loc[sample_idx].copy()
        sample_manifest = qc_dir / "sample_manifest.csv"
        sample_df.to_csv(sample_manifest, index=False)
        sample_png_dir = qc_dir / "sample_png"
        for _, sample_row in sample_df.iterrows():
            if int(sample_row.get("load_ok", 0)) != 1:
                continue
            arr = np.load(str(sample_row["patch_path"]), mmap_mode="r")
            name = f"{safe_part(sample_row['mrn'], 'mrn')}_{safe_part(sample_row['accession'], 'accession')}.png"
            write_tripanel_png(
                np.asarray(arr),
                sample_row,
                sample_png_dir / name,
                display_hu_min=float(args.display_hu_min),
                display_hu_max=float(args.display_hu_max),
            )
        write_axial_montage(
            sample_df[sample_df["load_ok"] == 1],
            qc_dir / "sample_axial_montage.png",
            display_hu_min=float(args.display_hu_min),
            display_hu_max=float(args.display_hu_max),
        )

    manuscript_manifest = qc_dir / "manuscript_montage_manifest.csv"
    manuscript_png = (
        qc_dir
        / f"manuscript_axial_montage_train{int(args.manuscript_training_n)}_val{int(args.manuscript_validation_n)}.png"
    )
    if int(args.write_manuscript_montage) == 1:
        rng = np.random.default_rng(int(args.seed))
        train_sample = manuscript_split_sample(out_df, "training_internal", int(args.manuscript_training_n), rng)
        val_sample = manuscript_split_sample(out_df, "validation_BWH", int(args.manuscript_validation_n), rng)
        if len(train_sample) == 0 and int(args.manuscript_training_n) > 0:
            available = out_df[["split", "PathologicT", "mrn", "accession", "qc_severity"]].head(20)
            raise SystemExit(
                "No training_internal rows available for manuscript montage after QC filters. "
                f"Check split labels and patient list: {patient_list}\n"
                f"Sample rows:\n{available.to_string(index=False)}"
            )
        if len(val_sample) == 0 and int(args.manuscript_validation_n) > 0:
            available = out_df[["split", "PathologicT", "mrn", "accession", "qc_severity"]].head(20)
            raise SystemExit(
                "No validation_BWH rows available for manuscript montage after QC filters. "
                f"Check split labels and patient list: {patient_list}\n"
                f"Sample rows:\n{available.to_string(index=False)}"
            )
        manuscript_df = pd.concat(
            [
                train_sample.assign(manuscript_group="training_internal"),
                val_sample.assign(manuscript_group="validation_BWH"),
            ],
            ignore_index=True,
        )
        manuscript_df.to_csv(manuscript_manifest, index=False)
        write_manuscript_axial_montage(
            train_df=train_sample,
            val_df=val_sample,
            out_path=manuscript_png,
            cols=int(args.manuscript_cols),
            dpi=int(args.manuscript_dpi),
            display_hu_min=float(args.display_hu_min),
            display_hu_max=float(args.display_hu_max),
        )

    print(f"[OK] patches audited: {len(out_df)}")
    print(f"[OK] load_ok: {int(out_df['load_ok'].sum())}")
    print("[OK] qc_severity:")
    print(out_df["qc_severity"].value_counts(dropna=False).to_string())
    print(f"[OK] wrote metrics: {out_path}")
    print(f"[OK] wrote flagged: {flagged_path}")
    if int(args.write_png) == 1:
        print(f"[OK] wrote visual QC dir: {qc_dir}")
    if int(args.write_manuscript_montage) == 1:
        print("[OK] manuscript montage stage counts:")
        if manuscript_manifest.exists():
            tmp = pd.read_csv(manuscript_manifest, dtype=str).fillna("")
            print(pd.crosstab(tmp["manuscript_group"], tmp["PathologicT"], margins=True).to_string())
        print(f"[OK] wrote manuscript montage: {manuscript_png}")
        print(f"[OK] wrote manuscript montage manifest: {manuscript_manifest}")
        print(
            "[OK] montage display window HU: "
            f"{float(args.display_hu_min):.1f} to {float(args.display_hu_max):.1f}"
        )
    if int((out_df["qc_severity"] == "fail").sum()) > 0:
        print("[WARN] QC failures detected; inspect flagged report before training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
