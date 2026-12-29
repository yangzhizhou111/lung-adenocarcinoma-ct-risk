#!/usr/bin/env python3
"""Build model-ready patient and scan manifests from the cleaned final patch list."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs
from build_public_patient_manifest import normalize_binary, normalize_grade
from validate_public_patient_manifest import pathology_group


DEFAULT_PATCH_SUBDIR = "final_roi50_1mm"
STAGE1_MIA_AIS = 0
STAGE1_INVASIVE = 1
STAGE2_LOW_RISK = 0
STAGE2_HIGH_RISK = 1
MIA_AIS_STAGES = {"Tis", "T1mi"}
INVASIVE_ALLOWED_STAGES = {"T1a", "T1b", "T1c", "T2a"}
REMOVED_STAGES = {"T2b"}
PASSTHROUGH_OPTIONAL_COLS = [
    "Age",
    "Sex",
    "Smoking",
    "CigaretteSmokingHistory",
    "FEV1",
    "FEV1Predicted",
    "InvTumorSize",
    "invasive_tumor_size_cm",
    "ground_truth_mismatch_flag_any",
    "ground_truth_mismatch_notes",
    "ground_truth_mismatch_accessions",
    "manual_ground_truth_override_status",
    "manual_ground_truth_override_fields",
    "manual_exclude_from_model",
    "manual_exclude_reason",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True, help="Cohort output root.")
    ap.add_argument(
        "--patient-list",
        default="",
        help="Default: <cohort_root>/metadata/final_patch_complete.csv. CSV preferred on MLSC; xlsx supported if openpyxl is installed.",
    )
    ap.add_argument("--out-patient", default="", help="Default: <cohort_root>/metadata/model_patient_manifest_dryrun.csv")
    ap.add_argument("--out-scan", default="", help="Default: <cohort_root>/metadata/model_scan_manifest_dryrun.csv")
    ap.add_argument("--out-stage2-labels", default="", help="Default: <cohort_root>/metadata/stage2_high_low_ground_truth_<suffix>.csv")
    ap.add_argument("--out-excluded", default="", help="Default: <cohort_root>/reports/model_manifest_excluded_dryrun.csv")
    ap.add_argument("--out-summary", default="", help="Default: <cohort_root>/reports/model_manifest_summary_dryrun.json")
    ap.add_argument("--out-root", default="", help=f"Default: <cohort_root>/patches/{DEFAULT_PATCH_SUBDIR}")
    ap.add_argument("--strict-patches", type=int, default=1, help="If 1, fail when included scan patch files are missing.")
    ap.add_argument("--suffix", default="dryrun", help="Output suffix used by default filenames.")
    return ap.parse_args()


def safe_part(value: object, fallback: str) -> str:
    text = str(value or "").strip() or fallback
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("._") or fallback


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"Missing patient list: {path}")
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path, dtype=str, engine="openpyxl").fillna("")
    return pd.read_csv(path, dtype=str).fillna("")


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    for col in out.columns:
        out[col] = out[col].astype(str).str.strip()
    return out


def require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise SystemExit(f"Patient list missing required columns: {missing}")


def split_pipe(value: object) -> list[str]:
    text = str(value or "").strip()
    return [part.strip() for part in text.split("|") if part.strip()]


def truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def stage1_target_for_patient(row: pd.Series) -> str:
    mia = str(row.get("MIA", "")).strip()
    if mia == "0":
        return str(STAGE1_INVASIVE)
    if mia == "1":
        return str(STAGE1_MIA_AIS)
    return ""


def stage1_label_for_target(target: str) -> str:
    if target == str(STAGE1_INVASIVE):
        return "invasive"
    if target == str(STAGE1_MIA_AIS):
        return "MIA_AIS"
    return ""


def stage2_label_for_patient(row: pd.Series) -> tuple[str, str, str, str]:
    """Return stage2_loss_mask, stage2_target, stage2_label, stage2_exclusion_reason."""
    stage1_target = stage1_target_for_patient(row)
    stage = str(row["PathologicT"]).strip()
    if stage1_target != str(STAGE1_INVASIVE):
        return "0", "", "", "not_invasive"
    mucinous = normalize_binary(row.get("path_mucinous", ""))
    if mucinous == "positive":
        return "0", "", "", "mucinous_excluded_from_stage2"
    if stage not in INVASIVE_ALLOWED_STAGES:
        return "0", "", "", f"unsupported_invasive_stage:{stage}"

    # Pathologic T category is not a substitute for measured invasive size.
    raw_size = row.get("invasive_tumor_size_cm", row.get("InvTumorSize", ""))
    size = pd.to_numeric(raw_size, errors="coerce")
    size = float(size) if pd.notna(size) and math.isfinite(size) and size > 0 else None
    features = {key.lower(): normalize_binary(row.get(key, "")) for key in ("LVI", "VPI", "STAS")}
    grade = normalize_grade(row.get("path_iaslc_grade", ""))
    group = pathology_group(dict(stage1_target=stage1_target, mucinous_histology=mucinous,
                                 iaslc_grade=grade, **features), size)
    if group == "high_risk_invasive":
        return "1", str(STAGE2_HIGH_RISK), "high_risk_invasive", ""
    if group == "unclassifiable_invasive":
        missing = [key.upper() for key, value in features.items() if value == "unknown"]
        if grade == "unknown":
            missing.append("path_iaslc_grade")
        if size is None:
            missing.append("invasive_tumor_size_cm")
        return "0", "", "", f"missing_stage2_path_vars:{','.join(missing)}"
    return "1", str(STAGE2_LOW_RISK), "low_risk_invasive", ""


def model_exclusion_reason(row: pd.Series) -> str:
    mia = str(row.get("MIA", "")).strip()
    stage = str(row.get("PathologicT", "")).strip()
    if str(row.get("mrn", "")).strip() == "":
        return "missing_mrn"
    if truthy(row.get("manual_exclude_from_model", "")):
        reason = str(row.get("manual_exclude_reason", "")).strip()
        return reason or "manual_exclude_from_model"
    if mia not in {"0", "1"}:
        return f"invalid_MIA:{mia}"
    if stage in REMOVED_STAGES:
        return f"removed_stage:{stage}"
    if mia == "1" and stage not in MIA_AIS_STAGES:
        return f"MIA_stage_mismatch:{stage}"
    if mia == "0" and stage not in INVASIVE_ALLOWED_STAGES:
        return f"unsupported_invasive_stage:{stage}"
    return ""


def tau_days(scan_date: str, surgery_date: str) -> str:
    scan = pd.to_datetime(scan_date, errors="coerce")
    surgery = pd.to_datetime(surgery_date, errors="coerce")
    if pd.isna(scan) or pd.isna(surgery):
        return ""
    return str(int((surgery - scan).days))


def build_patch_paths(out_root: Path, mrn: str, accession: str, row_i: int) -> tuple[Path, Path, Path]:
    case_dir = out_root / safe_part(mrn, f"row{row_i}") / safe_part(accession, f"scan{row_i}")
    return case_dir, case_dir / "patch50.npy", case_dir / "meta.json"


def patient_record(row: pd.Series, exclusion_reason: str) -> dict[str, Any]:
    stage1_target_text = stage1_target_for_patient(row)
    stage1_label = stage1_label_for_target(stage1_target_text)
    stage1_target = int(stage1_target_text) if stage1_target_text in {"0", "1"} else -1
    mia = "0" if stage1_label == "invasive" else "1" if stage1_label == "MIA_AIS" else str(row.get("MIA", "")).strip()
    stage2_mask, stage2_target, stage2_label, stage2_reason = stage2_label_for_patient(row)
    if stage1_label == "MIA_AIS":
        risk_group = "MIA_AIS"
    elif stage2_mask == "1":
        risk_group = stage2_label
    else:
        risk_group = "invasive_stage2_unlabeled"
    rec = {
        "mrn": row["mrn"],
        "patient_id": row.get("patient_id", ""),
        "split": row["split"],
        "MIA": mia,
        "PathologicT": row["PathologicT"],
        "stage1_target": str(stage1_target),
        "stage1_label": stage1_label,
        "stage2_loss_mask": stage2_mask,
        "stage2_target": stage2_target,
        "stage2_label": stage2_label,
        "stage2_exclusion_reason": stage2_reason,
        "risk_group": risk_group,
        "DateOfSurgery": row["DateOfSurgery"],
        "n_patch_eligible_scans": row["n_patch_eligible_scans"],
        "accessions": row["accessions"],
        "scan_dates": row["scan_dates"],
        "timepoints": row["timepoints"],
        "reviewed_lesion_lobe": row.get("reviewed_lesion_lobe", ""),
        "original_LesionLobe": row.get("original_LesionLobe", ""),
        "path_mucinous": row.get("path_mucinous", ""),
        "path_iaslc_grade": row.get("path_iaslc_grade", ""),
        "LVI": row.get("LVI", ""),
        "VPI": row.get("VPI", ""),
        "STAS": row.get("STAS", ""),
        "source_MIA": row.get("source_MIA", row.get("MIA", "")),
        "stage1_label_source": row.get("stage1_label_source", ""),
        "exclude_from_model": "1" if exclusion_reason else "0",
        "exclude_reason": exclusion_reason,
    }
    for col in PASSTHROUGH_OPTIONAL_COLS:
        if col in row.index:
            rec[col] = row.get(col, "")
    return rec


def main() -> int:
    args = parse_args()
    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)
    suffix = safe_part(args.suffix, "dryrun")
    patient_list = resolve_path(args.patient_list) if args.patient_list else dirs["metadata"] / "final_patch_complete.csv"
    out_root = resolve_path(args.out_root) if args.out_root else dirs["patches"] / DEFAULT_PATCH_SUBDIR
    out_patient = resolve_path(args.out_patient) if args.out_patient else dirs["metadata"] / f"model_patient_manifest_{suffix}.csv"
    out_scan = resolve_path(args.out_scan) if args.out_scan else dirs["metadata"] / f"model_scan_manifest_{suffix}.csv"
    out_stage2_labels = (
        resolve_path(args.out_stage2_labels)
        if args.out_stage2_labels
        else dirs["metadata"] / f"stage2_high_low_ground_truth_{suffix}.csv"
    )
    out_excluded = resolve_path(args.out_excluded) if args.out_excluded else dirs["reports"] / f"model_manifest_excluded_{suffix}.csv"
    out_summary = resolve_path(args.out_summary) if args.out_summary else dirs["reports"] / f"model_manifest_summary_{suffix}.json"

    df = clean_df(read_table(patient_list))
    required = [
        "mrn",
        "patient_id",
        "split",
        "MIA",
        "PathologicT",
        "DateOfSurgery",
        "path_mucinous",
        "path_iaslc_grade",
        "LVI",
        "VPI",
        "STAS",
        "n_patch_eligible_scans",
        "accessions",
        "scan_dates",
        "timepoints",
    ]
    require_columns(df, required)

    if df["mrn"].duplicated().any():
        dup = df.loc[df["mrn"].duplicated(keep=False), "mrn"].head(20).tolist()
        raise SystemExit(f"Duplicate MRNs in patient list; first examples: {dup}")

    patient_rows: list[dict[str, Any]] = []
    scan_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    missing_patches: list[tuple[str, str, str]] = []
    scan_count_mismatches: list[tuple[str, int, int, int, int]] = []

    for patient_i, row in df.iterrows():
        exclusion = model_exclusion_reason(row)
        prec = patient_record(row, exclusion)
        if exclusion:
            excluded_rows.append(prec)
            continue
        patient_rows.append(prec)

        accessions = split_pipe(row["accessions"])
        scan_dates = split_pipe(row["scan_dates"])
        timepoints = split_pipe(row["timepoints"])
        n_expected = int(row["n_patch_eligible_scans"]) if str(row["n_patch_eligible_scans"]).isdigit() else -1
        if not (len(accessions) == len(scan_dates) == len(timepoints) == n_expected):
            scan_count_mismatches.append((row["mrn"], n_expected, len(accessions), len(scan_dates), len(timepoints)))
            continue
        for scan_i, (accession, scan_date, timepoint) in enumerate(zip(accessions, scan_dates, timepoints), start=1):
            case_dir, patch_path, meta_path = build_patch_paths(out_root, row["mrn"], accession, int(patient_i))
            patch_exists = patch_path.exists()
            meta_exists = meta_path.exists()
            if not (patch_exists and meta_exists):
                missing_patches.append((row["mrn"], accession, str(patch_path)))
            scan_rec = dict(prec)
            scan_rec.update(
                {
                    "scan_index": str(scan_i),
                    "accession": accession,
                    "scan_date": scan_date,
                    "timepoint": timepoint,
                    "tau_days": tau_days(scan_date, row["DateOfSurgery"]),
                    "patch_dir": str(case_dir),
                    "patch_path": str(patch_path),
                    "patch_meta_path": str(meta_path),
                    "patch_exists": str(int(patch_exists)),
                    "patch_meta_exists": str(int(meta_exists)),
                }
            )
            scan_rows.append(scan_rec)

    if scan_count_mismatches:
        sample = "\n".join(map(str, scan_count_mismatches[:20]))
        raise SystemExit(f"Scan count/accession/date/timepoint mismatch; first examples:\n{sample}")
    if missing_patches and int(args.strict_patches) == 1:
        sample = "\n".join(f"{mrn} {acc} {path}" for mrn, acc, path in missing_patches[:20])
        raise SystemExit(f"Missing patch files for included scans; first examples:\n{sample}")

    patient_df = pd.DataFrame(patient_rows)
    scan_df = pd.DataFrame(scan_rows)
    excluded_df = pd.DataFrame(excluded_rows)
    stage2_cols = [
        "mrn",
        "patient_id",
        "split",
        "stage2_target",
        "stage2_label",
        "DateOfSurgery",
        "n_patch_eligible_scans",
        "accessions",
        "scan_dates",
        "timepoints",
        "reviewed_lesion_lobe",
        "original_LesionLobe",
        "PathologicT",
        "path_iaslc_grade",
        "LVI",
        "VPI",
        "STAS",
        "path_mucinous",
    ]
    stage2_cols.extend(
        col for col in PASSTHROUGH_OPTIONAL_COLS if col in patient_df.columns and col not in stage2_cols
    )
    if patient_df.empty:
        stage2_df = pd.DataFrame(columns=stage2_cols)
    else:
        stage2_df = patient_df.loc[patient_df["stage2_loss_mask"] == "1", stage2_cols].copy()
        stage2_df["stage2_label_version"] = f"{suffix}_stage2_high_low"
        stage2_df["stage2_label_source"] = Path(patient_list).name
    out_patient.parent.mkdir(parents=True, exist_ok=True)
    out_scan.parent.mkdir(parents=True, exist_ok=True)
    out_stage2_labels.parent.mkdir(parents=True, exist_ok=True)
    out_excluded.parent.mkdir(parents=True, exist_ok=True)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    patient_df.to_csv(out_patient, index=False)
    scan_df.to_csv(out_scan, index=False)
    stage2_df.to_csv(out_stage2_labels, index=False)
    excluded_df.to_csv(out_excluded, index=False)

    summary: dict[str, Any] = {
        "patient_list": str(patient_list),
        "model_patients": int(len(patient_df)),
        "model_scans": int(len(scan_df)),
        "stage2_label_patients": int(len(stage2_df)),
        "excluded_patients": int(len(excluded_df)),
        "missing_patch_files": int(len(missing_patches)),
        "patient_split_counts": patient_df["split"].value_counts(dropna=False).to_dict() if not patient_df.empty else {},
        "patient_stage1_counts": patient_df["stage1_label"].value_counts(dropna=False).to_dict() if not patient_df.empty else {},
        "patient_stage2_mask_counts": patient_df["stage2_loss_mask"].value_counts(dropna=False).to_dict() if not patient_df.empty else {},
        "patient_stage2_label_counts": patient_df["stage2_label"].replace("", "<masked>").value_counts(dropna=False).to_dict()
        if not patient_df.empty
        else {},
        "risk_group_counts": patient_df["risk_group"].value_counts(dropna=False).to_dict() if not patient_df.empty else {},
        "excluded_reason_counts": excluded_df["exclude_reason"].value_counts(dropna=False).to_dict() if not excluded_df.empty else {},
        "label_rule": {
            "stage1_target": {"0": "MIA_AIS", "1": "invasive"},
            "stage2_target": {"0": "low_risk_invasive", "1": "high_risk_invasive"},
            "stage2_eligible": "invasive, not explicitly mucinous, PathologicT in T1a/T1b/T1c/T2a, and either any known high-risk feature positive or all risk variables known negative",
            "mucinous_handling": "path_mucinous==1 excluded from stage2; blank/NA path_mucinous remains eligible subject to risk-feature missingness rules",
            "stage2_high_risk": "Invasive size >2 cm OR path_iaslc_grade==3 OR LVI==1 OR VPI==1 OR STAS==1; any known positive feature is sufficient even if another risk variable is missing",
            "stage2_low_risk": "Known invasive size <=2 cm with known non-high-risk path_iaslc_grade and known LVI==0, VPI==0, and STAS==0",
            "stage2_missing_handling": "masked only when no high-risk feature is known positive and at least one required risk variable is missing",
            "removed_from_model": "PathologicT T2b or label/stage mismatch",
            "ignored_columns": ["conventional_grade", "highrisk"],
        },
    }
    out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True))

    print(f"[OK] model patients: {len(patient_df)}")
    print(f"[OK] model scans: {len(scan_df)}")
    print(f"[OK] stage2 label patients: {len(stage2_df)}")
    print(f"[OK] excluded patients: {len(excluded_df)}")
    print("[OK] patient splits:")
    print(patient_df["split"].value_counts(dropna=False).to_string())
    print("[OK] stage1 labels:")
    print(patient_df["stage1_label"].value_counts(dropna=False).to_string())
    print("[OK] stage2 loss mask:")
    print(patient_df["stage2_loss_mask"].value_counts(dropna=False).to_string())
    print("[OK] stage2 labels:")
    print(patient_df["stage2_label"].replace("", "<masked>").value_counts(dropna=False).to_string())
    print("[OK] risk groups:")
    print(patient_df["risk_group"].value_counts(dropna=False).to_string())
    if not excluded_df.empty:
        print("[OK] exclusions:")
        print(excluded_df["exclude_reason"].value_counts(dropna=False).to_string())
    print(f"[OK] wrote patient manifest: {out_patient}")
    print(f"[OK] wrote scan manifest: {out_scan}")
    print(f"[OK] wrote stage2 labels: {out_stage2_labels}")
    print(f"[OK] wrote excluded report: {out_excluded}")
    print(f"[OK] wrote summary: {out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
