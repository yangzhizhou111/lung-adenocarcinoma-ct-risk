#!/usr/bin/env python3
"""Build the canonical stage-I MIA/AIS-vs-invasive ground-truth label sheet."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_VERSION = "v1_stage1_reviewed_2026-05-10"
REMOVED_STAGES = {"T2b"}
MIA_AIS_STAGES = {"Tis", "T1mi"}
INVASIVE_ALLOWED_STAGES = {"T1a", "T1b", "T1c", "T2a"}

OUTPUT_COLUMNS = [
    "mrn",
    "patient_id",
    "split",
    "mia_ais_vs_invasive_target",
    "mia_ais_vs_invasive_label",
    "DateOfSurgery",
    "n_patch_eligible_scans",
    "accessions",
    "scan_dates",
    "timepoints",
    "reviewed_lesion_lobe",
    "original_LesionLobe",
    "stage1_label_version",
    "stage1_label_source",
]

PATH_RISK_COLUMNS_FORBIDDEN = {
    "PathologicT",
    "MIA",
    "path_mucinous",
    "path_iaslc_grade",
    "conventional_grade",
    "LVI",
    "VPI",
    "STAS",
    "InvTumorSize",
    "LungCancerHistology",
    "highrisk",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="final_patch_complete.xlsx", help="Cleaned complete reviewed patient list.")
    ap.add_argument("--out-csv", default="label_sheets/stage1_ground_truth_v1.csv", help="Canonical stage-I CSV output.")
    ap.add_argument(
        "--out-xlsx",
        default="label_sheets/stage1_ground_truth_v1.xlsx",
        help="Optional Excel viewing copy. Use '' to skip.",
    )
    ap.add_argument("--out-excluded", default="label_sheets/stage1_ground_truth_v1_excluded.csv", help="Excluded patient report.")
    ap.add_argument("--out-summary", default="label_sheets/stage1_ground_truth_v1_summary.json", help="Validation summary JSON.")
    ap.add_argument("--version", default=DEFAULT_VERSION, help="Label sheet version string.")
    return ap.parse_args()


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"Missing input file: {path}")
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path, dtype=str, engine="openpyxl").fillna("")
    return pd.read_csv(path, dtype=str).fillna("")


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(col).strip() for col in out.columns]
    for col in out.columns:
        out[col] = out[col].astype(str).str.strip()
    return out


def split_pipe(value: object) -> list[str]:
    return [part.strip() for part in str(value or "").split("|") if part.strip()]


def require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise SystemExit(f"Input missing required columns: {missing}")


def truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def exclusion_reason(row: pd.Series) -> str:
    mrn = str(row.get("mrn", "")).strip()
    patient_id = str(row.get("patient_id", "")).strip()
    mia = str(row.get("MIA", "")).strip()
    stage = str(row.get("PathologicT", "")).strip()

    if not mrn:
        return "missing_mrn"
    if not mrn.isdigit():
        return f"non_digit_mrn:{mrn}"
    if len(mrn) < 7:
        return f"short_mrn:{mrn}"
    if not patient_id:
        return "missing_patient_id"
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


def validate_scan_lists(row: pd.Series) -> str:
    n_text = str(row.get("n_patch_eligible_scans", "")).strip()
    if not n_text.isdigit():
        return f"invalid_n_patch_eligible_scans:{n_text}"
    n_expected = int(n_text)
    accessions = split_pipe(row.get("accessions", ""))
    scan_dates = split_pipe(row.get("scan_dates", ""))
    timepoints = split_pipe(row.get("timepoints", ""))
    if len(accessions) != n_expected or len(scan_dates) != n_expected or len(timepoints) != n_expected:
        return (
            "scan_list_count_mismatch:"
            f"expected={n_expected},accessions={len(accessions)},scan_dates={len(scan_dates)},timepoints={len(timepoints)}"
        )
    surgery = pd.to_datetime(str(row.get("DateOfSurgery", "")).strip(), errors="coerce")
    if pd.isna(surgery):
        return "invalid_DateOfSurgery"
    for scan_date in scan_dates:
        scan = pd.to_datetime(scan_date, errors="coerce")
        if pd.isna(scan):
            return f"invalid_scan_date:{scan_date}"
        if int((surgery - scan).days) < 0:
            return f"negative_tau_days:{scan_date}"
    return ""


def make_stage1_row(row: pd.Series, version: str, source_name: str) -> dict[str, Any]:
    mia = str(row["MIA"]).strip()
    label = "MIA_AIS" if mia == "1" else "invasive"
    target = "0" if label == "MIA_AIS" else "1"
    return {
        "mrn": row["mrn"],
        "patient_id": row["patient_id"],
        "split": row["split"],
        "mia_ais_vs_invasive_target": target,
        "mia_ais_vs_invasive_label": label,
        "DateOfSurgery": row["DateOfSurgery"],
        "n_patch_eligible_scans": row["n_patch_eligible_scans"],
        "accessions": row["accessions"],
        "scan_dates": row["scan_dates"],
        "timepoints": row["timepoints"],
        "reviewed_lesion_lobe": row.get("reviewed_lesion_lobe", ""),
        "original_LesionLobe": row.get("original_LesionLobe", ""),
        "stage1_label_version": version,
        "stage1_label_source": source_name,
    }


def write_xlsx_with_text_columns(df: pd.DataFrame, path: Path) -> None:
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter
    except Exception as exc:  # pragma: no cover - optional convenience output
        print(f"[WARN] skipping xlsx output because openpyxl is unavailable: {exc}")
        return

    wb = Workbook()
    ws = wb.active
    ws.title = "stage1_ground_truth"
    ws.append(list(df.columns))
    for row in df.itertuples(index=False, name=None):
        ws.append(list(row))

    header_fill = PatternFill(fill_type="solid", fgColor="1F4E79")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font

    text_cols = {"mrn", "patient_id", "accessions", "scan_dates", "timepoints"}
    for idx, col in enumerate(df.columns, start=1):
        col_letter = get_column_letter(idx)
        width = min(max(len(col) + 2, int(df[col].astype(str).str.len().quantile(0.95)) + 2), 42)
        ws.column_dimensions[col_letter].width = width
        if col in text_cols:
            for cell in ws[col_letter]:
                cell.number_format = "@"
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    wb.save(path)


def main() -> int:
    args = parse_args()
    in_path = Path(args.input).expanduser().resolve()
    out_csv = Path(args.out_csv).expanduser().resolve()
    out_xlsx = Path(args.out_xlsx).expanduser().resolve() if args.out_xlsx else None
    out_excluded = Path(args.out_excluded).expanduser().resolve()
    out_summary = Path(args.out_summary).expanduser().resolve()

    df = clean_df(read_table(in_path))
    required = [
        "mrn",
        "patient_id",
        "split",
        "PathologicT",
        "MIA",
        "DateOfSurgery",
        "n_patch_eligible_scans",
        "accessions",
        "scan_dates",
        "timepoints",
    ]
    require_columns(df, required)

    if df["mrn"].duplicated().any():
        dup = df.loc[df["mrn"].duplicated(keep=False), "mrn"].head(20).tolist()
        raise SystemExit(f"Duplicate MRNs in input; first examples: {dup}")
    if df["patient_id"].duplicated().any():
        dup = df.loc[df["patient_id"].duplicated(keep=False), "patient_id"].head(20).tolist()
        raise SystemExit(f"Duplicate patient_id values in input; first examples: {dup}")

    included: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        reason = exclusion_reason(row)
        if not reason:
            reason = validate_scan_lists(row)
        if reason:
            excluded.append(
                {
                    "mrn": row.get("mrn", ""),
                    "patient_id": row.get("patient_id", ""),
                    "split": row.get("split", ""),
                    "MIA": row.get("MIA", ""),
                    "PathologicT": row.get("PathologicT", ""),
                    "exclude_reason": reason,
                }
            )
            continue
        included.append(make_stage1_row(row, args.version, in_path.name))

    out = pd.DataFrame(included, columns=OUTPUT_COLUMNS)
    excluded_df = pd.DataFrame(excluded)

    leaked = sorted(PATH_RISK_COLUMNS_FORBIDDEN.intersection(out.columns))
    if leaked:
        raise SystemExit(f"Output unexpectedly contains path/risk columns: {leaked}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_excluded.parent.mkdir(parents=True, exist_ok=True)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False, quoting=csv.QUOTE_ALL)
    excluded_df.to_csv(out_excluded, index=False, quoting=csv.QUOTE_ALL)
    if out_xlsx is not None:
        out_xlsx.parent.mkdir(parents=True, exist_ok=True)
        write_xlsx_with_text_columns(out, out_xlsx)

    n_scans = pd.to_numeric(out["n_patch_eligible_scans"], errors="raise")
    summary = {
        "input": str(in_path),
        "stage1_label_version": args.version,
        "included_patients": int(len(out)),
        "included_scans": int(n_scans.sum()),
        "excluded_patients": int(len(excluded_df)),
        "target_definition": {
            "0": "MIA_AIS",
            "1": "invasive",
        },
        "excluded_reason_counts": excluded_df["exclude_reason"].value_counts(dropna=False).to_dict()
        if not excluded_df.empty
        else {},
        "split_counts": out["split"].value_counts(dropna=False).to_dict(),
        "label_counts": out["mia_ais_vs_invasive_label"].value_counts(dropna=False).to_dict(),
        "split_by_label": pd.crosstab(out["split"], out["mia_ais_vs_invasive_label"]).to_dict(),
        "scan_count_distribution": n_scans.value_counts().sort_index().to_dict(),
        "output_columns": list(out.columns),
        "forbidden_path_or_risk_columns_absent": True,
    }
    out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True))

    print(f"[OK] included patients: {len(out)}")
    print(f"[OK] included scans: {int(n_scans.sum())}")
    print(f"[OK] excluded patients: {len(excluded_df)}")
    print("[OK] label counts:")
    print(out["mia_ais_vs_invasive_label"].value_counts(dropna=False).to_string())
    print("[OK] split by label:")
    print(pd.crosstab(out["split"], out["mia_ais_vs_invasive_label"], margins=True).to_string())
    print("[OK] scan count distribution:")
    print(n_scans.value_counts().sort_index().to_string())
    if not excluded_df.empty:
        print("[OK] exclusions:")
        print(excluded_df["exclude_reason"].value_counts(dropna=False).to_string())
    print(f"[OK] wrote canonical CSV: {out_csv}")
    if out_xlsx is not None:
        print(f"[OK] wrote Excel viewing copy: {out_xlsx}")
    print(f"[OK] wrote excluded report: {out_excluded}")
    print(f"[OK] wrote summary: {out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
