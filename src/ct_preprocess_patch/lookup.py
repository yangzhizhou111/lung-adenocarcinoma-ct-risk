"""Lookup import and normalization helpers."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .constants import EXPECTED_LOOKUP_COLUMNS, TIMEPOINTS
from .models import ExpectedScan


def normalize_mrn(value: object) -> str:
    """Normalize MRN values as strings without decimal suffixes."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def normalize_accession(value: object) -> str:
    """Normalize accession values as stripped strings."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text in {"", "#NULL!", "NULL", "nan", "NaN"}:
        return ""
    return text


def normalize_lobe(value: object) -> str:
    """Normalize lesion lobe code."""
    if pd.isna(value):
        return ""
    return str(value).strip().upper()


def normalize_excel_date(value: object) -> str:
    """Normalize mixed Excel date representations into YYYY-MM-DD."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text in {"", "#NULL!", "NULL", "nan", "NaN"}:
        return ""

    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return ""
    return ts.strftime("%Y-%m-%d")


def load_lookup_dataframe(lookup_xlsx: Path) -> pd.DataFrame:
    """Load lookup Excel and preserve original columns where possible."""
    df = pd.read_excel(lookup_xlsx, dtype=object)
    missing = [col for col in EXPECTED_LOOKUP_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Lookup is missing required columns: {missing}")
    return df.copy()


def normalize_lookup_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a normalized copy of the lookup dataframe."""
    out = df.copy()

    out["MRN"] = out["MRN"].map(normalize_mrn)
    out["DateOfSurgery"] = out["DateOfSurgery"].map(normalize_excel_date)
    out["LesionLobe"] = out["LesionLobe"].map(normalize_lobe)

    for tp in TIMEPOINTS:
        out[f"{tp}_Accession"] = out[f"{tp}_Accession"].map(normalize_accession)
        out[f"{tp}_Date"] = out[f"{tp}_Date"].map(normalize_excel_date)

    out.insert(0, "patient_id", [f"P{idx + 1:05d}" for idx in range(len(out))])
    out["patient_id"] = out["patient_id"].astype("string")
    out["MRN"] = out["MRN"].astype("string")
    out["DateOfSurgery"] = out["DateOfSurgery"].astype("string")
    out["LesionLobe"] = out["LesionLobe"].astype("string")
    for tp in TIMEPOINTS:
        out[f"{tp}_Accession"] = out[f"{tp}_Accession"].astype("string")
        out[f"{tp}_Date"] = out[f"{tp}_Date"].astype("string")
    return out


def expand_expected_scans(df: pd.DataFrame) -> pd.DataFrame:
    """Expand normalized patient-level lookup rows into scan-level rows."""
    rows: list[dict[str, str]] = []
    for _, row in df.iterrows():
        for tp in TIMEPOINTS:
            accession = row.get(f"{tp}_Accession", "")
            if not accession:
                continue
            scan = ExpectedScan(
                patient_id=str(row["patient_id"]),
                mrn=str(row["MRN"]),
                lesion_lobe=str(row["LesionLobe"]),
                date_of_surgery=str(row["DateOfSurgery"]),
                original_timepoint=tp,
                original_accession=str(accession),
                original_scan_date=str(row.get(f"{tp}_Date", "")),
            )
            rows.append(asdict(scan))

    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(
            columns=[
                "patient_id",
                "mrn",
                "lesion_lobe",
                "date_of_surgery",
                "original_timepoint",
                "original_accession",
                "original_scan_date",
            ]
        )

    out = out.sort_values(
        by=["mrn", "original_scan_date", "original_timepoint", "original_accession"],
        ascending=[True, True, True, True],
        na_position="last",
    ).reset_index(drop=True)
    return deduplicate_expected_scans(out)


def deduplicate_expected_scans(expected_scans_df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse exact duplicate scan rows within a patient.

    Deduplication rule:
    - same patient_id
    - same original_accession
    - same original_scan_date

    When duplicates are identical apart from original_timepoint, keep one row and
    prefer the later-intent slot:
      CT2 > CT1 > CT0

    This handles lookup rows where the same scan was entered twice across timepoint
    columns but really corresponds to a single study/date.
    """
    if expected_scans_df.empty:
        return expected_scans_df.copy()

    out = expected_scans_df.copy()
    timepoint_rank = {"CT2": 0, "CT1": 1, "CT0": 2}
    out["_tp_rank"] = out["original_timepoint"].map(timepoint_rank).fillna(99)

    out = (
        out.sort_values(
            by=[
                "patient_id",
                "original_accession",
                "original_scan_date",
                "_tp_rank",
            ],
            ascending=[True, True, True, True],
            na_position="last",
        )
        .drop_duplicates(
            subset=["patient_id", "original_accession", "original_scan_date"],
            keep="first",
        )
        .drop(columns=["_tp_rank"])
        .sort_values(
            by=["mrn", "original_scan_date", "original_timepoint", "original_accession"],
            ascending=[True, True, True, True],
            na_position="last",
        )
        .reset_index(drop=True)
    )
    return out


def build_lookup_validation_issues(
    lookup_df: pd.DataFrame,
    expected_scans_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build a validation report for lookup issues that should be reviewed."""
    issues: list[dict[str, str]] = []

    for _, row in lookup_df.iterrows():
        patient_id = str(row.get("patient_id", ""))
        mrn = str(row.get("MRN", ""))
        lesion_lobe = str(row.get("LesionLobe", ""))

        if not mrn:
            issues.append(
                {
                    "issue_type": "missing_mrn",
                    "patient_id": patient_id,
                    "mrn": mrn,
                    "original_timepoint": "",
                    "original_accession": "",
                    "details": "Lookup row is missing MRN.",
                }
            )

        if not lesion_lobe:
            issues.append(
                {
                    "issue_type": "missing_lesion_lobe",
                    "patient_id": patient_id,
                    "mrn": mrn,
                    "original_timepoint": "",
                    "original_accession": "",
                    "details": "Lookup row is missing LesionLobe.",
                }
            )

        for tp in TIMEPOINTS:
            accession = str(row.get(f"{tp}_Accession", ""))
            scan_date = str(row.get(f"{tp}_Date", ""))
            if accession and not scan_date:
                issues.append(
                    {
                        "issue_type": "missing_scan_date",
                        "patient_id": patient_id,
                        "mrn": mrn,
                        "original_timepoint": tp,
                        "original_accession": accession,
                        "details": f"{tp} accession is present but {tp}_Date is missing or invalid.",
                    }
                )

    if not expected_scans_df.empty:
        dup = (
            expected_scans_df.groupby(
                ["patient_id", "mrn", "original_accession"],
                dropna=False,
            )
            .size()
            .reset_index(name="n")
        )
        dup = dup[dup["n"] > 1].sort_values(["patient_id", "original_accession"]).reset_index(drop=True)

        if not dup.empty:
            timepoints = (
                expected_scans_df.groupby(["patient_id", "original_accession"])["original_timepoint"]
                .apply(lambda s: ",".join(sorted(set(map(str, s)))))
                .reset_index(name="timepoints")
            )
            dup = dup.merge(timepoints, on=["patient_id", "original_accession"], how="left")

            for _, row in dup.iterrows():
                issues.append(
                    {
                        "issue_type": "duplicate_accession_within_patient",
                        "patient_id": str(row["patient_id"]),
                        "mrn": str(row["mrn"]),
                        "original_timepoint": str(row.get("timepoints", "")),
                        "original_accession": str(row["original_accession"]),
                        "details": f"Same accession appears {row['n']} times within the same patient.",
                    }
                )

    columns = [
        "issue_type",
        "patient_id",
        "mrn",
        "original_timepoint",
        "original_accession",
        "details",
    ]
    if not issues:
        return pd.DataFrame(columns=columns)

    return pd.DataFrame(issues, columns=columns).sort_values(
        by=["issue_type", "patient_id", "original_accession"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
