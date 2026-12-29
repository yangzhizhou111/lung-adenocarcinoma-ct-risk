#!/usr/bin/env python3
"""Build an allowlisted patient table for an approved derived-patch release.

The input identifier map is controlled data. The output contains release
pseudonyms only and is suitable for public release only after institutional
privacy review and IRB/data-use approval.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


FIELDS = [
    "subject_id",
    "split",
    "risk_group",
    "stage1_target",
    "stage1_label",
    "stage2_eligible",
    "stage2_target",
    "stage2_label",
    "age_years",
    "sex",
    "smoking_history",
    "fev1_percent_predicted",
    "pathologic_t_stage",
    "total_tumor_size_cm",
    "invasive_tumor_size_cm",
    "iaslc_grade",
    "stas",
    "vpi",
    "lvi",
    "mucinous_histology",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modeling-labels", type=Path, required=True)
    parser.add_argument("--total-size-audit", type=Path, required=True)
    parser.add_argument("--invasive-size-audit", type=Path, required=True)
    parser.add_argument("--id-map", type=Path, required=True)
    parser.add_argument("--patch-manifest", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-summary", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.expanduser().resolve().open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def finite_text(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        number = float(text)
    except ValueError:
        return ""
    return f"{number:g}" if math.isfinite(number) else ""


def first_text(row: dict[str, str], *columns: str) -> str:
    for column in columns:
        value = str(row.get(column, "") or "").strip()
        if value:
            return value
    return ""


def require_any_column(rows: list[dict[str, str]], aliases: tuple[str, ...], label: str) -> None:
    columns = set(rows[0]) if rows else set()
    if not columns.intersection(aliases):
        raise SystemExit(f"Modeling labels are missing {label}; expected one of {list(aliases)}")


def normalize_sex(value: Any) -> str:
    text = str(value or "").strip().upper()
    if text in {"F", "FEMALE"}:
        return "female"
    if text in {"M", "MALE"}:
        return "male"
    return "unknown"


SMOKING_LABELS = {"0": "never", "1": "current", "2": "former", "": "unknown"}


def smoking_code(value: Any) -> str:
    """Encode nominal categories. Zero is a reported history, not missing."""
    text = "" if value is None else str(value).strip().lower()
    if text in {"never", "never smoker", "never smoked", "0", "0.0"}:
        return "0"
    if text in {"past", "past smoker", "former", "former smoker", "2", "2.0"}:
        return "2"
    if text in {"current", "current smoker", "active", "active smoker", "1", "1.0"}:
        return "1"
    if text in {"", "nan", "none", "null", "unknown"}:
        return ""
    raise ValueError("Unrecognized smoking category")


def smoking_from_row(row: dict) -> str:
    for column in ("Smoking", "smoking_history", "CigaretteSmokingHistory"):
        code = smoking_code(row.get(column))
        if code != "":
            return code
    return ""


def reader_smoking_label(value: Any) -> str:
    category = SMOKING_LABELS[smoking_code(value)]
    return "Unknown" if category == "unknown" else category.capitalize() + " smoker"


def normalize_binary(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"1", "1.0", "yes", "positive", "true"}:
        return "positive"
    if text in {"0", "0.0", "no", "negative", "false"}:
        return "negative"
    return "unknown"


def normalize_grade(value: Any) -> str:
    text = str(value or "").strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text if text in {"1", "2", "3"} else "unknown"


def normalize_t_stage(value: Any) -> str:
    text = str(value or "").strip()
    if text.lower().startswith("pt"):
        text = text[1:]
    canonical = {value.lower(): value for value in ("Tis", "T1mi", "T1a", "T1b", "T1c", "T2a")}
    return canonical.get(text.lower(), "")


def size_cm(row: dict[str, str] | None, column: str) -> str:
    if row is None:
        return ""
    text = finite_text(row.get(column, ""))
    return "" if not text else f"{float(text) / 10.0:g}"


def unique_by(rows: list[dict[str, str]], key: str, label: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        value = str(row.get(key, "")).strip()
        if not value:
            raise SystemExit(f"{label} contains a blank {key}.")
        if value in out:
            raise SystemExit(f"{label} contains duplicate {key}: {value}")
        out[value] = row
    return out


def main() -> int:
    args = parse_args()
    destination = args.out_csv.expanduser().resolve()
    if destination.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite: {destination}")

    label_rows = read_rows(args.modeling_labels)
    if not label_rows:
        raise SystemExit("Modeling labels are empty.")
    for aliases, label in [
        (("Age", "age", "age_years"), "age"),
        (("Sex", "sex"), "sex"),
        (("Smoking", "smoking_history", "CigaretteSmokingHistory"), "smoking history"),
        (("FEV1", "fev1", "FEV1Predicted", "fev1_percent_predicted"), "FEV1 percent predicted"),
        (("PathologicT", "pathologic_t_stage"), "pathologic T stage"),
        (("path_iaslc_grade", "iaslc_grade"), "IASLC grade"),
        (("STAS", "stas"), "STAS"),
        (("VPI", "vpi"), "VPI"),
        (("LVI", "lvi"), "LVI"),
        (("path_mucinous", "mucinous", "mucinous_histology"), "mucinous histology"),
    ]:
        require_any_column(label_rows, aliases, label)
    labels = unique_by(label_rows, "patient_id", "modeling labels")
    total_sizes = unique_by(read_rows(args.total_size_audit), "patient_id", "total-size audit")
    invasive_sizes = unique_by(read_rows(args.invasive_size_audit), "patient_id", "invasive-size audit")

    id_rows = read_rows(args.id_map)
    subject_to_patient: dict[str, str] = {}
    for row in id_rows:
        patient_id = str(row.get("patient_id", "")).strip()
        subject_id = str(row.get("subject_id", "")).strip()
        if not patient_id or not subject_id:
            raise SystemExit("Controlled ID map contains blank patient_id or subject_id.")
        prior = subject_to_patient.setdefault(subject_id, patient_id)
        if prior != patient_id:
            raise SystemExit(f"Public subject {subject_id} maps to multiple controlled patients.")

    patch_rows = read_rows(args.patch_manifest)
    subject_context: dict[str, tuple[str, str, str, str, str, str, str]] = {}
    for row in patch_rows:
        subject_id = str(row.get("subject_id", "")).strip()
        context = (
            str(row.get("split", "")).strip(),
            str(row.get("risk_group", "")).strip(),
            str(row.get("stage1_target", "")).strip(),
            str(row.get("stage1_label", "")).strip(),
            str(row.get("stage2_eligible", "")).strip(),
            str(row.get("stage2_target", "")).strip(),
            str(row.get("stage2_label", "")).strip(),
        )
        prior = subject_context.setdefault(subject_id, context)
        if prior != context:
            raise SystemExit(f"Patch manifest has inconsistent patient-level fields for {subject_id}.")

    output: list[dict[str, str]] = []
    for subject_id in sorted(subject_context):
        patient_id = subject_to_patient.get(subject_id)
        if patient_id is None:
            raise SystemExit(f"Controlled ID map is missing public subject: {subject_id}")
        label = labels.get(patient_id)
        if label is None:
            raise SystemExit(f"Modeling labels are missing controlled patient for {subject_id}.")
        split, risk, s1_target, s1_label, s2_eligible, s2_target, s2_label = subject_context[subject_id]
        smoking = smoking_from_row(label)
        output.append(
            {
                "subject_id": subject_id,
                "split": split,
                "risk_group": risk,
                "stage1_target": s1_target,
                "stage1_label": s1_label,
                "stage2_eligible": s2_eligible,
                "stage2_target": s2_target,
                "stage2_label": s2_label,
                "age_years": finite_text(first_text(label, "Age", "age", "age_years")),
                "sex": normalize_sex(first_text(label, "Sex", "sex")),
                "smoking_history": smoking,
                # FEV1 is the more complete percent-predicted field in the
                # canonical cohort; FEV1Predicted is retained as a fallback.
                "fev1_percent_predicted": finite_text(
                    first_text(label, "FEV1", "fev1", "FEV1Predicted", "fev1_percent_predicted")
                ),
                "pathologic_t_stage": normalize_t_stage(
                    first_text(label, "PathologicT", "pathologic_t_stage")
                ),
                "total_tumor_size_cm": size_cm(
                    total_sizes.get(patient_id), "final_total_tumor_size_mm_after_legacy"
                ),
                "invasive_tumor_size_cm": (
                    size_cm(invasive_sizes.get(patient_id), "final_invasive_tumor_size_mm_after_legacy")
                    if s1_target == "1"
                    else ""
                ),
                "iaslc_grade": normalize_grade(first_text(label, "path_iaslc_grade", "iaslc_grade")),
                "stas": normalize_binary(first_text(label, "STAS", "stas")),
                "vpi": normalize_binary(first_text(label, "VPI", "vpi")),
                "lvi": normalize_binary(first_text(label, "LVI", "lvi")),
                "mucinous_histology": normalize_binary(
                    first_text(label, "path_mucinous", "mucinous", "mucinous_histology")
                ),
            }
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(output)

    summary = {
        "schema_version": 2,
        "n_subjects": len(output),
        "split_counts": dict(sorted(Counter(row["split"] for row in output).items())),
        "risk_group_counts": dict(sorted(Counter(row["risk_group"] for row in output).items())),
        "missing_fev1": sum(not row["fev1_percent_predicted"] for row in output),
        "unknown_smoking": sum(row["smoking_history"] == "" for row in output),
        "smoking_source_precedence": ["Smoking", "smoking_history", "CigaretteSmokingHistory"],
        "contains_direct_identifiers": False,
        "smoking_numeric_code_contract": SMOKING_LABELS,
    }
    summary_path = args.out_summary.expanduser().resolve() if args.out_summary else destination.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
