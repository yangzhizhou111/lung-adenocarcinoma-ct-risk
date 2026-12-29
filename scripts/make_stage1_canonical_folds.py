#!/usr/bin/env python3
"""Create reusable patient-level Stage-I CV fold assignments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ct_preprocess_patch.cli_utils import resolve_path
from ct_preprocess_patch.io_utils import ensure_cohort_dirs


DEFAULT_LABEL_NAME = "stage1_ground_truth_clean_20260604.csv"
DEFAULT_CASCADE_LABEL_NAME = "model_patient_manifest_clean_20260604.csv"
TRAIN_SPLIT = "training_internal"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True)
    ap.add_argument("--labels", default="", help=f"Default: <cohort_root>/metadata/{DEFAULT_LABEL_NAME}")
    ap.add_argument(
        "--cascade-labels",
        default="",
        help=f"Patient-level cascade labels used to balance Stage-II classes. Default: <cohort_root>/metadata/{DEFAULT_CASCADE_LABEL_NAME}",
    )
    ap.add_argument("--out", default="", help="Default: <cohort_root>/metadata/cascade_canonical_5fold_clean_20260604.csv")
    ap.add_argument("--summary-out", default="", help="Default: <cohort_root>/reports/cascade_canonical_5fold_clean_20260604_summary.json")
    ap.add_argument("--train-split", default=TRAIN_SPLIT)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20260605)
    ap.add_argument("--long-horizon-days", type=int, default=183)
    return ap.parse_args()


def split_pipe(value: object) -> list[str]:
    text = str(value or "").strip()
    return [part.strip() for part in text.split("|") if part.strip()]


def read_labels(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"Missing label sheet: {path}")
    df = pd.read_csv(path, dtype=str).fillna("")
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
    required = [
        "mrn",
        "patient_id",
        "split",
        "mia_ais_vs_invasive_target",
        "mia_ais_vs_invasive_label",
        "DateOfSurgery",
        "n_patch_eligible_scans",
        "scan_dates",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise SystemExit(f"Labels missing required columns: {missing}")
    return df


def read_cascade_labels(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"Missing cascade label sheet: {path}")
    df = pd.read_csv(path, dtype=str).fillna("")
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
    required = [
        "patient_id",
        "split",
        "stage1_target",
        "stage1_label",
        "stage2_loss_mask",
        "stage2_target",
        "stage2_label",
        "risk_group",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise SystemExit(f"Cascade labels missing required columns: {missing}")
    if df["patient_id"].duplicated().any():
        duplicates = df.loc[df["patient_id"].duplicated(keep=False), "patient_id"].head(20).tolist()
        raise SystemExit(f"Duplicate patient IDs in cascade labels; examples: {duplicates}")
    return df


def scan_tau_days(row: pd.Series) -> list[int]:
    surgery = pd.to_datetime(row["DateOfSurgery"], errors="coerce")
    scan_dates = pd.to_datetime(pd.Series(split_pipe(row["scan_dates"])), errors="coerce")
    if pd.isna(surgery) or scan_dates.isna().any():
        return []
    return [int((surgery - scan_date).days) for scan_date in scan_dates]


def nscan_bucket(n_scans: int) -> str:
    if n_scans <= 1:
        return "1"
    if n_scans == 2:
        return "2"
    return "3plus"


def make_stratum(row: pd.Series, long_horizon_days: int) -> str:
    n_scans = int(row["n_patch_eligible_scans"])
    taus = scan_tau_days(row)
    has_ge = int(any(tau >= int(long_horizon_days) for tau in taus))
    return f"{row['risk_group']}|n{nscan_bucket(n_scans)}|ge{has_ge}"


def assign_folds(df: pd.DataFrame, n_folds: int, seed: int, tie_order_attempt: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    order_rng = np.random.default_rng(seed + 100_003 * int(tie_order_attempt))
    fold_ids = pd.Series(index=df.index, dtype=int)
    fold_sizes = np.zeros(n_folds, dtype=int)
    stage1_sizes: dict[str, np.ndarray] = {
        str(label): np.zeros(n_folds, dtype=int) for label in sorted(df["mia_ais_vs_invasive_target"].unique())
    }
    risk_group_sizes: dict[str, np.ndarray] = {
        str(label): np.zeros(n_folds, dtype=int) for label in sorted(df["risk_group"].unique())
    }
    risk_group_ge_sizes: dict[str, np.ndarray] = {
        str(label): np.zeros(n_folds, dtype=int) for label in sorted(df["risk_group_ge"].unique())
    }
    ge_sizes: dict[str, np.ndarray] = {
        str(label): np.zeros(n_folds, dtype=int) for label in sorted(df["has_ge_long_horizon_scan"].unique())
    }
    nscan_sizes: dict[str, np.ndarray] = {
        str(label): np.zeros(n_folds, dtype=int) for label in sorted(df["nscan_bucket"].unique())
    }

    # Randomize only equal-size stratum ordering with an explicit seed. The
    # caller searches these deterministic attempts until all core fold counts
    # differ by at most one patient.
    stratum_counts = df["stratum"].astype(str).value_counts(dropna=False).to_dict()
    tie_breakers = {stratum: float(order_rng.random()) for stratum in sorted(stratum_counts)}
    strata_order = sorted(
        stratum_counts,
        key=lambda stratum: (int(stratum_counts[stratum]), tie_breakers[stratum], str(stratum)),
    )
    for stratum in strata_order:
        idx = df.index[df["stratum"] == stratum].to_numpy()
        rng.shuffle(idx)
        for original_i in idx:
            target = str(df.loc[original_i, "mia_ais_vs_invasive_target"])
            risk_group = str(df.loc[original_i, "risk_group"])
            risk_group_ge = str(df.loc[original_i, "risk_group_ge"])
            has_ge = str(df.loc[original_i, "has_ge_long_horizon_scan"])
            nscan = str(df.loc[original_i, "nscan_bucket"])
            candidate_order = sorted(
                range(n_folds),
                key=lambda f: (
                    risk_group_ge_sizes[risk_group_ge][f],
                    risk_group_sizes[risk_group][f],
                    fold_sizes[f],
                    stage1_sizes[target][f],
                    ge_sizes[has_ge][f],
                    nscan_sizes[nscan][f],
                    f,
                ),
            )
            fold = int(candidate_order[0])
            fold_ids.loc[original_i] = fold
            fold_sizes[fold] += 1
            stage1_sizes[target][fold] += 1
            risk_group_sizes[risk_group][fold] += 1
            risk_group_ge_sizes[risk_group_ge][fold] += 1
            ge_sizes[has_ge][fold] += 1
            nscan_sizes[nscan][fold] += 1
    return fold_ids.astype(int)


def summarize(out_df: pd.DataFrame, n_folds: int) -> dict[str, Any]:
    by_fold_label = (
        out_df.groupby(["fold", "mia_ais_vs_invasive_label"], dropna=False)
        .size()
        .reset_index(name="n")
        .sort_values(["fold", "mia_ais_vs_invasive_label"])
    )
    by_fold_stratum = (
        out_df.groupby(["fold", "stratum"], dropna=False)
        .size()
        .reset_index(name="n")
        .sort_values(["fold", "stratum"])
    )
    stage2_eligible = out_df.loc[out_df["stage2_loss_mask"] == "1"].copy()
    return {
        "n_patients": int(len(out_df)),
        "n_folds": int(n_folds),
        "fold_counts": out_df["fold"].value_counts().sort_index().astype(int).to_dict(),
        "label_counts": out_df["mia_ais_vs_invasive_label"].value_counts(dropna=False).to_dict(),
        "by_fold_label": by_fold_label.to_dict(orient="records"),
        "by_fold_stratum": by_fold_stratum.to_dict(orient="records"),
        "risk_group_by_fold": (
            out_df.groupby(["fold", "risk_group"], dropna=False).size().reset_index(name="n").to_dict(orient="records")
        ),
        "stage2_label_by_fold": (
            stage2_eligible.groupby(["fold", "stage2_label"], dropna=False)
            .size()
            .reset_index(name="n")
            .to_dict(orient="records")
        ),
        "stage2_label_by_fold_and_ge183": (
            stage2_eligible.groupby(["fold", "has_ge_long_horizon_scan", "stage2_label"], dropna=False)
            .size()
            .reset_index(name="n")
            .to_dict(orient="records")
        ),
        "nscan_bucket_by_fold": (
            out_df.groupby(["fold", "nscan_bucket"], dropna=False).size().reset_index(name="n").to_dict(orient="records")
        ),
        "ge183_by_fold": (
            out_df.groupby(["fold", "has_ge_long_horizon_scan"], dropna=False)
            .size()
            .reset_index(name="n")
            .to_dict(orient="records")
        ),
    }


def balance_checks(out_df: pd.DataFrame, n_folds: int) -> dict[str, Any]:
    fold_index = [str(fold) for fold in range(n_folds)]

    def ranges(row_column: str, column_column: str | None = None, eligible: pd.Series | None = None) -> dict[str, int]:
        source = out_df.loc[eligible].copy() if eligible is not None else out_df
        if column_column is None:
            counts = source[row_column].astype(str).value_counts().reindex(fold_index, fill_value=0)
            return {"all": int(counts.max() - counts.min())}
        table = pd.crosstab(source[row_column].astype(str), source[column_column].astype(str))
        table = table.reindex(index=fold_index, fill_value=0)
        return {str(column): int(table[column].max() - table[column].min()) for column in table.columns}

    checks = {
        "total_fold_count_ranges": ranges("fold"),
        "stage1_label_ranges": ranges("fold", "mia_ais_vs_invasive_label"),
        "risk_group_ranges": ranges("fold", "risk_group"),
        "stage2_label_ranges": ranges("fold", "stage2_label", eligible=out_df["stage2_loss_mask"] == "1"),
        "ge183_ranges": ranges("fold", "has_ge_long_horizon_scan"),
    }
    max_core_range = max(value for group in checks.values() for value in group.values())
    checks["max_core_range"] = int(max_core_range)
    checks["passed_max_range_1"] = bool(max_core_range <= 1)
    return checks


def find_balanced_fold_assignment(
    train: pd.DataFrame,
    n_folds: int,
    seed: int,
    max_attempts: int = 512,
) -> tuple[pd.Series, dict[str, Any]]:
    best_folds: pd.Series | None = None
    best_checks: dict[str, Any] | None = None
    best_score: tuple[int, int, int] | None = None
    best_attempt = -1
    for attempt in range(max_attempts):
        folds = assign_folds(train, n_folds=n_folds, seed=seed, tie_order_attempt=attempt)
        candidate = train.copy()
        candidate["fold"] = folds.astype(str)
        checks = balance_checks(candidate, n_folds)
        range_sum = int(
            sum(
                value
                for key, group in checks.items()
                if key.endswith("_ranges")
                for value in group.values()
            )
        )
        score = (int(checks["max_core_range"]), range_sum, attempt)
        if best_score is None or score < best_score:
            best_folds = folds
            best_checks = checks
            best_score = score
            best_attempt = attempt
        if checks["passed_max_range_1"]:
            return folds, {
                "attempt": int(attempt),
                "attempts_evaluated": int(attempt + 1),
                "max_attempts": int(max_attempts),
                "balance_checks": checks,
            }
    raise SystemExit(
        "Unable to find cascade-balanced canonical folds after "
        f"{max_attempts} deterministic attempts. Best attempt={best_attempt}; "
        f"checks={json.dumps(best_checks, indent=2, sort_keys=True)}"
    )


def main() -> int:
    args = parse_args()
    cohort_root = resolve_path(args.cohort_root)
    dirs = ensure_cohort_dirs(cohort_root)
    labels_path = resolve_path(args.labels) if args.labels else dirs["metadata"] / DEFAULT_LABEL_NAME
    cascade_labels_path = (
        resolve_path(args.cascade_labels)
        if args.cascade_labels
        else dirs["metadata"] / DEFAULT_CASCADE_LABEL_NAME
    )
    out_path = resolve_path(args.out) if args.out else dirs["metadata"] / "cascade_canonical_5fold_clean_20260604.csv"
    summary_path = (
        resolve_path(args.summary_out)
        if args.summary_out
        else dirs["reports"] / "cascade_canonical_5fold_clean_20260604_summary.json"
    )
    labels = read_labels(labels_path)
    train = labels.loc[labels["split"] == str(args.train_split)].copy().reset_index(drop=True)
    if train.empty:
        raise SystemExit(f"No training patients for split={args.train_split}")
    cascade_labels = read_cascade_labels(cascade_labels_path)
    cascade_train = cascade_labels.loc[cascade_labels["split"] == str(args.train_split)].copy()
    cascade_columns = [
        "patient_id",
        "stage1_target",
        "stage1_label",
        "stage2_loss_mask",
        "stage2_target",
        "stage2_label",
        "risk_group",
    ]
    train = train.merge(
        cascade_train[cascade_columns],
        on="patient_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_cascade"),
    )
    missing_cascade = train["risk_group"].astype(str).str.strip() == ""
    if missing_cascade.any():
        examples = train.loc[missing_cascade, ["patient_id", "mrn"]].head(20).to_dict(orient="records")
        raise SystemExit(f"Missing cascade labels for training patients; examples: {examples}")
    stage1_mismatch = (
        (train["mia_ais_vs_invasive_target"] != train["stage1_target"])
        | (train["mia_ais_vs_invasive_label"] != train["stage1_label"])
    )
    if stage1_mismatch.any():
        examples = train.loc[
            stage1_mismatch,
            [
                "patient_id",
                "mia_ais_vs_invasive_target",
                "stage1_target",
                "mia_ais_vs_invasive_label",
                "stage1_label",
            ],
        ].head(20)
        raise SystemExit(f"Stage-I labels conflict with cascade manifest; first examples:\n{examples.to_string(index=False)}")
    train["n_scans"] = train["n_patch_eligible_scans"].astype(int)
    train["nscan_bucket"] = train["n_scans"].map(nscan_bucket)
    train["_tau_days"] = train.apply(scan_tau_days, axis=1)
    train["has_ge_long_horizon_scan"] = train["_tau_days"].map(lambda vals: int(any(tau >= int(args.long_horizon_days) for tau in vals)))
    train["risk_group_ge"] = (
        train["risk_group"].astype(str) + "|ge" + train["has_ge_long_horizon_scan"].astype(str)
    )
    train["stratum"] = train.apply(lambda row: make_stratum(row, int(args.long_horizon_days)), axis=1)
    fold_assignment, assignment_search = find_balanced_fold_assignment(
        train,
        n_folds=int(args.folds),
        seed=int(args.seed),
    )
    train["fold"] = fold_assignment.astype(str)

    out_cols = [
        "mrn",
        "patient_id",
        "split",
        "fold",
        "mia_ais_vs_invasive_target",
        "mia_ais_vs_invasive_label",
        "stage2_loss_mask",
        "stage2_target",
        "stage2_label",
        "risk_group",
        "n_scans",
        "nscan_bucket",
        "has_ge_long_horizon_scan",
        "stratum",
    ]
    out_df = train[out_cols].sort_values(["fold", "mia_ais_vs_invasive_label", "patient_id"]).reset_index(drop=True)
    checks = balance_checks(out_df, int(args.folds))
    if not checks["passed_max_range_1"]:
        raise SystemExit(f"Canonical cascade fold balance failed: {json.dumps(checks, indent=2, sort_keys=True)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    summary = summarize(out_df, int(args.folds))
    summary.update(
        {
            "labels": str(labels_path),
            "cascade_labels": str(cascade_labels_path),
            "train_split": str(args.train_split),
            "seed": int(args.seed),
            "long_horizon_days": int(args.long_horizon_days),
            "out": str(out_path),
            "balance_checks": checks,
            "assignment_search": assignment_search,
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"[OK] wrote folds: {out_path}")
    print(f"[OK] wrote summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
