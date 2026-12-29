"""Shared input and metric helpers for cascade model selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ensemble_stage1_emv_fmcib import bootstrap_metrics, metrics


KNOWN_RISK_GROUPS = {"MIA_AIS", "low_risk_invasive", "high_risk_invasive"}


def load_labels(cohort_root: Path) -> pd.DataFrame:
    candidates = [
        cohort_root / "metadata" / "model_patient_manifest_clean_20260604.csv",
        cohort_root / "metadata" / "modeling_labels_patient_clean_20260604.csv",
    ]
    for path in candidates:
        if path.is_file():
            labels = pd.read_csv(path, dtype={"patient_id": str}).fillna("")
            keep = [
                "patient_id",
                "mrn",
                "split",
                "stage1_target",
                "stage1_label",
                "stage2_loss_mask",
                "stage2_target",
                "stage2_label",
                "risk_group",
            ]
            return labels[[column for column in keep if column in labels.columns]].drop_duplicates("patient_id")
    raise SystemExit(f"Could not find label manifest under {cohort_root / 'metadata'}")


def add_labels(predictions: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    output = predictions.merge(
        labels,
        on="patient_id",
        how="left",
        suffixes=("", "_label_sheet"),
        validate="many_to_one",
    )
    if output["risk_group"].isna().any():
        raise SystemExit("Predictions could not be fully matched to labels.")
    output = output.loc[output["risk_group"].astype(str).isin(KNOWN_RISK_GROUPS)].copy()
    output["high_risk_target"] = (output["risk_group"].astype(str) == "high_risk_invasive").astype(int)
    return output


def load_stage1(
    stage1_dir: Path,
    labels: pd.DataFrame,
    probability_column: str,
    internal: bool,
) -> pd.DataFrame:
    path = stage1_dir / ("internal_oof_predictions.csv" if internal else "external_predictions.csv")
    if not path.is_file():
        raise SystemExit(f"Missing Stage-I predictions: {path}")
    frame = pd.read_csv(path, dtype={"patient_id": str}).fillna("")
    if probability_column not in frame.columns:
        raise SystemExit(f"{path} missing {probability_column}")
    keep = ["patient_id", probability_column] + (["fold"] if internal and "fold" in frame.columns else [])
    return add_labels(frame[keep].copy(), labels).rename(columns={probability_column: "prob_invasive"})


def direct_predictions(
    direct_dir: Path,
    labels: pd.DataFrame,
    probability_column: str,
    internal: bool,
) -> pd.DataFrame:
    path = direct_dir / ("internal_oof_predictions.csv" if internal else "external_predictions.csv")
    if not path.is_file():
        raise SystemExit(f"Missing direct ensemble predictions: {path}")
    frame = pd.read_csv(path, dtype={"patient_id": str}).fillna("")
    if probability_column not in frame.columns:
        raise SystemExit(f"{path} missing {probability_column}")
    keep = ["patient_id", probability_column] + (["fold"] if internal and "fold" in frame.columns else [])
    return add_labels(frame[keep].copy(), labels).rename(
        columns={probability_column: "prob_high_risk_end_to_end"}
    )


def metric_row(
    model: str,
    frame: pd.DataFrame,
    probability_column: str,
    external: bool,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    target = frame["high_risk_target"].to_numpy(dtype=np.int64)
    probability = frame[probability_column].to_numpy(dtype=np.float64)
    row: dict[str, Any] = {"model": model, **metrics(target, probability)}
    if external and n_boot > 0:
        for key, interval in bootstrap_metrics(target, probability, n_boot, seed).items():
            row[f"{key}_ci_low"] = interval["low"]
            row[f"{key}_ci_high"] = interval["high"]
            row[f"{key}_n_boot_valid"] = interval["n_boot_valid"]
    return row
