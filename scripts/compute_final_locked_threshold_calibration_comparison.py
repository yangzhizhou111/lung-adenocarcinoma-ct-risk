#!/usr/bin/env python3
"""Final locked-threshold and calibration comparison.

This script evaluates the final cross-sectional and longitudinal sensitivity
models using the manuscript rule:

1. Select one operating threshold per model on internal pooled OOF predictions
   only, using the maximum Youden index.
2. Apply that threshold unchanged to both internal OOF and external validation.
3. Report balanced accuracy and confusion metrics at the locked threshold.
4. Report external calibration diagnostics without using external data for
   threshold or model selection.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ModelSpec:
    group: str
    model: str
    endpoint: str
    directory: Path
    internal_file: str
    external_file: str
    probability_candidates: tuple[str, ...]
    target_candidates: tuple[str, ...]
    primary: bool = False


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20260625)
    ap.add_argument("--calibration-bins", type=int, default=10)
    ap.add_argument("--stage1-cross-dir", default="")
    ap.add_argument("--stage1-longitudinal-dir", default="")
    ap.add_argument("--crosssectional-cascade-dir", default="")
    ap.add_argument("--hybrid-cascade-dir", default="")
    ap.add_argument("--full-longitudinal-cascade-dir", default="")
    ap.add_argument(
        "--include-model",
        action="append",
        default=[],
        help="Evaluate only the named model; repeat as needed. The default evaluates all five models.",
    )
    return ap.parse_args()


def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1, dtype=np.float64)
    sorted_p = p[order]
    start = 0
    while start < len(p):
        end = start + 1
        while end < len(p) and sorted_p[end] == sorted_p[start]:
            end += 1
        if end - start > 1:
            ranks[order[start:end]] = float(np.mean(np.arange(start + 1, end + 1)))
        start = end
    rank_sum_pos = float(ranks[pos].sum())
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    p_sorted = p[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    threshold_ends = np.r_[np.flatnonzero(np.diff(p_sorted)), len(p_sorted) - 1]
    precision = tp[threshold_ends] / np.maximum(tp[threshold_ends] + fp[threshold_ends], 1)
    recall = tp[threshold_ends] / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def nll(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def base_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float | int]:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    return {
        "n": int(len(y)),
        "n_positive": int((y == 1).sum()),
        "n_negative": int((y == 0).sum()),
        "auc": auc(y, p),
        "average_precision": average_precision(y, p),
        "nll": nll(y, p),
        "brier": float(np.mean((p - y) ** 2)),
    }


def operating_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float | int]:
    y = np.asarray(y, dtype=np.int64)
    pred = (np.asarray(p, dtype=np.float64) >= float(threshold)).astype(np.int64)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    npv = tn / (tn + fn) if tn + fn else float("nan")
    accuracy = (tp + tn) / len(y) if len(y) else float("nan")
    return {
        "threshold": float(threshold),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "balanced_accuracy": float(np.nanmean([sensitivity, specificity])),
        "accuracy": float(accuracy),
        "ppv": float(ppv),
        "npv": float(npv),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def metric_row(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float | int]:
    return {**base_metrics(y, p), **operating_metrics(y, p, threshold)}


def threshold_grid(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    candidates = np.unique(np.clip(np.r_[0.0, p, 1.0], 0.0, 1.0))
    rows = []
    for threshold in candidates:
        row = operating_metrics(y, p, float(threshold))
        row["youden_index"] = float(row["sensitivity"]) + float(row["specificity"]) - 1.0
        row["distance_to_0p5"] = abs(float(threshold) - 0.5)
        rows.append(row)
    return (
        pd.DataFrame(rows)
        .sort_values(["youden_index", "balanced_accuracy", "distance_to_0p5", "threshold"], ascending=[False, False, True, True])
        .reset_index(drop=True)
    )


def select_youden_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, pd.DataFrame]:
    grid = threshold_grid(y, p)
    return float(grid.iloc[0]["threshold"]), grid


def bootstrap_intervals(y: np.ndarray, p: np.ndarray, threshold: float, n_boot: int, seed: int) -> dict[str, float | int]:
    keys = [
        "auc",
        "average_precision",
        "nll",
        "brier",
        "sensitivity",
        "specificity",
        "balanced_accuracy",
        "accuracy",
        "ppv",
        "npv",
    ]
    if n_boot <= 0:
        return {f"{key}_ci_low": float("nan") for key in keys} | {f"{key}_ci_high": float("nan") for key in keys} | {"n_boot_valid_min": 0}

    # Canonical value ordering makes a fixed seed independent of CSV row order.
    order = np.lexsort((p, y))
    y = np.asarray(y)[order]
    p = np.asarray(p)[order]
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {key: [] for key in keys}
    for _ in range(int(n_boot)):
        idx = rng.integers(0, len(y), size=len(y))
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        pp = p[idx]
        row = metric_row(yy, pp, threshold)
        for key in keys:
            value = float(row[key])
            if math.isfinite(value):
                values[key].append(value)

    out: dict[str, float | int] = {}
    counts = []
    for key in keys:
        vals = values[key]
        counts.append(len(vals))
        out[f"{key}_ci_low"] = float(np.percentile(vals, 2.5)) if vals else float("nan")
        out[f"{key}_ci_high"] = float(np.percentile(vals, 97.5)) if vals else float("nan")
        out[f"{key}_n_boot_valid"] = int(len(vals))
    out["n_boot_valid_min"] = int(min(counts) if counts else 0)
    return out


def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int) -> tuple[pd.DataFrame, float]:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    rows = []
    ece = 0.0
    for i in range(int(n_bins)):
        left = edges[i]
        right = edges[i + 1]
        mask = (p >= left) & (p <= right if i == n_bins - 1 else p < right)
        n = int(mask.sum())
        if n == 0:
            rows.append(
                {
                    "bin": i + 1,
                    "prob_min": float(left),
                    "prob_max": float(right),
                    "n": 0,
                    "mean_predicted": float("nan"),
                    "observed_event_rate": float("nan"),
                    "absolute_calibration_error": float("nan"),
                }
            )
            continue
        mean_pred = float(p[mask].mean())
        observed = float(y[mask].mean())
        abs_error = abs(mean_pred - observed)
        ece += (n / len(y)) * abs_error
        rows.append(
            {
                "bin": i + 1,
                "prob_min": float(left),
                "prob_max": float(right),
                "n": n,
                "mean_predicted": mean_pred,
                "observed_event_rate": observed,
                "absolute_calibration_error": float(abs_error),
            }
        )
    return pd.DataFrame(rows), float(ece)


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    x = np.log(p / (1.0 - p))
    x = (x - float(x.mean())) / (float(x.std()) if float(x.std()) > 0 else 1.0)
    x_design = np.column_stack([np.ones_like(x), x])
    beta = np.array([0.0, 1.0], dtype=np.float64)
    for _ in range(100):
        eta = np.clip(x_design @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        grad = x_design.T @ (y - mu)
        w = np.clip(mu * (1.0 - mu), 1e-8, None)
        hess = (x_design.T * w) @ x_design
        try:
            step = np.linalg.solve(hess + np.eye(2) * 1e-8, grad)
        except np.linalg.LinAlgError:
            return float("nan"), float("nan")
        beta += step
        if float(np.max(np.abs(step))) < 1e-8:
            break

    # Refit on original logit scale for interpretable slope/intercept.
    x_design_raw = np.column_stack([np.ones_like(x), np.log(p / (1.0 - p))])
    beta = np.array([0.0, 1.0], dtype=np.float64)
    for _ in range(100):
        eta = np.clip(x_design_raw @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        grad = x_design_raw.T @ (y - mu)
        w = np.clip(mu * (1.0 - mu), 1e-8, None)
        hess = (x_design_raw.T * w) @ x_design_raw
        try:
            step = np.linalg.solve(hess + np.eye(2) * 1e-8, grad)
        except np.linalg.LinAlgError:
            return float("nan"), float("nan")
        beta += step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return float(beta[0]), float(beta[1])


def first_existing_column(df: pd.DataFrame, candidates: tuple[str, ...], path: Path) -> str:
    present = [column for column in candidates if column in df.columns]
    if not present:
        raise SystemExit(f"{path} missing all candidate columns: {list(candidates)}. Columns={list(df.columns)}")
    return present[0]


def load_prediction(path: Path, prob_candidates: tuple[str, ...], target_candidates: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, str, str, pd.DataFrame]:
    if not path.is_file():
        raise SystemExit(f"Missing prediction file: {path}")
    df = pd.read_csv(path, dtype={"patient_id": str}).fillna("")
    prob_col = first_existing_column(df, prob_candidates, path)
    target_col = first_existing_column(df, target_candidates, path)
    y = pd.to_numeric(df[target_col], errors="coerce")
    p = pd.to_numeric(df[prob_col], errors="coerce")
    keep = y.notna() & p.notna()
    if int(keep.sum()) == 0:
        raise SystemExit(f"No usable rows in {path} for target={target_col}, probability={prob_col}")
    return (
        y.loc[keep].to_numpy(dtype=np.int64),
        p.loc[keep].to_numpy(dtype=np.float64),
        target_col,
        prob_col,
        df.loc[keep].copy(),
    )


def report_dir(cohort_root: Path, explicit: str, default_relative: str) -> Path:
    return Path(explicit).expanduser().resolve() if explicit else cohort_root / default_relative


def default_specs(cohort_root: Path, args: argparse.Namespace) -> list[ModelSpec]:
    report = cohort_root / "reports"
    seed_pool = report / "seed0625_consistent_model_pool_20260703"
    return [
        ModelSpec(
            group="Stage I invasiveness",
            model="Cross-sectional Stage I",
            endpoint="stage1_invasive",
            directory=report_dir(
                cohort_root,
                args.stage1_cross_dir,
                "reports/seed0625_consistent_model_pool_20260703/stage1_combo_oof_selection",
            ),
            internal_file="internal_oof_predictions.csv",
            external_file="external_predictions.csv",
            probability_candidates=("prob_selected_ensemble", "prob_invasive"),
            target_candidates=("target", "stage1_target"),
        ),
        ModelSpec(
            group="Stage I invasiveness",
            model="Longitudinal Stage I",
            endpoint="stage1_invasive",
            directory=report_dir(
                cohort_root,
                args.stage1_longitudinal_dir,
                "reports/stage1_tevit_ensemble_seed0625_residual_lr3em5_trainseed20260625_epoch0fallback_20260704",
            ),
            internal_file="internal_oof_predictions.csv",
            external_file="external_predictions.csv",
            probability_candidates=("prob_invasive", "prob_selected_ensemble"),
            target_candidates=("target", "stage1_target"),
        ),
        ModelSpec(
            group="End-to-end high-risk",
            model="Cross-sectional cascade",
            endpoint="end_to_end_high_risk",
            directory=report_dir(
                cohort_root,
                args.crosssectional_cascade_dir,
                "reports/seed0625_consistent_model_pool_20260703/stage2_combo_locked_stage1_oof_selection",
            ),
            internal_file="cascade_internal_oof_predictions.csv",
            external_file="cascade_external_predictions.csv",
            probability_candidates=("prob_high_risk_end_to_end", "prob_selected_ensemble"),
            target_candidates=("high_risk_target", "target"),
        ),
        ModelSpec(
            group="End-to-end high-risk",
            model="Hybrid: longitudinal Stage I + cross-sectional Stage II",
            endpoint="end_to_end_high_risk",
            directory=report_dir(
                cohort_root,
                args.hybrid_cascade_dir,
                "reports/stage2_combo_locked_longstage1_crosssectional_stage2_oof_selection_20260705",
            ),
            internal_file="cascade_internal_oof_predictions.csv",
            external_file="cascade_external_predictions.csv",
            probability_candidates=("prob_high_risk_end_to_end", "prob_selected_ensemble"),
            target_candidates=("high_risk_target", "target"),
            primary=True,
        ),
        ModelSpec(
            group="End-to-end high-risk",
            model="Full longitudinal cascade",
            endpoint="end_to_end_high_risk",
            directory=report_dir(
                cohort_root,
                args.full_longitudinal_cascade_dir,
                "reports/stage2_tevit_locked_longstage1_ensemble_seed0625_residual_lr1em4_20260705",
            ),
            internal_file="cascade_internal_oof_predictions.csv",
            external_file="cascade_external_predictions.csv",
            probability_candidates=("prob_high_risk_end_to_end", "prob_selected_ensemble"),
            target_candidates=("high_risk_target", "target"),
        ),
    ]


def evaluate_spec(spec: ModelSpec, out_dir: Path, n_boot: int, seed: int, n_bins: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[pd.DataFrame]]:
    internal_path = spec.directory / spec.internal_file
    external_path = spec.directory / spec.external_file
    internal_y, internal_p, internal_target, internal_prob, _ = load_prediction(internal_path, spec.probability_candidates, spec.target_candidates)
    external_y, external_p, external_target, external_prob, _ = load_prediction(external_path, spec.probability_candidates, spec.target_candidates)

    threshold, grid = select_youden_threshold(internal_y, internal_p)
    grid.insert(0, "model", spec.model)
    grid.insert(0, "comparison_group", spec.group)
    grid.to_csv(out_dir / f"{spec.endpoint}_{safe_name(spec.model)}_internal_oof_youden_threshold_grid.csv", index=False)

    metrics_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    calibration_bin_tables: list[pd.DataFrame] = []
    for cohort, y, p, target_col, prob_col in [
        ("internal_oof", internal_y, internal_p, internal_target, internal_prob),
        ("external_validation", external_y, external_p, external_target, external_prob),
    ]:
        row: dict[str, Any] = {
            "comparison_group": spec.group,
            "model": spec.model,
            "endpoint": spec.endpoint,
            "cohort": cohort,
            "is_primary_model": bool(spec.primary),
            "threshold_selection": "maximum_youden_index",
            "threshold_source": "internal_oof",
            "target_column": target_col,
            "probability_column": prob_col,
            "prediction_file": (
                f"{spec.directory.name}/{spec.internal_file}"
                if cohort == "internal_oof"
                else f"{spec.directory.name}/{spec.external_file}"
            ),
            **metric_row(y, p, threshold),
        }
        row.update(bootstrap_intervals(y, p, threshold, n_boot=n_boot, seed=seed))
        metrics_rows.append(row)

        bins, ece = calibration_bins(y, p, n_bins)
        intercept, slope = calibration_slope_intercept(y, p)
        calibration_rows.append(
            {
                "comparison_group": spec.group,
                "model": spec.model,
                "endpoint": spec.endpoint,
                "cohort": cohort,
                "n_bins": int(n_bins),
                "ece_equal_width": ece,
                "calibration_intercept": intercept,
                "calibration_slope": slope,
                "brier": float(np.mean((p - y) ** 2)),
                "nll": nll(y, p),
            }
        )
        bins.insert(0, "cohort", cohort)
        bins.insert(0, "endpoint", spec.endpoint)
        bins.insert(0, "model", spec.model)
        bins.insert(0, "comparison_group", spec.group)
        calibration_bin_tables.append(bins)

    return metrics_rows, calibration_rows, calibration_bin_tables


def safe_name(value: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in value).strip("_")


def main() -> int:
    args = parse_args()
    cohort_root = Path(args.cohort_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    calibration_bins_all: list[pd.DataFrame] = []
    specs = default_specs(cohort_root, args)
    if args.include_model:
        requested = set(args.include_model)
        available = {spec.model for spec in specs}
        unknown = sorted(requested - available)
        if unknown:
            raise SystemExit(f"Unknown --include-model value(s): {unknown}. Available={sorted(available)}")
        specs = [spec for spec in specs if spec.model in requested]
    if not specs:
        raise SystemExit("No models selected for evaluation.")
    for spec in specs:
        rows, cal_rows, bins = evaluate_spec(
            spec,
            out_dir,
            n_boot=int(args.bootstrap),
            seed=int(args.seed),
            n_bins=int(args.calibration_bins),
        )
        metric_rows.extend(rows)
        calibration_rows.extend(cal_rows)
        calibration_bins_all.extend(bins)

    metrics = pd.DataFrame(metric_rows)
    calibration = pd.DataFrame(calibration_rows)
    calibration_bins_df = pd.concat(calibration_bins_all, ignore_index=True)

    metrics.to_csv(out_dir / "locked_threshold_metrics.csv", index=False)
    calibration.to_csv(out_dir / "calibration_summary.csv", index=False)
    calibration_bins_df.to_csv(out_dir / "calibration_bins.csv", index=False)

    external_summary = metrics.loc[metrics["cohort"] == "external_validation"].copy()
    external_summary = external_summary.merge(
        calibration.loc[calibration["cohort"] == "external_validation"][
            ["comparison_group", "model", "endpoint", "ece_equal_width", "calibration_intercept", "calibration_slope"]
        ],
        on=["comparison_group", "model", "endpoint"],
        how="left",
    )
    external_summary.to_csv(out_dir / "locked_threshold_external_calibration_summary.csv", index=False)

    concise_cols = [
        "comparison_group",
        "model",
        "cohort",
        "n",
        "n_positive",
        "n_negative",
        "auc",
        "auc_ci_low",
        "auc_ci_high",
        "average_precision",
        "threshold",
        "balanced_accuracy",
        "balanced_accuracy_ci_low",
        "balanced_accuracy_ci_high",
        "sensitivity",
        "specificity",
        "ppv",
        "npv",
        "nll",
        "brier",
    ]
    metrics[[col for col in concise_cols if col in metrics.columns]].to_csv(out_dir / "model_comparison_locked_threshold_summary.csv", index=False)

    thresholds = {
        row["model"]: {
            "comparison_group": row["comparison_group"],
            "endpoint": row["endpoint"],
            "threshold": float(row["threshold"]),
            "selection": "maximum_youden_index",
            "source": "internal_oof",
            "external_used_for_threshold_selection": False,
        }
        for row in metrics.loc[metrics["cohort"] == "internal_oof"].to_dict(orient="records")
    }
    run_summary = {
        "thresholds": thresholds,
        "bootstrap": int(args.bootstrap),
        "seed": int(args.seed),
        "bootstrap_seed_policy": "the supplied model-development seed is restarted without offsets for every endpoint, model, and cohort",
        "calibration_bins": int(args.calibration_bins),
        "ci_method": "patient-level nonparametric percentile bootstrap with model threshold locked from internal OOF",
        "canonical_order": "target then prediction value; independent of patient-ID pseudonymization and CSV row order",
    }
    (out_dir / "locked_thresholds.json").write_text(json.dumps(run_summary, indent=2, sort_keys=True) + "\n")

    print("=== Locked-threshold summary ===")
    print(metrics[[col for col in concise_cols if col in metrics.columns]].to_string(index=False))
    print("\n=== External calibration summary ===")
    cal_cols = [
        "comparison_group",
        "model",
        "endpoint",
        "ece_equal_width",
        "calibration_intercept",
        "calibration_slope",
        "brier",
        "nll",
    ]
    print(calibration.loc[calibration["cohort"] == "external_validation", cal_cols].to_string(index=False))
    print(f"\nWrote: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
