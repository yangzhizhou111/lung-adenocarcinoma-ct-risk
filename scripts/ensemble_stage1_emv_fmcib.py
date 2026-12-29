#!/usr/bin/env python3
"""Combine Stage-I EMV-3D-CNN and frozen FMCIB predictions.

All selection is internal only.  For methods with trained/selected weights, the
reported internal OOF performance is nested by fold: each held-out fold is
predicted with weights/stacker parameters selected from the other four folds.
External validation is evaluated after fitting the selected fusion rule on all
internal OOF predictions.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_EMV_REPORT = "reports/stage1_emv3dcnn_task2_benchmark"
DEFAULT_FMCIB_RUN = "stage1_notime_recent180_fmcib_frozen_selected_lr5em4"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-root", required=True)
    ap.add_argument("--emv-report-dir", default="")
    ap.add_argument("--fmcib-run", default=DEFAULT_FMCIB_RUN)
    ap.add_argument(
        "--allow-emv-subset",
        type=int,
        choices=[0, 1],
        default=0,
        help="Allow selected EMV manifest to contain a non-empty subset of inception/resnet/vgg for ablation runs.",
    )
    ap.add_argument(
        "--no-fmcib",
        type=int,
        choices=[0, 1],
        default=0,
        help="Use only the selected EMV backbones and omit the FMCIB component.",
    )
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--probability-column", default="prob_invasive")
    ap.add_argument("--target-column", default="auto")
    ap.add_argument("--weight-step", type=float, default=0.05)
    ap.add_argument("--l2-values", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0])
    ap.add_argument(
        "--include-reference-simplex-weights",
        type=int,
        choices=[0, 1],
        default=1,
        help=(
            "Append exact EMV-mean and all-model-mean weight vectors to the individual-component simplex grid. "
            "Set to 0 for a pure grid search over step-sized individual component weights only."
        ),
    )
    ap.add_argument(
        "--selection-scope",
        choices=["all", "individual_weighted", "simplex_only"],
        default="all",
        help=(
            "Eligible methods for final internal selection. Use simplex_only to select only a convex "
            "weight grid over individual components."
        ),
    )
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20260625)
    return ap.parse_args()


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-x))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    pos = y == 1
    neg = y == 0
    if not pos.any() or not neg.any():
        return float("nan")
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=np.float64)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and p[order[j + 1]] == p[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2.0) / (pos.sum() * neg.sum()))


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    if not (y == 1).any():
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    ranked_y = y[order]
    ranked_p = p[order]
    true_positives = np.cumsum(ranked_y == 1)
    false_positives = np.cumsum(ranked_y == 0)
    threshold_ends = np.r_[np.flatnonzero(np.diff(ranked_p)), len(ranked_p) - 1]
    precision = true_positives[threshold_ends] / (
        true_positives[threshold_ends] + false_positives[threshold_ends]
    )
    recall = true_positives[threshold_ends] / true_positives[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float | int]:
    y = np.asarray(y, dtype=np.int64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    pred = (p >= 0.5).astype(np.int64)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "n": int(len(y)),
        "n_positive": int((y == 1).sum()),
        "n_negative": int((y == 0).sum()),
        "auc": auc(y, p),
        "average_precision": average_precision(y, p),
        "balanced_accuracy": float(np.nanmean([sensitivity, specificity])),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "nll": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def bootstrap_metrics(y: np.ndarray, p: np.ndarray, n_boot: int, seed: int) -> dict[str, dict[str, float | int]]:
    if n_boot <= 0:
        return {}
    order = np.lexsort((np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.int64)))
    y = np.asarray(y)[order]
    p = np.asarray(p)[order]
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {key: [] for key in ["auc", "average_precision", "nll", "brier"]}
    for _ in range(int(n_boot)):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        result = metrics(y[idx], p[idx])
        for key in values:
            value = float(result[key])
            if math.isfinite(value):
                values[key].append(value)
    out: dict[str, dict[str, float | int]] = {}
    for key, vals in values.items():
        arr = np.asarray(vals, dtype=np.float64)
        out[key] = {
            "low": float(np.percentile(arr, 2.5)) if len(arr) else float("nan"),
            "high": float(np.percentile(arr, 97.5)) if len(arr) else float("nan"),
            "n_boot_valid": int(len(arr)),
        }
    return out


@dataclass
class LogisticStacker:
    l2: float
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None
    coef: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, max_iter: int = 100, tolerance: float = 1e-9) -> "LogisticStacker":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-8] = 1.0
        z = (x - self.mean) / self.scale
        design = np.column_stack([np.ones(len(z)), z])
        coef = np.zeros(design.shape[1], dtype=np.float64)
        for _ in range(max_iter):
            probability = sigmoid(design @ coef)
            gradient = design.T @ (probability - y) / len(y)
            gradient[1:] += float(self.l2) * coef[1:]
            curvature = probability * (1.0 - probability)
            hessian = (design.T * curvature) @ design / len(y)
            hessian[1:, 1:] += float(self.l2) * np.eye(design.shape[1] - 1)
            hessian += 1e-8 * np.eye(design.shape[1])
            step = np.linalg.solve(hessian, gradient)
            coef -= step
            if float(np.max(np.abs(step))) < tolerance:
                break
        self.coef = coef
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.scale is None or self.coef is None:
            raise RuntimeError("Stacker has not been fitted.")
        z = (np.asarray(x, dtype=np.float64) - self.mean) / self.scale
        return sigmoid(np.column_stack([np.ones(len(z)), z]) @ self.coef)

    def to_dict(self) -> dict[str, Any]:
        if self.mean is None or self.scale is None or self.coef is None:
            raise RuntimeError("Stacker has not been fitted.")
        return {
            "l2": float(self.l2),
            "input": "standardized component logits",
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "intercept": float(self.coef[0]),
            "coefficients": self.coef[1:].tolist(),
        }


def resolve_target_column(df: pd.DataFrame, requested: str) -> str:
    if str(requested) != "auto":
        return str(requested)
    for candidate in ["target", "stage1_target", "stage2_target"]:
        if candidate in df.columns:
            return candidate
    raise SystemExit("Prediction table must contain one target column: target, stage1_target, or stage2_target.")


def read_prediction(path: Path, name: str, fold: int | None, probability_column: str, target_column: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"patient_id": str}).fillna("")
    target_col = resolve_target_column(df, target_column)
    if target_col not in df.columns or probability_column not in df.columns:
        raise SystemExit(f"{path} must contain patient_id, {target_col}, {probability_column}.")
    out = df[["patient_id", target_col, probability_column]].copy()
    out = out.rename(columns={target_col: "target", probability_column: f"prob_{name}"})
    out["target"] = pd.to_numeric(out["target"], errors="raise").astype(int)
    out[f"prob_{name}"] = pd.to_numeric(out[f"prob_{name}"], errors="raise")
    if fold is not None:
        out["fold"] = int(fold)
    if out.duplicated("patient_id").any():
        raise SystemExit(f"{path} has duplicate patient IDs.")
    return out


def merge_component(left: pd.DataFrame | None, right: pd.DataFrame, name: str) -> pd.DataFrame:
    if left is None:
        return right
    merged = left.merge(right, on="patient_id", how="outer", suffixes=("", "_new"), indicator=True, validate="one_to_one")
    if set(merged["_merge"]) != {"both"}:
        raise SystemExit(f"Patient mismatch while adding {name}: {merged['_merge'].value_counts().to_dict()}")
    if (merged["target"] != merged["target_new"]).any():
        raise SystemExit(f"Target mismatch while adding {name}.")
    merged = merged.drop(columns=["target_new", "_merge"])
    if "fold_new" in merged.columns:
        if (merged["fold"] != merged["fold_new"]).any():
            raise SystemExit(f"Fold mismatch while adding {name}.")
        merged = merged.drop(columns="fold_new")
    return merged


def selected_emv_runs(emv_report_dir: Path, allow_subset: bool = False) -> dict[str, Path]:
    selected_path = emv_report_dir / "stage1_emv3dcnn_task2_selected_backbones.csv"
    if not selected_path.is_file():
        raise SystemExit(f"Missing selected EMV backbone table: {selected_path}")
    selected = pd.read_csv(selected_path)
    if {"backbone", "run_dir"} - set(selected.columns):
        raise SystemExit(f"{selected_path} must contain backbone and run_dir columns.")
    out = {}
    for _, row in selected.iterrows():
        name = f"emv_{str(row['backbone']).strip().lower()}"
        out[name] = Path(str(row["run_dir"])).expanduser().resolve()
    expected = {"emv_inception", "emv_resnet", "emv_vgg"}
    found = set(out)
    if allow_subset:
        if not found:
            raise SystemExit(f"No selected EMV runs found in {selected_path}.")
        unknown = found - expected
        if unknown:
            raise SystemExit(f"Unknown EMV backbone names in {selected_path}: {sorted(unknown)}.")
    elif found != expected:
        raise SystemExit(f"Expected selected EMV runs {sorted(expected)}, found {sorted(out)}.")
    return out


def load_aligned(
    cohort_root: Path,
    emv_report_dir: Path,
    fmcib_run: str,
    include_fmcib: bool,
    allow_emv_subset: bool,
    probability_column: str,
    target_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, Any]]:
    component_dirs = selected_emv_runs(emv_report_dir, allow_subset=allow_emv_subset)
    if include_fmcib:
        component_dirs["fmcib"] = cohort_root / "modeling" / fmcib_run
    summary: dict[str, Any] = {"components": {name: str(path) for name, path in component_dirs.items()}}

    oof: pd.DataFrame | None = None
    external: pd.DataFrame | None = None
    for name, run_dir in component_dirs.items():
        frames = []
        for fold in range(5):
            path = run_dir / f"fold_{fold}" / "val_predictions.csv"
            if not path.is_file():
                raise SystemExit(f"Missing OOF predictions for {name}: {path}")
            frames.append(read_prediction(path, name, fold, probability_column, target_column))
        current_oof = pd.concat(frames, ignore_index=True)
        if current_oof.duplicated("patient_id").any():
            raise SystemExit(f"{run_dir} has duplicate OOF patient IDs across folds.")
        oof = merge_component(oof, current_oof, name)

        external_path = run_dir / "external_predictions.csv"
        if not external_path.is_file():
            raise SystemExit(f"Missing external predictions for {name}: {external_path}")
        current_external = read_prediction(external_path, name, None, probability_column, target_column)
        external = merge_component(external, current_external, name)

    assert oof is not None and external is not None
    prob_cols = [f"prob_{name}" for name in component_dirs]
    return (
        oof.sort_values(["fold", "patient_id"]).reset_index(drop=True),
        external.sort_values("patient_id").reset_index(drop=True),
        prob_cols,
        summary,
    )


def simplex_weights(n_components: int, step: float) -> np.ndarray:
    if not 0.0 < step <= 1.0:
        raise SystemExit("--weight-step must be within (0, 1].")
    units = int(round(1.0 / step))
    if abs(units * step - 1.0) > 1e-8:
        raise SystemExit("--weight-step must evenly divide 1.0, e.g. 0.05.")
    rows = []
    for cuts in itertools.combinations(range(units + n_components - 1), n_components - 1):
        prev = -1
        counts = []
        for cut in (*cuts, units + n_components - 1):
            counts.append(cut - prev - 1)
            prev = cut
        rows.append(np.asarray(counts, dtype=np.float64) / units)
    return np.vstack(rows)


def append_weight_candidates(weights: np.ndarray, candidates: list[np.ndarray]) -> np.ndarray:
    """Append exact reference blends that may not lie on the requested grid."""
    rows = [np.asarray(row, dtype=np.float64) for row in weights]
    for candidate in candidates:
        candidate = np.asarray(candidate, dtype=np.float64)
        if candidate.shape != rows[0].shape:
            raise ValueError("Candidate weight has incompatible shape.")
        if not np.isclose(candidate.sum(), 1.0):
            raise ValueError(f"Candidate weight does not sum to 1: {candidate}")
        if np.any(candidate < -1e-12):
            raise ValueError(f"Candidate weight contains negative values: {candidate}")
        if not any(np.allclose(candidate, row, atol=1e-12, rtol=0.0) for row in rows):
            rows.append(candidate)
    return np.vstack(rows)


def two_way_weights(step: float) -> np.ndarray:
    units = int(round(1.0 / step))
    values = np.arange(units + 1, dtype=np.float64) / units
    return np.column_stack([values, 1.0 - values])


def weighted_probability(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64) @ np.asarray(weights, dtype=np.float64)


def select_weight(y: np.ndarray, x: np.ndarray, weights: np.ndarray, names: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    rows = []
    for i, weight in enumerate(weights):
        p = weighted_probability(x, weight)
        row: dict[str, Any] = {"weight_index": i}
        row.update({f"weight_{name}": float(value) for name, value in zip(names, weight)})
        row.update(metrics(y, p))
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(["auc", "nll", "brier"], ascending=[False, True, True]).reset_index(drop=True)
    best = table.iloc[0]
    return np.asarray([float(best[f"weight_{name}"]) for name in names], dtype=np.float64), table


def nested_weight_predictions(
    oof: pd.DataFrame,
    cols: list[str],
    weights: np.ndarray,
    names: list[str],
) -> tuple[np.ndarray, pd.DataFrame]:
    y = oof["target"].to_numpy(dtype=np.int64)
    x = oof[cols].to_numpy(dtype=np.float64)
    fold = oof["fold"].to_numpy(dtype=np.int64)
    pred = np.full(len(oof), np.nan, dtype=np.float64)
    rows = []
    for held_out in sorted(np.unique(fold)):
        train = fold != held_out
        valid = fold == held_out
        selected, _curve = select_weight(y[train], x[train], weights, names)
        pred[valid] = weighted_probability(x[valid], selected)
        row: dict[str, Any] = {"held_out_fold": int(held_out)}
        row.update({f"selected_weight_{name}": float(value) for name, value in zip(names, selected)})
        row.update({f"selection_train_{key}": value for key, value in metrics(y[train], weighted_probability(x[train], selected)).items()})
        row.update({f"held_out_{key}": value for key, value in metrics(y[valid], pred[valid]).items()})
        rows.append(row)
    if not np.isfinite(pred).all():
        raise RuntimeError("Nested weight predictions contain non-finite values.")
    return pred, pd.DataFrame(rows)


def stacker_features(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return logit(df[cols].to_numpy(dtype=np.float64))


def nested_stacker_predictions(oof: pd.DataFrame, cols: list[str], l2: float) -> np.ndarray:
    x = stacker_features(oof, cols)
    y = oof["target"].to_numpy(dtype=np.int64)
    fold = oof["fold"].to_numpy(dtype=np.int64)
    pred = np.full(len(oof), np.nan, dtype=np.float64)
    for held_out in sorted(np.unique(fold)):
        train = fold != held_out
        valid = fold == held_out
        pred[valid] = LogisticStacker(float(l2)).fit(x[train], y[train]).predict(x[valid])
    if not np.isfinite(pred).all():
        raise RuntimeError("Nested stacker predictions contain non-finite values.")
    return pred


def method_row(method: str, kind: str, y: np.ndarray, p: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {"method": method, "kind": kind}
    if extra:
        row.update(extra)
    row.update(metrics(y, p))
    return row


def main() -> int:
    args = parse_args()
    cohort_root = Path(args.cohort_root).expanduser().resolve()
    emv_report_dir = Path(args.emv_report_dir).expanduser().resolve() if args.emv_report_dir else cohort_root / DEFAULT_EMV_REPORT
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else cohort_root / "reports" / "stage1_emv_fmcib_ensemble"
    out_dir.mkdir(parents=True, exist_ok=True)

    oof, external, prob_cols, summary = load_aligned(
        cohort_root,
        emv_report_dir,
        str(args.fmcib_run),
        not bool(int(args.no_fmcib)),
        bool(int(args.allow_emv_subset)),
        str(args.probability_column),
        str(args.target_column),
    )
    y_oof = oof["target"].to_numpy(dtype=np.int64)
    y_external = external["target"].to_numpy(dtype=np.int64)
    emv_cols = [col for col in prob_cols if col.startswith("prob_emv_")]
    fmcib_col = "prob_fmcib"
    has_fmcib = fmcib_col in prob_cols
    component_names = [col.replace("prob_", "") for col in prob_cols]

    oof["prob_emv_mean"] = oof[emv_cols].mean(axis=1)
    external["prob_emv_mean"] = external[emv_cols].mean(axis=1)
    oof["prob_all_mean"] = oof[prob_cols].mean(axis=1)
    external["prob_all_mean"] = external[prob_cols].mean(axis=1)

    if has_fmcib:
        two_cols = ["prob_emv_mean", fmcib_col]
        two_names = ["emv_mean", "fmcib"]
        two_grid = two_way_weights(float(args.weight_step))
        oof["prob_two_way_weighted"], two_nested_audit = nested_weight_predictions(oof, two_cols, two_grid, two_names)
        final_two_weight, two_weight_curve = select_weight(
            y_oof,
            oof[two_cols].to_numpy(dtype=np.float64),
            two_grid,
            two_names,
        )
        external["prob_two_way_weighted"] = weighted_probability(external[two_cols].to_numpy(dtype=np.float64), final_two_weight)
    else:
        two_names = []
        final_two_weight = np.asarray([], dtype=np.float64)
        two_nested_audit = pd.DataFrame()
        two_weight_curve = pd.DataFrame()

    emv_mean_weight = np.asarray([1.0 / len(emv_cols) if col in emv_cols else 0.0 for col in prob_cols], dtype=np.float64)
    all_mean_weight = np.full(len(prob_cols), 1.0 / len(prob_cols), dtype=np.float64)
    simplex_grid = simplex_weights(len(prob_cols), float(args.weight_step))
    if int(args.include_reference_simplex_weights):
        simplex_grid = append_weight_candidates(simplex_grid, [emv_mean_weight, all_mean_weight])
    oof["prob_simplex_weighted"], simplex_nested_audit = nested_weight_predictions(oof, prob_cols, simplex_grid, component_names)
    final_simplex_weight, simplex_weight_curve = select_weight(
        y_oof,
        oof[prob_cols].to_numpy(dtype=np.float64),
        simplex_grid,
        component_names,
    )
    external["prob_simplex_weighted"] = weighted_probability(external[prob_cols].to_numpy(dtype=np.float64), final_simplex_weight)

    stacker_cols: dict[float, str] = {}
    for l2 in sorted(set(float(v) for v in args.l2_values)):
        col = f"prob_stacker_l2_{str(l2).replace('.', 'p')}"
        oof[col] = nested_stacker_predictions(oof, prob_cols, l2)
        stacker_cols[l2] = col

    rows = []
    for col in prob_cols:
        rows.append(method_row(col.replace("prob_", ""), "component", y_oof, oof[col].to_numpy(dtype=np.float64)))
    rows.append(method_row("emv_mean", "reference", y_oof, oof["prob_emv_mean"].to_numpy(dtype=np.float64)))
    rows.append(method_row("all_mean", "reference", y_oof, oof["prob_all_mean"].to_numpy(dtype=np.float64)))
    if has_fmcib:
        rows.append(
            method_row(
                "two_way_weighted",
                "nested_weight_grid",
                y_oof,
                oof["prob_two_way_weighted"].to_numpy(dtype=np.float64),
                {f"final_weight_{name}": float(value) for name, value in zip(two_names, final_two_weight)},
            )
        )
    rows.append(
        method_row(
            "simplex_weighted",
            "nested_weight_grid",
            y_oof,
            oof["prob_simplex_weighted"].to_numpy(dtype=np.float64),
            {f"final_weight_{name}": float(value) for name, value in zip(component_names, final_simplex_weight)},
        )
    )
    for l2, col in stacker_cols.items():
        rows.append(method_row(f"stacker_l2_{l2:g}", "nested_logistic_stacker", y_oof, oof[col].to_numpy(dtype=np.float64), {"l2": l2}))
    internal = pd.DataFrame(rows).sort_values(["auc", "nll", "brier"], ascending=[False, True, True]).reset_index(drop=True)
    internal.insert(0, "rank", np.arange(1, len(internal) + 1))

    if str(args.selection_scope) == "simplex_only":
        selectable = internal.loc[internal["method"] == "simplex_weighted"].copy()
    elif str(args.selection_scope) == "individual_weighted":
        selectable = internal.loc[internal["method"].eq("simplex_weighted") | internal["kind"].eq("nested_logistic_stacker")].copy()
    else:
        selectable = internal.loc[internal["kind"].isin(["reference", "nested_weight_grid", "nested_logistic_stacker"])].copy()
    if selectable.empty:
        raise RuntimeError(f"No selectable methods for selection_scope={args.selection_scope!r}.")
    selected = selectable.sort_values(["auc", "nll", "brier"], ascending=[False, True, True]).iloc[0]
    selected_method = str(selected["method"])
    selected_l2 = float(selected["l2"]) if "l2" in selected and pd.notna(selected["l2"]) else None

    final_stacker_config: dict[str, Any] | None = None
    if selected_method == "emv_mean":
        selected_col = "prob_emv_mean"
        external_selected_col = "prob_emv_mean"
    elif selected_method == "all_mean":
        selected_col = "prob_all_mean"
        external_selected_col = "prob_all_mean"
    elif selected_method == "two_way_weighted":
        if not has_fmcib:
            raise RuntimeError("two_way_weighted cannot be selected without an FMCIB component.")
        selected_col = "prob_two_way_weighted"
        external_selected_col = "prob_two_way_weighted"
    elif selected_method == "simplex_weighted":
        selected_col = "prob_simplex_weighted"
        external_selected_col = "prob_simplex_weighted"
    elif selected_l2 is not None:
        selected_col = stacker_cols[selected_l2]
        external_selected_col = "prob_selected_stacker"
        final_stacker = LogisticStacker(selected_l2).fit(stacker_features(oof, prob_cols), y_oof)
        final_stacker_config = final_stacker.to_dict()
        external[external_selected_col] = final_stacker.predict(stacker_features(external, prob_cols))
    else:
        raise RuntimeError(f"Unhandled selected method: {selected_method}")

    oof["prob_selected_ensemble"] = oof[selected_col]
    external["prob_selected_ensemble"] = external[external_selected_col]

    external_rows = []
    for col in prob_cols:
        external_rows.append(method_row(col.replace("prob_", ""), "component", y_external, external[col].to_numpy(dtype=np.float64)))
    for method, kind, col in [
        ("emv_mean", "reference", "prob_emv_mean"),
        ("all_mean", "reference", "prob_all_mean"),
        ("two_way_weighted", "selected_weight_grid", "prob_two_way_weighted"),
        ("simplex_weighted", "selected_weight_grid", "prob_simplex_weighted"),
        (f"stacker_l2_{selected_l2:g}" if selected_l2 is not None else "stacker_not_selected", "trained_logistic_stacker", "prob_selected_stacker"),
    ]:
        if col in external.columns:
            external_rows.append(method_row(method, kind, y_external, external[col].to_numpy(dtype=np.float64)))
    external_table = pd.DataFrame(external_rows).sort_values(["auc", "nll", "brier"], ascending=[False, True, True]).reset_index(drop=True)

    oof.to_csv(out_dir / "internal_oof_predictions.csv", index=False)
    external.to_csv(out_dir / "external_predictions.csv", index=False)
    internal.to_csv(out_dir / "internal_method_comparison.csv", index=False)
    external_table.to_csv(out_dir / "external_method_comparison.csv", index=False)
    if has_fmcib:
        two_nested_audit.to_csv(out_dir / "two_way_nested_fold_audit.csv", index=False)
    simplex_nested_audit.to_csv(out_dir / "simplex_nested_fold_audit.csv", index=False)
    if has_fmcib:
        two_weight_curve.to_csv(out_dir / "two_way_full_oof_weight_curve.csv", index=False)
    simplex_weight_curve.to_csv(out_dir / "simplex_full_oof_weight_curve.csv", index=False)

    summary.update(
        {
            "selection_data": "internal OOF predictions only",
            "external_used_for_selection": False,
            "component_probability_columns": prob_cols,
            "input_probability_column": str(args.probability_column),
            "input_target_column": str(args.target_column),
            "emv_columns": emv_cols,
            "fmcib_run": str(args.fmcib_run) if has_fmcib else None,
            "include_fmcib": has_fmcib,
            "weight_step": float(args.weight_step),
            "include_reference_simplex_weights": bool(args.include_reference_simplex_weights),
            "selection_scope": str(args.selection_scope),
            "selection_rule": (
                f"final method selected by nested internal OOF AUC within selection_scope={args.selection_scope}; "
                "evaluated methods include EMV mean, all-model mean, "
                + ("EMV-mean/FMCIB weight grid, " if has_fmcib else "")
                + f"{len(prob_cols)}-component simplex weight grid "
                + ("plus exact EMV/all-model reference blends, " if int(args.include_reference_simplex_weights) else "")
                + "and logistic stackers; "
                "ties use lower NLL then lower Brier"
            ),
            "selected_method": selected_method,
            "selected_l2": selected_l2,
            "final_two_way_weights": {name: float(value) for name, value in zip(two_names, final_two_weight)},
            "final_simplex_weights": {name: float(value) for name, value in zip(component_names, final_simplex_weight)},
            "final_stacker": final_stacker_config,
            "internal_selected_metrics": metrics(y_oof, oof["prob_selected_ensemble"].to_numpy(dtype=np.float64)),
            "external_selected_metrics": metrics(y_external, external["prob_selected_ensemble"].to_numpy(dtype=np.float64)),
            "external_selected_bootstrap_ci": bootstrap_metrics(
                y_external,
                external["prob_selected_ensemble"].to_numpy(dtype=np.float64),
                int(args.bootstrap),
                int(args.seed),
            ),
            "internal_component_probability_correlation": (
                oof[prob_cols].corr().rename_axis(index="component", columns="component").reset_index().to_dict(orient="records")
            ),
        }
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print("=== Internal nested OOF method comparison ===")
    print(internal.to_string(index=False))
    print("\n=== External reporting only; not used for selection ===")
    print(external_table.to_string(index=False))
    print("\n=== Selected fusion ===")
    print(json.dumps({k: summary[k] for k in [
        "selected_method",
        "selected_l2",
        "final_two_way_weights",
        "final_simplex_weights",
        "internal_selected_metrics",
        "external_selected_metrics",
        "external_selected_bootstrap_ci",
    ]}, indent=2, sort_keys=True))
    print(f"\nWrote: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
