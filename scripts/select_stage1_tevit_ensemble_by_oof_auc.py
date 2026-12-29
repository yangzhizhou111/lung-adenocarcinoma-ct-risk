#!/usr/bin/env python3
"""Select a residual longitudinal ensemble by internal pooled OOF AUC.

The input is the output of train_stage1_tevit_from_allscan_features.py. The
selector keeps the internally selected method in each component-by-geometry
cell, then chooses one geometry per component and simplex weights exactly like
the cross-sectional selector. External validation is reporting-only.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ensemble_stage1_emv_fmcib import bootstrap_metrics, metrics


COMPONENT_ORDER = ["emv_inception", "emv_resnet", "emv_vgg", "fmcib"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tevit-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--endpoint", choices=["stage1", "direct_high_risk"], default="stage1")
    ap.add_argument("--weight-step", type=float, default=0.02)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20260625)
    ap.add_argument("--probability-column", default="")
    ap.add_argument("--target-column", default="target")
    return ap.parse_args()


def simplex_weights(n_components: int, step: float) -> np.ndarray:
    if not 0.0 < step <= 1.0:
        raise SystemExit("--weight-step must be in (0, 1].")
    units = int(round(1.0 / step))
    if abs(units * step - 1.0) > 1e-8:
        raise SystemExit("--weight-step must evenly divide 1.0.")
    rows: list[np.ndarray] = []
    for cuts in itertools.combinations(range(units + n_components - 1), n_components - 1):
        prev = -1
        counts: list[int] = []
        for cut in (*cuts, units + n_components - 1):
            counts.append(cut - prev - 1)
            prev = cut
        rows.append(np.asarray(counts, dtype=np.float32) / float(units))
    return np.vstack(rows).astype(np.float32, copy=False)


def read_prediction_file(path: Path, prob_col: str, target_col: str, internal: bool) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(f"Missing prediction file: {path}")
    df = pd.read_csv(path, dtype={"patient_id": str}).fillna("")
    missing = [column for column in [prob_col, target_col, "patient_id"] if column not in df.columns]
    if missing:
        raise SystemExit(f"{path} missing columns: {missing}")
    keep = ["patient_id", target_col, prob_col] + (["fold"] if internal and "fold" in df.columns else [])
    return df[keep].copy()


def make_base_frame(first: pd.DataFrame, target_col: str, internal: bool) -> pd.DataFrame:
    keys = ["patient_id"] + (["fold"] if internal and "fold" in first.columns else [])
    base = first[keys + [target_col]].copy()
    base[target_col] = pd.to_numeric(base[target_col], errors="raise").astype(int)
    if base.duplicated(keys).any():
        raise SystemExit(f"Duplicate prediction keys in base frame: {keys}")
    return base.sort_values(keys).reset_index(drop=True)


def align_prob(base: pd.DataFrame, pred: pd.DataFrame, prob_col: str, target_col: str, internal: bool) -> np.ndarray:
    keys = ["patient_id"] + (["fold"] if internal and "fold" in base.columns and "fold" in pred.columns else [])
    pred = pred.copy()
    pred[target_col] = pd.to_numeric(pred[target_col], errors="raise").astype(int)
    merged = base.merge(pred[keys + [target_col, prob_col]], on=keys, how="outer", suffixes=("", "_candidate"), indicator=True)
    if set(merged["_merge"]) != {"both"}:
        raise SystemExit(f"Prediction key mismatch for {keys}: {merged['_merge'].value_counts().to_dict()}")
    if not (merged[target_col].astype(int).to_numpy() == merged[f"{target_col}_candidate"].astype(int).to_numpy()).all():
        raise SystemExit("Target mismatch across TeViT component predictions.")
    return merged[prob_col].astype(float).to_numpy(dtype=np.float32)


def auc_one(y: np.ndarray, p: np.ndarray) -> float:
    return float(metrics(y.astype(int), p.astype(float))["auc"])


def evaluate_weighted(y: np.ndarray, probs: list[np.ndarray], weights: np.ndarray) -> tuple[float, int, np.ndarray]:
    x = np.stack(probs, axis=0).astype(np.float32, copy=False)
    best_auc = -1.0
    best_index = -1
    best_score = None
    for idx, weight in enumerate(weights):
        score = (weight @ x).astype(np.float64)
        auc = auc_one(y, score)
        if auc > best_auc:
            best_auc = auc
            best_index = idx
            best_score = score
    if best_score is None:
        raise RuntimeError("No weighted score evaluated.")
    return best_auc, best_index, best_score


def probability_column_for_endpoint(endpoint: str, explicit: str) -> str:
    if str(explicit).strip():
        return str(explicit).strip()
    return "prob_high_risk_end_to_end" if endpoint == "direct_high_risk" else "prob_invasive"


def selected_methods(tevit_dir: Path, endpoint: str) -> pd.DataFrame:
    selected_path = tevit_dir / f"tevit_{endpoint}_selected_method_per_geometry.csv"
    if not selected_path.is_file():
        raise SystemExit(f"Missing TeViT selected-method table: {selected_path}")
    df = pd.read_csv(selected_path).fillna("")
    required = {"method_id", "component", "geometry_key", "method_dir"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"{selected_path} missing columns: {sorted(missing)}")
    counts = df.groupby("component").size().to_dict()
    bad = {component: int(counts.get(component, 0)) for component in COMPONENT_ORDER if int(counts.get(component, 0)) != 2}
    if bad:
        raise SystemExit(
            "Expected exactly two TeViT geometry candidates per component. "
            f"Found: {bad}. Run extraction/training with --candidate-mode best_lr_per_geometry."
        )
    df["component"] = pd.Categorical(df["component"], categories=COMPONENT_ORDER, ordered=True)
    return df.sort_values(["component", "geometry_key", "method_id"]).reset_index(drop=True)


def load_all_predictions(
    candidates: pd.DataFrame,
    prob_col: str,
    target_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    first = Path(str(candidates.iloc[0]["method_dir"]))
    base_int = make_base_frame(read_prediction_file(first / "internal_oof_predictions.csv", prob_col, target_col, True), target_col, True)
    base_ext = make_base_frame(read_prediction_file(first / "external_predictions.csv", prob_col, target_col, False), target_col, False)
    int_probs: dict[str, np.ndarray] = {}
    ext_probs: dict[str, np.ndarray] = {}
    for row in candidates.itertuples(index=False):
        method_dir = Path(str(row.method_dir))
        method_id = str(row.method_id)
        int_pred = read_prediction_file(method_dir / "internal_oof_predictions.csv", prob_col, target_col, True)
        ext_pred = read_prediction_file(method_dir / "external_predictions.csv", prob_col, target_col, False)
        int_probs[method_id] = align_prob(base_int, int_pred, prob_col, target_col, True)
        ext_probs[method_id] = align_prob(base_ext, ext_pred, prob_col, target_col, False)
    return base_int, base_ext, int_probs, ext_probs


def add_metrics_row(name: str, y: np.ndarray, p: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {"method": name}
    if extra:
        row.update(extra)
    row.update(metrics(y.astype(int), p.astype(float)))
    return row


def main() -> int:
    args = parse_args()
    tevit_dir = Path(args.tevit_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    endpoint = str(args.endpoint)
    probability_column = probability_column_for_endpoint(endpoint, str(args.probability_column))

    candidates = selected_methods(tevit_dir, endpoint)
    candidates.to_csv(out_dir / "selected_longitudinal_methods_per_geometry.csv", index=False)
    base_int, base_ext, int_probs, ext_probs = load_all_predictions(candidates, probability_column, str(args.target_column))
    y_int = base_int[str(args.target_column)].to_numpy(dtype=np.int64)
    y_ext = base_ext[str(args.target_column)].to_numpy(dtype=np.int64)
    weights = simplex_weights(len(COMPONENT_ORDER), float(args.weight_step))

    best: dict[str, Any] | None = None
    combo_rows: list[dict[str, Any]] = []
    grouped = {component: candidates.loc[candidates["component"].astype(str) == component].copy() for component in COMPONENT_ORDER}
    for combo in itertools.product(*(grouped[component]["method_id"].astype(str).tolist() for component in COMPONENT_ORDER)):
        auc, weight_index, score = evaluate_weighted(y_int, [int_probs[method_id] for method_id in combo], weights)
        weight = weights[weight_index]
        nll = float(metrics(y_int, score)["nll"])
        row = {
            "combo": "|".join(combo),
            "internal_auc": auc,
            "internal_nll": nll,
            "weight_index": int(weight_index),
            **{f"{component}_method_id": method_id for component, method_id in zip(COMPONENT_ORDER, combo)},
            **{f"{component}_weight": float(value) for component, value in zip(COMPONENT_ORDER, weight)},
        }
        combo_rows.append(row)
        if best is None or (row["internal_auc"], -row["internal_nll"]) > (best["internal_auc"], -best["internal_nll"]):
            best = row

    if best is None:
        raise RuntimeError("No residual longitudinal ensemble combination was evaluated.")
    search_table = pd.DataFrame(combo_rows).sort_values(
        ["internal_auc", "internal_nll", "combo"],
        ascending=[False, True, True],
    )
    search_table.to_csv(out_dir / "longitudinal_combination_search.csv", index=False)
    if endpoint == "stage1":
        search_table.to_csv(out_dir / "tevit_stage1_combination_search.csv", index=False)
    else:
        search_table.to_csv(out_dir / "direct_longitudinal_combination_search.csv", index=False)

    selected_methods_list = [str(best[f"{component}_method_id"]) for component in COMPONENT_ORDER]
    selected_weights = np.asarray([float(best[f"{component}_weight"]) for component in COMPONENT_ORDER], dtype=np.float32)
    int_score = (selected_weights @ np.stack([int_probs[method_id] for method_id in selected_methods_list], axis=0)).astype(float)
    ext_score = (selected_weights @ np.stack([ext_probs[method_id] for method_id in selected_methods_list], axis=0)).astype(float)
    int_out = base_int.copy()
    ext_out = base_ext.copy()
    int_out[probability_column] = int_score
    ext_out[probability_column] = ext_score
    int_out.to_csv(out_dir / "internal_oof_predictions.csv", index=False)
    ext_out.to_csv(out_dir / "external_predictions.csv", index=False)

    selected_components = candidates.loc[candidates["method_id"].astype(str).isin(selected_methods_list)].copy()
    selected_components["selected_weight"] = selected_components["method_id"].map(
        {method_id: float(weight) for method_id, weight in zip(selected_methods_list, selected_weights)}
    )
    selected_components.to_csv(out_dir / "selected_longitudinal_components.csv", index=False)
    pd.DataFrame([best]).to_csv(out_dir / "selected_longitudinal_combination.csv", index=False)
    if endpoint == "stage1":
        selected_components.to_csv(out_dir / "selected_tevit_stage1_components.csv", index=False)
        pd.DataFrame([best]).to_csv(out_dir / "selected_tevit_stage1_combination.csv", index=False)

    method_name = "selected_direct_longitudinal_ensemble" if endpoint == "direct_high_risk" else "selected_tevit_stage1_ensemble"
    internal_rows = [add_metrics_row(method_name, y_int, int_score)]
    external_rows = [add_metrics_row(method_name, y_ext, ext_score)]
    internal_table = pd.DataFrame(internal_rows)
    external_table = pd.DataFrame(external_rows)
    internal_table.to_csv(out_dir / "internal_method_comparison.csv", index=False)
    external_table.to_csv(out_dir / "external_method_comparison.csv", index=False)

    ci = bootstrap_metrics(y_ext.astype(int), ext_score.astype(float), int(args.bootstrap), int(args.seed))
    summary = {
        "tevit_dir": str(tevit_dir),
        "endpoint": endpoint,
        "probability_column": probability_column,
        "selection_data": "internal pooled OOF only",
        "external_used_for_selection": False,
        "weight_step": float(args.weight_step),
        "selected_methods": selected_methods_list,
        "selected_weights": {component: float(weight) for component, weight in zip(COMPONENT_ORDER, selected_weights)},
        "internal_oof": internal_rows[0],
        "external_validation": {**external_rows[0], "bootstrap_ci": ci},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
