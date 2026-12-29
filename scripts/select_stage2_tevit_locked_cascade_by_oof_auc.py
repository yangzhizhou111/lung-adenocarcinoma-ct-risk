#!/usr/bin/env python3
"""Select a Stage-II TeViT ensemble by locked-cascade internal OOF AUC.

Inputs:
  - a locked Stage-I ensemble directory
  - Stage-II TeViT conditional prediction directories produced by
    train_stage1_tevit_from_allscan_features.py --endpoint stage2

Selection uses internal pooled OOF end-to-end high-risk AUC:

    P(high-risk) = P(invasive from locked Stage I) *
                   P(high-risk | invasive from Stage-II TeViT)

External validation is reporting-only and is never used for model selection.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cascade_selection_utils import load_labels, load_stage1, metric_row
from select_stage2_combo_by_cascade_oof_auc import (
    COMPONENT_ORDER,
    auc_many,
    brier_many,
    nll_many,
    simplex_weights,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort-root", required=True)
    ap.add_argument("--stage1-ensemble-dir", required=True)
    ap.add_argument("--tevit-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage1-prob-column", default="prob_invasive")
    ap.add_argument("--stage2-prob-column", default="prob_high_risk_conditional")
    ap.add_argument("--weight-step", type=float, default=0.02)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20260625)
    ap.add_argument("--chunk-size", type=int, default=2048)
    return ap.parse_args()


def read_prediction(path: Path, prob_col: str, internal: bool) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(f"Missing prediction file: {path}")
    df = pd.read_csv(path, dtype={"patient_id": str}).fillna("")
    missing = [column for column in ["patient_id", prob_col] if column not in df.columns]
    if missing:
        raise SystemExit(f"{path} missing columns: {missing}")
    keep = ["patient_id", prob_col] + (["fold"] if internal and "fold" in df.columns else [])
    return df[keep].copy()


def selected_methods(tevit_dir: Path) -> pd.DataFrame:
    selected_path = tevit_dir / "tevit_stage2_selected_method_per_geometry.csv"
    if not selected_path.is_file():
        raise SystemExit(f"Missing Stage-II TeViT selected-method table: {selected_path}")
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
            f"Found: {bad}. Use one global TeViT LR per run and candidate-mode best_lr_per_geometry."
        )
    df["component"] = pd.Categorical(df["component"], categories=COMPONENT_ORDER, ordered=True)
    return df.sort_values(["component", "geometry_key", "method_id"]).reset_index(drop=True)


def align_prob(base: pd.DataFrame, pred: pd.DataFrame, prob_col: str, internal: bool) -> np.ndarray:
    keys = ["patient_id"] + (["fold"] if internal and "fold" in base.columns and "fold" in pred.columns else [])
    merged = base[keys].merge(pred[keys + [prob_col]], on=keys, how="outer", validate="one_to_one", indicator=True)
    if set(merged["_merge"]) != {"both"}:
        raise SystemExit(f"Stage-I/Stage-II TeViT prediction mismatch for {keys}: {merged['_merge'].value_counts().to_dict()}")
    return merged[prob_col].astype(float).to_numpy(dtype=np.float32)


def load_all_predictions(
    candidates: pd.DataFrame,
    stage1_int: pd.DataFrame,
    stage1_ext: pd.DataFrame,
    prob_col: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    int_probs: dict[str, np.ndarray] = {}
    ext_probs: dict[str, np.ndarray] = {}
    for row in candidates.itertuples(index=False):
        method_dir = Path(str(row.method_dir))
        method_id = str(row.method_id)
        int_pred = read_prediction(method_dir / "internal_oof_predictions.csv", prob_col, True)
        ext_pred = read_prediction(method_dir / "external_predictions.csv", prob_col, False)
        int_probs[method_id] = align_prob(stage1_int, int_pred, prob_col, True)
        ext_probs[method_id] = align_prob(stage1_ext, ext_pred, prob_col, False)
    return int_probs, ext_probs


def evaluate_combo(
    combo: tuple[str, str, str, str],
    weights: np.ndarray,
    y: np.ndarray,
    p_stage1: np.ndarray,
    probs: dict[str, np.ndarray],
    chunk_size: int,
) -> dict[str, Any]:
    pos_idx = np.flatnonzero(y == 1)
    x = np.stack([probs[method_id] for method_id in combo], axis=0).astype(np.float32, copy=False)
    best: dict[str, Any] | None = None
    for start in range(0, len(weights), int(chunk_size)):
        w = weights[start : start + int(chunk_size)]
        p_cond = (w @ x).astype(np.float32, copy=False)
        p_e2e = p_cond * p_stage1[None, :]
        aucs = auc_many(p_e2e, y, pos_idx)
        nlls = nll_many(y.astype(np.float32), p_e2e)
        briers = brier_many(y.astype(np.float32), p_e2e)
        order = np.lexsort((briers, nlls, -aucs))
        idx = int(order[0])
        candidate = {
            "weight_index": int(start + idx),
            "auc": float(aucs[idx]),
            "nll": float(nlls[idx]),
            "brier": float(briers[idx]),
            "weights": w[idx].astype(float).tolist(),
        }
        if best is None or (candidate["auc"], -candidate["nll"], -candidate["brier"]) > (
            best["auc"],
            -best["nll"],
            -best["brier"],
        ):
            best = candidate
    assert best is not None
    return {
        "candidate_emv_inception": combo[0],
        "candidate_emv_resnet": combo[1],
        "candidate_emv_vgg": combo[2],
        "candidate_fmcib": combo[3],
        "weight_index": best["weight_index"],
        "weight_emv_inception": best["weights"][0],
        "weight_emv_resnet": best["weights"][1],
        "weight_emv_vgg": best["weights"][2],
        "weight_fmcib": best["weights"][3],
        "auc": best["auc"],
        "nll": best["nll"],
        "brier": best["brier"],
    }


def selected_prediction(combo_row: pd.Series, probs: dict[str, np.ndarray], p_stage1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ids = [
        str(combo_row["candidate_emv_inception"]),
        str(combo_row["candidate_emv_resnet"]),
        str(combo_row["candidate_emv_vgg"]),
        str(combo_row["candidate_fmcib"]),
    ]
    weights = np.asarray(
        [
            float(combo_row["weight_emv_inception"]),
            float(combo_row["weight_emv_resnet"]),
            float(combo_row["weight_emv_vgg"]),
            float(combo_row["weight_fmcib"]),
        ],
        dtype=np.float64,
    )
    x = np.vstack([probs[method_id].astype(np.float64) for method_id in ids])
    p_cond = weights @ x
    return p_cond, p_stage1.astype(np.float64) * p_cond


def attach_predictions(base: pd.DataFrame, p_cond: np.ndarray, p_e2e: np.ndarray) -> pd.DataFrame:
    out = base.copy()
    out["prob_high_risk_conditional"] = p_cond.astype(float)
    out["prob_high_risk_end_to_end"] = p_e2e.astype(float)
    return out


def selected_component_table(candidates: pd.DataFrame, combo_row: pd.Series) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for component in COMPONENT_ORDER:
        method_id = str(combo_row[f"candidate_{component}"])
        row = candidates.loc[candidates["method_id"].astype(str) == method_id].iloc[0]
        rows.append(
            {
                "component": component,
                "method_id": method_id,
                "candidate_id": str(row.get("candidate_id", "")),
                "geometry_key": str(row["geometry_key"]),
                "method_dir": str(row["method_dir"]),
                "source_run": str(row.get("run", "")),
                "source_run_dir": str(row.get("run_dir", "")),
                "selected_weight": float(combo_row[f"weight_{component}"]),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    cohort_root = Path(args.cohort_root).expanduser().resolve()
    stage1_dir = Path(args.stage1_ensemble_dir).expanduser().resolve()
    tevit_dir = Path(args.tevit_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels(cohort_root)
    stage1_int = load_stage1(stage1_dir, labels, str(args.stage1_prob_column), True)
    stage1_ext = load_stage1(stage1_dir, labels, str(args.stage1_prob_column), False)

    candidates = selected_methods(tevit_dir)
    candidates.to_csv(out_dir / "selected_tevit_methods_per_geometry.csv", index=False)
    int_probs, ext_probs = load_all_predictions(candidates, stage1_int, stage1_ext, str(args.stage2_prob_column))

    y_int = stage1_int["high_risk_target"].astype(int).to_numpy()
    y_ext = stage1_ext["high_risk_target"].astype(int).to_numpy()
    p_stage1_int = stage1_int["prob_invasive"].astype(float).to_numpy(dtype=np.float32)
    p_stage1_ext = stage1_ext["prob_invasive"].astype(float).to_numpy(dtype=np.float32)
    weights = simplex_weights(len(COMPONENT_ORDER), float(args.weight_step))
    grouped = {component: candidates.loc[candidates["component"].astype(str) == component].copy() for component in COMPONENT_ORDER}
    combos = list(itertools.product(*(grouped[component]["method_id"].astype(str).tolist() for component in COMPONENT_ORDER)))

    rows = [evaluate_combo(combo, weights, y_int, p_stage1_int, int_probs, int(args.chunk_size)) for combo in combos]
    combo_table = pd.DataFrame(rows).sort_values(["auc", "nll", "brier"], ascending=[False, True, True]).reset_index(drop=True)
    combo_table.to_csv(out_dir / "tevit_stage2_combination_search.csv", index=False)
    selected = combo_table.iloc[0]
    selected.to_frame().T.to_csv(out_dir / "selected_tevit_stage2_combination.csv", index=False)
    selected.to_frame().T.to_csv(out_dir / "selected_stage2_combination.csv", index=False)

    p_cond_int, p_e2e_int = selected_prediction(selected, int_probs, p_stage1_int)
    p_cond_ext, p_e2e_ext = selected_prediction(selected, ext_probs, p_stage1_ext)
    cascade_int = attach_predictions(stage1_int, p_cond_int, p_e2e_int)
    cascade_ext = attach_predictions(stage1_ext, p_cond_ext, p_e2e_ext)
    cascade_int.to_csv(out_dir / "cascade_internal_oof_predictions.csv", index=False)
    cascade_ext.to_csv(out_dir / "cascade_external_predictions.csv", index=False)

    selected_components = selected_component_table(candidates, selected)
    selected_components.to_csv(out_dir / "selected_tevit_stage2_components.csv", index=False)
    selected_components.to_csv(out_dir / "selected_stage2_components.csv", index=False)

    internal = pd.DataFrame(
        [metric_row("cascade_tevit_stage2_selected", cascade_int, "prob_high_risk_end_to_end", False, 0, int(args.seed))]
    )
    external = pd.DataFrame(
        [
            metric_row(
                "cascade_tevit_stage2_selected",
                cascade_ext,
                "prob_high_risk_end_to_end",
                True,
                int(args.bootstrap),
                int(args.seed),
            )
        ]
    )
    internal.to_csv(out_dir / "internal_end_to_end_highrisk_comparison.csv", index=False)
    external.to_csv(out_dir / "external_end_to_end_highrisk_comparison.csv", index=False)

    summary = {
        "selection_data": "internal OOF only",
        "selection_objective": "end-to-end high-risk pooled OOF AUC after multiplying locked Stage-I probability by conditional Stage-II TeViT probability",
        "external_used_for_selection": False,
        "stage1_ensemble_dir": str(stage1_dir),
        "stage1_probability_column": str(args.stage1_prob_column),
        "tevit_dir": str(tevit_dir),
        "stage2_probability_column": str(args.stage2_prob_column),
        "weight_step": float(args.weight_step),
        "component_order": COMPONENT_ORDER,
        "n_model_combinations": int(len(combos)),
        "n_weight_vectors": int(len(weights)),
        "n_weighted_ensembles": int(len(combos) * len(weights)),
        "selected_combination": selected.to_dict(),
        "selected_components": selected_components.to_dict(orient="records"),
        "internal_comparison": internal.to_dict(orient="records"),
        "external_comparison": external.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"\nWrote: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
