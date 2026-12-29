#!/usr/bin/env python3
"""Exhaustively select a Stage-I ensemble by internal pooled OOF AUC.

This is report-only: it reads existing Stage-I component predictions and does
not train or run model inference.

Default search space:
  - one LR-selected candidate per crop/grid geometry for Inception
  - one LR-selected candidate per crop/grid geometry for ResNet
  - one LR-selected candidate per crop/grid geometry for VGG
  - one LR-selected candidate per crop/grid geometry for FMCIB
  - simplex probability weights at the requested step, default 0.02

Selection uses internal pooled OOF AUC only.  External validation metrics are
reported after the component combination and weights are locked.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ensemble_stage1_emv_fmcib import bootstrap_metrics, metrics
from select_seed0625_consistent_components import ENDPOINTS, discover_runs


COMPONENT_ORDER = ["emv_inception", "emv_resnet", "emv_vgg", "fmcib"]

_WORKER_Y: np.ndarray | None = None
_WORKER_POS: np.ndarray | None = None
_WORKER_PROBS: dict[str, np.ndarray] | None = None
_WORKER_WEIGHTS: np.ndarray | None = None
_WORKER_CHUNK: int = 2048


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20260625)
    ap.add_argument("--weight-step", type=float, default=0.02)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=2048)
    ap.add_argument("--probability-column", default="prob_invasive")
    ap.add_argument("--target-column", default="target")
    ap.add_argument(
        "--candidate-mode",
        choices=["best_lr_per_geometry", "all_runs"],
        default="best_lr_per_geometry",
        help=(
            "best_lr_per_geometry keeps only the best internal pooled OOF run "
            "within each model-family x crop/grid geometry cell. all_runs keeps "
            "every completed seed-matched run."
        ),
    )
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


def select_best_lr_per_geometry(usable: pd.DataFrame) -> pd.DataFrame:
    ranked = usable.sort_values(
        ["component", "geometry_key", "pooled_oof_auc", "pooled_oof_nll", "run"],
        ascending=[True, True, False, True, True],
    ).copy()
    selected = ranked.groupby(["component", "geometry_key"], as_index=False, sort=False).head(1).copy()
    return selected.reset_index(drop=True)


def discover_stage1_candidates(cohort_root: Path, seed: int, candidate_mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = ENDPOINTS["stage1"]
    modeling = cohort_root / "modeling"
    emv = discover_runs(modeling, cfg["emv_prefixes"], "emv")
    fmcib = discover_runs(modeling, cfg["fmcib_prefixes"], "fmcib")
    all_runs = pd.concat([emv, fmcib], ignore_index=True, sort=False)
    if all_runs.empty:
        raise SystemExit("No Stage-I candidate runs found.")

    usable = all_runs.loc[
        all_runs["model_key"].astype(str).isin(["inception", "resnet", "vgg", "fmcib"])
        & (all_runs["seed"].astype("Int64") == int(seed))
        & all_runs["has_fold_val_predictions"].astype(bool)
        & all_runs["has_external_predictions"].astype(bool)
    ].copy()
    if usable.empty:
        raise SystemExit("No usable complete Stage-I seed candidates after filtering.")

    usable["component"] = usable["model_key"].map(
        {"inception": "emv_inception", "resnet": "emv_resnet", "vgg": "emv_vgg", "fmcib": "fmcib"}
    )
    usable = usable.sort_values(
        ["component", "geometry_key", "pooled_oof_auc", "pooled_oof_nll", "run"],
        ascending=[True, True, False, True, True],
    ).reset_index(drop=True)

    if candidate_mode == "best_lr_per_geometry":
        candidates = select_best_lr_per_geometry(usable)
    elif candidate_mode == "all_runs":
        candidates = usable.copy()
    else:
        raise SystemExit(f"Unsupported candidate mode: {candidate_mode}")

    expected_per_component = {"emv_inception": 2, "emv_resnet": 2, "emv_vgg": 2, "fmcib": 2}
    counts = candidates.groupby("component").size().to_dict()
    if candidate_mode == "best_lr_per_geometry":
        bad = {
            component: int(counts.get(component, 0))
            for component, expected in expected_per_component.items()
            if int(counts.get(component, 0)) != expected
        }
        if bad:
            raise SystemExit(
                "Expected exactly two LR-selected crop/grid candidates per Stage-I model family, "
                f"but found {bad}. Check missing geometry cells before running ensemble selection."
            )

    usable["candidate_id"] = [
        f"{row.component}__{index:03d}" for index, row in enumerate(usable.itertuples(index=False), start=1)
    ]
    candidate_ids = usable[["run", "candidate_id"]]
    candidates = candidates.merge(candidate_ids, on="run", how="left", validate="one_to_one")
    if candidates["candidate_id"].isna().any():
        raise SystemExit("Internal error: selected Stage-I candidate missing candidate_id.")
    return usable, candidates.reset_index(drop=True)


def read_prediction_file(path: Path, prob_col: str, target_col: str, internal: bool) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(f"Missing prediction file: {path}")
    df = pd.read_csv(path, dtype={"patient_id": str}).fillna("")
    if prob_col not in df.columns:
        raise SystemExit(f"{path} missing probability column {prob_col}")
    if target_col not in df.columns:
        raise SystemExit(f"{path} missing target column {target_col}")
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
        raise SystemExit("Target mismatch across Stage-I component predictions.")
    return merged[prob_col].astype(float).to_numpy(dtype=np.float32)


def load_candidate_predictions(
    candidates: pd.DataFrame,
    prob_col: str,
    target_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    first_run = Path(str(candidates.iloc[0]["run_dir"]))
    first_int = read_prediction_file(first_run / "internal_oof_predictions.csv", prob_col, target_col, True)
    first_ext = read_prediction_file(first_run / "external_predictions.csv", prob_col, target_col, False)
    base_int = make_base_frame(first_int, target_col, True)
    base_ext = make_base_frame(first_ext, target_col, False)

    int_probs: dict[str, np.ndarray] = {}
    ext_probs: dict[str, np.ndarray] = {}
    for row in candidates.itertuples():
        run_dir = Path(str(row.run_dir))
        internal = read_prediction_file(run_dir / "internal_oof_predictions.csv", prob_col, target_col, True)
        external = read_prediction_file(run_dir / "external_predictions.csv", prob_col, target_col, False)
        int_probs[str(row.candidate_id)] = align_prob(base_int, internal, prob_col, target_col, True)
        ext_probs[str(row.candidate_id)] = align_prob(base_ext, external, prob_col, target_col, False)

    return base_int, base_ext, int_probs, ext_probs


def auc_many(scores: np.ndarray, y: np.ndarray, pos_idx: np.ndarray) -> np.ndarray:
    n_pos = int(pos_idx.size)
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise SystemExit("AUC requires both classes.")
    order = np.argsort(scores, axis=1, kind="mergesort")
    ranks = np.empty(order.shape, dtype=np.float32)
    row_idx = np.arange(order.shape[0])[:, None]
    ranks[row_idx, order] = np.arange(1, order.shape[1] + 1, dtype=np.float32)[None, :]
    pos_rank_sum = ranks[:, pos_idx].sum(axis=1, dtype=np.float64)
    return ((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)).astype(np.float64)


def nll_many(y: np.ndarray, scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(scores, 1e-6, 1.0 - 1e-6)
    return -(y[None, :] * np.log(clipped) + (1 - y[None, :]) * np.log1p(-clipped)).mean(axis=1)


def brier_many(y: np.ndarray, scores: np.ndarray) -> np.ndarray:
    return np.square(scores - y[None, :]).mean(axis=1)


def init_worker(y: np.ndarray, probs: dict[str, np.ndarray], weights: np.ndarray, chunk_size: int) -> None:
    global _WORKER_Y, _WORKER_POS, _WORKER_PROBS, _WORKER_WEIGHTS, _WORKER_CHUNK
    _WORKER_Y = y.astype(np.int8, copy=False)
    _WORKER_POS = np.flatnonzero(_WORKER_Y == 1)
    _WORKER_PROBS = probs
    _WORKER_WEIGHTS = weights
    _WORKER_CHUNK = int(chunk_size)


def evaluate_combo(combo: tuple[str, str, str, str]) -> dict[str, Any]:
    if _WORKER_Y is None or _WORKER_POS is None or _WORKER_PROBS is None or _WORKER_WEIGHTS is None:
        raise RuntimeError("Worker globals not initialized.")
    y = _WORKER_Y
    pos_idx = _WORKER_POS
    p = [_WORKER_PROBS[cid] for cid in combo]
    x = np.stack(p, axis=0).astype(np.float32, copy=False)

    best: dict[str, Any] | None = None
    weights = _WORKER_WEIGHTS
    for start in range(0, len(weights), _WORKER_CHUNK):
        w = weights[start : start + _WORKER_CHUNK]
        scores = (w @ x).astype(np.float32, copy=False)
        aucs = auc_many(scores, y, pos_idx)
        nlls = nll_many(y.astype(np.float32), scores)
        briers = brier_many(y.astype(np.float32), scores)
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


def selected_prediction(combo_row: pd.Series, probs: dict[str, np.ndarray]) -> np.ndarray:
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
    x = np.vstack([probs[cid].astype(np.float64) for cid in ids])
    return weights @ x


def attach_prediction(base: pd.DataFrame, p: np.ndarray, target_col: str) -> pd.DataFrame:
    out = base.copy()
    out["prob_selected_ensemble"] = p.astype(float)
    out["target"] = out[target_col].astype(int)
    return out


def candidate_metadata(candidates: pd.DataFrame, combo_row: pd.Series) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for component in COMPONENT_ORDER:
        cid = str(combo_row[f"candidate_{component}"])
        row = candidates.loc[candidates["candidate_id"] == cid].iloc[0]
        rows.append(
            {
                "component": component,
                "candidate_id": cid,
                "run": str(row["run"]),
                "run_dir": str(row["run_dir"]),
                "geometry_key": str(row["geometry_key"]),
                "crop_mm": str(row["crop_mm"]),
                "input_size": None if pd.isna(row["input_size"]) else float(row["input_size"]),
                "lr": None if pd.isna(row["lr"]) else float(row["lr"]),
                "backbone_lr": None if pd.isna(row["backbone_lr"]) else float(row["backbone_lr"]),
                "conditional_pooled_oof_auc": float(row["pooled_oof_auc"]),
                "external_auc_reporting_only": None if pd.isna(row["external_auc"]) else float(row["external_auc"]),
            }
        )
    return rows


def main() -> int:
    args = parse_args()
    start_time = time.time()
    cohort_root = Path(args.cohort_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_candidates, candidates = discover_stage1_candidates(cohort_root, int(args.seed), str(args.candidate_mode))
    all_candidates.to_csv(out_dir / "stage1_all_candidate_runs_before_lr_filter.csv", index=False)
    candidates.to_csv(out_dir / "stage1_candidate_runs.csv", index=False)
    if str(args.candidate_mode) == "best_lr_per_geometry":
        candidates.to_csv(out_dir / "stage1_lr_selected_candidate_runs.csv", index=False)
    counts = candidates.groupby("component").size().reindex(COMPONENT_ORDER).astype(int).to_dict()
    missing = [key for key, count in counts.items() if int(count) <= 0]
    if missing:
        raise SystemExit(f"Missing Stage-I candidate components: {missing}")

    weights = simplex_weights(len(COMPONENT_ORDER), float(args.weight_step))
    base_int, base_ext, int_probs, ext_probs = load_candidate_predictions(
        candidates,
        str(args.probability_column),
        str(args.target_column),
    )
    y_int = base_int[str(args.target_column)].astype(int).to_numpy()
    y_ext = base_ext[str(args.target_column)].astype(int).to_numpy()

    groups = {
        component: candidates.loc[candidates["component"] == component, "candidate_id"].astype(str).tolist()
        for component in COMPONENT_ORDER
    }
    combos = list(itertools.product(*(groups[component] for component in COMPONENT_ORDER)))
    n_weighted = int(len(combos) * len(weights))

    print("=== Stage-I exhaustive combination selector ===", flush=True)
    print(f"candidate_mode={args.candidate_mode}", flush=True)
    print(
        "raw_candidate_counts="
        f"{all_candidates.groupby('component').size().reindex(COMPONENT_ORDER).fillna(0).astype(int).to_dict()}",
        flush=True,
    )
    print(f"candidate_counts={counts}", flush=True)
    print(f"n_model_combinations={len(combos)}", flush=True)
    print(f"n_weight_vectors={len(weights)}", flush=True)
    print(f"n_weighted_ensembles={n_weighted}", flush=True)
    print(f"n_internal={len(base_int)} n_external={len(base_ext)}", flush=True)

    rows: list[dict[str, Any]] = []
    n_jobs = max(1, int(args.n_jobs))
    if n_jobs == 1:
        init_worker(y_int, int_probs, weights, int(args.chunk_size))
        for index, combo in enumerate(combos, start=1):
            rows.append(evaluate_combo(combo))
            if index % 25 == 0 or index == len(combos):
                print(f"[progress] {index}/{len(combos)} combinations", flush=True)
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(
            processes=n_jobs,
            initializer=init_worker,
            initargs=(y_int, int_probs, weights, int(args.chunk_size)),
        ) as pool:
            for index, row in enumerate(pool.imap_unordered(evaluate_combo, combos, chunksize=1), start=1):
                rows.append(row)
                if index % 25 == 0 or index == len(combos):
                    print(f"[progress] {index}/{len(combos)} combinations", flush=True)

    combo_table = pd.DataFrame(rows).sort_values(["auc", "nll", "brier"], ascending=[False, True, True]).reset_index(drop=True)
    combo_table.to_csv(out_dir / "stage1_combination_best_internal_oof.csv", index=False)
    selected = combo_table.iloc[0]
    selected.to_frame().T.to_csv(out_dir / "selected_stage1_combination.csv", index=False)

    p_int = selected_prediction(selected, int_probs)
    p_ext = selected_prediction(selected, ext_probs)
    pred_int = attach_prediction(base_int, p_int, str(args.target_column))
    pred_ext = attach_prediction(base_ext, p_ext, str(args.target_column))
    pred_int.to_csv(out_dir / "internal_oof_predictions.csv", index=False)
    pred_ext.to_csv(out_dir / "external_predictions.csv", index=False)

    internal_metrics = metrics(y_int, p_int)
    external_metrics = metrics(y_ext, p_ext)
    internal_method = pd.DataFrame([{"method": "exhaustive_combo_simplex_weighted", **internal_metrics}])
    external_row: dict[str, Any] = {"method": "exhaustive_combo_simplex_weighted", **external_metrics}
    if int(args.bootstrap) > 0:
        for key, interval in bootstrap_metrics(y_ext, p_ext, int(args.bootstrap), int(args.seed)).items():
            external_row[f"{key}_ci_low"] = interval["low"]
            external_row[f"{key}_ci_high"] = interval["high"]
            external_row[f"{key}_n_boot_valid"] = interval["n_boot_valid"]
    external_method = pd.DataFrame([external_row])
    internal_method.to_csv(out_dir / "internal_method_comparison.csv", index=False)
    external_method.to_csv(out_dir / "external_method_comparison.csv", index=False)

    selected_components = candidate_metadata(candidates, selected)
    pd.DataFrame(selected_components).to_csv(out_dir / "selected_stage1_components.csv", index=False)
    summary = {
        "selection_data": "internal pooled OOF predictions only",
        "selection_rule": (
            "LR-select candidates within each model-family x crop/grid geometry cell, then exhaustively "
            "search one-candidate-per-family combinations with simplex weights; maximize internal pooled "
            "OOF AUC, lower NLL/Brier tie-breakers"
            if str(args.candidate_mode) == "best_lr_per_geometry"
            else "exhaustively search all seed-matched one-candidate-per-family combinations with simplex weights; maximize internal pooled OOF AUC, lower NLL/Brier tie-breakers"
        ),
        "external_used_for_selection": False,
        "seed": int(args.seed),
        "candidate_mode": str(args.candidate_mode),
        "weight_step": float(args.weight_step),
        "component_order": COMPONENT_ORDER,
        "candidate_counts": {key: int(value) for key, value in counts.items()},
        "n_model_combinations": int(len(combos)),
        "n_weight_vectors": int(len(weights)),
        "n_weighted_ensembles": n_weighted,
        "selected_combination": selected.to_dict(),
        "selected_components": selected_components,
        "internal_selected_metrics": internal_metrics,
        "external_selected_metrics": external_metrics,
        "elapsed_seconds": time.time() - start_time,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print("\n=== Selected Stage-I combination ===")
    print(selected.to_frame().T.to_string(index=False))
    print("\n=== Selected Stage-I components ===")
    print(pd.DataFrame(selected_components).to_string(index=False))
    print("\n=== Internal metrics ===")
    print(internal_method.to_string(index=False))
    print("\n=== External metrics, reporting only ===")
    print(external_method.to_string(index=False))
    print(f"\nWrote: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
