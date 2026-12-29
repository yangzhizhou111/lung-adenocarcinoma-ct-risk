#!/usr/bin/env python3
"""Select Stage-II combo by locked-cascade end-to-end OOF AUC.

This is report-only. It reads:

  - locked Stage-I ensemble OOF/external predictions
  - existing full-cohort conditional Stage-II OOF/external predictions

Default candidate mode first selects one LR per model-family x crop/grid
geometry cell, using internal end-to-end high-risk OOF AUC after multiplying by
the locked Stage-I probability. It then exhaustively searches:

  - one Inception candidate
  - one ResNet candidate
  - one VGG candidate
  - one FMCIB candidate
  - simplex conditional Stage-II weights, default step 0.02

External validation is reporting-only and never used for selection.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cascade_selection_utils import direct_predictions, load_labels, load_stage1, metric_row
from ensemble_stage1_emv_fmcib import bootstrap_metrics, metrics
from select_seed0625_consistent_components import ENDPOINTS, discover_runs


COMPONENT_ORDER = ["emv_inception", "emv_resnet", "emv_vgg", "fmcib"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort-root", required=True)
    ap.add_argument("--stage1-ensemble-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--direct-ensemble-dir", default="")
    ap.add_argument("--stage1-prob-column", default="prob_selected_ensemble")
    ap.add_argument("--stage2-prob-column", default="prob_high_risk_conditional")
    ap.add_argument("--direct-prob-column", default="prob_selected_ensemble")
    ap.add_argument("--seed", type=int, default=20260625)
    ap.add_argument("--candidate-seed", type=int, default=20260625)
    ap.add_argument("--weight-step", type=float, default=0.02)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--chunk-size", type=int, default=2048)
    ap.add_argument(
        "--candidate-mode",
        choices=["best_lr_per_geometry", "all_runs"],
        default="best_lr_per_geometry",
        help=(
            "best_lr_per_geometry keeps only the best internal cascade E2E OOF run "
            "within each model-family x crop/grid geometry cell. all_runs keeps "
            "every completed seed-matched candidate run."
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


def model_name(row: pd.Series) -> str:
    key = str(row["model_key"]).strip().lower()
    return key if key == "fmcib" else f"emv_{key}"


def discover_stage2_candidates(cohort_root: Path, candidate_seed: int) -> pd.DataFrame:
    cfg = ENDPOINTS["stage2"]
    modeling = cohort_root / "modeling"
    emv = discover_runs(modeling, cfg["emv_prefixes"], "emv")
    fmcib = discover_runs(modeling, cfg["fmcib_prefixes"], "fmcib")
    all_runs = pd.concat([emv, fmcib], ignore_index=True, sort=False)
    usable = all_runs.loc[
        all_runs["model_key"].astype(str).isin(["inception", "resnet", "vgg", "fmcib"])
        & (all_runs["seed"].astype("Int64") == int(candidate_seed))
        & all_runs["has_fold_val_predictions"].astype(bool)
        & all_runs["has_external_predictions"].astype(bool)
    ].copy()
    if usable.empty:
        raise SystemExit("No usable Stage-II candidate runs found.")
    usable["component"] = usable.apply(model_name, axis=1)
    usable = usable.sort_values(
        ["component", "geometry_key", "pooled_oof_auc", "pooled_oof_nll", "run"],
        ascending=[True, True, False, True, True],
    ).reset_index(drop=True)
    usable["candidate_id"] = [
        f"{row.component}__{index:03d}" for index, row in enumerate(usable.itertuples(index=False), start=1)
    ]
    return usable


def full_prediction_paths(run_dir: Path) -> tuple[Path, Path]:
    return run_dir / "internal_oof_full_predictions.csv", run_dir / "external_full_predictions.csv"


def audit_full_predictions(candidates: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in candidates.itertuples():
        run_dir = Path(str(row.run_dir))
        internal_path, external_path = full_prediction_paths(run_dir)
        rows.append(
            {
                "component": row.component,
                "candidate_id": row.candidate_id,
                "run": row.run,
                "run_dir": str(run_dir),
                "internal_oof_full_predictions": str(internal_path),
                "external_full_predictions": str(external_path),
                "has_internal_oof_full_predictions": internal_path.is_file(),
                "has_external_full_predictions": external_path.is_file(),
            }
        )
    return pd.DataFrame(rows)


def load_component_full(run_dir: Path, prob_col: str, internal: bool) -> pd.DataFrame:
    path = run_dir / ("internal_oof_full_predictions.csv" if internal else "external_full_predictions.csv")
    if not path.is_file():
        raise SystemExit(f"Missing full-cohort predictions: {path}")
    df = pd.read_csv(path, dtype={"patient_id": str}).fillna("")
    if prob_col not in df.columns:
        raise SystemExit(f"{path} missing probability column {prob_col}")
    keep = ["patient_id", prob_col] + (["fold"] if internal and "fold" in df.columns else [])
    return df[keep].copy()


def align_prob(stage1: pd.DataFrame, comp: pd.DataFrame, prob_col: str, internal: bool) -> np.ndarray:
    keys = ["patient_id"] + (["fold"] if internal and "fold" in stage1.columns and "fold" in comp.columns else [])
    merged = stage1[keys].merge(comp[keys + [prob_col]], on=keys, how="outer", validate="one_to_one", indicator=True)
    if set(merged["_merge"]) != {"both"}:
        raise SystemExit(f"Stage-I/component mismatch: {merged['_merge'].value_counts().to_dict()}")
    return merged[prob_col].astype(float).to_numpy(dtype=np.float32)


def auc_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(metrics(y, p)["auc"])


def load_candidate_predictions(
    candidates: pd.DataFrame,
    stage1_int: pd.DataFrame,
    stage1_ext: pd.DataFrame,
    prob_col: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    int_probs: dict[str, np.ndarray] = {}
    ext_probs: dict[str, np.ndarray] = {}
    for row in candidates.itertuples():
        run_dir = Path(str(row.run_dir))
        internal = load_component_full(run_dir, prob_col, True)
        external = load_component_full(run_dir, prob_col, False)
        int_probs[str(row.candidate_id)] = align_prob(stage1_int, internal, prob_col, True)
        ext_probs[str(row.candidate_id)] = align_prob(stage1_ext, external, prob_col, False)
    return int_probs, ext_probs


def individual_rankings(
    candidates: pd.DataFrame,
    stage1_int: pd.DataFrame,
    stage1_ext: pd.DataFrame,
    int_probs: dict[str, np.ndarray],
    ext_probs: dict[str, np.ndarray],
) -> pd.DataFrame:
    y_int = stage1_int["high_risk_target"].astype(int).to_numpy()
    y_ext = stage1_ext["high_risk_target"].astype(int).to_numpy()
    p_stage1_int = stage1_int["prob_invasive"].astype(float).to_numpy(dtype=np.float32)
    p_stage1_ext = stage1_ext["prob_invasive"].astype(float).to_numpy(dtype=np.float32)
    rows: list[dict[str, Any]] = []
    for row in candidates.itertuples():
        cid = str(row.candidate_id)
        int_metric = metrics(y_int, p_stage1_int * int_probs[cid])
        ext_metric = metrics(y_ext, p_stage1_ext * ext_probs[cid])
        rows.append(
            {
                "component": row.component,
                "candidate_id": cid,
                "model_key": row.model_key,
                "geometry_key": row.geometry_key,
                "run": row.run,
                "run_dir": str(row.run_dir),
                "conditional_pooled_oof_auc": row.pooled_oof_auc,
                "conditional_pooled_oof_nll": row.pooled_oof_nll,
                "internal_e2e_auc": int_metric["auc"],
                "internal_e2e_nll": int_metric["nll"],
                "internal_e2e_brier": int_metric["brier"],
                "external_e2e_auc_reporting_only": ext_metric["auc"],
                "external_e2e_nll_reporting_only": ext_metric["nll"],
                "external_e2e_brier_reporting_only": ext_metric["brier"],
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["component", "geometry_key", "internal_e2e_auc", "internal_e2e_nll", "internal_e2e_brier"],
        ascending=[True, True, False, True, True],
    ).reset_index(drop=True)


def select_candidates(ranked: pd.DataFrame, candidate_mode: str) -> pd.DataFrame:
    if candidate_mode == "best_lr_per_geometry":
        selected = (
            ranked.sort_values(
                ["component", "geometry_key", "internal_e2e_auc", "internal_e2e_nll", "internal_e2e_brier"],
                ascending=[True, True, False, True, True],
            )
            .groupby(["component", "geometry_key"], as_index=False, sort=False)
            .head(1)
            .copy()
        )
        counts = selected.groupby("component").size().to_dict()
        bad = {component: int(counts.get(component, 0)) for component in COMPONENT_ORDER if int(counts.get(component, 0)) != 2}
        if bad:
            raise SystemExit(
                "Expected exactly two LR-selected crop/grid candidates per Stage-II model family, "
                f"but found {bad}. Check missing full prediction files or geometry cells."
            )
        return selected.reset_index(drop=True)
    if candidate_mode == "all_runs":
        return ranked.copy().reset_index(drop=True)
    raise SystemExit(f"Unsupported candidate mode: {candidate_mode}")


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


def evaluate_combo(
    combo: tuple[str, str, str, str],
    weights: np.ndarray,
    y: np.ndarray,
    p_stage1: np.ndarray,
    probs: dict[str, np.ndarray],
    chunk_size: int,
) -> dict[str, Any]:
    pos_idx = np.flatnonzero(y == 1)
    x = np.stack([probs[cid] for cid in combo], axis=0).astype(np.float32, copy=False)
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
    x = np.vstack([probs[cid].astype(np.float64) for cid in ids])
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
        cid = str(combo_row[f"candidate_{component}"])
        row = candidates.loc[candidates["candidate_id"] == cid].iloc[0]
        rows.append(
            {
                "component": component,
                "candidate_id": cid,
                "run": str(row["run"]),
                "run_dir": str(row["run_dir"]),
                "geometry_key": str(row["geometry_key"]),
                "conditional_pooled_oof_auc": float(row["conditional_pooled_oof_auc"]),
                "internal_e2e_auc": float(row["internal_e2e_auc"]),
                "external_e2e_auc_reporting_only": float(row["external_e2e_auc_reporting_only"]),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    start_time = time.time()
    cohort_root = Path(args.cohort_root).expanduser().resolve()
    stage1_dir = Path(args.stage1_ensemble_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels(cohort_root)
    stage1_int = load_stage1(stage1_dir, labels, str(args.stage1_prob_column), True)
    stage1_ext = load_stage1(stage1_dir, labels, str(args.stage1_prob_column), False)

    all_candidates = discover_stage2_candidates(cohort_root, int(args.candidate_seed))
    all_candidates.to_csv(out_dir / "stage2_all_candidate_runs_before_lr_filter.csv", index=False)
    audit = audit_full_predictions(all_candidates)
    audit.to_csv(out_dir / "candidate_full_prediction_audit.csv", index=False)
    missing = audit.loc[
        ~audit["has_internal_oof_full_predictions"].astype(bool)
        | ~audit["has_external_full_predictions"].astype(bool)
    ].copy()
    if len(missing):
        missing.to_csv(out_dir / "missing_full_prediction_files.csv", index=False)
        raise SystemExit(f"Missing full-cohort prediction files. Inspect {out_dir / 'missing_full_prediction_files.csv'}")

    int_probs, ext_probs = load_candidate_predictions(all_candidates, stage1_int, stage1_ext, str(args.stage2_prob_column))
    ranked = individual_rankings(all_candidates, stage1_int, stage1_ext, int_probs, ext_probs)
    ranked.to_csv(out_dir / "individual_stage2_candidates_ranked_by_locked_cascade_oof.csv", index=False)
    candidates = select_candidates(ranked, str(args.candidate_mode))
    candidates.to_csv(out_dir / "stage2_candidate_runs.csv", index=False)
    if str(args.candidate_mode) == "best_lr_per_geometry":
        candidates.to_csv(out_dir / "stage2_lr_selected_candidate_runs.csv", index=False)

    groups = {
        component: candidates.loc[candidates["component"] == component, "candidate_id"].astype(str).tolist()
        for component in COMPONENT_ORDER
    }
    combos = list(itertools.product(*(groups[component] for component in COMPONENT_ORDER)))
    weights = simplex_weights(len(COMPONENT_ORDER), float(args.weight_step))
    y_int = stage1_int["high_risk_target"].astype(int).to_numpy()
    y_ext = stage1_ext["high_risk_target"].astype(int).to_numpy()
    p_stage1_int = stage1_int["prob_invasive"].astype(float).to_numpy(dtype=np.float32)
    p_stage1_ext = stage1_ext["prob_invasive"].astype(float).to_numpy(dtype=np.float32)

    print("=== Stage-II locked-cascade exhaustive combination selector ===", flush=True)
    print(f"stage1_ensemble_dir={stage1_dir}", flush=True)
    print(f"candidate_mode={args.candidate_mode}", flush=True)
    print(
        "raw_candidate_counts="
        f"{ranked.groupby('component').size().reindex(COMPONENT_ORDER).fillna(0).astype(int).to_dict()}",
        flush=True,
    )
    print(
        "candidate_counts="
        f"{candidates.groupby('component').size().reindex(COMPONENT_ORDER).fillna(0).astype(int).to_dict()}",
        flush=True,
    )
    print(f"n_model_combinations={len(combos)}", flush=True)
    print(f"n_weight_vectors={len(weights)}", flush=True)
    print(f"n_weighted_ensembles={len(combos) * len(weights)}", flush=True)
    print(f"n_internal={len(stage1_int)} n_external={len(stage1_ext)}", flush=True)

    rows = [
        evaluate_combo(combo, weights, y_int, p_stage1_int, int_probs, int(args.chunk_size))
        for combo in combos
    ]
    combo_table = pd.DataFrame(rows).sort_values(["auc", "nll", "brier"], ascending=[False, True, True]).reset_index(drop=True)
    combo_table.to_csv(out_dir / "stage2_combination_best_internal_oof.csv", index=False)
    selected = combo_table.iloc[0]
    selected.to_frame().T.to_csv(out_dir / "selected_stage2_combination.csv", index=False)

    p_cond_int, p_e2e_int = selected_prediction(selected, int_probs, p_stage1_int)
    p_cond_ext, p_e2e_ext = selected_prediction(selected, ext_probs, p_stage1_ext)
    cascade_int = attach_predictions(stage1_int, p_cond_int, p_e2e_int)
    cascade_ext = attach_predictions(stage1_ext, p_cond_ext, p_e2e_ext)
    cascade_int.to_csv(out_dir / "cascade_internal_oof_predictions.csv", index=False)
    cascade_ext.to_csv(out_dir / "cascade_external_predictions.csv", index=False)

    selected_components = selected_component_table(candidates, selected)
    selected_components.to_csv(out_dir / "selected_stage2_components.csv", index=False)
    selected_components[["component", "run_dir"]].rename(columns={"component": "backbone"}).to_csv(
        out_dir / "selected_stage2_component_dirs.csv", index=False
    )

    internal_rows = [
        metric_row("cascade_combo_selected", cascade_int, "prob_high_risk_end_to_end", False, 0, int(args.seed)),
    ]
    external_rows = [
        metric_row(
            "cascade_combo_selected",
            cascade_ext,
            "prob_high_risk_end_to_end",
            True,
            int(args.bootstrap),
            int(args.seed),
        ),
    ]
    direct_dir = Path(str(args.direct_ensemble_dir)).expanduser().resolve() if str(args.direct_ensemble_dir) else None
    if direct_dir and direct_dir.is_dir():
        direct_int = direct_predictions(direct_dir, labels, str(args.direct_prob_column), True)
        direct_ext = direct_predictions(direct_dir, labels, str(args.direct_prob_column), False)
        direct_int.to_csv(out_dir / "direct_internal_oof_predictions.csv", index=False)
        direct_ext.to_csv(out_dir / "direct_external_predictions.csv", index=False)
        internal_rows.append(metric_row("direct", direct_int, "prob_high_risk_end_to_end", False, 0, int(args.seed)))
        external_rows.append(
            metric_row("direct", direct_ext, "prob_high_risk_end_to_end", True, int(args.bootstrap), int(args.seed))
        )

    internal = pd.DataFrame(internal_rows).sort_values(["auc", "nll", "brier"], ascending=[False, True, True]).reset_index(drop=True)
    external = pd.DataFrame(external_rows).sort_values(["auc", "nll", "brier"], ascending=[False, True, True]).reset_index(drop=True)
    internal.to_csv(out_dir / "internal_end_to_end_highrisk_comparison.csv", index=False)
    external.to_csv(out_dir / "external_end_to_end_highrisk_comparison.csv", index=False)

    selected_weights = {
        component: float(selected[f"weight_{component}"])
        for component in COMPONENT_ORDER
    }
    summary = {
        "selection_data": "internal OOF only",
        "selection_objective": "end-to-end high-risk pooled OOF AUC after multiplying locked Stage-I probability by conditional Stage-II probability",
        "external_used_for_selection": False,
        "stage1_ensemble_dir": str(stage1_dir),
        "direct_ensemble_dir": str(direct_dir) if direct_dir else "",
        "candidate_seed": int(args.candidate_seed),
        "candidate_mode": str(args.candidate_mode),
        "weight_step": float(args.weight_step),
        "component_order": COMPONENT_ORDER,
        "n_model_combinations": int(len(combos)),
        "n_weight_vectors": int(len(weights)),
        "n_weighted_ensembles": int(len(combos) * len(weights)),
        "selected_combination": selected.to_dict(),
        "selected_stage2_weights": selected_weights,
        "selected_components": selected_components.to_dict(orient="records"),
        "internal_comparison": internal.to_dict(orient="records"),
        "external_comparison": external.to_dict(orient="records"),
        "elapsed_seconds": time.time() - start_time,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print("\n=== Selected Stage-II combination ===")
    print(selected.to_frame().T.to_string(index=False))
    print("\n=== Selected Stage-II components ===")
    print(selected_components.to_string(index=False))
    print("\n=== Internal end-to-end comparison ===")
    print(internal.to_string(index=False))
    print("\n=== External end-to-end comparison, reporting only ===")
    print(external.to_string(index=False))
    print(f"\nWrote: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
