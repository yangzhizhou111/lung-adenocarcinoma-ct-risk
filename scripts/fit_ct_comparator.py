#!/usr/bin/env python3
"""Internal five-variable CT comparator using the original folds and optimizer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import compute_final_locked_threshold_calibration_comparison as metrics

FEATURES = ["tumor_diameter_mm", "solid_diameter_mm", "ctr", "cystic", "reviewed_max_hu"]
L2 = (.001, .01, .1, 1.)


def sigmoid(value):
    return 1.0 / (1.0 + np.exp(-np.clip(value, -35, 35)))


class RidgeLogistic:
    def __init__(self, l2: float) -> None:
        self.l2 = float(l2)
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.coef: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, max_iter: int = 100, tol: float = 1e-9) -> "RidgeLogistic":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-8] = 1.0
        z = (x - self.mean) / self.scale
        design = np.column_stack([np.ones(len(z)), z])
        coef = np.zeros(design.shape[1], dtype=np.float64)
        for _ in range(max_iter):
            p = sigmoid(design @ coef)
            grad = design.T @ (p - y) / len(y)
            grad[1:] += self.l2 * coef[1:]
            curv = p * (1.0 - p)
            hess = (design.T * curv) @ design / len(y)
            hess[1:, 1:] += self.l2 * np.eye(design.shape[1] - 1)
            hess += 1e-8 * np.eye(design.shape[1])
            step = np.linalg.solve(hess, grad)
            coef -= step
            if np.max(np.abs(step)) < tol:
                break
        self.coef = coef
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.scale is None or self.coef is None:
            raise RuntimeError("Model is not fitted.")
        z = (np.asarray(x, dtype=np.float64) - self.mean) / self.scale
        return sigmoid(np.column_stack([np.ones(len(z)), z]) @ self.coef)

    def to_dict(self, feature_names: list[str]) -> dict[str, Any]:
        if self.mean is None or self.scale is None or self.coef is None:
            raise RuntimeError("Model is not fitted.")
        return {
            "l2": self.l2,
            "feature_names": feature_names,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "intercept": float(self.coef[0]),
            "coefficients": self.coef[1:].tolist(),
        }


def endpoint(frame, name):
    if name == "stage1":
        result, target = frame.copy(), "stage1_target"
    elif name == "conditional_stage2":
        result, target = frame.loc[frame.stage2_eligible.astype(int).eq(1)].copy(), "stage2_target"
    elif name == "end_to_end":
        result = frame.loc[frame.stage1_target.astype(int).eq(0) | frame.stage2_eligible.astype(int).eq(1)].copy()
        result["target"] = result.risk_group.eq("high_risk_invasive").astype(int)
        return result
    else:
        raise ValueError(name)
    result["target"] = result[target].astype(float).astype(int)
    return result


def fit_partition(train, apply, name, penalty):
    train = endpoint(train, name)
    x, y = train[FEATURES].to_numpy(float), train.target.to_numpy(int)
    if set(y) != {0, 1} or not np.isfinite(x).all():
        raise ValueError("Each training fold requires two classes and finite measurements")
    model = RidgeLogistic(penalty).fit(x, y)
    design = np.c_[np.ones(len(x)), (x - model.mean) / model.scale]
    gradient = design.T @ (model.predict(x) - y) / len(y)
    gradient[1:] += penalty * model.coef[1:]
    if not np.isfinite(model.coef).all() or np.max(np.abs(gradient)) > 1e-6:
        raise ValueError("Logistic optimizer did not converge")
    return model.predict(apply[FEATURES].to_numpy(float)), model.to_dict(FEATURES)


def fit(frame):
    frame = frame.sort_values("subject_id").reset_index(drop=True)
    if frame.subject_id.duplicated().any() or set(frame.fold.astype(int)) != set(range(5)):
        raise ValueError("Unique subjects and the five original folds are required")
    if not frame.split.eq("training_internal").all() or not np.isfinite(frame[FEATURES].to_numpy(float)).all():
        raise ValueError("Comparator fitting accepts internal finite measurements only")
    candidates = {}
    for name in ("stage1", "conditional_stage2"):
        for penalty in L2:
            probabilities = np.full(len(frame), np.nan)
            for fold in range(5):
                valid = frame.fold.astype(int).eq(fold)
                probabilities[valid], _ = fit_partition(frame.loc[~valid], frame.loc[valid], name, penalty)
            candidates[name, penalty] = probabilities

    def objective(name, p, penalty):
        subset = endpoint(frame, name)
        values = metrics.base_metrics(subset.target.to_numpy(int), np.clip(p[subset.index], 1e-7, 1-1e-7))
        return -values["auc"], values["nll"], values["brier"], -penalty

    s1 = min(L2, key=lambda value: objective("stage1", candidates["stage1", value], value))
    s2 = min(L2, key=lambda value: objective("end_to_end",
             candidates["stage1", s1] * candidates["conditional_stage2", value], value))
    scores = {"stage1": candidates["stage1", s1], "conditional_stage2": candidates["conditional_stage2", s2]}
    scores["end_to_end"] = scores["stage1"] * scores["conditional_stage2"]
    models = {"features": FEATURES, "stage1_l2": s1, "stage2_l2": s2, "folds": {}}
    for fold in range(5):
        valid = frame.fold.astype(int).eq(fold)
        models["folds"][str(fold)] = {}
        for name, penalty in (("stage1", s1), ("conditional_stage2", s2)):
            prediction, model = fit_partition(frame.loc[~valid], frame.loc[valid], name, penalty)
            np.testing.assert_allclose(prediction, scores[name][valid], rtol=0, atol=1e-12)
            models["folds"][str(fold)][name] = model
    tables = []
    for name, p in scores.items():
        subset = endpoint(frame, name)
        probability = p[subset.index]
        threshold = metrics.select_youden_threshold(subset.target.to_numpy(int), probability)[0]
        tables.append(subset[["subject_id", "fold", "target"]].assign(
            endpoint=name, probability=probability, threshold=threshold))
    return pd.concat(tables, ignore_index=True), models


def evaluate(predictions, n_boot=5000, seed=20260625):
    rows = []
    for name, frame in predictions.groupby("endpoint"):
        y, p = frame.target.to_numpy(int), frame.probability.to_numpy(float)
        threshold = float(frame.threshold.iloc[0])
        rows.append({"cohort": "internal_pooled_oof_development", "endpoint": name,
            "profile": "ct_diameters_ctr_cystic_max_hu", "n": len(y), "n_positive": int(y.sum()),
            "threshold": threshold, **metrics.base_metrics(y, p),
            **metrics.operating_metrics(y, p, threshold),
            **metrics.bootstrap_intervals(y, p, threshold, n_boot, seed)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.inputs, float_precision="round_trip")
    predictions, models = fit(frame)
    args.out.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(args.out / "predictions.csv", index=False)
    evaluate(predictions).to_csv(args.out / "metrics.csv", index=False)
    (args.out / "models.json").write_text(json.dumps(models, indent=2) + "\n")


if __name__ == "__main__":
    main()
