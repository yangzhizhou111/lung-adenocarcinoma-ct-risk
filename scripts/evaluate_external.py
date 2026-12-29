"""Evaluate the frozen cascade on the released external cohort without any fitting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compute_final_locked_threshold_calibration_comparison import metric_row, bootstrap_intervals
from validate_final_model_package import validate_package
from validate_patch_manifest import validate_manifest
from validate_public_patient_manifest import validate_patients

ROOT = Path(__file__).resolve().parents[1]


def endpoints(frame):
    """Choose denominators from pathology, never from predicted class or threshold."""
    invasive = frame["stage1_target"].eq(1)
    eligible = frame["stage2_eligible"].eq(1)
    composite = ~invasive | eligible
    yield "Stage I", frame.stage1_target, frame.prob_invasive
    yield "Conditional Stage II", frame.stage2_target[eligible], frame.prob_high_risk_conditional[eligible]
    yield "Composite high risk", frame.risk_group[composite].eq("high_risk_invasive"), frame.prob_high_risk_end_to_end[composite]


def summarize(frame):
    contract = json.loads((ROOT / "config/analysis.json").read_text())["evaluation"]
    results = {}
    for name, targets, probabilities in endpoints(frame):
        y = targets.to_numpy(dtype=np.int64)
        p = probabilities.to_numpy(dtype=np.float64)
        if not np.isfinite(p).all() or not np.all((p >= 0) & (p <= 1)):
            raise ValueError(f"{name}: invalid probabilities")
        threshold = contract["reporting_thresholds_internal_oof"][name]
        result = metric_row(y, p, threshold)
        ci = bootstrap_intervals(y, p, threshold=threshold, n_boot=contract["bootstrap_replicates"],
                                 seed=contract["bootstrap_seed"])
        results[name] = {**result, **ci}
        print(f"{name}: n={len(y)}, threshold={threshold:.6f}", flush=True)
        for key, label in [("auc", "AUROC"), ("sensitivity", "Sensitivity"),
                           ("specificity", "Specificity"), ("ppv", "PPV"), ("npv", "NPV"),
                           ("balanced_accuracy", "Balanced accuracy"), ("brier", "Brier"), ("nll", "NLL")]:
            print(f"  {label}: {result[key]:.3f} "
                  f"({ci[key + '_ci_low']:.3f}-{ci[key + '_ci_high']:.3f})")
    return results


def small_solid_component(frame, calipers):
    if set(frame.subject_id) != set(calipers.subject_id):
        raise ValueError("Calipers must cover exactly the external cohort")
    joined = frame.merge(calipers[["subject_id", "solid_diameter_mm"]], on="subject_id",
                         validate="one_to_one", how="left")
    mm = joined.solid_diameter_mm.to_numpy(float)
    if not np.isfinite(mm).all() or (mm < 0).any():
        raise ValueError("Expected a nonnegative solid-component measurement for every patient")
    return joined.loc[mm <= 20]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--calipers", type=Path, help="Optional separately supplied external CT measurements")
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    model = args.model_package.resolve()
    patients, scans = dataset / "patients.csv", dataset / "scans.csv"
    validate_patients(patients, scans, locked_cohort=True)
    validate_manifest(scans, dataset, verify_patches=True, locked_cohort=True)
    validate_package(model, ROOT / "reference/FinalModelLock.json")

    from run_final_model_package_inference import resolve_device, score_case
    from verify_final_model_package_predictions import build_case_payload, PROBABILITY_COLUMNS

    device = resolve_device(args.device)
    data = pd.read_csv(scans)
    external = data.loc[data.split.eq("external_validation")]
    rows = []
    for subject_id, group in external.groupby("subject_id"):
        inputs = group[["sequence_index", "patch_relpath", "relative_time_days"]]
        result = score_case(model, build_case_payload(inputs, dataset), device)
        rows.append({"subject_id": subject_id, **{key: result[key] for key in PROBABILITY_COLUMNS}})
        if len(rows) % 25 == 0:
            print(f"Scored {len(rows)} patients", flush=True)
    labels = pd.read_csv(patients)
    labels = labels.loc[labels.split.eq("external_validation")]
    scored = labels.merge(pd.DataFrame(rows), on="subject_id", how="left", validate="one_to_one")
    if len(scored) != len(rows) or scored[list(PROBABILITY_COLUMNS)].isna().any().any():
        raise ValueError("External patient and prediction inventories differ")
    summarize(scored)
    if args.calipers:
        print("Solid component <=20 mm (sensitivity analysis)")
        summarize(small_solid_component(scored, pd.read_csv(args.calipers)))


if __name__ == "__main__":
    main()
