#!/usr/bin/env python3
"""Build risk-bar reference quantiles from cascade prediction rows."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


GROUP_ORDER = ["MIA_AIS", "low_risk_invasive", "high_risk_invasive"]
GROUP_LABELS = {
    "MIA_AIS": "MIA/AIS",
    "low_risk_invasive": "Low-risk invasive",
    "high_risk_invasive": "High-risk invasive",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True, help="CSV with risk_group and end-to-end score columns.")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--score-column", default="prob_high_risk_end_to_end")
    ap.add_argument("--group-column", default="risk_group")
    ap.add_argument("--reference-cohort", default="internal_final_train_all")
    return ap.parse_args()


def quantile(values: list[float], p: float) -> float:
    if not values:
        return math.nan
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def main() -> int:
    args = parse_args()
    pred_path = Path(args.predictions).expanduser().resolve()
    out_csv = Path(args.out_csv).expanduser().resolve()
    rows = list(csv.DictReader(pred_path.open(newline="")))
    if not rows:
        raise SystemExit(f"No rows in {pred_path}")
    missing = [col for col in [args.score_column, args.group_column] if col not in rows[0]]
    if missing:
        raise SystemExit(f"{pred_path} missing columns: {missing}")

    summary: list[dict[str, str]] = []
    for group in GROUP_ORDER:
        values: list[float] = []
        for row in rows:
            if str(row.get(args.group_column) or "") != group:
                continue
            try:
                values.append(float(str(row.get(args.score_column) or "")))
            except ValueError:
                pass
        q1 = quantile(values, 0.25)
        median = quantile(values, 0.50)
        q3 = quantile(values, 0.75)
        p05 = quantile(values, 0.05)
        p95 = quantile(values, 0.95)
        summary.append(
            {
                "reference_cohort": str(args.reference_cohort),
                "risk_group": group,
                "risk_group_label": GROUP_LABELS[group],
                "n": str(len(values)),
                "p05": f"{p05:.6f}",
                "median": f"{median:.6f}",
                "q1": f"{q1:.6f}",
                "q3": f"{q3:.6f}",
                "p95": f"{p95:.6f}",
                "median_percent": f"{100 * median:.1f}" if values else "",
                "iqr_percent": f"{100 * q1:.1f}-{100 * q3:.1f}" if values else "",
                "p05_p95_percent": f"{100 * p05:.1f}-{100 * p95:.1f}" if values else "",
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    for row in summary:
        print(
            f"{row['risk_group_label']}: n={row['n']}, "
            f"median={float(row['median']):.3f}, "
            f"IQR [{float(row['q1']):.3f}, {float(row['q3']):.3f}], "
            f"5-95% [{float(row['p05']):.3f}, {float(row['p95']):.3f}]"
        )
    print(f"Wrote: {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
