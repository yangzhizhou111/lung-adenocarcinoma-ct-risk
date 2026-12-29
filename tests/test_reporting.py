from pathlib import Path
import unittest

import pandas as pd

from evaluate_external import endpoints, small_solid_component
from compare_internal_model_architectures import paired_delong_p


class ReportingTests(unittest.TestCase):
    def test_delong_pairs_and_ties(self):
        y = [0, 0, 1, 1, 1]
        a = [0.1, 0.3, 0.3, 0.7, 0.9]
        b = [0.2, 0.7, 0.1, 0.4, 0.8]
        self.assertEqual(paired_delong_p(y, a, a), 1.)
        self.assertAlmostEqual(paired_delong_p(y, a, b), paired_delong_p(y, b, a))
        with self.assertRaises(ValueError):
            paired_delong_p([1, 0], [0, 1], [0, 1])

    def test_solid_component_inclusive_and_complete(self):
        frame = pd.DataFrame({"subject_id": ["a", "b", "c"]})
        measures = pd.DataFrame({"subject_id": ["b", "c", "a"], "solid_diameter_mm": [20, 21, 0]})
        self.assertEqual(small_solid_component(frame, measures).subject_id.tolist(), ["a", "b"])
        with self.assertRaises(ValueError):
            small_solid_component(frame, measures.iloc[:-1])
        with self.assertRaises(ValueError):
            small_solid_component(frame, measures.assign(solid_diameter_mm=-1))

    def test_reporting_thresholds_match_frozen_model_precision(self):
        import json
        root = Path(__file__).resolve().parents[1]
        thresholds = json.loads((root / "config/analysis.json").read_text())["evaluation"]["reporting_thresholds_internal_oof"]
        locked = json.loads((root / "reference/FinalModelLock.json").read_text())["thresholds"]
        self.assertEqual(round(thresholds["Stage I"], 6), locked["stage1_invasive"])
        self.assertEqual(round(thresholds["Composite high risk"], 6), locked["end_to_end_high_risk"])
        self.assertEqual(set(thresholds), {"Stage I", "Conditional Stage II", "Composite high risk"})

    def test_external_endpoint_denominators(self):
        frame = pd.DataFrame({
            "risk_group": ["MIA_AIS", "low_risk_invasive", "high_risk_invasive", "unclassifiable_invasive"],
            "stage1_target": [0, 1, 1, 1],
            "stage2_eligible": [0, 1, 1, 0],
            "stage2_target": [None, 0, 1, None],
            "prob_invasive": [0.1, 0.7, 0.8, 0.9],
            "prob_high_risk_conditional": [0.2, 0.3, 0.9, 0.4],
            "prob_high_risk_end_to_end": [0.02, 0.21, 0.72, 0.36],
        })
        results = [(y.tolist(), p.tolist()) for _, y, p in endpoints(frame)]
        self.assertEqual(results, [
            ([0, 1, 1, 1], [0.1, 0.7, 0.8, 0.9]),
            ([0, 1], [0.3, 0.9]),
            ([0, 0, 1], [0.02, 0.21, 0.72]),
        ])

if __name__ == "__main__":
    unittest.main()
