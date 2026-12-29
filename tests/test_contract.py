from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "analysis.json"
LOCK = ROOT / "reference" / "FinalModelLock.json"


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.lock = json.loads(LOCK.read_text(encoding="utf-8"))

    def test_seed_and_bootstrap_contract(self) -> None:
        self.assertEqual(self.config["randomness"]["fold_construction_seed"], 20260605)
        self.assertEqual(self.config["randomness"]["training_seed"], 20260625)
        self.assertEqual(self.config["randomness"]["selection_seed"], 20260625)
        evaluation = self.config["evaluation"]
        self.assertEqual(evaluation["bootstrap_seed"], 20260625)
        self.assertEqual(evaluation["bootstrap_replicates"], 5000)
        self.assertFalse(evaluation["seed_offsets"])
        self.assertIn("tied scores", evaluation["average_precision"])

    def test_candidate_and_simplex_counts(self) -> None:
        endpoints = self.config["cross_sectional"]["endpoints"]
        self.assertEqual(endpoints, ["stage1", "stage2", "direct_high_risk"])
        cnn_candidates = 3 * 2 * len(self.config["cross_sectional"]["cnn"]["learning_rates"])
        fmcib_candidates = 2 * len(self.config["cross_sectional"]["fmcib"]["backbone_learning_rates"])
        self.assertEqual(len(endpoints) * (cnn_candidates + fmcib_candidates), 72)
        self.assertEqual(math.comb(50 + 4 - 1, 4 - 1), 23426)

    def test_model_lock_is_single_selection_authority(self) -> None:
        self.assertNotIn("locked_model", self.config)
        self.assertEqual(self.config["result_authority"]["model_lock"], "reference/FinalModelLock.json")
        self.assertEqual(self.lock["candidate_training_seed"], 20260625)
        self.assertEqual(self.lock["selection_seed"], 20260625)
        self.assertFalse(self.lock["external_used_for_selection"])
        expected_stage1 = [
            ("emv_inception__001", "large60_50_37p5_25", 0.28),
            ("emv_resnet__007", "large60_50_37p5_25", 0.16),
            ("emv_vgg__013", "large60_50_37p5_25", 0.32),
            ("fmcib__025", "small40_37p5_25_12p5", 0.24),
        ]
        expected_stage2 = [
            ("emv_inception__004", "small40_37p5_25_12p5", 0.30),
            ("emv_resnet__007", "large60_50_37p5_25", 0.32),
            ("emv_vgg__014", "large60_50_37p5_25", 0.24),
            ("fmcib__022", "small40_37p5_25_12p5", 0.14),
        ]
        for key, expected in (("stage1_components", expected_stage1), ("stage2_components", expected_stage2)):
            observed = [
                (row["candidate_id"], row["geometry"], row["ensemble_weight"])
                for row in self.lock[key]
            ]
            self.assertEqual(observed, expected)
            self.assertAlmostEqual(sum(row["ensemble_weight"] for row in self.lock[key]), 1.0)

if __name__ == "__main__":
    unittest.main()
