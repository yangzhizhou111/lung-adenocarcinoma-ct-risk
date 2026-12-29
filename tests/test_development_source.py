from __future__ import annotations

import importlib
import re
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class DevelopmentSourceTests(unittest.TestCase):
    def test_model_workflow_seed_defaults_match_lock(self) -> None:
        scripts = {
            "ensemble_stage1_emv_fmcib.py",
            "extract_stage1_tevit_allscan_features.py",
            "select_seed0625_consistent_components.py",
            "select_stage1_combo_by_oof_auc.py",
            "select_stage1_tevit_ensemble_by_oof_auc.py",
            "select_stage2_combo_by_cascade_oof_auc.py",
            "select_stage2_tevit_locked_cascade_by_oof_auc.py",
            "train_stage1_emv3dcnn_benchmark.py",
            "train_stage1_fmcib_image_finetune_recent.py",
            "train_stage1_tevit_from_allscan_features.py",
        }
        pattern = re.compile(r'add_argument\(\s*"--seed"[\s\S]{0,180}?default=20260625')
        for name in sorted(scripts):
            source = (ROOT / "scripts" / name).read_text(encoding="utf-8")
            self.assertRegex(source, pattern, name)

    def test_reporting_bootstraps_do_not_offset_seed(self) -> None:
        scripts = {
            "compute_final_locked_threshold_calibration_comparison.py",
            "select_stage2_combo_by_cascade_oof_auc.py",
        }
        prohibited = ("seed + seed_offset", "int(args.seed) + 1", "int(args.seed) + i * 10000")
        for name in sorted(scripts):
            source = (ROOT / "scripts" / name).read_text(encoding="utf-8")
            for expression in prohibited:
                self.assertNotIn(expression, source, f"{name}: {expression}")

    def test_average_precision_groups_tied_scores(self) -> None:
        target = np.asarray([1, 0], dtype=np.int64)
        probability = np.asarray([0.5, 0.5], dtype=np.float64)
        for module_name in (
            "compare_internal_model_architectures",
            "compute_final_locked_threshold_calibration_comparison",
            "ensemble_stage1_emv_fmcib",
        ):
            module = importlib.import_module(module_name)
            self.assertAlmostEqual(module.average_precision(target, probability), 0.5, msg=module_name)


if __name__ == "__main__":
    unittest.main()
