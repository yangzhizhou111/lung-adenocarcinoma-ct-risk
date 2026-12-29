import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from validate_patch_manifest import validate_manifest


class AnalysisOrderTests(unittest.TestCase):
    def check_rows(self, orders):
        rows = []
        for i, order in enumerate(orders):
            rows.append(dict(subject_id=f'S{i}', scan_id=f'C{i}', split='training_internal',
                fold='0', sequence_index='0', days_to_surgery='30', relative_time_days='0',
                patch_relpath=f'patches/S{i}/C{i}.npy', patch_sha256='0' * 64,
                native_spacing_x_mm='0.8', native_spacing_y_mm='0.8', native_spacing_z_mm='0.8',
                stage1_target='1', stage1_label='invasive', stage2_eligible='1',
                stage2_target='0', stage2_label='low_risk_invasive', risk_group='low_risk_invasive',
                analysis_order=str(order)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'manifest.csv'
            with path.open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            return validate_manifest(path, None, False, False)

    def test_release_order_is_allowed(self):
        self.assertEqual(self.check_rows([0, 1])['n_subjects'], 2)

    def test_duplicate_order_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unique between patients'):
            self.check_rows([0, 0])

    def test_negative_order_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            self.check_rows([-1, 0])
