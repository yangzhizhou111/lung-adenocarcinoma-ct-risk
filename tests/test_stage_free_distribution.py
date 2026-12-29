import csv
import tempfile
import unittest
from pathlib import Path

from build_public_patient_manifest import reader_smoking_label, smoking_code, smoking_from_row
from prepare_reproduction_workspace import write_patient_adapter

from validate_patch_manifest import published_risk_counts
from validate_public_patient_manifest import pathology_group


class SmokingHistoryTests(unittest.TestCase):
    def test_codes_and_reader_labels(self):
        for code, label in (("0", "Never smoker"), ("1", "Current smoker"),
                            ("2", "Former smoker"), ("", "Unknown")):
            self.assertEqual(reader_smoking_label(code), label)
            self.assertEqual(smoking_code(label), code)
            if code:
                self.assertEqual(smoking_code(int(code)), code)
                self.assertEqual(smoking_code(float(code)), code)
        self.assertEqual(reader_smoking_label("Active smoker"), "Current smoker")
        self.assertEqual(smoking_from_row(dict(Smoking=0, CigaretteSmokingHistory="Past smoker")), "0")
        self.assertEqual(smoking_from_row(dict(Smoking="2", CigaretteSmokingHistory="Current smoker")), "2")
        self.assertEqual(smoking_from_row(dict(Smoking="", CigaretteSmokingHistory="Past smoker")), "2")
        self.assertEqual(smoking_from_row({}), "")
        with self.assertRaises(ValueError):
            smoking_code("3")

    def test_patient_adapter_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "patients.csv"
            codes = ["0", "1", "2", ""]
            with manifest.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["subject_id", "split", "smoking_history"])
                for i, code in enumerate(codes):
                    writer.writerow([str(i), "external_validation", code])
            write_patient_adapter(manifest, root, set("0123"))
            with (root / "metadata/model_patient_manifest_clean_20260604.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([smoking_from_row(row) for row in rows], codes)
            self.assertEqual([row["CigaretteSmokingHistory"] for row in rows],
                             ["Never smoker", "Current smoker", "Former smoker", "Unknown"])


class RiskLabelTests(unittest.TestCase):
    def test_local_risk_mask_uses_features_not_t_category(self):
        from make_model_manifests import stage2_label_for_patient
        row = dict(MIA="0", PathologicT="T1c", path_iaslc_grade="1", InvTumorSize="1.6",
                   STAS="unknown", LVI="0", VPI="0")
        self.assertEqual(stage2_label_for_patient(row)[:3], ("0", "", ""))
        row["STAS"] = "0"
        self.assertEqual(stage2_label_for_patient(row)[:2], ("1", "0"))
        row.update(invasive_tumor_size_cm="2.1", PathologicT="T1b", STAS="")
        self.assertEqual(stage2_label_for_patient(row)[:2], ("1", "1"))

    def test_missing_feature_is_not_negative(self):
        row = dict(stage1_target='1', mucinous_histology='negative', iaslc_grade='2',
                   stas='unknown', vpi='negative', lvi='negative')
        self.assertEqual(pathology_group(row, 2.0), 'unclassifiable_invasive')
        self.assertEqual(pathology_group(row, 2.1), 'high_risk_invasive')
        self.assertEqual(pathology_group(dict(row, vpi='positive'), 2.0), 'high_risk_invasive')
        self.assertEqual(pathology_group(dict(row, stas='negative'), 2.0), 'low_risk_invasive')

    def test_locked_counts_match_current_reported_results(self):
        counts = published_risk_counts()
        self.assertEqual(counts[('external_validation', 'high_risk_invasive')], 74)
        self.assertEqual(counts[('external_validation', 'low_risk_invasive')], 62)
        self.assertEqual(counts[('external_validation', 'unclassifiable_invasive')], 54)
        self.assertEqual(sum(counts.values()), 1152)


if __name__ == '__main__':
    unittest.main()
