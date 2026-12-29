"""Single-case tests use synthetic CT data only. No trained weights are required."""
import io
import json
import re
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from ct_preprocess_patch import single_case_ui as ui


def synthetic_ct(when, slices=64, thickness=1.0, patient="Synthetic", burned=False):
    """A synthetic attenuation pattern with non-integer resampled center coordinates."""
    study, series = generate_uid(), generate_uid()
    y, x = np.ogrid[:80, :80]
    for z in range(slices):
        header = FileMetaDataset()
        header.MediaStorageSOPClassUID = CTImageStorage
        header.MediaStorageSOPInstanceUID = generate_uid()
        header.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset("", {}, file_meta=header, preamble=bytes(128))
        ds.is_little_endian, ds.is_implicit_VR = True, False
        ds.PatientID, ds.PatientName = patient, "Synthetic^Test"
        ds.StudyDate, ds.Modality = when, "CT"
        ds.StudyInstanceUID, ds.SeriesInstanceUID = study, series
        ds.SOPInstanceUID, ds.SOPClassUID = header.MediaStorageSOPInstanceUID, CTImageStorage
        ds.Rows = ds.Columns = 80
        ds.SeriesNumber, ds.InstanceNumber = 1, z + 1
        ds.SeriesDescription = "Thin Lung"
        ds.PixelSpacing = [0.9, 0.9]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0, 0, z * thickness]
        ds.SliceThickness = thickness
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.RescaleIntercept, ds.RescaleSlope = 0, 1
        ds.BurnedInAnnotation = "YES" if burned else "NO"
        mask = (x - 40)**2 + (y - 40)**2 + (z - 32)**2 < 64
        ds.PixelData = np.where(mask, 30, -800 + x + z).astype("<i2").tobytes()
        buf = io.BytesIO()
        ds.save_as(buf, write_like_original=False)
        yield buf.getvalue()


def folder(slot, **kwargs):
    return [(slot, ("slice.dcm", data, "application/dicom")) for data in synthetic_ct(**kwargs)]


class SingleCaseTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.client = TestClient(ui.build_app(self.root), base_url="http://127.0.0.1",
                                 client=("127.0.0.1", 50000))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.client.headers["X-Viewer-Session"] = self.tab()

    def tab(self):
        page = self.client.get("/").raise_for_status()
        return re.search(r'const viewerSession = "([a-f0-9]+)"', page.text).group(1)

    def test_viewer_only(self):
        page = self.client.get("/").text
        self.assertNotIn("reader_study", page)
        self.assertNotIn("case_list", page)
        self.assertIn('id="preop_scan_upload"', page)
        for route in ("reader_study/status", "browse", "meta"):
            self.assertEqual(self.client.get("/api/" + route).status_code, 404)
        self.assertEqual(self.client.post("/api/load_known_case_bundle").status_code, 404)
        self.assertEqual([r["n"] for r in ui._load_risk_bar_reference()["rows"]], [179, 191, 372])
        self.assertEqual(ui.THRESHOLDS["Composite high risk"], 0.524498324421476)

    def test_no_false_zero_or_inconsistent_score(self):
        valid = dict(status="complete", prob_invasive=0.8, prob_high_risk_conditional=0.5,
                     prob_high_risk_end_to_end=0.4)
        self.assertEqual(ui._single_score(valid), 0.4)
        for x in (None, False, float("nan"), -1, 0, 1.1):
            with self.assertRaises(ValueError):
                ui._single_score(dict(valid, prob_high_risk_end_to_end=x))
        with self.assertRaises(ValueError):
            ui._single_score(dict(valid, status="failed"))
        self.assertEqual(ui._single_score(dict(valid, prob_invasive=0, prob_high_risk_end_to_end=0)), 0)

    def test_local_access(self):
        page = self.client.get("/")
        self.assertEqual(page.headers["cache-control"], "no-store")
        self.assertIn("connect-src 'self'", page.headers["content-security-policy"])
        self.assertEqual(self.client.get("/", headers={"Host": "nonlocal.invalid"}).status_code, 400)
        remote = TestClient(self.client.app, base_url="http://127.0.0.1", client=("192.0.2.1", 50000))
        self.assertEqual(remote.get("/", headers={"X-Forwarded-For": "127.0.0.1"}).status_code, 403)
        remote.close()
        for headers in ({"X-Viewer-Session": ""}, {"X-Viewer-Session": "invented"},
                        {"Origin": "http://127.0.0.1:1234"}, {"Origin": "null"},
                        {"Sec-Fetch-Site": "cross-site"}):
            self.assertEqual(self.client.post("/api/reset_session", headers=headers).status_code, 403)
        self.assertEqual(self.client.post("/api/reset_session", headers={"Origin": "http://127.0.0.1"}).status_code, 200)

    def test_conversion_copy_excludes_identifiers_and_dates(self):
        ds = ui.pydicom.dcmread(io.BytesIO(next(synthetic_ct("20000301"))))
        ds.preamble = b"x" * 128
        ds.AcquisitionDateTime = "20000301091030"
        ds.SeriesDescription = "Thin Lung Synthetic"
        ds.ReferringPhysicianName = "Synthetic"
        ds.RequestAttributesSequence = [ui.pydicom.dataset.Dataset()]
        ds.RequestAttributesSequence[0].ScheduledProcedureStepStartDate = "20000301"
        ds.add_new(0x00110010, "LO", "Synthetic")
        ds.file_meta.SourceApplicationEntityTitle = "Synthetic"
        clean = ui._strip_headers(ds, {})
        self.assertEqual(clean.preamble, bytes(128))
        self.assertEqual(clean.PixelData, ds.PixelData)
        self.assertEqual(clean.ImagePositionPatient, ds.ImagePositionPatient)
        self.assertEqual(clean.SeriesDescription, "thin lung")
        self.assertNotIn("Synthetic", str(clean))
        self.assertNotIn("20000301", str(clean))
        self.assertNotIn(str(ds.StudyInstanceUID), str(clean))
        self.assertNotIn(str(ds.SOPInstanceUID), str(clean))
        self.assertFalse(any(e.VR in {"DA", "TM", "DT", "PN", "SQ"} or e.tag.is_private for e in clean))

    def test_interrupted_upload_and_conversion_failure(self):
        raw = next(synthetic_ct("20000301"))
        part = b'--test\r\nContent-Disposition: form-data; name="preop"; filename="../../test.dcm"\r\n\r\n'
        headers = {"Content-Type": "multipart/form-data; boundary=test"}
        reply = self.client.post("/api/prepare_case", content=part + raw + b"\r\n" + part, headers=headers)
        self.assertEqual(reply.status_code, 400)
        self.assertIn("Incomplete", reply.text)
        self.assertFalse(list(self.root.iterdir()))
        def fail(series_dir, out_dir):
            self.assertTrue(list(series_dir.glob("*.dcm")))
            out_dir.mkdir()
            (out_dir / "ct.nii.gz").touch()
            raise RuntimeError("Synthetic sensitive detail")
        with patch.object(ui, "convert_series_to_lps_nifti", side_effect=fail):
            reply = self.client.post("/api/prepare_case", files=folder("preop", when="20000301"))
        self.assertEqual(reply.status_code, 400)
        self.assertNotIn("sensitive", reply.text)
        self.assertFalse(list(self.root.iterdir()))
        self.assertFalse(ui.STATE["loaded"])
        self.client.post("/api/reset_session", headers={"X-Viewer-Session": self.tab()}).raise_for_status()

    @unittest.skipUnless(shutil.which("dcm2niix"), "DICOM conversion requires dcm2niix")
    def test_idle_expiry_and_disconnect(self):
        files = folder("preop", when="20000301")
        with patch.object(ui.Request, "is_disconnected", return_value=True):
            self.assertEqual(self.client.post("/api/prepare_case", files=files).status_code, 400)
        self.assertFalse(list(self.root.iterdir()))
        with patch.object(ui, "CASE_IDLE_SECONDS", 0.1):
            self.client.post("/api/prepare_case", files=files).raise_for_status()
            self.assertNotIn("scan_date", str(ui.STATE))
            for _ in range(100):
                if not list(self.root.iterdir()):
                    break
                time.sleep(0.01)
        self.assertFalse(list(self.root.iterdir()))
        self.assertFalse(ui.STATE["loaded"])

    def test_reject_invalid_inputs_and_clean_up(self):
        for files in (
            folder("preop", when="20000101", slices=1, burned=True),
            folder("preop", when="20000101", slices=49),
            folder("preop", when="20000101", thickness=2),
            folder("preop", when="20000101", slices=1) + folder("earlier1", when="20000202", slices=1),
            folder("preop", when="20000101", slices=1) + folder("earlier1", when="", slices=1),
            folder("preop", when="20000101", slices=1) + folder("earlier1", when="19990101", slices=1, patient="Other"),
        ):
            reply = self.client.post("/api/prepare_case", files=files)
            self.assertEqual(reply.status_code, 400)
            self.assertFalse(list(self.root.iterdir()))

    @unittest.skipUnless(shutil.which("dcm2niix"), "DICOM conversion requires dcm2niix")
    def test_serial_case(self):
        files = folder("preop", when="20000301") + folder("earlier1", when="20000201")
        loaded = self.client.post("/api/prepare_case", files=files,
                                  data={"preop_date": "2001-03-01", "earlier1_date": "2001-01-30"})
        self.assertEqual(loaded.status_code, 200, loaded.text)
        self.assertNotIn("Synthetic", loaded.text)
        self.assertNotIn("workspace_dir", loaded.text)
        self.assertFalse(list(self.root.rglob("*.dcm")))
        volumes = [p for p in self.root.rglob("*") if p.is_file()]
        self.assertEqual(len(volumes), 2)
        self.assertTrue(all(p.name in ("ct.nii", "ct.nii.gz") for p in volumes))
        markers = ("2000-03-01", "20000301", "20000201", "2001-03-01", "2001-01-30", "scan_date", "Synthetic")
        for marker in markers:
            self.assertNotIn(marker, str(ui.STATE))
            self.assertNotIn(marker, loaded.text)
            for path in volumes:
                self.assertNotIn(marker.encode(), ui.nib.load(path).header.binaryblock)
        self.assertEqual(self.client.get("/api/active_scan_volume", headers={"X-Viewer-Session": self.tab()}).status_code, 409)
        self.assertEqual(self.client.post("/api/reset_session", headers={"X-Viewer-Session": self.tab()}).status_code, 409)
        for slot in ("preop", "earlier1"):
            self.client.post("/api/set_active_slot", json={"slot_key": slot}).raise_for_status()
            self.assertEqual(self.client.post("/api/predict").status_code, 400)
            self.client.post("/api/set_center", json=dict(x=280.5, y=280, k=32)).raise_for_status()
            meta = self.client.post("/api/make_patch").raise_for_status().json()
            self.assertTrue(meta["slots"][slot]["patch_ready"])
            for plane in ("axial", "coronal", "sagittal"):
                self.assertEqual(self.client.get("/api/patch_view?plane=" + plane).status_code, 200)
        metadata = list(self.root.rglob("*.json"))
        self.assertEqual(len(metadata), 2)
        for path in metadata:
            for marker in markers:
                self.assertNotIn(marker, path.read_text())
        with patch.dict("os.environ", {ui.CASCADE_INFERENCE_CMD_ENV: "synthetic"}), patch.object(ui.subprocess, "run") as proc:
            proc.return_value.stdout = json.dumps(dict(status="complete", prob_invasive=0.8,
                prob_high_risk_conditional=0.5, prob_high_risk_end_to_end=0.4))
            output = self.client.post("/api/predict").raise_for_status().json()
            self.assertEqual(set(output), {"score", "message", "status"})
            self.assertEqual(output["score"], 0.4)
            payload = json.loads(proc.call_args.kwargs["input"])
            self.assertEqual(payload["slots"], {"preop": {"tau_days": 0}, "earlier1": {"tau_days": 30}})
            proc.return_value.stdout = '{}'
            self.assertEqual(self.client.post("/api/predict").status_code, 400)
        meta = self.client.post("/api/clear_center").raise_for_status().json()
        self.assertFalse(meta["slots"]["earlier1"]["patch_ready"])
        self.assertIsNone(meta["prediction"]["score"])
        self.client.post("/api/reset_session").raise_for_status()
        self.assertFalse(list(self.root.iterdir()))
