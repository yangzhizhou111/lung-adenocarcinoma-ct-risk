from __future__ import annotations

import asyncio
import io
import math
from contextlib import asynccontextmanager
import csv
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import threading
import uuid
from collections import OrderedDict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel
try:
    from python_multipart.multipart import MultipartParser, parse_options_header
except ImportError:  # Older python-multipart releases use the original namespace.
    from multipart.multipart import MultipartParser, parse_options_header

from ct_preprocess_patch.patches import extract_patch_from_nifti
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from ct_preprocess_patch.series_selection import (
    DEFAULT_EXCLUDE_KEYWORDS,
    PREFERRED_SERIES_TERMS,
    description_excluded,
    dcm_files,
    iop_key,
    read_header,
    select_best_series,
    summarize_series,
)


DISPLAY_SIZE = 560
PATCH_VIEW_SIZE = 320
JPEG_QUALITY = 72
SLICE_CACHE_MAX_ITEMS = 96
DEFAULT_WL = -600.0
DEFAULT_WW = 1600.0
MEDIASTINAL_WL = 40.0
MEDIASTINAL_WW = 400.0
DEFAULT_CUBE_EDGE_MM = 50.0
DEFAULT_PIXDIM = (0.78125, 0.78125, 0.78125)
DEFAULT_PATCH_SHAPE = (64, 64, 64)
THROTTLE_MS = 65
AXIAL_THRESH = 0.80
SAMPLE_SLICES = 20
DEFAULT_MIN_SLICES = 50
DEFAULT_MAX_THICKNESS_MM = 1.5
CASE_IDLE_SECONDS = 3600
MIXED_FULLSCAN_NONDOM_THRESHOLD = 10
CLIENT_VOLUME_ENABLED = str(os.environ.get("CT_UI_CLIENT_VOLUME_ENABLED", "1")).strip().lower() not in {"0", "false", "no", "off"}
REPO = Path(__file__).resolve().parents[2]
RISK_BAR_REFERENCE_CSV = REPO / "reference" / "MGHScoreReference.csv"
THRESHOLDS = json.loads((REPO / "config" / "analysis.json").read_text())["evaluation"]["reporting_thresholds_internal_oof"]
SLOT_ORDER = ("preop", "earlier1", "earlier2")
CASCADE_INFERENCE_CMD_ENV = "CT_CASCADE_INFERENCE_CMD"
CASCADE_INFERENCE_TIMEOUT_ENV = "CT_CASCADE_INFERENCE_TIMEOUT_SEC"
SLOT_LABELS = {
    "preop": "Most recent CT",
    "earlier1": "Earlier scan",
    "earlier2": "Earliest scan",
}


state_lock = threading.Lock()
STATE: dict[str, Any] = {
    "loaded": False,
    "workspace_dir": None,
    "slots": {},
    "slot_states": {},
    "active_slot_key": None,
    "session_revision": 0,
    "meta": {"loaded": False},
}
SLICE_CACHE: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()


class UploadError(ValueError):
    """Safe feedback about the upload, without raw exceptions, filenames or tags."""


def _load_risk_bar_reference() -> dict[str, Any]:
    """The score display used the final MGH model, not out-of-fold scores."""
    rows = []
    with RISK_BAR_REFERENCE_CSV.open(newline="") as stream:
        for row in csv.DictReader(stream):
            quantiles = {k: float(row[k]) for k in ("p05", "q1", "median", "q3", "p95")}
            values = list(quantiles.values())
            if (row["reference_cohort"] != "internal_final_train_all"
                    or sorted(values) != values or not all(0 <= x <= 1 for x in values)):
                raise ValueError("Invalid MGH reference distribution")
            rows.append(dict(risk_group=row["risk_group"], label=row["risk_group_label"],
                             n=int(row["n"]), **quantiles))
    if [(r["risk_group"], r["n"]) for r in rows] != [
        ("MIA_AIS", 179), ("low_risk_invasive", 191), ("high_risk_invasive", 372)
    ]:
        raise ValueError("Incomplete MGH reference groups")
    return {"rows": rows}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _blank_slot(slot_key: str) -> dict[str, Any]:
    return {
        "slot_key": slot_key,
        "label": SLOT_LABELS[slot_key],
        "scan_dir": "",
        "enabled": False,
    }


def _fresh_slots() -> dict[str, dict[str, Any]]:
    return {slot_key: _blank_slot(slot_key) for slot_key in SLOT_ORDER}


def _enabled_slot_keys(slots: dict[str, dict[str, Any]]) -> list[str]:
    return [slot_key for slot_key in SLOT_ORDER if slots.get(slot_key, {}).get("enabled")]


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def _window_hu_to_u8(img: np.ndarray, wl: float, ww: float) -> np.ndarray:
    lo = wl - ww / 2.0
    hi = wl + ww / 2.0
    x = np.clip(img, lo, hi)
    x = (x - lo) / (hi - lo + 1e-6)
    return (x * 255.0).astype(np.uint8)


def _overlay_roi_rgb(ct_u8: np.ndarray, roi_mask: np.ndarray, alpha_roi: float = 0.28) -> np.ndarray:
    rgb = np.stack([ct_u8, ct_u8, ct_u8], axis=-1).astype(np.float32)
    roi = roi_mask.astype(bool)
    highlight = np.zeros((*ct_u8.shape, 3), dtype=np.float32)
    highlight[..., 0] = 237.0
    highlight[..., 1] = 99.0
    highlight[..., 2] = 71.0
    rgb[roi] = (1.0 - alpha_roi) * rgb[roi] + alpha_roi * highlight[roi]
    return rgb.astype(np.uint8)


def _jpeg_from_rgb(rgb: np.ndarray, out_size: int) -> bytes:
    im = Image.fromarray(rgb, mode="RGB")
    if im.size != (out_size, out_size):
        im = im.resize((out_size, out_size), resample=Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def _jpeg_from_u8_square(u8: np.ndarray, out_size: int) -> bytes:
    h, w = u8.shape
    m = max(h, w)
    pad_h0 = (m - h) // 2
    pad_h1 = m - h - pad_h0
    pad_w0 = (m - w) // 2
    pad_w1 = m - w - pad_w0
    u8_sq = np.pad(u8, ((pad_h0, pad_h1), (pad_w0, pad_w1)), mode="constant", constant_values=0)
    im = Image.fromarray(u8_sq, mode="L")
    if im.size != (out_size, out_size):
        im = im.resize((out_size, out_size), resample=Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def _reset_slice_cache_unlocked() -> None:
    SLICE_CACHE.clear()


def _slice_cache_get_unlocked(key: tuple[Any, ...]) -> bytes | None:
    cached = SLICE_CACHE.get(key)
    if cached is None:
        return None
    SLICE_CACHE.move_to_end(key)
    return cached


def _slice_cache_put_unlocked(key: tuple[Any, ...], jpg_bytes: bytes) -> None:
    SLICE_CACHE[key] = jpg_bytes
    SLICE_CACHE.move_to_end(key)
    while len(SLICE_CACHE) > SLICE_CACHE_MAX_ITEMS:
        SLICE_CACHE.popitem(last=False)


def _generate_uid_map_value(uid_map: dict[str, str], source_uid: str) -> str:
    source_uid = str(source_uid or "").strip()
    if not source_uid:
        return pydicom.uid.generate_uid()
    mapped = uid_map.get(source_uid)
    if mapped:
        return mapped
    mapped = pydicom.uid.generate_uid()
    uid_map[source_uid] = mapped
    return mapped


def _strip_headers(ds: pydicom.dataset.FileDataset, uid_map: dict[str, str]) -> pydicom.dataset.FileDataset:
    """Create a minimal conversion copy, not a general DICOM deidentifier."""
    syntax = getattr(ds.file_meta, "TransferSyntaxUID", None)
    if not syntax or not syntax.is_transfer_syntax:
        raise UploadError("CT slices require a supported DICOM transfer syntax.")
    info = pydicom.dataset.FileMetaDataset()
    info.TransferSyntaxUID = syntax
    info.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
    info.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    out = pydicom.dataset.FileDataset("", {}, file_meta=info, preamble=bytes(128))
    out.is_implicit_VR = syntax.is_implicit_VR
    out.is_little_endian = syntax.is_little_endian
    out.Modality = "CT"
    out.SOPClassUID = info.MediaStorageSOPClassUID
    out.SOPInstanceUID = info.MediaStorageSOPInstanceUID
    for field in ("SeriesInstanceUID", "StudyInstanceUID", "FrameOfReferenceUID"):
        if field in ds:
            setattr(out, field, _generate_uid_map_value(uid_map, str(ds.get(field))))
    # Keep series-selection signals without copying free text into the conversion tree.
    description = str(ds.get("SeriesDescription", "")).lower().strip()
    if description_excluded(description, DEFAULT_EXCLUDE_KEYWORDS):
        out.SeriesDescription = "scout"
    elif description:
        out.SeriesDescription = " ".join(t for t in PREFERRED_SERIES_TERMS if t in description) or "CT"
    for field in (
        "SeriesNumber", "InstanceNumber", "ImagePositionPatient", "ImageOrientationPatient",
        "SliceThickness", "SpacingBetweenSlices", "PixelSpacing", "GantryDetectorTilt",
        "Rows", "Columns", "BitsAllocated", "BitsStored", "HighBit", "PixelRepresentation",
        "SamplesPerPixel", "PhotometricInterpretation", "PixelPaddingValue",
        "PixelPaddingRangeLimit", "RescaleSlope", "RescaleIntercept", "PixelData",
    ):
        if field in ds:
            out.add(ds.data_element(field))
    return out


def _scan_root_candidates(scan_dir: Path) -> list[Path]:
    roots = [scan_dir]
    ct_subdir = scan_dir / "CT"
    if ct_subdir.is_dir():
        roots.insert(0, ct_subdir)
    return roots


def discover_series_dirs(scan_dir: Path) -> tuple[Path, list[Path], str]:
    for root in _scan_root_candidates(scan_dir):
        subdirs = []
        for child in sorted(root.iterdir(), key=lambda p: p.name):
            if child.is_dir():
                try:
                    if any(grandchild.is_file() for grandchild in child.iterdir()):
                        subdirs.append(child)
                except PermissionError:
                    continue
        if subdirs:
            return root, subdirs, "series_subfolders"
        if any(child.is_file() for child in root.iterdir()):
            return root, [root], "single_series_folder"
    raise RuntimeError(
        f"Could not find a DICOM series folder under {scan_dir}. "
        "Pick either the scan folder containing series subfolders or a single series folder."
    )


def _iop_matches(a: tuple[float, ...], b: tuple[float, ...], tol: float = 1e-3) -> bool:
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def parse_dominant_iop(text: str) -> tuple[float, ...]:
    vals = [x.strip() for x in str(text or "").split(",") if x.strip()]
    if len(vals) != 6:
        raise RuntimeError(f"Unable to parse dominant IOP: {text}")
    return tuple(round(float(x), 4) for x in vals)


def axial_only_keepfiles(series_dir: Path, dom_iop_tuple: tuple[float, ...]) -> tuple[list[Path], dict[str, int]]:
    keep: list[Path] = []
    n_ct_with_iop = 0
    n_dom = 0
    for file_path in dcm_files(series_dir):
        try:
            ds = read_header(file_path)
        except Exception:
            continue
        if str(getattr(ds, "Modality", "")).strip() != "CT":
            continue
        iop = getattr(ds, "ImageOrientationPatient", None)
        if not iop or len(iop) != 6:
            continue
        key = iop_key(iop)
        n_ct_with_iop += 1
        if _iop_matches(key, dom_iop_tuple):
            n_dom += 1
            keep.append(file_path)
    n_nondom = n_ct_with_iop - n_dom
    return keep, {
        "n_ct_with_iop": int(n_ct_with_iop),
        "n_dom": int(n_dom),
        "n_nondom": int(n_nondom),
        "mixed_flag": int(n_nondom > MIXED_FULLSCAN_NONDOM_THRESHOLD),
    }


def materialize_axial_only(keep_files: list[Path], axial_dir: Path, mode: str) -> Path:
    if axial_dir.exists():
        shutil.rmtree(axial_dir)
    axial_dir.mkdir(parents=True, exist_ok=True)
    effective_mode = "symlink" if str(mode).strip().lower() == "symlink" else "copy"
    for idx, src in enumerate(keep_files, start=1):
        dst = axial_dir / f"{idx:06d}.dcm"
        if effective_mode == "symlink":
            try:
                os.symlink(str(src), str(dst))
                continue
            except OSError:
                effective_mode = "copy"
        shutil.copy2(src, dst)
    return axial_dir


def run_dcm2niix_capture(series_dir: Path, temp_outdir: Path) -> tuple[list[Path], int, str]:
    cmd = ["dcm2niix", "-b", "n", "-z", "y", "-f", "ct", "-o", str(temp_outdir), str(series_dir)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    nii_files = sorted(list(temp_outdir.glob("*.nii")) + list(temp_outdir.glob("*.nii.gz")))
    return nii_files, proc.returncode, proc.stdout + proc.stderr


def needs_gdcmconv_fallback(log_text: str) -> bool:
    text = str(log_text)
    return (
        "Unable to decode 16-bit images with Transfer Syntax" in text
        or "decompress with dcmdjpg or gdcmconv" in text
    )


def decompress_series_with_gdcmconv(series_dir: Path, temp_root: Path) -> Path:
    if shutil.which("gdcmconv") is None:
        raise UploadError("This compressed CT requires gdcmconv for conversion.")
    out_dir = temp_root / "gdcmconv_decompressed"
    out_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted([p for p in series_dir.iterdir() if p.is_file()], key=lambda p: p.name):
        dst = out_dir / src.name
        proc = subprocess.run(
            ["gdcmconv", "--raw", str(src), str(dst)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            raise UploadError("CT decompression failed.")
    return out_dir


def choose_primary_nifti(nii_files: list[Path]) -> tuple[Path | None, str]:
    if len(nii_files) == 1:
        return nii_files[0], "single_output"
    primary = [
        p
        for p in nii_files
        if "_ROI" not in p.stem
        and "_ROI" not in p.name
        and "_Eq_" not in p.stem
        and "_Eq_" not in p.name
    ]
    if len(primary) == 1:
        return primary[0], "ignored_roi_eq_derivatives"
    return None, f"expected_1_primary_nifti_found_{len(primary) if primary else len(nii_files)}"


def _write_nifti_inplace(nii_path: Path, img: nib.spatialimages.SpatialImage) -> None:
    if str(nii_path).endswith(".nii.gz"):
        tmp = nii_path.with_name(nii_path.name + ".tmp.nii.gz")
    elif str(nii_path).endswith(".nii"):
        tmp = nii_path.with_name(nii_path.name + ".tmp.nii")
    else:
        tmp = nii_path.with_name(nii_path.name + ".tmp.nii.gz")
    nib.save(img, str(tmp))
    tmp.replace(nii_path)


def _safe_axcodes(affine: np.ndarray) -> str:
    codes = nib.aff2axcodes(affine)
    return "".join(code if code is not None else "?" for code in codes)


def _salvage_4d_inplace(nii_path: Path, rel_tol: float = 1e-6, abs_tol: float = 1e-3) -> str:
    img = nib.load(str(nii_path))
    data = np.asarray(img.dataobj)
    if data.ndim != 4:
        return "not_4d"
    if data.shape[3] == 1:
        out = nib.Nifti1Image(data[..., 0], img.affine, header=img.header.copy())
        out.set_data_dtype(img.get_data_dtype())
        _write_nifti_inplace(nii_path, out)
        return "squeezed_4d_singleton"
    if data.shape[3] == 2:
        v0 = np.asarray(data[..., 0], dtype=np.float32)
        v1 = np.asarray(data[..., 1], dtype=np.float32)
        if np.allclose(v0, v1, rtol=rel_tol, atol=abs_tol, equal_nan=True):
            out = nib.Nifti1Image(v0, img.affine, header=img.header.copy())
            out.set_data_dtype(img.get_data_dtype())
            _write_nifti_inplace(nii_path, out)
            return "reduced_4d_duplicate_pair"
        return "4d_pair_nonduplicate"
    return f"4d_unsupported_t{data.shape[3]}"


def to_lps_inplace(nii_path: Path) -> tuple[bool, str, str, str]:
    img = nib.load(str(nii_path))
    if np.asarray(img.dataobj).ndim == 4:
        salvage_reason = _salvage_4d_inplace(nii_path)
        if salvage_reason in {"squeezed_4d_singleton", "reduced_4d_duplicate_pair"}:
            img = nib.load(str(nii_path))
        else:
            raise ValueError(salvage_reason)
    else:
        salvage_reason = ""

    before = _safe_axcodes(img.affine)
    if before == "LPS":
        return False, before, before, salvage_reason

    in_ornt = nib.orientations.io_orientation(img.affine)
    out_ornt = nib.orientations.axcodes2ornt(("L", "P", "S"))
    xfm = nib.orientations.ornt_transform(in_ornt, out_ornt)
    data = img.get_fdata(dtype=None)
    data2 = nib.orientations.apply_orientation(data, xfm)
    aff2 = img.affine @ nib.orientations.inv_ornt_aff(xfm, img.shape)
    out = nib.Nifti1Image(data2, aff2, header=img.header.copy())
    out.set_data_dtype(img.get_data_dtype())
    _write_nifti_inplace(nii_path, out)
    after = _safe_axcodes(nib.load(str(nii_path)).affine)
    return True, before, after, salvage_reason


def convert_series_to_lps_nifti(series_dir: Path, out_dir: Path) -> dict[str, Any]:
    if shutil.which("dcm2niix") is None:
        raise UploadError("dcm2niix is not available on PATH.")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Each input folder is already grouped by series UID. Keep only the selected
    # volume. Never retain sidecars, converter output or decompressed DICOMs.
    with tempfile.TemporaryDirectory(dir=out_dir) as temp:
        tmp = Path(temp)
        nii_files, code, log = run_dcm2niix_capture(series_dir, tmp)
        if (not nii_files or code != 0) and needs_gdcmconv_fallback(log):
            decompressed = decompress_series_with_gdcmconv(series_dir, tmp)
            retry = tmp / "retry"
            retry.mkdir()
            nii_files, code, _ = run_dcm2niix_capture(decompressed, retry)
        primary, _ = choose_primary_nifti(nii_files)
        if code != 0 or primary is None:
            raise UploadError("Could not convert the selected series into one usable CT volume.")
        canonical_ct = out_dir / ("ct.nii.gz" if primary.suffix == ".gz" else "ct.nii")
        primary.replace(canonical_ct)
    _, _, after, _ = to_lps_inplace(canonical_ct)
    if after != "LPS":
        raise UploadError("Could not establish the scan orientation.")
    img = nib.load(str(canonical_ct))
    return {
        "ct_path": str(canonical_ct),
        "spacing": [float(x) for x in img.header.get_zooms()[:3]],
        "axcodes_after": after,
    }


def voxel_spacings_from_affine(aff: np.ndarray) -> tuple[float, float, float]:
    sx = max(float(np.linalg.norm(aff[:3, 0])), 1e-6)
    sy = max(float(np.linalg.norm(aff[:3, 1])), 1e-6)
    sz = max(float(np.linalg.norm(aff[:3, 2])), 1e-6)
    return sx, sy, sz


def cube_mask_mm(
    shape_xyz: tuple[int, int, int],
    affine: np.ndarray,
    center_ijk: tuple[float, float, float],
    edge_mm: float,
) -> np.ndarray:
    xdim, ydim, zdim = shape_xyz
    ci, cj, ck = [float(x) for x in center_ijk]
    sx, sy, sz = voxel_spacings_from_affine(affine)
    half = float(edge_mm) / 2.0
    ri = int(np.ceil(half / sx))
    rj = int(np.ceil(half / sy))
    rk = int(np.ceil(half / sz))

    i0 = _clamp(int(np.floor(ci - ri)), 0, xdim - 1)
    i1 = _clamp(int(np.ceil(ci + ri)), 0, xdim - 1)
    j0 = _clamp(int(np.floor(cj - rj)), 0, ydim - 1)
    j1 = _clamp(int(np.ceil(cj + rj)), 0, ydim - 1)
    k0 = _clamp(int(np.floor(ck - rk)), 0, zdim - 1)
    k1 = _clamp(int(np.ceil(ck + rk)), 0, zdim - 1)

    out = np.zeros((xdim, ydim, zdim), dtype=np.uint8)
    out[i0:i1 + 1, j0:j1 + 1, k0:k1 + 1] = 1
    return out


def roi_slice_from_bounds(bounds: Any, shape_yx: tuple[int, int], k: int) -> np.ndarray | None:
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 6:
        return None
    i0, i1, j0, j1, k0, k1 = [int(v) for v in bounds]
    if int(k) < k0 or int(k) > k1:
        return None
    ydim, xdim = shape_yx
    i0 = _clamp(i0, 0, xdim - 1)
    i1 = _clamp(i1, 0, xdim - 1)
    j0 = _clamp(j0, 0, ydim - 1)
    j1 = _clamp(j1, 0, ydim - 1)
    if i1 < i0 or j1 < j0:
        return None
    roi2d = np.zeros((ydim, xdim), dtype=bool)
    roi2d[j0:j1 + 1, i0:i1 + 1] = True
    return roi2d


def make_patch_single_case(ct_path: Path, out_dir: Path, center_vox_ijk: tuple[float, float, float]) -> dict[str, Any]:
    # Use exactly the batch transform, including its resampled-center convention.
    return extract_patch_from_nifti(
        ct_path, out_dir / "patch", center_vox_ijk, pixdim_mm=DEFAULT_PIXDIM,
        roi_size_vox=DEFAULT_PATCH_SHAPE, intensity_mode="raw_hu", overwrite=True,
    )


def render_patch_center_view_jpeg(
    patch_path: Path,
    plane: Literal["axial", "coronal", "sagittal"],
    wl: float,
    ww: float,
    out_size: int,
) -> bytes:
    patch = np.load(str(patch_path)).astype(np.float32, copy=False)
    if patch.ndim != 4 or patch.shape[0] != 1:
        raise ValueError(f"Unexpected patch shape {patch.shape}; expected (1,H,W,D)")
    hu = patch[0]
    h, w, d = hu.shape
    ch, cw, cd = h // 2, w // 2, d // 2
    if plane == "axial":
        img2d = hu[:, :, cd]
    elif plane == "coronal":
        img2d = hu[:, cw, :]
    elif plane == "sagittal":
        img2d = hu[ch, :, :]
    else:
        raise ValueError("plane must be axial, coronal, or sagittal")
    u8 = _window_hu_to_u8(img2d, wl=float(wl), ww=float(ww))
    u8 = np.rot90(u8, k=1)
    if plane == "axial":
        u8 = np.flipud(u8)
    return _jpeg_from_u8_square(u8, out_size=out_size)


def render_slice_jpeg(k: int, wl: float, ww: float, show_roi: bool = True) -> bytes:
    with state_lock:
        if not STATE["loaded"]:
            raise RuntimeError("No CT scan is loaded yet.")
        active_slot_key = str(STATE["active_slot_key"])
        slot_state = dict(STATE["slot_states"][active_slot_key])
        slot_meta = dict(STATE["meta"]["slots"][active_slot_key])
        session_revision = int(STATE.get("session_revision", 0))
        ct_path = Path(str(slot_state["ct_path"]))
        ct_i16 = slot_state.get("ct_i16")
        viewer_lung_u8 = slot_state.get("viewer_lung_u8")
        viewer_mediastinal_u8 = slot_state.get("viewer_mediastinal_u8")
        viewer_window = dict(slot_state.get("viewer_window") or {})
        roi_bounds_ijk = slot_state.get("roi_bounds_ijk")
        roi_exists = bool(slot_state.get("roi_exists", False))
        roi = slot_state.get("roi")
        render_revision = int(slot_state.get("render_revision", 0))
        cache_key = (
            session_revision,
            active_slot_key,
            render_revision,
            int(k),
            round(float(wl), 2),
            round(float(ww), 2),
            bool(show_roi),
        )
        cached = _slice_cache_get_unlocked(cache_key)
        if cached is not None:
            return cached

    shape = slot_meta.get("shape", [])
    if len(shape) < 3:
        ct_img = nib.load(str(ct_path))
        shape = list(ct_img.shape[:3])
    _, _, zdim = (int(shape[0]), int(shape[1]), int(shape[2]))
    if not (0 <= int(k) < zdim):
        raise RuntimeError(f"Slice index k must be in 0..{zdim - 1}")

    if (
        viewer_mediastinal_u8 is not None
        and abs(float(wl) - MEDIASTINAL_WL) < 1e-6
        and abs(float(ww) - MEDIASTINAL_WW) < 1e-6
    ):
        ct_u8 = np.asarray(viewer_mediastinal_u8[:, :, int(k)], dtype=np.uint8).T
    elif (
        viewer_lung_u8 is not None
        and abs(float(viewer_window.get("wl", DEFAULT_WL)) - float(wl)) < 1e-6
        and abs(float(viewer_window.get("ww", DEFAULT_WW)) - float(ww)) < 1e-6
    ):
        ct_u8 = np.asarray(viewer_lung_u8[:, :, int(k)], dtype=np.uint8).T
    elif ct_i16 is not None:
        sl = np.asarray(ct_i16[:, :, int(k)], dtype=np.float32).T
        ct_u8 = _window_hu_to_u8(sl, wl=float(wl), ww=float(ww))
    else:
        ct_img = nib.load(str(ct_path))
        sl = np.asarray(ct_img.dataobj[:, :, int(k)], dtype=np.float32).T
        ct_u8 = _window_hu_to_u8(sl, wl=float(wl), ww=float(ww))
    if bool(show_roi) and roi_exists and roi is not None:
        roi2d = (roi[:, :, int(k)] > 0).T
        rgb = _overlay_roi_rgb(ct_u8, roi2d)
    elif bool(show_roi) and roi_exists and roi_bounds_ijk is not None:
        roi2d = roi_slice_from_bounds(roi_bounds_ijk, ct_u8.shape, int(k))
        rgb = _overlay_roi_rgb(ct_u8, roi2d) if roi2d is not None else np.stack([ct_u8, ct_u8, ct_u8], axis=-1).astype(np.uint8)
    else:
        rgb = np.stack([ct_u8, ct_u8, ct_u8], axis=-1).astype(np.uint8)
    jpg_bytes = _jpeg_from_rgb(rgb, out_size=DISPLAY_SIZE)
    with state_lock:
        if (
            STATE.get("loaded")
            and str(STATE.get("active_slot_key")) == active_slot_key
            and int(STATE.get("session_revision", 0)) == session_revision
        ):
            current_slot_state = STATE["slot_states"].get(active_slot_key, {})
            if int(current_slot_state.get("render_revision", 0)) == render_revision:
                _slice_cache_put_unlocked(cache_key, jpg_bytes)
    return jpg_bytes


def _build_public_meta() -> dict[str, Any]:
    """Return only viewer state; never return paths, headers or intermediate model scores."""
    with state_lock:
        m = STATE["meta"]
        if not STATE["loaded"]:
            return {"loaded": False, "slots": {}}
        fields = ("loaded", "active_slot_key", "active_slot_label", "enabled_slot_keys", "shape",
                  "spacing", "viewer", "center_vox_ijk", "roi_exists", "patch_ready", "prediction")
        result = {key: m[key] for key in fields}
        result["slots"] = {k: {field: m["slots"][k][field] for field in
                              ("label", "current_k", "shape", "patch_ready", "spacing")}
                           for k in m["enabled_slot_keys"]}
        return result


def _clear_runtime_state_unlocked() -> None:
    STATE["loaded"] = False
    STATE["workspace_dir"] = None
    STATE["slots"] = _fresh_slots()
    STATE["slot_states"] = {}
    STATE["active_slot_key"] = None
    STATE["session_revision"] = int(STATE.get("session_revision", 0)) + 1
    STATE["meta"] = {"loaded": False}
    _reset_slice_cache_unlocked()


def reset_runtime_session() -> dict[str, Any]:
    with state_lock:
        _clear_runtime_state_unlocked()
    return _build_public_meta()


def _slot_patch_preview(slot_key: str, enabled_slot_keys: list[str]) -> dict[str, Any]:
    return {
        "scan_number": enabled_slot_keys.index(slot_key) + 1 if slot_key in enabled_slot_keys else None,
        "scan_count": len(enabled_slot_keys),
        "is_first": bool(enabled_slot_keys and enabled_slot_keys[0] == slot_key),
        "is_last": bool(enabled_slot_keys and enabled_slot_keys[-1] == slot_key),
    }


def _longitudinal_prediction_default(message: str = "Generate a patch for each scan, then run prediction.") -> dict[str, Any]:
    return {"status": "not_run", "message": message, "score": None}


def _single_score(raw: dict[str, Any]) -> float:
    """Reject partial, invalid or inconsistent responses rather than displaying a zero."""
    if raw.get("status") != "complete":
        raise ValueError("No completed inference")
    scores = [raw.get(k) for k in ("prob_invasive", "prob_high_risk_conditional", "prob_high_risk_end_to_end")]
    if not all(type(x) in (float, int) and 0 <= x <= 1 for x in scores):
        raise ValueError("Invalid probability")
    if not math.isclose(scores[0] * scores[1], scores[2], abs_tol=1e-9):
        raise ValueError("Inconsistent cascade result")
    return float(scores[2])


def _predict_longitudinal(patches: dict[str, str], meta: dict[str, Any]) -> dict[str, Any]:
    command = os.environ.get(CASCADE_INFERENCE_CMD_ENV, "").strip()
    if not command:
        raise RuntimeError("Start the app with workflow 08 and the validated model package.")
    payload = {
        "enabled_slot_keys": list(patches),
        "patch_paths_by_scan": patches,
        "slots": {k: {"tau_days": meta["slots"][k]["distance_days"]} for k in patches},
    }
    try:
        proc = subprocess.run(
            shlex.split(command), input=json.dumps(payload), capture_output=True, text=True,
            timeout=int(os.environ.get(CASCADE_INFERENCE_TIMEOUT_ENV, "300")), check=True,
        )
        score = _single_score(json.loads(proc.stdout))
    except (subprocess.SubprocessError, OSError, ValueError, AttributeError) as exc:
        raise RuntimeError("Prediction failed. Check the local model package and available memory.") from exc
    return {"status": "complete", "message": "Prediction complete.", "score": score}


def _apply_active_slot_meta_unlocked(slot_key: str) -> None:
    slot_meta = STATE["meta"]["slots"][slot_key]
    enabled_slot_keys = list(STATE["meta"].get("enabled_slot_keys", []))
    preview = _slot_patch_preview(slot_key, enabled_slot_keys)
    STATE["active_slot_key"] = slot_key
    STATE["meta"]["active_slot_key"] = slot_key
    STATE["meta"]["active_slot_label"] = slot_meta.get("label", slot_key)
    STATE["meta"]["active_slot_index"] = preview["scan_number"]
    STATE["meta"]["scan_count"] = preview["scan_count"]
    STATE["meta"]["center_vox_ijk"] = slot_meta.get("center_vox_ijk")
    STATE["meta"]["roi_exists"] = bool(slot_meta.get("roi_exists", False))
    STATE["meta"]["roi_path"] = slot_meta.get("roi_path", "")
    STATE["meta"]["patch_ready"] = bool(slot_meta.get("patch_ready", False))
    STATE["meta"]["patch_path"] = slot_meta.get("patch_path", "")
    STATE["meta"]["patch_meta_path"] = slot_meta.get("patch_meta_path", "")
    STATE["meta"]["shape"] = slot_meta.get("shape", [])
    STATE["meta"]["spacing"] = slot_meta.get("spacing", [])
    STATE["meta"]["viewer"] = {
        "display_size": DISPLAY_SIZE,
        "default_wl": DEFAULT_WL,
        "default_ww": DEFAULT_WW,
        "current_k": int(slot_meta.get("current_k", 0)),
        "z_slices": int(slot_meta.get("shape", [0, 0, 0])[2]) if len(slot_meta.get("shape", [])) >= 3 else 0,
        **preview,
    }


def set_active_slot(slot_key: str) -> dict[str, Any]:
    with state_lock:
        if not STATE["loaded"]:
            raise RuntimeError("Load the scans first.")
        if slot_key not in STATE["slot_states"]:
            raise RuntimeError(f"Scan slot is not available: {slot_key}")
        _apply_active_slot_meta_unlocked(slot_key)
    return _build_public_meta()


def _prepare_slot(
    slot_key: str,
    slot_payload: dict[str, Any],
    workspace_dir: Path,
    relax_thickness_mm: float,
    min_slices: int,
    link_mode: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    scan_dir = Path(str(slot_payload["scan_dir"])).expanduser().resolve()
    if not scan_dir.is_dir():
        raise RuntimeError(f"{slot_payload['label']} folder is not a directory: {scan_dir}")

    slot_workspace = workspace_dir / slot_key
    series_root, series_dirs, series_layout = discover_series_dirs(scan_dir)
    series_rows: list[dict[str, Any]] = []
    for series_dir in series_dirs:
        summary = summarize_series(
            series_dir=series_dir,
            sample_n=SAMPLE_SLICES,
            axial_thresh=AXIAL_THRESH,
            exclude_keywords=DEFAULT_EXCLUDE_KEYWORDS,
        )
        series_rows.append(summary)

    series_df = pd.DataFrame(series_rows)
    best, reason = select_best_series(
        series_df=series_df,
        max_thickness_mm=float(relax_thickness_mm),
        min_slices=int(min_slices),
    )
    if best is None:
        raise UploadError(f"No eligible axial CT series was found for {slot_payload['label']}. Selection reason: {reason}.")

    dominant_iop = parse_dominant_iop(str(best["dominant_iop"]))
    keep_files, mix = axial_only_keepfiles(Path(str(best["series_dir"])), dominant_iop)
    if len(keep_files) < min_slices:
        raise UploadError("The selected series has fewer than 50 usable axial slices.")

    axial_dir = materialize_axial_only(
        keep_files=keep_files,
        axial_dir=slot_workspace / "selected_axial_dicom",
        mode=link_mode,
    )
    nifti_meta = convert_series_to_lps_nifti(series_dir=axial_dir, out_dir=slot_workspace / "nifti")
    ct_img = nib.load(nifti_meta["ct_path"])
    shape = list(ct_img.shape)
    if len(shape) != 3 or shape[2] < min_slices:
        raise UploadError("A single axial CT volume with at least 50 slices is required.")
    mid_k = shape[2] // 2

    slot_meta = {
        **slot_payload,
        "series_root": str(series_root),
        "series_layout": series_layout,
        "selected_series_name": str(best["series_name"]),
        "selected_series_dir": str(best["series_dir"]),
        "selected_series_description": str(best.get("series_description", "")),
        "selected_series_thickness_mm": str(best.get("dominant_thickness_mm", "")),
        "selected_series_axial_score": float(pd.to_numeric(best.get("axial_score", 0.0), errors="coerce") or 0.0),
        "selected_series_reason": reason,
        "axial_only_kept_slices": int(len(keep_files)),
        "mixed_flag": bool(mix["mixed_flag"]),
        "ct_path": str(nifti_meta["ct_path"]),
        "shape": shape,
        "spacing": nifti_meta["spacing"],
        "axcodes_after": nifti_meta["axcodes_after"],
        "current_k": mid_k,
        "center_vox_ijk": None,
        "roi_exists": False,
        "roi_path": "",
        "roi_edge_mm": DEFAULT_CUBE_EDGE_MM,
        "patch_ready": False,
        "patch_path": "",
        "patch_meta_path": "",
        "prediction_ready": False,
        "prediction": _longitudinal_prediction_default(),
    }
    slot_state = {
        "ct_path": str(nifti_meta["ct_path"]),
        "render_revision": 0,
        "center_vox_ijk": None,
        "roi": None,
        "roi_bytes": None,
        "roi_bytes_revision": -1,
        "roi_exists": False,
        "patch_exists": False,
        "patch_path": None,
        "patch_meta_path": None,
        "prediction_ready": False,
        "prediction": _longitudinal_prediction_default(),
    }
    return slot_meta, slot_state


def _set_distances(slots: dict[str, dict[str, Any]]) -> None:
    keys = _enabled_slot_keys(slots)
    raw = {k: slot.pop("scan_date", "") for k, slot in slots.items()}
    if not keys or keys[0] != "preop":
        raise UploadError("Choose the most recent CT first.")
    slots["preop"]["distance_days"] = 0
    if len(keys) == 1:
        return
    try:
        dates = [date.fromisoformat(raw[k]) for k in keys]
    except ValueError as exc:
        raise UploadError("Enter each scan date when using serial CT scans.") from exc
    if any(a <= b for a, b in zip(dates, dates[1:])):
        raise UploadError("Choose distinct CT scans in order from most recent to earliest.")
    for key, when in zip(keys, dates):
        slots[key]["distance_days"] = (dates[0] - when).days


class _CaseUpload:
    """Parse one multipart slice at a time, without spooling raw uploads to disk."""

    def __init__(self, staging: Path):
        self.staging = staging
        self.dates = {k: set() for k in SLOT_ORDER}
        self.manual_dates: dict[str, str] = {}
        self.patient_ids: set[str] = set()
        self.studies: dict[str, str] = {}
        self.instances: set[str] = set()
        self.series: dict[str, int] = {}
        self.uid_map: dict[str, str] = {}
        self.count = 0
        self.supplied: set[str] = set()
        self.complete = False

    def on_part_begin(self):
        self.count += 1
        if self.count > 20003:
            raise UploadError("Select only the CT series needed for prediction.")
        self.field = bytearray()
        self.value = bytearray()
        self.disposition = b""
        self.header_size = 0
        self.body = bytearray()

    def on_part_data(self, data, start, end):
        if len(self.body) + end - start > self.limit:
            raise UploadError("Expected single-frame CT slices no larger than 16 MiB each.")
        self.body.extend(data[start:end])

    def on_header_field(self, data, start, end):
        self.header_size += end - start
        if self.header_size > 8192:
            raise UploadError("Invalid upload header.")
        self.field.extend(data[start:end])

    def on_header_value(self, data, start, end):
        self.header_size += end - start
        if self.header_size > 8192:
            raise UploadError("Invalid upload header.")
        self.value.extend(data[start:end])

    def on_header_end(self):
        if self.field.lower() == b"content-disposition":
            self.disposition = bytes(self.value)
        self.field.clear()
        self.value.clear()

    def on_headers_finished(self):
        # The field name is the only multipart metadata used. File names never
        # become filesystem paths, even when the browser selected a directory.
        _, options = parse_options_header(self.disposition)
        self.key = options.get(b"name", b"").decode("ascii")
        if self.key in SLOT_ORDER and b"filename" in options:
            self.limit = 16 * 1024 * 1024
            self.supplied.add(self.key)
        elif self.key in {k + "_date" for k in SLOT_ORDER} and b"filename" not in options:
            self.limit = 10
        else:
            raise UploadError("Unexpected field in the CT upload.")

    def on_part_end(self):
        if self.key.endswith("_date"):
            self.manual_dates[self.key[:-5]] = self.body.decode("ascii").strip()
        else:
            self._stage_slice(self.key, io.BytesIO(self.body))
        self.body.clear()

    def on_end(self):
        self.complete = True

    def _stage_slice(self, key: str, stream: io.BytesIO):
        ds = pydicom.dcmread(stream, force=True)
        if getattr(ds, "Modality", "") != "CT" or "PixelData" not in ds:
            return
        if str(ds.get("BurnedInAnnotation", "")).strip().upper() == "YES":
            raise UploadError("CT contains burned-in annotations. Select a clean export.")
        if (int(ds.get("NumberOfFrames", 1)) != 1
                or ds.get("SOPClassUID") != pydicom.uid.CTImageStorage
                or ds.get("PhotometricInterpretation") != "MONOCHROME2"):
            raise UploadError("Use conventional single-frame monochrome CT DICOM series.")
        if ds.get("PatientID"):
            self.patient_ids.add(str(ds.PatientID))
        if len(self.patient_ids) > 1:
            raise UploadError("Use CT scans from one patient only.")
        study, uid, instance = (str(ds.get(name) or "") for name in
                                ("StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID"))
        if not (study and uid and instance):
            raise UploadError("Missing DICOM study, series or instance UID.")
        if self.studies.setdefault(key, study) != study or len(set(self.studies.values())) != len(self.studies):
            raise UploadError("Use one distinct CT study per folder.")
        if instance in self.instances:
            return
        self.instances.add(instance)
        if ds.get("StudyDate"):
            self.dates[key].add(str(ds.StudyDate))
        index = self.series.setdefault(uid, len(self.series))
        folder = self.staging / key / f"series_{index:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        cleaned = _strip_headers(ds, self.uid_map)
        cleaned.save_as(str(folder / f"{len(self.instances):06d}.dcm"), write_like_original=False)

    def slots(self):
        if not self.complete:
            raise UploadError("Incomplete CT transfer. Reselect your scans.")
        slots = _fresh_slots()
        for key in SLOT_ORDER:
            directory = self.staging / key
            if not directory.exists():
                if key in self.supplied:
                    raise UploadError("No distinct readable CT images in a selected folder.")
                continue
            when = self.manual_dates.get(key)
            if not when and len(self.dates[key]) == 1:
                try:
                    when = datetime.strptime(self.dates[key].pop(), "%Y%m%d").date().isoformat()
                except ValueError:
                    pass
            slots[key].update(enabled=True, scan_dir=str(directory), scan_date=when or "")
        _set_distances(slots)
        return slots


async def _receive_scans(request: Request, staging: Path):
    media, options = parse_options_header(request.headers.get("content-type", ""))
    boundary = options.get(b"boundary", b"")
    if media != b"multipart/form-data" or not 1 <= len(boundary) <= 70:
        raise UploadError("Expected a DICOM folder upload.")
    upload = _CaseUpload(staging)
    callbacks = {k: getattr(upload, k) for k in vars(_CaseUpload) if k.startswith("on_")}
    parser = MultipartParser(boundary, callbacks)
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > 8 * 1024**3:
            raise UploadError("Select CT series totaling no more than 8 GiB.")
        if chunk:
            await run_in_threadpool(parser.write, chunk)
    parser.finalize()
    return upload.slots()


def prepare_single_case(workspace_dir: Path, slots: dict[str, dict[str, Any]]) -> dict[str, Any]:
    workspace_dir = workspace_dir.expanduser().resolve()
    workspace_dir.mkdir(parents=True, exist_ok=True)
    enabled_slot_keys = _enabled_slot_keys(slots)
    if not enabled_slot_keys:
        raise RuntimeError("At least one scan folder is required.")

    slots_out = {slot_key: dict(slot_payload) for slot_key, slot_payload in slots.items()}
    slot_states: dict[str, dict[str, Any]] = {}
    for slot_key in enabled_slot_keys:
        slot_meta, slot_state = _prepare_slot(
            slot_key=slot_key,
            slot_payload=slots[slot_key],
            workspace_dir=workspace_dir,
            relax_thickness_mm=DEFAULT_MAX_THICKNESS_MM,
            min_slices=DEFAULT_MIN_SLICES,
            link_mode="symlink",
        )
        shutil.rmtree(workspace_dir / slot_key / "selected_axial_dicom")
        slot_meta.update(_slot_patch_preview(slot_key, enabled_slot_keys))
        slots_out[slot_key].update(slot_meta)
        slot_states[slot_key] = slot_state

    active_slot_key = enabled_slot_keys[0]
    active_slot = slots_out[active_slot_key]

    meta = {
        "loaded": True,
        "created_at": _now_iso(),
        "slots": slots_out,
        "enabled_slot_keys": enabled_slot_keys,
        "active_slot_key": active_slot_key,
        "active_slot_label": active_slot.get("label", active_slot_key),
        "active_slot_index": 1,
        "scan_count": len(enabled_slot_keys),
        "shape": active_slot.get("shape", []),
        "spacing": active_slot.get("spacing", []),
        "axcodes_after": active_slot.get("axcodes_after", ""),
        "viewer": {
            "display_size": DISPLAY_SIZE,
            "default_wl": DEFAULT_WL,
            "default_ww": DEFAULT_WW,
            "current_k": int(active_slot.get("current_k", 0)),
            "z_slices": int(active_slot.get("shape", [0, 0, 0])[2]) if len(active_slot.get("shape", [])) >= 3 else 0,
            "scan_number": 1,
            "scan_count": len(enabled_slot_keys),
            "is_first": True,
            "is_last": len(enabled_slot_keys) == 1,
        },
        "center_vox_ijk": None,
        "roi_exists": False,
        "roi_path": "",
        "roi_edge_mm": DEFAULT_CUBE_EDGE_MM,
        "patch_ready": False,
        "patch_path": "",
        "patch_meta_path": "",
        "prediction_ready": False,
        "prediction": _longitudinal_prediction_default(),
    }

    with state_lock:
        STATE["session_revision"] = int(STATE.get("session_revision", 0)) + 1
        STATE["loaded"] = True
        STATE["workspace_dir"] = str(workspace_dir)
        STATE["slots"] = slots_out
        STATE["slot_states"] = slot_states
        STATE["active_slot_key"] = active_slot_key
        STATE["meta"] = meta
        _reset_slice_cache_unlocked()
        _apply_active_slot_meta_unlocked(active_slot_key)

    return _build_public_meta()


def set_center_from_canvas(x: float, y: float, k: int) -> dict[str, Any]:
    with state_lock:
        if not STATE["loaded"]:
            raise RuntimeError("Load the scans first.")
        active_slot_key = str(STATE["active_slot_key"])
        slot_state = STATE["slot_states"][active_slot_key]
        slot_meta = STATE["meta"]["slots"][active_slot_key]
        ct_path = Path(str(slot_state["ct_path"]))
        workspace_dir = Path(str(STATE["workspace_dir"]))

    ct_img = nib.load(str(ct_path))
    xdim, ydim, zdim = (int(ct_img.shape[0]), int(ct_img.shape[1]), int(ct_img.shape[2]))
    if not (0 <= int(k) < zdim):
        raise RuntimeError(f"Slice index k must be in 0..{zdim - 1}")
    if not (0 <= x <= DISPLAY_SIZE and 0 <= y <= DISPLAY_SIZE):
        raise ValueError("Choose a location within the scan.")
    # Retain subvoxel precision when converting the zoomed canvas click to native space.
    center = [min(x * xdim / DISPLAY_SIZE, xdim - 1), min(y * ydim / DISPLAY_SIZE, ydim - 1), float(k)]
    roi = cube_mask_mm((xdim, ydim, zdim), ct_img.affine, tuple(center), DEFAULT_CUBE_EDGE_MM)
    roi_path = workspace_dir / active_slot_key / "review" / "roi_cube50mm_mask.nii.gz"
    roi_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(roi.astype(np.uint8), ct_img.affine, header=ct_img.header), str(roi_path))

    with state_lock:
        slot_state = STATE["slot_states"][active_slot_key]
        slot_meta = STATE["meta"]["slots"][active_slot_key]
        slot_state["center_vox_ijk"] = center
        slot_state["roi"] = roi.astype(np.uint8)
        slot_state["roi_bytes"] = None
        slot_state["roi_bytes_revision"] = -1
        slot_state["roi_exists"] = True
        slot_state["render_revision"] = int(slot_state.get("render_revision", 0)) + 1
        slot_state["patch_exists"] = False
        slot_state["patch_path"] = None
        slot_state["patch_meta_path"] = None
        slot_meta["center_vox_ijk"] = center
        slot_meta["roi_exists"] = True
        slot_meta["roi_path"] = str(roi_path)
        slot_meta["roi_edge_mm"] = DEFAULT_CUBE_EDGE_MM
        slot_meta["patch_ready"] = False
        slot_meta["patch_path"] = ""
        slot_meta["patch_meta_path"] = ""
        STATE["meta"]["prediction_ready"] = False
        STATE["meta"]["prediction"] = _longitudinal_prediction_default()
        slot_meta["current_k"] = int(k)
        _reset_slice_cache_unlocked()
        _apply_active_slot_meta_unlocked(active_slot_key)

    return _build_public_meta()


def clear_center_and_patch() -> dict[str, Any]:
    with state_lock:
        if not STATE["loaded"]:
            raise RuntimeError("Load the scans first.")
        active_slot_key = str(STATE["active_slot_key"])
        workspace_dir = Path(str(STATE["workspace_dir"]))
        slot_state = STATE["slot_states"][active_slot_key]
        slot_meta = STATE["meta"]["slots"][active_slot_key]
        slot_state["center_vox_ijk"] = None
        slot_state["roi"] = None
        slot_state["roi_bytes"] = None
        slot_state["roi_bytes_revision"] = -1
        slot_state["roi_exists"] = False
        slot_state["render_revision"] = int(slot_state.get("render_revision", 0)) + 1
        slot_state["patch_exists"] = False
        slot_state["patch_path"] = None
        slot_state["patch_meta_path"] = None
        slot_meta["center_vox_ijk"] = None
        slot_meta["roi_exists"] = False
        slot_meta["roi_path"] = ""
        slot_meta["patch_ready"] = False
        slot_meta["patch_path"] = ""
        slot_meta["patch_meta_path"] = ""
        STATE["meta"]["prediction_ready"] = False
        STATE["meta"]["prediction"] = _longitudinal_prediction_default()
        _reset_slice_cache_unlocked()
        _apply_active_slot_meta_unlocked(active_slot_key)

    roi_path = workspace_dir / active_slot_key / "review" / "roi_cube50mm_mask.nii.gz"
    if roi_path.exists():
        roi_path.unlink()
    return _build_public_meta()


def make_patch_from_state() -> dict[str, Any]:
    with state_lock:
        if not STATE["loaded"]:
            raise RuntimeError("Load the scans first.")
        active_slot_key = str(STATE["active_slot_key"])
        slot_state = STATE["slot_states"][active_slot_key]
        if slot_state["center_vox_ijk"] is None:
            raise RuntimeError("Select the tumor seed first.")
        ct_path = Path(str(slot_state["ct_path"]))
        workspace_dir = Path(str(STATE["workspace_dir"]))
        center = tuple(float(x) for x in slot_state["center_vox_ijk"])

    res = make_patch_single_case(
        ct_path=ct_path,
        out_dir=workspace_dir / active_slot_key,
        center_vox_ijk=center,
    )

    with state_lock:
        slot_state = STATE["slot_states"][active_slot_key]
        slot_meta = STATE["meta"]["slots"][active_slot_key]
        slot_state["patch_exists"] = True
        slot_state["patch_path"] = res["patch_path"]
        slot_state["patch_meta_path"] = res["meta_path"]
        slot_meta["patch_ready"] = True
        slot_meta["patch_path"] = res["patch_path"]
        slot_meta["patch_meta_path"] = res["meta_path"]
        STATE["meta"]["prediction_ready"] = False
        STATE["meta"]["prediction"] = _longitudinal_prediction_default(
            "Patch ready for the current scan. Generate patches for all loaded scans, then run prediction."
        )
        _apply_active_slot_meta_unlocked(active_slot_key)

    return _build_public_meta()


def predict_from_state() -> dict[str, Any]:
    with state_lock:
        if not STATE["loaded"]:
            raise RuntimeError("Load the scans first.")
        enabled_slot_keys = list(STATE["meta"].get("enabled_slot_keys", []))
        missing_labels: list[str] = []
        patch_paths_by_scan: dict[str, str] = {}
        for slot_key in enabled_slot_keys:
            slot_state = STATE["slot_states"][slot_key]
            slot_meta = STATE["meta"]["slots"][slot_key]
            if not slot_state.get("patch_exists") or not slot_state.get("patch_path"):
                missing_labels.append(str(slot_meta.get("label", slot_key)))
                continue
            patch_paths_by_scan[slot_key] = str(slot_state["patch_path"])
        STATE["meta"]["prediction"] = _longitudinal_prediction_default()
        STATE["meta"]["prediction_ready"] = False
        meta_snapshot = {"slots": {k: {"distance_days": STATE["meta"]["slots"][k]["distance_days"]}
                                   for k in enabled_slot_keys}}

    if missing_labels:
        missing_text = ", ".join(missing_labels)
        raise RuntimeError(
            f"Prediction requires patches for all loaded scans. Missing patch for: {missing_text}."
        )

    prediction = _predict_longitudinal(patch_paths_by_scan, meta_snapshot)

    with state_lock:
        STATE["meta"]["prediction_ready"] = True
        STATE["meta"]["prediction"] = prediction
    return prediction


class SetCenterReq(BaseModel):
    x: float
    y: float
    k: int


class SetActiveSlotReq(BaseModel):
    slot_key: str


def build_app(default_workspace_dir: Path | None = None) -> FastAPI:
    root = default_workspace_dir or (Path.home() / ".lungct" / "single_case_ui")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    session: tempfile.TemporaryDirectory | None = None
    owner = ""
    expiry: asyncio.TimerHandle | None = None
    tabs: OrderedDict[str, None] = OrderedDict()
    access = asyncio.Lock()

    def reset() -> None:
        nonlocal session, owner, expiry
        if expiry:
            expiry.cancel()
            expiry = None
        reset_runtime_session()
        if session is not None:
            session.cleanup()
        session = None
        owner = ""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            reset()

    app = FastAPI(title="CT Single-Case Patch Review", lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def single_user(request: Request, call_next):
        nonlocal expiry
        if not request.client or request.client.host not in {"127.0.0.1", "::1"}:
            return Response(status_code=403)
        origin = request.headers.get("origin")
        if origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}":
            return Response(status_code=403)
        # Do not let another tab replace a case during a long conversion or prediction.
        if request.url.path.startswith("/api/"):
            token = request.headers.get("X-Viewer-Session", "")
            if (not token or (token != owner and token not in tabs)
                    or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"):
                return Response(status_code=403)
            async with access:
                if owner and token != owner:
                    return JSONResponse({"detail": "Close the active case in the original tab first."}, status_code=409)
                if expiry:
                    expiry.cancel()
                try:
                    response = await call_next(request)
                finally:
                    if owner:
                        expiry = asyncio.get_running_loop().call_later(CASE_IDLE_SECONDS, reset)
        else:
            response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "connect-src 'self'; img-src 'self' blob: data:; form-action 'none'; frame-ancestors 'none'"
        )
        return response

    @app.get("/favicon.ico")
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        return JSONResponse({"ok": True})

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html = HTML_TEMPLATE
        html = html.replace("__DISPLAY_SIZE__", str(DISPLAY_SIZE))
        html = html.replace("__PATCH_VIEW_SIZE__", str(PATCH_VIEW_SIZE))
        html = html.replace("__DEFAULT_WL__", str(DEFAULT_WL))
        html = html.replace("__DEFAULT_WW__", str(DEFAULT_WW))
        html = html.replace("__THROTTLE_MS__", str(THROTTLE_MS))
        html = html.replace("__IDLE_MS__", str(int(CASE_IDLE_SECONDS * 1000)))
        token = uuid.uuid4().hex
        tabs[token] = None
        if len(tabs) > 32:
            tabs.popitem(last=False)
        html = html.replace("__SESSION__", token)
        html = html.replace("__THRESHOLD__", str(THRESHOLDS["Composite high risk"]))
        html = html.replace("__TRAINING_SCORE_REFERENCE__", json.dumps(_load_risk_bar_reference()))
        return HTMLResponse(html)

    @app.post("/api/reset_session")
    async def api_reset_session() -> JSONResponse:
        reset()
        return JSONResponse({"loaded": False})

    @app.post("/api/prepare_case")
    async def api_prepare_case(request: Request) -> JSONResponse:
        nonlocal session, owner
        reset()
        ready = False
        try:
            owner = request.headers["X-Viewer-Session"]
            session = tempfile.TemporaryDirectory(prefix="ct-", dir=root)
            workspace = Path(session.name)
            with tempfile.TemporaryDirectory(dir=workspace) as staging:
                slots = await _receive_scans(request, Path(staging))
                meta = await run_in_threadpool(prepare_single_case, workspace, slots)
            if await request.is_disconnected():
                raise UploadError("The upload was interrupted.")
            response = JSONResponse(meta)
            ready = True
            return response
        except Exception as exc:
            message = str(exc) if isinstance(exc, UploadError) else "Unable to read CT. Check the DICOM export."
            raise HTTPException(400, message) from exc
        finally:
            if not ready:
                reset()

    @app.post("/api/set_center")
    def api_set_center(req: SetCenterReq) -> JSONResponse:
        try:
            return JSONResponse(set_center_from_canvas(x=req.x, y=req.y, k=req.k))
        except Exception as exc:
            raise HTTPException(400, "Could not mark the center. Select a location on the active scan.") from exc

    @app.post("/api/set_active_slot")
    def api_set_active_slot(req: SetActiveSlotReq) -> JSONResponse:
        try:
            return JSONResponse(set_active_slot(slot_key=str(req.slot_key)))
        except Exception as exc:
            raise HTTPException(400, "Select a loaded scan.") from exc

    @app.post("/api/clear_center")
    def api_clear_center() -> JSONResponse:
        try:
            return JSONResponse(clear_center_and_patch())
        except Exception as exc:
            raise HTTPException(400, "Unable to clear the tumor center.") from exc

    @app.post("/api/make_patch")
    def api_make_patch() -> JSONResponse:
        try:
            res = make_patch_from_state()
        except Exception as exc:
            raise HTTPException(400, "Unable to generate the patch. Check the scan and center.") from exc
        return JSONResponse(res)

    @app.post("/api/predict")
    def api_predict() -> JSONResponse:
        try:
            res = predict_from_state()
        except Exception as exc:
            raise HTTPException(400, "Prediction failed. Check the patch previews and local model package.") from exc
        return JSONResponse(res)

    @app.get("/api/active_scan_volume")
    def api_active_scan_volume(wl: float = DEFAULT_WL, ww: float = DEFAULT_WW) -> Response:
        if not CLIENT_VOLUME_ENABLED:
            raise HTTPException(404, "Client-side volume loading is disabled for this deployment.")
        with state_lock:
            if not STATE["loaded"] or not STATE.get("active_slot_key"):
                raise HTTPException(400, "Load the scans first.")
            active_slot_key = str(STATE["active_slot_key"])
            slot_state = STATE["slot_states"][active_slot_key]
            ct_path = Path(str(slot_state.get("ct_path", "")))
            shape = tuple(int(v) for v in STATE["meta"]["slots"][active_slot_key].get("shape", []))
        if not ct_path.exists():
            raise HTTPException(400, "No active scan volume is available.")
        ct_img = nib.load(str(ct_path))
        ct_i16 = np.rint(np.asarray(ct_img.dataobj, dtype=np.float32)).astype(np.int16, copy=False)
        ct_bytes = ct_i16.tobytes(order="C")
        if len(shape) != 3:
            shape = tuple(int(v) for v in ct_i16.shape[:3])
        headers = {
            "X-Shape": ",".join(str(v) for v in shape),
            "X-Dtype": "int16",
            "X-Slot-Key": active_slot_key,
        }
        return Response(content=ct_bytes, media_type="application/octet-stream", headers=headers)

    @app.get("/api/active_scan_roi")
    def api_active_scan_roi() -> Response:
        with state_lock:
            if not STATE["loaded"] or not STATE.get("active_slot_key"):
                raise HTTPException(400, "Load the scans first.")
            active_slot_key = str(STATE["active_slot_key"])
            slot_state = STATE["slot_states"][active_slot_key]
            roi_exists = bool(slot_state.get("roi_exists", False))
            roi = slot_state.get("roi")
            if not roi_exists or roi is None:
                return Response(status_code=204)
            render_revision = int(slot_state.get("render_revision", 0))
            roi_bytes = slot_state.get("roi_bytes")
            roi_bytes_revision = int(slot_state.get("roi_bytes_revision", -1))
            if roi_bytes is None or roi_bytes_revision != render_revision:
                roi_u8 = np.asarray(roi, dtype=np.uint8)
                roi_bytes = roi_u8.tobytes(order="C")
                slot_state["roi_bytes"] = roi_bytes
                slot_state["roi_bytes_revision"] = render_revision
            shape = tuple(int(v) for v in STATE["meta"]["slots"][active_slot_key].get("shape", []))
            headers = {
                "X-Shape": ",".join(str(v) for v in shape),
                "X-Dtype": "uint8",
                "X-Slot-Key": active_slot_key,
                "X-Render-Revision": str(render_revision),
            }
        return Response(content=roi_bytes, media_type="application/octet-stream", headers=headers)

    @app.get("/api/slice")
    def api_slice(k: int = 0, wl: float = DEFAULT_WL, ww: float = DEFAULT_WW, roi: bool = True) -> Response:
        try:
            jpg_bytes = render_slice_jpeg(k=int(k), wl=float(wl), ww=float(ww), show_roi=bool(roi))
        except Exception as exc:
            raise HTTPException(400, "Unable to display this slice.") from exc
        return Response(jpg_bytes, media_type="image/jpeg")

    @app.get("/api/patch_view")
    def api_patch_view(
        plane: Literal["axial", "coronal", "sagittal"] = "axial",
        wl: float = DEFAULT_WL,
        ww: float = DEFAULT_WW,
    ) -> Response:
        with state_lock:
            if not STATE["loaded"] or not STATE.get("active_slot_key"):
                return Response(status_code=404)
            slot_state = STATE["slot_states"][str(STATE["active_slot_key"])]
            patch_path = slot_state.get("patch_path")
            patch_exists = bool(slot_state.get("patch_exists"))
        if not patch_exists or not patch_path:
            return Response(status_code=404)
        try:
            jpg = render_patch_center_view_jpeg(
                patch_path=Path(str(patch_path)),
                plane=plane,
                wl=float(wl),
                ww=float(ww),
                out_size=PATCH_VIEW_SIZE,
            )
        except Exception as exc:
            raise HTTPException(400, "Unable to display this patch.") from exc
        return Response(jpg, media_type="image/jpeg")

    return app


HTML_TEMPLATE = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Single-Case CT Patch Review</title>
  <style>
    :root {
      --bg: #f4efe7;
      --panel: rgba(255, 251, 245, 0.86);
      --panel-strong: rgba(255, 250, 243, 0.96);
      --line: rgba(81, 54, 32, 0.14);
      --text: #25160f;
      --muted: #725947;
      --accent: #c56a43;
      --accent-deep: #8d4327;
      --cool: #2f6c74;
      --shadow: 0 22px 55px rgba(76, 51, 36, 0.12);
      --radius: 24px;
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      color: var(--text);
      background:
        radial-gradient(circle at top left, rgba(197, 106, 67, 0.20), transparent 28%),
        radial-gradient(circle at top right, rgba(47, 108, 116, 0.14), transparent 30%),
        linear-gradient(180deg, #fbf7f1 0%, #f2ebe1 52%, #efe4d7 100%);
      font-family: "Avenir Next", "Segoe UI", "Helvetica Neue", sans-serif;
    }

    .shell {
      max-width: 1380px;
      margin: 0 auto;
      padding: 34px 24px 40px;
    }

    .hero {
      display: grid;
      grid-template-columns: minmax(0, 1.15fr) minmax(300px, 0.85fr);
      gap: 22px;
      margin-bottom: 22px;
    }

    .heroCard, .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      backdrop-filter: blur(18px);
    }

    .heroCard {
      padding: 28px 30px;
    }

    .eyebrow {
      text-transform: uppercase;
      letter-spacing: 0.16em;
      font-size: 12px;
      color: var(--cool);
      font-weight: 700;
      margin-bottom: 14px;
    }

    h1 {
      margin: 0 0 12px;
      font-size: clamp(30px, 4vw, 52px);
      line-height: 0.96;
      letter-spacing: -0.04em;
      font-family: "Iowan Old Style", "Palatino Linotype", serif;
      font-weight: 700;
    }

    .lede {
      margin: 0;
      font-size: 16px;
      line-height: 1.6;
      color: var(--muted);
      max-width: 62ch;
    }

    .heroMeta {
      padding: 24px 26px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 18px;
    }

    .pillRow {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }

    .pill {
      padding: 10px 14px;
      border-radius: 999px;
      border: 1px solid rgba(47, 108, 116, 0.20);
      background: rgba(255, 255, 255, 0.52);
      color: var(--cool);
      font-size: 13px;
      font-weight: 600;
    }

    .layout {
      display: grid;
      grid-template-columns: minmax(0, 920px) minmax(360px, 430px);
      gap: 22px;
      align-items: start;
      justify-content: center;
    }

    .viewerPane {
      display: grid;
      gap: 18px;
      min-width: 0;
      max-width: 920px;
    }

    .controlsPane {
      display: grid;
      gap: 18px;
      min-width: 0;
    }

    .panel {
      padding: 20px;
    }

    .panelTitle {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }

    .panelTitle h2 {
      margin: 0;
      font-size: 22px;
      font-family: "Iowan Old Style", "Palatino Linotype", serif;
      font-weight: 700;
      letter-spacing: -0.02em;
    }

    .small {
      font-size: 13px;
      color: var(--muted);
      line-height: 1.45;
    }

    .statusBox {
      min-height: 52px;
      padding: 14px 16px;
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.65);
      border: 1px solid rgba(47, 108, 116, 0.13);
      color: var(--muted);
      line-height: 1.45;
      white-space: pre-wrap;
    }

    .viewerStage {
      display: flex;
      justify-content: center;
      align-items: center;
      padding: 14px;
      overflow: hidden;
      border-radius: 26px;
      background:
        linear-gradient(145deg, rgba(31, 22, 17, 0.96), rgba(53, 33, 23, 0.96));
      border: 1px solid rgba(255,255,255,0.08);
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.04);
    }

    canvas {
      width: __DISPLAY_SIZE__px;
      height: __DISPLAY_SIZE__px;
      max-width: 100%;
      border-radius: 22px;
      cursor: crosshair;
      border: 1px solid rgba(255,255,255,0.14);
      box-shadow: 0 18px 32px rgba(0,0,0,0.22);
      background: #111;
      transform-origin: center center;
      transition: transform 0.12s ease-out;
      user-select: none;
      touch-action: none;
    }

    canvas.isZoomed {
      cursor: grab;
    }

    canvas.isPanning {
      cursor: grabbing;
      transition: none;
    }

    .sliderRow {
      display: grid;
      grid-template-columns: auto 1fr auto;
      gap: 14px;
      align-items: center;
    }

    .sliceBadge, .seedBadge {
      padding: 10px 14px;
      border-radius: 14px;
      background: rgba(255,255,255,0.66);
      border: 1px solid rgba(81, 54, 32, 0.10);
      font-size: 13px;
      font-weight: 600;
      color: var(--text);
    }

    input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
    }

    .stack {
      display: grid;
      gap: 12px;
    }

    .grid2 {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }

    .windowRow {
      display: grid;
      grid-template-columns: auto auto minmax(92px, 108px) minmax(92px, 108px);
      gap: 10px;
      align-items: end;
    }

    .windowQuickBtn {
      white-space: nowrap;
      padding-inline: 12px;
    }

    .slotGrid {
      display: grid;
      gap: 12px;
    }

    .slotCard {
      padding: 16px;
      border-radius: 20px;
      background: rgba(255, 255, 255, 0.62);
      border: 1px solid rgba(81, 54, 32, 0.10);
      display: grid;
      gap: 10px;
    }

    .slotLabel {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      font-size: 15px;
      font-weight: 700;
      color: var(--text);
    }

    .slotHint {
      color: var(--muted);
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.02em;
    }

    label {
      display: grid;
      gap: 6px;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      font-weight: 700;
    }

    input[type="text"], input[type="date"], input[type="number"], select {
      width: 100%;
      border: 1px solid rgba(81, 54, 32, 0.14);
      border-radius: 14px;
      padding: 12px 13px;
      background: rgba(255,255,255,0.82);
      color: var(--text);
      font: inherit;
      outline: none;
      transition: border-color 0.18s ease, box-shadow 0.18s ease, transform 0.18s ease;
    }

    input:focus, select:focus {
      border-color: rgba(197, 106, 67, 0.55);
      box-shadow: 0 0 0 4px rgba(197, 106, 67, 0.12);
    }

    .pathRow {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 10px;
      align-items: end;
    }

    .checkboxLabel {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 13px;
      letter-spacing: 0;
      text-transform: none;
      color: var(--text);
      font-weight: 600;
    }

    .checkboxLabel input[type="checkbox"] {
      width: 16px;
      height: 16px;
      margin: 0;
    }

    .viewerToolRow {
      display: grid;
      grid-template-columns: auto auto minmax(150px, 1fr);
      gap: 10px;
      align-items: center;
    }

    .zoomToolRow {
      grid-template-columns: 44px 44px auto minmax(120px, 1fr);
    }

    .zoomStepBtn {
      min-width: 44px;
      padding-inline: 0;
      font-size: 20px;
      line-height: 1;
    }

    .compactBtn {
      padding: 10px 13px;
      border-radius: 13px;
      white-space: nowrap;
    }

    .measureActive {
      background: linear-gradient(135deg, rgba(197, 106, 67, 0.18), rgba(197, 106, 67, 0.30));
      color: var(--accent-deep);
      border-color: rgba(197, 106, 67, 0.32);
    }

    .measurementBadge {
      min-height: 42px;
      display: flex;
      align-items: center;
      padding: 10px 13px;
      border-radius: 14px;
      background: rgba(255, 255, 255, 0.70);
      border: 1px solid rgba(81, 54, 32, 0.10);
      color: var(--text);
      font-size: 13px;
      font-weight: 800;
    }

    button {
      border: none;
      border-radius: 16px;
      padding: 12px 16px;
      font: inherit;
      font-weight: 700;
      cursor: pointer;
      transition: transform 0.18s ease, opacity 0.18s ease, box-shadow 0.18s ease;
    }

    button:hover { transform: translateY(-1px); }
    button:active { transform: translateY(0); }
    button:disabled { opacity: 0.55; cursor: not-allowed; transform: none; }

    .primaryBtn {
      background: linear-gradient(135deg, var(--accent), var(--accent-deep));
      color: #fff9f4;
      box-shadow: 0 14px 28px rgba(197, 106, 67, 0.25);
    }

    .secondaryBtn {
      background: rgba(47, 108, 116, 0.10);
      color: var(--cool);
      border: 1px solid rgba(47, 108, 116, 0.12);
    }

    .ghostBtn {
      background: rgba(255,255,255,0.68);
      color: var(--text);
      border: 1px solid rgba(81, 54, 32, 0.10);
    }

    .fullWidth { width: 100%; }

    .badgeRow {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }

    .seriesSummary {
      padding: 14px 16px;
      border-radius: 18px;
      background: rgba(47, 108, 116, 0.08);
      border: 1px solid rgba(47, 108, 116, 0.12);
      color: var(--cool);
      line-height: 1.5;
      white-space: pre-wrap;
      min-height: 82px;
    }

    .seriesTable {
      display: grid;
      gap: 8px;
      max-height: 270px;
      overflow: auto;
      padding-right: 4px;
    }

    .seriesRow {
      padding: 12px 14px;
      border-radius: 16px;
      border: 1px solid rgba(81, 54, 32, 0.08);
      background: rgba(255,255,255,0.72);
      display: grid;
      gap: 4px;
    }

    .seriesRow.selected {
      background: rgba(197, 106, 67, 0.10);
      border-color: rgba(197, 106, 67, 0.22);
    }

    .seriesHead {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      font-weight: 700;
      color: var(--text);
      font-size: 14px;
    }

    .seriesMeta {
      color: var(--muted);
      font-size: 12px;
      line-height: 1.45;
    }

    .patchGrid {
      display: grid;
      grid-template-columns: repeat(3, minmax(180px, 240px));
      gap: 14px;
      justify-content: start;
      align-items: start;
    }

    .patchCard {
      border-radius: 18px;
      padding: 14px;
      background: rgba(255, 255, 255, 0.68);
      border: 1px solid rgba(81, 54, 32, 0.10);
      min-width: 0;
      max-width: 240px;
    }

    .patchCard img {
      width: 100%;
      display: none;
      aspect-ratio: 1 / 1;
      object-fit: cover;
      border-radius: 14px;
      background: #101010;
      border: 1px solid rgba(81, 54, 32, 0.10);
    }

    .patchCard img.isReady {
      display: block;
    }

    .patchTitle {
      margin: 0 0 10px;
      font-size: 13px;
      font-weight: 800;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }

    .mutedNote {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.5;
    }

    .predictionSection {
      margin-top: 18px;
    }

    .predictionCard {
      padding: 18px;
      border-radius: 24px;
      background: linear-gradient(180deg, rgba(255, 255, 255, 0.82), rgba(245, 236, 227, 0.94));
      border: 1px solid rgba(197, 106, 67, 0.18);
      box-shadow: 0 18px 42px rgba(81, 54, 32, 0.10);
      display: grid;
      gap: 14px;
    }

    .predictionGrid {
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      gap: 14px;
    }

    .predictionAxisCard {
      padding: 22px;
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.72);
      border: 1px solid rgba(47, 108, 116, 0.14);
      display: grid;
      gap: 14px;
    }

    .predictionAxisTitle {
      font-size: 19px;
      font-weight: 800;
      color: var(--text);
    }

    .predictionAxisSubtext {
      font-size: 12px;
      color: var(--muted);
      line-height: 1.4;
    }

    .scoreAxisLabels {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 12px;
      font-weight: 800;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }

    .scoreAxis {
      position: relative;
      height: 112px;
      margin: 4px 8px 0;
    }

    .scoreTrack {
      position: absolute;
      left: 0;
      right: 0;
      top: 34px;
      height: 10px;
      border-radius: 999px;
      background: linear-gradient(90deg, rgba(47, 108, 116, 0.20), rgba(197, 106, 67, 0.32));
      border: 1px solid rgba(56, 66, 86, 0.12);
    }

    .scoreThreshold {
      position: absolute;
      top: 18px;
      height: 76px;
      width: 2px;
      background: rgba(56, 66, 86, 0.68);
      transform: translateX(-1px);
      z-index: 5;
    }

    .scoreThreshold::after {
      content: "high-risk threshold";
      position: absolute;
      top: 78px;
      left: 50%;
      transform: translateX(-50%);
      font-size: 11px;
      font-weight: 800;
      color: var(--text);
      text-transform: uppercase;
      letter-spacing: 0.04em;
      white-space: nowrap;
    }

    .scoreMarker {
      position: absolute;
      top: 0;
      transform: translateX(-50%);
      color: var(--accent);
      font-size: 26px;
      line-height: 1;
      filter: drop-shadow(0 4px 8px rgba(197, 106, 67, 0.24));
      z-index: 6;
    }

    .scoreMarker.hidden {
      opacity: 0;
    }

    .scoreReferenceBand {
      position: absolute;
      height: 7px;
      border-radius: 999px;
      transform: translateX(0);
      z-index: 2;
      opacity: 0.92;
    }

    .scoreReferenceRange {
      position: absolute;
      height: 16px;
      border-radius: 999px;
      transform: translateX(0);
      z-index: 1;
      opacity: 0.92;
      filter: saturate(0.96);
    }

    .scoreReferenceMedian {
      position: absolute;
      width: 3px;
      height: 16px;
      border-radius: 999px;
      transform: translateX(-1.5px);
      background: rgba(56, 66, 86, 0.72);
      z-index: 4;
    }

    .riskRefMia {
      top: 58px;
      background: rgba(47, 108, 116, 0.30);
    }

    .riskRefMiaRange {
      top: 54px;
      background: linear-gradient(90deg, rgba(47, 108, 116, 0.03), rgba(47, 108, 116, 0.18), rgba(47, 108, 116, 0.03));
    }

    .riskRefLow {
      top: 72px;
      background: rgba(217, 159, 78, 0.42);
    }

    .riskRefLowRange {
      top: 68px;
      background: linear-gradient(90deg, rgba(217, 159, 78, 0.03), rgba(217, 159, 78, 0.22), rgba(217, 159, 78, 0.03));
    }

    .riskRefHigh {
      top: 86px;
      background: rgba(197, 106, 67, 0.46);
    }

    .riskRefHighRange {
      top: 82px;
      background: linear-gradient(90deg, rgba(197, 106, 67, 0.03), rgba(197, 106, 67, 0.24), rgba(197, 106, 67, 0.03));
    }

    .riskRefMiaMedian {
      top: 54px;
    }

    .riskRefLowMedian {
      top: 68px;
    }

    .riskRefHighMedian {
      top: 82px;
    }

    .scoreReferenceLegend {
      display: flex;
      flex-wrap: wrap;
      gap: 8px 14px;
      align-items: center;
      font-size: 11px;
      color: var(--muted);
      font-weight: 700;
    }

    .scoreReferenceLegendHeading {
      color: var(--text);
      font-weight: 800;
    }

    .scoreReferenceLegendNote {
      flex-basis: 100%;
      font-weight: 600;
      line-height: 1.4;
    }

    .scoreReferenceLegendItem {
      display: inline-flex;
      gap: 6px;
      align-items: center;
      white-space: nowrap;
    }

    .scoreReferenceSwatch {
      width: 20px;
      height: 7px;
      border-radius: 999px;
      display: inline-block;
    }

    .scoreValueText {
      font-size: 12px;
      color: var(--muted);
      font-weight: 700;
    }

    #overlay {
      position: fixed;
      inset: 0;
      background: rgba(241, 233, 221, 0.72);
      backdrop-filter: blur(8px);
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 9998;
    }

    .overlayCard {
      min-width: 260px;
      padding: 24px 28px;
      border-radius: 24px;
      background: rgba(255, 250, 243, 0.94);
      border: 1px solid rgba(81, 54, 32, 0.12);
      box-shadow: var(--shadow);
      display: grid;
      gap: 12px;
      justify-items: center;
      text-align: center;
    }

    .spinner {
      width: 42px;
      height: 42px;
      border-radius: 999px;
      border: 4px solid rgba(81, 54, 32, 0.16);
      border-top-color: var(--accent);
      animation: spin 0.9s linear infinite;
    }

    .hidden { display: none !important; }

    @keyframes spin {
      from { transform: rotate(0deg); }
      to { transform: rotate(360deg); }
    }

    @media (max-width: 1060px) {
      .layout { grid-template-columns: minmax(0, 1fr); }
      .controlsPane { order: -1; }
      .patchGrid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    }
    .slotCard input[type="file"] { max-width: 100%; }
    .statusBox { overflow-wrap: anywhere; }
    .panel, .predictionAxisCard { min-width: 0; }
    .scoreReferenceLegendItem { white-space: normal; }
    button:disabled { opacity: .55; cursor: not-allowed; }
    #caseError { color: #8e3321; }
    #caseError:empty { display:none; }

    @media (max-width: 560px) {
      .patchGrid { grid-template-columns: minmax(0, 1fr); }
      .scoreReferenceLegendItem { font-size: 11px; }
    }

    @media (max-width: 720px) {
      .shell { padding: 18px 14px 28px; }
      .heroCard, .panel, .heroMeta { padding: 18px; }
      .grid2, .pathRow, .sliderRow, .windowRow {
        grid-template-columns: 1fr;
      }
    }
  </style>
</head>
<body>
  <div id="overlay">
    <div class="overlayCard">
      <div class="spinner"></div>
      <div class="small" id="overlayText">Working...</div>
    </div>
  </div>

  <div class="shell">
    <section class="layout" id="main_layout">
      <div class="viewerPane">
        <div class="panel">
          <div class="panelTitle">
            <h2>Viewer</h2>
          </div>
          <div class="statusBox" id="status" role="status">Select your DICOM folders in Case Setup.</div>
          <div class="badgeRow" style="margin-top:14px;">
            <div class="seedBadge" id="scanBadge">Scan -- of --</div>
            <div class="seedBadge" id="slotBadge">Current scan: --</div>
            <div class="seedBadge" id="seedBadge">Tumor seed: not selected</div>
          </div>
          <div class="viewerStage" style="margin-top:16px;">
            <canvas id="cv" width="__DISPLAY_SIZE__" height="__DISPLAY_SIZE__"></canvas>
          </div>
          <div class="sliderRow" style="margin-top:16px;">
            <button class="secondaryBtn" id="prevScanBtn" onclick="goPrevScan()">Previous</button>
            <input id="slider" type="range" min="0" max="0" value="0" disabled />
            <button class="secondaryBtn" id="nextScanBtn" onclick="goNextScan()">Next</button>
          </div>
          <div class="badgeRow" style="margin-top:14px;">
            <div class="sliceBadge" id="sliceBadge">Slice -- / --</div>
            <div class="sliceBadge" id="windowBadge">WL __DEFAULT_WL__ / WW __DEFAULT_WW__</div>
          </div>
          <label class="checkboxLabel" style="margin-top:12px;">
            <input id="roi_overlay_toggle" type="checkbox" checked/> Show patch overlay
          </label>
          <div class="viewerToolRow" style="margin-top:12px;">
            <button class="ghostBtn compactBtn" id="measure_toggle_btn" type="button" onclick="toggleMeasurementMode()">Measure</button>
            <button class="ghostBtn compactBtn" type="button" onclick="clearMeasurement()">Clear measure</button>
            <div class="measurementBadge" id="measurementBadge">Measurement: --</div>
          </div>
          <div class="viewerToolRow zoomToolRow" style="margin-top:12px;">
            <button class="ghostBtn compactBtn zoomStepBtn" type="button" aria-label="Magnify" title="Magnify" onclick="zoomViewer(1.25)">+</button>
            <button class="ghostBtn compactBtn zoomStepBtn" type="button" aria-label="Shrink" title="Shrink" onclick="zoomViewer(0.8)">-</button>
            <button class="ghostBtn compactBtn" type="button" onclick="resetViewerZoom()">Reset view</button>
            <div class="measurementBadge" id="zoomBadge">Zoom: 100%</div>
          </div>
          <div class="windowRow" style="margin-top:12px;">
            <button class="secondaryBtn windowQuickBtn" type="button" onclick="applyWindowPreset('lung')">Lung</button>
            <button class="ghostBtn windowQuickBtn" type="button" onclick="applyWindowPreset('mediastinal')">Mediastinal</button>
            <label>
              WL
              <input id="wl" type="number" value="__DEFAULT_WL__"/>
            </label>
            <label>
              WW
              <input id="ww" type="number" value="__DEFAULT_WW__"/>
            </label>
          </div>
          <button class="ghostBtn fullWidth" id="clear_seed_btn" style="margin-top:12px;" onclick="clearCenter()">Clear seed</button>
        </div>

        <div class="panel" id="patch_preview_panel">
          <div class="panelTitle">
            <h2>Patch Preview</h2>
            <div class="small">Generated for the currently visible scan.</div>
          </div>
          <div class="patchGrid">
            <div class="patchCard">
              <div class="patchTitle">Axial</div>
              <img id="patch_axial" alt="Axial patch view"/>
            </div>
            <div class="patchCard">
              <div class="patchTitle">Coronal</div>
              <img id="patch_coronal" alt="Coronal patch view"/>
            </div>
            <div class="patchCard">
              <div class="patchTitle">Sagittal</div>
              <img id="patch_sagittal" alt="Sagittal patch view"/>
            </div>
          </div>
          <div class="mutedNote" id="patchNote" style="margin-top:14px;">
            Generate the patch after placing the seed to refresh the three preview planes.
          </div>
        </div>
      </div>

      <div class="controlsPane">
        <div class="panel" id="general_case_setup_panel">
          <div class="panelTitle">
            <h2>Case Setup</h2>
          </div>
          <div class="stack">
            <div class="mutedNote">Research use only. Scans are processed locally. Select one patient's CT scans that you are authorized to use.</div>
            <div id="scanInputs" class="stack">
              <div class="small">One DICOM folder per scan. For serial scans, dates are read from DICOM unless you enter them below.</div>
              <div class="slotCard">
                <label>Most recent CT
                  <input type="file" id="preop_scan_upload" webkitdirectory directory multiple/>
                </label>
                <label>Scan date (optional)
                  <input type="date" autocomplete="off" id="preop_scan_date"/>
                </label>
              </div>
              <div class="slotCard">
                <label>Earlier CT (optional)
                  <input type="file" id="earlier1_scan_upload" webkitdirectory directory multiple/>
                </label>
                <label>Scan date (optional)
                  <input type="date" autocomplete="off" id="earlier1_scan_date"/>
                </label>
              </div>
              <div class="slotCard">
                <label>Earliest CT (optional)
                  <input type="file" id="earlier2_scan_upload" webkitdirectory directory multiple/>
                </label>
                <label>Scan date (optional)
                  <input type="date" autocomplete="off" id="earlier2_scan_date"/>
                </label>
              </div>
              <button class="primaryBtn fullWidth" id="loadBtn" onclick="prepareCase()">Load scans</button>
            </div>
            <div class="small" id="caseError" role="alert"></div>
            <div class="small" id="caseProgress">Select an axial CT with at least 50 slices and slice thickness up to 1.5 mm.</div>
            <button class="primaryBtn fullWidth" id="previewBtn" onclick="makePatch()" disabled>Generate patch preview</button>
            <button class="secondaryBtn fullWidth" id="predictBtn" onclick="runPrediction()" disabled>Predict</button>
            <button class="ghostBtn fullWidth" id="resetBtn" onclick="resetCase()">Clear case</button>
          </div>
        </div>
      </div>
    </section>
    <section class="predictionSection hidden" id="prediction_section" aria-live="polite">
      <div class="panel">
        <div class="panelTitle">
          <h2>Prediction</h2>
        </div>
        <div class="predictionCard">
          <div class="small" id="predictionMessage">Generate a patch for each loaded scan, then run prediction.</div>
          <div class="predictionGrid">
            <div class="predictionAxisCard">
              <div>
                <div class="predictionAxisTitle">End-to-end high-risk pathologic score</div>
                <div class="predictionAxisSubtext">Case score shown relative to the locked high-risk threshold and training cohort reference.</div>
              </div>
              <div class="scoreAxisLabels">
                <span>MIA/AIS or low-risk</span>
                <span>High-risk</span>
              </div>
                <div class="scoreAxis">
                <div class="scoreTrack"></div>
                <div class="scoreReferenceRange riskRefMiaRange" id="riskRefMiaRange"></div>
                <div class="scoreReferenceBand riskRefMia" id="riskRefMiaBand"></div>
                <div class="scoreReferenceMedian riskRefMiaMedian" id="riskRefMiaMedian"></div>
                <div class="scoreReferenceRange riskRefLowRange" id="riskRefLowRange"></div>
                <div class="scoreReferenceBand riskRefLow" id="riskRefLowBand"></div>
                <div class="scoreReferenceMedian riskRefLowMedian" id="riskRefLowMedian"></div>
                <div class="scoreReferenceRange riskRefHighRange" id="riskRefHighRange"></div>
                <div class="scoreReferenceBand riskRefHigh" id="riskRefHighBand"></div>
                <div class="scoreReferenceMedian riskRefHighMedian" id="riskRefHighMedian"></div>
                <div class="scoreThreshold" id="highRiskThresholdMarker"></div>
                <div class="scoreMarker hidden" id="highRiskScoreMarker">▼</div>
              </div>
              <div class="scoreReferenceLegend" id="riskReferenceLegend"></div>
              <div class="scoreValueText" id="highRiskScoreText"></div>
            </div>
          </div>
        </div>
      </div>
    </section>
  </div>

  <script>
    const DISPLAY_SIZE = __DISPLAY_SIZE__;
    const PATCH_VIEW_SIZE = __PATCH_VIEW_SIZE__;
    const THROTTLE_MS = __THROTTLE_MS__;
    const viewerSession = "__SESSION__";
    let idleTimer;
    async function api(url, options = {}) {
      const res = await window.fetch(url, {...options, headers: {...options.headers, "X-Viewer-Session": viewerSession}});
      window.clearTimeout(idleTimer);
      if (url !== "/api/reset_session") {
        idleTimer = window.setTimeout(() => {
          clearLocalUiState();
          setStatus("Case expired. Select your scans again.");
        }, __IDLE_MS__);
      }
      return res;
    }
    const TRAINING_SCORE_REFERENCE = __TRAINING_SCORE_REFERENCE__;
    const SLICE_PREFETCH_RADIUS = 2;
    const SLICE_IMAGE_CACHE_LIMIT = 48;
    const END_TO_END_HIGH_RISK_THRESHOLD = __THRESHOLD__;
    const canvas = document.getElementById("cv");
    const ctx = canvas.getContext("2d");
    const offscreenCanvas = document.createElement("canvas");
    const offscreenCtx = offscreenCanvas.getContext("2d", { willReadFrequently: true });

    let meta = null;
    let center = null;
    let currentK = 0;
    let imageLoaded = false;
    let pendingTimer = null;
    let slotKByKey = {};
    let showLesionOverlay = true;
    let sliceRequestSeq = 0;
    let activeSliceAbortController = null;
    const sliceImageCache = new Map();
    const pendingSlicePrefetch = new Set();
    let activeVolume = null;
    let activeVolumeSeq = 0;
    let pendingFrame = null;
    let reusableImageData = null;
    let measureMode = false;
    let measurePoints = [];
    let measurementResult = null;
    let viewerZoom = 1.0;
    let viewerPanX = 0;
    let viewerPanY = 0;
    let panDrag = null;
    let panMovedSincePointerDown = false;
    const slots = ["preop", "earlier1", "earlier2"];
    let patchRequest = 0;

    function qs(id) {
      return document.getElementById(id);
    }

    function showOverlay(msg) {
      qs("overlayText").innerText = msg || "Working...";
      qs("overlay").style.display = "flex";
    }

    function hideOverlay() {
      qs("overlay").style.display = "none";
    }

    function setStatus(text) {
      qs("status").innerText = text;
    }

    function setPatchNote(text) {
      qs("patchNote").innerText = text;
    }

    function clearLocalUiState() {
      window.clearTimeout(idleTimer);
      window.clearTimeout(pendingTimer);
      meta = { loaded: false, slots: {} };
      measureMode = false;
      center = null;
      currentK = 0;
      imageLoaded = false;
      resetMeasurement(false);
      resetViewerZoom();
      slotKByKey = {};
      updateSliderBounds();
      updateSliceBadge();
      updateWindowBadge();
      updateSeedBadge();
      updateScanBadges();
      renderPredictionCard();
      resetClientSliceCache();
      clearActiveVolume();
      clearCanvas();
      clearPatchViews();
      setPatchNote("Generate the patch after placing the seed to refresh the three preview planes.");
      setStatus("Select your DICOM folders in Case Setup.");
      qs("scanInputs").classList.remove("hidden");
      qs("caseError").innerText = "";
      clearInputs();
    }

    function clearInputs() {
      for (const key of slots) {
        qs(key + "_scan_upload").value = "";
        qs(key + "_scan_date").value = "";
      }
    }

    async function resetCase() {
      clearLocalUiState();
      showOverlay("Clearing the case...");
      try {
        const response = await api("/api/reset_session", {method:"POST"});
        if (!response.ok) throw new Error("Could not clear this session. Check the original tab.");
      } catch (err) {
        qs("caseError").innerText = "Local server cleanup not confirmed. Close the server and check the workspace.";
      } finally { hideOverlay(); }
    }

    function formatScorePercent(value) {
      if (value == null || Number.isNaN(Number(value))) return "--";
      return `${(Number(value) * 100).toFixed(1)}%`;
    }

    function axisPercent(value) {
      if (value == null || Number.isNaN(Number(value))) return null;
      return Math.max(0, Math.min(100, Number(value) * 100));
    }

    function riskReferenceRows() {
      return Array.isArray(TRAINING_SCORE_REFERENCE?.rows) ? TRAINING_SCORE_REFERENCE.rows : [];
    }

    function riskReferenceByGroup(group) {
      return riskReferenceRows().find((row) => String(row.risk_group || "") === group) || null;
    }

    function riskReferenceRgb(group) {
      if (group === "MIA_AIS") return "47, 108, 116";
      if (group === "low_risk_invasive") return "217, 159, 78";
      return "197, 106, 67";
    }

    function pctClamp(value) {
      return Math.max(0, Math.min(100, Number(value)));
    }

    function makeSmoothReferenceGradient(group, p05, q1, q3, p95) {
      const rgb = riskReferenceRgb(group);
      const span = Math.max(0.001, p95 - p05);
      const q1Rel = pctClamp(((q1 - p05) / span) * 100);
      const q3Rel = pctClamp(((q3 - p05) / span) * 100);
      const soft = Math.min(14, Math.max(5, span * 0.18));
      const q1Pre = pctClamp(q1Rel - soft);
      const q1Post = pctClamp(q1Rel + soft * 0.55);
      const q3Pre = pctClamp(q3Rel - soft * 0.55);
      const q3Post = pctClamp(q3Rel + soft);
      return [
        "linear-gradient(90deg",
        `rgba(${rgb}, 0.04) 0%`,
        `rgba(${rgb}, 0.16) ${q1Pre}%`,
        `rgba(${rgb}, 0.38) ${q1Rel}%`,
        `rgba(${rgb}, 0.48) ${q1Post}%`,
        `rgba(${rgb}, 0.48) ${q3Pre}%`,
        `rgba(${rgb}, 0.38) ${q3Rel}%`,
        `rgba(${rgb}, 0.16) ${q3Post}%`,
        `rgba(${rgb}, 0.04) 100%)`,
      ].join(", ");
    }

    function makeSoftIqrHighlight(group) {
      const rgb = riskReferenceRgb(group);
      return `linear-gradient(90deg, rgba(${rgb}, 0.00), rgba(${rgb}, 0.22) 18%, rgba(${rgb}, 0.22) 82%, rgba(${rgb}, 0.00))`;
    }

    function setReferenceBand(group, rangeId, bandId, medianId) {
      const row = riskReferenceByGroup(group);
      const range = qs(rangeId);
      const band = qs(bandId);
      const median = qs(medianId);
      const p05 = axisPercent(row?.p05);
      const p95 = axisPercent(row?.p95);
      const q1 = axisPercent(row?.q1);
      const q3 = axisPercent(row?.q3);
      const med = axisPercent(row?.median);
      if (!row || q1 == null || q3 == null || med == null || q3 < q1) {
        if (range) range.classList.add("hidden");
        if (band) band.classList.add("hidden");
        if (median) median.classList.add("hidden");
        return;
      }
      if (range && p05 != null && p95 != null && p95 >= p05) {
        range.style.left = `${p05}%`;
        range.style.width = `${Math.max(0.5, p95 - p05)}%`;
        range.style.background = makeSmoothReferenceGradient(group, p05, q1, q3, p95);
        range.title = `${row.label}: 5th-95th percentile ${formatScorePercent(row.p05)}-${formatScorePercent(row.p95)}`;
        range.classList.remove("hidden");
      } else if (range) {
        range.classList.add("hidden");
      }
      if (band) {
        band.style.left = `${q1}%`;
        band.style.width = `${Math.max(0.5, q3 - q1)}%`;
        band.style.background = makeSoftIqrHighlight(group);
        const rangeText = p05 != null && p95 != null ? `, 5th-95th ${formatScorePercent(row.p05)}-${formatScorePercent(row.p95)}` : "";
        band.title = `${row.label}: median ${formatScorePercent(row.median)}, IQR ${formatScorePercent(row.q1)}-${formatScorePercent(row.q3)}${rangeText}`;
        band.classList.remove("hidden");
      }
      if (median) {
        median.style.left = `${med}%`;
        median.title = `${row.label} median ${formatScorePercent(row.median)}`;
        median.classList.remove("hidden");
      }
    }

    function renderRiskReferenceBands() {
      setReferenceBand("MIA_AIS", "riskRefMiaRange", "riskRefMiaBand", "riskRefMiaMedian");
      setReferenceBand("low_risk_invasive", "riskRefLowRange", "riskRefLowBand", "riskRefLowMedian");
      setReferenceBand("high_risk_invasive", "riskRefHighRange", "riskRefHighBand", "riskRefHighMedian");
      const legend = qs("riskReferenceLegend");
      if (!legend) return;
      const rows = riskReferenceRows();
      if (!rows.length) {
        legend.innerText = "Training cohort reference unavailable.";
        return;
      }
      const labelByGroup = new Map(rows.map((row) => [String(row.risk_group || ""), row]));
      const items = [
        ["MIA_AIS", "riskRefMia", "MIA/AIS"],
        ["low_risk_invasive", "riskRefLow", "Low-risk invasive"],
        ["high_risk_invasive", "riskRefHigh", "High-risk invasive"],
      ].map(([group, cls, fallback]) => {
        const row = labelByGroup.get(group);
        const label = row?.label || fallback;
        const stats = row ? `IQR ${formatScorePercent(row.q1)}-${formatScorePercent(row.q3)}` : "IQR unavailable";
        return `<span class="scoreReferenceLegendItem"><span class="scoreReferenceSwatch ${cls}"></span>${escapeHtml(label)}: ${escapeHtml(stats)}</span>`;
      });
      legend.innerHTML = `<span class="scoreReferenceLegendHeading">Training cohort reference:</span>${items.join("")}<span class="scoreReferenceLegendNote">Central band indicates the IQR; the full fading bar indicates the 5th-95th percentile; the vertical tick indicates the median.</span>`;
    }

    function renderScoreAxis(scoreMarkerId, thresholdMarkerId, textId, score, threshold) {
      const scoreMarker = qs(scoreMarkerId);
      const thresholdMarker = qs(thresholdMarkerId);
      const label = qs(textId);
      const thresholdPercent = axisPercent(threshold);
      if (thresholdMarker && thresholdPercent != null) {
        thresholdMarker.style.left = `${thresholdPercent}%`;
      }
      const scorePercent = axisPercent(score);
      if (scoreMarker && scorePercent != null) {
        scoreMarker.style.left = `${scorePercent}%`;
        scoreMarker.classList.remove("hidden");
      } else if (scoreMarker) {
        scoreMarker.classList.add("hidden");
      }
      if (label) {
        label.innerText = `Score ${formatScorePercent(score)} | high-risk threshold ${formatScorePercent(threshold)}`;
      }
    }

    function renderPredictionCard() {
      const keys = activeEnabledSlotKeys();
      const count = keys.filter(k => meta.slots[k].patch_ready).length;
      qs("previewBtn").disabled = !meta?.center_vox_ijk;
      qs("predictBtn").disabled = !keys.length || count !== keys.length;
      qs("clear_seed_btn").disabled = !meta?.center_vox_ijk;
      qs("caseProgress").innerText = keys.length
        ? count + " of " + keys.length + " patches ready. " + (count === keys.length
          ? "Ready to predict." : "Click the tumor center on each CT and generate its patch.")
        : "Select an axial CT with at least 50 slices and slice thickness up to 1.5 mm.";
      const result = meta?.prediction;
      const valid = result?.status === "complete" && Number.isFinite(result.score)
                    && result.score >= 0 && result.score <= 1;
      qs("prediction_section").classList.toggle("hidden", !valid);
      qs("predictionMessage").innerText = valid ? "Prediction complete." : "";
      renderScoreAxis("highRiskScoreMarker", "highRiskThresholdMarker", "highRiskScoreText",
                      valid ? result.score : null, END_TO_END_HIGH_RISK_THRESHOLD);
      if (valid) renderRiskReferenceBands();
      else qs("highRiskScoreText").innerText = "";
    }

    function activeSlotKey() {
      return meta?.active_slot_key || "preop";
    }

    function activeEnabledSlotKeys() {
      return meta?.enabled_slot_keys || [];
    }

    function windowValues() {
      return {
        wl: parseFloat(qs("wl").value || "-600"),
        ww: parseFloat(qs("ww").value || "1600"),
      };
    }

    function updateWindowBadge() {
      const { wl, ww } = windowValues();
      qs("windowBadge").innerText = `WL ${wl} / WW ${ww}`;
    }

    async function applyWindowPreset(preset) {
      if (preset === "lung") {
        qs("wl").value = "-600";
        qs("ww").value = "1600";
      } else if (preset === "mediastinal") {
        qs("wl").value = "40";
        qs("ww").value = "400";
      }
      updateWindowBadge();
      resetClientSliceCache();
      clearActiveVolume();
      if (meta?.loaded) {
        try {
          await maybeLoadActiveVolume();
          await refreshSlice();
        } catch (err) {
          setStatus(String(err.message || err));
        }
      }
      schedulePatchRefresh();
    }

    function updateSliceBadge() {
      const z = meta?.viewer?.z_slices || 0;
      qs("sliceBadge").innerText = z ? `Slice ${currentK + 1} / ${z}` : "Slice -- / --";
    }

    function updateSeedBadge() {
      if (!center) {
        qs("seedBadge").innerText = "Tumor seed: not selected";
        return;
      }
      qs("seedBadge").innerText = `Tumor seed: i=${Math.round(center[0])}, j=${Math.round(center[1])}, k=${Math.round(center[2])}`;
    }

    function updateScanBadges() {
      const slot = meta?.slots?.[activeSlotKey()] || {};
      const scanNumber = meta?.viewer?.scan_number || meta?.active_slot_index || "--";
      const scanCount = meta?.viewer?.scan_count || meta?.scan_count || "--";
      qs("scanBadge").innerText = `Scan ${scanNumber} of ${scanCount}`;
      qs("slotBadge").innerText = `Current scan: ${slot.label || "--"}`;
      qs("prevScanBtn").disabled = !meta?.loaded || !!meta?.viewer?.is_first;
      qs("nextScanBtn").disabled = !meta?.loaded || !!meta?.viewer?.is_last;
    }

    function updateSliderBounds() {
      const slider = qs("slider");
      const z = meta?.viewer?.z_slices || 0;
      slider.disabled = !z;
      slider.min = 0;
      slider.max = Math.max(0, z - 1);
      slider.value = currentK;
    }

    function clearCanvas() {
      ctx.fillStyle = "#141414";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      imageLoaded = false;
    }

    function clampViewerPan() {
      if (viewerZoom <= 1.001) {
        viewerPanX = 0;
        viewerPanY = 0;
        return;
      }
      const maxPan = ((viewerZoom - 1.0) * DISPLAY_SIZE) / 2.0;
      viewerPanX = Math.max(-maxPan, Math.min(maxPan, viewerPanX));
      viewerPanY = Math.max(-maxPan, Math.min(maxPan, viewerPanY));
    }

    function applyViewerTransform() {
      clampViewerPan();
      canvas.style.transform = `translate(${viewerPanX.toFixed(1)}px, ${viewerPanY.toFixed(1)}px) scale(${viewerZoom.toFixed(3)})`;
      canvas.classList.toggle("isZoomed", viewerZoom > 1.001);
      const badge = qs("zoomBadge");
      if (badge) badge.innerText = `Zoom: ${Math.round(viewerZoom * 100)}%`;
    }

    function zoomViewer(factor) {
      const nextZoom = Math.max(1.0, Math.min(6.0, viewerZoom * Number(factor || 1)));
      if (!Number.isFinite(nextZoom)) return;
      viewerZoom = nextZoom;
      if (viewerZoom <= 1.001) {
        viewerZoom = 1.0;
        viewerPanX = 0;
        viewerPanY = 0;
      }
      applyViewerTransform();
    }

    function resetViewerZoom() {
      viewerZoom = 1.0;
      viewerPanX = 0;
      viewerPanY = 0;
      applyViewerTransform();
    }

    function canvasPointFromEvent(evt) {
      const rect = canvas.getBoundingClientRect();
      return {
        x: Math.max(0, Math.min(DISPLAY_SIZE, (evt.clientX - rect.left) * (DISPLAY_SIZE / rect.width))),
        y: Math.max(0, Math.min(DISPLAY_SIZE, (evt.clientY - rect.top) * (DISPLAY_SIZE / rect.height))),
      };
    }

    function computeMeasurementMm(p1, p2) {
      const shape = meta?.shape || [];
      const spacing = meta?.spacing || [];
      if (shape.length < 2 || spacing.length < 2) return null;
      const xdim = Number(shape[0]);
      const ydim = Number(shape[1]);
      const sx = Number(spacing[0]);
      const sy = Number(spacing[1]);
      if (![xdim, ydim, sx, sy].every(Number.isFinite) || xdim <= 0 || ydim <= 0 || sx <= 0 || sy <= 0) {
        return null;
      }
      const dxMm = ((p2.x - p1.x) / DISPLAY_SIZE) * xdim * sx;
      const dyMm = ((p2.y - p1.y) / DISPLAY_SIZE) * ydim * sy;
      return Math.sqrt(dxMm * dxMm + dyMm * dyMm);
    }

    function updateMeasurementBadge() {
      const badge = qs("measurementBadge");
      const btn = qs("measure_toggle_btn");
      if (btn) btn.classList.toggle("measureActive", measureMode);
      if (!badge) return;
      if (measurementResult?.distanceMm != null) {
        const mm = measurementResult.distanceMm;
        badge.innerText = `Measurement: ${mm.toFixed(1)} mm (${(mm / 10).toFixed(2)} cm)`;
      } else if (measureMode && measurePoints.length === 1) {
        badge.innerText = "Measurement: select endpoint";
      } else if (measureMode) {
        badge.innerText = "Measurement: select start point";
      } else {
        badge.innerText = "Measurement: --";
      }
    }

    function drawMeasurementOverlay() {
      const points = measurementResult?.points || measurePoints;
      if (!points || !points.length || !imageLoaded) return;
      ctx.save();
      ctx.lineWidth = 1.25;
      ctx.strokeStyle = "rgba(43, 127, 151, 0.95)";
      ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
      ctx.shadowColor = "rgba(0, 0, 0, 0.45)";
      ctx.shadowBlur = 2;
      for (const p of points) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 2, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
      if (points.length >= 2) {
        const [p1, p2] = points;
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();
        if (measurementResult?.distanceMm != null) {
          const label = `${measurementResult.distanceMm.toFixed(1)} mm`;
          const mx = (p1.x + p2.x) / 2;
          const my = (p1.y + p2.y) / 2;
          ctx.font = "700 11px ui-sans-serif, system-ui, sans-serif";
          const width = ctx.measureText(label).width + 10;
          ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
          ctx.shadowBlur = 4;
          ctx.fillRect(mx - width / 2, my - 22, width, 16);
          ctx.shadowBlur = 0;
          ctx.fillStyle = "rgba(43, 70, 84, 0.98)";
          ctx.fillText(label, mx - width / 2 + 5, my - 10);
        }
      }
      ctx.restore();
    }

    function resetMeasurement(redraw = true) {
      measurePoints = [];
      measurementResult = null;
      updateMeasurementBadge();
      if (redraw && meta?.loaded) scheduleSliceRefresh();
    }

    function clearMeasurement() {
      resetMeasurement(true);
    }

    function toggleMeasurementMode() {
      measureMode = !measureMode;
      resetMeasurement(false);
      updateMeasurementBadge();
      setStatus(measureMode ? "Measurement mode enabled. Click two points on the current axial slice." : "Measurement mode disabled.");
      if (meta?.loaded) scheduleSliceRefresh();
    }

    function handleMeasurementClick(evt) {
      if (!meta?.loaded || !imageLoaded) return;
      const p = canvasPointFromEvent(evt);
      if (measurePoints.length >= 2 || measurementResult) {
        measurePoints = [];
        measurementResult = null;
      }
      measurePoints.push(p);
      if (measurePoints.length === 2) {
        const distanceMm = computeMeasurementMm(measurePoints[0], measurePoints[1]);
        measurementResult = {
          points: [...measurePoints],
          distanceMm,
          slotKey: activeSlotKey(),
          slice: currentK,
        };
        setStatus(distanceMm == null ? "Measurement complete, but spacing metadata is unavailable." : `Measurement: ${distanceMm.toFixed(1)} mm.`);
      }
      updateMeasurementBadge();
      scheduleSliceRefresh();
    }

    function resetClientSliceCache() {
      sliceRequestSeq++;
      if (activeSliceAbortController) {
        activeSliceAbortController.abort();
        activeSliceAbortController = null;
      }
      for (const url of sliceImageCache.values()) {
        URL.revokeObjectURL(url);
      }
      sliceImageCache.clear();
      pendingSlicePrefetch.clear();
    }

    function clearActiveVolume() {
      activeVolumeSeq++;
      offscreenCanvas.width = 0;
      activeVolume = null;
      reusableImageData = null;
      if (pendingFrame != null) {
        window.cancelAnimationFrame(pendingFrame);
        pendingFrame = null;
      }
    }

    function parseShapeHeader(headerValue) {
      const parts = String(headerValue || "").split(",").map((v) => parseInt(v, 10));
      if (parts.length !== 3 || parts.some((v) => !Number.isFinite(v) || v <= 0)) {
        throw new Error("Invalid volume shape returned by the server.");
      }
      return parts;
    }

    async function loadActiveVolume() {
      if (!meta?.loaded) {
        clearActiveVolume();
        return null;
      }
      const slotKey = activeSlotKey();
      const { wl, ww } = windowValues();
      if (
        activeVolume?.slotKey === slotKey
        && (!activeVolume.window || (Math.abs(Number(activeVolume.window.wl) - wl) < 0.01 && Math.abs(Number(activeVolume.window.ww) - ww) < 0.01))
      ) {
        return activeVolume;
      }
      const seq = ++activeVolumeSeq;
      const controller = new AbortController();
      const timeoutId = window.setTimeout(() => controller.abort(), 120000);
      try {
        const res = await api(
          `/api/active_scan_volume?wl=${encodeURIComponent(wl)}&ww=${encodeURIComponent(ww)}`,
          { signal: controller.signal },
        );
        if (!res.ok) {
          let detail = "Failed to load the active scan volume.";
          try {
            const payload = await res.json();
            detail = payload.detail || payload.error || detail;
          } catch (_) {}
          throw new Error(detail);
        }
        const shape = parseShapeHeader(res.headers.get("X-Shape"));
        const responseSlotKey = res.headers.get("X-Slot-Key") || slotKey;
        const dtype = String(res.headers.get("X-Dtype") || "int16").toLowerCase();
        const buffer = await res.arrayBuffer();
        if (seq !== activeVolumeSeq || responseSlotKey !== activeSlotKey()) return null;
        activeVolume = {
          slotKey: responseSlotKey,
          shape,
          dtype,
          ct: dtype === "uint8" ? new Uint8Array(buffer) : new Int16Array(buffer),
          window: {
            wl: parseFloat(res.headers.get("X-Window-WL") || String(windowValues().wl)),
            ww: parseFloat(res.headers.get("X-Window-WW") || String(windowValues().ww)),
          },
          roi: null,
        };
        offscreenCanvas.width = shape[0];
        offscreenCanvas.height = shape[1];
        reusableImageData = offscreenCtx.createImageData(shape[0], shape[1]);
        await loadActiveRoi();
        return activeVolume;
      } catch (err) {
        if (err?.name === "AbortError") {
          throw new Error("Timed out while loading the cached scan volume.");
        }
        throw err;
      } finally {
        window.clearTimeout(timeoutId);
      }
    }

    async function maybeLoadActiveVolume() {
      return await loadActiveVolume();
    }

    async function loadActiveRoi() {
      if (!meta?.loaded || !activeVolume || activeVolume.slotKey !== activeSlotKey()) return;
      const seq = activeVolumeSeq;
      const res = await api("/api/active_scan_roi");
      if (res.status === 204) {
        if (seq === activeVolumeSeq && activeVolume?.slotKey === activeSlotKey()) {
          activeVolume.roi = null;
        }
        return;
      }
      if (!res.ok) {
        let detail = "Failed to load the ROI overlay.";
        try {
          const payload = await res.json();
          detail = payload.detail || payload.error || detail;
        } catch (_) {}
        throw new Error(detail);
      }
      const shape = parseShapeHeader(res.headers.get("X-Shape"));
      const responseSlotKey = res.headers.get("X-Slot-Key") || activeSlotKey();
      const buffer = await res.arrayBuffer();
      if (seq !== activeVolumeSeq || !activeVolume || responseSlotKey !== activeVolume.slotKey) return;
      if (shape.join(",") !== activeVolume.shape.join(",")) {
        throw new Error("ROI shape does not match the active scan shape.");
      }
      activeVolume.roi = new Uint8Array(buffer);
    }

    function renderSliceFromActiveVolume() {
      if (!meta?.loaded || !activeVolume || activeVolume.slotKey !== activeSlotKey()) return false;
      const [xdim, ydim, zdim] = activeVolume.shape;
      if (!zdim || currentK < 0 || currentK >= zdim) return false;
      if (!reusableImageData || reusableImageData.width !== xdim || reusableImageData.height !== ydim) {
        offscreenCanvas.width = xdim;
        offscreenCanvas.height = ydim;
        reusableImageData = offscreenCtx.createImageData(xdim, ydim);
      }
      const { wl, ww } = windowValues();
      const lo = wl - ww / 2.0;
      const hi = wl + ww / 2.0;
      const denom = hi - lo + 1e-6;
      const data = reusableImageData.data;
      const ct = activeVolume.ct;
      const roi = showLesionOverlay ? activeVolume.roi : null;
      const roiBounds = showLesionOverlay ? meta?.slots?.[activeSlotKey()]?.roi_bounds_ijk : null;
      const isPrewindowed = activeVolume.dtype === "uint8";
      if (isPrewindowed) {
        const sourceWindow = activeVolume.window || {};
        if (Math.abs(Number(sourceWindow.wl) - wl) > 0.01 || Math.abs(Number(sourceWindow.ww) - ww) > 0.01) {
          return false;
        }
      }
      let px = 0;
      for (let j = 0; j < ydim; j += 1) {
        for (let i = 0; i < xdim; i += 1) {
          const idx = ((i * ydim + j) * zdim) + currentK;
          let gray;
          if (isPrewindowed) {
            gray = ct[idx];
          } else {
            let value = ct[idx];
            if (value < lo) value = lo;
            if (value > hi) value = hi;
            gray = Math.max(0, Math.min(255, Math.round(((value - lo) / denom) * 255.0)));
          }
          let r = gray;
          let g = gray;
          let b = gray;
          if ((roi && roi[idx] > 0) || roiBoundsContain(roiBounds, i, j, currentK)) {
            r = Math.round((1.0 - 0.28) * gray + 0.28 * 237.0);
            g = Math.round((1.0 - 0.28) * gray + 0.28 * 99.0);
            b = Math.round((1.0 - 0.28) * gray + 0.28 * 71.0);
          }
          data[px] = r;
          data[px + 1] = g;
          data[px + 2] = b;
          data[px + 3] = 255;
          px += 4;
        }
      }
      offscreenCtx.putImageData(reusableImageData, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(offscreenCanvas, 0, 0, canvas.width, canvas.height);
      imageLoaded = true;
      drawSeedOverlay();
      drawMeasurementOverlay();
      return true;
    }

    function roiBoundsContain(bounds, i, j, k) {
      if (!Array.isArray(bounds) || bounds.length !== 6) return false;
      const vals = bounds.map((v) => Number(v));
      if (vals.some((v) => !Number.isFinite(v))) return false;
      const [i0, i1, j0, j1, k0, k1] = vals;
      return i >= i0 && i <= i1 && j >= j0 && j <= j1 && k >= k0 && k <= k1;
    }

    function sliceCacheKey(slotKey, k, wl, ww) {
      return `${slotKey}|${Number(k)}|${Number(wl).toFixed(2)}|${Number(ww).toFixed(2)}|roi=${showLesionOverlay ? 1 : 0}`;
    }

    function rememberSliceUrl(key, url) {
      if (sliceImageCache.has(key)) {
        URL.revokeObjectURL(sliceImageCache.get(key));
        sliceImageCache.delete(key);
      }
      sliceImageCache.set(key, url);
      while (sliceImageCache.size > SLICE_IMAGE_CACHE_LIMIT) {
        const oldestKey = sliceImageCache.keys().next().value;
        if (oldestKey == null) break;
        const oldestUrl = sliceImageCache.get(oldestKey);
        if (oldestUrl) URL.revokeObjectURL(oldestUrl);
        sliceImageCache.delete(oldestKey);
      }
    }

    async function fetchSliceUrl(k, options = {}) {
      if (!meta?.loaded) return null;
      const seq = sliceRequestSeq;
      const { prefetch = false } = options;
      const { wl, ww } = windowValues();
      const key = sliceCacheKey(activeSlotKey(), k, wl, ww);
      const cached = sliceImageCache.get(key);
      if (cached) {
        sliceImageCache.delete(key);
        sliceImageCache.set(key, cached);
        return cached;
      }
      if (prefetch && pendingSlicePrefetch.has(key)) return null;

      let controller = null;
      if (prefetch) {
        pendingSlicePrefetch.add(key);
      } else {
        if (activeSliceAbortController) activeSliceAbortController.abort();
        controller = new AbortController();
        activeSliceAbortController = controller;
      }

      try {
        const res = await api(
          `/api/slice?k=${Number(k)}&wl=${encodeURIComponent(wl)}&ww=${encodeURIComponent(ww)}&roi=${showLesionOverlay ? "true" : "false"}`,
          controller ? { signal: controller.signal } : undefined,
        );
        if (!res.ok) {
          let detail = "Failed to load the current slice.";
          try {
            const payload = await res.json();
            detail = payload.detail || payload.error || detail;
          } catch (_) {}
          throw new Error(detail);
        }
        const blob = await res.blob();
        if (seq !== sliceRequestSeq || !meta?.loaded) return null;
        const url = URL.createObjectURL(blob);
        rememberSliceUrl(key, url);
        return url;
      } catch (err) {
        if (err?.name === "AbortError") return null;
        throw err;
      } finally {
        if (prefetch) {
          pendingSlicePrefetch.delete(key);
        } else if (activeSliceAbortController === controller) {
          activeSliceAbortController = null;
        }
      }
    }

    function prefetchNearbySlices() {
      if (!meta?.loaded) return;
      const z = meta?.viewer?.z_slices || 0;
      if (!z) return;
      for (let offset = 1; offset <= SLICE_PREFETCH_RADIUS; offset += 1) {
        const prevK = currentK - offset;
        const nextK = currentK + offset;
        if (prevK >= 0) fetchSliceUrl(prevK, { prefetch: true }).catch(() => {});
        if (nextK < z) fetchSliceUrl(nextK, { prefetch: true }).catch(() => {});
      }
    }

    function drawSeedOverlay() {
      return;
    }

    function hydrateSlotPositions() {
      for (const slotKey of ["preop", "earlier1", "earlier2"]) {
        const slot = meta?.slots?.[slotKey];
        if (slot?.shape?.length === 3 && slotKByKey[slotKey] == null) {
          slotKByKey[slotKey] = slot.current_k ?? Math.floor(slot.shape[2] / 2);
        }
      }
    }

    async function prepareCase() {
      if (!qs("preop_scan_upload").files.length) {
        qs("caseError").innerText = "Select a DICOM folder for the most recent scan.";
        return;
      }
      qs("caseError").innerText = "";
      showOverlay("Converting local CT scans...");
      try {
        const form = new FormData();
        const selected = slots.filter(key => qs(key + "_scan_upload").files.length);
        for (const key of selected) {
          const input = qs(key + "_scan_upload");
          for (const file of input.files) {
            if (file.name.startsWith(".") || file.name.toUpperCase() === "DICOMDIR") continue;
            // Skip unrelated files. Extensionless DICOM exports use the Part 10 signature.
            if (!/\.(dcm|dicom|ima)$/i.test(file.name)
                && await file.slice(128, 132).text() !== "DICM") continue;
            form.append(key, file, "slice.dcm");
          }
          if (!form.has(key)) throw new Error("No DICOM slices found in a selected folder.");
          if (selected.length > 1) form.append(key + "_date", qs(key + "_scan_date").value);
        }
        clearInputs();
        const res = await api("/api/prepare_case", {method:"POST", body:form});
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Unable to load the scans.");
        meta = data;
        qs("scanInputs").classList.add("hidden");
        resetClientSliceCache();
        clearActiveVolume();
        resetViewerZoom();
        slotKByKey = {};
        hydrateSlotPositions();
        center = meta.center_vox_ijk || null;
        currentK = slotKByKey[activeSlotKey()] ?? meta?.viewer?.current_k ?? 0;
        updateSliderBounds();
        updateSliceBadge();
        updateSeedBadge();
        updateScanBadges();
        renderPredictionCard();
        clearPatchViews();
        setPatchNote("Click the tumor center on the current scan, then generate the patch preview.");
        setStatus("Click the tumor center, then generate the patch preview.");
        await loadActiveVolume();
        await refreshSlice();
      } catch (err) {
        clearLocalUiState();
        const cleared = await api("/api/reset_session", {method:"POST"}).catch(() => null);
        qs("caseError").innerText = cleared?.ok || cleared?.status === 409 ? err.message
          : "Upload failed. Server cleanup not confirmed. Close the server and check the workspace.";
        setStatus(err.message);
      } finally {
        hideOverlay();
      }
    }

    async function refreshSlice() {
      updateWindowBadge();
      updateSliceBadge();
      if (!meta?.loaded) {
        clearCanvas();
        return;
      }
      slotKByKey[activeSlotKey()] = currentK;
      if (renderSliceFromActiveVolume()) {
        return;
      }
      const requestSeq = ++sliceRequestSeq;
      try {
        const url = await fetchSliceUrl(currentK);
        if (!url || requestSeq !== sliceRequestSeq) return;
        const img = new Image();
        img.onload = () => {
          if (requestSeq !== sliceRequestSeq) return;
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
          imageLoaded = true;
          drawSeedOverlay();
          drawMeasurementOverlay();
          prefetchNearbySlices();
        };
        img.onerror = () => {
          if (requestSeq !== sliceRequestSeq) return;
          setStatus("Failed to refresh the current slice.");
        };
        img.src = url;
      } catch (err) {
        if (requestSeq !== sliceRequestSeq) return;
        setStatus(String(err.message || err));
      }
    }

    function scheduleSliceRefresh() {
      if (pendingTimer) window.clearTimeout(pendingTimer);
      if (pendingFrame != null) {
        window.cancelAnimationFrame(pendingFrame);
        pendingFrame = null;
      }
      if (activeVolume && activeVolume.slotKey === activeSlotKey()) {
        pendingFrame = window.requestAnimationFrame(() => {
          pendingFrame = null;
          refreshSlice();
        });
        return;
      }
      pendingTimer = window.setTimeout(() => {
        refreshSlice();
      }, THROTTLE_MS);
    }

    function schedulePatchRefresh() {
      if (pendingTimer) window.clearTimeout(pendingTimer);
      pendingTimer = window.setTimeout(() => {
        refreshSlice();
        if (meta?.patch_ready) refreshPatchViews();
      }, THROTTLE_MS);
    }

    async function setCenterOnCanvas(evt) {
      if (!meta?.loaded || !imageLoaded) return;
      meta.prediction = null;
      renderPredictionCard();
      const rect = canvas.getBoundingClientRect();
      const x = (evt.clientX - rect.left) * DISPLAY_SIZE / rect.width;
      const y = (evt.clientY - rect.top) * DISPLAY_SIZE / rect.height;
      showOverlay("Saving the seed position...");
      try {
        const res = await api("/api/set_center", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ x, y, k: currentK }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || data.error || "Failed to save the seed.");
        center = data.center_vox_ijk;
        meta = data;
        resetClientSliceCache();
        clearPatchViews();
        renderPredictionCard();
        await loadActiveRoi();
        slotKByKey[activeSlotKey()] = currentK;
        updateSeedBadge();
        renderPredictionCard();
        setPatchNote("Seed saved. Generate the patch preview to refresh axial, coronal, and sagittal views.");
        setStatus(`Seed saved at i=${Math.round(center[0])}, j=${Math.round(center[1])}, k=${Math.round(center[2])}.`);
        clearPatchViews();
        await refreshSlice();
      } catch (err) {
        setStatus(String(err.message || err));
      } finally {
        hideOverlay();
      }
    }

    async function clearCenter() {
      if (!meta?.loaded) return;
      showOverlay("Clearing the seed...");
      try {
        const res = await api("/api/clear_center", { method: "POST" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || data.error || "Failed to clear the seed.");
        meta = data;
        center = null;
        resetClientSliceCache();
        if (activeVolume && activeVolume.slotKey === activeSlotKey()) {
          activeVolume.roi = null;
        }
        currentK = slotKByKey[activeSlotKey()] ?? meta?.viewer?.current_k ?? 0;
        updateSeedBadge();
        updateScanBadges();
        renderPredictionCard();
        clearPatchViews();
        setPatchNote("Seed cleared. Click the current scan to place a new seed.");
        setStatus("Seed cleared.");
        await refreshSlice();
      } catch (err) {
        setStatus(String(err.message || err));
      } finally {
        hideOverlay();
      }
    }

    async function makePatch() {
      if (!meta?.loaded) {
        setStatus("Load the scans first.");
        return;
      }
      if (!center) {
        setStatus("Select the tumor seed before generating the patch.");
        return;
      }
      showOverlay("Generating the patch preview...");
      try {
        meta.prediction = null;
        renderPredictionCard();
        const res = await api("/api/make_patch", {method:"POST"});
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed to create the patch.");
        meta = data;
        refreshPatchViews();
        renderPredictionCard();
        setPatchNote("Patch ready.");
        setStatus(`Patch preview generated for ${meta?.active_slot_label || "the current scan"}.`);
      } catch (err) {
        setStatus(String(err.message || err));
      } finally {
        hideOverlay();
      }
    }

    function refreshPatchViews() {
      clearPatchViews();
      if (!meta?.patch_ready) return;
      const seq = patchRequest;
      const { wl, ww } = windowValues();
      for (const plane of ["axial", "coronal", "sagittal"]) {
        const img = qs("patch_" + plane);
        api("/api/patch_view?" + new URLSearchParams({wl, ww, plane}))
          .then(res => { if (!res.ok) throw new Error(); return res.blob(); })
          .then(blob => {
            if (seq !== patchRequest) return;
            img.onload = () => img.classList.add("isReady");
            img.src = URL.createObjectURL(blob);
          })
          .catch(() => { if (seq === patchRequest) setPatchNote("Patch preview unavailable."); });
      }
    }

    function clearPatchViews() {
      patchRequest++;
      for (const id of ["patch_axial", "patch_coronal", "patch_sagittal"]) {
        const img = qs(id);
        img.onload = null;
        if (img.src.startsWith("blob:")) URL.revokeObjectURL(img.src);
        img.classList.remove("isReady");
        img.removeAttribute("src");
      }
    }

    async function runPrediction() {
      if (!meta?.loaded) {
        setStatus("Load the scans first.");
        return;
      }
      const missing = activeEnabledSlotKeys().filter((slotKey) => !meta?.slots?.[slotKey]?.patch_ready);
      if (missing.length) {
        setStatus("Generate a patch on every scan first.");
        return;
      }
      meta.prediction = null;
      renderPredictionCard();
      qs("caseError").innerText = "";
      showOverlay("Running prediction...");
      try {
        const res = await api("/api/predict", { method: "POST" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || data.error || "Prediction failed.");
        if (data.status !== "complete" || !Number.isFinite(data.score) || data.score < 0 || data.score > 1)
          throw new Error("No valid score was returned.");
        meta.prediction = data;
        renderPredictionCard();
        setStatus("Prediction complete.");
        qs("prediction_section").scrollIntoView({block:"nearest"});
      } catch (err) {
        qs("caseError").innerText = err.message;
        setStatus(err.message);
      } finally {
        hideOverlay();
      }
    }

    function escapeHtml(text) {
      return String(text)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;");
    }

    function syncSliderFromInput() {
      currentK = parseInt(qs("slider").value || "0");
      if (meta?.viewer) meta.viewer.current_k = currentK;
      slotKByKey[activeSlotKey()] = currentK;
      resetMeasurement(false);
      scheduleSliceRefresh();
    }

    async function switchToSlot(slotKey) {
      if (!meta?.loaded || slotKey === activeSlotKey()) return;
      slotKByKey[activeSlotKey()] = currentK;
      showOverlay("Switching scan...");
      try {
        const res = await api("/api/set_active_slot", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ slot_key: slotKey }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || data.error || "Failed to switch scans.");
        meta = data;
        center = meta.center_vox_ijk || null;
        clearActiveVolume();
        resetViewerZoom();
        currentK = slotKByKey[slotKey] ?? meta?.viewer?.current_k ?? 0;
        resetMeasurement(false);
        updateSliderBounds();
        updateSliceBadge();
        updateSeedBadge();
        updateScanBadges();
        renderPredictionCard();
        if (meta.patch_ready) refreshPatchViews();
        else clearPatchViews();
        setStatus(`Viewing ${meta?.active_slot_label || slotKey}.`);
        await maybeLoadActiveVolume();
        await refreshSlice();
      } catch (err) {
        setStatus(String(err.message || err));
      } finally {
        hideOverlay();
      }
    }

    function goPrevScan() {
      const enabled = activeEnabledSlotKeys();
      const idx = enabled.indexOf(activeSlotKey());
      if (idx > 0) switchToSlot(enabled[idx - 1]);
    }

    function goNextScan() {
      const enabled = activeEnabledSlotKeys();
      const idx = enabled.indexOf(activeSlotKey());
      if (idx >= 0 && idx < enabled.length - 1) switchToSlot(enabled[idx + 1]);
    }

    async function handleCanvasClick(evt) {
      if (panMovedSincePointerDown) {
        panMovedSincePointerDown = false;
        return;
      }
      if (measureMode) {
        handleMeasurementClick(evt);
        return;
      }
      await setCenterOnCanvas(evt);
    }

    canvas.addEventListener("pointerdown", (evt) => {
      if (viewerZoom <= 1.001 || measureMode || evt.button !== 0) return;
      panDrag = {
        pointerId: evt.pointerId,
        startX: evt.clientX,
        startY: evt.clientY,
        panX: viewerPanX,
        panY: viewerPanY,
      };
      panMovedSincePointerDown = false;
      canvas.classList.add("isPanning");
      canvas.setPointerCapture?.(evt.pointerId);
      evt.preventDefault();
    });

    canvas.addEventListener("pointermove", (evt) => {
      if (!panDrag || panDrag.pointerId !== evt.pointerId) return;
      const dx = evt.clientX - panDrag.startX;
      const dy = evt.clientY - panDrag.startY;
      if (Math.abs(dx) + Math.abs(dy) > 3) panMovedSincePointerDown = true;
      viewerPanX = panDrag.panX + dx;
      viewerPanY = panDrag.panY + dy;
      applyViewerTransform();
      evt.preventDefault();
    });

    function endCanvasPan(evt) {
      if (!panDrag || panDrag.pointerId !== evt.pointerId) return;
      canvas.releasePointerCapture?.(evt.pointerId);
      panDrag = null;
      canvas.classList.remove("isPanning");
      applyViewerTransform();
      evt.preventDefault();
    }

    canvas.addEventListener("pointerup", endCanvasPan);
    canvas.addEventListener("pointercancel", endCanvasPan);
    canvas.addEventListener("click", handleCanvasClick);
    canvas.addEventListener("wheel", (evt) => {
      if (!meta?.loaded) return;
      evt.preventDefault();
      const z = meta?.viewer?.z_slices || 0;
      if (!z) return;
      const delta = evt.deltaY > 0 ? 1 : -1;
      currentK = Math.max(0, Math.min(z - 1, currentK + delta));
      qs("slider").value = currentK;
      updateSliceBadge();
      slotKByKey[activeSlotKey()] = currentK;
      resetMeasurement(false);
      scheduleSliceRefresh();
    }, { passive: false });
    qs("slider").addEventListener("input", syncSliderFromInput);
    qs("wl").addEventListener("input", () => {
      updateWindowBadge();
      clearActiveVolume();
      schedulePatchRefresh();
    });
    qs("ww").addEventListener("input", () => {
      updateWindowBadge();
      clearActiveVolume();
      schedulePatchRefresh();
    });
    qs("roi_overlay_toggle").addEventListener("change", () => {
      showLesionOverlay = !!qs("roi_overlay_toggle").checked;
      resetClientSliceCache();
      scheduleSliceRefresh();
    });


    window.addEventListener("keydown", (evt) => {
      if (qs("overlay").style.display === "flex" || evt.target instanceof HTMLInputElement) return;
      if (evt.key === "ArrowLeft" && meta?.loaded) {
        evt.preventDefault();
        goPrevScan();
        return;
      }
      if (evt.key === "ArrowRight" && meta?.loaded) {
        evt.preventDefault();
        goNextScan();
        return;
      }
    });
    window.addEventListener("pagehide", () => {
      api("/api/reset_session", {method:"POST", keepalive:true}).catch(() => {});
      clearLocalUiState();
    });
    clearLocalUiState();
    applyViewerTransform();
    updateMeasurementBadge();
  </script>
</body>
</html>
"""
