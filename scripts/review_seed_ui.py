#!/usr/bin/env python3
"""
Stage 10b: Manual ROI review UI operating on explicit manifest/joblist paths.
"""

from __future__ import annotations

import io
import json
import os
import time
from datetime import datetime
from html import escape as html_escape
from pathlib import Path
from typing import Any, Dict, List, Optional

import nibabel as nib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel


DISPLAY_SIZE = 512
JPEG_QUALITY = 65
DEFAULT_WL = -600.0
DEFAULT_WW = 1600.0
DEFAULT_JOBS_TSV = str(os.environ.get("ROI_REVIEW_JOBS_TSV", "")).strip()
THROTTLE_MS = 70
CUBE_EDGE_MM = 50.0
LOBECODES = ["RUL", "RML", "RLL", "LUL", "LLL"]
CONTRAST_STATUSES = ["unknown", "noncontrast", "contrast"]


def clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def read_jobs_tsv(jobs_tsv: Path) -> List[Dict[str, str]]:
    import csv

    if not jobs_tsv.exists():
        raise FileNotFoundError(f"jobs_tsv not found: {jobs_tsv}")
    with jobs_tsv.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = [{str(k): str(v or "") for k, v in row.items()} for row in reader]
    if not rows:
        raise RuntimeError(f"No rows parsed from jobs_tsv: {jobs_tsv}")
    return rows


def write_jobs_tsv(jobs_tsv: Path, rows: List[Dict[str, str]]) -> None:
    import csv

    if not rows:
        raise RuntimeError(f"No rows to write for jobs_tsv: {jobs_tsv}")
    fieldnames = list(rows[0].keys())
    jobs_tsv.parent.mkdir(parents=True, exist_ok=True)
    with jobs_tsv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def safe_load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def safe_write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def affine_xyz_mm(aff: np.ndarray, x: float, y: float, z: float) -> List[float]:
    p = np.array([float(x), float(y), float(z), 1.0], dtype=np.float64)
    q = aff @ p
    return [float(q[0]), float(q[1]), float(q[2])]


def voxel_spacings_from_affine(aff: np.ndarray) -> tuple[float, float, float]:
    sx = max(float(np.linalg.norm(aff[:3, 0])), 1e-6)
    sy = max(float(np.linalg.norm(aff[:3, 1])), 1e-6)
    sz = max(float(np.linalg.norm(aff[:3, 2])), 1e-6)
    return sx, sy, sz


def cube_mask_mm(
    shape_xyz: tuple[int, int, int],
    affine: np.ndarray,
    center_ijk: tuple[float, float, float],
    edge_mm: float = CUBE_EDGE_MM,
) -> np.ndarray:
    xdim, ydim, zdim = shape_xyz
    ci, cj, ck = [float(x) for x in center_ijk]
    sx, sy, sz = voxel_spacings_from_affine(affine)
    half = float(edge_mm) / 2.0
    ri = int(np.ceil(half / sx))
    rj = int(np.ceil(half / sy))
    rk = int(np.ceil(half / sz))

    i0 = clamp(int(np.floor(ci - ri)), 0, xdim - 1)
    i1 = clamp(int(np.ceil(ci + ri)), 0, xdim - 1)
    j0 = clamp(int(np.floor(cj - rj)), 0, ydim - 1)
    j1 = clamp(int(np.ceil(cj + rj)), 0, ydim - 1)
    k0 = clamp(int(np.floor(ck - rk)), 0, zdim - 1)
    k1 = clamp(int(np.ceil(ck + rk)), 0, zdim - 1)

    out = np.zeros((xdim, ydim, zdim), dtype=np.uint8)
    out[i0:i1 + 1, j0:j1 + 1, k0:k1 + 1] = 1
    return out


def window_hu_to_u8(img: np.ndarray, wl: float, ww: float) -> np.ndarray:
    lo = wl - ww / 2.0
    hi = wl + ww / 2.0
    x = np.clip(img, lo, hi)
    x = (x - lo) / (hi - lo + 1e-6)
    return (x * 255.0).astype(np.uint8)


def overlay_two_masks_rgb(
    ct_u8: np.ndarray,
    lobe_mask: np.ndarray,
    cube_mask: np.ndarray,
    alpha_lobe: float = 0.18,
    alpha_cube: float = 0.30,
) -> np.ndarray:
    h, w = ct_u8.shape
    rgb = np.stack([ct_u8, ct_u8, ct_u8], axis=-1).astype(np.float32)

    lobe = lobe_mask.astype(bool)
    green = np.zeros((h, w, 3), dtype=np.float32)
    green[..., 1] = 255.0
    rgb[lobe] = (1.0 - alpha_lobe) * rgb[lobe] + alpha_lobe * green[lobe]

    cube = cube_mask.astype(bool)
    red = np.zeros((h, w, 3), dtype=np.float32)
    red[..., 0] = 255.0
    rgb[cube] = (1.0 - alpha_cube) * rgb[cube] + alpha_cube * red[cube]
    return rgb.astype(np.uint8)


app = FastAPI()
_case_cache: Dict[str, Dict[str, Any]] = {}
_jobs_cache: Dict[str, Dict[str, Any]] = {}


def jobs_for(jobs_tsv: str) -> List[Dict[str, str]]:
    path = Path(jobs_tsv).expanduser().resolve()
    cache_key = str(path)
    stat = path.stat()
    cached = _jobs_cache.get(cache_key)
    if cached and cached.get("mtime_ns") == stat.st_mtime_ns and cached.get("size") == stat.st_size:
        cached["last_access"] = time.time()
        return cached["rows"]

    rows = read_jobs_tsv(path)
    _jobs_cache[cache_key] = {
        "rows": rows,
        "mtime_ns": stat.st_mtime_ns,
        "size": stat.st_size,
        "last_access": time.time(),
    }
    return rows


def update_cached_job_review_status(jobs_tsv: str, idx: int, review_status: str) -> None:
    path = str(Path(jobs_tsv).expanduser().resolve())
    cached = _jobs_cache.get(path)
    if not cached:
        return
    rows = cached.get("rows", [])
    if 0 <= idx < len(rows):
        rows[idx]["review_status"] = str(review_status or "").strip()


def persist_job_review_status(jobs_tsv: str, idx: int, review_status: str) -> None:
    path = Path(jobs_tsv).expanduser().resolve()
    rows = read_jobs_tsv(path)
    if not (0 <= idx < len(rows)):
        raise IndexError(f"idx out of range 0..{len(rows)-1}")
    rows[idx]["review_status"] = str(review_status or "").strip()
    write_jobs_tsv(path, rows)
    stat = path.stat()
    _jobs_cache[str(path)] = {
        "rows": rows,
        "mtime_ns": stat.st_mtime_ns,
        "size": stat.st_size,
        "last_access": time.time(),
    }


def case_key(jobs_tsv: str, idx: int) -> str:
    return f"{Path(jobs_tsv).expanduser().resolve()}::{idx}"


def load_case(jobs_tsv: str, idx: int) -> Dict[str, Any]:
    key = case_key(jobs_tsv, idx)
    if key in _case_cache:
        _case_cache[key]["last_access"] = time.time()
        return _case_cache[key]

    rows = jobs_for(jobs_tsv)
    if not (0 <= idx < len(rows)):
        raise IndexError(f"idx out of range 0..{len(rows)-1}")
    row = rows[idx]

    nifti_path = Path(row["nifti_path"]).resolve()
    lobe_mask_path = Path(row["lobe_mask_path"]).resolve()
    seed_json_path = Path(row["seed_json_path"]).resolve()
    cube_mask_path = Path(row["cube_mask_path"]).resolve()

    ct_img = nib.load(str(nifti_path))
    lobe_img = nib.load(str(lobe_mask_path))
    ct = np.asanyarray(ct_img.dataobj).astype(np.float32, copy=False)
    lobe = (np.asanyarray(lobe_img.dataobj) > 0).astype(np.uint8, copy=False)
    if ct.shape[:3] != lobe.shape[:3]:
        raise RuntimeError(f"Shape mismatch: CT {ct.shape[:3]} vs lobe {lobe.shape[:3]}")

    cube = np.zeros(ct.shape[:3], dtype=np.uint8)
    cube_exists = seed_json_path.exists() and cube_mask_path.exists()
    if cube_mask_path.exists():
        try:
            cube_img = nib.load(str(cube_mask_path))
            c = (np.asanyarray(cube_img.dataobj) > 0).astype(np.uint8, copy=False)
            if c.shape[:3] == ct.shape[:3]:
                cube = c
        except Exception:
            cube_exists = False

    payload = safe_load_json(seed_json_path)
    seed = payload.get("seed", {}) if isinstance(payload, dict) else {}
    review = payload.get("review", {}) if isinstance(payload, dict) else {}
    effective_review_status = ""
    corrected_lesion_lobe = ""
    original_lesion_lobe = str(row.get("lesion_lobe", "")).strip().upper()
    original_contrast_status = str(row.get("contrast_status", "unknown") or "unknown").strip().lower()
    corrected_contrast_status = original_contrast_status or "unknown"
    contrast_status_source = str(row.get("contrast_status_source", "")).strip()
    contrast_status_reason = str(row.get("contrast_status_reason", "")).strip()
    contrast_needs_review = int(str(row.get("contrast_needs_review", "0") or "0") == "1")
    ground_truth_mismatch_flag = int(str(row.get("ground_truth_mismatch_flag", "0") or "0") in {"1", "true", "True"})
    ground_truth_mismatch_note = str(row.get("ground_truth_mismatch_note", "")).strip()
    if isinstance(review, dict):
        effective_review_status = str(review.get("review_status", "")).strip()
        corrected_lesion_lobe = str(review.get("corrected_lesion_lobe", "")).strip().upper()
        corrected_contrast_status = str(review.get("corrected_contrast_status", "")).strip().lower() or corrected_contrast_status
        if str(review.get("original_contrast_status", "")).strip():
            original_contrast_status = str(review.get("original_contrast_status", "")).strip().lower()
        if str(review.get("original_lesion_lobe", "")).strip():
            original_lesion_lobe = str(review.get("original_lesion_lobe", "")).strip().upper()
        if str(review.get("contrast_status_source", "")).strip():
            contrast_status_source = str(review.get("contrast_status_source", "")).strip()
            contrast_needs_review = False
        if str(review.get("contrast_status_reason", "")).strip():
            contrast_status_reason = str(review.get("contrast_status_reason", "")).strip()
        if "ground_truth_mismatch_flag" in review:
            ground_truth_mismatch_flag = int(str(review.get("ground_truth_mismatch_flag", "0")).strip() in {"1", "true", "True"})
        if "ground_truth_mismatch_note" in review:
            ground_truth_mismatch_note = str(review.get("ground_truth_mismatch_note", "")).strip()
    if not effective_review_status:
        effective_review_status = str(row.get("review_status", "")).strip()
    if not corrected_lesion_lobe:
        corrected_lesion_lobe = original_lesion_lobe
    if not corrected_contrast_status:
        corrected_contrast_status = original_contrast_status or "unknown"

    meta = {
        **row,
        "idx": idx,
        "nifti_path": str(nifti_path),
        "lobe_mask_path": str(lobe_mask_path),
        "seed_json_path": str(seed_json_path),
        "cube_mask_path": str(cube_mask_path),
        "shape": [int(ct.shape[0]), int(ct.shape[1]), int(ct.shape[2])],
        "seed_vox_xyz": seed.get("seed_vox_xyz"),
        "seed_mm_xyz": seed.get("seed_mm_xyz"),
        "review_status": effective_review_status,
        "original_lesion_lobe": original_lesion_lobe,
        "corrected_lesion_lobe": corrected_lesion_lobe,
        "lesion_lobe_changed": int(corrected_lesion_lobe != original_lesion_lobe),
        "original_contrast_status": original_contrast_status,
        "corrected_contrast_status": corrected_contrast_status,
        "contrast_status_changed": int(corrected_contrast_status != original_contrast_status),
        "contrast_status_source": contrast_status_source,
        "contrast_status_reason": contrast_status_reason,
        "contrast_needs_review": int(bool(contrast_needs_review)),
        "ground_truth_mismatch_flag": int(bool(ground_truth_mismatch_flag)),
        "ground_truth_mismatch_note": ground_truth_mismatch_note,
        "review_status_saved": review.get("review_status", ""),
        "cube_exists": bool(cube_exists),
        "cube_vox": int(cube.sum()),
        "cube_edge_mm": float(CUBE_EDGE_MM),
    }
    entry = {
        "ct_img": ct_img,
        "ct": ct,
        "lobe": lobe,
        "cube": cube,
        "meta": meta,
        "last_access": time.time(),
    }
    _case_cache[key] = entry
    return entry


def refresh_case(jobs_tsv: str, idx: int) -> Dict[str, Any]:
    _case_cache.pop(case_key(jobs_tsv, idx), None)
    return load_case(jobs_tsv, idx)


@app.get("/", response_class=HTMLResponse)
def index():
    html = HTML_TEMPLATE
    html = html.replace("__DISPLAY_SIZE__", str(DISPLAY_SIZE))
    html = html.replace("__DEFAULT_WL__", str(DEFAULT_WL))
    html = html.replace("__DEFAULT_WW__", str(DEFAULT_WW))
    html = html.replace("__DEFAULT_JOBS_TSV__", html_escape(DEFAULT_JOBS_TSV, quote=True))
    html = html.replace("__THROTTLE_MS__", str(THROTTLE_MS))
    return HTMLResponse(html)


@app.get("/jobs")
def jobs(jobs_tsv: str):
    rows = jobs_for(jobs_tsv)
    brief = [
        {
            "idx": i,
            "mrn": row["mrn"],
            "accession": row["accession"],
            "MIA": row.get("MIA", ""),
            "review_status": row.get("review_status", ""),
            "auto_seed_present": row.get("auto_seed_present", ""),
            "original_scan_date": row.get("original_scan_date", ""),
            "original_timepoint": row.get("original_timepoint", ""),
        }
        for i, row in enumerate(rows)
    ]
    return JSONResponse({"jobs_tsv": str(Path(jobs_tsv).resolve()), "n": len(rows), "rows": brief})


@app.get("/meta")
def get_meta(jobs_tsv: str, idx: int):
    try:
        entry = load_case(jobs_tsv, idx)
        return JSONResponse(entry["meta"])
    except Exception as e:
        raise HTTPException(400, str(e))


@app.get("/reload_case")
def reload_case(jobs_tsv: str, idx: int):
    try:
        entry = refresh_case(jobs_tsv, idx)
        return JSONResponse(entry["meta"])
    except Exception as e:
        raise HTTPException(400, str(e))


@app.get("/slice")
def get_slice_jpeg(jobs_tsv: str, idx: int, k: int = 0, wl: float = DEFAULT_WL, ww: float = DEFAULT_WW):
    try:
        entry = load_case(jobs_tsv, idx)
        ct = entry["ct"]
        lobe = entry["lobe"]
        cube = entry["cube"]
    except Exception as e:
        raise HTTPException(400, str(e))

    _, _, zdim = ct.shape[:3]
    if not (0 <= k < zdim):
        raise HTTPException(400, f"k out of range 0..{zdim-1}")

    sl = ct[:, :, k].T
    lb = (lobe[:, :, k] > 0).T
    cb = (cube[:, :, k] > 0).T
    ct_u8 = window_hu_to_u8(sl, wl=float(wl), ww=float(ww))
    rgb = overlay_two_masks_rgb(ct_u8, lb, cb)

    im = Image.fromarray(rgb, mode="RGB")
    if im.size != (DISPLAY_SIZE, DISPLAY_SIZE):
        im = im.resize((DISPLAY_SIZE, DISPLAY_SIZE), resample=Image.BILINEAR)

    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return Response(buf.getvalue(), media_type="image/jpeg")


class SaveSeedReq(BaseModel):
    jobs_tsv: str
    idx: int
    x: int
    y: int
    k: int
    cube_edge_mm: float = float(CUBE_EDGE_MM)
    lesion_lobe: str = ""
    contrast_status: str = "unknown"
    ground_truth_mismatch_flag: int = 0
    ground_truth_mismatch_note: str = ""


class AcceptReq(BaseModel):
    jobs_tsv: str
    idx: int
    x: Optional[int] = None
    y: Optional[int] = None
    k: Optional[int] = None
    cube_edge_mm: float = float(CUBE_EDGE_MM)
    lesion_lobe: str = ""
    contrast_status: str = "unknown"
    ground_truth_mismatch_flag: int = 0
    ground_truth_mismatch_note: str = ""


class DiscardReq(BaseModel):
    jobs_tsv: str
    idx: int
    note: str = ""
    lesion_lobe: str = ""
    contrast_status: str = "unknown"
    ground_truth_mismatch_flag: int = 0
    ground_truth_mismatch_note: str = ""


def update_review_block(seed_json_path: Path, update: Dict[str, Any]) -> Dict[str, Any]:
    payload = safe_load_json(seed_json_path)
    if not isinstance(payload, dict):
        payload = {}
    review = payload.get("review", {})
    if not isinstance(review, dict):
        review = {}
    review.update(update)
    review["review_timestamp"] = datetime.now().isoformat(timespec="seconds")
    payload["review"] = review
    return payload


def normalize_lobecode(value: str, fallback: str) -> str:
    code = str(value or "").strip().upper()
    if not code:
        code = str(fallback or "").strip().upper()
    if code not in LOBECODES:
        raise HTTPException(400, f"Invalid lesion lobe '{code}'. Expected one of: {', '.join(LOBECODES)}")
    return code


def apply_lobe_review(payload: Dict[str, Any], corrected_lobe: str, original_lobe: str) -> Dict[str, Any]:
    corrected = normalize_lobecode(corrected_lobe, original_lobe)
    review = payload.get("review", {})
    if not isinstance(review, dict):
        review = {}
    review["original_lesion_lobe"] = str(original_lobe or "").strip().upper()
    review["corrected_lesion_lobe"] = corrected
    review["lesion_lobe_changed"] = int(corrected != str(original_lobe or "").strip().upper())
    payload["review"] = review
    return payload


def normalize_contrast_status(value: str, fallback: str) -> str:
    status = str(value or "").strip().lower()
    if not status:
        status = str(fallback or "").strip().lower() or "unknown"
    if status not in CONTRAST_STATUSES:
        raise HTTPException(400, f"Invalid contrast status '{status}'. Expected one of: {', '.join(CONTRAST_STATUSES)}")
    return status


def apply_contrast_review(payload: Dict[str, Any], corrected_status: str, original_status: str, source: str) -> Dict[str, Any]:
    corrected = normalize_contrast_status(corrected_status, original_status)
    original = normalize_contrast_status(original_status, "unknown")
    review = payload.get("review", {})
    if not isinstance(review, dict):
        review = {}
    review["original_contrast_status"] = original
    review["corrected_contrast_status"] = corrected
    review["contrast_status_changed"] = int(corrected != original)
    review["contrast_status_source"] = str(source or "").strip() or "manual"
    review["contrast_status_reason"] = "ui_review"
    payload["review"] = review
    return payload


def apply_ground_truth_mismatch_review(payload: Dict[str, Any], mismatch_flag: int, mismatch_note: str) -> Dict[str, Any]:
    review = payload.get("review", {})
    if not isinstance(review, dict):
        review = {}
    review["ground_truth_mismatch_flag"] = int(bool(mismatch_flag))
    review["ground_truth_mismatch_note"] = str(mismatch_note or "").strip()
    payload["review"] = review
    return payload


@app.post("/accept_case")
def accept_case(req: AcceptReq):
    try:
        entry = load_case(req.jobs_tsv, req.idx)
    except Exception as e:
        raise HTTPException(400, str(e))
    meta = entry["meta"]
    seed_json_path = Path(meta["seed_json_path"])
    cube_mask_path = Path(meta["cube_mask_path"])
    ct_img: nib.Nifti1Image = entry["ct_img"]
    payload = safe_load_json(seed_json_path)
    if not isinstance(payload, dict):
        payload = {}

    has_mark = req.x is not None and req.y is not None and req.k is not None
    if has_mark:
        xdim, ydim, zdim = ct_img.shape[:3]
        k = int(req.k)
        if not (0 <= k < zdim):
            raise HTTPException(400, f"k out of range 0..{zdim-1}")
        x_disp = int(round(int(req.x) * (xdim / float(DISPLAY_SIZE))))
        y_disp = int(round(int(req.y) * (ydim / float(DISPLAY_SIZE))))
        i_native = clamp(int(round(x_disp)), 0, xdim - 1)
        j_native = clamp(int(round(y_disp)), 0, ydim - 1)
        seed_vox = [float(i_native), float(j_native), float(k)]
        seed_mm = affine_xyz_mm(ct_img.affine, seed_vox[0], seed_vox[1], seed_vox[2])
        cube = cube_mask_mm((xdim, ydim, zdim), ct_img.affine, (seed_vox[0], seed_vox[1], seed_vox[2]), edge_mm=float(req.cube_edge_mm))
        cube_mask_path.parent.mkdir(parents=True, exist_ok=True)
        seed_json_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(cube.astype(np.uint8), ct_img.affine, header=ct_img.header), str(cube_mask_path))
        seed_block = payload.get("seed", {})
        if not isinstance(seed_block, dict):
            seed_block = {}
        seed_block["seed_vox_xyz"] = seed_vox
        seed_block["seed_mm_xyz"] = seed_mm
        seed_block["seed_definition"] = "manual click center (UI)"
        seed_block["cube_edge_mm"] = float(req.cube_edge_mm)
        seed_block["affine_used"] = ct_img.affine.tolist()
        payload["seed"] = seed_block
        payload = update_review_block(
            seed_json_path,
            {
                "review_status": "manual_click",
                "review_method": "ui_accept_manual_click",
            },
        )
        payload["seed"] = seed_block
    else:
        if not (seed_json_path.exists() and cube_mask_path.exists()):
            raise HTTPException(400, "No existing seed/cube found. Click the tumor center before accepting.")
        existing_review = payload.get("review", {})
        if not isinstance(existing_review, dict):
            existing_review = {}
        existing_status = str(existing_review.get("review_status", "")).strip()
        next_status = "manual_click" if existing_status == "manual_click" else "accepted_existing"
        next_method = "ui_accept_existing_after_manual_click" if existing_status == "manual_click" else "ui_accept_existing"
        payload = update_review_block(
            seed_json_path,
            {
                "review_status": next_status,
                "review_method": next_method,
            },
        )

    payload = apply_lobe_review(payload, req.lesion_lobe, str(meta.get("lesion_lobe", "")))
    payload = apply_contrast_review(
        payload,
        req.contrast_status,
        str(meta.get("contrast_status", "unknown")),
        "manual",
    )
    payload = apply_ground_truth_mismatch_review(payload, req.ground_truth_mismatch_flag, req.ground_truth_mismatch_note)
    payload.setdefault("accession", meta["accession"])
    payload.setdefault("mrn", meta["mrn"])
    payload.setdefault("lobe_mask_path", meta["lobe_mask_path"])
    safe_write_json(seed_json_path, payload)
    review_status = str(payload.get("review", {}).get("review_status", ""))
    persist_job_review_status(req.jobs_tsv, req.idx, review_status)
    update_cached_job_review_status(req.jobs_tsv, req.idx, review_status)
    out = refresh_case(req.jobs_tsv, req.idx)["meta"]
    return JSONResponse(out)


@app.post("/discard_case")
def discard_case(req: DiscardReq):
    try:
        entry = load_case(req.jobs_tsv, req.idx)
    except Exception as e:
        raise HTTPException(400, str(e))
    meta = entry["meta"]
    seed_json_path = Path(meta["seed_json_path"])
    payload = update_review_block(
        seed_json_path,
        {
            "review_status": "discarded",
            "review_method": "ui_discard_case",
            "discard_note": str(req.note or "").strip(),
        },
    )
    payload = apply_lobe_review(payload, req.lesion_lobe, str(meta.get("lesion_lobe", "")))
    payload = apply_contrast_review(
        payload,
        req.contrast_status,
        str(meta.get("contrast_status", "unknown")),
        "manual",
    )
    payload = apply_ground_truth_mismatch_review(payload, req.ground_truth_mismatch_flag, req.ground_truth_mismatch_note)
    payload.setdefault("accession", meta["accession"])
    payload.setdefault("mrn", meta["mrn"])
    payload.setdefault("lobe_mask_path", meta["lobe_mask_path"])
    safe_write_json(seed_json_path, payload)
    review_status = str(payload.get("review", {}).get("review_status", ""))
    persist_job_review_status(req.jobs_tsv, req.idx, review_status)
    update_cached_job_review_status(req.jobs_tsv, req.idx, review_status)
    out = refresh_case(req.jobs_tsv, req.idx)["meta"]
    return JSONResponse(out)


@app.post("/save_lobe_only")
def save_lobe_only(req: AcceptReq):
    try:
        entry = load_case(req.jobs_tsv, req.idx)
    except Exception as e:
        raise HTTPException(400, str(e))
    meta = entry["meta"]
    seed_json_path = Path(meta["seed_json_path"])
    payload = safe_load_json(seed_json_path)
    if not isinstance(payload, dict):
        payload = {}
    payload = apply_lobe_review(payload, req.lesion_lobe, str(meta.get("lesion_lobe", "")))
    payload = apply_contrast_review(
        payload,
        req.contrast_status,
        str(meta.get("contrast_status", "unknown")),
        "manual",
    )
    payload = apply_ground_truth_mismatch_review(payload, req.ground_truth_mismatch_flag, req.ground_truth_mismatch_note)
    payload.setdefault("accession", meta["accession"])
    payload.setdefault("mrn", meta["mrn"])
    payload.setdefault("lobe_mask_path", meta["lobe_mask_path"])
    safe_write_json(seed_json_path, payload)
    review_status = str(payload.get("review", {}).get("review_status", ""))
    persist_job_review_status(req.jobs_tsv, req.idx, review_status)
    update_cached_job_review_status(req.jobs_tsv, req.idx, review_status)
    out = refresh_case(req.jobs_tsv, req.idx)["meta"]
    return JSONResponse(out)


@app.post("/save_seed")
def save_seed(req: SaveSeedReq):
    try:
        entry = load_case(req.jobs_tsv, req.idx)
        meta = entry["meta"]
        ct_img: nib.Nifti1Image = entry["ct_img"]
    except Exception as e:
        raise HTTPException(400, str(e))

    xdim, ydim, zdim = ct_img.shape[:3]
    k = int(req.k)
    if not (0 <= k < zdim):
        raise HTTPException(400, f"k out of range 0..{zdim-1}")

    x_disp = int(round(int(req.x) * (xdim / float(DISPLAY_SIZE))))
    y_disp = int(round(int(req.y) * (ydim / float(DISPLAY_SIZE))))
    i_native = clamp(int(round(x_disp)), 0, xdim - 1)
    j_native = clamp(int(round(y_disp)), 0, ydim - 1)

    seed_vox = [float(i_native), float(j_native), float(k)]
    seed_mm = affine_xyz_mm(ct_img.affine, seed_vox[0], seed_vox[1], seed_vox[2])
    cube = cube_mask_mm((xdim, ydim, zdim), ct_img.affine, (seed_vox[0], seed_vox[1], seed_vox[2]), edge_mm=float(req.cube_edge_mm))

    cube_mask_path = Path(meta["cube_mask_path"])
    seed_json_path = Path(meta["seed_json_path"])
    cube_mask_path.parent.mkdir(parents=True, exist_ok=True)
    seed_json_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(cube.astype(np.uint8), ct_img.affine, header=ct_img.header), str(cube_mask_path))

    payload = safe_load_json(seed_json_path)
    if not isinstance(payload, dict):
        payload = {}
    seed_block = payload.get("seed", {})
    if not isinstance(seed_block, dict):
        seed_block = {}
    seed_block["seed_vox_xyz"] = seed_vox
    seed_block["seed_mm_xyz"] = seed_mm
    seed_block["seed_definition"] = "manual click center (UI)"
    seed_block["cube_edge_mm"] = float(req.cube_edge_mm)
    seed_block["affine_used"] = ct_img.affine.tolist()
    payload["seed"] = seed_block
    payload.setdefault("accession", meta["accession"])
    payload.setdefault("mrn", meta["mrn"])
    payload.setdefault("lobe_mask_path", meta["lobe_mask_path"])
    payload = update_review_block(
        seed_json_path,
        {
            "review_status": "manual_click",
            "review_method": "ui_manual_click",
        },
    )
    payload = apply_lobe_review(payload, req.lesion_lobe, str(meta.get("lesion_lobe", "")))
    payload = apply_contrast_review(
        payload,
        req.contrast_status,
        str(meta.get("contrast_status", "unknown")),
        "manual",
    )
    payload = apply_ground_truth_mismatch_review(payload, req.ground_truth_mismatch_flag, req.ground_truth_mismatch_note)
    payload["seed"] = seed_block
    payload.setdefault("accession", meta["accession"])
    payload.setdefault("mrn", meta["mrn"])
    payload.setdefault("lobe_mask_path", meta["lobe_mask_path"])
    safe_write_json(seed_json_path, payload)
    review_status = str(payload.get("review", {}).get("review_status", ""))
    persist_job_review_status(req.jobs_tsv, req.idx, review_status)
    update_cached_job_review_status(req.jobs_tsv, req.idx, review_status)

    out = refresh_case(req.jobs_tsv, req.idx)["meta"]
    return JSONResponse(out)


HTML_TEMPLATE = r"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>ROI Review UI</title>
  <style>
    body { font-family: sans-serif; margin: 18px; }
    #row { display:flex; gap:18px; align-items:flex-start; }
    canvas { border:1px solid #bbb; cursor: crosshair; }
    input, button { width: 100%; padding: 8px; margin-top: 6px; box-sizing: border-box; }
    .small { color:#666; font-size:12px; white-space:pre-wrap; }
    .grid { display:grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    #overlay { position: fixed; top: 0; left: 0; right: 0; bottom: 0; background: rgba(255,255,255,0.75); display: none; align-items: center; justify-content: center; z-index: 9999; flex-direction: column; gap: 12px; }
    .spinner { width: 44px; height: 44px; border: 5px solid #ccc; border-top: 5px solid #333; border-radius: 50%; animation: spin 0.9s linear infinite; }
    @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
    .badge { padding: 6px 8px; background: #f3f3f3; border: 1px solid #ccc; border-radius: 6px; margin-top: 8px; font-size: 12px; color: #333; white-space: pre-wrap; }
  </style>
</head>
<body>
<div id="overlay"><div class="spinner"></div><div class="small" id="overlayText">Loading...</div></div>
<h2>ROI Review UI</h2>
<div id="row">
  <div>
    <canvas id="cv" width="__DISPLAY_SIZE__" height="__DISPLAY_SIZE__"></canvas>
    <div class="small" id="status">Load jobs list.</div>
    <div class="badge" id="markLabel">Marked slice: (none)</div>
    <input id="slider" type="range" min="0" max="0" value="0" style="width:__DISPLAY_SIZE__px;"/>
  </div>
  <div style="width: 560px;">
    <label>jobs_tsv</label>
    <input id="jobs" type="text" value="__DEFAULT_JOBS_TSV__" placeholder="/path/to/reports/roi_review_jobs.tsv" />
    <div class="grid">
      <button onclick="loadJobs()">Load jobs list</button>
      <button onclick="reloadCase()">Reload current case</button>
    </div>
    <div class="grid">
      <button onclick="jumpFirstPending()">Jump first pending</button>
      <button onclick="jumpByReviewed(false)">Jump next pending</button>
    </div>
    <div class="grid">
      <div><label>Index (0-based)</label><input id="idx" type="number" value="0"/></div>
      <div><label>Total</label><input id="ntotal" type="text" value="(not loaded)" disabled/></div>
    </div>
    <div class="grid">
      <div><label>Jump MRN</label><input id="jumpMrn" type="text" autocomplete="off" /></div>
      <div><label>Jump ACC</label><input id="jumpAcc" type="text" autocomplete="off" /></div>
    </div>
    <div class="grid">
      <button onclick="jumpByMrn()">Jump to MRN</button>
      <button onclick="jumpByAcc()">Jump to ACC</button>
    </div>
    <div class="grid">
      <button onclick="prevCase()">⬅ Prev</button>
      <button onclick="nextCase()">Next ➡</button>
    </div>
    <hr/>
    <div class="grid">
      <div><label>Slice k</label><input id="kBox" type="number" value="0"/></div>
      <div><label>Cube edge (mm)</label><input id="edge" type="number" value="50.0"/></div>
    </div>
    <div class="grid">
      <div><label>WL</label><input id="wl" type="number" value="__DEFAULT_WL__"/></div>
      <div><label>WW</label><input id="ww" type="number" value="__DEFAULT_WW__"/></div>
    </div>
    <div class="grid">
      <div>
        <label>Lesion lobe</label>
        <select id="lesionLobe">
          <option value="RUL">RUL</option>
          <option value="RML">RML</option>
          <option value="RLL">RLL</option>
          <option value="LUL">LUL</option>
          <option value="LLL">LLL</option>
        </select>
      </div>
      <div>
        <label>Contrast</label>
        <select id="contrastStatus">
          <option value="unknown">unknown</option>
          <option value="noncontrast">noncontrast</option>
          <option value="contrast">contrast</option>
        </select>
      </div>
    </div>
    <div class="grid">
      <div>
        <label>Review note</label>
        <input id="discardNote" type="text" placeholder="discard/lobe note" />
      </div>
      <div class="small" id="contrastInfo">Contrast inference: (not loaded)</div>
    </div>
    <div class="small" id="clinicalInfo">Clinical labels: (not loaded)</div>
    <div class="grid">
      <div>
        <label>Ground Truth Mismatch</label>
        <button type="button" id="gtMismatchBtn" onclick="toggleGroundTruthMismatch()">Ground truth mismatch: OFF</button>
      </div>
      <div>
        <label>Mismatch note</label>
        <input id="gtMismatchNote" type="text" placeholder="multiple tumors / label mismatch note" />
      </div>
    </div>
    <button onclick="acceptCase()">Accept</button>
    <button onclick="discardCase()">Discard scan</button>
    <div class="small" id="meta"></div>
  </div>
</div>
<script>
let meta = null;
let jobsCache = null;
let mark = null;
let lastSentAt = 0;
let pending = false;
let pendingTimer = null;
let pendingK = null;
let gtMismatchFlag = false;

const DISPLAY_SIZE = __DISPLAY_SIZE__;
const THROTTLE_MS = __THROTTLE_MS__;
const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");

function showOverlay(msg) { document.getElementById("overlayText").innerText = msg || "Loading..."; document.getElementById("overlay").style.display = "flex"; }
function hideOverlay() { document.getElementById("overlay").style.display = "none"; }
function jobsPath() { return document.getElementById("jobs").value.trim(); }
function getIdx() { return parseInt(document.getElementById("idx").value || "0"); }
function getK() { return parseInt(document.getElementById("kBox").value || "0"); }
function setGroundTruthMismatchState(flag) {
  gtMismatchFlag = !!flag;
  const btn = document.getElementById("gtMismatchBtn");
  btn.innerText = `Ground truth mismatch: ${gtMismatchFlag ? "ON" : "OFF"}`;
  btn.style.background = gtMismatchFlag ? "#ffe3e3" : "";
  btn.style.borderColor = gtMismatchFlag ? "#cc6666" : "";
}
function toggleGroundTruthMismatch() {
  setGroundTruthMismatchState(!gtMismatchFlag);
}
function updateContrastInfo() {
  if (!meta) return;
  const status = meta.corrected_contrast_status || meta.contrast_status || "unknown";
  const source = meta.contrast_status_source || "";
  const reason = meta.contrast_status_reason || "";
  const needs = parseInt(meta.contrast_needs_review || 0) === 1;
  let txt = `Contrast inference: ${status}`;
  if (source) txt += ` [${source}]`;
  if (reason) txt += ` ${reason}`;
  if (needs) txt += " | review suggested";
  document.getElementById("contrastInfo").innerText = txt;
}
function updateClinicalInfo() {
  if (!meta) return;
  const mia = meta.MIA || "";
  const pt = meta.PathologicT || "";
  let txt = "Clinical labels:";
  txt += ` MIA=${mia || "(blank)"}`;
  txt += ` | Path T=${pt || "(blank)"}`;
  document.getElementById("clinicalInfo").innerText = txt;
}

function setMarkLabel() {
  const el = document.getElementById("markLabel");
  if (!mark) { el.innerText = "Marked slice: (none)"; return; }
  el.innerText = `Marked slice: k=${mark.k} (x=${mark.x}, y=${mark.y})`;
}

async function loadJobs() {
  const jobs = jobsPath();
  if (!jobs) { alert("Fill jobs_tsv"); return; }
  showOverlay("Loading jobs list...");
  const r = await fetch(`/jobs?jobs_tsv=${encodeURIComponent(jobs)}`);
  const txt = await r.text();
  if (!r.ok) { hideOverlay(); alert(txt); return; }
  jobsCache = JSON.parse(txt);
  document.getElementById("ntotal").value = String(jobsCache.n);
  document.getElementById("idx").value = "0";
  hideOverlay();
  await loadCase();
}

function setIndex(idx) {
  if (!jobsCache) { alert("Load jobs list first."); return false; }
  const i = Math.max(0, Math.min(jobsCache.n - 1, parseInt(idx)));
  document.getElementById("idx").value = String(i);
  return true;
}

function isReviewedStatus(status) {
  const s = String(status || "").trim();
  return s === "accepted_existing" || s === "manual_click" || s === "discarded";
}

function findIndexByMrn(mrn) {
  if (!jobsCache) return -1;
  const q = String(mrn || "").trim();
  if (!q) return -1;
  for (const row of jobsCache.rows) {
    if (String(row.mrn || "").trim() === q) return parseInt(row.idx);
  }
  return -1;
}

function findIndexByAcc(acc) {
  if (!jobsCache) return -1;
  const q = String(acc || "").trim().toUpperCase();
  if (!q) return -1;
  for (const row of jobsCache.rows) {
    if (String(row.accession || "").trim().toUpperCase() === q) return parseInt(row.idx);
  }
  return -1;
}

document.getElementById("idx").addEventListener("change", async () => {
  if (setIndex(getIdx())) await loadCase();
});
async function prevCase() { if (setIndex(getIdx() - 1)) await loadCase(); }
async function nextCase() { if (setIndex(getIdx() + 1)) await loadCase(); }
async function jumpByMrn() {
  const idx = findIndexByMrn(document.getElementById("jumpMrn").value);
  if (idx < 0) { alert("MRN not found in jobs list."); return; }
  if (setIndex(idx)) await loadCase();
}
async function jumpByAcc() {
  const idx = findIndexByAcc(document.getElementById("jumpAcc").value);
  if (idx < 0) { alert("Accession not found in jobs list."); return; }
  if (setIndex(idx)) await loadCase();
}

async function jumpFirstPending() {
  if (!jobsCache) { alert("Load jobs list first."); return; }
  for (const row of jobsCache.rows) {
    if (!isReviewedStatus(row.review_status)) {
      if (setIndex(row.idx)) await loadCase();
      return;
    }
  }
  alert("No pending cases found in jobs list.");
}

async function jumpByReviewed(reviewed) {
  if (!jobsCache) { alert("Load jobs list first."); return; }
  const start = getIdx() + 1;
  for (let i = start; i < jobsCache.rows.length; i++) {
    const row = jobsCache.rows[i];
    if (isReviewedStatus(row.review_status) === reviewed) {
      if (setIndex(row.idx)) await loadCase();
      return;
    }
  }
  alert(reviewed ? "No later reviewed cases found." : "No later pending cases found.");
}

cv.addEventListener("click", (ev) => {
  if (!meta) return;
  const rect = cv.getBoundingClientRect();
  const x = Math.floor((ev.clientX - rect.left) * (cv.width / rect.width));
  const y = Math.floor((ev.clientY - rect.top) * (cv.height / rect.height));
  mark = {x, y, k: getK()};
  setMarkLabel();
  document.getElementById("status").innerText = `Marked center at k=${mark.k} (x=${mark.x}, y=${mark.y}).`;
  drawSlice(mark.k);
});

function drawMarkIfNeeded(k) {
  if (!mark) return;
  if (parseInt(mark.k) !== parseInt(k)) return;
  ctx.fillStyle = "yellow";
  ctx.beginPath();
  ctx.arc(mark.x, mark.y, 4, 0, 2*Math.PI);
  ctx.fill();
  ctx.strokeStyle = "black";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(mark.x, mark.y, 6, 0, 2*Math.PI);
  ctx.stroke();
}

function requestDrawThrottled() {
  if (!meta) return;
  const now = Date.now();
  const elapsed = now - lastSentAt;
  pendingK = getK();
  if (elapsed >= THROTTLE_MS) {
    lastSentAt = now;
    pending = false;
    if (pendingTimer) { clearTimeout(pendingTimer); pendingTimer = null; }
    drawSlice(pendingK);
    return;
  }
  if (!pending) {
    pending = true;
    pendingTimer = setTimeout(() => {
      pending = false;
      lastSentAt = Date.now();
      drawSlice(pendingK);
      pendingTimer = null;
    }, THROTTLE_MS - elapsed);
  }
}

async function loadCase() {
  const jobs = jobsPath();
  const idx = getIdx();
  showOverlay("Loading case...");
  const r = await fetch(`/meta?jobs_tsv=${encodeURIComponent(jobs)}&idx=${idx}`);
  const txt = await r.text();
  if (!r.ok) { hideOverlay(); alert(txt); return; }
  meta = JSON.parse(txt);
  if (jobsCache && jobsCache.rows && jobsCache.rows[idx]) {
    jobsCache.rows[idx].review_status = meta.review_status || meta.review_status_saved || jobsCache.rows[idx].review_status;
  }
  document.getElementById("meta").innerText = JSON.stringify(meta, null, 2);
  document.getElementById("jumpMrn").value = meta.mrn || "";
  document.getElementById("jumpAcc").value = meta.accession || "";
  document.getElementById("lesionLobe").value = meta.corrected_lesion_lobe || meta.lesion_lobe || "RUL";
  document.getElementById("contrastStatus").value = meta.corrected_contrast_status || meta.contrast_status || "unknown";
  document.getElementById("gtMismatchNote").value = meta.ground_truth_mismatch_note || "";
  setGroundTruthMismatchState(parseInt(meta.ground_truth_mismatch_flag || 0) === 1);
  updateContrastInfo();
  updateClinicalInfo();
  const mid = Math.floor(meta.shape[2] / 2);
  const slider = document.getElementById("slider");
  slider.max = meta.shape[2] - 1;
  slider.value = mid;
  document.getElementById("kBox").value = mid;
  slider.oninput = () => { document.getElementById("kBox").value = slider.value; requestDrawThrottled(); };
  document.getElementById("kBox").onchange = () => { slider.value = document.getElementById("kBox").value; requestDrawThrottled(); };
  mark = null;
  setMarkLabel();
  document.getElementById("status").innerText =
    `MRN=${meta.mrn || ""} | date=${meta.original_scan_date || ""} | scan ${meta.patient_scan_rank || "?"}/${meta.patient_total_scans || "?"}`;
  lastSentAt = 0;
  pending = false;
  if (pendingTimer) { clearTimeout(pendingTimer); pendingTimer = null; }
  await drawSlice(mid);
  hideOverlay();
}

async function drawSlice(k) {
  if (!meta) return;
  const jobs = jobsPath();
  const idx = getIdx();
  const wl = parseFloat(document.getElementById("wl").value);
  const ww = parseFloat(document.getElementById("ww").value);
  const img = new Image();
  img.onload = () => { ctx.drawImage(img, 0, 0); drawMarkIfNeeded(k); };
  img.src = `/slice?jobs_tsv=${encodeURIComponent(jobs)}&idx=${idx}&k=${k}&wl=${wl}&ww=${ww}&t=${Date.now()}`;
}

async function reloadCase() {
  const jobs = jobsPath();
  const idx = getIdx();
  showOverlay("Reloading...");
  const r = await fetch(`/reload_case?jobs_tsv=${encodeURIComponent(jobs)}&idx=${idx}`);
  const txt = await r.text();
  if (!r.ok) { hideOverlay(); alert(txt); return; }
  meta = JSON.parse(txt);
  document.getElementById("meta").innerText = JSON.stringify(meta, null, 2);
  document.getElementById("lesionLobe").value = meta.corrected_lesion_lobe || meta.lesion_lobe || "RUL";
  document.getElementById("contrastStatus").value = meta.corrected_contrast_status || meta.contrast_status || "unknown";
  document.getElementById("gtMismatchNote").value = meta.ground_truth_mismatch_note || "";
  setGroundTruthMismatchState(parseInt(meta.ground_truth_mismatch_flag || 0) === 1);
  updateContrastInfo();
  updateClinicalInfo();
  hideOverlay();
  requestDrawThrottled();
}

async function acceptCase() {
  const jobs = jobsPath();
  const idx = getIdx();
  const lesionLobe = document.getElementById("lesionLobe").value || "";
  const contrastStatus = document.getElementById("contrastStatus").value || "unknown";
  const gtMismatchNote = document.getElementById("gtMismatchNote").value || "";
  const edge = parseFloat(document.getElementById("edge").value);
  const payload = {
    jobs_tsv: jobs,
    idx: idx,
    lesion_lobe: lesionLobe,
    contrast_status: contrastStatus,
    ground_truth_mismatch_flag: gtMismatchFlag ? 1 : 0,
    ground_truth_mismatch_note: gtMismatchNote,
    cube_edge_mm: edge
  };
  if (mark) {
    payload.x = mark.x;
    payload.y = mark.y;
    payload.k = mark.k;
    showOverlay("Saving manual click + review...");
  } else {
    showOverlay("Saving accept...");
  }
  const r = await fetch(`/accept_case`, { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
  const txt = await r.text();
  if (!r.ok) { hideOverlay(); alert(txt); return; }
  meta = JSON.parse(txt);
  if (jobsCache && jobsCache.rows && jobsCache.rows[idx]) {
    jobsCache.rows[idx].review_status = meta.review_status || meta.review_status_saved || jobsCache.rows[idx].review_status;
  }
  document.getElementById("meta").innerText = JSON.stringify(meta, null, 2);
  document.getElementById("lesionLobe").value = meta.corrected_lesion_lobe || meta.lesion_lobe || "RUL";
  document.getElementById("contrastStatus").value = meta.corrected_contrast_status || meta.contrast_status || "unknown";
  document.getElementById("gtMismatchNote").value = meta.ground_truth_mismatch_note || "";
  setGroundTruthMismatchState(parseInt(meta.ground_truth_mismatch_flag || 0) === 1);
  updateContrastInfo();
  updateClinicalInfo();
  document.getElementById("status").innerText = mark ? "Accepted with manual click." : "Accepted current review state.";
  mark = null;
  setMarkLabel();
  hideOverlay();
  requestDrawThrottled();
}

async function discardCase() {
  const jobs = jobsPath();
  const idx = getIdx();
  const note = document.getElementById("discardNote").value || "";
  const lesionLobe = document.getElementById("lesionLobe").value || "";
  const contrastStatus = document.getElementById("contrastStatus").value || "unknown";
  const gtMismatchNote = document.getElementById("gtMismatchNote").value || "";
  showOverlay("Saving discard...");
  const r = await fetch(`/discard_case`, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      jobs_tsv: jobs,
      idx: idx,
      note: note,
      lesion_lobe: lesionLobe,
      contrast_status: contrastStatus,
      ground_truth_mismatch_flag: gtMismatchFlag ? 1 : 0,
      ground_truth_mismatch_note: gtMismatchNote
    })
  });
  const txt = await r.text();
  if (!r.ok) { hideOverlay(); alert(txt); return; }
  meta = JSON.parse(txt);
  if (jobsCache && jobsCache.rows && jobsCache.rows[idx]) {
    jobsCache.rows[idx].review_status = meta.review_status || meta.review_status_saved || jobsCache.rows[idx].review_status;
  }
  document.getElementById("meta").innerText = JSON.stringify(meta, null, 2);
  document.getElementById("lesionLobe").value = meta.corrected_lesion_lobe || meta.lesion_lobe || "RUL";
  document.getElementById("contrastStatus").value = meta.corrected_contrast_status || meta.contrast_status || "unknown";
  document.getElementById("gtMismatchNote").value = meta.ground_truth_mismatch_note || "";
  setGroundTruthMismatchState(parseInt(meta.ground_truth_mismatch_flag || 0) === 1);
  updateContrastInfo();
  updateClinicalInfo();
  document.getElementById("status").innerText = "Discarded scan.";
  hideOverlay();
  requestDrawThrottled();
}
</script>
</body>
</html>
"""


def main():
    import argparse
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
