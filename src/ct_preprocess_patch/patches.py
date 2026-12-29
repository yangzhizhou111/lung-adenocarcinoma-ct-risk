"""Patch extraction helpers for reviewed CT tumor seeds."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np


INTENSITY_MODES = ("normalized_01", "raw_hu")


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def compute_world_from_vox(affine: np.ndarray, ijk: tuple[float, float, float]) -> tuple[float, float, float]:
    p = np.array([ijk[0], ijk[1], ijk[2], 1.0], dtype=np.float64)
    q = affine @ p
    return float(q[0]), float(q[1]), float(q[2])


def compute_vox_from_world(affine: np.ndarray, xyz: tuple[float, float, float]) -> tuple[float, float, float]:
    inv = np.linalg.inv(affine)
    p = np.array([xyz[0], xyz[1], xyz[2], 1.0], dtype=np.float64)
    q = inv @ p
    return float(q[0]), float(q[1]), float(q[2])


def crop_chwd_with_padding(
    img_chwd: np.ndarray,
    center_hwd: tuple[float, float, float],
    roi_hwd: tuple[int, int, int],
) -> np.ndarray:
    _, h, w, d = img_chwd.shape
    ph, pw, pd = roi_hwd
    ch = int(center_hwd[0])
    cw = int(center_hwd[1])
    cd = int(center_hwd[2])

    h0 = ch - ph // 2
    w0 = cw - pw // 2
    d0 = cd - pd // 2
    h1 = h0 + ph
    w1 = w0 + pw
    d1 = d0 + pd

    pad_h0 = max(0, -h0)
    pad_h1 = max(0, h1 - h)
    pad_w0 = max(0, -w0)
    pad_w1 = max(0, w1 - w)
    pad_d0 = max(0, -d0)
    pad_d1 = max(0, d1 - d)

    h0c, h1c = max(0, h0), min(h, h1)
    w0c, w1c = max(0, w0), min(w, w1)
    d0c, d1c = max(0, d0), min(d, d1)
    sub = img_chwd[:, h0c:h1c, w0c:w1c, d0c:d1c]

    if any(v > 0 for v in (pad_h0, pad_h1, pad_w0, pad_w1, pad_d0, pad_d1)):
        sub = np.pad(
            sub,
            pad_width=((0, 0), (pad_h0, pad_h1), (pad_w0, pad_w1), (pad_d0, pad_d1)),
            mode="constant",
            constant_values=-1024.0,
        )

    if sub.shape[1:] != (ph, pw, pd):
        raise RuntimeError(f"Patch crop produced shape {sub.shape}; expected (C,{ph},{pw},{pd})")
    return sub.astype(np.float32)


def normalize_hu_to_01(img_hu: np.ndarray) -> np.ndarray:
    x = (img_hu.astype(np.float32) + 1024.0) / 3072.0
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def prepare_patch_for_storage(patch_hu: np.ndarray, intensity_mode: str) -> tuple[np.ndarray, dict[str, Any]]:
    mode = str(intensity_mode).strip().lower()
    if mode == "normalized_01":
        return normalize_hu_to_01(patch_hu), {
            "mode": mode,
            "formula": "(HU + 1024) / 3072",
            "clip": [0.0, 1.0],
        }
    if mode == "raw_hu":
        return patch_hu.astype(np.float32, copy=False), {
            "mode": mode,
            "formula": "identity",
            "units": "HU",
            "clip": None,
        }
    raise ValueError(f"Unsupported intensity_mode={intensity_mode!r}; expected one of {INTENSITY_MODES}")


def read_seed_json(seed_json_path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(seed_json_path.read_text())
    except Exception as exc:
        raise RuntimeError(f"Could not read seed JSON: {seed_json_path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"Seed JSON is not an object: {seed_json_path}")
    return payload


def seed_center_from_json(seed_json_path: Path) -> tuple[tuple[float, float, float], str, dict[str, Any]]:
    payload = read_seed_json(seed_json_path)
    seed = payload.get("seed", {})
    if not isinstance(seed, dict):
        seed = {}
    value = seed.get("seed_vox_xyz")
    if value is None:
        value = seed.get("center_vox_xyz")
    if value is None:
        value = seed.get("center_vox_native_ijk")
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise RuntimeError(f"Seed JSON lacks seed.seed_vox_xyz: {seed_json_path}")
    center = (float(value[0]), float(value[1]), float(value[2]))
    return center, "seed_json", payload


def seed_center_from_cube_mask(cube_mask_path: Path, ct_shape: tuple[int, int, int]) -> tuple[float, float, float]:
    mask_img = nib.load(str(cube_mask_path))
    mask = np.asanyarray(mask_img.dataobj)
    if tuple(mask.shape[:3]) != tuple(ct_shape[:3]):
        raise RuntimeError(
            f"Cube mask shape {mask.shape[:3]} does not match CT shape {ct_shape[:3]}: {cube_mask_path}"
        )
    idx = np.argwhere(mask > 0)
    if idx.size == 0:
        raise RuntimeError(f"Cube mask is empty: {cube_mask_path}")
    center = idx.mean(axis=0)
    return float(center[0]), float(center[1]), float(center[2])


def write_qc_png(patch_chwd_01: np.ndarray, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, h, w, d = patch_chwd_01.shape
    ch, cw, cd = h // 2, w // 2, d // 2
    axial = patch_chwd_01[0, :, :, cd]
    coronal = patch_chwd_01[0, :, cw, :]
    sagittal = patch_chwd_01[0, ch, :, :]

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.5))
    ax[0].imshow(axial.T, cmap="gray", origin="lower", aspect="equal")
    ax[0].set_title(f"Axial d={cd}")
    ax[1].imshow(coronal.T, cmap="gray", origin="lower", aspect="equal")
    ax[1].set_title(f"Coronal w={cw}")
    ax[2].imshow(sagittal.T, cmap="gray", origin="lower", aspect="equal")
    ax[2].set_title(f"Sagittal h={ch}")
    for item in ax:
        item.axis("off")
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def extract_patch_from_nifti(
    ct_path: Path,
    out_dir: Path,
    center_vox_ijk: tuple[float, float, float],
    pixdim_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    roi_size_vox: tuple[int, int, int] = (50, 50, 50),
    patch_filename: str = "patch50.npy",
    extra_meta: dict[str, Any] | None = None,
    write_qc: bool = False,
    overwrite: bool = False,
    intensity_mode: str = "normalized_01",
) -> dict[str, Any]:
    try:
        from monai.transforms import Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged, Spacingd
    except Exception as exc:
        raise RuntimeError("MONAI is required for patch extraction in the stas_ct environment.") from exc

    t0 = time.time()
    ct_path = Path(ct_path)
    out_dir = Path(out_dir)
    patch_path = out_dir / patch_filename
    meta_path = out_dir / "meta.json"
    qc_path = out_dir / "qc.png"

    if patch_path.exists() and meta_path.exists() and not overwrite:
        return {
            "ok": True,
            "skipped_existing": True,
            "patch_path": str(patch_path),
            "meta_path": str(meta_path),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    ct_img_native = nib.load(str(ct_path))
    native_aff = np.array(ct_img_native.affine, dtype=np.float64)
    seed_world = compute_world_from_vox(native_aff, center_vox_ijk)

    xf = Compose(
        [
            LoadImaged(keys=["image"], image_only=False),
            EnsureChannelFirstd(keys=["image"]),
            EnsureTyped(keys=["image"], track_meta=True),
            Spacingd(keys=["image"], pixdim=tuple(pixdim_mm), mode=("bilinear",)),
            EnsureTyped(keys=["image"], track_meta=True),
        ]
    )
    di = xf({"image": str(ct_path)})
    img_mt = di["image"]
    res_aff = np.array(img_mt.affine, dtype=np.float64)
    img_chwd = img_mt.cpu().numpy().astype(np.float32)
    seed_vox_res = compute_vox_from_world(res_aff, seed_world)

    patch_hu = crop_chwd_with_padding(img_chwd, seed_vox_res, roi_size_vox)
    saved_patch, normalization = prepare_patch_for_storage(patch_hu, intensity_mode)
    np.save(patch_path, saved_patch.astype(np.float32, copy=False))
    if write_qc:
        write_qc_png(normalize_hu_to_01(patch_hu), qc_path)

    meta = {
        "ct_path": str(ct_path),
        "pixdim_mm": [float(x) for x in pixdim_mm],
        "roi_size_vox_hwd": [int(x) for x in roi_size_vox],
        "seed": {
            "center_vox_native_ijk": [float(x) for x in center_vox_ijk],
            "world_mm_xyz": [float(x) for x in seed_world],
            "center_vox_resampled_hwd": [float(x) for x in seed_vox_res],
        },
        "saved_patch": {
            "path": str(patch_path),
            "shape_chwd": list(map(int, saved_patch.shape)),
            "dtype": "float32",
        },
        "normalization": normalization,
        "orientation_note": "Patch saved as (C,H,W,D) using the LPS-normalized CT voxel convention.",
        "timing_sec": {"total": round(time.time() - t0, 3)},
        "created_at": now_iso(),
    }
    if extra_meta:
        meta["case"] = extra_meta
    if write_qc:
        meta["qc_png_path"] = str(qc_path)
    meta_path.write_text(json.dumps(meta, indent=2))

    return {
        "ok": True,
        "skipped_existing": False,
        "patch_path": str(patch_path),
        "meta_path": str(meta_path),
        "shape_chwd": list(map(int, saved_patch.shape)),
        "timing_total_sec": meta["timing_sec"]["total"],
    }


def extract_patch_from_review_seed(
    ct_path: Path,
    seed_json_path: Path,
    cube_mask_path: Path,
    out_dir: Path,
    pixdim_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    roi_size_vox: tuple[int, int, int] = (50, 50, 50),
    extra_meta: dict[str, Any] | None = None,
    write_qc: bool = False,
    overwrite: bool = False,
    intensity_mode: str = "normalized_01",
) -> dict[str, Any]:
    ct_img = nib.load(str(ct_path))
    center_source = "seed_json"
    seed_payload: dict[str, Any] | None = None
    try:
        center, center_source, seed_payload = seed_center_from_json(seed_json_path)
    except Exception:
        center = seed_center_from_cube_mask(cube_mask_path, tuple(ct_img.shape[:3]))
        center_source = "cube_mask_center_of_mass"

    merged_meta = dict(extra_meta or {})
    merged_meta.update(
        {
            "seed_json_path": str(seed_json_path),
            "cube_mask_path": str(cube_mask_path),
            "seed_center_source": center_source,
        }
    )
    if isinstance(seed_payload, dict):
        review = seed_payload.get("review", {})
        if isinstance(review, dict):
            merged_meta["review"] = review

    return extract_patch_from_nifti(
        ct_path=ct_path,
        out_dir=out_dir,
        center_vox_ijk=center,
        pixdim_mm=pixdim_mm,
        roi_size_vox=roi_size_vox,
        extra_meta=merged_meta,
        write_qc=write_qc,
        overwrite=overwrite,
        intensity_mode=intensity_mode,
    )
