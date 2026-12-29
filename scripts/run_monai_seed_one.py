#!/usr/bin/env python3
"""
Stage 09b: Run MONAI lung nodule detection and select one seed for one accession.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, List, Tuple, Union

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from torch import Tensor

from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
from monai.apps.detection.networks.retinanet_network import RetinaNet, resnet_fpn_feature_extractor
from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
from monai.inferers.inferer import Inferer
from monai.networks.nets.resnet import resnet50
from monai.transforms import Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged, ScaleIntensityRanged


def clamp_int(v: float, lo: int, hi: int) -> int:
    return int(max(lo, min(hi, int(round(float(v))))))


def eq_diam_mm_from_box(dx_vox: int, dy_vox: int, dz_vox: int, spacing_xyz: Tuple[float, float, float]) -> float:
    sx, sy, sz = [float(s) for s in spacing_xyz]
    vol_mm3 = (dx_vox * sx) * (dy_vox * sy) * (dz_vox * sz)
    if vol_mm3 <= 0:
        return 0.0
    return float((6.0 * vol_mm3 / np.pi) ** (1.0 / 3.0))


def affine_xyz_mm(aff: np.ndarray, x: float, y: float, z: float) -> List[float]:
    p = np.array([float(x), float(y), float(z), 1.0], dtype=np.float64)
    q = aff @ p
    return [float(q[0]), float(q[1]), float(q[2])]


def make_cube_mask_mm(
    shape_xyz: Tuple[int, int, int],
    spacing_xyz: Tuple[float, float, float],
    center_vox_xyz: Tuple[float, float, float],
    cube_mm: float,
) -> Tuple[np.ndarray, dict[str, object]]:
    xdim, ydim, zdim = shape_xyz
    sx, sy, sz = [float(s) for s in spacing_xyz]
    cx, cy, cz = [float(c) for c in center_vox_xyz]
    half = float(cube_mm) / 2.0
    hx = half / sx
    hy = half / sy
    hz = half / sz

    x1 = int(np.floor(cx - hx))
    x2 = int(np.ceil(cx + hx) - 1)
    y1 = int(np.floor(cy - hy))
    y2 = int(np.ceil(cy + hy) - 1)
    z1 = int(np.floor(cz - hz))
    z2 = int(np.ceil(cz + hz) - 1)

    x1c, x2c = max(0, x1), min(xdim - 1, x2)
    y1c, y2c = max(0, y1), min(ydim - 1, y2)
    z1c, z2c = max(0, z1), min(zdim - 1, z2)

    mask = np.zeros((xdim, ydim, zdim), dtype=np.uint8)
    if x1c <= x2c and y1c <= y2c and z1c <= z2c:
        mask[x1c:x2c + 1, y1c:y2c + 1, z1c:z2c + 1] = 1

    dbg = {
        "cube_mm": float(cube_mm),
        "center_vox_xyz": [cx, cy, cz],
        "half_vox_xyz": [hx, hy, hz],
        "bounds_vox_clipped": {"x1": x1c, "x2": x2c, "y1": y1c, "y2": y2c, "z1": z1c, "z2": z2c},
        "mask_vox": int(mask.sum()),
    }
    return mask, dbg


class RetinaNetInferer(Inferer):
    def __init__(self, detector: RetinaNetDetector, force_sliding_window: bool = False) -> None:
        super().__init__()
        self.detector = detector
        self.sliding_window_size = None
        self.force_sliding_window = force_sliding_window
        if self.detector.inferer is not None and hasattr(self.detector.inferer, "roi_size"):
            self.sliding_window_size = int(np.prod(self.detector.inferer.roi_size))

    def __call__(self, inputs: Union[List[Tensor], Tensor], network: torch.nn.Module, *args: Any, **kwargs: Any):
        self.detector.network = network
        self.detector.training = self.detector.network.training
        use_inferer = (
            self.force_sliding_window
            or self.sliding_window_size is not None
            and not all([data_i[0, ...].numel() < self.sliding_window_size for data_i in inputs])
        )
        return self.detector(inputs, *args, use_inferer=use_inferer)


def preprocess_native_voxels(nifti_path: Path) -> torch.Tensor:
    xforms = Compose(
        [
            LoadImaged(keys="image"),
            EnsureChannelFirstd(keys="image"),
            ScaleIntensityRanged(keys="image", a_min=-1024.0, a_max=300.0, b_min=0.0, b_max=1.0, clip=True),
            EnsureTyped(keys="image"),
        ]
    )
    out = xforms({"image": str(nifti_path)})
    return out["image"]


def build_detector(
    device: torch.device,
    score_thresh: float,
    topk_candidates_per_level: int,
    nms_thresh: float,
    detections_per_img: int,
):
    anchor_generator = AnchorGeneratorWithAnchorShape(
        feature_map_scales=[1, 2, 4],
        base_anchor_shapes=[[6, 8, 4], [8, 6, 5], [10, 10, 6]],
    )

    backbone = resnet50(spatial_dims=3, n_input_channels=1, conv1_t_stride=[2, 2, 1], conv1_t_size=[7, 7, 7])
    feat = resnet_fpn_feature_extractor(
        backbone=backbone,
        spatial_dims=3,
        pretrained_backbone=False,
        returned_layers=[1, 2],
        trainable_backbone_layers=None,
    )
    net = RetinaNet(
        spatial_dims=3,
        num_classes=1,
        num_anchors=3,
        feature_extractor=feat,
        size_divisible=[16, 16, 8],
        use_list_output=False,
    ).to(device)
    det = RetinaNetDetector(
        network=net,
        anchor_generator=anchor_generator,
        spatial_dims=3,
        num_classes=1,
        size_divisible=[16, 16, 8],
        debug=False,
    )
    det.set_target_keys(box_key="box", label_key="label")
    det.set_box_selector_parameters(
        score_thresh=float(score_thresh),
        topk_candidates_per_level=int(topk_candidates_per_level),
        nms_thresh=float(nms_thresh),
        detections_per_img=int(detections_per_img),
    )
    sw_device = device if device.type == "cuda" else torch.device("cpu")
    det.set_sliding_window_inferer(roi_size=[512, 512, 192], overlap=0.25, sw_batch_size=1, mode="constant", device=sw_device)
    inferer = RetinaNetInferer(detector=det, force_sliding_window=False)
    return net, inferer, sw_device


def load_weights_offline(net: torch.nn.Module, cache_root: Path, device: torch.device) -> Path:
    ckpt = cache_root / "lung_nodule_ct_detection" / "models" / "model.pt"
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {ckpt}\n"
            "Expected: <bundle_cache>/lung_nodule_ct_detection/models/model.pt"
        )
    state = torch.load(str(ckpt), map_location=device)
    if isinstance(state, dict) and "model" in state:
        net.load_state_dict(state["model"], strict=True)
    else:
        net.load_state_dict(state, strict=True)
    return ckpt


def preds_to_df(pred: dict[str, Any]) -> pd.DataFrame:
    boxes = pred.get("box", None)
    scores = pred.get("label_scores", None)
    if boxes is None or scores is None:
        return pd.DataFrame([])
    boxes = boxes.detach().cpu().numpy()
    scores = scores.detach().cpu().numpy()
    order = np.argsort(-scores)
    rows: list[dict[str, float | int]] = []
    for rank, idx in enumerate(order, start=1):
        b = boxes[idx].astype(float)
        sc = float(scores[idx])
        rows.append(
            dict(
                rank=rank,
                score=sc,
                box_vox_x1=b[0], box_vox_y1=b[1], box_vox_z1=b[2],
                box_vox_x2=b[3], box_vox_y2=b[4], box_vox_z2=b[5],
                center_vox_x=(b[0] + b[3]) / 2.0,
                center_vox_y=(b[1] + b[4]) / 2.0,
                center_vox_z=(b[2] + b[5]) / 2.0,
            )
        )
    return pd.DataFrame(rows)


def select_candidate_option_c_lobe_max(
    df: pd.DataFrame,
    lobe: np.ndarray,
    ct_shape_xyz: Tuple[int, int, int],
    spacing_xyz: Tuple[float, float, float],
    min_score: float,
    min_in_lobe_frac: float,
    topk_by_score: int,
    min_diam_mm: float,
    max_diam_mm: float,
    shortlist_delta: float,
) -> tuple[pd.Series, pd.DataFrame, dict[str, float | int]]:
    xdim, ydim, zdim = ct_shape_xyz
    df2 = df.sort_values("score", ascending=False).head(int(topk_by_score)).copy()
    df2 = df2[df2["score"] >= float(min_score)].copy()
    if len(df2) == 0:
        raise RuntimeError(f"No candidates remain after select_min_score={min_score}")

    rows: list[dict[str, object]] = []
    for _, r in df2.iterrows():
        x1 = clamp_int(r.box_vox_x1, 0, xdim - 1); x2 = clamp_int(r.box_vox_x2, 0, xdim - 1)
        y1 = clamp_int(r.box_vox_y1, 0, ydim - 1); y2 = clamp_int(r.box_vox_y2, 0, ydim - 1)
        z1 = clamp_int(r.box_vox_z1, 0, zdim - 1); z2 = clamp_int(r.box_vox_z2, 0, zdim - 1)
        xa, xb = sorted([x1, x2]); ya, yb = sorted([y1, y2]); za, zb = sorted([z1, z2])

        dx = xb - xa + 1
        dy = yb - ya + 1
        dz = zb - za + 1
        vol_vox = int(dx * dy * dz)
        sub = lobe[xa:xb + 1, ya:yb + 1, za:zb + 1]
        in_lobe_vox = int(sub.sum())
        in_lobe_frac = in_lobe_vox / float(vol_vox) if vol_vox > 0 else 0.0
        eq_diam = eq_diam_mm_from_box(dx, dy, dz, spacing_xyz)

        rows.append(
            dict(
                **r.to_dict(),
                x1i=xa, x2i=xb, y1i=ya, y2i=yb, z1i=za, z2i=zb,
                dx_vox=int(dx), dy_vox=int(dy), dz_vox=int(dz),
                box_vol_vox=vol_vox,
                in_lobe_vox=in_lobe_vox,
                in_lobe_frac=float(in_lobe_frac),
                eq_diam_mm=float(eq_diam),
            )
        )

    sdf = pd.DataFrame(rows)
    sdf = sdf[sdf["in_lobe_vox"] > 0].copy()
    sdf = sdf[sdf["in_lobe_frac"] >= float(min_in_lobe_frac)].copy()
    sdf = sdf[(sdf["eq_diam_mm"] >= float(min_diam_mm)) & (sdf["eq_diam_mm"] <= float(max_diam_mm))].copy()

    if len(sdf) == 0:
        raise RuntimeError("No candidates remain after lobe/diameter filters.")

    max_sc_lobe = float(sdf["score"].max())
    short = sdf[sdf["score"] >= (max_sc_lobe - float(shortlist_delta))].copy()
    if len(short) == 0:
        short = sdf.copy()

    best = short.sort_values(["in_lobe_vox", "score"], ascending=[False, False]).iloc[0]
    debug = {
        "max_score_in_target_lobe": float(max_sc_lobe),
        "shortlist_delta": float(shortlist_delta),
        "shortlist_size": int(len(short)),
        "n_after_filters": int(len(sdf)),
    }
    return best, sdf, debug


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nifti-path", required=True)
    ap.add_argument("--lobe-mask-path", required=True)
    ap.add_argument("--seed-json-path", required=True)
    ap.add_argument("--cube-mask-path", required=True)
    ap.add_argument("--bundle-cache-root", required=True, help="Directory containing lung_nodule_ct_detection/models/model.pt")

    ap.add_argument("--score-thresh", type=float, default=0.08)
    ap.add_argument("--topk-candidates-per-level", type=int, default=400)
    ap.add_argument("--nms-thresh", type=float, default=0.20)
    ap.add_argument("--detections-per-img", type=int, default=100)

    ap.add_argument("--select-min-score", type=float, default=0.08)
    ap.add_argument("--select-topk-by-score", type=int, default=80)
    ap.add_argument("--min-in-lobe-frac", type=float, default=0.03)
    ap.add_argument("--min-diam-mm", type=float, default=0.0)
    ap.add_argument("--max-diam-mm", type=float, default=50.0)
    ap.add_argument("--shortlist-delta", type=float, default=0.20)

    ap.add_argument("--cube-mm", type=float, default=50.0)
    ap.add_argument("--cube-intersect-lobe", type=int, default=0)
    args = ap.parse_args()

    nifti_path = Path(args.nifti_path)
    lobe_mask_path = Path(args.lobe_mask_path)
    seed_json_path = Path(args.seed_json_path)
    cube_mask_path = Path(args.cube_mask_path)
    bundle_cache_root = Path(args.bundle_cache_root)

    seed_json_path.parent.mkdir(parents=True, exist_ok=True)
    cube_mask_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir = seed_json_path.parent

    t0 = time.time()
    ct_img = nib.load(str(nifti_path))
    xdim, ydim, zdim = ct_img.shape[:3]
    spacing = tuple(map(float, ct_img.header.get_zooms()[:3]))

    lob_img = nib.load(str(lobe_mask_path))
    lobe = (lob_img.get_fdata() > 0).astype(np.uint8)
    if tuple(lobe.shape) != (xdim, ydim, zdim):
        raise RuntimeError(f"Shape mismatch: CT {(xdim, ydim, zdim)} vs lobe {lobe.shape}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net, inferer, sw_device = build_detector(
        device=device,
        score_thresh=args.score_thresh,
        topk_candidates_per_level=args.topk_candidates_per_level,
        nms_thresh=args.nms_thresh,
        detections_per_img=args.detections_per_img,
    )
    ckpt = load_weights_offline(net, bundle_cache_root, device)
    net.eval()

    img_t = preprocess_native_voxels(nifti_path).to(device)
    t_inf0 = time.time()
    with torch.no_grad():
        preds = inferer(inputs=[img_t], network=net)
    t_inf1 = time.time()

    pred0 = preds[0] if isinstance(preds, list) else preds
    df = preds_to_df(pred0)
    df.to_csv(out_dir / "candidates.csv", index=False)

    det_payload = {
        "nifti_path": str(nifti_path),
        "lobe_mask_path": str(lobe_mask_path),
        "ckpt": str(ckpt),
        "device": str(device),
        "sliding_window_device": str(sw_device),
        "n_candidates": int(len(df)),
        "top_score": float(df["score"].max()) if len(df) else 0.0,
        "box_selector": {
            "score_thresh": float(args.score_thresh),
            "topk_candidates_per_level": int(args.topk_candidates_per_level),
            "nms_thresh": float(args.nms_thresh),
            "detections_per_img": int(args.detections_per_img),
        },
        "elapsed_sec_infer": round(t_inf1 - t_inf0, 1),
    }
    with (out_dir / "candidates.json").open("w") as f:
        json.dump(det_payload, f, indent=2)

    if len(df) == 0:
        raise RuntimeError("No MONAI candidates produced.")

    best, sdf, dbg = select_candidate_option_c_lobe_max(
        df=df,
        lobe=lobe,
        ct_shape_xyz=(xdim, ydim, zdim),
        spacing_xyz=spacing,
        min_score=args.select_min_score,
        min_in_lobe_frac=args.min_in_lobe_frac,
        topk_by_score=args.select_topk_by_score,
        min_diam_mm=args.min_diam_mm,
        max_diam_mm=args.max_diam_mm,
        shortlist_delta=args.shortlist_delta,
    )

    seed_vox = [float(best["center_vox_x"]), float(best["center_vox_y"]), float(best["center_vox_z"])]
    seed_mm = affine_xyz_mm(ct_img.affine, seed_vox[0], seed_vox[1], seed_vox[2])

    cube_mask, cube_dbg = make_cube_mask_mm(
        shape_xyz=(xdim, ydim, zdim),
        spacing_xyz=spacing,
        center_vox_xyz=(seed_vox[0], seed_vox[1], seed_vox[2]),
        cube_mm=float(args.cube_mm),
    )
    if int(args.cube_intersect_lobe) == 1:
        cube_mask = (cube_mask * (lobe > 0)).astype(np.uint8)
        cube_dbg["cube_intersect_lobe"] = True
        cube_dbg["mask_vox_after_intersect"] = int(cube_mask.sum())
    else:
        cube_dbg["cube_intersect_lobe"] = False

    nib.save(nib.Nifti1Image(cube_mask.astype(np.uint8), ct_img.affine, header=ct_img.header.copy()), str(cube_mask_path))

    sel_payload = {
        "nifti_path": str(nifti_path),
        "lobe_mask_path": str(lobe_mask_path),
        "selection_rule": (
            "filter by score/overlap/diameter; shortlist by max score in target lobe; "
            "pick largest in-lobe volume (ties: higher score)"
        ),
        "select_params": {
            "select_min_score": float(args.select_min_score),
            "select_topk_by_score": int(args.select_topk_by_score),
            "min_in_lobe_frac": float(args.min_in_lobe_frac),
            "min_diam_mm": float(args.min_diam_mm),
            "max_diam_mm": float(args.max_diam_mm),
            "shortlist_delta": float(args.shortlist_delta),
        },
        "debug": dbg,
        "seed": {
            "seed_vox_xyz": seed_vox,
            "seed_mm_xyz": seed_mm,
            "seed_definition": "center of selected bounding box",
            "affine_used": ct_img.affine.tolist(),
        },
        "qc_cube": {
            "cube_mm": float(args.cube_mm),
            "cube_mask_path": str(cube_mask_path),
            "cube_debug": cube_dbg,
        },
        "selected": {
            k: (
                float(best[k]) if isinstance(best[k], (np.floating, float))
                else int(best[k]) if isinstance(best[k], (np.integer, int))
                else best[k]
            )
            for k in best.index
        },
        "n_candidates_after_filters": int(len(sdf)),
        "elapsed_sec_total": round(time.time() - t0, 1),
    }
    with seed_json_path.open("w") as f:
        json.dump(sel_payload, f, indent=2)

    print(f"[OK] wrote: {seed_json_path}")
    print(f"[OK] wrote: {cube_mask_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
