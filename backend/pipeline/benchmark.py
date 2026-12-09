"""
Pixel-level benchmark of the segmentation against hand-drawn masks.

This is the measurement the reviewers asked for and that counting cannot
supply: aggregate count agreement is consistent with correct per-cell
detection but does not establish it. Here each hand-drawn outline is
matched to a predicted mask and scored on overlap.

Reported per image and pooled by species:

  pixel Dice, pixel IoU   whole-field overlap of the two binary masks
  F1 @ IoU 0.50 / 0.75    instance detection, one-to-one optimal matching
  AP                      TP / (TP + FP + FN), the Cellpose convention
  merged / split          predicted objects covering several hand cells,
                          and hand cells covered by several predictions
  area ratio              predicted area divided by hand area, on matched
                          pairs, which separates a boundary offset from a
                          detection failure

One caution is built into the report rather than left to the reader.
Outlines drawn by hand at screen magnification tend to enclose the cell
rather than follow its edge, so the hand mask is usually the larger of
the two. The area ratio quantifies that directly; an IoU below 1 with a
ratio well under 1 indicates the hand mask is over-drawn, not that the
prediction missed the cell.
"""
from __future__ import annotations

import base64

import cv2
import numpy as np
from skimage import measure

from . import config as cfg
from .metrics import evaluate_pair, iou_matrix, match_objects, relabel_sequential
from .segmentation import effective_pixel_size_um, model_type_used, resize_if_large
from .sweep import _segment


def rasterise(polygons, shape):
    """Hand outlines -> label image, one label per outline."""
    lab = np.zeros(shape[:2], np.int32)
    for k, poly in enumerate(polygons, start=1):
        pts = np.asarray(poly, dtype=np.float64)
        if pts.ndim != 2 or len(pts) < 3:
            continue
        cv2.fillPoly(lab, [np.round(pts).astype(np.int32)], int(k))
    return lab


def _dice_iou(a, b):
    A, B = a > 0, b > 0
    inter = int(np.logical_and(A, B).sum())
    sa, sb = int(A.sum()), int(B.sum())
    if sa + sb == 0:
        return float("nan"), float("nan")
    return 2 * inter / (sa + sb), inter / max(sa + sb - inter, 1)


def _overlay(img, gt, pred, max_side=1100):
    """Hand outlines in red, predictions in green, agreement in yellow."""
    def edges(lab):
        e = np.zeros(lab.shape, bool)
        k = np.ones((3, 3), np.uint8)
        for v in np.unique(lab):
            if v:
                m = (lab == v).astype(np.uint8)
                e |= (m > 0) & (cv2.erode(m, k) == 0)
        return e
    out = img.copy()
    eg, ep = edges(gt), edges(pred)
    out[eg] = [230, 40, 40]
    out[ep] = [40, 200, 60]
    out[eg & ep] = [255, 220, 0]
    h, w = out.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        out = cv2.resize(out, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


def benchmark_image(filename, img_rgb, polygons, species=None, with_overlay=False):
    """
    Score one image. Segmentation runs exactly as in production: the same
    resize, the same mask_threshold, the same area filter. The hand mask
    is rasterised on the resized grid so both are compared on identical
    pixels.
    """
    img, scale = resize_if_large(img_rgb)
    pixel_size = effective_pixel_size_um(scale)
    h, w = img.shape[:2]

    gt = rasterise([[(x * scale, y * scale) for x, y in p] for p in polygons], (h, w))
    gt, _ = relabel_sequential(gt)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    masks = _segment(gray, cfg.OMNI_PARAMS.get("mask_threshold", 0))
    lo, hi = cfg.area_filter_bounds_px(pixel_size)
    regions = [r for r in measure.regionprops(masks) if lo <= r.area <= hi]
    pred = np.where(np.isin(masks, [r.label for r in regions]), masks, 0).astype(np.int32)
    pred, _ = relabel_sequential(pred)

    row, matched = evaluate_pair(gt, pred, pixel_area_um2=pixel_size ** 2)
    dice, iou = _dice_iou(gt, pred)

    # Area ratio on matched pairs: tells a boundary offset from a miss.
    ratio = float("nan")
    if len(matched):
        ga = matched.gt_area_um2.to_numpy(dtype=float)
        pa = matched.pred_area_um2.to_numpy(dtype=float)
        keep = ga > 0
        if keep.any():
            ratio = float(np.median(pa[keep] / ga[keep]))

    out = {
        "image": filename, "species": species,
        "width": int(w), "height": int(h), "scale": round(float(scale), 4),
        "pixel_size_um": round(float(pixel_size), 6),
        "n_hand": int(gt.max()), "n_pred": int(pred.max()),
        "pixel_dice": round(float(dice), 4), "pixel_iou": round(float(iou), 4),
        "area_ratio_pred_over_hand": None if ratio != ratio else round(ratio, 4),
        "model_type_used": model_type_used(), "config_version": cfg.CONFIG_VERSION,
    }
    for k, v in row.items():
        out[k] = (None if (isinstance(v, float) and v != v)
                  else float(v) if isinstance(v, (float, np.floating))
                  else int(v) if isinstance(v, (int, np.integer)) else v)
    if with_overlay:
        out["overlay_png_b64"] = _overlay(img, gt, pred)
    return out


def pool(rows):
    """Weighted summary by species, cells as the weight."""
    out = []
    for sp in sorted({r.get("species") or "unknown" for r in rows}):
        g = [r for r in rows if (r.get("species") or "unknown") == sp]
        n = sum(r["n_hand"] for r in g) or 1
        def wmean(k):
            v = [(r[k], r["n_hand"]) for r in g if r.get(k) is not None]
            return round(sum(x * w for x, w in v) / max(sum(w for _, w in v), 1), 4) if v else None
        out.append({
            "species": sp, "images": len(g),
            "hand_cells": sum(r["n_hand"] for r in g),
            "predicted_cells": sum(r["n_pred"] for r in g),
            "count_ratio": round(sum(r["n_pred"] for r in g) / n, 4),
            "pixel_dice": wmean("pixel_dice"), "pixel_iou": wmean("pixel_iou"),
            "f1@0.50": wmean("f1@0.50"), "f1@0.75": wmean("f1@0.75"),
            "mean_iou_matched": wmean("mean_iou_matched"),
            "area_ratio_pred_over_hand": wmean("area_ratio_pred_over_hand"),
            "merged_pred_objects": sum(r.get("merged_pred_objects") or 0 for r in g),
            "split_gt_objects": sum(r.get("split_gt_objects") or 0 for r in g),
        })
    return out
