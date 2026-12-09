"""
Hand annotation in the browser, scored directly against Omnipose.

For one image:
  1. /annotate/crop   receives the image, returns a crop fixed by filename
  2. the annotator outlines each cell on the crop, WITHOUT seeing the
     Omnipose result
  3. /annotate/score  receives the image and the outlines, runs Omnipose
                      on the FULL image, crops its masks to the same
                      region, and compares the two

Three design decisions make the result usable in review:

* The crop is a deterministic function of the filename (a hash), not
  random per session. Two annotators opening the same image get the
  identical region, so inter-annotator agreement can be computed with
  the same scoring code.

* Omnipose runs on the full image and its masks are then cropped,
  exactly as in the production pipeline. Running it on the crop alone
  would change the result near the edges, where the network loses
  context.

* Objects touching the crop edge are removed from BOTH the hand and the
  Omnipose masks before scoring. A cell cut by the crop boundary has no
  complete outline in either, so keeping it would only add noise.
"""
from __future__ import annotations

import base64
import hashlib

import cv2
import numpy as np

from . import config as cfg
from .metrics import evaluate_pair
from .segmentation import resize_if_large, effective_pixel_size_um, model_type_used
from .sweep import _segment

CROP = {"E. coli": 384, "S. aureus": 256}
DEFAULT_CROP = 320


def _species(name):
    from .validate import species_of
    return species_of(name) or "unknown"


def crop_for(filename, shape):
    """
    Crop fixed by filename: the same name gives the same region whoever
    opens it, on whatever machine, whenever. This is what makes
    inter-annotator agreement measurable.
    """
    h, w = shape[:2]
    size = min(CROP.get(_species(filename), DEFAULT_CROP), h, w)
    seed = int(hashlib.sha256(filename.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    y = int(rng.integers(0, max(h - size, 0) + 1))
    x = int(rng.integers(0, max(w - size, 0) + 1))
    return {"x": x, "y": y, "size": size}


def _png(rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


def prepare(filename, img_rgb):
    img, scale = resize_if_large(img_rgb)
    c = crop_for(filename, img.shape)
    patch = img[c["y"]:c["y"] + c["size"], c["x"]:c["x"] + c["size"]]
    return {"filename": filename, "species": _species(filename), "crop": c,
            "png_b64": _png(patch), "pixel_size_um": effective_pixel_size_um(scale)}


def rasterise(polygons, size):
    """List of outlines (crop coordinates) -> label image."""
    lab = np.zeros((size, size), np.int32)
    k = 0
    for poly in polygons:
        pts = np.asarray(poly, dtype=np.float64)
        if pts.ndim != 2 or len(pts) < 3:
            continue
        pts = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
        k += 1
        cv2.fillPoly(lab, [pts], int(k))
    return lab


def drop_border(lab):
    """Remove labels touching the edge. Returns (new label image, number removed)."""
    if lab.max() == 0:
        return lab, 0
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    edge = edge[edge != 0]
    if edge.size == 0:
        return lab, 0
    return np.where(np.isin(lab, edge), 0, lab).astype(np.int32), int(edge.size)


def _overlay(patch, gt, pred):
    """Three panels: hand (red), Omnipose (green), overlay."""
    def edges(lab):
        e = np.zeros(lab.shape, bool)
        for v in np.unique(lab):
            if v:
                m = lab == v
                e |= m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        return e
    eg, ep = edges(gt), edges(pred)
    a, b, c = patch.copy(), patch.copy(), patch.copy()
    a[eg] = [230, 40, 40]
    b[ep] = [40, 200, 60]
    c[eg] = [230, 40, 40]
    c[ep] = [40, 200, 60]
    c[eg & ep] = [255, 220, 0]
    gap = np.full((patch.shape[0], 6, 3), 255, np.uint8)
    return np.hstack([a, gap, b, gap, c])


def score(filename, img_rgb, polygons, annotator=""):
    img, scale = resize_if_large(img_rgb)
    pixel_size = effective_pixel_size_um(scale)
    c = crop_for(filename, img.shape)
    y, x, s = c["y"], c["x"], c["size"]

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    masks = _segment(gray, cfg.OMNI_PARAMS.get("mask_threshold", 0))
    lo, hi = cfg.area_filter_bounds_px(pixel_size)
    areas = np.bincount(masks.ravel())
    bad = np.where((areas < lo) | (areas > hi))[0]
    bad = bad[bad != 0]
    if bad.size:
        masks = np.where(np.isin(masks, bad), 0, masks)

    pred_full = masks[y:y + s, x:x + s]
    # relabel sequentially after cropping
    uniq, inv = np.unique(pred_full, return_inverse=True)
    pred = inv.reshape(pred_full.shape).astype(np.int32)
    if uniq[0] != 0:
        pred += 1

    gt = rasterise(polygons, s)
    gt, gt_border = drop_border(gt)
    pred, pred_border = drop_border(pred)

    row, matched = evaluate_pair(gt, pred, pixel_area_um2=pixel_size ** 2)
    patch = img[y:y + s, x:x + s]

    out = {
        "filename": filename, "species": _species(filename),
        "annotator": annotator, "crop_x": x, "crop_y": y, "crop_size": s,
        "pixel_size_um": pixel_size, "mask_threshold": cfg.OMNI_PARAMS.get("mask_threshold"),
        "model_type_used": model_type_used(), "config_version": cfg.CONFIG_VERSION,
        "n_polygons_drawn": len(polygons),
        "gt_dropped_border": gt_border, "pred_dropped_border": pred_border,
        **{k: (float(v) if isinstance(v, (np.floating, float)) else
               int(v) if isinstance(v, (np.integer, int)) else v)
           for k, v in row.items()},
    }
    if len(matched):
        out["median_iou"] = float(matched.iou.median())
        out["median_area_error_um2"] = float(matched.area_error_um2.median())
    return out, _png(_overlay(patch, gt, pred))
