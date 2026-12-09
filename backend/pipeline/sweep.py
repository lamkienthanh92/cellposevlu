"""
mask_threshold sweep, served as a self-contained web page.

Reviewer 1 asks why the segmentation parameters are what they are.
This runs the same images through several mask_threshold values and
scores each one with two measures that need no ground truth:

  boundary_gradient  mean image gradient along the mask contour. A
                     contour on the real cell edge sits on a steep
                     gradient; a mask that bleeds into background sits
                     on flat pixels, so this drops. HIGHER IS BETTER.
                     This is the primary criterion.

  rim_minus_core     mean intensity of the outer 2 px of each mask
                     minus its interior. Cells are dark on a light
                     field, so an over-grown mask has a bright rim and
                     this rises. LOWER IS BETTER. Note it can never
                     reach zero on blurred cells, because a real cell
                     edge is itself a gradient -- use it only to
                     compare thresholds, never as an absolute target.

A threshold is only eligible if it keeps at least RETENTION_MIN of the
cells found at the lowest threshold; otherwise a mask can look tidy
simply because the difficult cells were thrown away. Among eligible
thresholds within PLATEAU_TOL of the best score, the LOWEST is
recommended, since at equal quality it retains the most cells.

Everything else (classifier, prototypes, vote thresholds, area filter,
pixel calibration) is read from classifier_config.json and left alone.
"""
from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from scipy import ndimage
from skimage import measure

from . import config as cfg
from .segmentation import (
    get_model, model_type_used, resize_if_large, effective_pixel_size_um,
)

RETENTION_MIN = 0.90
PLATEAU_TOL = 0.99
CROP = 380


def _segment(gray, mask_threshold):
    """Production parameters with mask_threshold overridden."""
    from omnipose.utils import normalize99
    params = dict(cfg.OMNI_PARAMS)
    params["mask_threshold"] = float(mask_threshold)
    model = get_model()
    out = model.eval([normalize99(gray.astype(float))], **params)
    return np.asarray(out[0][0], dtype=np.int32)


def _quality(gray, masks, regions):
    if not regions:
        return {"boundary_gradient": float("nan"), "rim_minus_core": float("nan")}
    g = gray.astype(float)
    grad = np.sqrt(cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3) ** 2 +
                   cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3) ** 2)
    bnd, rim_core = [], []
    for r in regions:
        r0, c0, r1, c1 = r.bbox
        sl = (slice(max(r0 - 3, 0), min(r1 + 3, masks.shape[0])),
              slice(max(c0 - 3, 0), min(c1 + 3, masks.shape[1])))
        cm = masks[sl] == r.label
        if cm.sum() < 10:
            continue
        contour = cm & ~ndimage.binary_erosion(cm, iterations=1)
        if contour.sum() >= 4:
            bnd.append(grad[sl][contour].mean())
        core = ndimage.binary_erosion(cm, iterations=2)
        rim = cm & ~core
        if core.sum() >= 4 and rim.sum() >= 4:
            rim_core.append(g[sl][rim].mean() - g[sl][core].mean())
    return {"boundary_gradient": float(np.mean(bnd)) if bnd else float("nan"),
            "rim_minus_core": float(np.mean(rim_core)) if rim_core else float("nan")}


def _shape(regions, pixel_size_um):
    area = np.array([r.area for r in regions], float)
    per = np.array([r.perimeter for r in regions], float)
    maj = np.array([getattr(r, "axis_major_length", None) or r.major_axis_length
                    for r in regions], float)
    mnr = np.array([getattr(r, "axis_minor_length", None) or r.minor_axis_length
                    for r in regions], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        circ = np.where(per > 0, 4 * np.pi * area / per ** 2, 0.0)
        ar = np.where(mnr > 0, maj / mnr, 1.0)
    return {
        "n_objects": len(regions),
        "median_area_um2": float(np.median(area)) * pixel_size_um ** 2,
        "eq_diameter_um": float(2 * np.sqrt(np.median(area) / np.pi)) * pixel_size_um,
        "median_major_um": float(np.median(maj)) * pixel_size_um,
        "median_minor_um": float(np.median(mnr)) * pixel_size_um,
        "median_ar": float(np.median(ar)),
        "median_circularity": float(np.median(circ)),
    }


def _overlay(img, masks, crop):
    y, x, c = crop
    out, m = img[y:y + c, x:x + c].copy(), masks[y:y + c, x:x + c]
    edge = np.zeros(m.shape, bool)
    for lab in np.unique(m):
        if lab:
            cm = m == lab
            edge |= cm & ~ndimage.binary_erosion(cm)
    out[edge] = [0, 255, 0]
    return out


def _png_b64(rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


def run_sweep(images, thresholds, montage_limit=4):
    """
    images     : list of (filename, RGB ndarray)
    thresholds : list of float
    returns    : dict with rows, summary, recommendation, montages
    """
    rows, montages = [], []
    cache = []

    for name, img_src in images:
        img, scale = resize_if_large(img_src)
        pixel_size = effective_pixel_size_um(scale)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        lo, hi = cfg.area_filter_bounds_px(pixel_size)
        per_th = {}
        for th in thresholds:
            try:
                masks = _segment(gray, th)
            except Exception as exc:  # noqa: BLE001
                rows.append({"filename": name, "mask_threshold": th,
                             "error": f"{type(exc).__name__}: {exc}"})
                continue
            allr = measure.regionprops(masks)
            regions = [r for r in allr if lo <= r.area <= hi]
            keep = [r.label for r in regions]
            masks_f = np.where(np.isin(masks, keep), masks, 0).astype(np.int32)
            row = {"filename": name, "mask_threshold": th,
                   "pixel_size_um": pixel_size, "n_raw": len(allr),
                   "detection_rate": (100 * len(regions) / len(allr)) if allr else float("nan"),
                   "error": None}
            if regions:
                row.update(_shape(regions, pixel_size))
                row.update(_quality(gray, masks_f, regions))
            rows.append(row)
            per_th[th] = masks_f
        if per_th and len(cache) < montage_limit:
            cache.append((name, img, gray, per_th))

    summary, rec = _summarise(rows, thresholds)

    for name, img, gray, per_th in cache:
        h, w = gray.shape
        c = min(CROP, h, w)
        crop = (h // 2 - c // 2, w // 2 - c // 2, c)
        raw = img[crop[0]:crop[0] + c, crop[1]:crop[1] + c].copy()
        panels, labels = [raw], ["goc"]
        show = [t for t in thresholds if t in per_th]
        if rec is not None and len(show) > 4:
            picks = sorted({show[0], rec, show[-1]})
            show = [t for t in show if t in picks]
        for th in show:
            panels.append(_overlay(img, per_th[th], crop))
            n = int(np.count_nonzero(np.bincount(per_th[th].ravel())[1:]))
            labels.append(f"mt={th:g} n={n}" + ("  <= CHON" if th == rec else ""))
        montages.append({"filename": name, "labels": labels,
                         "png_b64": _png_b64(np.hstack(panels))})

    return {"rows": rows, "summary": summary, "recommended": rec,
            "montages": montages, "model_type_used": model_type_used(),
            "config_version": cfg.CONFIG_VERSION}


def _summarise(rows, thresholds):
    ok = [r for r in rows if not r.get("error") and "boundary_gradient" in r]
    if not ok:
        return [], None
    summary = []
    for th in thresholds:
        sub = [r for r in ok if r["mask_threshold"] == th]
        if not sub:
            continue
        def med(k):
            v = [r[k] for r in sub if k in r and np.isfinite(r[k])]
            return float(np.median(v)) if v else float("nan")
        summary.append({"mask_threshold": th, "n_images": len(sub),
                        **{k: med(k) for k in
                           ["boundary_gradient", "rim_minus_core", "detection_rate",
                            "n_objects", "eq_diameter_um", "median_major_um",
                            "median_minor_um", "median_ar", "median_circularity"]}})
    if not summary:
        return [], None

    summary.sort(key=lambda s: s["mask_threshold"])
    base_n = summary[0]["n_objects"]
    for s in summary:
        s["retention"] = (s["n_objects"] / base_n) if base_n else float("nan")
        s["eligible"] = bool(np.isfinite(s["retention"]) and s["retention"] >= RETENTION_MIN)

    elig = [s for s in summary if s["eligible"] and np.isfinite(s["boundary_gradient"])]
    if not elig:
        return summary, None
    best = max(s["boundary_gradient"] for s in elig)
    plateau = [s for s in elig if s["boundary_gradient"] >= PLATEAU_TOL * best]
    rec = min(s["mask_threshold"] for s in plateau)
    for s in summary:
        s["in_plateau"] = s in plateau
        s["recommended"] = (s["mask_threshold"] == rec)
    return summary, rec


def to_csv(rows):
    """Serialise a list of dicts as RFC 4180 CSV.

    Fields are quoted by csv.writer, so a value that itself contains a comma
    (config_version carries one: "2026-10a (direct 100x calibration, 0.0318
    um/px)") no longer splits into two columns and shifts every column after
    it by one. Before this, the exported per-image table had 66 fields on each
    data row against 65 in the header, which pandas and Excel both misread.
    """
    import csv as _csv

    keys, seen = [], set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k); keys.append(k)
    out = io.StringIO()
    w = _csv.writer(out, lineterminator="\n")
    w.writerow(keys)
    for r in rows:
        w.writerow(["" if r.get(k) is None else r.get(k) for k in keys])
    return out.getvalue()
