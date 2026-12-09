"""
Full validation run, in one pass.

Four questions a reviewer can ask of an automated pipeline, answered
without manually annotated masks:

1. SEGMENTATION THRESHOLD (mask_threshold)
   Sweep several values and score each by boundary_gradient, the mean
   image gradient along the mask contour. A contour on the true cell
   edge sits on the steepest part of the intensity profile; a mask that
   spills into background sits on flat pixels and the score falls.

2. CALIBRATION (pixel_size_um)
   Compare measured dimensions with published ranges for each species.
   If one scale constant is consistent with both, the calibration is
   plausible; the two species take no part in each other's check.

3. PRECISION (measurement error against effect size)
   The fields of one slide are the same sample on the same preparation,
   so their spread is measurement noise. Comparing it with the spread
   between slides shows, variable by variable, whether signal exceeds
   noise.

4. DISCRIMINANT VALIDITY
   Every culture is pure, so species identity is known. AUC per
   descriptor: one that separates two organisms of known envelope
   architecture is responding to the specimen rather than the image.

The classifier is never modified here: prototypes, the five vote
thresholds and the polarity are read unchanged from the config.
"""
from __future__ import annotations

import io
import re

import cv2
import numpy as np
from skimage import measure

from . import config as cfg
from .features import compute_all_features
from .segmentation import (
    detect_background, effective_pixel_size_um, model_type_used, resize_if_large,
)
from .sweep import _quality, _segment, _shape, _overlay, _png_b64, RETENTION_MIN, PLATEAU_TOL, CROP

# Published reference ranges, used for comparison only, never to fit the calibration.
REFERENCE = {
    "E. coli":   {"metric": "length", "lo": 1.5, "hi": 3.0, "typ": 2.0},
    "S. aureus": {"metric": "diameter", "lo": 0.8, "hi": 1.1, "typ": 0.9},
}


def species_of(name):
    s = name.lower()
    if "coli" in s or re.search(r"e\d\.\d", s):
        return "E. coli"
    if ("aureus" in s or re.search(r"s\d\.\d", s)
            or re.match(r"^(ba|bhi|msa)\b", s.replace("(", " ").strip())):
        return "S. aureus"
    return "unknown"


def slide_of(name):
    s = re.sub(r"\s*\(\d+\)\s*$", "", name.rsplit(".", 1)[0])
    m = re.match(r"^H\d+[_-](.+)$", s)
    if m:
        return m.group(1)
    m = re.match(r"^(.*?)[\s_-]*H\d+$", s)
    return m.group(1).strip() if m else s


def auc(pos, neg):
    """AUC = P(value in group 1 > value in group 2), rank-based, no sklearn needed."""
    pos = np.asarray([v for v in pos if np.isfinite(v)], float)
    neg = np.asarray([v for v in neg if np.isfinite(v)], float)
    if len(pos) < 2 or len(neg) < 2:
        return np.nan
    allv = np.concatenate([pos, neg])
    order = allv.argsort()
    ranks = np.empty(len(allv), float)
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks across ties
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    r1 = ranks[:len(pos)].sum()
    u = r1 - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))


def _cv(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    if len(v) < 2 or v.mean() == 0:
        return np.nan
    return float(100 * v.std(ddof=1) / abs(v.mean()))


# ------------------------------------------------------------------
def run_validation(images, thresholds, sweep_limit=8, montage_limit=3):
    prod_mt = float(cfg.OMNI_PARAMS.get("mask_threshold", 0))
    thresholds = sorted(set([float(t) for t in thresholds] + [prod_mt]))

    prepared = []
    for name, img_src in images:
        img, scale = resize_if_large(img_src)
        prepared.append((name, img, cv2.cvtColor(img, cv2.COLOR_RGB2GRAY),
                         effective_pixel_size_um(scale)))

    # images for the sweep: alternate species so neither dominates
    by_sp = {}
    for item in prepared:
        by_sp.setdefault(species_of(item[0]), []).append(item)
    sweep_set, i = [], 0
    while len(sweep_set) < min(sweep_limit, len(prepared)):
        added = False
        for sp in sorted(by_sp):
            if i < len(by_sp[sp]) and len(sweep_set) < sweep_limit:
                sweep_set.append(by_sp[sp][i]); added = True
        if not added:
            break
        i += 1
    sweep_names = {x[0] for x in sweep_set}

    feat_rows, sweep_rows, errors, montages = [], [], [], []

    for name, img, gray, ps in prepared:
        lo, hi = cfg.area_filter_bounds_px(ps)
        per_th = {}
        ths = thresholds if name in sweep_names else [prod_mt]
        for th in ths:
            try:
                masks = _segment(gray, th)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{name} @ mt={th:g}: {type(exc).__name__}: {exc}")
                continue
            allr = measure.regionprops(masks)
            regions = [r for r in allr if lo <= r.area <= hi]
            masks_f = np.where(np.isin(masks, [r.label for r in regions]),
                               masks, 0).astype(np.int32)
            per_th[th] = masks_f

            row = {"filename": name, "species": species_of(name),
                   "slide": slide_of(name), "mask_threshold": th,
                   "pixel_size_um": ps, "n_raw": len(allr),
                   "detection_rate": (100*len(regions)/len(allr)) if allr else np.nan}
            if regions:
                row.update(_shape(regions, ps))
                row.update(_quality(gray, masks_f, regions))
            sweep_rows.append(row)

            if th == prod_mt and regions:
                try:
                    bg_rgb = detect_background(img, masks_f)
                    f = compute_all_features(img, gray, masks_f, regions, bg_rgb,
                                             pixel_size_um=ps)
                    feat_rows.append({"filename": name, "species": species_of(name),
                                      "slide": slide_of(name), **f})
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{name} features: {type(exc).__name__}: {exc}")

        if per_th and len(montages) < montage_limit and name in sweep_names:
            h, w = gray.shape
            c = min(CROP, h, w)
            crop = (h//2 - c//2, w//2 - c//2, c)
            panels = [img[crop[0]:crop[0]+c, crop[1]:crop[1]+c].copy()]
            labels = ["goc"]
            for th in sorted(per_th):
                panels.append(_overlay(img, per_th[th], crop))
                labels.append(f"mt={th:g}")
            montages.append({"filename": name, "labels": labels,
                             "png_b64": _png_b64(np.hstack(panels))})

    return {
        "sweep": _analyse_sweep(sweep_rows, thresholds, prod_mt),
        "calibration": _analyse_calibration(sweep_rows, prod_mt),
        "repeatability": _analyse_repeatability(feat_rows),
        "discrimination": _analyse_discrimination(feat_rows),
        "classifier": _analyse_classifier(feat_rows),
        "sweep_rows": sweep_rows, "feat_rows": feat_rows,
        "errors": errors, "montages": montages,
        "prod_mt": prod_mt, "thresholds": thresholds,
        "n_images": len(prepared), "n_sweep_images": len(sweep_names),
        "model_type_used": model_type_used(),
        "config_version": cfg.CONFIG_VERSION,
        "pixel_size_source": cfg.PIXEL_SIZE_UM_SOURCE,
    }


# ------------------------------------------------------------------
def _analyse_sweep(rows, thresholds, prod_mt):
    out = []
    for sp in sorted({r["species"] for r in rows}):
        per = []
        for th in thresholds:
            sub = [r for r in rows if r["species"] == sp
                   and r["mask_threshold"] == th and "boundary_gradient" in r]
            if len(sub) < 2:
                continue
            med = lambda k: float(np.nanmedian([r[k] for r in sub if k in r])) \
                if any(k in r for r in sub) else np.nan
            per.append({"mask_threshold": th, "n_images": len(sub),
                        **{k: med(k) for k in
                           ["boundary_gradient", "rim_minus_core", "detection_rate",
                            "n_objects", "eq_diameter_um", "median_major_um",
                            "median_minor_um", "median_ar"]}})
        if not per:
            continue
        per.sort(key=lambda s: s["mask_threshold"])
        base = per[0]["n_objects"]
        for s in per:
            s["retention"] = s["n_objects"]/base if base else np.nan
            s["eligible"] = bool(np.isfinite(s["retention"]) and s["retention"] >= RETENTION_MIN)
        elig = [s for s in per if s["eligible"] and np.isfinite(s["boundary_gradient"])]
        rec, plateau = None, []
        if elig:
            best = max(s["boundary_gradient"] for s in elig)
            plateau = [s["mask_threshold"] for s in elig
                       if s["boundary_gradient"] >= PLATEAU_TOL*best]
            rec = min(plateau)
        for s in per:
            s["in_plateau"] = s["mask_threshold"] in plateau
            s["recommended"] = (s["mask_threshold"] == rec)
        out.append({"species": sp, "table": per, "recommended": rec,
                    "plateau": plateau,
                    "at_edge": bool(rec is not None and rec == max(thresholds))})

    # shared value: maximise the lower of the two species-normalised curves
    common = None
    if len(out) >= 2:
        curves = {}
        for o in out:
            m = max((s["boundary_gradient"] for s in o["table"]
                     if np.isfinite(s["boundary_gradient"])), default=np.nan)
            curves[o["species"]] = {s["mask_threshold"]:
                                    (s["boundary_gradient"]/m if m else np.nan,
                                     s["eligible"]) for s in o["table"]}
        shared = set.intersection(*[set(c) for c in curves.values()])
        sc = {}
        for t in shared:
            vals = [curves[sp][t][0] for sp in curves]
            good = all(curves[sp][t][1] for sp in curves)
            if good and all(np.isfinite(v) for v in vals):
                sc[t] = min(vals)
        if sc:
            best_t = max(sc, key=sc.get)
            common = min(t for t in sc if sc[t] >= PLATEAU_TOL*sc[best_t])
    return {"per_species": out, "common": common, "prod_mt": prod_mt}


def _analyse_calibration(rows, prod_mt):
    out = []
    for sp, ref in REFERENCE.items():
        sub = [r for r in rows if r["species"] == sp and r["mask_threshold"] == prod_mt]
        if not sub:
            continue
        key = "median_major_um" if ref["metric"] == "length" else "eq_diameter_um"
        vals = [r[key] for r in sub if key in r and np.isfinite(r[key])]
        if not vals:
            continue
        med = float(np.median(vals))
        implied = cfg.PIXEL_SIZE_UM_SOURCE * ref["typ"] / med if med else np.nan
        out.append({"species": sp, "metric": ref["metric"], "measured": med,
                    "lo": ref["lo"], "hi": ref["hi"], "typ": ref["typ"],
                    "n_images": len(vals), "in_range": bool(ref["lo"] <= med <= ref["hi"]),
                    "implied_pixel_size": implied})
    if len(out) == 2:
        a, b = out[0]["implied_pixel_size"], out[1]["implied_pixel_size"]
        spread = 100*abs(a-b)/((a+b)/2) if np.isfinite(a) and np.isfinite(b) else np.nan
    else:
        spread = np.nan
    return {"rows": out, "spread_pct": spread,
            "current": cfg.PIXEL_SIZE_UM_SOURCE}


def _analyse_repeatability(feat_rows):
    """Field-to-field noise within a slide, against slide-to-slide variation."""
    if not feat_rows:
        return []
    keys = [k for k in feat_rows[0]
            if k.startswith(("sv1_", "sv2_", "sv3_"))
            and isinstance(feat_rows[0][k], (int, float))]
    out = []
    for sp in sorted({r["species"] for r in feat_rows}):
        sub = [r for r in feat_rows if r["species"] == sp]
        slides = {}
        for r in sub:
            slides.setdefault(r["slide"], []).append(r)
        usable = {s: v for s, v in slides.items() if len(v) >= 2}
        if not usable:
            continue
        for k in keys:
            within = [_cv([r[k] for r in v]) for v in usable.values()]
            within = [x for x in within if np.isfinite(x)]
            if not within:
                continue
            means = [np.nanmean([r[k] for r in v]) for v in slides.values()]
            between = _cv(means)
            w = float(np.mean(within))
            out.append({"species": sp, "variable": k, "n_slides": len(usable),
                        "cv_within_slide": w, "cv_between_slides": between,
                        "ratio": (between/w) if w and np.isfinite(between) else np.nan})
    out.sort(key=lambda r: (-(r["ratio"] if np.isfinite(r["ratio"]) else -1)))
    return out


def _analyse_discrimination(feat_rows):
    sps = sorted({r["species"] for r in feat_rows})
    if len(sps) != 2:
        return []
    a, b = sps
    keys = [k for k in feat_rows[0]
            if k.startswith(("sv1_", "sv2_", "sv3_"))
            and isinstance(feat_rows[0][k], (int, float))]
    out = []
    for k in keys:
        va = [r[k] for r in feat_rows if r["species"] == a and k in r]
        vb = [r[k] for r in feat_rows if r["species"] == b and k in r]
        u = auc(va, vb)
        if np.isfinite(u):
            out.append({"variable": k, "auc": u, "auc_abs": max(u, 1-u),
                        "higher_in": a if u > 0.5 else b})
    out.sort(key=lambda r: -r["auc_abs"])
    return out


def _analyse_classifier(feat_rows):
    out = []
    for sp in sorted({r["species"] for r in feat_rows}):
        sub = [r for r in feat_rows if r["species"] == sp]
        pos = float(np.median([r.get("sv3_gram_pos_pct", np.nan) for r in sub]))
        neg = float(np.median([r.get("sv3_gram_neg_pct", np.nan) for r in sub]))
        unc = float(np.median([r.get("sv3_gram_mixed_pct", np.nan) for r in sub]))
        brr = float(np.median([r.get("sv1_blue_red_ratio", np.nan) for r in sub]))
        out.append({"species": sp, "n_images": len(sub), "gram_pos_pct": pos,
                    "gram_neg_pct": neg, "unclear_pct": unc, "blue_red_ratio": brr,
                    "expected": "Gram+" if "aureus" in sp else "Gram-"})
    return out


def to_csv(rows):
    keys, seen = [], set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k); keys.append(k)
    buf = io.StringIO()
    buf.write(",".join(keys) + "\n")
    for r in rows:
        buf.write(",".join("" if r.get(k) is None else str(r.get(k)) for k in keys) + "\n")
    return buf.getvalue()
