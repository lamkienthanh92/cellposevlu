"""
Runs the full pipeline on one already-decoded RGB image:
resize -> segment -> background -> 90-variable features -> per-cell
Gram voting -> overlay figure.

Both /analyze and /analyze-batch call this single function, so results
cannot drift between entry points.

The scale factor from `resize_if_large` is now carried through to
feature extraction and reported in the result, which is what fixes the
area/length calibration bug.
"""
import time

import numpy as np

from . import config as cfg
from .segmentation import (
    preprocess_image,
    detect_background,
    segment_image,
    resize_if_large,
    effective_pixel_size_um,
    model_type_used,
)
from .classifier import classify_cells_array
from .features import compute_all_features
from .visualize import build_combined_figure
from .provenance import run_metadata

try:
    from scipy import ndimage as _ndi
except ImportError:  # pragma: no cover
    _ndi = None


def analyze_one_image(img_rgb: np.ndarray, filename: str,
                      with_figure: bool = True) -> dict:
    t0 = time.time()

    source_h, source_w = img_rgb.shape[:2]
    img, scale = resize_if_large(img_rgb)
    pixel_size_um = effective_pixel_size_um(scale)

    _img_pre, gray = preprocess_image(img)
    masks, valid_regions = segment_image(gray, pixel_size_um=pixel_size_um)

    geometry = {
        "source_width_px": int(source_w),
        "source_height_px": int(source_h),
        "resize_scale": round(float(scale), 6),
        "pixel_size_um_effective": round(float(pixel_size_um), 6),
        "pixel_size_um_source": cfg.PIXEL_SIZE_UM_SOURCE,
    }
    meta = run_metadata(cfg.as_dict(), model_type_used())

    if not valid_regions:
        return {
            "filename": filename,
            "total_cells": 0,
            "message": "No cells passed the segmentation size filter.",
            "geometry": geometry,
            "provenance": meta,
            "processing_time_seconds": round(time.time() - t0, 2),
        }

    background_rgb = detect_background(img, masks)

    features = compute_all_features(
        img, gray, masks, valid_regions, background_rgb,
        pixel_size_um=pixel_size_um,
    )
    features = {
        k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
        for k, v in features.items()
    }

    # Per-cell labels (also used to colour the overlay).
    red = img[:, :, 0].astype(float)
    green = img[:, :, 1].astype(float)
    blue = img[:, :, 2].astype(float)
    labels = np.array([r.label for r in valid_regions], dtype=np.int32)

    if _ndi is not None:
        cells_rgb = np.column_stack([
            np.asarray(_ndi.mean(red, labels=masks, index=labels), dtype=float),
            np.asarray(_ndi.mean(green, labels=masks, index=labels), dtype=float),
            np.asarray(_ndi.mean(blue, labels=masks, index=labels), dtype=float),
        ])
    else:  # pragma: no cover
        cells_rgb = np.array([
            [red[masks == l].mean(), green[masks == l].mean(), blue[masks == l].mean()]
            for l in labels
        ])

    gram_labels, ratios = classify_cells_array(cells_rgb, background_rgb)

    counts = {
        "gram_positive": int(np.sum(gram_labels == "gram_positive")),
        "gram_negative": int(np.sum(gram_labels == "gram_negative")),
        "unclear": int(np.sum(gram_labels == "unclear")),
    }
    cell_labels = {int(l): str(g) for l, g in zip(labels, gram_labels)}

    cells = [
        {
            "cell_id": int(r.label),
            "area_px": int(r.area),
            "area_um2": round(float(r.area) * pixel_size_um ** 2, 4),
            "centroid": [float(r.centroid[1]), float(r.centroid[0])],
            "classification": str(g),
            "blue_red_ratio": round(float(br), 3),
        }
        for r, g, br in zip(valid_regions, gram_labels, ratios)
    ]

    total = len(valid_regions)
    result = {
        "filename": filename,
        "total_cells": total,
        "counts": counts,
        "percentages": {k: round(100 * v / total, 1) for k, v in counts.items()},
        "cells": cells,
        "features": features,
        "geometry": geometry,
        "provenance": meta,
        "processing_time_seconds": round(time.time() - t0, 2),
    }
    if with_figure:
        # pixel_size_um is already the EFFECTIVE size for `img`, which is
        # what the scale bar must use: img has been downscaled by `scale`.
        result["combined_image"] = build_combined_figure(
            img, masks, valid_regions, cell_labels,
            pixel_size_um=pixel_size_um)
    return result
