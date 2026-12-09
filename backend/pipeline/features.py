"""
Per-image feature extraction -- SV1 (intensity/staining), SV2
(cell-wall imaging proxies), SV3 (morphology + Gram labels).

Numerically identical to the published pipeline except where the
original was wrong or non-reproducible:

1. GEOMETRY IS NOW EXPLICIT. `pixel_size_um` is a required argument.
   The previous module-level PIXEL_SIZE = 0.1 was applied to images
   that had already been downscaled to 1024 px. Downscaling by `scale`
   removes pixels, so with the source calibration every area came out
   UNDER-estimated by a factor scale^2 and every length by scale --
   e.g. a 2048 px source image (scale 0.5) reported a quarter of the
   true area. Feed `effective_pixel_size_um(scale)` from
   segmentation.py instead.

2. TEXTURE SAMPLING IS DETERMINISTIC. `random.sample` was unseeded, so
   sv2_texture_* differed between two runs on the same image. A seeded
   generator makes runs byte-reproducible; the seed is recorded in the
   output.

3. THE LYSIS THRESHOLD COMES FROM CONFIG, in micrometres, instead of
   being hard-coded as `a < 0.5` against a mis-scaled area.

4. sv1_total_cells counts distinct labels instead of `masks.max()`,
   which over-counts whenever a label id is missing (Omnipose with
   affinity_seg does leave gaps).

Performance: per-cell statistics use scipy.ndimage label-indexed
reductions and per-region bounding boxes instead of building a
full-image boolean mask per cell. On a 1,600-cell image this is the
difference between minutes and seconds, and the local-standard-
deviation texture map is computed in closed form rather than with a
Python callback per pixel. Values are unchanged; see
scripts/test_metrics.py for the equivalence tests.
"""
import numpy as np
import cv2
from scipy import ndimage

from . import config as cfg
from .classifier import classify_cells_array

# 0 or None means "use every valid cell". The original value of 20 was a
# speed compromise for the old per-cell boolean-mask loop; with the
# label-indexed ndimage reductions used here the cost no longer depends
# on cell count, so the subsample is pure lost precision. Measured on the
# 363-image dataset, the six subsampled texture variables carried ~2x the
# technical (between-field) noise of the SV2 variables computed on all
# cells (E. coli 42.8% vs 21.5%; S. aureus 34.8% vs 24.0%), and the
# dispersion-based ones were worst: texture_diversity was 71% pure noise
# in both species. Median cell counts are 1044 (S. aureus) and 218
# (E. coli), so 20 discarded 91-98% of the available cells.
TEXTURE_SAMPLE_SIZE = 0
TEXTURE_SEED = 20260724


# --------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------
def _labels_of(valid_regions):
    return np.array([r.label for r in valid_regions], dtype=np.int32)


def _axis_major(region):
    """skimage renamed these in 0.26; support both spellings."""
    return getattr(region, "axis_major_length", None) or region.major_axis_length


def _axis_minor(region):
    return getattr(region, "axis_minor_length", None) or region.minor_axis_length


def _padded_window(region, shape, pad):
    """Bounding box of `region` grown by `pad`, clipped to the image."""
    min_r, min_c, max_r, max_c = region.bbox
    r0, c0 = max(min_r - pad, 0), max(min_c - pad, 0)
    r1, c1 = min(max_r + pad, shape[0]), min(max_c + pad, shape[1])
    return slice(r0, r1), slice(c0, c1)


def local_std(gray, size=5):
    """
    Local standard deviation over a `size` x `size` window.

    Closed form of ndimage.generic_filter(gray, np.std, size=size):
    sqrt(E[x^2] - E[x]^2), same 'reflect' boundary handling, same
    population (ddof=0) definition. Orders of magnitude faster.
    """
    x = gray.astype(np.float64)
    mean = ndimage.uniform_filter(x, size=size, mode="reflect")
    mean_sq = ndimage.uniform_filter(x * x, size=size, mode="reflect")
    var = np.clip(mean_sq - mean * mean, 0, None)
    return np.sqrt(var)


def calculate_snr(cell_intensity, background):
    if len(background) > 0 and background.std() > 0:
        return cell_intensity.mean() / background.std()
    return 0


def calculate_shannon_diversity(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return 0
    hist, _ = np.histogram(values, bins=5)
    hist = hist[hist > 0]
    if hist.size == 0:
        return 0
    proportions = hist / hist.sum()
    return float(-np.sum(proportions * np.log(proportions)))


# --------------------------------------------------------------------
# SV2 blocks
# --------------------------------------------------------------------
_TEXTURE_KEYS = ["mean_texture_roughness", "std_texture_roughness",
                 "mean_texture_contrast", "texture_uniformity",
                 "texture_diversity", "texture_range"]


def analyze_texture_sampled(gray, masks, valid_regions,
                            sample_size=TEXTURE_SAMPLE_SIZE, seed=TEXTURE_SEED):
    """
    Texture statistics over the cells. `sample_size` of 0 or None uses
    every valid cell (recommended); a positive value draws that many at
    random with a fixed seed, reproducing the legacy behaviour.
    """
    if not valid_regions:
        return {k: 0 for k in _TEXTURE_KEYS}

    labels = _labels_of(valid_regions)
    if sample_size and sample_size > 0 and sample_size < len(labels):
        rng = np.random.default_rng(seed)
        sampled = np.sort(rng.choice(labels, size=int(sample_size), replace=False))
    else:
        sampled = labels

    texture_map = local_std(gray, size=5)
    texture_values = np.asarray(
        ndimage.mean(texture_map, labels=masks, index=sampled), dtype=float)
    contrast_values = np.asarray(
        ndimage.standard_deviation(gray.astype(float), labels=masks, index=sampled),
        dtype=float)

    texture_values = texture_values[np.isfinite(texture_values)]
    if texture_values.size == 0:
        return {k: 0 for k in _TEXTURE_KEYS}

    return {
        "mean_texture_roughness": float(np.mean(texture_values)),
        "std_texture_roughness": float(np.std(texture_values)),
        "mean_texture_contrast": float(np.mean(contrast_values)),
        "texture_uniformity": float(100 / (1 + np.std(texture_values))),
        "texture_diversity": calculate_shannon_diversity(texture_values),
        "texture_range": float(np.max(texture_values) - np.min(texture_values)),
    }


_EDGE_KEYS = ["mean_edge_intensity", "mean_edge_sharpness",
              "std_edge_intensity", "edge_uniformity", "mean_boundary_contrast"]


def analyze_edges_cached(gray, masks, valid_regions):
    if not valid_regions:
        return {k: 0 for k in _EDGE_KEYS}

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    gray_f = gray.astype(float)

    edge_int, edge_sharp, bnd_contrast = [], [], []
    for region in valid_regions:
        win = _padded_window(region, masks.shape, pad=3)
        cell_mask = masks[win] == region.label
        grad_w = grad[win]
        gray_w = gray_f[win]

        eroded = ndimage.binary_erosion(cell_mask, iterations=1)
        boundary = cell_mask & ~eroded
        if boundary.sum() < 5:
            continue
        edge_int.append(grad_w[boundary].mean())
        edge_sharp.append(np.percentile(grad_w[boundary], 75))

        dilated = ndimage.binary_dilation(cell_mask, iterations=2)
        ring = dilated & ~cell_mask
        if ring.sum() > 0:
            bnd_contrast.append(abs(gray_w[cell_mask].mean() - gray_w[ring].mean()))

    if not edge_int:
        return {k: 0 for k in _EDGE_KEYS}

    edge_int = np.asarray(edge_int)
    mean_ei = float(edge_int.mean())
    return {
        "mean_edge_intensity": mean_ei,
        "mean_edge_sharpness": float(np.mean(edge_sharp)),
        "std_edge_intensity": float(edge_int.std()),
        "edge_uniformity": float(100 - (edge_int.std() / mean_ei * 100)) if mean_ei > 0 else 0,
        "mean_boundary_contrast": float(np.mean(bnd_contrast)) if bnd_contrast else 0,
    }


_WALL_KEYS = ["mean_wall_thickness_estimate", "median_wall_thickness_estimate",
              "std_wall_thickness", "cv_wall_thickness", "max_wall_thickness"]


def analyze_wall_thickness_fast(masks, valid_regions, pixel_size_um):
    if not valid_regions:
        return {k: 0 for k in _WALL_KEYS}

    dist_all = ndimage.distance_transform_edt(masks > 0)
    labels = _labels_of(valid_regions)
    thicknesses = np.asarray(
        ndimage.mean(dist_all, labels=masks, index=labels), dtype=float) * pixel_size_um
    thicknesses = thicknesses[np.isfinite(thicknesses)]
    if thicknesses.size == 0:
        return {k: 0 for k in _WALL_KEYS}

    mt = float(thicknesses.mean())
    return {
        "mean_wall_thickness_estimate": mt,
        "median_wall_thickness_estimate": float(np.median(thicknesses)),
        "std_wall_thickness": float(thicknesses.std()),
        "cv_wall_thickness": float(thicknesses.std() / mt * 100) if mt > 0 else 0,
        "max_wall_thickness": float(thicknesses.max()),
    }


_MEMBRANE_KEYS = ["mean_intensity_uniformity", "mean_shape_regularity",
                  "membrane_integrity_score", "pct_intact_cells", "fragmentation_index"]


def analyze_membrane_integrity(gray, masks, valid_regions):
    if not valid_regions:
        return {k: 0 for k in _MEMBRANE_KEYS}

    labels = _labels_of(valid_regions)
    gray_f = gray.astype(float)
    areas = np.array([r.area for r in valid_regions], dtype=float)

    means = np.asarray(ndimage.mean(gray_f, labels=masks, index=labels), dtype=float)
    stds = np.asarray(ndimage.standard_deviation(gray_f, labels=masks, index=labels),
                      dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(means > 0, stds / means * 100, 100.0)
    uniformity = 100 - np.minimum(cv, 100)
    # Cells of <= 10 px contributed u = 0 to the "intact" test but were
    # excluded from the uniformity mean in the original code.
    small = areas <= 10
    uniformity_for_mean = uniformity[~small]

    perims = np.array([r.perimeter for r in valid_regions], dtype=float)
    solidities = np.array([r.solidity for r in valid_regions], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        circ = np.where(perims > 0, 4 * np.pi * areas / perims ** 2, 0.0)
    regularity = circ * solidities

    u_for_test = np.where(small, 0.0, uniformity)
    intact = int(np.sum((u_for_test > 70) & (regularity > 0.7)))
    n = len(valid_regions)

    mean_u = float(uniformity_for_mean.mean()) if uniformity_for_mean.size else 0.0
    mean_reg = float(regularity.mean())
    return {
        "mean_intensity_uniformity": mean_u,
        "mean_shape_regularity": mean_reg,
        "membrane_integrity_score": (mean_u + mean_reg * 100) / 2 if uniformity_for_mean.size else 0,
        "pct_intact_cells": intact / n * 100 if n > 0 else 0,
        "fragmentation_index": (n - intact) / n * 100 if n > 0 else 0,
    }


_PEPTIDO_KEYS = ["mean_cv_retention", "median_cv_retention",
                 "std_cv_retention", "cv_retention_range", "peptidoglycan_score"]


def analyze_peptidoglycan(img, masks, valid_regions, background_rgb):
    """
    NOTE ON NAMING: `peptidoglycan_score` is 3 x (background blue minus
    mean cell blue), clipped to 0-100. It is a blue-channel retention
    index, not a peptidoglycan measurement. The neutral name
    `blue_retention_index` is emitted alongside it so the manuscript
    can move to neutral terminology without breaking old analyses.
    """
    if not valid_regions:
        return {k: 0 for k in _PEPTIDO_KEYS}

    blue = img[:, :, 2].astype(float)
    labels = _labels_of(valid_regions)
    bg_b = float(background_rgb[2])
    cv_retentions = bg_b - np.asarray(
        ndimage.mean(blue, labels=masks, index=labels), dtype=float)
    mean_ret = float(cv_retentions.mean())
    return {
        "mean_cv_retention": mean_ret,
        "median_cv_retention": float(np.median(cv_retentions)),
        "std_cv_retention": float(cv_retentions.std()),
        "cv_retention_range": float(cv_retentions.max() - cv_retentions.min()),
        "peptidoglycan_score": float(np.clip(mean_ret * 3, 0, 100)),
    }


# --------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------
def compute_all_features(img_original, gray, masks, valid_regions, background_rgb,
                         pixel_size_um, texture_seed=TEXTURE_SEED,
                         lysis_threshold_um2=None, texture_sample_size=None):
    """
    Returns the full ~90-variable dict.

    pixel_size_um : EFFECTIVE calibration of `img_original` / `masks`
                    (i.e. after any downscaling). Required.
    """
    if pixel_size_um is None or pixel_size_um <= 0:
        raise ValueError("pixel_size_um must be a positive number")
    if lysis_threshold_um2 is None:
        lysis_threshold_um2 = cfg.LYSIS_AREA_THRESHOLD_UM2
    if texture_sample_size is None:
        texture_sample_size = getattr(cfg, "TEXTURE_SAMPLE_SIZE", TEXTURE_SAMPLE_SIZE)

    pixel_area = pixel_size_um ** 2
    n_valid = len(valid_regions)
    if n_valid == 0:
        raise ValueError("compute_all_features requires at least one valid region")

    # Distinct labels, not max label id.
    n_cells = int(np.count_nonzero(np.bincount(masks.ravel())[1:]))

    red = img_original[:, :, 0].astype(float)
    green = img_original[:, :, 1].astype(float)
    blue = img_original[:, :, 2].astype(float)
    cell_mask_all = masks > 0
    background_mask = ~cell_mask_all

    # --- SV1: intensity & staining -------------------------------
    blue_cells, red_cells = blue[cell_mask_all], red[cell_mask_all]
    blue_bg, red_bg = blue[background_mask], red[background_mask]

    sv1_blue_mean, sv1_blue_std = blue_cells.mean(), blue_cells.std()
    sv1_blue_median = np.median(blue_cells)
    sv1_blue_cv_pct = sv1_blue_std / sv1_blue_mean * 100 if sv1_blue_mean > 0 else 0
    sv1_blue_min, sv1_blue_max = blue_cells.min(), blue_cells.max()

    sv1_red_mean, sv1_red_std = red_cells.mean(), red_cells.std()
    sv1_red_median = np.median(red_cells)
    sv1_red_cv_pct = sv1_red_std / sv1_red_mean * 100 if sv1_red_mean > 0 else 0
    sv1_red_min, sv1_red_max = red_cells.min(), red_cells.max()

    sv1_blue_bg_mean = blue_bg.mean() if blue_bg.size else 0
    sv1_blue_bg_std = blue_bg.std() if blue_bg.size else 0
    sv1_red_bg_mean = red_bg.mean() if red_bg.size else 0
    sv1_red_bg_std = red_bg.std() if red_bg.size else 0
    sv1_bg_noise = (sv1_blue_bg_std + sv1_red_bg_std) / 2

    sv1_blue_red_ratio = sv1_blue_mean / sv1_red_mean if sv1_red_mean > 0 else 0
    denom = sv1_blue_mean + sv1_red_mean + 1e-9
    sv1_contrast_ratio = (sv1_blue_mean - sv1_red_mean) / denom
    sv1_color_separation = abs(sv1_blue_mean - sv1_red_mean) / denom
    sv1_staining_quality = sv1_blue_mean / (sv1_blue_std + sv1_red_std + 1e-9)
    sv1_dynamic_range = (sv1_blue_max - sv1_blue_min + sv1_red_max - sv1_red_min) / 2
    sv1_intensity_balance = (min(sv1_blue_mean, sv1_red_mean)
                             / (max(sv1_blue_mean, sv1_red_mean) + 1e-9))
    sv1_blue_snr = calculate_snr(blue_cells, blue_bg)
    sv1_red_snr = calculate_snr(red_cells, red_bg)
    sv1_combined_snr = (sv1_blue_snr + sv1_red_snr) / 2
    sv1_signal_clarity = (sv1_blue_mean + sv1_red_mean) / (sv1_blue_std + sv1_red_std + 1e-9)
    sv1_noise_ratio = sv1_bg_noise / ((sv1_blue_mean + sv1_red_mean) / 2 + 1e-9)
    sv1_bg_uniformity = 100 - sv1_bg_noise

    # --- SV2: cell-wall imaging proxies --------------------------
    tex = analyze_texture_sampled(gray, masks, valid_regions,
                                  sample_size=texture_sample_size, seed=texture_seed)
    edg = analyze_edges_cached(gray, masks, valid_regions)
    wth = analyze_wall_thickness_fast(masks, valid_regions, pixel_size_um)
    mig = analyze_membrane_integrity(gray, masks, valid_regions)
    pep = analyze_peptidoglycan(img_original, masks, valid_regions, background_rgb)

    sv2_wall_quality_score = (edg["mean_edge_sharpness"] / 10
                              + mig["membrane_integrity_score"] / 2
                              + pep["peptidoglycan_score"]) / 3
    sv2_wall_uniformity = (edg["edge_uniformity"] + mig["mean_intensity_uniformity"]) / 2
    sv2_wall_strength_index = (pep["peptidoglycan_score"] + mig["pct_intact_cells"]) / 2
    sv2_permeability = 100 - sv2_wall_strength_index

    # --- SV3: morphology & Gram labels ---------------------------
    labels = _labels_of(valid_regions)
    areas_px = np.array([r.area for r in valid_regions], dtype=float)
    areas_um = areas_px * pixel_area
    perims = np.array([r.perimeter for r in valid_regions], dtype=float)
    major = np.array([_axis_major(r) for r in valid_regions], dtype=float)
    minor = np.array([_axis_minor(r) for r in valid_regions], dtype=float)
    solidities = np.array([r.solidity for r in valid_regions], dtype=float)
    ferets = np.array([r.feret_diameter_max for r in valid_regions], dtype=float) * pixel_size_um

    with np.errstate(divide="ignore", invalid="ignore"):
        circularities = np.where(perims > 0, 4 * np.pi * areas_px / perims ** 2, 0.0)
        aspect_ratios = np.where(minor > 0, major / minor, 1.0)
        roundnesses = np.where(major > 0, 4 * areas_px / (np.pi * major ** 2), 1.0)

    image_area_um = img_original.shape[0] * img_original.shape[1] * pixel_area
    debris_count = int(np.sum(areas_um < lysis_threshold_um2))
    intact_count = n_valid - debris_count

    cells_rgb = np.column_stack([
        np.asarray(ndimage.mean(red, labels=masks, index=labels), dtype=float),
        np.asarray(ndimage.mean(green, labels=masks, index=labels), dtype=float),
        np.asarray(ndimage.mean(blue, labels=masks, index=labels), dtype=float),
    ])
    gram_labels, _ratios = classify_cells_array(cells_rgb, background_rgb)
    gram_pos = int(np.sum(gram_labels == "gram_positive"))
    gram_neg = int(np.sum(gram_labels == "gram_negative"))
    unclear = int(np.sum(gram_labels == "unclear"))

    sv3_mean_area = float(areas_um.mean())
    sv3_std_area = float(areas_um.std())

    return {
        # SV1
        "sv1_total_cells": n_cells, "sv1_valid_cells": n_valid,
        "sv1_detection_rate": n_valid / n_cells * 100 if n_cells > 0 else 0,
        "sv1_blue_mean": sv1_blue_mean, "sv1_blue_std": sv1_blue_std,
        "sv1_blue_median": sv1_blue_median, "sv1_blue_cv_pct": sv1_blue_cv_pct,
        "sv1_blue_min": sv1_blue_min, "sv1_blue_max": sv1_blue_max,
        "sv1_red_mean": sv1_red_mean, "sv1_red_std": sv1_red_std,
        "sv1_red_median": sv1_red_median, "sv1_red_cv_pct": sv1_red_cv_pct,
        "sv1_red_min": sv1_red_min, "sv1_red_max": sv1_red_max,
        "sv1_blue_red_ratio": sv1_blue_red_ratio,
        "sv1_contrast_ratio": sv1_contrast_ratio,
        "sv1_color_separation": sv1_color_separation,
        "sv1_staining_quality": sv1_staining_quality,
        "sv1_dynamic_range": sv1_dynamic_range,
        "sv1_intensity_balance": sv1_intensity_balance,
        "sv1_blue_snr": sv1_blue_snr, "sv1_red_snr": sv1_red_snr,
        "sv1_combined_snr": sv1_combined_snr,
        "sv1_signal_clarity": sv1_signal_clarity,
        "sv1_noise_ratio": sv1_noise_ratio,
        "sv1_blue_bg_mean": sv1_blue_bg_mean, "sv1_blue_bg_std": sv1_blue_bg_std,
        "sv1_red_bg_mean": sv1_red_bg_mean, "sv1_red_bg_std": sv1_red_bg_std,
        "sv1_bg_noise_level": sv1_bg_noise, "sv1_bg_uniformity": sv1_bg_uniformity,
        # SV2
        "sv2_texture_contrast": tex["mean_texture_contrast"],
        "sv2_texture_roughness": tex["mean_texture_roughness"],
        "sv2_texture_std": tex["std_texture_roughness"],
        "sv2_texture_uniformity": tex["texture_uniformity"],
        "sv2_texture_diversity": tex["texture_diversity"],
        "sv2_texture_range": tex["texture_range"],
        "sv2_edge_intensity": edg["mean_edge_intensity"],
        "sv2_edge_sharpness": edg["mean_edge_sharpness"],
        "sv2_edge_std": edg["std_edge_intensity"],
        "sv2_edge_uniformity": edg["edge_uniformity"],
        "sv2_boundary_contrast": edg["mean_boundary_contrast"],
        "sv2_wall_thickness_mean": wth["mean_wall_thickness_estimate"],
        "sv2_wall_thickness_median": wth["median_wall_thickness_estimate"],
        "sv2_wall_thickness_std": wth["std_wall_thickness"],
        "sv2_wall_thickness_cv": wth["cv_wall_thickness"],
        "sv2_wall_thickness_max": wth["max_wall_thickness"],
        "sv2_intensity_uniformity": mig["mean_intensity_uniformity"],
        "sv2_shape_regularity": mig["mean_shape_regularity"],
        "sv2_membrane_integrity_score": mig["membrane_integrity_score"],
        "sv2_pct_intact_cells": mig["pct_intact_cells"],
        "sv2_fragmentation_index": mig["fragmentation_index"],
        "sv2_cv_retention_mean": pep["mean_cv_retention"],
        "sv2_cv_retention_median": pep["median_cv_retention"],
        "sv2_cv_retention_std": pep["std_cv_retention"],
        "sv2_cv_retention_range": pep["cv_retention_range"],
        "sv2_peptidoglycan_score": pep["peptidoglycan_score"],
        "sv2_wall_quality_score": sv2_wall_quality_score,
        "sv2_wall_uniformity": sv2_wall_uniformity,
        "sv2_wall_strength_index": sv2_wall_strength_index,
        "sv2_permeability_estimate": sv2_permeability,
        # SV3
        "sv3_total_cells": n_cells, "sv3_valid_cells": n_valid,
        "sv3_cell_density_per_um2": n_valid / image_area_um,
        "sv3_cell_coverage_pct": float(areas_um.sum()) / image_area_um * 100,
        "sv3_mean_area_um2": sv3_mean_area,
        "sv3_median_area_um2": float(np.median(areas_um)),
        "sv3_std_area_um2": sv3_std_area,
        "sv3_cv_size_pct": sv3_std_area / sv3_mean_area * 100 if sv3_mean_area > 0 else 0,
        "sv3_min_area_um2": float(areas_um.min()), "sv3_max_area_um2": float(areas_um.max()),
        "sv3_size_range_um2": float(areas_um.max() - areas_um.min()),
        "sv3_mean_circularity": float(circularities.mean()),
        "sv3_std_circularity": float(circularities.std()),
        "sv3_mean_roundness": float(roundnesses.mean()),
        "sv3_mean_solidity": float(solidities.mean()),
        "sv3_mean_aspect_ratio": float(aspect_ratios.mean()),
        "sv3_std_aspect_ratio": float(aspect_ratios.std()),
        "sv3_mean_feret_diam_um": float(ferets.mean()),
        "sv3_pct_elongated_cells": float(np.sum(aspect_ratios > 3) / n_valid * 100),
        "sv3_elongation_index": float((aspect_ratios.mean() - 1) * 100),
        "sv3_shape_diversity": calculate_shannon_diversity(circularities),
        "sv3_size_heterogeneity": sv3_std_area / sv3_mean_area * 100 if sv3_mean_area > 0 else 0,
        "sv3_morphology_score": float((circularities.mean() + roundnesses.mean()
                                       + solidities.mean()) / 3),
        "sv3_uniformity_index": (100 / (1 + sv3_std_area / sv3_mean_area * 100)
                                 if sv3_mean_area > 0 else 0),
        "sv3_lysis_pct": debris_count / n_valid * 100 if n_valid > 0 else 0,
        "sv3_debris_count": debris_count, "sv3_intact_count": intact_count,
        "sv3_gram_pos_count": gram_pos, "sv3_gram_neg_count": gram_neg,
        "sv3_unclear_count": unclear,
        "sv3_gram_pos_pct": gram_pos / n_valid * 100,
        "sv3_gram_neg_pct": gram_neg / n_valid * 100,
        "sv3_gram_mixed_pct": unclear / n_valid * 100,
        "bg_r": float(background_rgb[0]), "bg_g": float(background_rgb[1]),
        "bg_b": float(background_rgb[2]),
        # neutral-terminology aliases (see analyze_peptidoglycan docstring)
        "sv2_blue_retention_index": pep["peptidoglycan_score"],
        "sv2_composite_wall_index": sv2_wall_strength_index,
        "sv3_subthreshold_object_pct": debris_count / n_valid * 100,
        # geometry provenance
        "pixel_size_um_effective": pixel_size_um,
        "lysis_threshold_um2": lysis_threshold_um2,
        "texture_seed": texture_seed,
        "texture_cells_used": int(len(valid_regions)) if not texture_sample_size
        else int(min(texture_sample_size, len(valid_regions))),
    }


_EMPTY_KEYS_CACHE = None


def empty_features(pixel_size_um):
    """
    All-zero feature row for an image where nothing passed the filter,
    so batch outputs keep a stable column set. Keys are derived from a
    real call, so they can never drift from compute_all_features.
    """
    global _EMPTY_KEYS_CACHE
    if _EMPTY_KEYS_CACHE is None:
        from skimage import measure
        img = np.full((8, 8, 3), 200, dtype=np.uint8)
        img[2:5, 2:5] = 60
        masks = np.zeros((8, 8), dtype=np.int32)
        masks[2:5, 2:5] = 1
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        regions = measure.regionprops(masks)
        _EMPTY_KEYS_CACHE = list(
            compute_all_features(img, gray, masks, regions,
                                 np.array([200.0, 200.0, 200.0]),
                                 pixel_size_um=0.1).keys()
        )
    row = {k: 0.0 for k in _EMPTY_KEYS_CACHE}
    row["pixel_size_um_effective"] = pixel_size_um
    return row
