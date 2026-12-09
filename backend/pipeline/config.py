"""
Loads classifier + segmentation parameters from classifier_config.json
so the pipeline and the config file can never drift apart.

Changes vs the previous version
-------------------------------
1. Geometry is no longer a module-level constant. `pixel_size_um` in
   the config is the calibration of the ORIGINAL image; the effective
   pixel size after `resize_if_large()` is computed per image and
   passed explicitly into feature extraction. Nothing downstream is
   allowed to read a global PIXEL_SIZE any more.

2. The cell-area filter can be expressed in micrometres (scale
   invariant, preferred) or in pixels (legacy, only correct if every
   image has the same post-resize scale).

3. Vote 5 polarity is an explicit, swept parameter rather than a
   hard-coded sign. See classifier.py for why.
"""
import json
import os

import numpy as np

_CONFIG_PATH = os.environ.get(
    "GRAM_CONFIG_PATH",
    os.path.join(os.path.dirname(__file__), "..", "classifier_config.json"),
)

with open(_CONFIG_PATH) as f:
    _CFG = json.load(f)

CONFIG_PATH = os.path.abspath(_CONFIG_PATH)
CONFIG_VERSION = _CFG.get("version", "unknown")

# --------------------------------------------------------------------
# Segmentation
# --------------------------------------------------------------------
SEG = _CFG["segmentation"]

OMNIPOSE_MODEL_TYPE = SEG.get("model_type", "bact_phase_affinity")
OMNIPOSE_FALLBACK_MODEL_TYPE = SEG.get("fallback_model_type", "bact_phase_omni")

# Calibration of the ORIGINAL (pre-resize) image.
PIXEL_SIZE_UM_SOURCE = float(SEG.get("pixel_size_um", 0.1))

# Downscaling applied before segmentation. Kept enabled by default
# because the deployed classifier thresholds were grid-searched on
# resized images -- disabling it invalidates that calibration.
# Set to null in the config to turn it off (then re-run the grid
# search).
RESIZE_MAX_DIM = SEG.get("resize_max_dim", 1024)

# Area filter. Micrometre bounds are scale invariant and are used when
# present; pixel bounds are the legacy fallback.
MIN_CELL_AREA_UM2 = SEG.get("min_cell_area_um2")
MAX_CELL_AREA_UM2 = SEG.get("max_cell_area_um2")
MIN_CELL_AREA_PX = SEG.get("min_cell_area_px", 20)
MAX_CELL_AREA_PX = SEG.get("max_cell_area_px", 2000)
AREA_FILTER_UNIT = "um2" if (MIN_CELL_AREA_UM2 is not None
                             and MAX_CELL_AREA_UM2 is not None) else "px"

# Cells sampled for the SV2 texture block. 0 = use every valid cell,
# which is both cheaper (label-indexed reductions) and far more precise
# than the legacy subsample of 20.
TEXTURE_SAMPLE_SIZE = SEG.get("texture_sample_size", 0)

# Objects below this true area count as lysis/debris.
LYSIS_AREA_THRESHOLD_UM2 = float(SEG.get("lysis_area_threshold_um2", 0.5))

# Passed straight to cellpose_omni.models.CellposeModel.eval().
OMNI_PARAMS = dict(
    channels=None,
    rescale=None,
    mask_threshold=SEG.get("mask_threshold", -2),
    flow_threshold=SEG.get("flow_threshold", 0),
    transparency=True,
    omni=True,
    cluster=SEG.get("cluster", True),
    resample=SEG.get("resample", True),
    niter=SEG.get("niter", None),
    augment=False,
    tile=False,
    affinity_seg=SEG.get("affinity_seg", True),
    verbose=False,
)

# Cellpose 2.x settings used ONLY by the head-to-head benchmark, so
# that the published pipeline is reproduced exactly rather than run
# with library defaults (Cellpose defaults to diameter=30; the
# published Colab script used 12).
CELLPOSE_PARAMS = dict(
    diameter=SEG.get("cellpose_diameter", 12),
    flow_threshold=SEG.get("cellpose_flow_threshold", 0.5),
    cellprob_threshold=SEG.get("cellpose_cellprob_threshold", 0.0),
    channels=[0, 0],
)

USE_GPU = str(os.environ.get("GRAM_USE_GPU", SEG.get("use_gpu", "false"))).lower() in (
    "1", "true", "yes",
)

# --------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------
CLAHE_CLIP_LIMIT = _CFG["preprocessing"]["clahe_clip_limit"]

# --------------------------------------------------------------------
# Classifier
# --------------------------------------------------------------------
CLF = _CFG["classifier"]
GRAM_POS_REF_RGB = np.array(CLF["reference_prototypes_rgb"]["gram_positive"], dtype=float)
GRAM_NEG_REF_RGB = np.array(CLF["reference_prototypes_rgb"]["gram_negative"], dtype=float)

_P = CLF["parameters"]
COLOR_DISTANCE_UNCLEAR_MARGIN = _P["v1_color_distance_margin"]["value"]
BLUE_RED_RATIO_GRAMPOS_MIN = _P["v2_gp_blue_red_ratio_min"]["value"]
BLUE_RED_RATIO_GRAMNEG_MAX = _P["v2_gn_blue_red_ratio_max"]["value"]
BLUE_DARKNESS_THRESHOLD = _P["v3_blue_darkness_threshold"]["value"]
RED_DARKNESS_THRESHOLD = _P["v4_red_darkness_threshold"]["value"]
CHANNEL_GAP_THRESHOLD = _P["v5_channel_gap_threshold"]["value"]

# "blue_high_is_positive"  -> cell_b > cell_r + gap  votes Gram-positive
#                             (consistent with Vote 2 and with crystal
#                              violet transmitting more blue than red)
# "legacy"                 -> the inverted sign shipped in the original
#                             Colab script and inherited by this app
VOTE5_POLARITY = _P["v5_channel_gap_threshold"].get("polarity", "legacy")

_VALID_POLARITIES = ("blue_high_is_positive", "legacy", "disabled")
if VOTE5_POLARITY not in _VALID_POLARITIES:
    raise ValueError(
        f"v5 polarity must be one of {_VALID_POLARITIES}, got {VOTE5_POLARITY!r}"
    )


def area_filter_bounds_px(pixel_size_um: float):
    """
    Returns (min_px, max_px) for the current image scale.

    With micrometre bounds this adapts automatically to the post-resize
    pixel size, so the same physical objects are kept regardless of the
    source image dimensions. With pixel bounds it returns them as-is
    (legacy behaviour).
    """
    if AREA_FILTER_UNIT == "um2":
        px_area = pixel_size_um ** 2
        return MIN_CELL_AREA_UM2 / px_area, MAX_CELL_AREA_UM2 / px_area
    return float(MIN_CELL_AREA_PX), float(MAX_CELL_AREA_PX)


def as_dict():
    """Flat snapshot of every effective parameter, for provenance."""
    return {
        "config_path": CONFIG_PATH,
        "config_version": CONFIG_VERSION,
        "omnipose_model_type": OMNIPOSE_MODEL_TYPE,
        "omnipose_fallback_model_type": OMNIPOSE_FALLBACK_MODEL_TYPE,
        "pixel_size_um_source": PIXEL_SIZE_UM_SOURCE,
        "resize_max_dim": RESIZE_MAX_DIM,
        "area_filter_unit": AREA_FILTER_UNIT,
        "min_cell_area_um2": MIN_CELL_AREA_UM2,
        "max_cell_area_um2": MAX_CELL_AREA_UM2,
        "min_cell_area_px": MIN_CELL_AREA_PX,
        "max_cell_area_px": MAX_CELL_AREA_PX,
        "lysis_area_threshold_um2": LYSIS_AREA_THRESHOLD_UM2,
        "texture_sample_size": TEXTURE_SAMPLE_SIZE,
        "clahe_clip_limit": CLAHE_CLIP_LIMIT,
        "use_gpu": USE_GPU,
        "v1_color_distance_margin": COLOR_DISTANCE_UNCLEAR_MARGIN,
        "v2_gp_blue_red_ratio_min": BLUE_RED_RATIO_GRAMPOS_MIN,
        "v2_gn_blue_red_ratio_max": BLUE_RED_RATIO_GRAMNEG_MAX,
        "v3_blue_darkness_threshold": BLUE_DARKNESS_THRESHOLD,
        "v4_red_darkness_threshold": RED_DARKNESS_THRESHOLD,
        "v5_channel_gap_threshold": CHANNEL_GAP_THRESHOLD,
        "v5_polarity": VOTE5_POLARITY,
        **{f"omni_{k}": v for k, v in OMNI_PARAMS.items()},
        **{f"cellpose_{k}": v for k, v in CELLPOSE_PARAMS.items()},
    }
