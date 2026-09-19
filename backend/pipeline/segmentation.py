"""
Omnipose segmentation (bact_phase_affinity, fallback bact_phase_omni)
+ background estimation.

Replaces the earlier Cellpose 2.0 (cyto2) backend, which missed most
rod-shaped/elongated bacteria on real Gram-stain images -- its
flow-to-centroid approach only reliably handles roughly round cells.
Omnipose's distance-transform / medial-axis approach handles both
round and elongated cells in one model. The 5-vote Gram classifier is
unaffected: it reads only the average colour inside each mask.

Fixed in this version
---------------------
* `resize_if_large` now reports the scale factor it applied, so the
  caller can correct the pixel calibration. Previously the image was
  downscaled to 1024 px but areas were still converted with the
  original 0.1 um/px, which UNDER-estimated every area by scale^2 and
  every length by scale (a 2048 px source image reported a quarter of
  the true cell area).
* The fallback model no longer swallows the failure silently: it is
  logged and reported in the returned info dict.
* The area filter can be applied in micrometres, so the same physical
  objects are kept whatever the source image size.
"""
import logging

import cv2
import numpy as np
from skimage import exposure, measure

from . import config as cfg
from .backends import preprocess as _backend_preprocess  # noqa: F401  (re-export)

log = logging.getLogger(__name__)

_model = None
_model_type_used = None


def get_model():
    """Load the Omnipose model once and reuse it across requests."""
    global _model, _model_type_used
    if _model is None:
        from .backends import get_model as _get
        try:
            _model = _get(f"omnipose:{cfg.OMNIPOSE_MODEL_TYPE}", gpu=cfg.USE_GPU)
            _model_type_used = cfg.OMNIPOSE_MODEL_TYPE
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "Omnipose model %r failed to load (%s); falling back to %r. "
                "Every result from this process will be labelled with the "
                "fallback model.",
                cfg.OMNIPOSE_MODEL_TYPE, exc, cfg.OMNIPOSE_FALLBACK_MODEL_TYPE,
            )
            _model = _get(f"omnipose:{cfg.OMNIPOSE_FALLBACK_MODEL_TYPE}", gpu=cfg.USE_GPU)
            _model_type_used = cfg.OMNIPOSE_FALLBACK_MODEL_TYPE
    return _model


def model_type_used():
    return _model_type_used or cfg.OMNIPOSE_MODEL_TYPE


def preprocess_image(img):
    """
    Returns (img_adaptive_rgb, gray). `gray` is the raw (pre-CLAHE)
    greyscale image -- what Omnipose (via normalize99) and the SV2
    texture/edge extractors consume. `img_adaptive_rgb` is retained
    for interface parity and for the Cellpose comparison path.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img_adaptive = exposure.equalize_adapthist(gray, clip_limit=cfg.CLAHE_CLIP_LIMIT)
    img_adaptive = (img_adaptive * 255).astype(np.uint8)
    return cv2.cvtColor(img_adaptive, cv2.COLOR_GRAY2RGB), gray


def detect_background(img, masks):
    red = img[:, :, 0].astype(float)
    green = img[:, :, 1].astype(float)
    blue = img[:, :, 2].astype(float)
    background_mask = masks == 0
    if np.sum(background_mask) > 100:
        return np.array([
            np.median(red[background_mask]),
            np.median(green[background_mask]),
            np.median(blue[background_mask]),
        ])
    return np.array([
        np.percentile(red, 90),
        np.percentile(green, 90),
        np.percentile(blue, 90),
    ])


def resize_if_large(img, max_dim=None):
    """
    Returns (img, scale). `scale` is the linear factor applied
    (1.0 = untouched). The effective pixel size of the returned image
    is  pixel_size_source / scale  -- callers MUST use that, not the
    source calibration.
    """
    max_dim = cfg.RESIZE_MAX_DIM if max_dim is None else max_dim
    if not max_dim:
        return img, 1.0
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img, 1.0
    scale = max_dim / longest
    resized = cv2.resize(
        img, (int(round(w * scale)), int(round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    # Use the realised scale, not the requested one -- integer rounding
    # of the target size shifts it slightly on odd dimensions.
    realised = max(resized.shape[:2]) / longest
    return resized, realised


def effective_pixel_size_um(scale):
    """Pixel calibration of an image that was downscaled by `scale`."""
    return cfg.PIXEL_SIZE_UM_SOURCE / scale


def filter_regions(masks, pixel_size_um):
    """regionprops passing the configured area filter at this scale."""
    min_px, max_px = cfg.area_filter_bounds_px(pixel_size_um)
    regions = measure.regionprops(masks)
    return [r for r in regions if min_px <= r.area <= max_px]


def segment_image(gray, pixel_size_um=None):
    """
    Runs Omnipose on a raw greyscale image (normalised with Omnipose's
    own normalize99). Returns (masks, valid_regions).

    `pixel_size_um` is the EFFECTIVE pixel size of `gray` and is only
    used for the area filter; pass the value from
    `effective_pixel_size_um(scale)`.
    """
    from omnipose.utils import normalize99

    if pixel_size_um is None:
        pixel_size_um = cfg.PIXEL_SIZE_UM_SOURCE

    model = get_model()
    img_gray_norm = normalize99(gray.astype(float))
    masks_list, _flows, _styles = model.eval([img_gray_norm], **cfg.OMNI_PARAMS)
    masks = np.asarray(masks_list[0], dtype=np.int32)

    return masks, filter_regions(masks, pixel_size_um)
