"""
One interface over every segmentation backend we want to compare.

Why this file exists
--------------------
Reviewer 1's central objection is that segmentation accuracy was never
demonstrated. Answering it means running Cellpose and several Omnipose
models over the SAME images with the SAME pre/post-processing and
reporting the difference in numbers. That is only defensible if a
single code path produces every mask, which is what `segment()` here
does.

Register a backend with a spec string:

    omnipose:bact_phase_affinity      (current production model)
    omnipose:bact_phase_omni
    omnipose:bact_fluor_omni
    omnipose:cyto2_omni
    cellpose:cyto2                    (the published pipeline)
    cellpose:cyto3

Each backend declares its own canonical preprocessing, because a
comparison that feeds Omnipose a CLAHE-equalised RGB image and
Cellpose a raw greyscale one measures preprocessing, not models.
"""
import sys
import types

import cv2
import numpy as np
from skimage import exposure

# --- Dependency shims, kept from the original segmentation.py ------
# cellpose_omni imports aicsimageio, whose tiff_reader references
# TIFF.RESUNIT, removed in newer tifffile. omnipose.misc imports
# ncolor.unique_nonzero, absent from some ncolor releases. Both shims
# are no-ops once upstream fixes land -- but pin your versions anyway
# (see requirements.txt); these exist so an unpinned environment fails
# loudly rather than subtly.
_tiff_reader_stub = types.ModuleType("aicsimageio.readers.tiff_reader")
_tiff_reader_stub.TiffReader = object
sys.modules.setdefault("aicsimageio.readers.tiff_reader", _tiff_reader_stub)

_MODELS = {}


def _patch_ncolor():
    import ncolor
    if not hasattr(ncolor, "unique_nonzero"):
        def _unique_nonzero(arr):
            u = np.unique(arr)
            return u[u != 0]
        ncolor.unique_nonzero = _unique_nonzero


def parse_spec(spec):
    family, _, name = spec.partition(":")
    if family not in ("omnipose", "cellpose"):
        raise ValueError(f"unknown backend family {family!r} in {spec!r}")
    if not name:
        raise ValueError(f"backend spec must be 'family:model', got {spec!r}")
    return family, name


def preprocess(image_rgb, spec, clahe_clip_limit=0.03):
    """
    Returns (model_input, gray_raw).

    `gray_raw` is the raw (pre-CLAHE) greyscale image and is what every
    downstream SV2 texture/edge feature is computed on, for all
    backends. Only `model_input` differs by family.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    family, _ = parse_spec(spec)

    if family == "omnipose":
        from omnipose.utils import normalize99
        return normalize99(gray.astype(float)), gray

    # Cellpose 2.x path, as published: CLAHE on greyscale, replicated
    # to 3 channels, channels=[0, 0].
    eq = exposure.equalize_adapthist(gray, clip_limit=clahe_clip_limit)
    eq = (eq * 255).astype(np.uint8)
    return cv2.cvtColor(eq, cv2.COLOR_GRAY2RGB), gray


def get_model(spec, gpu=False):
    key = (spec, gpu)
    if key in _MODELS:
        return _MODELS[key]

    family, name = parse_spec(spec)
    if family == "omnipose":
        _patch_ncolor()
        from cellpose_omni import models as omni_models
        model = omni_models.CellposeModel(gpu=gpu, model_type=name)
    else:
        from cellpose import models as cp_models
        model = cp_models.Cellpose(gpu=gpu, model_type=name)

    _MODELS[key] = model
    return model


def segment(image_rgb, spec, gpu=False, omni_params=None,
            cellpose_params=None, clahe_clip_limit=0.03):
    """
    Returns (masks int32 label image, gray_raw, info dict).

    `info["model_type_used"]` records what actually ran, which matters
    because the production code falls back to a second model on load
    failure.
    """
    family, name = parse_spec(spec)
    model_input, gray = preprocess(image_rgb, spec, clahe_clip_limit)

    try:
        model = get_model(spec, gpu=gpu)
        used = spec
    except Exception as exc:  # noqa: BLE001 -- surfaced in info, not swallowed
        raise RuntimeError(f"failed to load backend {spec!r}: {exc}") from exc

    if family == "omnipose":
        params = dict(omni_params or {})
        masks_list, _flows, _styles = model.eval([model_input], **params)
        masks = masks_list[0]
    else:
        params = dict(cellpose_params or {})
        params.setdefault("channels", [0, 0])
        out = model.eval(model_input, **params)
        masks = out[0]

    masks = np.asarray(masks, dtype=np.int32)
    return masks, gray, {"model_type_used": used, "n_labels": int(masks.max())}
