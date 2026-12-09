"""
Captures exactly which software and parameters produced a result.

The handling editor asked for "software versions, dependencies,
parameter files ... allowing an independent user to reproduce the
reported results from raw images". Recording that inside every output
row is cheaper than asking anyone to trust a README.
"""
import hashlib
import json
import platform
import sys
from functools import lru_cache

_PACKAGES = [
    "numpy", "scipy", "skimage", "cv2", "torch",
    "cellpose_omni", "omnipose", "ncolor", "pandas",
]


def _version(mod_name):
    try:
        mod = __import__(mod_name)
    except Exception:
        return None
    for attr in ("__version__", "version", "VERSION"):
        v = getattr(mod, attr, None)
        if isinstance(v, str):
            return v
    return "unknown"


@lru_cache(maxsize=1)
def environment():
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        **{f"version_{name}": _version(name) for name in _PACKAGES},
    }


# Keys that describe WHERE the config lives rather than WHAT it says.
# Hashing them makes the fingerprint differ between a laptop and a
# deployed container for an identical parameter set, which defeats the
# point of having one.
_NON_PARAMETER_KEYS = {"config_path"}


def config_fingerprint(config_dict):
    """Short hash of the effective parameter set, portable across machines."""
    params = {k: v for k, v in config_dict.items() if k not in _NON_PARAMETER_KEYS}
    blob = json.dumps(params, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def run_metadata(config_dict, model_type_used):
    return {
        "model_type_used": model_type_used,
        "config_fingerprint": config_fingerprint(config_dict),
        **environment(),
    }
