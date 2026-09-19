"""
Five-criterion voting classifier for per-cell Gram-phenotype labelling.

Vote 5 polarity
---------------
The original Colab script contained:

    if cell_b < cell_r - GAP:  votes_pos += 1
    elif cell_r < cell_b - GAP: votes_neg += 1

i.e. "blue darker than red" votes Gram-POSITIVE. That is the opposite
sign to Vote 2 in the same function, which votes Gram-positive when
blue/red ratio is HIGH. Both votes read the same two channels, so one
of them must be wrong.

On physical grounds the expected sign is blue-high -> Gram-positive:
crystal violet transmits blue and red while absorbing green, safranin
transmits mostly red, so a violet cell has a higher B/R ratio than a
pink one -- which is exactly what the image-level sv1_blue_red_ratio
shows in the published data (S. aureus 1.22-1.24 vs E. coli 1.01-1.02).

Rather than silently flipping the sign, polarity is exposed as a
parameter and swept by scripts/optimise_classifier.py against manual
ground truth. Whichever polarity wins on held-out data is the one to
report. `legacy` reproduces the published behaviour exactly, so old
results remain reproducible.

Both a scalar entry point (`classify_gram_cell`, unchanged signature)
and a vectorised one (`classify_cells_array`) are provided. The
vectorised form is ~100x faster on images with >1000 cells and is what
the grid search uses.
"""
import numpy as np

from . import config as cfg


def classify_gram_cell(cell_rgb, background_rgb, params=None):
    """
    Returns (label, blue_red_ratio); label in
    {'gram_positive', 'gram_negative', 'unclear'}.

    `params` optionally overrides the config values (used by the grid
    search); keys match those in `default_params()`.
    """
    labels, ratios = classify_cells_array(
        np.asarray(cell_rgb, dtype=float).reshape(1, 3),
        background_rgb,
        params=params,
    )
    return labels[0], float(ratios[0])


def default_params():
    return {
        "v1_margin": cfg.COLOR_DISTANCE_UNCLEAR_MARGIN,
        "v2_gp_min": cfg.BLUE_RED_RATIO_GRAMPOS_MIN,
        "v2_gn_max": cfg.BLUE_RED_RATIO_GRAMNEG_MAX,
        "v3_blue_dark": cfg.BLUE_DARKNESS_THRESHOLD,
        "v4_red_dark": cfg.RED_DARKNESS_THRESHOLD,
        "v5_gap": cfg.CHANNEL_GAP_THRESHOLD,
        "v5_polarity": cfg.VOTE5_POLARITY,
        "gram_pos_ref_rgb": cfg.GRAM_POS_REF_RGB,
        "gram_neg_ref_rgb": cfg.GRAM_NEG_REF_RGB,
    }


_LABELS = np.array(["gram_negative", "unclear", "gram_positive"])


def classify_cells_array(cells_rgb, background_rgb, params=None):
    """
    Vectorised classification.

    cells_rgb : (N, 3) float array of per-cell mean R, G, B
    returns   : (labels[N] object array, blue_red_ratio[N] float array)
    """
    p = default_params()
    if params:
        p.update(params)

    cells_rgb = np.asarray(cells_rgb, dtype=float).reshape(-1, 3)
    if cells_rgb.size == 0:
        return np.array([], dtype=object), np.array([])

    cell_r = cells_rgb[:, 0]
    cell_b = cells_rgb[:, 2]

    bg_r = float(background_rgb[0])
    bg_b = float(background_rgb[2])

    dist_pos = np.linalg.norm(cells_rgb - np.asarray(p["gram_pos_ref_rgb"], dtype=float), axis=1)
    dist_neg = np.linalg.norm(cells_rgb - np.asarray(p["gram_neg_ref_rgb"], dtype=float), axis=1)

    blue_red_ratio = cell_b / (cell_r + 1.0)

    blue_darkness_pct = (bg_b - cell_b) / bg_b if bg_b > 0 else np.zeros_like(cell_b)
    red_darkness_pct = (bg_r - cell_r) / bg_r if bg_r > 0 else np.zeros_like(cell_r)

    votes_pos = np.zeros(len(cells_rgb), dtype=np.int16)
    votes_neg = np.zeros(len(cells_rgb), dtype=np.int16)

    # Vote 1 -- colour-prototype distance (weight 2)
    m = p["v1_margin"]
    votes_pos += 2 * (dist_pos < dist_neg - m)
    votes_neg += 2 * (dist_neg < dist_pos - m)

    # Vote 2 -- blue/red ratio (weight 1)
    votes_pos += (blue_red_ratio > p["v2_gp_min"])
    votes_neg += (blue_red_ratio < p["v2_gn_max"]) & (blue_red_ratio <= p["v2_gp_min"])

    # Vote 3 -- blue channel darkness (weight 1, positive evidence only)
    votes_pos += (blue_darkness_pct >= p["v3_blue_dark"])

    # Vote 4 -- red channel darkness (weight 1, negative evidence only)
    votes_neg += (red_darkness_pct >= p["v4_red_dark"])

    # Vote 5 -- raw channel gap (weight 1)
    gap = p["v5_gap"]
    pol = p["v5_polarity"]
    if pol == "blue_high_is_positive":
        votes_pos += (cell_b > cell_r + gap)
        votes_neg += (cell_r > cell_b + gap)
    elif pol == "legacy":
        votes_pos += (cell_b < cell_r - gap)
        votes_neg += (cell_r < cell_b - gap)
    # "disabled": vote 5 contributes nothing

    decision = np.sign(votes_pos.astype(int) - votes_neg.astype(int)) + 1
    return _LABELS[decision], blue_red_ratio
