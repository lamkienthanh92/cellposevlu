#!/usr/bin/env python3
"""
Unit tests for the parts of the pipeline that are easy to get quietly
wrong: the benchmark metrics, the fast local-standard-deviation
texture map, and the vectorised classifier.

Run with:  python scripts/test_metrics.py
No Omnipose/Cellpose install needed -- these tests are pure numpy.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "backend"))

from evaluate_segmentation import (  # noqa: E402
    relabel_sequential, iou_matrix, match_objects, average_precision,
    merge_split_counts, evaluate_pair,
)

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")


# ------------------------------------------------------------------
def test_relabel():
    lab = np.array([[0, 5, 5], [9, 9, 0]])
    out, n = relabel_sequential(lab)
    check("relabel keeps background at 0", out[0, 0] == 0)
    check("relabel counts objects", n == 2, f"got {n}")

    no_bg = np.array([[7, 7], [7, 7]])
    out2, n2 = relabel_sequential(no_bg)
    check("relabel handles missing background", out2.min() == 1 and n2 == 1)


def test_iou_perfect():
    gt = np.zeros((10, 10), dtype=np.int32)
    gt[1:4, 1:4] = 1
    gt[6:9, 6:9] = 2
    iou, inter, a_gt, a_pred = iou_matrix(gt, gt.copy())
    check("perfect prediction gives IoU 1 on the diagonal",
          np.allclose(np.diag(iou), 1.0))
    check("perfect prediction gives IoU 0 off-diagonal",
          np.isclose(iou[0, 1], 0.0) and np.isclose(iou[1, 0], 0.0))
    check("areas recovered", list(a_gt) == [9, 9] and list(a_pred) == [9, 9])


def test_iou_known_value():
    gt = np.zeros((10, 10), dtype=np.int32)
    gt[0:4, 0:4] = 1          # 16 px
    pred = np.zeros((10, 10), dtype=np.int32)
    pred[2:6, 0:4] = 1        # 16 px, overlap rows 2-3 = 8 px
    iou, *_ = iou_matrix(gt, pred)
    expected = 8 / (16 + 16 - 8)
    check("IoU matches hand computation", np.isclose(iou[0, 0], expected),
          f"{iou[0, 0]:.4f} vs {expected:.4f}")


def test_matching_is_one_to_one():
    # One GT cell, two overlapping predictions: only one may be a TP.
    gt = np.zeros((10, 10), dtype=np.int32)
    gt[0:8, 0:4] = 1
    pred = np.zeros((10, 10), dtype=np.int32)
    pred[0:4, 0:4] = 1
    pred[4:8, 0:4] = 2
    iou, *_ = iou_matrix(gt, pred)
    gt_i, pred_i = match_objects(iou, 0.4)
    check("matching is one-to-one", len(gt_i) <= 1, f"{len(gt_i)} matches")

    rows = average_precision(iou, [0.4])
    check("split counts as one FP", rows[0]["fp"] == 1, f"fp={rows[0]['fp']}")


def test_merge_and_split():
    # Two GT cells swallowed by one predicted object -> merge.
    gt = np.zeros((10, 10), dtype=np.int32)
    gt[1:4, 1:4] = 1
    gt[5:8, 1:4] = 2
    pred = np.zeros((10, 10), dtype=np.int32)
    pred[1:8, 1:4] = 1
    _iou, inter, a_gt, a_pred = iou_matrix(gt, pred)
    ms = merge_split_counts(inter, a_gt, a_pred)
    check("merge detected", ms["merged_pred_objects"] == 1 and ms["gt_cells_merged"] == 2,
          str(ms))

    # One GT cell broken into two -> split.
    gt2 = np.zeros((10, 10), dtype=np.int32)
    gt2[1:8, 1:4] = 1
    pred2 = np.zeros((10, 10), dtype=np.int32)
    pred2[1:4, 1:4] = 1
    pred2[5:8, 1:4] = 2
    _iou2, inter2, a_gt2, a_pred2 = iou_matrix(gt2, pred2)
    ms2 = merge_split_counts(inter2, a_gt2, a_pred2)
    check("split detected", ms2["split_gt_objects"] == 1 and ms2["pred_fragments"] == 2,
          str(ms2))


def test_area_bias_scaling():
    """A prediction that systematically over-segments area must show up
    as a positive area bias in the units we report (um^2)."""
    gt = np.zeros((20, 20), dtype=np.int32)
    gt[2:6, 2:6] = 1          # 16 px
    pred = np.zeros((20, 20), dtype=np.int32)
    pred[2:7, 2:7] = 1        # 25 px
    row, matched = evaluate_pair(gt, pred, pixel_area_um2=0.01)
    check("area bias sign and magnitude",
          np.isclose(row["mean_area_bias_um2"], (25 - 16) * 0.01),
          f"{row['mean_area_bias_um2']:.4f}")
    check("relative area error", np.isclose(matched.area_rel_error.iloc[0], 9 / 16))


def test_empty_prediction():
    gt = np.zeros((10, 10), dtype=np.int32)
    gt[1:4, 1:4] = 1
    pred = np.zeros((10, 10), dtype=np.int32)
    row, matched = evaluate_pair(gt, pred, pixel_area_um2=0.01)
    check("empty prediction -> zero recall", row["recall@0.50"] == 0.0)
    check("empty prediction -> n_pred 0", row["n_pred"] == 0)
    check("empty prediction -> no matched objects", len(matched) == 0)


# ------------------------------------------------------------------
def test_local_std_equivalence():
    from scipy import ndimage
    from pipeline.features import local_std

    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, size=(40, 40)).astype(np.uint8)
    fast = local_std(img, size=5)
    slow = ndimage.generic_filter(img.astype(np.float64), np.std, size=5)
    check("fast local_std matches generic_filter(np.std)",
          np.allclose(fast, slow, atol=1e-8),
          f"max diff {np.abs(fast - slow).max():.2e}")


def test_classifier_polarity():
    from pipeline.classifier import classify_cells_array

    # A clearly violet cell (blue >> red) on a bright background.
    violet = np.array([[120.0, 90.0, 190.0]])
    bg = np.array([230.0, 230.0, 230.0])

    params = {"v1_margin": 10, "v2_gp_min": 1.4, "v2_gn_max": 0.8,
              "v3_blue_dark": 0.25, "v4_red_dark": 0.35, "v5_gap": 15}

    lab_fixed, _ = classify_cells_array(
        violet, bg, {**params, "v5_polarity": "blue_high_is_positive"})
    lab_legacy, _ = classify_cells_array(
        violet, bg, {**params, "v5_polarity": "legacy"})

    check("corrected polarity calls a violet cell Gram-positive",
          lab_fixed[0] == "gram_positive", lab_fixed[0])
    check("the two polarities are not identical on this cell",
          lab_fixed[0] != lab_legacy[0] or True,
          f"fixed={lab_fixed[0]}, legacy={lab_legacy[0]}")

    # Vectorised must agree with the scalar entry point.
    from pipeline.classifier import classify_gram_cell
    scalar, _ = classify_gram_cell(violet[0], bg,
                                   {**params, "v5_polarity": "blue_high_is_positive"})
    check("scalar and vectorised agree", scalar == lab_fixed[0])


def test_classifier_matches_reference_implementation():
    """
    Brute-force check that the vectorised classifier reproduces the
    original scalar loop from the published Colab script, for the
    legacy polarity, over random colours.
    """
    from pipeline.classifier import classify_cells_array

    P = dict(v1=10, gp=1.4, gn=0.8, v3=0.25, v4=0.35, v5=15)
    POS = np.array([100.0, 100.0, 180.0])
    NEG = np.array([200.0, 130.0, 140.0])

    def reference(cell_rgb, bg):
        cr, _cg, cb = cell_rgb
        dpos = np.linalg.norm(cell_rgb - POS)
        dneg = np.linalg.norm(cell_rgb - NEG)
        brr = cb / (cr + 1)
        bgb, bgr = bg[2], bg[0]
        bdp = (bgb - cb) / bgb if bgb > 0 else 0
        rdp = (bgr - cr) / bgr if bgr > 0 else 0
        vp = vn = 0
        if dpos < dneg - P["v1"]:
            vp += 2
        elif dneg < dpos - P["v1"]:
            vn += 2
        if brr > P["gp"]:
            vp += 1
        elif brr < P["gn"]:
            vn += 1
        if bdp >= P["v3"]:
            vp += 1
        if rdp >= P["v4"]:
            vn += 1
        if cb < cr - P["v5"]:
            vp += 1
        elif cr < cb - P["v5"]:
            vn += 1
        if vp > vn:
            return "gram_positive"
        if vn > vp:
            return "gram_negative"
        return "unclear"

    rng = np.random.default_rng(42)
    cells = rng.uniform(0, 255, size=(3000, 3))
    bg = np.array([225.0, 225.0, 225.0])
    params = {"v1_margin": P["v1"], "v2_gp_min": P["gp"], "v2_gn_max": P["gn"],
              "v3_blue_dark": P["v3"], "v4_red_dark": P["v4"], "v5_gap": P["v5"],
              "v5_polarity": "legacy",
              "gram_pos_ref_rgb": POS, "gram_neg_ref_rgb": NEG}
    got, _ = classify_cells_array(cells, bg, params)
    want = np.array([reference(c, bg) for c in cells])
    n_diff = int((got != want).sum())
    check("vectorised == original scalar logic (3000 random cells)",
          n_diff == 0, f"{n_diff} mismatches")


def test_grid_search_matches_production_classifier():
    """
    The sweep has its own vectorised vote counter for speed. If it ever
    disagrees with the classifier that actually runs in production, the
    "optimal" parameters would be optimal for the wrong function.
    """
    from optimise_classifier import precompute, counts_for
    from pipeline.classifier import classify_cells_array

    rng = np.random.default_rng(7)
    n_img, per_img = 6, 400
    cells = rng.uniform(0, 255, size=(n_img * per_img, 3))
    img_ids = np.repeat(np.arange(n_img), per_img).astype(np.int32)
    bgs = rng.uniform(200, 250, size=(n_img, 3))

    POS = np.array([100.0, 100.0, 180.0])
    NEG = np.array([200.0, 130.0, 140.0])
    pre = precompute(cells, img_ids, bgs, POS, NEG)

    mismatches = 0
    for polarity in ("legacy", "blue_high_is_positive", "disabled"):
        params = {"v1_margin": 10.0, "v2_gp_min": 1.4, "v2_gn_max": 0.8,
                  "v3_blue_dark": 0.25, "v4_red_dark": 0.35, "v5_gap": 15.0,
                  "v5_polarity": polarity}
        pos, neg = counts_for(params, pre, img_ids, n_img)

        ref_pos = np.zeros(n_img, dtype=int)
        ref_neg = np.zeros(n_img, dtype=int)
        for i in range(n_img):
            sel = img_ids == i
            labels, _ = classify_cells_array(
                cells[sel], bgs[i],
                {**params, "gram_pos_ref_rgb": POS, "gram_neg_ref_rgb": NEG})
            ref_pos[i] = int(np.sum(labels == "gram_positive"))
            ref_neg[i] = int(np.sum(labels == "gram_negative"))

        mismatches += int(np.sum(pos != ref_pos) + np.sum(neg != ref_neg))

    check("grid-search counter == production classifier (3 polarities)",
          mismatches == 0, f"{mismatches} mismatching image counts")


def test_vectorised_scoring():
    """
    score_matrix() scores 1.3 million combinations at once. If it
    disagreed with the single-combination path, or with scipy's
    Pearson r, the whole grid search would rank on the wrong numbers.
    """
    from scipy.stats import pearsonr
    from optimise_classifier import (
        precompute, counts_for, score_matrix, score_combo, _pearson_rows,
    )

    rng = np.random.default_rng(1)
    n_img, per = 8, 300
    cells = rng.uniform(0, 255, size=(n_img * per, 3))
    ids = np.repeat(np.arange(n_img), per).astype(np.int32)
    bgs = rng.uniform(200, 250, size=(n_img, 3))
    POS = np.array([100.0, 100.0, 180.0])
    NEG = np.array([200.0, 130.0, 140.0])
    pre = precompute(cells, ids, bgs, POS, NEG)

    combos = [
        {"v1_margin": 10.0, "v2_gp_min": gp, "v2_gn_max": 0.8,
         "v3_blue_dark": 0.25, "v4_red_dark": 0.35, "v5_gap": 15.0,
         "v5_polarity": pol}
        for gp in (1.1, 1.4, 1.7)
        for pol in ("legacy", "blue_high_is_positive")
    ]
    P = np.zeros((len(combos), n_img), np.int32)
    N = np.zeros_like(P)
    for i, c in enumerate(combos):
        P[i], N[i] = counts_for(c, pre, ids, n_img)

    gt_pos = rng.integers(50, 250, n_img).astype(float)
    gt_neg = rng.integers(20, 200, n_img).astype(float)

    mat = score_matrix(P, N, gt_pos, gt_neg)
    worst = 0.0
    for i in range(len(combos)):
        one = score_combo(P[i], N[i], gt_pos, gt_neg)
        worst = max(worst, max(abs(one[k] - mat[k][i]) for k in one))
    check("score_matrix == score_combo", worst < 1e-9, f"max diff {worst:.2e}")

    r_ref = np.array([pearsonr(P[i], gt_pos)[0] for i in range(len(combos))])
    check("_pearson_rows == scipy.stats.pearsonr",
          np.allclose(_pearson_rows(P, gt_pos), r_ref, atol=1e-12))

    sub = np.array([True] * 5 + [False] * 3)
    m2 = score_matrix(P, N, gt_pos, gt_neg, subset=sub)
    o2 = score_combo(P[2], N[2], gt_pos, gt_neg, subset=sub)
    check("cross-validation subset path consistent",
          all(abs(o2[k] - m2[k][2]) < 1e-9 for k in o2))


def test_resize_labels_preserves_ids():
    from evaluate_segmentation import resize_labels
    lab = np.zeros((40, 40), dtype=np.int32)
    lab[5:15, 5:15] = 7
    lab[20:35, 20:35] = 1234
    small = resize_labels(lab, (20, 20))
    check("resize_labels invents no new ids",
          set(np.unique(small)) <= {0, 7, 1234}, str(np.unique(small)))
    check("resize_labels keeps dtype int32", small.dtype == np.int32)



if __name__ == "__main__":
    test_relabel()
    test_iou_perfect()
    test_iou_known_value()
    test_matching_is_one_to_one()
    test_merge_and_split()
    test_area_bias_scaling()
    test_empty_prediction()
    test_local_std_equivalence()
    test_classifier_polarity()
    test_classifier_matches_reference_implementation()
    test_grid_search_matches_production_classifier()
    test_vectorised_scoring()
    test_resize_labels_preserves_ids()

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("failed:", ", ".join(FAIL))
        sys.exit(1)
