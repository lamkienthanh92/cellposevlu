"""
Instance-segmentation metrics: IoU matching, AP/F1, merge/split counts,
area bias. Pure numpy, no model needed.

Moved here from scripts/evaluate_segmentation.py so the running service
can score hand-drawn masks against its own output (see annotate.py).
The script now imports from this module, so there is one implementation.

Conventions follow Cellpose/Omnipose benchmarking (Stringer et al.
2021): objects are matched one-to-one by optimal assignment on the IoU
matrix; AP = TP / (TP + FP + FN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

DEFAULT_THRESHOLDS = np.round(np.arange(0.50, 1.00, 0.05), 2)


def relabel_sequential(lab: np.ndarray):
    """Map arbitrary label ids to 0..n, keeping 0 as background."""
    lab = np.asarray(lab)
    uniq, inv = np.unique(lab, return_inverse=True)
    out = inv.reshape(lab.shape).astype(np.int32)
    if uniq[0] != 0:
        # no background present: shift so that 0 stays free
        out += 1
        return out, len(uniq)
    return out, len(uniq) - 1


def intersection_matrix(gt: np.ndarray, pred: np.ndarray):
    """
    (n_gt+1, n_pred+1) pixel-overlap counts, row/col 0 = background.
    Uses a single bincount over the joint label index: O(n_pixels).
    """
    gt, n_gt = relabel_sequential(gt)
    pred, n_pred = relabel_sequential(pred)
    joint = gt.ravel().astype(np.int64) * (n_pred + 1) + pred.ravel().astype(np.int64)
    counts = np.bincount(joint, minlength=(n_gt + 1) * (n_pred + 1))
    return counts.reshape(n_gt + 1, n_pred + 1), n_gt, n_pred


def iou_matrix(gt: np.ndarray, pred: np.ndarray):
    """(n_gt, n_pred) IoU, background excluded."""
    inter, n_gt, n_pred = intersection_matrix(gt, pred)
    area_gt = inter.sum(axis=1, keepdims=True)
    area_pred = inter.sum(axis=0, keepdims=True)
    union = area_gt + area_pred - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou[1:, 1:], inter[1:, 1:], area_gt[1:, 0], area_pred[0, 1:]


def match_objects(iou: np.ndarray, threshold: float):
    """
    Optimal one-to-one matching at `threshold`.
    Returns (gt_idx, pred_idx) of true positives.
    """
    if iou.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    n_min = max(min(iou.shape), 1)
    # Prefer any valid match; break ties towards higher IoU.
    cost = -((iou >= threshold).astype(float) + iou / (2 * n_min))
    gt_i, pred_i = linear_sum_assignment(cost)
    keep = iou[gt_i, pred_i] >= threshold
    return gt_i[keep], pred_i[keep]


def average_precision(iou: np.ndarray, thresholds=DEFAULT_THRESHOLDS):
    """AP, precision, recall, F1 at each threshold."""
    n_gt, n_pred = iou.shape
    rows = []
    for th in thresholds:
        gt_i, _ = match_objects(iou, th)
        tp = len(gt_i)
        fp, fn = n_pred - tp, n_gt - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        ap = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        rows.append({"iou_threshold": float(th), "tp": tp, "fp": fp, "fn": fn,
                     "precision": precision, "recall": recall, "f1": f1, "ap": ap})
    return rows


def merge_split_counts(inter, area_gt, area_pred, coverage=0.2):
    """
    Under- and over-segmentation, the two failure modes Reviewer 1
    named explicitly (clumped S. aureus merged into one object;
    elongated E. coli broken into pieces).

    merged  : predicted objects that absorb >= 2 ground-truth cells,
              each contributing >= `coverage` of its own area
    split   : ground-truth cells covered by >= 2 predicted objects,
              each contributing >= `coverage` of the GT cell's area
    """
    if inter.size == 0:
        return {"merged_pred_objects": 0, "gt_cells_merged": 0,
                "split_gt_objects": 0, "pred_fragments": 0}

    with np.errstate(divide="ignore", invalid="ignore"):
        frac_of_gt = np.where(area_gt[:, None] > 0, inter / area_gt[:, None], 0.0)
        frac_of_pred = np.where(area_pred[None, :] > 0, inter / area_pred[None, :], 0.0)

    gt_per_pred = (frac_of_gt >= coverage).sum(axis=0)     # GT cells inside each pred
    pred_per_gt = (frac_of_pred >= coverage).sum(axis=1)   # pred pieces on each GT

    merged_mask = gt_per_pred >= 2
    split_mask = pred_per_gt >= 2
    return {
        "merged_pred_objects": int(merged_mask.sum()),
        "gt_cells_merged": int(gt_per_pred[merged_mask].sum()),
        "split_gt_objects": int(split_mask.sum()),
        "pred_fragments": int(pred_per_gt[split_mask].sum()),
    }


def evaluate_pair(gt: np.ndarray, pred: np.ndarray, pixel_area_um2: float,
                  thresholds=DEFAULT_THRESHOLDS, match_threshold=0.5,
                  coverage=0.2):
    """All metrics for one ground-truth / prediction pair."""
    iou, inter, area_gt, area_pred = iou_matrix(gt, pred)
    per_th = average_precision(iou, thresholds)
    gt_i, pred_i = match_objects(iou, match_threshold)

    matched = pd.DataFrame({
        "gt_index": gt_i,
        "pred_index": pred_i,
        "iou": iou[gt_i, pred_i] if len(gt_i) else np.array([]),
        "gt_area_um2": area_gt[gt_i] * pixel_area_um2 if len(gt_i) else np.array([]),
        "pred_area_um2": area_pred[pred_i] * pixel_area_um2 if len(pred_i) else np.array([]),
    })
    if len(matched):
        matched["area_error_um2"] = matched.pred_area_um2 - matched.gt_area_um2
        matched["area_rel_error"] = matched.area_error_um2 / matched.gt_area_um2

    image_row = {
        "n_gt": int(iou.shape[0]),
        "n_pred": int(iou.shape[1]),
        "count_error": int(iou.shape[1] - iou.shape[0]),
        "mean_iou_matched": float(matched.iou.mean()) if len(matched) else np.nan,
        "mean_area_gt_um2": float(area_gt.mean() * pixel_area_um2) if area_gt.size else np.nan,
        "mean_area_pred_um2": float(area_pred.mean() * pixel_area_um2) if area_pred.size else np.nan,
        "median_area_rel_error": float(matched.area_rel_error.median()) if len(matched) else np.nan,
        "ap_mean": float(np.mean([r["ap"] for r in per_th])),
        **merge_split_counts(inter, area_gt, area_pred, coverage),
    }
    for r in per_th:
        th = f"{r['iou_threshold']:.2f}"
        image_row[f"f1@{th}"] = r["f1"]
        image_row[f"ap@{th}"] = r["ap"]
        image_row[f"precision@{th}"] = r["precision"]
        image_row[f"recall@{th}"] = r["recall"]

    # Bias in the image-level mean area -- the quantity the manuscript
    # reports and the reviewer wants error bars on.
    if area_gt.size and area_pred.size:
        image_row["mean_area_bias_um2"] = (
            image_row["mean_area_pred_um2"] - image_row["mean_area_gt_um2"])
    else:
        image_row["mean_area_bias_um2"] = np.nan

    return image_row, matched
