#!/usr/bin/env python3
"""
Segmentation benchmark against manually annotated ground truth.

This is the script that answers Reviewer 1's central objection and the
handling editor's first bullet: it measures how accurately each
segmentation backend recovers manually drawn cells, separately for
every experimental condition, and it converts that accuracy into the
one number the reviewer actually asked for -- the measurement
uncertainty on mean cell area, which must be smaller than the
biological effect being claimed.

Inputs
------
--images    directory of source images (jpg/png/tif)
--gt        directory of ground-truth LABEL images, one per source
            image, same stem (e.g. img001.jpg -> img001.tif). Each
            distinct non-zero integer is one annotated cell. Binary
            masks are accepted and connected-component labelled, but
            touching cells must be separated in the annotation or the
            merge statistics become meaningless.
--metadata  optional CSV with a `filename` column plus any number of
            stratifying columns (species, temperature, timepoint,
            density_class...). Every metric is reported overall and
            per level of every stratifier.
--backends  one or more specs, e.g.
            "omnipose:bact_phase_affinity" "cellpose:cyto2"

Outputs (in --out)
------------------
per_object.csv    every matched/unmatched object, with areas
per_image.csv     counts, F1@0.5, AP, area bias per image per backend
summary.csv       overall + stratified means
effect_size.csv   measurement uncertainty vs the manuscript's effects
README_RESULTS.md human-readable summary you can paste into the
                  response letter

Metric definitions follow the standard instance-segmentation
convention used by Cellpose/Omnipose (Stringer et al. 2021): objects
are matched one-to-one by optimal assignment on the IoU matrix at a
given threshold; AP = TP / (TP + FP + FN).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


# --------------------------------------------------------------------
# core metrics -- pure numpy, unit-tested in test_metrics.py
# --------------------------------------------------------------------
from pipeline.metrics import (  # noqa: E402  single implementation
    relabel_sequential, intersection_matrix, iou_matrix, match_objects,
    average_precision, merge_split_counts, evaluate_pair, DEFAULT_THRESHOLDS,
)


# --------------------------------------------------------------------
# IO
# --------------------------------------------------------------------
def load_label_image(path: Path) -> np.ndarray:
    import tifffile
    from PIL import Image

    if path.suffix.lower() in (".tif", ".tiff"):
        lab = tifffile.imread(str(path))
    elif path.suffix.lower() == ".npy":
        lab = np.load(str(path))
    else:
        lab = np.array(Image.open(path))
    if lab.ndim == 3:
        lab = lab[..., 0]
    lab = lab.astype(np.int64)
    if set(np.unique(lab)) <= {0, 1, 255}:
        from scipy import ndimage
        lab, _ = ndimage.label(lab > 0)
    return lab.astype(np.int32)


def find_gt(gt_dir: Path, stem: str):
    for suffix in (".tif", ".tiff", ".png", ".npy"):
        p = gt_dir / f"{stem}{suffix}"
        if p.exists():
            return p
    return None


def resize_labels(lab: np.ndarray, size_wh) -> np.ndarray:
    """
    Nearest-neighbour resize of a LABEL image.

    cv2.resize accepts CV_32S only in recent OpenCV builds, so the
    array goes through float32 (exact for label ids below 2^24) and
    comes back as int32. Nearest neighbour is mandatory: any
    interpolation would invent label ids that do not exist.
    """
    import cv2
    out = cv2.resize(lab.astype(np.float32), size_wh,
                     interpolation=cv2.INTER_NEAREST)
    return np.rint(out).astype(np.int32)


def load_rgb(path: Path) -> np.ndarray:
    from PIL import Image
    return np.array(Image.open(path).convert("RGB"))


# --------------------------------------------------------------------
# driver
# --------------------------------------------------------------------
def run(args):
    from pipeline import config as cfg
    from pipeline import backends
    from pipeline.segmentation import resize_if_large, effective_pixel_size_um
    from pipeline.provenance import environment

    images_dir, gt_dir, out_dir = Path(args.images), Path(args.gt), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(p for p in images_dir.rglob("*")
                         if p.suffix.lower() in IMAGE_SUFFIXES)
    pairs = []
    for p in image_paths:
        gt_path = find_gt(gt_dir, p.stem)
        if gt_path:
            pairs.append((p, gt_path))
    if not pairs:
        raise SystemExit(f"No image/ground-truth pairs found under {images_dir} + {gt_dir}")
    print(f"{len(pairs)} annotated image(s) found", flush=True)

    meta = None
    if args.metadata:
        meta = pd.read_csv(args.metadata)
        if "filename" not in meta.columns:
            raise SystemExit("--metadata CSV must contain a 'filename' column")
        meta["filename"] = meta["filename"].astype(str)

    image_rows, object_rows = [], []

    for spec in args.backends:
        print(f"\n=== backend: {spec} ===", flush=True)
        for i, (img_path, gt_path) in enumerate(pairs, 1):
            img_rgb = load_rgb(img_path)
            gt_full = load_label_image(gt_path)

            img, scale = resize_if_large(img_rgb, max_dim=args.resize_max_dim)
            pixel_size = effective_pixel_size_um(scale)

            # Ground truth is annotated on the source image; bring it to
            # the same grid with nearest-neighbour so label ids survive.
            if scale != 1.0:
                gt = resize_labels(gt_full, (img.shape[1], img.shape[0]))
            else:
                gt = gt_full

            masks, _gray, info = backends.segment(
                img, spec, gpu=args.gpu,
                omni_params=cfg.OMNI_PARAMS,
                cellpose_params=cfg.CELLPOSE_PARAMS,
                clahe_clip_limit=cfg.CLAHE_CLIP_LIMIT,
            )

            if args.apply_area_filter:
                min_px, max_px = cfg.area_filter_bounds_px(pixel_size)
                areas = np.bincount(masks.ravel())
                drop = np.where((areas < min_px) | (areas > max_px))[0]
                drop = drop[drop != 0]
                if drop.size:
                    masks = np.where(np.isin(masks, drop), 0, masks)

            row, matched = evaluate_pair(
                gt, masks, pixel_area_um2=pixel_size ** 2,
                match_threshold=args.match_threshold, coverage=args.coverage)
            row.update({"backend": spec, "filename": img_path.name,
                        "stem": img_path.stem, "resize_scale": scale,
                        "pixel_size_um": pixel_size,
                        "model_type_used": info["model_type_used"]})
            image_rows.append(row)

            if len(matched):
                matched = matched.assign(backend=spec, filename=img_path.name)
                object_rows.append(matched)

            if i % 5 == 0 or i == len(pairs):
                print(f"  {i}/{len(pairs)}", flush=True)

    per_image = pd.DataFrame(image_rows)
    if meta is not None:
        per_image = per_image.merge(meta, on="filename", how="left")
    per_image.to_csv(out_dir / "per_image.csv", index=False)

    per_object = (pd.concat(object_rows, ignore_index=True)
                  if object_rows else pd.DataFrame())
    per_object.to_csv(out_dir / "per_object.csv", index=False)

    summary = summarise(per_image, meta, args)
    summary.to_csv(out_dir / "summary.csv", index=False)

    effect = effect_size_table(per_image, args)
    effect.to_csv(out_dir / "effect_size.csv", index=False)

    (out_dir / "run_config.json").write_text(json.dumps({
        "args": {k: (str(v) if isinstance(v, Path) else v)
                 for k, v in vars(args).items()},
        "environment": environment(),
        "pipeline_config": cfg.as_dict(),
    }, indent=2, default=str))

    write_report(out_dir, per_image, summary, effect, args)
    print(f"\nWritten to {out_dir}")
    return per_image, summary, effect


def _metric_columns(df, match_threshold):
    th = f"{match_threshold:.2f}"
    cols = [f"f1@{th}", f"precision@{th}", f"recall@{th}", "ap_mean",
            "mean_iou_matched", "n_gt", "n_pred", "count_error",
            "median_area_rel_error", "mean_area_bias_um2",
            "merged_pred_objects", "gt_cells_merged",
            "split_gt_objects", "pred_fragments"]
    return [c for c in cols if c in df.columns]


def summarise(per_image, meta, args):
    cols = _metric_columns(per_image, args.match_threshold)
    out = []

    overall = per_image.groupby("backend")[cols].mean(numeric_only=True).reset_index()
    overall.insert(1, "stratifier", "ALL")
    overall.insert(2, "level", "ALL")
    overall.insert(3, "n_images", per_image.groupby("backend").size().values)
    out.append(overall)

    if meta is not None:
        for col in meta.columns:
            if col == "filename" or col not in per_image.columns:
                continue
            grp = per_image.groupby(["backend", col])
            block = grp[cols].mean(numeric_only=True).reset_index()
            block["n_images"] = grp.size().values
            block = block.rename(columns={col: "level"})
            block.insert(1, "stratifier", col)
            out.append(block)

    return pd.concat(out, ignore_index=True)


def effect_size_table(per_image, args):
    """
    Turns segmentation error into the comparison the reviewer demands:
    is the measurement uncertainty smaller than the biological effect?

    `reference_effects` are the differences claimed in the manuscript.
    Edit them if the numbers change after re-analysis.
    """
    reference_effects = {
        "E. coli mean cell area 0-4 vs 37 C (um2)": 2.503 - 1.987,
        "S. aureus mean cell area 0-4 vs 37 C (um2)": 0.971 - 0.881,
    }
    rows = []
    for backend, g in per_image.groupby("backend"):
        bias = g["mean_area_bias_um2"].dropna()
        if bias.empty:
            continue
        sd = float(bias.std(ddof=1)) if len(bias) > 1 else np.nan
        n = len(bias)
        sem = sd / np.sqrt(n) if n > 1 else np.nan
        for name, effect in reference_effects.items():
            rows.append({
                "backend": backend,
                "effect": name,
                "biological_effect_um2": effect,
                "n_annotated_images": n,
                "mean_area_bias_um2": float(bias.mean()),
                "sd_of_bias_um2": sd,
                "sem_of_bias_um2": sem,
                "bias_as_pct_of_effect": 100 * abs(float(bias.mean())) / abs(effect),
                "sd_as_pct_of_effect": 100 * sd / abs(effect) if np.isfinite(sd) else np.nan,
                "uncertainty_below_effect": bool(np.isfinite(sd) and sd < abs(effect)),
            })
    return pd.DataFrame(rows)


def write_report(out_dir, per_image, summary, effect, args):
    th = f"{args.match_threshold:.2f}"
    lines = [
        "# Segmentation benchmark results",
        "",
        f"- annotated images: {per_image.filename.nunique()}",
        f"- backends: {', '.join(sorted(per_image.backend.unique()))}",
        f"- matching threshold for the headline figures: IoU >= {th}",
        f"- AP averaged over IoU {DEFAULT_THRESHOLDS[0]:.2f}-{DEFAULT_THRESHOLDS[-1]:.2f}",
        "",
        "## Overall",
        "",
    ]
    overall = summary[summary.stratifier == "ALL"]
    keep = [c for c in [f"f1@{th}", f"precision@{th}", f"recall@{th}", "ap_mean",
                        "mean_iou_matched", "count_error", "median_area_rel_error",
                        "merged_pred_objects", "split_gt_objects"]
            if c in overall.columns]
    lines.append(overall[["backend", "n_images"] + keep].round(4).to_markdown(index=False))

    if (summary.stratifier != "ALL").any():
        lines += ["", "## By condition", "",
                  summary[summary.stratifier != "ALL"][
                      ["backend", "stratifier", "level", "n_images"] + keep
                  ].round(4).to_markdown(index=False)]

    if not effect.empty:
        lines += ["", "## Measurement uncertainty vs claimed biological effect", "",
                  effect.round(4).to_markdown(index=False), "",
                  "`uncertainty_below_effect = True` is the condition Reviewer 1 "
                  "asked to be demonstrated. If it is False for any condition, the "
                  "corresponding claim in the manuscript must be softened or dropped."]

    (out_dir / "README_RESULTS.md").write_text("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", default="benchmark_out")
    ap.add_argument("--metadata", default=None,
                    help="CSV with filename + stratifying columns")
    ap.add_argument("--backends", nargs="+",
                    default=["omnipose:bact_phase_affinity", "cellpose:cyto2"])
    ap.add_argument("--match-threshold", type=float, default=0.5, dest="match_threshold")
    ap.add_argument("--coverage", type=float, default=0.2,
                    help="area fraction defining a merge/split participant")
    ap.add_argument("--resize-max-dim", type=int, default=1024, dest="resize_max_dim")
    ap.add_argument("--apply-area-filter", action="store_true", dest="apply_area_filter",
                    help="apply the production min/max area filter before scoring")
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
