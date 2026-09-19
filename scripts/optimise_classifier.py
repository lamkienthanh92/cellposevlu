#!/usr/bin/env python3
"""
Grid search for the five-criterion classifier, with two things the
original search did not have:

1. VOTE 5 POLARITY IS SWEPT. The published rule votes Gram-positive
   when blue is DARKER than red, which contradicts Vote 2 in the same
   classifier. Rather than assert which sign is right, both are
   evaluated and the data decides.

2. GROUPED CROSS-VALIDATION. The published agreement figures
   (r = 0.953 etc.) are the maximum of a 433,026-combination search
   evaluated on the same 27 images. That is an upper bound, not an
   out-of-sample estimate, and a reviewer is entitled to say so. Here
   the best combination is selected on training folds and scored on a
   held-out fold, grouped so that images from the same medium /
   timepoint / slide never straddle the split.

Two stages, because segmentation is slow and parameter sweeping is not.

  # stage 1 -- segment once, cache per-cell colours
  python scripts/optimise_classifier.py extract \
      --images gt_images/ --out cache/ \
      --backend omnipose:bact_phase_affinity

  # stage 2 -- sweep parameters over the cache
  python scripts/optimise_classifier.py sweep \
      --cache cache/ --ground-truth gt_counts.csv --out grid_out/ \
      --cv-group medium

`gt_counts.csv` needs: filename, gt_gram_pos, gt_gram_neg, plus any
grouping columns.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

# Ranges reproduce the published search; extend as needed.
DEFAULT_GRID = {
    "v1_margin": np.arange(10, 55, 5),
    "v2_gp_min": np.round(np.arange(1.0, 2.05, 0.1), 2),
    "v2_gn_max": np.round(np.arange(0.1, 1.0, 0.1), 2),
    "v3_blue_dark": np.round(np.arange(0.05, 0.50, 0.05), 2),
    "v4_red_dark": np.round(np.arange(0.05, 0.50, 0.05), 2),
    "v5_gap": np.arange(5, 35, 5),
    "v5_polarity": np.array(["legacy", "blue_high_is_positive", "disabled"]),
}


# ------------------------------------------------------------------
# stage 1: cache per-cell colours
# ------------------------------------------------------------------
def extract(args):
    from PIL import Image
    from scipy import ndimage

    from pipeline import config as cfg
    from pipeline import backends
    from pipeline.segmentation import (
        resize_if_large, effective_pixel_size_um, detect_background, filter_regions,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in Path(args.images).rglob("*")
                   if p.suffix.lower() in IMAGE_SUFFIXES)
    print(f"{len(paths)} image(s)")

    index = []
    for i, path in enumerate(paths, 1):
        img_rgb = np.array(Image.open(path).convert("RGB"))
        img, scale = resize_if_large(img_rgb, max_dim=args.resize_max_dim)
        pixel_size = effective_pixel_size_um(scale)

        masks, _gray, info = backends.segment(
            img, args.backend, gpu=args.gpu,
            omni_params=cfg.OMNI_PARAMS, clahe_clip_limit=cfg.CLAHE_CLIP_LIMIT)

        regions = filter_regions(masks, pixel_size)
        if not regions:
            print(f"  {path.name}: no cells after filter, skipped")
            continue

        labels = np.array([r.label for r in regions], dtype=np.int32)
        bg = detect_background(img, masks)
        cells_rgb = np.column_stack([
            np.asarray(ndimage.mean(img[:, :, c].astype(float),
                                    labels=masks, index=labels), dtype=float)
            for c in range(3)
        ])

        np.savez_compressed(
            out_dir / f"{path.stem}.npz",
            cells_rgb=cells_rgb, background_rgb=bg,
            areas_px=np.array([r.area for r in regions], dtype=np.int32),
            pixel_size_um=pixel_size,
        )
        index.append({"filename": path.name, "stem": path.stem,
                      "n_cells": len(regions), "backend": args.backend,
                      "model_type_used": info["model_type_used"],
                      "resize_scale": scale, "pixel_size_um": pixel_size})
        if i % 5 == 0 or i == len(paths):
            print(f"  {i}/{len(paths)}", flush=True)

    pd.DataFrame(index).to_csv(out_dir / "index.csv", index=False)
    print(f"cached -> {out_dir}")


# ------------------------------------------------------------------
# stage 2: sweep
# ------------------------------------------------------------------
def load_cache(cache_dir: Path):
    """
    Concatenates every cached image into flat arrays plus an image
    index, so one parameter combination is a handful of vectorised
    comparisons over all cells at once.
    """
    idx = pd.read_csv(cache_dir / "index.csv")
    chunks, img_ids, stems = [], [], []
    bgs = []
    for i, row in idx.iterrows():
        d = np.load(cache_dir / f"{row['stem']}.npz")
        cells = d["cells_rgb"]
        chunks.append(cells)
        bgs.append(d["background_rgb"])
        img_ids.append(np.full(len(cells), i, dtype=np.int32))
        stems.append(row["stem"])
    return (np.vstack(chunks), np.concatenate(img_ids),
            np.array(bgs, dtype=float), idx, stems)


def precompute(cells_rgb, img_ids, bgs, pos_ref, neg_ref):
    """
    Per-cell quantities that do not depend on the swept parameters.
    Computed once; every combination then only thresholds them.
    """
    cell_r, cell_b = cells_rgb[:, 0], cells_rgb[:, 2]
    bg_r = bgs[img_ids, 0]
    bg_b = bgs[img_ids, 2]
    return {
        "dist_pos": np.linalg.norm(cells_rgb - pos_ref, axis=1),
        "dist_neg": np.linalg.norm(cells_rgb - neg_ref, axis=1),
        "brr": cell_b / (cell_r + 1.0),
        "blue_dark": np.where(bg_b > 0, (bg_b - cell_b) / np.where(bg_b > 0, bg_b, 1), 0.0),
        "red_dark": np.where(bg_r > 0, (bg_r - cell_r) / np.where(bg_r > 0, bg_r, 1), 0.0),
        "gap": cell_b - cell_r,
    }


def counts_for(params, pre, img_ids, n_images):
    """Per-image predicted (gram_pos, gram_neg) counts for one combo."""
    d_pos, d_neg = pre["dist_pos"], pre["dist_neg"]
    m = params["v1_margin"]

    votes_pos = 2 * (d_pos < d_neg - m).astype(np.int16)
    votes_neg = 2 * (d_neg < d_pos - m).astype(np.int16)

    brr = pre["brr"]
    gp, gn = params["v2_gp_min"], params["v2_gn_max"]
    is_gp = brr > gp
    votes_pos += is_gp
    votes_neg += (~is_gp) & (brr < gn)

    votes_pos += pre["blue_dark"] >= params["v3_blue_dark"]
    votes_neg += pre["red_dark"] >= params["v4_red_dark"]

    gap, pol = pre["gap"], params["v5_polarity"]
    if pol == "blue_high_is_positive":
        votes_pos += gap > params["v5_gap"]
        votes_neg += -gap > params["v5_gap"]
    elif pol == "legacy":
        votes_pos += -gap > params["v5_gap"]
        votes_neg += gap > params["v5_gap"]

    diff = votes_pos.astype(np.int32) - votes_neg.astype(np.int32)
    pos = np.bincount(img_ids[diff > 0], minlength=n_images)
    neg = np.bincount(img_ids[diff < 0], minlength=n_images)
    return pos, neg


def _pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def score_combo(pred_pos, pred_neg, gt_pos, gt_neg, subset=None):
    """Metrics for ONE combination (1-D count vectors)."""
    out = score_matrix(np.atleast_2d(pred_pos), np.atleast_2d(pred_neg),
                       gt_pos, gt_neg, subset)
    return {k: float(v[0]) for k, v in out.items()}


def _pearson_rows(pred, gt):
    """
    Pearson r between every row of `pred` (C x N) and the vector `gt`.

    Done in closed form rather than looping: at 1.3 million candidate
    combinations, a Python-level call per row turns a 20-second job
    into an hour-long one.
    """
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if pred.shape[1] < 2:
        return np.zeros(pred.shape[0])
    pc = pred - pred.mean(axis=1, keepdims=True)
    gc = gt - gt.mean()
    num = pc @ gc
    den = np.sqrt((pc ** 2).sum(axis=1)) * np.sqrt((gc ** 2).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(den > 0, num / den, 0.0)
    return np.nan_to_num(r)


def score_matrix(pred_pos, pred_neg, gt_pos, gt_neg, subset=None):
    """Metrics for EVERY combination at once. pred_* are (C, N)."""
    if subset is not None:
        pred_pos, pred_neg = pred_pos[:, subset], pred_neg[:, subset]
        gt_pos, gt_neg = gt_pos[subset], gt_neg[subset]

    r_pos = _pearson_rows(pred_pos, gt_pos)
    r_neg = _pearson_rows(pred_neg, gt_neg)
    mae_pos = np.abs(pred_pos - gt_pos).mean(axis=1)
    mae_neg = np.abs(pred_neg - gt_neg).mean(axis=1)
    return {
        "r_gpos": r_pos, "r_gneg": r_neg, "r_mean": (r_pos + r_neg) / 2,
        "mae_gpos": mae_pos, "mae_gneg": mae_neg,
        "mae_total": (mae_pos + mae_neg) / 2,
        "bias_gpos": (pred_pos - gt_pos).mean(axis=1),
        "bias_gneg": (pred_neg - gt_neg).mean(axis=1),
    }


def composite(df):
    """The pre-specified composite score, min-max normalised as before."""
    def norm(x, higher_is_better=True):
        x = np.asarray(x, float)
        lo, hi = np.nanmin(x), np.nanmax(x)
        if not np.isfinite(lo) or hi == lo:
            return np.zeros_like(x)
        z = (x - lo) / (hi - lo)
        return z if higher_is_better else 1 - z

    return (0.40 * norm(df["r_mean"])
            + 0.40 * norm(df["mae_total"], False)
            + 0.10 * norm(df["mae_gpos"], False)
            + 0.10 * norm(df["mae_gneg"], False))


def sweep(args):
    from pipeline import config as cfg

    cache_dir, out_dir = Path(args.cache), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cells_rgb, img_ids, bgs, idx, stems = load_cache(cache_dir)
    gt = pd.read_csv(args.ground_truth)
    gt["stem"] = gt["filename"].apply(lambda s: Path(str(s)).stem)

    order = pd.DataFrame({"stem": stems}).merge(gt, on="stem", how="left")
    missing = order[order["gt_gram_pos"].isna()]
    if len(missing):
        raise SystemExit(
            "ground truth missing for: " + ", ".join(missing["stem"].astype(str)))

    gt_pos = order["gt_gram_pos"].to_numpy(float)
    gt_neg = order["gt_gram_neg"].to_numpy(float)
    n_images = len(order)
    print(f"{n_images} image(s), {len(cells_rgb)} cell(s)")

    pre = precompute(cells_rgb, img_ids, bgs, cfg.GRAM_POS_REF_RGB, cfg.GRAM_NEG_REF_RGB)

    grid = dict(DEFAULT_GRID)
    if args.polarity:
        grid["v5_polarity"] = np.array(args.polarity)
    keys = list(grid)
    combos = list(itertools.product(*(grid[k] for k in keys)))
    print(f"{len(combos)} combination(s)")

    # Predicted counts are computed ONCE per combination and reused for
    # the global score and for every cross-validation fold. For 433k
    # combinations x 27 images this is ~90 MB, far cheaper than
    # re-running the sweep once per fold.
    n_combos = len(combos)
    mem_mb = 2 * n_combos * n_images * 4 / 1e6
    print(f"count matrices: {mem_mb:.0f} MB")
    if args.max_combos and n_combos > args.max_combos:
        raise SystemExit(
            f"{n_combos} combinations exceeds --max-combos={args.max_combos}. "
            "Narrow the grid (e.g. --polarity legacy blue_high_is_positive) "
            "or raise the limit.")
    pred_pos = np.zeros((n_combos, n_images), dtype=np.int32)
    pred_neg = np.zeros((n_combos, n_images), dtype=np.int32)

    for n, values in enumerate(combos):
        params = dict(zip(keys, values))
        params = {k: (v if k == "v5_polarity" else float(v)) for k, v in params.items()}
        pred_pos[n], pred_neg[n] = counts_for(params, pre, img_ids, n_images)
        if (n + 1) % 50000 == 0:
            print(f"  {n + 1}/{n_combos}", flush=True)

    # Scoring is vectorised over combinations, not looped.
    df = pd.DataFrame(score_matrix(pred_pos, pred_neg, gt_pos, gt_neg))
    for i, k in enumerate(keys):
        df[k] = [c[i] for c in combos]
    df["composite"] = composite(df)
    df["combo_index"] = np.arange(n_combos)
    df = df.sort_values("composite", ascending=False).reset_index(drop=True)
    df.head(args.top_n).to_csv(out_dir / "top_combinations.csv", index=False)
    if args.save_full:
        df.to_parquet(out_dir / "full_grid.parquet")

    # --- polarity comparison, the question this script exists for ---
    pol = (df.groupby("v5_polarity")
             .agg(best_composite=("composite", "max"),
                  best_r_gpos=("r_gpos", "max"),
                  best_r_gneg=("r_gneg", "max"),
                  median_composite=("composite", "median"))
             .reset_index()
             .sort_values("best_composite", ascending=False))
    pol.to_csv(out_dir / "polarity_comparison.csv", index=False)
    print("\nVote-5 polarity comparison:")
    print(pol.to_string(index=False))

    # --- grouped cross-validation ---
    cv_rows = []
    if args.cv_group and args.cv_group in order.columns:
        groups = order[args.cv_group].astype(str).to_numpy()
        print(f"\nLeave-one-{args.cv_group}-out cross-validation:")
        for held_out in sorted(set(groups)):
            test = groups == held_out
            train = ~test
            if train.sum() < 3 or test.sum() < 2:
                print(f"  fold {held_out}: too few images, skipped")
                continue

            train_scores = pd.DataFrame(
                score_matrix(pred_pos, pred_neg, gt_pos, gt_neg, subset=train))
            train_scores["composite"] = composite(train_scores)
            best_n = int(np.argmax(train_scores["composite"].to_numpy()))

            test_scores = score_combo(pred_pos[best_n], pred_neg[best_n],
                                      gt_pos, gt_neg, subset=test)
            best_params = dict(zip(keys, combos[best_n]))
            cv_rows.append({
                "held_out_group": held_out,
                "n_train_images": int(train.sum()),
                "n_test_images": int(test.sum()),
                **best_params,
                "train_composite": float(train_scores["composite"].iloc[best_n]),
                **{f"test_{k}": v for k, v in test_scores.items()},
            })
            print(f"  fold {held_out}: out-of-sample r_gpos="
                  f"{test_scores['r_gpos']:.3f}, MAE_gpos={test_scores['mae_gpos']:.1f}")
        if cv_rows:
            pd.DataFrame(cv_rows).to_csv(out_dir / "cross_validation.csv", index=False)

    best = df.iloc[0]
    (out_dir / "best_parameters.json").write_text(json.dumps({
        k: (best[k] if isinstance(best[k], str) else float(best[k])) for k in keys
    } | {m: float(best[m]) for m in
         ["r_gpos", "r_gneg", "mae_gpos", "mae_gneg", "composite"]}, indent=2))

    print("\nBest in-sample combination:")
    print(best[keys + ["r_gpos", "r_gneg", "mae_gpos", "mae_gneg", "composite"]].to_string())
    print(f"\nWritten to {out_dir}")
    if cv_rows:
        print("Report the cross_validation.csv numbers in the manuscript, not the "
              "in-sample maximum.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="segment once, cache per-cell colours")
    e.add_argument("--images", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--backend", default="omnipose:bact_phase_affinity")
    e.add_argument("--resize-max-dim", type=int, default=1024, dest="resize_max_dim")
    e.add_argument("--gpu", action="store_true")
    e.set_defaults(func=extract)

    s = sub.add_parser("sweep", help="grid search over the cache")
    s.add_argument("--cache", required=True)
    s.add_argument("--ground-truth", required=True, dest="ground_truth")
    s.add_argument("--out", required=True)
    s.add_argument("--cv-group", default=None, dest="cv_group",
                   help="column in the ground-truth CSV to group folds by")
    s.add_argument("--polarity", nargs="*", default=None,
                   choices=["legacy", "blue_high_is_positive", "disabled"])
    s.add_argument("--top-n", type=int, default=200, dest="top_n")
    s.add_argument("--save-full", action="store_true", dest="save_full")
    s.add_argument("--max-combos", type=int, default=3_000_000, dest="max_combos")
    s.set_defaults(func=sweep)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
