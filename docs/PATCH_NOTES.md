# Patch notes — cellposevlu (Omnipose) pipeline

> Config `2026-09e`: `mask_threshold` −2 → 2, `pixel_size_um` 0.1 →
> 0.040, lysis threshold → 0.32 µm², area filter → 0.128–12.8 µm²,
> texture sampling 20 cells → all cells. The classifier is untouched.
> Evidence: [VALIDATION_RESULTS.md](VALIDATION_RESULTS.md).

Drop-in replacements for `backend/pipeline/*` and `backend/classifier_config.json`,
plus three new scripts. Nothing in `frontend/`, `app.py`, `visualize.py` or
`excel_export.py` needs to change, with one exception noted below.

```
backend/pipeline/config.py          replaced
backend/pipeline/classifier.py      replaced
backend/pipeline/features.py        replaced
backend/pipeline/segmentation.py    replaced
backend/pipeline/analyze.py         replaced
backend/pipeline/backends.py        new
backend/pipeline/provenance.py      new
backend/classifier_config.json      replaced
backend/requirements.txt            replaced (3 pins still TODO)
scripts/evaluate_segmentation.py    new
scripts/optimise_classifier.py      new
scripts/run_batch.py                new
scripts/test_metrics.py             new  — 22 tests, all passing
```

Run the tests first; they need only numpy/scipy/pandas/skimage, no Omnipose:

```bash
python scripts/test_metrics.py
```

---

## 1. Geometry (the bug that silently corrupts every area)

`analyze_one_image` downscaled images to 1024 px, then `features.py`
converted pixel areas with the source calibration of 0.1 µm/px.
Downscaling removes pixels, so **every area came out too small by
`scale²` and every length too small by `scale`**. A 2048 px source
image reported a quarter of the true cell area. Verified on a
synthetic image with known ellipse areas:

| | mean cell area |
|---|---|
| ground truth (π·18·7·0.1²) | 3.958 µm² |
| patched pipeline | 4.396 µm² |
| legacy calculation | 1.099 µm² |

Affected variables: `sv3_*area*`, `sv3_size_range_um2`,
`sv3_cell_density_per_um2`, `sv3_cell_coverage_pct`,
`sv3_mean_feret_diam_um`, `sv2_wall_thickness_*`, and — because the
lysis threshold is an absolute 0.5 µm² — `sv3_lysis_pct` and
`sv3_debris_count`. Aspect ratio, circularity, solidity and all colour
variables are scale invariant and unaffected.

**The resize is deliberately kept.** Your classifier grid search was
run on resized images, so disabling it would invalidate that
calibration. Only the pixel size now follows the scale factor. To
segment at native resolution, set `resize_max_dim: null` in the config
**and re-run the grid search**.

Every result now carries `resize_scale`, `pixel_size_um_effective`,
`source_width_px`, `source_height_px`.

## 2. Vote 5 polarity

The published rule votes Gram-**positive** when blue is *darker* than
red, which is the opposite sign to Vote 2 in the same classifier. I
have **not** flipped it. `polarity` is now an explicit config value
defaulting to `"legacy"` (bit-for-bit reproduction of published
behaviour) and is swept as a parameter by `optimise_classifier.py`.
Report whichever polarity wins on held-out data, and report that you
found and tested the inconsistency — that is a much stronger position
than either silently flipping it or leaving it.

## 3. Reproducibility

- The fallback model no longer swallows its exception: it logs, and
  `model_type_used` is written into every output row.
- `provenance.py` records Python/platform and the version of numpy,
  scipy, skimage, cv2, torch, cellpose_omni, omnipose, ncolor, pandas,
  plus a 12-char fingerprint of the effective parameter set.
- `run_batch.py` writes `run_config.json` and a per-file SHA-256.
- Texture sampling was **unseeded** (`random.sample`), so
  `sv2_texture_*` differed between two runs on the same image. Now
  seeded (`texture_seed`, recorded in the output).

## 4. Correctness fixes beyond the two headline bugs

- `sv1_total_cells` counted `masks.max()`, the largest label id, which
  over-counts whenever a label is missing. Omnipose with
  `affinity_seg=True` does leave gaps. Now counts distinct labels.
- The lysis/debris threshold is a config value in µm², not a hard-coded
  `0.5` applied to mis-scaled areas.
- The area filter can be given in µm² (`min/max_cell_area_um2`), which
  keeps the same *physical* objects whatever the source image size.
  The legacy px bounds still work and 0.2–20 µm² reproduces 20–2000 px
  at 0.1 µm/px. Re-tune against the annotated ground truth before the
  final run.
- Neutral-terminology aliases are emitted alongside the old names:
  `sv2_blue_retention_index`, `sv2_composite_wall_index`,
  `sv3_subthreshold_object_pct`. Switch the manuscript to these and
  keep the old columns for continuity.

## 5. Speed

Per-cell statistics used `masks == label` inside a loop, i.e. a
full-image boolean pass per cell, and the texture map called
`ndimage.generic_filter(gray, np.std, size=5)` — a Python callback per
pixel. Both are replaced by label-indexed `scipy.ndimage` reductions,
per-region bounding boxes, and a closed-form local standard deviation.
Values are unchanged (tested to 3e-13); on a 1,600-cell image this is
the difference between minutes and seconds.

`classify_cells_array` classifies all cells in one vectorised call and
is proven identical to the original scalar loop on 3,000 random cells.

**One change in `app.py`:** `analyze_one_image` now takes
`with_figure=True`. Batch endpoints should pass `with_figure=False`
and render the figure lazily when a card is clicked — building a
matplotlib figure per image dominates batch runtime.

---

## What still has to happen outside the code

1. **Fill in the four version pins** in `requirements.txt` and commit
   `requirements-lock.txt`.
2. **Re-run the classifier grid search** with the corrected geometry
   and the polarity sweep, using `--cv-group` so the reported
   agreement is out-of-sample. The published r = 0.953 is the maximum
   of a 433,026-combination search evaluated on the same 27 images;
   a reviewer can and will point that out.
3. **Disclose the parameter correction to the editor.** Supplementary
   Tables S1.2, S1.4, S1.6 and S1.7 were computed with the superseded
   values and must be recomputed. Volunteering this is far safer than
   having it discovered.
4. **Annotate ground-truth masks** and run
   `evaluate_segmentation.py`. Until that exists, there is no answer
   to Reviewer 1.

---

## Usage

```bash
# 1. sanity check
python scripts/test_metrics.py

# 2. segmentation benchmark — the reviewer's main request
python scripts/evaluate_segmentation.py \
    --images gt/images --gt gt/masks \
    --metadata gt/conditions.csv \
    --backends omnipose:bact_phase_affinity omnipose:bact_phase_omni cellpose:cyto2 \
    --out results/benchmark

# 3. classifier re-optimisation with polarity sweep + grouped CV
python scripts/optimise_classifier.py extract \
    --images gt/images --out cache/omni
python scripts/optimise_classifier.py sweep \
    --cache cache/omni --ground-truth gt/counts.csv \
    --cv-group medium --out results/grid

# 4. full dataset
python scripts/run_batch.py \
    --images data/raw --out results/omnipose_2026-09 \
    --path-fields timepoint species sample_code
```

`gt/conditions.csv` needs a `filename` column plus any stratifiers
(species, temperature, timepoint, density_class). Every benchmark
metric is then reported per level of every stratifier — which is
exactly the per-condition validation Reviewer 1 asked for, rather than
a single global number.

`gt/counts.csv` needs `filename, gt_gram_pos, gt_gram_neg` plus the
grouping column named in `--cv-group`.

### What the benchmark reports

`per_image.csv`, `summary.csv` (overall and per stratum), and
`effect_size.csv`, which is the one that answers the reviewer
directly: it puts the SD of the image-level mean-area bias next to the
biological differences the manuscript claims (E. coli 2.503 → 1.987
µm², S. aureus 0.971 → 0.881 µm²) and flags
`uncertainty_below_effect`. If that comes back `False` for any
condition, the corresponding claim has to be softened — better to find
that out now than at the next round of review.

Metric definitions follow the standard instance-segmentation
convention (optimal one-to-one assignment on the IoU matrix;
AP = TP/(TP+FP+FN), averaged over IoU 0.50–0.95), so they are directly
comparable with the numbers published for Cellpose and Omnipose.
Merge/split counts are reported separately because those are the two
failure modes named in the review: clumped *S. aureus* merged into one
object, elongated *E. coli* broken into fragments.
