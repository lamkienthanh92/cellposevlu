# Ground-truth annotation protocol

> **Easiest route: the web tool.** Open `https://<space>.hf.space/annotate`,
> enter your name, select the images, and outline each cell by dragging.
> The Omnipose result stays hidden until you press *Score*; the
> drawing then locks and the comparison appears. Crops are a fixed
> function of the filename, so a second annotator on the same image
> gets the identical region. Results and the drawn outlines download as
> CSV and JSON. The rest of this document still applies to the
> annotation rules themselves.

This is the input `scripts/evaluate_segmentation.py` needs. Without
it there is no answer to Reviewer 1, so it is worth doing carefully
once rather than twice.

## What to annotate, and how many

The requirement is not "many images" but "enough images in every
condition that a condition-specific bias would be visible". The
reviewer's objection is specifically that segmentation accuracy may
**depend on the condition**, so a single global number does not
answer it.

Suggested minimum: **40–60 images**, stratified so every cell of this
table has at least 3:

| factor | levels |
|---|---|
| species | *E. coli*, *S. aureus* |
| temperature | 4–8 °C, 25–30 °C, 37 °C |
| cell density | low, high (split at the median cell count of your dataset) |

2 × 3 × 2 = 12 strata × 3–5 images = 36–60 images. Sample them at
random within each stratum rather than picking "good" fields —
selecting clean images is exactly the bias the reviewer is worried
about, and it will be asked about.

Density matters because it is where the two failure modes live:
clumped *S. aureus* merged into one object, and elongated *E. coli*
missed entirely.

## File format

For each image `img001.jpg`, produce `img001.tif` in a parallel
directory:

- a **label image**: same height and width as the source, one distinct
  positive integer per annotated cell, 0 = background
- 16-bit or 32-bit integer TIFF (`.png` and `.npy` also accepted)
- binary masks are accepted and will be connected-component labelled,
  **but touching cells then merge into one label**, which silently
  destroys the merge/split statistics. Annotate cells as separate
  labels wherever they touch.

Tools that export this directly: Cellpose/Omnipose GUI (`_seg.npy` →
convert with the snippet below), QuPath, Labkit, napari, ImageJ ROI
Manager (`Image ▸ Overlay ▸ From ROI Manager` then `Convert to Mask`
per ROI).

```python
# Omnipose/Cellpose GUI _seg.npy -> label TIFF
import numpy as np, tifffile
d = np.load("img001_seg.npy", allow_pickle=True).item()
tifffile.imwrite("img001.tif", d["masks"].astype(np.int32))
```

## Annotation rules — agree these before starting

Write them down; they go into Supplementary Methods.

1. **Annotate on the source image**, at native resolution. The
   benchmark script rescales the labels to the segmentation grid with
   nearest-neighbour interpolation.
2. **Include** every cell whose outline you can trace, including
   partially decolorised ones.
3. **Exclude** cells touching the image border (they have no complete
   outline; the pipeline sees them too, so exclude them consistently
   on both sides or not at all — state which).
4. **Debris**: annotate objects below ~0.5 µm² as separate labels
   rather than skipping them. `sv3_lysis_pct` is a claim about these
   objects, so the benchmark has to be able to score them.
5. **Clumps**: annotate each cell in a clump separately even when the
   boundary is a judgement call. If a boundary is genuinely
   unresolvable, annotate the clump as one object and record it in a
   `notes` column — do not silently guess.
6. **Two annotators on a subset.** Have a second person annotate
   ~10 images independently and report inter-annotator agreement
   (the same IoU/F1 machinery works). A reviewer who is told
   "segmentation was validated against manual annotation" will
   reasonably ask how reliable the manual annotation is. This is
   cheap insurance.
7. **Blind the annotator to the condition** where practical (rename
   files to random ids, keep the mapping in a separate CSV).

## Metadata CSV

`examples/conditions.csv` is the template. One row per annotated
image:

```csv
filename,species,temperature,timepoint,density_class
img001.jpg,E. coli,4-8C,0h,low
img002.jpg,S. aureus,37C,72h,high
```

Every column except `filename` becomes a stratifier: the benchmark
reports every metric overall **and** per level of every column. Add
whatever you want stratified.

## Classifier ground truth

Separate from the masks, `optimise_classifier.py sweep` needs manual
**counts** per image (`examples/counts.csv`):

```csv
filename,gt_gram_pos,gt_gram_neg,medium,timepoint
BA1-H3.jpg,619,120,BA,24h
```

Use `--cv-group medium` (or `timepoint`) so that the held-out fold
never shares a medium with the training folds. That converts the
reported agreement from an in-sample maximum into an out-of-sample
estimate, which is what the manuscript should quote.

## After annotating

```bash
python scripts/evaluate_segmentation.py \
    --images gt/images --gt gt/masks --metadata gt/conditions.csv \
    --backends omnipose:bact_phase_affinity omnipose:bact_phase_omni cellpose:cyto2 \
    --out results/benchmark --apply-area-filter
```

Read `results/benchmark/README_RESULTS.md` first. The column that
matters most is `uncertainty_below_effect` in `effect_size.csv`: if it
is `False` in any condition, the corresponding morphometric claim in
the manuscript is not supported by the measurement precision and must
be softened or dropped.
