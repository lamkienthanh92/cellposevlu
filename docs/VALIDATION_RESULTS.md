# Validation results

Every parameter decision in `classifier_config.json`, with the evidence
behind it. Produced by `/validate` on the running Space; raw CSVs are
in the OSF/Zenodo deposit. Nothing here required manual ground-truth
masks — each criterion is either independent of the hypothesis being
tested, or anchored on a fact that is known outside the images.

## 1. Segmentation threshold: `mask_threshold` = 2

Swept over −2, 0, 1, 2, 3, 4 on 22 images (10 *E. coli*, 12
*S. aureus*). Two criteria, measured independently of each other.

**Criterion 1 — boundary_gradient.** Mean Sobel gradient magnitude
along the mask contour. A contour on the true cell edge sits on the
steepest part of the intensity profile; a mask that spills into
background sits on flat pixels, so the value falls. Each species'
curve is normalised to its own maximum and the lower of the two is
taken, so the chosen value has to suit both.

**Criterion 2 — calibration agreement.** The pixel size implied by
*E. coli* rod length (2.0 µm) and by *S. aureus* diameter (0.9 µm),
computed separately. Neither species takes part in the other's
derivation, so how closely they agree is a check on the segmentation,
not on the calibration.

| mask_threshold | lower normalised boundary_gradient | calibration disagreement | short-axis ratio S.a./E.c. |
|---|---|---|---|
| −2 (previous) | 78.3% | 13.8% | 1.22 |
| 0 | 88.6% | 8.9% | 1.24 |
| 1 | 93.0% | 7.2% | 1.26 |
| **2** | **97.1%** | **4.2%** | **1.29** |
| 3 | 89.1% | 4.1% | 1.38 |
| 4 | 65.1% | 22.0% | 1.52 |

Thresholds of 3 and 4 were rejected on a third constraint: both
dropped cell retention below 90% of the count at the lowest threshold,
so a tidy-looking mask could simply reflect discarded difficult cells.

Both criteria peak at 2. They measure unrelated things — one is an
image-gradient statistic, the other a comparison with published cell
dimensions — so their agreement is not circular.

**What the previous value was doing.** `mask_threshold` = −2 had no
recorded justification and produced over-grown masks. Measured *E.
coli* aspect ratio rises from 2.50 at −2 to 3.03 at 2 (published value
for the species is about 4), and the ratio of *S. aureus* to *E. coli*
short axis rises from 1.22 to 1.29 (expected about 1.8). Both move
toward, but do not reach, the literature values: some of the remaining
gap is optical, since heat-fixed cells flatten on the slide and the
short axis of a rod approaches the resolution limit of bright-field
microscopy. This is a stated limitation, not a solved problem.

## 2. Pixel calibration: 0.040 µm/px

No stage micrometer was available. The scale is anchored on published
cell dimensions and cross-checked between two species, evaluated at
the chosen `mask_threshold` of 2:

| anchor | implied pixel size |
|---|---|
| *E. coli* rod length 2.0 µm | 0.0411 |
| *S. aureus* diameter 0.9 µm | 0.0394 |
| **adopted (mean)** | **0.040** |

They differ by 4.2%. At this scale the validation images give *E.
coli* length 1.95 µm and *S. aureus* diameter 0.91 µm, both mid-range.
The implied field of view for a 2048 px source image is 82 µm and the
implied sensor pixel pitch at 100× is 4.0 µm, both typical for 100×
oil immersion.

**The circularity this creates, and its limit.** Absolute *S. aureus*
cell size cannot be reported as a finding, because it anchors the
scale. The anchor is a single global constant frozen in the config and
applied to every condition, so within-species comparisons across
temperature and time, between-species differences and all p-values are
unaffected by it. The anchor must never be re-derived per condition.

Supersede this with a stage-micrometer measurement, or with sensor
pixel pitch divided by total magnification from the camera datasheet,
as soon as either is available.

## 3. Precision: measurement noise versus effect size

Reviewer 1 asked that measurement error be shown to be smaller than
the effects being claimed. The design answers this directly: the five
fields of one slide are the same sample on the same preparation, so
any spread between them is measurement noise; spread between slides
carries the biological signal.

*E. coli*, 4 slides × 5 fields, spanning two temperatures and three
storage times:

| group | variables | within-slide CV | between-slide CV |
|---|---|---|---|
| A — precise, carries signal | 44 | 4.5% | 8.7% |
| B — precise, no signal in this contrast | 25 | 6.6% | 2.9% |
| C — too noisy to use | 26 | 24.9% | 22.1% |

**A low ratio is not automatically a failure.** Group B variables have
low measurement noise and even lower between-slide variation: they are
measuring something real and finding it constant.
`sv1_blue_red_ratio` is in this group (within-slide 1.19%,
between-slide 0.18%), which is the manuscript's own conclusion —
colour balance is stable within a species — now supported by a
precision estimate rather than only by a non-significant p-value.

Group A is dominated by the SV2 domain, the descriptors the review
questioned most: `sv2_intensity_uniformity` (within-slide CV 0.17%,
ratio 4.79), `sv2_texture_contrast` (4.69), `sv2_boundary_contrast`
(4.48), `sv2_edge_intensity` (3.65). Median ratio by domain: SV2 1.66,
SV1 1.07, SV3 0.71.

Group C contains two variables the manuscript relies on:
`sv3_lysis_pct` (within-slide CV 38.5%) and `sv3_gram_pos_count`
(223.6%). At the level of a single field these are not reliable.
Aggregating the five fields to a slide mean reduces the noise by
roughly √5, to about 17% for lysis, which is the level at which any
lysis claim should be made — and the limitation stated explicitly.

## 4. Discriminant validity

Species is a hard fact here: every culture is pure. On a 22-image set
covering both species, 41 of 98 variables separated them perfectly
(AUC = 1.00), 43 reached AUC ≥ 0.95 and 62 reached ≥ 0.80. The weakest
were `sv1_detection_rate` (0.50, i.e. no information) and
`sv2_wall_uniformity` (0.525); both should be dropped from the primary
endpoint list.

A descriptor that separates two organisms with known differences in
envelope architecture, consistently and across conditions, is
measuring something real about the specimen rather than a property of
the image.

## 5. Gram classifier

Unchanged. Prototypes, all five vote thresholds and the Vote 5
polarity are exactly as calibrated by grid search against manual
counts, and nothing in this validation touched them.

One observation is recorded rather than acted on: the Vote 5 gap
criterion exceeds its threshold in 94.9% and 52.7% of *S. aureus*
cells but in 0.0% of *E. coli* cells, so it acts on one species only.
Its sign is also opposite to Vote 2 in the same classifier. Both
polarities are implemented in `classifier.py` and selectable from the
config; the published behaviour is the default. See `PATCH_NOTES.md`
§2.

## 6. Segmentation accuracy against hand-drawn masks

This is the one check the sections above could not supply. Everything
there constrains the parameters without ground truth; none of it
measures whether a predicted mask lands on the cell.

13,427 cells were outlined by hand across 24 images, one closed
outline per cell, and matched one-to-one against the predicted masks
by `/benchmark`. Config `2026-10a`.

| | *E. coli* | *S. aureus* |
|---|---|---|
| images / hand-outlined cells | 12 / 1,624 | 12 / 11,803 |
| mean IoU on matched pairs | 0.673 | 0.671 |
| predicted area ÷ hand area | 0.970 | 0.859 |
| recall @ IoU ≥ 0.50 | 0.597 | 0.705 |
| precision @ IoU ≥ 0.50 | 0.378 | 0.777 |
| hand cells merged into a shared object | 9.9% | 22.9% |
| hand cells split across objects | 2.5% | 2.0% |

**Rods and cocci are delineated equally well** — 0.673 against 0.671.
Where the two species differ is in merging: nearly a quarter of
hand-outlined cocci fall inside a predicted object shared with a
neighbour. That is what a clumped *S. aureus* field does to instance
segmentation, and it accounts for the 9% shortfall in the automated
count (10,707 predicted against 11,803 outlined).

**Two readings of the precision column.** The *S. aureus* ground truth
is dense, so its precision is usable as it stands. The *E. coli*
ground truth is a verified subset: outlines enclosing no stained
object are discarded by `scripts/extract_ink_outlines.py`, so most
unmatched predictions there are real cells that were never outlined,
not false positives. 0.378 is a lower bound and should be reported as
one.

**Why recall collapses above IoU 0.75.** Images are resized to 1024 px
on the long edge before segmentation, giving an effective pixel size
of 0.052–0.069 µm. A 0.4 µm rod is then about 7 pixels across, and a
one-pixel boundary offset on each side costs roughly a quarter of the
IoU. Fixed IoU thresholds penalise thin objects for reasons that have
nothing to do with segmentation quality, which is why the mean IoU on
matched pairs is the figure to report and `f1@0.75` is not.

**Two independent tracings.** The *E. coli* outlines were drawn twice,
days apart, in separate PowerPoint files, and extracted independently.
Mean IoU 0.675 and 0.673 — a difference of 0.002 on the headline
figure. Hand annotation is the subjective step in this benchmark, and
this is the measurement of how much that subjectivity moves the
result.

**The one poor field.** `H3_E3.3.72H` gives recall 0.349 against
0.49–0.80 elsewhere. It is the faintest and noisiest slide in the set;
it is kept in the reported figures rather than excluded, as an honest
indication of how the method degrades on a weakly stained smear.

Ground truth, images and result tables are in `data/`, so this section
is reproducible from a clone.

## Reproducibility check

Re-running the same 22 images with the same config reproduces all 105
numeric variables to within 1e-9. Before the texture-sampling fix this
would not have held, because the SV2 texture block was computed on an
unseeded random subsample of 20 cells.

## Still open

- Reproducibility across instruments. The institute has one
  microscope, so a second-instrument comparison was not possible.
  What stands in its place is re-imaging the same slides after
  unmounting and remounting, under different light sources and
  different fine-focus and magnification settings, so that each
  capture re-forms the whole optical and positioning chain rather
  than only the exposure. Results in
  `data/Repeatability_Illumination_RESULTS.xlsx`. This measures
  within-instrument reproducibility, not transferability, and the
  manuscript claims only the former.
- Optical distortion across the field is not characterised or
  corrected; cells near the field edge carry an unquantified error.
- Cell density varies with storage condition and several morphometric
  variables correlate with it, so density belongs in the statistical
  model as a covariate.
