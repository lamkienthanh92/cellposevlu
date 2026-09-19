# Reproducing the manuscript from raw images

The handling editor asked for "the exact scripts used for manuscript
figures and statistics, software versions, dependencies, parameter
files, representative input images, and clear instructions allowing an
independent user to reproduce the reported results from raw images."
This file is the checklist for that.

## 0. Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
pip freeze > requirements-lock.txt      # commit this
python scripts/test_metrics.py          # must print "27 passed, 0 failed"
```

The four `TODO` pins in `requirements.txt` must be filled in before
this repository is archived to Zenodo. Every output file also records
the resolved versions at runtime (`run_config.json`, and the
`version_*` columns in `per_image.csv`), so a mismatch is detectable
after the fact.

## 1. Data layout

```
data/raw/<timepoint>/<species>/<sample_code>/<image>.jpg
gt/images/…         images selected for annotation
gt/masks/…          label images, same stems (see ANNOTATION.md)
gt/conditions.csv   filename + stratifiers
gt/counts.csv       filename + manual Gram-positive / decolorised counts
```

Raw images are not in this repository (size). Archive them alongside
the Zenodo snapshot, or deposit a representative subset plus the full
set on request, and state which in the Data availability statement.

## 2. Segmentation benchmark → answers Reviewer 1 and editor bullet 1

```bash
python scripts/evaluate_segmentation.py \
    --images gt/images --gt gt/masks --metadata gt/conditions.csv \
    --backends omnipose:bact_phase_affinity omnipose:bact_phase_omni cellpose:cyto2 \
    --apply-area-filter --out results/benchmark
```

Produces:

| file | use in the manuscript |
|---|---|
| `summary.csv` | new Results subsection "Segmentation validation", overall and **per condition** |
| `effect_size.csv` | the measurement-uncertainty-vs-effect-size argument |
| `per_image.csv` | supplementary table |
| `per_object.csv` | area-error distribution figure |

If `uncertainty_below_effect` is `False` for any condition, the
corresponding morphometric claim is not supported. Change the claim,
not the threshold.

## 3. Classifier re-optimisation → answers the parameter correction

```bash
python scripts/optimise_classifier.py extract \
    --images gt/images --out cache/omni \
    --backend omnipose:bact_phase_affinity

python scripts/optimise_classifier.py sweep \
    --cache cache/omni --ground-truth gt/counts.csv \
    --cv-group medium --out results/grid
```

Produces `top_combinations.csv`, `polarity_comparison.csv`,
`cross_validation.csv`, `best_parameters.json`.

**Report `cross_validation.csv`, not the in-sample maximum.** Then
copy the winning parameters into `backend/classifier_config.json`,
including the winning `polarity`, and record the change under
`calibration_history`.

The default grid is ~1.3 million combinations (433,026 × 3
polarities). Restrict with `--polarity legacy blue_high_is_positive`
if memory is tight; the count matrices are ~280 MB at full size.

## 4. Full dataset

```bash
python scripts/run_batch.py \
    --images data/raw --out results/final \
    --path-fields timepoint species sample_code \
    --metadata data/od_cfu.csv
```

`--metadata` is joined on `filename` and is how OD₆₀₀ / CFU per tube
get attached to the image rows. Join at **tube** level, not image
level, and aggregate images to tube means before correlating — one OD
value replicated across 40 images is pseudo-replication.

Outputs `per_image.csv`, `results.xlsx` (the SV1/SV2/SV3 workbook) and
`run_config.json`.

## 5. Statistics and figures

Not yet in this repository. Add `scripts/make_figures.py` and
`scripts/make_tables.py` that read `results/final/per_image.csv` and
emit Figures 1–3 and Tables 1–3 verbatim. The editor asked for this
explicitly; a pipeline that produces features but not the published
figures is only half a reproduction package.

Statistical notes for the rewrite:

- Images are nested in tubes, tubes in batches. Use a mixed-effects
  model with tube as a random effect rather than treating images as
  independent — the current `n = 3` in the main tables versus
  `n = 15 images` in the supplementary tables is an inconsistency a
  reviewer will notice.
- Report effect sizes (η², Cliff's delta) and 95 % CIs alongside
  p-values.
- Apply Benjamini–Hochberg across the secondary variables; keep the
  pre-specified primary indicators separate.

## 6. Archiving

```bash
git tag -a v1.0.0 -m "Manuscript revision, Microscopy Research and Technique"
git push origin v1.0.0
```

Then enable the Zenodo–GitHub integration and publish the release to
mint a DOI. Put the DOI in the Data availability statement; put the
GitHub URL there too. The editor asked for a version-controlled
repository **with** an archival snapshot — both, not either.

## 7. Provenance audit

Every `per_image.csv` row carries `config_fingerprint`,
`model_type_used`, `pixel_size_um_effective`, `resize_scale`,
`texture_seed` and the resolved package versions. Before submitting,
check that a single fingerprint covers the whole final dataset:

```bash
python -c "import pandas as pd; d=pd.read_csv('results/final/per_image.csv'); \
print(d[['config_fingerprint','model_type_used']].drop_duplicates())"
```

More than one row means part of the dataset was processed with
different parameters or a different model — re-run the odd ones out.
