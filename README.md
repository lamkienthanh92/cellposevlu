# Quantitative bright-field Gram-stain image analysis

Open-source pipeline accompanying the manuscript *"Quantitative
bright-field characterisation of bacterial morphology and Gram-stain
phenotype under varied storage temperatures"* (Microscopy Research and
Technique, under revision).

The pipeline segments bacterial cells in bright-field Gram-stained
micrographs with **Omnipose**, extracts 90 quantitative descriptors per
image across three domains, and assigns a per-cell Gram phenotype with
a five-criterion voting classifier.

- `SV1` (30) — staining intensity and colour balance
- `SV2` (30) — cell-wall **imaging proxies** (pixel statistics, not
  biochemical measurements — see [Terminology](#terminology))
- `SV3` (30) — cell morphometry and Gram-phenotype labels

> **Status.** This repository is the revision-stage version. Results
> produced before `classifier_config.json` version `2026-09` are
> affected by a pixel-calibration bug — see
> [docs/PATCH_NOTES.md](docs/PATCH_NOTES.md) before reusing any
> previously exported spreadsheet.

---

## Contents

```
backend/pipeline/     the analysis pipeline (importable library)
backend/app.py        FastAPI service for the web UI
frontend/             React (Vite) front end
scripts/              everything needed to reproduce the manuscript
docs/                 patch notes, annotation protocol, reproduction guide
examples/             template metadata/ground-truth CSVs
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
```

Omnipose and its dependency chain (`cellpose_omni`, `ncolor`,
`tifffile`) break across releases; `backend/pipeline/backends.py`
carries two compatibility shims. **Pin your versions** — the four
`TODO` lines in `requirements.txt` must be filled from the machine that
produces the final results, and the output of `pip freeze` committed as
`requirements-lock.txt`.

## Quick start

```bash
# 1. verify the installation (no Omnipose needed — pure numpy tests)
python scripts/test_metrics.py

# 2. analyse a directory of images
python scripts/run_batch.py \
    --images data/raw --out results/run1 \
    --path-fields timepoint species sample_code

# 3. benchmark segmentation against manual annotations
python scripts/evaluate_segmentation.py \
    --images gt/images --gt gt/masks --metadata examples/conditions.csv \
    --backends omnipose:bact_phase_affinity cellpose:cyto2 \
    --out results/benchmark

# 4. re-optimise the classifier (two stages)
python scripts/optimise_classifier.py extract --images gt/images --out cache/
python scripts/optimise_classifier.py sweep --cache cache/ \
    --ground-truth examples/counts.csv --cv-group medium --out results/grid
```

Full walkthrough: [docs/REPRODUCE.md](docs/REPRODUCE.md).
Annotation protocol: [docs/ANNOTATION.md](docs/ANNOTATION.md).

## Web application

```bash
cd backend && uvicorn app:app --reload --port 7860     # API
cd frontend && npm install && npm run dev              # UI
```

The API is deployable as a Hugging Face Space (Docker SDK); the front
end is static and can be hosted anywhere. The web UI is for inspecting
individual slides — **use `scripts/run_batch.py` for anything that goes
into a paper**, because it records provenance and is scriptable.

## Terminology

Every `SV2` variable is computed from pixel intensities, gradients and
distance transforms. None is a direct biochemical, structural or
biophysical measurement of the bacterial cell wall. The historical
names are retained for continuity with earlier outputs, with neutral
aliases emitted alongside them:

| historical name | neutral alias | what it actually is |
|---|---|---|
| `sv2_peptidoglycan_score` | `sv2_blue_retention_index` | 3 × (background blue − mean cell blue), clipped 0–100 |
| `sv2_wall_strength_index` | `sv2_composite_wall_index` | mean of the blue-retention index and the intact-cell percentage |
| `sv3_lysis_pct` | `sv3_subthreshold_object_pct` | fraction of segmented objects below 0.5 µm² |

Prefer the neutral names in new text.

## Known limitations

- Segmentation accuracy has not yet been validated against manual
  annotations for every experimental condition. `scripts/evaluate_segmentation.py`
  exists to produce that evidence; until it has been run, treat all
  downstream morphometry as provisional.
- The classifier's published agreement figures were obtained by
  selecting the best of 433,026 combinations on the same 27 images
  they are reported on. Use `--cv-group` to obtain an out-of-sample
  estimate and report that instead.
- Vote 5 of the classifier has an internal sign inconsistency with
  Vote 2. Both polarities are implemented; the default reproduces the
  published behaviour. See `docs/PATCH_NOTES.md` §2.
- Agreement for the decolorised/Gram-negative class is substantially
  weaker than for the Gram-positive class (r ≈ 0.72 vs 0.94 under
  Omnipose masks). Do not over-interpret Gram-negative counts.
- Two reference strains, single laboratory, single microscope.

## Citing

See `CITATION.cff`. Cellpose/Omnipose should be cited separately:
Stringer *et al.* (2021) *Nat Methods*; Cutler *et al.* (2022)
*Nat Methods*.

## Licence

Code: MIT (`LICENSE`). Documentation and derived data tables:
CC BY 4.0. Omnipose and Cellpose carry their own licences.
