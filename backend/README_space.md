---
title: Gram Stain Classifier API
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Gram Stain Classifier — API

FastAPI backend for automated analysis of bright-field Gram-stained
micrographs: Omnipose segmentation (`bact_phase_affinity`), 90
quantitative descriptors per image, and a five-criterion per-cell
Gram-phenotype classifier. Deployed as a Hugging Face Space using the
Docker SDK. Configuration: `classifier_config.json`, version `2026-09e`.

## Endpoints

- `GET /` — health check; returns the loaded configuration version, a
  fingerprint of the effective parameter set, and the resolved version
  of every scientific library.
- `POST /analyze` — one image (`multipart/form-data`, field `file`) →
  per-cell counts and classification, the 90-descriptor profile, and
  overlay images as base64 PNGs.
- `POST /analyze-batch` — several images (field `files`, repeated) →
  the same result for each.
- `POST /export-excel` — JSON `{ "rows": [{ "filename", "features" }] }`
  → multi-sheet `.xlsx`.

## Validation pages

Open these directly in a browser; they are not linked from the main
interface.

- **`/annotate`** — hand annotation for segmentation ground truth.
  The annotator outlines each cell on a fixed crop *without* seeing the
  Omnipose result; on submission the drawing is locked and scored
  (precision, recall, F1, IoU, merge/split, area bias). The crop is a
  deterministic function of the filename, so two annotators opening the
  same image receive the identical region and inter-annotator agreement
  can be measured. Results and outlines download as CSV and JSON.
- **`/validate`** — one run producing a `mask_threshold` sweep,
  calibration check, measurement precision (field-to-field against
  slide-to-slide variation) and species discrimination (AUC) for every
  descriptor.
- **`/sweep`** — `mask_threshold` sweep only.

Segmentation is CPU-bound (15–30 s per image on this hardware) and runs
in a worker thread, so a long job does not block other requests.

See the main repository for the analysis scripts, the full parameter
provenance and the validation results.
