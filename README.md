# Quantitative bright-field Gram-stain image analysis

Open-source pipeline accompanying the manuscript *"Quantitative bright-field
characterisation of bacterial morphology and Gram-stain phenotype under varied
storage temperatures"* (Microscopy Research and Technique, under revision).

The pipeline segments bacterial cells in bright-field Gram-stained micrographs
with **Omnipose**, extracts 90 quantitative descriptors per image across three
domains, and assigns a per-cell Gram phenotype with a five-criterion voting
classifier.

- `SV1` (30) — staining intensity and colour balance
- `SV2` (30) — cell-wall **imaging proxies** (pixel statistics, not biochemical
  measurements — see [Terminology](#terminology))
- `SV3` (30) — cell morphometry and Gram-phenotype labels

> **Status.** Revision-stage version, config `2026-10a`, fingerprint
> `cb040e374115`. This version replaces the pixel size transferred from the 5×
> objective with one read directly off the camera's own scale bar at 100×
> (0.031847 µm/px against 0.040 µm/px). Every length in an earlier export is
> 25.6% too large and every area 57.8% too large. See
> [docs/CALIBRATION.md](docs/CALIBRATION.md) before reusing any spreadsheet
> produced under config `2026-09e` or earlier.

---

## How the parts fit together

```
browser  ──HTTPS──>  Netlify (static front end)  ──HTTPS──>  Hugging Face Space
                     frontend/, built by Vite                 backend/, FastAPI + Omnipose
```

The front end is a React single-page app; it holds no analysis code and keeps
no state on the server. All segmentation, feature extraction and classification
run in the back-end container, which needs PyTorch and the Omnipose weights and
therefore cannot run on Netlify. The two are joined only by `VITE_API_URL`,
baked into the front end at build time. [docs/DEPLOY.md](docs/DEPLOY.md) has the
deployment steps for both halves.

```
backend/pipeline/        the analysis pipeline (importable library)
backend/app.py           FastAPI service: UI endpoints plus the research endpoints
frontend/                React (Vite) front end, deployed to Netlify
scripts/                 everything needed to reproduce the manuscript
docs/                    calibration, deployment, patch notes, annotation protocol
data/                    the figures behind the manuscript's validation claims
netlify.toml             Netlify build configuration
```

## Install (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
cd backend && uvicorn app:app --port 7860
```

```bash
cd frontend
cp .env.example .env.local          # points at localhost:7860
npm install && npm run dev
```

Omnipose pins matter. `omnipose==1.1.4` bundles its own `cellpose_omni`; the
separately published `cellpose-omni` package stops at 0.9.1 and, if installed
alongside, silently shadows it and falls back to a different model. Check with:

```bash
python -c "import omnipose.core as c; print('bact_phase_affinity' in c.C1_MODELS)"
```

This must print `True`. If it prints `False`, the segmentation is not the one
described in the manuscript.

## Endpoints

| Route | Purpose |
|---|---|
| `POST /analyze`, `POST /analyze-batch` | what the front end calls |
| `POST /export-excel` | 90 descriptors per image as `.xlsx` |
| `GET,POST /sweep` | segmentation threshold sweep |
| `GET,POST /validate` | the evidence behind every classifier parameter |
| `GET,POST /benchmark` | pixel-level agreement against hand-drawn masks |
| `GET /annotate` | in-browser page for drawing ground-truth masks |

## Validation

Three independent checks, none of which assumes the hypothesis under test.
Full detail in [docs/VALIDATION_RESULTS.md](docs/VALIDATION_RESULTS.md).

**Counting.** 13,642 cells counted by hand (A.N.H. and N.N.G.N.) on images from
a separate BA/BHI/MSA experiment, so out of sample with respect to classifier
calibration.

**Pixel-level delineation.** 13,427 cells outlined by hand across 24 images and
matched one-to-one against the predicted masks. Data and ground truth are in
`data/`, so this is reproducible from a clone:

| | *E. coli* | *S. aureus* |
|---|---|---|
| images / hand-outlined cells | 12 / 1,624 | 12 / 11,803 |
| mean IoU on matched pairs | 0.673 | 0.671 |
| predicted area ÷ hand area | 0.970 | 0.859 |
| recall @ IoU ≥ 0.50 | 0.597 | 0.705 |
| precision @ IoU ≥ 0.50 | 0.378 ¹ | 0.777 |
| hand cells merged into a shared object | 9.9% | 22.9% |
| hand cells split across objects | 2.5% | 2.0% |

¹ The *E. coli* ground truth is a verified subset: outlines enclosing no
stained object are discarded, so unmatched predictions are mostly real cells
that were not outlined rather than false positives. Precision is a lower bound
there. The *S. aureus* ground truth is dense and its precision is usable.

Rods and cocci are delineated equally well (0.673 against 0.671). The two
species differ in *merging*: nearly a quarter of hand-outlined cocci fall inside
a predicted object shared with a neighbour, which is what a clumped *S. aureus*
field does to instance segmentation, and it accounts for the 9% shortfall in the
automated count.

The *E. coli* outlines were drawn twice, independently, days apart, in separate
PowerPoint files. The two tracings give mean IoU 0.675 and 0.673 — a difference
of 0.002 on the headline figure.

**Repeatability and illumination.** Because the institute has one microscope,
reproducibility across instruments could not be tested. Instead the same slides
were re-imaged after unmounting and remounting, under different light sources
and different fine-focus/magnification settings, so that each capture re-forms
the whole optical and positioning chain. Results in
`data/Repeatability_Illumination_RESULTS.xlsx`.

## Reproducing the benchmark

```bash
# extract hand-drawn outlines from a PowerPoint deck
python scripts/extract_ink_outlines.py DECK.pptx --species "E. coli" \
       --merge data/ground_truth/hand_masks.json -o hand_masks.json

# score them against the pipeline
# (upload hand_masks.json plus data/ground_truth/images/*.jpg to POST /benchmark)
```

`scripts/extract_ink_outlines.py` documents the three PowerPoint quirks that
have to be handled — InkML difference encoding, stroke-local coordinates, and
the scaled group that holds the micrograph — each of which produces plausible
but wrong outlines when missed.

## Terminology

`SV2` descriptors are named for cell-wall properties because that is what they
are *interpreted* as, but they are pixel statistics computed from a bright-field
image: intensity ratios, edge sharpness, texture. They are imaging proxies, not
biochemical measurements, and nothing in this repository measures peptidoglycan.

## Data and citation

Data deposit: <https://doi.org/10.5281/zenodo.23062633> — always the current version. These results are in <https://doi.org/10.5281/zenodo.24990398>, configuration 2026-10a, fingerprint cb040e374115.

Browser interface: <https://cellposevlu.netlify.app> · analysis service: <https://thanhlk-cellposevlu.hf.space>

Cite via [CITATION.cff](CITATION.cff).

## Licence

MIT for the code — see [LICENSE](LICENSE). Omnipose and Cellpose carry their own
licences and are not redistributed here.
