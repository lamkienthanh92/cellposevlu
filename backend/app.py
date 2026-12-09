"""
FastAPI service: upload one Gram-stained bright-field image (or a
whole folder of them), get back the full ~90-variable per-image
profile (SV1 intensity/staining, SV2 cell-wall imaging proxies, SV3
morphology + 5-vote Gram classification), a per-cell breakdown, and
one combined figure (original / segmentation / Gram classification
side by side) for visual inspection.

Segmentation backend: Omnipose (bact_phase_affinity, fallback
bact_phase_omni) -- handles both round and elongated/chained bacteria
in one model. See pipeline/segmentation.py for why this replaced the
earlier Cellpose 2.0 (cyto2) backend.

Endpoints:
  GET  /              health check
  POST /analyze       one image  -> one result
  POST /analyze-batch several images (folder upload) -> list of results
  GET  /sweep         upload page for the mask_threshold sweep
  POST /sweep         runs the sweep, returns a results page
  GET  /benchmark     pixel-level benchmark against hand-drawn masks
  POST /benchmark     images + outline JSON -> Dice, IoU, instance F1
  GET  /annotate      hand-mask drawing page (ground truth for segmentation)
  POST /annotate/crop  image -> fixed crop to annotate
  POST /annotate/score image + drawn outlines -> metrics vs Omnipose
  GET  /validate      upload page for the full validation run
  POST /validate      sweep + calibration + repeatability + species
                      discrimination + classifier check, one report
  POST /export-excel   list of {filename, features} -> .xlsx download
                        (90-variable sheet layout, same as the
                        standalone batch script)

Run locally:   uvicorn app:app --reload --port 7860
Deployed on:   Hugging Face Spaces (Docker SDK)
"""
import base64
import io
from typing import List

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
# Heavy work (Omnipose, OpenCV) deliberately runs on the main thread.
# Moving it to a worker-thread pool was tried and caused requests to hang
# indefinitely once PyTorch had been loaded -- consistent with a conflict
# between the OpenMP runtimes used by PyTorch and OpenCV when called from
# non-main threads. The cost of the main-thread design is that one long
# job delays other requests until it finishes; for single-user annotation
# and validation that is acceptable, and it is the configuration verified
# to work on this deployment.
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse, PlainTextResponse
from fastapi import Form
from pydantic import BaseModel
from PIL import Image

from pipeline import config as cfg
from pipeline.analyze import analyze_one_image
from pipeline.excel_export import build_excel_workbook

app = FastAPI(
    title="Automated Gram Classification API",
    description="Omnipose segmentation (round + elongated bacteria) + 5-vote Gram classifier + full 90-variable feature extraction",
    version=cfg.CONFIG_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_rgb(raw: bytes) -> np.ndarray:
    try:
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not read image file.")
    return np.array(pil_img)


def _classifier_parameters() -> dict:
    return {
        "v1_margin": cfg.COLOR_DISTANCE_UNCLEAR_MARGIN,
        "v2_gp": cfg.BLUE_RED_RATIO_GRAMPOS_MIN,
        "v2_gn": cfg.BLUE_RED_RATIO_GRAMNEG_MAX,
        "v3": cfg.BLUE_DARKNESS_THRESHOLD,
        "v4": cfg.RED_DARKNESS_THRESHOLD,
        "v5": cfg.CHANNEL_GAP_THRESHOLD,
        "v5_polarity": cfg.VOTE5_POLARITY,
    }


@app.get("/")
def health():
    from pipeline.provenance import environment, config_fingerprint
    return {
        "status": "ok",
        "config_version": cfg.CONFIG_VERSION,
        "config_fingerprint": config_fingerprint(cfg.as_dict()),
        "environment": environment(),
    }


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload an image file (jpg/png/tiff).")

    raw = await file.read()
    img = _load_rgb(raw)
    result = analyze_one_image(img, file.filename)
    result["classifier_parameters"] = _classifier_parameters()
    return result


@app.post("/analyze-batch")
async def analyze_batch(files: List[UploadFile] = File(...)):
    """
    Accepts every file the browser's folder picker collected. Non-image
    files (e.g. .DS_Store, Thumbs.db) are silently skipped rather than
    failing the whole batch.
    """
    results = []
    for f in files:
        if not f.content_type or not f.content_type.startswith("image/"):
            continue
        raw = await f.read()
        try:
            img = _load_rgb(raw)
        except HTTPException:
            continue
        # Batch mode skips figure rendering: building a matplotlib
        # figure per image dominates runtime and the UI only needs one
        # when a card is actually clicked (see /analyze).
        results.append(analyze_one_image(img, f.filename, with_figure=False))

    return {
        "count": len(results),
        "results": results,
        "classifier_parameters": _classifier_parameters(),
    }


class ExportRow(BaseModel):
    filename: str
    features: dict


class ExportRequest(BaseModel):
    rows: List[ExportRow]


@app.post("/export-excel")
async def export_excel(payload: ExportRequest):
    if not payload.rows:
        raise HTTPException(400, "No rows to export.")

    records = [{"filename": r.filename, **r.features} for r in payload.rows]
    workbook_bytes = build_excel_workbook(records)

    return StreamingResponse(
        io.BytesIO(workbook_bytes),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment; filename=gram_analysis_90vars.xlsx"},
    )


# ---------------------------------------------------------------------
# mask_threshold sweep: /sweep
#
# A self-contained page: no frontend build, no local Python environment.
# Open /sweep in a browser, choose the images, submit. Segmentation
# parameters other than mask_threshold, and the whole classifier, are
# untouched; this only measures how well the masks fit the cells.
# ---------------------------------------------------------------------
_PAGE_CSS = """
 body{font:15px/1.6 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:1240px;
      margin:34px auto;padding:0 20px;color:#1f2a33}
 h1{font-size:21px} h2{margin-top:36px;border-bottom:2px solid #1f2a33;padding-bottom:5px}
 label{display:block;margin:18px 0 6px;font-weight:600}
 input[type=text],input[type=number]{width:100%;padding:8px;font-size:15px}
 button{margin-top:22px;padding:11px 26px;font-size:15px;cursor:pointer}
 table{border-collapse:collapse;width:100%;font-size:13.5px;margin:12px 0}
 th,td{border:1px solid #ddd;padding:5px 8px;text-align:right}
 th{background:#2f4858;color:#fff;text-align:center}
 td:first-child,td:nth-child(2){text-align:left}
 img{max-width:100%;border:1px solid #ccc;margin-bottom:22px}
 .rec{background:#d9f0d9;padding:14px 18px;border-radius:6px;font-size:17px}
 .warn{background:#fff3cd;padding:11px 15px;border-radius:6px}
 .note{background:#f5f5f5;padding:11px 15px;border-radius:6px;font-size:14px}
 pre{background:#f5f5f5;padding:12px;overflow:auto;font-size:12.5px}
 a.btn{display:inline-block;margin:6px 8px 6px 0;padding:8px 15px;background:#2f4858;
       color:#fff;text-decoration:none;border-radius:5px;font-size:14px}
"""

_SWEEP_FORM = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>mask_threshold sweep</title><style>{_PAGE_CSS} body{{max-width:760px}}</style>
<h1>mask_threshold sweep</h1>
<p class="note">Choose about 20 images, roughly half of each species, mixing dense
and sparse fields. Each image is re-segmented at every threshold listed; 20 images
at 5 thresholds take roughly 3&ndash;6 minutes. Keep this tab open until it finishes.</p>
<form method="post" action="/sweep" enctype="multipart/form-data">
  <label>Images</label>
  <input type="file" name="files" multiple accept="image/*" required>
  <label>Thresholds to test (comma-separated)</label>
  <input type="text" name="thresholds" value="-2,-1,0,1,2,3">
  <button type="submit">Run</button>
</form></html>"""


@app.get("/sweep", response_class=HTMLResponse)
async def sweep_form():
    return _SWEEP_FORM


def _fmt(v, nd=3):
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if v != v else f"{v:.{nd}f}"
    return str(v)


def _table(rows, cols, style_fn=None):
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = ""
    for r in rows:
        st = style_fn(r) if style_fn else ""
        body += f"<tr{st}>" + "".join(f"<td>{_fmt(r.get(c))}</td>" for c in cols) + "</tr>"
    return f"<table><tr>{head}</tr>{body}</table>"


def _parse_thresholds(text):
    try:
        ths = [float(x) for x in text.replace(" ", "").split(",") if x]
    except ValueError:
        raise HTTPException(400, "Thresholds must be comma-separated numbers.")
    if not ths:
        raise HTTPException(400, "Give at least one threshold.")
    return ths


async def _read_images(files):
    images = []
    for f in files:
        raw = await f.read()
        if raw:
            images.append((f.filename.split("/")[-1], _load_rgb(raw)))
    if not images:
        raise HTTPException(400, "None of the uploaded files could be read as images.")
    return images


def _montages(montages):
    out = ""
    for m in montages:
        out += (f"<h3>{m['filename']}</h3><p style='color:#666;font-size:13px'>"
                + " &nbsp;|&nbsp; ".join(m["labels"]) + "</p>"
                f"<img src='data:image/png;base64,{m['png_b64']}'>")
    return out


_METRIC_NOTE = (
    "<p class='note'><b>boundary_gradient</b>: mean image gradient along the mask "
    "contour. A contour on the true cell edge sits on the steepest part of the "
    "intensity profile, so higher is better. <b>rim_minus_core</b>: mean intensity of "
    "the outer 2 px of each mask minus its interior; a mask that spills into the "
    "background has a bright rim, so lower is better. It cannot reach zero on blurred "
    "cells and is used only to compare thresholds. Rows in red are excluded because "
    "they retain fewer than 90% of the cells found at the lowest threshold.</p>")


@app.post("/sweep", response_class=HTMLResponse)
async def sweep_run(files: List[UploadFile] = File(...),
                    thresholds: str = Form("-2,-1,0,1,2,3")):
    from pipeline.sweep import run_sweep, to_csv

    ths = _parse_thresholds(thresholds)
    images = await _read_images(files)
    res = run_sweep(images, ths)
    csv_b64 = base64.b64encode(to_csv(res["rows"]).encode()).decode()

    def st(s):
        if not s.get("eligible"):
            return ' style="background:#fde2e2;color:#888"'
        if s.get("recommended"):
            return ' style="background:#d9f0d9;font-weight:600"'
        return ' style="background:#f0f0f0"' if s.get("in_plateau") else ""

    table = _table(res["summary"],
                   ["mask_threshold", "n_images", "boundary_gradient", "rim_minus_core",
                    "retention", "detection_rate", "n_objects", "eq_diameter_um",
                    "median_major_um", "median_minor_um", "median_ar"], st)
    rec = res["recommended"]
    warn = ""
    if rec is not None and rec == max(ths):
        warn = ("<p class='warn'>The recommended value is at the edge of the tested "
                "range. Re-run with a wider range to confirm the peak has been passed.</p>")
    elif rec is None:
        warn = "<p class='warn'>No threshold retained at least 90% of the cells.</p>"

    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Sweep results</title><style>{_PAGE_CSS}</style>
<h1>mask_threshold sweep results</h1>
<p class="note">Model <b>{res['model_type_used']}</b> &middot; config
<b>{res['config_version']}</b> &middot; {len(images)} images &times; {len(ths)} thresholds.
The classifier and all other parameters are unchanged.</p>
<div class="rec">Recommended mask_threshold: <b>{rec if rec is not None else 'undetermined'}</b></div>
{warn}{table}
<p class="note">Green: recommended &middot; grey: within 1% of the best score &middot;
red: excluded.</p>{_METRIC_NOTE}
<a class="btn" href="data:text/csv;base64,{csv_b64}" download="sweep_results.csv">Download CSV</a>
<a class="btn" href="/sweep">Run again</a>
<h2>Masks</h2>{_montages(res['montages'])}</html>"""


# ---------------------------------------------------------------------
# Full validation run: /validate
#
# One page that answers every parameter question the reviewers raised,
# using only data the study already has. The classifier is read from the
# config and never modified here.
# ---------------------------------------------------------------------
_VALIDATE_FORM = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Pipeline validation</title><style>{_PAGE_CSS} body{{max-width:820px}} ul{{font-size:14px}}</style>
<h1>Pipeline validation</h1>
<p class="note">One run, five results:</p>
<ul>
<li><b>mask_threshold sweep</b> &ndash; threshold chosen by how closely mask contours follow cell edges</li>
<li><b>Calibration</b> &ndash; measured cell dimensions compared with reference ranges for both species</li>
<li><b>Precision</b> &ndash; field-to-field noise within a slide against slide-to-slide variation</li>
<li><b>Species discrimination</b> &ndash; AUC for every one of the 90 descriptors</li>
<li><b>Classifier</b> &ndash; Gram-phenotype proportions by species (reported only, not tuned)</li>
</ul>
<form method="post" action="/validate" enctype="multipart/form-data">
  <label>Images (20&ndash;30 recommended: both species, several fields per slide)</label>
  <input type="file" name="files" multiple accept="image/*" required>
  <label>mask_threshold values to sweep</label>
  <input type="text" name="thresholds" value="-2,0,2,4">
  <label>Images used for the sweep (the rest run at the current value only)</label>
  <input type="number" name="sweep_limit" value="8" min="2" max="40">
  <button type="submit">Run</button>
</form>
<p class="note">This service runs on CPU, so each segmentation takes 15&ndash;25 s.
22 images with 4 thresholds on 8 of them take about <b>15&ndash;20 minutes</b>.
Keep this tab open. Reduce the sweep images to 4 for a faster run.</p></html>"""


@app.get("/validate", response_class=HTMLResponse)
async def validate_form():
    return _VALIDATE_FORM


@app.post("/validate", response_class=HTMLResponse)
async def validate_run(files: List[UploadFile] = File(...),
                       thresholds: str = Form("-2,0,2,4"),
                       sweep_limit: int = Form(8)):
    from pipeline.validate import run_validation, to_csv

    ths = _parse_thresholds(thresholds)
    images = await _read_images(files)
    R = run_validation(images, ths, sweep_limit=int(sweep_limit))

    # 1. sweep
    sw = R["sweep"]
    sec1 = ""
    for o in sw["per_species"]:
        def st(r):
            if not r.get("eligible"):
                return ' style="background:#fde2e2;color:#888"'
            if r.get("recommended"):
                return ' style="background:#d9f0d9;font-weight:600"'
            return ' style="background:#f0f0f0"' if r.get("in_plateau") else ""
        sec1 += f"<h3>{o['species']}</h3>" + _table(
            o["table"], ["mask_threshold", "n_images", "boundary_gradient",
                         "rim_minus_core", "retention", "detection_rate",
                         "n_objects", "median_major_um", "median_minor_um",
                         "median_ar"], st)
        if o["at_edge"]:
            sec1 += ("<p class='warn'>The recommended value is at the edge of the tested "
                     "range &mdash; re-run with a wider range.</p>")
    common = sw["common"]
    sec1 = (f"<div class='rec'>Recommended mask_threshold for both species: "
            f"<b>{common if common is not None else 'undetermined'}</b>"
            f" &nbsp;(currently {sw['prod_mt']:g})</div>" + sec1)

    # 2. calibration
    cal = R["calibration"]
    def stc(r):
        return ' style="background:#d9f0d9"' if r["in_range"] else ' style="background:#fde2e2"'
    sec2 = _table(cal["rows"], ["species", "metric", "measured", "lo", "hi",
                                "n_images", "in_range", "implied_pixel_size"], stc)
    sec2 += (f"<p class='note'>Current pixel_size_um: <b>{cal['current']}</b>. "
             f"<i>implied_pixel_size</i> is the calibration each species would imply if its "
             f"typical published dimension were taken as the anchor. The two species differ "
             f"by <b>{_fmt(cal['spread_pct'], 1)}%</b>; a small difference means a single "
             f"scale constant is consistent with both.</p>")

    # 3. precision
    rep = R["repeatability"]
    valid = [r for r in rep if r["ratio"] == r["ratio"]]
    n_good = sum(1 for r in valid if r["ratio"] > 1)
    sec3 = (f"<p class='note'><b>{n_good}/{len(rep)}</b> descriptors vary more between "
            f"slides than between fields of the same slide (ratio &gt; 1): their signal "
            f"exceeds measurement noise. Fields of one slide are the same sample on the "
            f"same preparation, so their spread is an estimate of measurement error.</p>")
    cols = ["species", "variable", "n_slides", "cv_within_slide", "cv_between_slides", "ratio"]
    sec3 += "<h3>15 best</h3>" + _table(valid[:15], cols)
    sec3 += "<h3>10 worst</h3>" + _table(valid[-10:], cols)

    # 4. discrimination
    dis = R["discrimination"]
    n_hi = sum(1 for r in dis if r["auc_abs"] >= 0.95)
    sec4 = (f"<p class='note'><b>{n_hi}/{len(dis)}</b> descriptors reach AUC &ge; 0.95 in "
            f"separating the two species. Every culture is pure, so species identity is "
            f"known without annotation; a descriptor that separates two organisms of known "
            f"envelope architecture is responding to the specimen, not the image.</p>")
    sec4 += "<h3>20 strongest</h3>" + _table(dis[:20], ["variable", "auc", "auc_abs", "higher_in"])
    sec4 += "<h3>10 weakest</h3>" + _table(dis[-10:], ["variable", "auc", "auc_abs", "higher_in"])

    # 5. classifier
    sec5 = _table(R["classifier"], ["species", "n_images", "expected", "gram_pos_pct",
                                    "gram_neg_pct", "unclear_pct", "blue_red_ratio"])
    sec5 += ("<p class='note'>Reported only; nothing here is tuned. Stored cells genuinely "
             "lose crystal-violet retention over time, so a high decolorised fraction in "
             "<i>S. aureus</i> may be a real effect rather than a classifier error &mdash; "
             "compare with blue_red_ratio.</p>")

    err = ""
    if R["errors"]:
        err = "<h2>Errors</h2><pre>" + "\n".join(R["errors"][:40]) + "</pre>"

    b = lambda rows: base64.b64encode(to_csv(rows).encode()).decode()
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Validation</title><style>{_PAGE_CSS}</style>
<h1>Pipeline validation</h1>
<p class="note">Model <b>{R['model_type_used']}</b> &middot; config <b>{R['config_version']}</b>
 &middot; pixel_size_um <b>{R['pixel_size_source']}</b> &middot; {R['n_images']} images
 ({R['n_sweep_images']} used for the sweep) &middot; current mask_threshold
 <b>{R['prod_mt']:g}</b></p>
<h2>1. mask_threshold sweep</h2>{sec1}{_METRIC_NOTE}
<h2>2. Calibration</h2>{sec2}
<h2>3. Precision</h2>{sec3}
<h2>4. Species discrimination</h2>{sec4}
<h2>5. Classifier</h2>{sec5}
{err}
<h2>Download</h2>
<a class="btn" href="data:text/csv;base64,{b(R['sweep_rows'])}" download="sweep_rows.csv">Sweep (per image)</a>
<a class="btn" href="data:text/csv;base64,{b(R['feat_rows'])}" download="features.csv">90 descriptors (per image)</a>
<a class="btn" href="data:text/csv;base64,{b(R['discrimination'])}" download="discrimination.csv">AUC</a>
<a class="btn" href="data:text/csv;base64,{b(R['repeatability'])}" download="repeatability.csv">Precision</a>
<a class="btn" href="/validate">Run again</a>
<h2>Masks</h2>{_montages(R['montages'])}</html>"""


# ---------------------------------------------------------------------
# Hand-mask annotation: /annotate
#
# The reviewer asked for segmentation accuracy against manual masks.
# This page lets the annotator outline cells on a fixed crop, WITHOUT
# seeing the Omnipose result, and scores the two against each other on
# submission. The crop is a deterministic function of the filename, so
# a second annotator gets the identical region and inter-annotator
# agreement can be computed with the same scoring code.
# ---------------------------------------------------------------------
import json as _json
from pathlib import Path as _Path

_ANNOTATE_PAGE = (_Path(__file__).parent / "pipeline" / "annotate_page.html").read_text(
    encoding="utf-8")


@app.get("/annotate", response_class=HTMLResponse)
async def annotate_page():
    return _ANNOTATE_PAGE


@app.post("/annotate/crop")
async def annotate_crop(file: UploadFile = File(...)):
    from pipeline.annotate import prepare
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Empty file.")
    return prepare(file.filename.split("/")[-1], _load_rgb(raw))


@app.post("/annotate/score")
async def annotate_score(file: UploadFile = File(...),
                         polygons: str = Form(...),
                         annotator: str = Form("")):
    from pipeline.annotate import score
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Empty file.")
    try:
        polys = _json.loads(polygons)
    except ValueError:
        raise HTTPException(400, "polygons must be JSON.")
    metrics, overlay = score(
        file.filename.split("/")[-1], _load_rgb(raw), polys,
        annotator=annotator.strip())
    return {"metrics": metrics, "overlay_png_b64": overlay}


# ---------------------------------------------------------------------
# Single image, in the browser: GET /analyze
#
# POST /analyze returns JSON and is what the front end calls. This page
# exists so that one image can be run and looked at without a front end:
# the figure a paper needs is produced here, with the scale bar drawn at
# the configuration the service is actually running.
# ---------------------------------------------------------------------
_ANALYZE_FORM = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Analyse one image</title><style>{_PAGE_CSS} body{{max-width:820px}}</style>
<h1>Analyse one image</h1>
<p class="note">Segmentation, per-cell Gram phenotype and the three-panel figure,
for a single field. The scale bar is drawn from the calibration this service is
running, shown below the result.</p>
<form method="post" action="/analyze-view" enctype="multipart/form-data">
  <label>Image (jpg, png or tiff)</label>
  <input type="file" name="file" accept="image/*" required>
  <button type="submit">Analyse</button>
</form>
<p class="note">Runs on CPU: allow 15&ndash;35 s. Keep this tab open.
For many images at once use the front end, or <a href="/benchmark">/benchmark</a>
to score against hand-drawn outlines.</p></html>"""


@app.get("/analyze", response_class=HTMLResponse)
async def analyze_form():
    return _ANALYZE_FORM


@app.post("/analyze-view", response_class=HTMLResponse)
async def analyze_view(file: UploadFile = File(...)):
    from pipeline.provenance import config_fingerprint

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload an image file (jpg/png/tiff).")
    name = str(file.filename).split("/")[-1]
    img = _load_rgb(await file.read())
    r = analyze_one_image(img, name)

    c = r.get("counts", {})
    p = r.get("percentages", {})
    rows = "".join(
        f"<tr><td>{k}</td><td>{v}</td><td>{p.get(k, '')}</td></tr>"
        for k, v in c.items())
    g = r.get("geometry", {})
    px = g.get("pixel_size_um_effective")
    px_note = (f"source pixel size {g.get('pixel_size_um_source', '?')} &micro;m, "
               f"image resized by {g.get('resize_scale', '?')}, so the scale bar "
               f"is drawn at {px} &micro;m per pixel"
               if px else "pixel size not reported by this configuration")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>{name}</title><style>{_PAGE_CSS}</style>
<h1>{name}</h1>
<img src="{r.get('combined_image', '')}" alt="original, segmentation, Gram phenotype">
<p class="note"><b>To save the figure:</b> right-click the image (long-press on a
phone) and choose <i>Save image as</i>.</p>
<table><tr><th>Phenotype</th><th>Cells</th><th>%</th></tr>{rows}
<tr><td><b>Total valid cells</b></td><td><b>{r.get('total_cells', '')}</b></td><td></td></tr></table>
<p class="note">Configuration <b>{cfg.CONFIG_VERSION}</b>, fingerprint
<b>{config_fingerprint(cfg.as_dict())}</b>; {px_note}.
Processing time {r.get('processing_time_seconds', '?')} s.</p>
<p><a href="/analyze">Analyse another image</a></p></html>"""


# ---------------------------------------------------------------------
# Pixel-level benchmark: /benchmark
#
# Scores the segmentation against hand-drawn outlines supplied as JSON,
# which is the measurement aggregate counting cannot provide. Outlines
# traced in any tool can be used, provided they are expressed in pixel
# coordinates of the image uploaded alongside them.
# ---------------------------------------------------------------------
_BENCHMARK_FORM = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Pixel-level benchmark</title><style>{_PAGE_CSS} body{{max-width:820px}} ul{{font-size:14px}}</style>
<h1>Pixel-level benchmark against hand-drawn masks</h1>
<p class="note">Upload the outline file and the images it refers to. Each image is
segmented exactly as in production and compared with its outlines, cell by cell.</p>
<form method="post" action="/benchmark" enctype="multipart/form-data">
  <label>Outline file (JSON)</label>
  <input type="file" name="masks" accept=".json,application/json" required>
  <label>Images named in that file</label>
  <input type="file" name="files" multiple accept="image/*" required>
  <label>Overlay images to return (0 for none)</label>
  <input type="number" name="overlays" value="3" min="0" max="10">
  <button type="submit">Run</button>
</form>
<p class="note"><b>The JSON must be a list</b>, one entry per image, each with
<code>image</code> (the file name without extension), <code>width</code>,
<code>height</code>, optionally <code>species</code>, and <code>polygons</code>:
a list of outlines, each a list of [x, y] pixel pairs. Coordinates must refer to
the image as uploaded; if the outlines were drawn on a resized copy, upload that
copy.</p>
<p class="note">This service runs on CPU, so allow 15&ndash;25 s per image.
24 images take roughly 10 minutes. Keep this tab open.</p></html>"""


@app.get("/benchmark", response_class=HTMLResponse)
async def benchmark_form():
    return _BENCHMARK_FORM


@app.post("/benchmark", response_class=HTMLResponse)
async def benchmark_run(masks: UploadFile = File(...),
                        files: List[UploadFile] = File(...),
                        overlays: int = Form(3)):
    from pipeline.benchmark import benchmark_image, pool
    from pipeline.sweep import to_csv

    raw = await masks.read()
    try:
        spec = _json.loads(raw)
    except ValueError:
        raise HTTPException(400, "The outline file is not valid JSON.")
    if isinstance(spec, dict):
        spec = [spec]

    # Strip only a real image extension. Dataset names such as
    # "H1_E1.2.0H" contain dots of their own, so removing everything
    # after the last dot would truncate the name and nothing would match.
    _EXT = {"png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"}

    def _stem(name):
        base = str(name).split("/")[-1].split("\\")[-1]
        head, dot, tail = base.rpartition(".")
        return head if dot and tail.lower() in _EXT else base

    by_name = {}
    for e in spec:
        if "image" in e and "polygons" in e:
            by_name[_stem(e["image"])] = e

    rows, missing, unmatched = [], [], []
    n_ov = 0
    for f in files:
        stem = _stem(f.filename)
        e = by_name.get(stem)
        if e is None:
            unmatched.append(stem)
            continue
        blob = await f.read()
        if not blob:
            continue
        want = n_ov < max(0, int(overlays))
        r = benchmark_image(stem, _load_rgb(blob), e["polygons"],
                            e.get("species"), want)
        if want and r.get("overlay_png_b64"):
            n_ov += 1
        rows.append(r)
    for k in by_name:
        if not any(r["image"] == k for r in rows):
            missing.append(k)
    if not rows:
        raise HTTPException(400,
            "No uploaded image matched an entry in the outline file. "
            f"Names in the file: {sorted(by_name)[:6]}. "
            f"Names uploaded: {sorted(_stem(f.filename) for f in files)[:6]}.")

    summary = pool(rows)
    cols_s = ["species", "images", "hand_cells", "predicted_cells", "count_ratio",
              "pixel_dice", "pixel_iou", "f1@0.50", "f1@0.75", "mean_iou_matched",
              "area_ratio_pred_over_hand", "merged_pred_objects", "split_gt_objects"]
    cols_r = ["image", "species", "n_hand", "n_pred", "pixel_dice", "pixel_iou",
              "f1@0.50", "f1@0.75", "mean_iou_matched", "area_ratio_pred_over_hand",
              "merged_pred_objects", "split_gt_objects"]

    note = ""
    ratios = [r["area_ratio_pred_over_hand"] for r in rows if r.get("area_ratio_pred_over_hand")]
    if ratios and float(np.median(ratios)) < 0.85:
        note = ("<p class='warn'>Predicted masks are consistently smaller than the hand "
                "outlines (median area ratio {:.2f}). Outlines traced at screen magnification "
                "usually enclose the cell rather than follow its edge, so part of the shortfall "
                "in IoU is in the reference rather than in the segmentation. Report the ratio "
                "alongside the IoU.</p>".format(float(np.median(ratios))))

    warn = ""
    if missing:
        warn += f"<p class='warn'>No image uploaded for: {', '.join(sorted(missing)[:12])}</p>"
    if unmatched:
        warn += f"<p class='warn'>Not named in the outline file: {', '.join(sorted(unmatched)[:12])}</p>"

    imgs = ""
    for r in rows:
        if r.get("overlay_png_b64"):
            imgs += (f"<h3>{r['image']}</h3><p class='note'>Hand outlines in red, predictions "
                     f"in green, agreement in yellow.</p>"
                     f"<img src='data:image/png;base64,{r['overlay_png_b64']}'>")

    clean = [{k: v for k, v in r.items() if k != "overlay_png_b64"} for r in rows]
    b = lambda d: base64.b64encode(to_csv(d).encode()).decode()
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Benchmark results</title><style>{_PAGE_CSS}</style>
<h1>Pixel-level benchmark</h1>
<p class="note">Model <b>{rows[0]['model_type_used']}</b> &middot; config
<b>{rows[0]['config_version']}</b> &middot; {len(rows)} images &middot;
{sum(r['n_hand'] for r in rows)} hand-drawn outlines</p>
{warn}
<h2>By species</h2>{_table(summary, cols_s)}
{note}
<p class="note"><b>pixel_dice</b> and <b>pixel_iou</b> compare the two masks as whole
fields. <b>f1@0.50</b> and <b>f1@0.75</b> are instance detection under one-to-one
matching at those IoU thresholds. <b>area_ratio</b> is predicted area over hand area on
matched pairs: below 1 means the predicted mask is the smaller of the two.</p>
<h2>By image</h2>{_table(rows, cols_r)}
<h2>Download</h2>
<a class="btn" href="data:text/csv;base64,{b(clean)}" download="benchmark_per_image.csv">Per image</a>
<a class="btn" href="data:text/csv;base64,{b(summary)}" download="benchmark_summary.csv">Summary</a>
<a class="btn" href="/benchmark">Run again</a>
<h2>Masks</h2>{imgs}</html>"""
