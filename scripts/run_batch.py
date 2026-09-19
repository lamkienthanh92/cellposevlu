#!/usr/bin/env python3
"""
Headless batch runner.

The web UI is fine for looking at one slide; it is not how anyone
reproduces a paper. This script takes a directory of images, runs the
identical pipeline, and writes a tidy CSV plus the multi-sheet Excel
workbook -- with the experimental design parsed out of the directory
tree and the software provenance recorded in every row.

Examples
--------
# whole tree, design parsed from "<timepoint>/<species>/<sample>/img.jpg"
python scripts/run_batch.py --images data/raw \
    --out results/omnipose_2026-09 \
    --path-fields timepoint species sample_code

# resume an interrupted run (already-processed files are skipped)
python scripts/run_batch.py --images data/raw --out results/omnipose_2026-09 --resume
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def parse_path_fields(rel_path: Path, field_names):
    """
    Maps the leading directory components of a relative path onto the
    given field names, so the experimental design does not have to be
    re-typed into a spreadsheet.
    """
    parts = list(rel_path.parts[:-1])
    out = {}
    for i, name in enumerate(field_names):
        out[name] = parts[i] if i < len(parts) else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--path-fields", nargs="*", default=[], dest="path_fields")
    ap.add_argument("--metadata", default=None,
                    help="optional CSV joined on 'filename'")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-excel", action="store_true", dest="no_excel")
    args = ap.parse_args(argv)

    from pipeline import config as cfg
    from pipeline.analyze import analyze_one_image
    from pipeline.features import empty_features
    from pipeline.excel_export import build_excel_workbook
    from pipeline.provenance import environment, file_sha256
    from PIL import Image

    images_dir, out_dir = Path(args.images), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "per_image.csv"

    paths = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if args.limit:
        paths = paths[: args.limit]

    done = set()
    rows = []
    if args.resume and csv_path.exists():
        prev = pd.read_csv(csv_path)
        rows = prev.to_dict("records")
        done = set(prev["relpath"].astype(str))
        print(f"resuming: {len(done)} image(s) already processed")

    todo = [p for p in paths if str(p.relative_to(images_dir)) not in done]
    print(f"{len(todo)} image(s) to process (of {len(paths)} found)")

    t_start = time.time()
    for i, path in enumerate(todo, 1):
        rel = path.relative_to(images_dir)
        try:
            img = np.array(Image.open(path).convert("RGB"))
            res = analyze_one_image(img, path.name, with_figure=False)
            feats = res.get("features") or empty_features(
                res["geometry"]["pixel_size_um_effective"])
            row = {
                "filename": path.name,
                "relpath": str(rel),
                "sha256": file_sha256(path)[:16],
                **parse_path_fields(rel, args.path_fields),
                **res.get("geometry", {}),
                **{k: v for k, v in res.get("provenance", {}).items()},
                **feats,
                "n_cells_reported": res.get("total_cells", 0),
                "processing_time_seconds": res.get("processing_time_seconds"),
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001 -- one bad file must not kill a run
            row = {"filename": path.name, "relpath": str(rel), "error": repr(exc)}
            print(f"  ERROR {rel}: {exc}")

        rows.append(row)

        if i % 10 == 0 or i == len(todo):
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            rate = i / (time.time() - t_start)
            eta = (len(todo) - i) / rate if rate > 0 else 0
            print(f"  {i}/{len(todo)}  ({rate:.2f} img/s, ETA {eta/60:.1f} min)",
                  flush=True)

    df = pd.DataFrame(rows)
    if args.metadata:
        meta = pd.read_csv(args.metadata)
        df = df.merge(meta, on="filename", how="left")
    df.to_csv(csv_path, index=False)

    if not args.no_excel:
        ok = df[df["error"].isna()] if "error" in df.columns else df
        feature_cols = [c for c in ok.columns
                        if c.startswith(("sv1_", "sv2_", "sv3_", "bg_"))]
        records = ok[["filename"] + feature_cols].to_dict("records")
        if records:
            (out_dir / "results.xlsx").write_bytes(build_excel_workbook(records))

    (out_dir / "run_config.json").write_text(json.dumps({
        "args": vars(args),
        "environment": environment(),
        "pipeline_config": cfg.as_dict(),
        "n_images": len(df),
        "n_errors": int(df["error"].notna().sum()) if "error" in df.columns else 0,
    }, indent=2, default=str))

    n_err = int(df["error"].notna().sum()) if "error" in df.columns else 0
    print(f"\nDone: {len(df)} row(s), {n_err} error(s) -> {out_dir}")


if __name__ == "__main__":
    main()
