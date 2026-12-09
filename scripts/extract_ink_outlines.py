#!/usr/bin/env python3
"""Turn hand-drawn outlines in a PowerPoint deck into ground-truth polygons.

The ground truth for the pixel-level benchmark is drawn by hand, one closed
outline per cell, on top of the micrograph. PowerPoint is what was available;
this script recovers the strokes and writes them in source-image pixel
coordinates, which is what ``/benchmark`` expects.

Three things in the file format have to be handled, and getting any of them
wrong produces outlines that look plausible but sit in the wrong place or have
the wrong size.

1.  Pen strokes are stored as InkML (``ppt/ink/inkN.xml``), referenced from the
    slide by ``<p:contentPart>``. The trace text uses the InkML difference
    encoding: a value may carry no prefix, ``!`` (explicit), ``'`` (first
    difference) or ``"`` (second difference), and the prefix persists for that
    channel until changed. ``decode_trace`` reconstructs absolute positions.

2.  The InkML coordinates are stroke-local. Absolute position comes from the
    bounding box of the ``<p:pic>`` fallback that PowerPoint writes beside each
    content part, in slide EMU. One content part can hold several traces, so
    the offset is computed once per part, over all of its traces together.

3.  The micrograph usually sits inside a scaled ``<p:grpSp>`` while the ink
    sits at slide level. Both transforms must be composed, or every outline
    comes out scaled by the group factor (one half, in the decks used here)
    and shifted. ``slide_transform`` returns the pixels-per-EMU mapping.

Two filters are applied, and both are reported rather than silent.

*   Strokes whose centroid falls outside the image frame are dropped.
    PowerPoint displaces a block of ink on some decks; the displacement is
    constant within a deck but could not be inverted reliably, so those
    strokes are discarded rather than moved into place.
*   Strokes enclosing no stained object are dropped. The test is the mean
    stain intensity inside the outline minus the mean in a surrounding
    annulus, which is near zero for an outline over bare background. This
    removes displaced strokes that happen to land inside the frame.

Usage
-----
    python extract_ink_outlines.py DECK.pptx --species "E. coli" -o masks.json
    python extract_ink_outlines.py DECK.pptx --overlays out/   # visual check

The output is the JSON that ``POST /benchmark`` takes as its ``masks`` file:
a list of ``{species, image, width, height, n_polygons, note, polygons}``,
where each polygon is a list of ``[x, y]`` in source-image pixels.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import zipfile

import cv2
import numpy as np
from PIL import Image

EMU_PER_INK_UNIT = 360.0   # InkML channel resolution is 1000 units per cm; 1 cm = 360000 EMU
MIN_POLYGON_AREA_PX = 40
MIN_STROKE_POINTS = 6
STAIN_CONTRAST_MIN = 0.05
MAX_POLYGON_VERTICES = 120

_TOKEN = re.compile(r"([!'\"]?)(-?\d+)")
_XFRM = re.compile(
    r'<a:off x="(-?\d+)" y="(-?\d+)"\s*/>\s*<a:ext cx="(\d+)" cy="(\d+)"'
)
_GROUP = re.compile(
    r'<a:off x="(-?\d+)" y="(-?\d+)"\s*/>\s*<a:ext cx="(\d+)" cy="(\d+)"\s*/>'
    r'\s*<a:chOff x="(-?\d+)" y="(-?\d+)"\s*/>\s*<a:chExt cx="(\d+)" cy="(\d+)"'
)


def decode_trace(text: str, n_channels: int = 3):
    """Decode one InkML <trace> into a list of (x, y) in ink units."""
    points = []
    mode = ["explicit"] * n_channels
    value = [0] * n_channels
    delta = [0] * n_channels
    first = True
    for group in text.strip().split(","):
        tokens = _TOKEN.findall(group)
        if not tokens:
            continue
        for i, (prefix, number) in enumerate(tokens[:n_channels]):
            n = int(number)
            if prefix == "!":
                mode[i] = "explicit"
            elif prefix == "'":
                mode[i] = "first"
            elif prefix == '"':
                mode[i] = "second"
            if first or mode[i] == "explicit":
                delta[i] = 0 if first else n - value[i]
                value[i] = n
            elif mode[i] == "first":
                delta[i] = n
                value[i] += n
            else:
                delta[i] += n
                value[i] += delta[i]
        first = False
        points.append((value[0], value[1]))
    return points


def _nested_spans(tag: str, xml: str):
    """Byte spans of every <tag>...</tag>, nesting respected."""
    spans, i = [], 0
    open_t, close_t = f"<{tag}>", f"</{tag}>"
    while True:
        start = xml.find(open_t, i)
        if start < 0:
            return spans
        depth, j = 0, start
        while True:
            nxt_open = xml.find(open_t, j + 1)
            nxt_close = xml.find(close_t, j + 1)
            if nxt_close < 0:
                return spans
            if 0 <= nxt_open < nxt_close:
                depth += 1
                j = nxt_open
            else:
                if depth == 0:
                    break
                depth -= 1
                j = nxt_close
        spans.append((start, nxt_close + len(close_t)))
        i = nxt_close + 1


def slide_transform(xml: str, picture_offset: int, bg_off, bg_ext, size):
    """EMU -> source pixel mapping for the micrograph on one slide.

    Returns (kx, ky, tx, ty) such that  px = (emu_x - tx) / kx.
    """
    sx = sy = 1.0
    gx = gy = cox = coy = 0.0
    for a, b in _nested_spans("p:grpSp", xml):
        if a < picture_offset < b:
            g = _GROUP.search(xml[a:b])
            if g:
                ox, oy, ex, ey, chx, chy, cex, cey = map(int, g.groups())
                sx, sy, gx, gy, cox, coy = ex / cex, ey / cey, ox, oy, chx, chy
    w, h = size
    return (
        (bg_ext[0] / w) * sx,
        (bg_ext[1] / h) * sy,
        gx + (bg_off[0] - cox) * sx,
        gy + (bg_off[1] - coy) * sy,
    )


def stain_map(image_rgb):
    """Stain intensity, background flattened and scaled to roughly 0..1."""
    grey = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    background = cv2.medianBlur(grey.astype(np.uint8), 101).astype(np.float32)
    d = np.clip(background - grey, 0, None)
    return d / max(np.percentile(d, 99.5), 1e-6)


def stain_contrast(stain, polygon, shape, pad=12):
    """Mean stain inside the outline minus mean stain in a ring around it."""
    h, w = shape
    c = np.round(np.asarray(polygon)).astype(np.int32)
    x0, y0 = max(c[:, 0].min() - pad, 0), max(c[:, 1].min() - pad, 0)
    x1, y1 = min(c[:, 0].max() + pad + 1, w), min(c[:, 1].max() + pad + 1, h)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    sub = stain[y0:y1, x0:x1]
    inside = np.zeros(sub.shape, np.uint8)
    cv2.fillPoly(inside, [c - [x0, y0]], 1)
    big = cv2.dilate(inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1,) * 2))
    near = cv2.dilate(inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    ring = (big - near) > 0
    if inside.sum() < 5 or ring.sum() < 20:
        return None
    return float(sub[inside > 0].mean() - sub[ring].mean())


class Deck:
    """One PowerPoint deck: slides, their micrographs and their ink strokes."""

    def __init__(self, pptx_path, work_dir, label_pattern=r"^H\d_[ES]\d"):
        if not os.path.isdir(work_dir):
            with zipfile.ZipFile(pptx_path) as z:
                z.extractall(work_dir)
        self.root = os.path.join(work_dir, "ppt")
        self.slides = {}
        self._ink_cache = {}
        slide_dir = os.path.join(self.root, "slides")
        for name in sorted(os.listdir(slide_dir)):
            if not name.endswith(".xml"):
                continue
            number = int(re.findall(r"\d+", name)[0])
            xml = open(os.path.join(slide_dir, name), encoding="utf8").read()
            rels = {
                m.group(1): m.group(2)
                for m in re.finditer(
                    r'Id="([^"]+)"[^>]*Target="([^"]+)"',
                    open(os.path.join(slide_dir, "_rels", name + ".rels"), encoding="utf8").read(),
                )
            }
            background, picture_offset = None, -1
            for m in re.finditer(r"<p:(sp|pic)>(.*?)</p:\1>", xml, re.S):
                body = m.group(2)
                blip = re.search(r'<a:blip[^>]*r:embed="([^"]+)"', body)
                xfrm = _XFRM.search(body)
                if blip and xfrm and int(xfrm.group(3)) > 2_000_000:
                    background = dict(
                        off=(int(xfrm.group(1)), int(xfrm.group(2))),
                        ext=(int(xfrm.group(3)), int(xfrm.group(4))),
                        path=os.path.normpath(os.path.join(slide_dir, rels[blip.group(1)])),
                    )
                    picture_offset = m.start() + body.find("<a:blip")
            if background is None:
                continue
            size = Image.open(background["path"]).size
            label = next(
                (t.strip() for t in re.findall(r"<a:t>([^<]*)</a:t>", xml)
                 if re.match(label_pattern, t.strip())),
                None,
            )
            strokes = []
            for m in re.finditer(r"<mc:AlternateContent.*?</mc:AlternateContent>", xml, re.S):
                body = m.group(0)
                part = re.search(r'<p:contentPart[^>]*r:id="([^"]+)"', body)
                xfrm = _XFRM.search(body)
                if part and xfrm:
                    strokes.append((
                        os.path.normpath(os.path.join(slide_dir, rels[part.group(1)])),
                        tuple(map(int, xfrm.groups())),
                    ))
            self.slides[number] = dict(
                name=label,
                image_path=background["path"],
                size=size,
                transform=slide_transform(xml, picture_offset,
                                          background["off"], background["ext"], size),
                strokes=strokes,
                notes=" | ".join(t.strip() for t in re.findall(r"<a:t>([^<]*)</a:t>", xml)
                                 if t.strip())[:220],
            )

    def _traces(self, path):
        if path not in self._ink_cache:
            xml = open(path, encoding="utf8").read()
            self._ink_cache[path] = [
                decode_trace(m.group(1))
                for m in re.finditer(r"<inkml:trace[^>]*>(.*?)</inkml:trace>", xml, re.S)
            ]
        return self._ink_cache[path]

    def polygons(self, number):
        """All pen strokes of one slide, in source-image pixel coordinates."""
        slide = self.slides[number]
        kx, ky, tx, ty = slide["transform"]
        out = []
        for ink_path, bbox in slide["strokes"]:
            traces = [np.array(t, float) * EMU_PER_INK_UNIT
                      for t in self._traces(ink_path) if len(t) >= MIN_STROKE_POINTS]
            if not traces:
                continue
            # One offset for the whole content part: the fallback bbox covers all its traces.
            origin = np.min(np.vstack(traces), axis=0)
            shift = np.array([bbox[0] + 180.0, bbox[1] + 180.0]) - origin
            for trace in traces:
                emu = trace + shift
                out.append(np.column_stack([(emu[:, 0] - tx) / kx, (emu[:, 1] - ty) / ky]))
        return out


def extract(deck: Deck, species: str, overlay_dir=None, verbose=True):
    entries, report = [], []
    for number in sorted(deck.slides):
        slide = deck.slides[number]
        if not slide["name"]:
            continue
        w, h = slide["size"]
        image = np.array(Image.open(slide["image_path"]).convert("RGB"))
        stain = stain_map(image)
        kept, n_outside, n_small, n_empty = [], 0, 0, 0
        for poly in deck.polygons(number):
            if not (0 <= poly[:, 0].mean() < w and 0 <= poly[:, 1].mean() < h):
                n_outside += 1
                continue
            c = np.round(poly).astype(np.int32)
            if len(c) < 5 or abs(cv2.contourArea(c)) < MIN_POLYGON_AREA_PX:
                n_small += 1
                continue
            contrast = stain_contrast(stain, poly, (h, w))
            if contrast is None or contrast <= STAIN_CONTRAST_MIN:
                n_empty += 1
                continue
            poly = poly.copy()
            poly[:, 0] = np.clip(poly[:, 0], 0, w - 1)
            poly[:, 1] = np.clip(poly[:, 1], 0, h - 1)
            step = max(1, len(poly) // MAX_POLYGON_VERTICES)
            kept.append(np.round(poly[::step], 1))
        entries.append(dict(
            species=species, image=slide["name"], width=w, height=h,
            n_polygons=len(kept),
            note=(slide["notes"] + " | verified: outline encloses a stained object")[:300],
            polygons=[[[float(x), float(y)] for x, y in p] for p in kept],
        ))
        report.append((slide["name"], len(kept), n_outside, n_small, n_empty))
        if verbose:
            print(f"{slide['name']:>14}  kept {len(kept):4d}   "
                  f"dropped: outside frame {n_outside:4d}, too small {n_small:3d}, "
                  f"no stained object {n_empty:4d}")
        if overlay_dir:
            os.makedirs(overlay_dir, exist_ok=True)
            shown = cv2.cvtColor(
                np.clip(255 * (1 - 0.9 * stain), 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
            for p in kept:
                cv2.polylines(shown, [np.round(p).astype(np.int32)], True, (0, 160, 0), 2)
            Image.fromarray(shown).save(
                os.path.join(overlay_dir, f"{slide['name']}_outlines.jpg"), quality=85)
    if verbose:
        total = sum(r[1] for r in report)
        drawn = total + sum(r[2] + r[3] + r[4] for r in report)
        print(f"\n{total} outlines kept of {drawn} strokes drawn "
              f"({100 * total / max(drawn, 1):.0f}%)")
    return entries


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pptx", help="deck holding the hand-drawn outlines")
    ap.add_argument("-o", "--out", default="hand_masks.json", help="output JSON")
    ap.add_argument("--species", default="E. coli", help='species label written into the JSON')
    ap.add_argument("--merge", help="existing JSON whose other species are carried over")
    ap.add_argument("--overlays", help="directory for per-image overlay JPEGs")
    ap.add_argument("--work", default=".pptx_unpacked", help="where the deck is unpacked")
    args = ap.parse_args()

    deck = Deck(args.pptx, args.work)
    entries = extract(deck, args.species, args.overlays)
    if args.merge:
        existing = json.load(open(args.merge))
        entries += [e for e in existing if e.get("species") != args.species]
    json.dump(entries, open(args.out, "w"))
    print(f"wrote {args.out}: {len(entries)} images, "
          f"{sum(e['n_polygons'] for e in entries)} outlines")


if __name__ == "__main__":
    main()
