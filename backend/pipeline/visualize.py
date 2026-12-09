"""
Builds the single combined figure the frontend shows when a person
clicks a result: original, segmentation contours, and Gram
classification contours (colored by vote outcome), laid out side by
side with labels in one PNG -- the same 3-panel layout used by the
standalone batch scripts, just rendered with PIL instead of
matplotlib so it can run headless inside the API request.
"""
import base64
import io

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLOR_SEG = (0, 220, 200)
COLOR_GRAM_POS = (150, 100, 220)
COLOR_GRAM_NEG = (230, 110, 130)
COLOR_UNCLEAR = (140, 140, 140)

_GRAM_COLOR_MAP = {
    "gram_positive": COLOR_GRAM_POS,
    "gram_negative": COLOR_GRAM_NEG,
    "unclear": COLOR_UNCLEAR,
}

_PANEL_GAP = 12
_LABEL_HEIGHT = 28
_BACKGROUND = (245, 245, 245)
_LABEL_COLOR = (30, 30, 30)

# Scale bar. A micrograph published without one is incomplete, and the
# calibration is known, so the figure draws it rather than leaving it to
# be added by hand afterwards. The bar length is chosen from this list as
# the longest that stays under a quarter of the panel width, so it stays
# a round number at any magnification or crop.
_BAR_CHOICES_UM = (1, 2, 5, 10, 20, 50, 100, 200, 500)
_BAR_MAX_FRACTION = 0.25
_BAR_COLOR = (0, 0, 0)
_BAR_HALO = (255, 255, 255)


_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "DejaVuSans.ttf",
)


def _font_has_micro(font):
    """True only if this face actually draws U+00B5 rather than a box."""
    try:
        probe = Image.new("L", (48, 48), 0)
        ImageDraw.Draw(probe).text((4, 4), "\u00b5", font=font, fill=255)
        missing = Image.new("L", (48, 48), 0)
        ImageDraw.Draw(missing).text((4, 4), "\ufffd", font=font, fill=255)
        a, b = np.array(probe), np.array(missing)
        return a.sum() > 0 and not np.array_equal(a, b)
    except Exception:
        return False


def _label_font(size):
    """
    A TrueType face that can draw the micro sign, or None.

    Returning None matters: the slim container this service runs in has
    no system fonts, and PIL's bundled fallback draws U+00B5 as a tofu
    box. A figure captioned "20 [box] m" is worse than one drawn by the
    fallback path below, so we detect the condition instead of trusting
    that a font was found.
    """
    for path in _FONT_CANDIDATES:
        try:
            font = ImageFont.truetype(path, size)
        except OSError:
            continue
        if _font_has_micro(font):
            return font
    return None


def _draw_label_no_font(img, text_value, cx, baseline_y, h, halo, ink):
    """
    Draws "<n> um" with OpenCV's built-in Hershey face and converts the
    u into a micro sign by adding its descender stroke.

    OpenCV ships no Unicode glyphs, so this is how the label stays
    correct when no suitable font file exists on the machine.
    """
    scale = max(0.45, h / 1100.0)
    thick = 1 if h < 900 else 2
    f = cv2.FONT_HERSHEY_DUPLEX
    head, tail = f"{text_value:g} ", "um"
    (hw, _), _ = cv2.getTextSize(head, f, scale, thick)
    (tw, th), _ = cv2.getTextSize(head + tail, f, scale, thick)
    x0, y0 = int(cx - tw / 2), int(baseline_y)
    for color, t in ((halo, thick + 3), (ink, thick)):
        cv2.putText(img, head + tail, (x0, y0), f, scale, color, t, cv2.LINE_AA)
    # Descender on the left stem of the u, which makes it a mu.
    (uw, _), _ = cv2.getTextSize("u", f, scale, thick)
    sx = x0 + hw + max(1, int(uw * 0.08))
    for color, t in ((halo, thick + 3), (ink, thick)):
        cv2.line(img, (sx, y0 - int(th * 0.62)), (sx, y0 + int(th * 0.42)), color, t, cv2.LINE_AA)
    return img


def _nice_bar_length(pixel_size_um, panel_width_px):
    """Longest round length that fits within a quarter of the panel."""
    budget_um = panel_width_px * pixel_size_um * _BAR_MAX_FRACTION
    fits = [v for v in _BAR_CHOICES_UM if v <= budget_um]
    return fits[-1] if fits else None


def draw_scale_bar(img_rgb, pixel_size_um):
    """
    Burns a scale bar into the bottom-right of a copy of img_rgb.

    pixel_size_um must be the size of a pixel IN THIS IMAGE. When the
    pipeline has downscaled the image for segmentation, that is the
    effective pixel size, not the source one -- passing the source value
    here would overstate the bar by the resize factor.
    """
    if not pixel_size_um or pixel_size_um <= 0:
        return img_rgb
    out = img_rgb.copy()
    h, w = out.shape[:2]
    length_um = _nice_bar_length(pixel_size_um, w)
    if length_um is None:
        return out

    bar_px = int(round(length_um / pixel_size_um))
    thick = max(3, int(round(h * 0.006)))
    margin = max(12, int(round(w * 0.025)))
    x1, y1 = w - margin, h - margin
    x0, y0 = x1 - bar_px, y1 - thick

    # White halo first so the bar reads on a dark or a light field.
    cv2.rectangle(out, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), _BAR_HALO, -1)
    cv2.rectangle(out, (x0, y0), (x1, y1), _BAR_COLOR, -1)

    gap0 = max(6, thick * 2)
    cx0 = x1 - bar_px // 2
    font = _label_font(max(11, int(round(h * 0.022))))
    if font is None:
        return _draw_label_no_font(out, length_um, cx0, y0 - gap0, h, _BAR_HALO, _BAR_COLOR)

    text = f"{length_um:g} \u00b5m"
    pil = Image.fromarray(out)
    d = ImageDraw.Draw(pil)
    gap = max(6, thick * 2)
    cx = x1 - bar_px // 2
    stroke = max(2, thick // 2)
    try:
        # "md" puts the descender bottom on the given y, so the gap above
        # the bar is the same whatever glyphs the label happens to use.
        d.text((cx, y0 - gap), text, font=font, fill=_BAR_COLOR, anchor="md",
               stroke_width=stroke, stroke_fill=_BAR_HALO)
    except (ValueError, AttributeError):
        # Bitmap fallback font does not support anchors.
        tb = d.textbbox((0, 0), text, font=font)
        d.text((cx - (tb[2] - tb[0]) // 2, y0 - gap - (tb[3] - tb[1])), text,
               font=font, fill=_BAR_COLOR, stroke_width=stroke, stroke_fill=_BAR_HALO)
    return np.array(pil)


def draw_contours(img_rgb, masks, valid_regions, labels_dict=None, color=COLOR_SEG):
    """
    Draws one contour per valid region on a copy of img_rgb.
    If labels_dict (region.label -> gram classification string) is
    given, each contour is colored by its Gram classification instead
    of the flat `color`.
    """
    overlay = img_rgb.copy()
    for region in valid_regions:
        cell_mask = (masks == region.label).astype(np.uint8)
        contours, _ = cv2.findContours(cell_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if labels_dict is not None:
            line_color = _GRAM_COLOR_MAP.get(labels_dict.get(region.label), COLOR_UNCLEAR)
        else:
            line_color = color
        cv2.drawContours(overlay, contours, -1, line_color, 1)
    return overlay


def build_combined_figure(img_rgb, masks, valid_regions, cell_labels,
                          pixel_size_um=None):
    """
    Renders Original | Segmentation | Gram Classification as one
    labeled, side-by-side PNG and returns it as a base64 data URL.

    pixel_size_um is the EFFECTIVE pixel size of img_rgb as passed in.
    When given, a scale bar is drawn on each panel; when omitted the
    figure is produced without one, as before.
    """
    seg_overlay = draw_contours(img_rgb, masks, valid_regions)
    gram_overlay = draw_contours(img_rgb, masks, valid_regions, labels_dict=cell_labels)
    if pixel_size_um:
        img_rgb = draw_scale_bar(img_rgb, pixel_size_um)
        seg_overlay = draw_scale_bar(seg_overlay, pixel_size_um)
        gram_overlay = draw_scale_bar(gram_overlay, pixel_size_um)

    panels = [
        ("Original", img_rgb),
        ("Segmentation (Omnipose)", seg_overlay),
        ("Gram Classification", gram_overlay),
    ]

    h, w = img_rgb.shape[:2]
    canvas_w = w * len(panels) + _PANEL_GAP * (len(panels) - 1)
    canvas_h = h + _LABEL_HEIGHT

    canvas = Image.new("RGB", (canvas_w, canvas_h), _BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for i, (label, panel_img) in enumerate(panels):
        x = i * (w + _PANEL_GAP)
        canvas.paste(Image.fromarray(panel_img.astype(np.uint8)), (x, _LABEL_HEIGHT))
        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        draw.text((x + max(0, (w - text_w) // 2), 6), label, fill=_LABEL_COLOR, font=font)

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
