# Pixel calibration

**Current value: 0.031847 µm/pixel at 100× (config `2026-10a`).**
Previous value: 0.040 µm/pixel (config `2026-09e` and earlier). Every length
exported under the old value is 25.6% too large; every area is 57.8% too large.

## What was wrong

The old value was not measured at 100×. A stage micrometer was imaged at 5×,
the pixel size computed there, and the result transferred to 100× by the
objectives' nominal ratio of 20:1. The flexible ruler available could not be
resolved usefully at 100×, which is why the transfer was used.

Transferred calibration carries every error in the chain: the ruler's own
graduations, the nominal rather than actual magnification ratio, and any
difference in tube length or camera coupling between the two settings.

The error showed up as a biologically impossible result. *E. coli* short-axis
width came out at 0.88 µm. The accepted range is 0.4–0.7 µm, and 0.88 µm is
outside it by a wide margin — not a borderline disagreement that could be
explained by growth conditions.

## What replaced it

The camera software burns a scale bar into the image at the magnification in
use. A field captured at 100× with that bar, under the same optical
configuration as the study images, gives the pixel size directly, with no
transfer step:

```
0.031847 µm/pixel
```

*E. coli* width recomputed with this value is 0.50 µm, inside the accepted
range. The hand-outlined ground truth, drawn independently of any calibration,
gives a pooled median width of 0.40 µm across 1,624 cells — consistent with the
direct calibration and not with the transferred one.

## Converting an old export

The relationship is exact, so no re-segmentation is needed:

```
ratio  = 0.031847 / 0.040 = 0.796175
length × 0.796175
area   × 0.633895
```

Descriptors that are ratios, counts, intensities or angles are unaffected.
Only quantities carrying a length or area unit change.

This was verified rather than assumed: 45 images were re-run end to end under
the new configuration and compared against the analytically rescaled values
from the old export. Maximum difference 0.000000%.

## Why not simply re-run everything

Re-running is the safer-looking option, but the analytic rescaling is exactly
equivalent and leaves an auditable trail: the old export, the ratio, and the
new export agree to machine precision on a 45-image subset. The full
recalibrated dataset in `data/measurements_363_images_recalibrated.xlsx` was
produced this way and checked against re-runs.

## Checking the configuration in use

The running service reports a configuration fingerprint. Config `2026-10a` is
`cb040e374115`. Any spreadsheet whose provenance sheet shows a different
fingerprint was produced under different parameters, and its lengths and areas
should not be pooled with current data without checking which calibration it
used.

## What is still not measured

The scale bar fixes the *scale*. It does not characterise optical distortion
across the field, which is not corrected anywhere in this pipeline. For cells
measured near the field edge this is an unquantified source of error, and the
manuscript says so.
