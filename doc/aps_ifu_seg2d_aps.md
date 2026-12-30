# IFU seg2d on the APS white-light image (`aps_ifu_collapse.py`)

## 1. What changed

`seg2d_white_src = APS` builds the detection image from the spectra APSOB delivers (sensitivity function, sky
subtraction, gap masks), full wavelength range of both arms, instead of the CPS `COLLAPSE3` (a sum of counts).

- One weight per wavelength: channel width over the median variance of the field in that channel. A voxel's own
  variance is not used (it would give every spaxel its own bandpass).
- The arms are read with `join_arms=False, normalize_ivar=False`: APSOB otherwise rescales each arm's inverse
  variance, which would distort the weights.
- Image values are mean flux density per fibre beam, 1e-18 erg/(s cm2 A), as in CPS cubes. `APSOB` gives cube
  spaxels as flux per spaxel; the factor it applied is divided out again (`load_arms`). Positions are on the
  corrected grid (`aps_cube_corrections.file_header`, card `APSWCSFX`). A spaxel with less than
  half of the total weight valid is blank.
- Products: `<head>_white.fits` (as before) and `<head>_white_maps.fits` (`ERROR`, `COVERAGE`). The error map is
  diagonal and is NOT the detection noise: in empty sky the scatter does not average down with wavelength. SEP keeps
  measuring its noise from the image.
- A failure to build the image stops the run; there is no silent fallback to the CPS image.

## 2. Threshold

The local contrast ([aps_ifu_contrast.md](aps_ifu_contrast.md)), used for LIFU fields since version 2.1, takes its thresholds from the
noise of the field. What follows holds for the SEP pass with ellipses, which is used where the local contrast is not possible.

When `seg2d_ext_thresh` is `None` the threshold is 2.5 (argument `seg2d_aps_thresh` of `ifu_worker_prepare`; no setting).

It applies to cubes with full coverage (footprint fill >= 0.9, i.e. dithered). Gappy cubes (fill about 0.55,
undithered) are always calibrated per image, as before. A number in
`seg2d_ext_thresh` overrides both. `SEG2D_SUMMARY` records `thresh_rule` and `white_fill`. The minimum area is still
estimated from the image; in fixed mode the calibration messages of that estimate do not set the threshold.

The shipped LIFU settings use `APS`.

## 3. Evidence

Development fields (24 LIFU cubes): at the same threshold the CPS and APS images give the same numbers of matched and
unmatched detections. With per-image calibration APS gave more unmatched ones; a fixed 2.5 removed that.

### 3.1 Held-out check (criteria written before the data were read; run once)

Fields: the 83 cubes of the held-out side of the development/test split. "Matched" = a Legacy or Pan-STARRS or Gaia
source within 2.5 arcsec. Recovery = fraction of artificial sources (added to the images) found.

Criteria on full-coverage cubes, APS with 2.5 against today's CPS with calibration: unmatched <= 1.10 x, matched
>= 0.95 x, recovery >= today - 0.03.

| 55 full-coverage cubes | matched | unmatched | recovery |
|---|---|---|---|
| today (CPS, calibrated) | 262 | 120 | 0.584 |
| APS, fixed 2.5 | 270 | 125 | 0.589 |
| APS, calibrated (not a criterion) | 281 | 118 | - |

All three criteria pass. **Note:** on these fields APS with calibration was slightly better than with 2.5, so the
advantage of the fixed value seen on development fields did not repeat. What the fixed value buys is that the
threshold no longer depends on a per-image calibration (which failed in 25 of 83 CPS runs). The value was not
re-tuned on these fields.

28 gappy cubes: today 340 / 363, recovery 0.650; APS calibrated 345 / 372, recovery 0.692.

## 4. Limits

- About a third of detections on full cubes, and half on gappy ones, have no catalogue counterpart (catalogues do not
  list nebular knots).
- A trail in a single exposure can survive the cube stacking and appear as a column of detections.
- The source-detection figure draws SEP ellipses.
