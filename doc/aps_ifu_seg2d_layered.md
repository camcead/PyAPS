# Layered 2D segmentation of IFU images (`aps_ifu_layered`, in development)

One path for a field with one large galaxy and for a field with many objects. Switched on with
`seg2d_mode = layered` (it needs `seg2d_white_src = APS`); the default stays today's single SEP pass until the
layered path has passed its test.

Outputs beside the usual patch table (whose format does not change) and segmentation map:
`<head>_seg2d_layers.fits` (per target: `kind` large or compact, isophotal radius, lower-limit flag, parent
target, velocity class, RA and Dec) and `<head>_seg2d_noise.fits` (the scaled noise images and the source mask used
for the threshold). For a large object the patch-table axes are the isophotal diameter; `aps_ifu_ExGal` reads the
sidecar and leaves such a row's aperture as it is (its times-3 rule is for moment sizes). A row is recognised by
place and major axis, not by its id, which changes when rows are split by class.

All values are flux per fibre beam: the factor `APSOB` puts on cube spaxels (flux per spaxel,
`aps_cube_corrections`) is divided out on loading, and positions are on the corrected grid.

1. **Large objects first.** The 5500-7000 A image is smoothed (sigma 2") and searched at the surface
   brightness of 24 mag/arcsec2. Each object found is sized on the elliptical isophote (`aps_ifu_size`):
   the radius where the median of elliptical rings drops below that level (two rings in a row, each with data
   over at least a quarter of it). No sky is subtracted inside the field; if the data end first, the radius is
   a lower limit and is flagged. A candidate on a confirmed star
   is not treated as a galaxy.
2. **Their light is removed** with the clipped median of elliptical rings (one centre, axis ratio and angle
   per object).
3. **Compact objects are searched on what is left** with SEP and deblending. Where a large object's model is
   brighter than 3 noise units, the median of what is left over 9" is taken off and the small-scale scatter around
   that median is added to the noise, so that the texture of a disc does not become many sources. (Before, the
   scatter of each elliptical ring was added: with an ellipse that does not fit, that is the galaxy's own
   brightness, 17 to 38 times the noise on three tuning fields, and real sources inside and around galaxies were
   hidden. Bounding the local measure by a fraction of the model was tried too and gave more unexplained
   detections.) The large object's own centre is not reported a second time.
4. **Membership by velocity** (`aps_ifu_membership`). A detection on a large object: its spectrum minus that of
   a ring around it, cross-correlated with the ring's (so rotation does not matter); one outside: against the
   centre of the nearest large object. `same` (at most 150 km/s, clear peak) = linked; `different` (more than
   600 km/s) = an object of its own; otherwise `unknown`. A label only: no aperture changes, every detection
   keeps its own spectrum. In the sidecar: `parent_id` (position), `velocity_class`, `dv_kms`, `ccf_peak`.
5. **Threshold from a stated false-detection rate:** the lowest threshold whose mean count on noise-only
   images of the same field is at most the rate (`calibrate_threshold`); the fixed value stays available.

SEP is called with plain convolution (`filter_type='conv'`): its matched filter assumes white noise, and
noise on the fibre scale is correlated over several pixels.

**Noise images** (`aps_ifu_noise`): no per-exposure cubes exist, so the object fibres of the single exposures
are collapsed like the white image and placed on the cube grid with the fibre-to-spaxel overlap weights, all
together, half of the exposures with a minus sign, after the white image at its own position is taken off each
fibre. A noise image so covers the same area as the cube.

Left out when noise is judged: every detection (large objects included) and all light above 3 noise units (the
wings of a source do not cancel between dithered exposures). Each noise image is scaled so that its small-scale
scatter equals that of the white image where the white image has the least large-scale light (the faintest 30 %;
4" Gaussian taken off both). A plain scatter over everything outside the detections counts galaxy and nebula
light as noise: it put the threshold at 8 to 10 noise units on several tuning fields.

A compact detection needs a quarter of a resolution element (the disc of the image FWHM) where a threshold that keeps the
false detections can be calibrated for that area on the noise images; the threshold is then higher. Else, and with a
fixed threshold, it needs one resolution element. Where less than a quarter
of the field is free of sources, or no threshold up to 10 gives few enough false detections, the threshold is
4 noise units (about the value the blank tuning fields give for 0.5 false per field), the noise is that of the
faint part of the image, and the output says `blank-field threshold`. Such a field has no usable noise image: its
false-detection rate is not measurable.

A field without two usable exposures takes the threshold from the sign-inverted image, but not below 4 noise units.

## Tuning results (20 dev fields, none from the test set, 27 Dec 2026)

Compared with `dev` at 8c8a557 (CPS white image), catalogue objects pooled over the fields. Gaia stars were not
given to either run.

| | layered | before |
|---|---|---|
| catalogue objects found (brighter than the field's depth) | 62 of 90 | 50 of 90 |
| close pairs resolved | 9 of 34 | 10 of 34 |
| objects split | 1 | 3 |
| detections without a catalogue counterpart | 42 | 311 |
| unexplained detections inside large galaxies | 4 | 287 |

- A source at the field's 10-sigma depth, put into the image at a free place, is found 278 times of 324 (86 %):
  97-100 % on fields without a large galaxy, 28-85 % where a galaxy or its halo fills much of the field.
- Sizes against the atlas (3 galaxies only): one measured within 25 %; the other two are larger than the field
  and come out as flagged lower limits.
- Thresholds from exposure differences: at most 0.5 false per field on the noise images.
- Single-exposure fields use the inverted image (not below 4 noise units). This method is weak.
- Where a galaxy fills the field or a nebula covers it, the noise images hold source light: the false-detection
  rate cannot be measured there.
- Velocity classes, on the galaxy's own spectrum faded, shifted and with added noise (five fields): velocities
  recovered to a few km/s, no wrong class, none of 200 noise-only spectra linked. Optimistic, because the clump
  and its reference have the same spectral shape.
- Tried and not kept, on the same fields: smoothing the search image; a noise term proportional to the galaxy
  model; a local background (15" or 25" median) in the search, which finds more put-in sources but fewer
  catalogue objects (56 and 59 of 90).

Tests: `tests/test_ifu_layered.py`, `tests/test_ifu_size.py`, `tests/test_ifu_noise.py` (synthetic data).
