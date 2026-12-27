# Layered 2D segmentation of IFU images (`aps_ifu_layered`, in development)

One path for a field with one large galaxy and for a field with many objects. Switched on with
`seg2d_mode = layered` (it needs `seg2d_white_src = APS`); the default stays today's single SEP pass until the
layered path has passed its test.

Outputs beside the usual patch table (whose format does not change) and segmentation map:
`<head>_seg2d_layers.fits` (per target: `kind` large or compact, isophotal radius, lower-limit flag, parent
target, velocity class) and `<head>_seg2d_noise.fits` (the scaled noise images and the source mask used for the threshold).
For a large object the patch-table axes are the isophotal diameter. Note that the times-3 rule of
`aps_ifu_ExGal` still applies downstream and must go before this mode is used for extraction.

1. **Large objects first.** The 5500-7000 A image is smoothed (sigma 2") and searched at the surface
   brightness of 24 mag/arcsec2. Each object found is sized on the elliptical isophote (`aps_ifu_size`):
   the radius where the median of elliptical rings drops below that level (two rings in a row, each with data
   over at least a quarter of it). No sky is subtracted inside the field; if the data end first, the radius is
   a lower limit and is flagged. A candidate on a confirmed star
   is not treated as a galaxy.
2. **Their light is removed** with the clipped median of elliptical rings (one centre, axis ratio and angle
   per object).
3. **Compact objects are searched on what is left** with SEP and deblending. Inside a large object the noise
   is the structure left in its rings, so that the texture of a disc does not become many sources. The large
   object's own centre is not reported a second time.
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

A detection must cover at least one resolution element (the disc of the image FWHM). Where less than a quarter
of the field is free of sources, or no threshold up to 10 gives few enough false detections, the threshold is
4 noise units (about the value the blank tuning fields give for 0.5 false per field), the noise is that of the
faint part of the image, and the output says `blank-field threshold`.

Tests: `tests/test_ifu_layered.py`, `tests/test_ifu_size.py`, `tests/test_ifu_noise.py` (synthetic data).
