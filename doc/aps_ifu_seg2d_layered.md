# Layered 2D segmentation of IFU images (`aps_ifu_layered`, in development)

One path for a field with one large galaxy and for a field with many objects. Not the default: today's single
SEP pass stays until the layered path has passed its test.

1. **Large objects first.** The 5500-7000 A image is smoothed (sigma 2") and searched at the surface
   brightness of 24 mag/arcsec2. Each object found is sized on the elliptical isophote (`aps_ifu_size`):
   the radius where the median of elliptical rings drops below that level. No sky is subtracted inside the
   field; if the data end first, the radius is a lower limit and is flagged. A candidate on a confirmed star
   is not treated as a galaxy.
2. **Their light is removed** with the clipped median of elliptical rings (one centre, axis ratio and angle
   per object).
3. **Compact objects are searched on what is left** with SEP and deblending. Inside a large object the noise
   is the structure left in its rings, so that the texture of a disc does not become many sources. The large
   object's own centre is not reported a second time.
4. **Membership by velocity** (separate module, not written yet).
5. **Threshold from a stated false-detection rate:** the lowest threshold whose mean count on noise-only
   images of the same field is at most the rate (`calibrate_threshold`); the fixed value stays available.

SEP is called with plain convolution (`filter_type='conv'`): its matched filter assumes white noise, and
noise on the fibre scale is correlated over several pixels.

**Noise images** (`aps_ifu_noise`): no per-exposure cubes exist, so each single exposure's object fibres are
collapsed like the white image and placed on the cube grid with the fibre-to-spaxel overlap weights. One
exposure minus the mean of the others removes what is on the sky; each difference image is scaled to the
scatter of the white image where that has no source (this gridding is not the one of the cube).

Tests: `tests/test_ifu_layered.py`, `tests/test_ifu_size.py`, `tests/test_ifu_noise.py` (synthetic data).
