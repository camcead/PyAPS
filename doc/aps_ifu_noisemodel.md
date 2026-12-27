# Noise of IFU collapsed images and cubes (`aps_ifu_noisemodel`)

Measured noise, from the spaxels of a field that hold no source. It does not use the definition of the cube
variance, so it stays valid if that definition changes. **No pipeline step calls it yet.**

## Why

| Quantity | Measured noise over the error from the pipeline |
|---|---|
| Cube, one spaxel, one channel | 0.7 (single exposure, no dithers) to 1.1 |
| Cube, narrow slice, aperture of radius 1" | 2.6 to 3.0 |
| Cube, narrow slice, aperture of radius 2" to 3" | 3.1 to 4.2 |
| Collapsed image, one spaxel | 3 to 8 |
| Collapsed image, aperture of radius 1" | 10 to 21 |
| Collapsed image, aperture of radius 3" to 5" | 13 to 35 |

Eight low-resolution LIFU fields with little or no source light (2024 to 2026), development data, December 2026.
The collapsed-image figures are after a slowly varying background (Gaussian, 6") is taken off.

- In narrow slices the excess in apertures is what shared fibres produce. It agrees with the bin-error factor
  computed from the fibre geometry (`aps_cube_corrections`: 2.4 for 8 spaxels, 3.9 for 200).
- In the collapsed image most of the excess is the same at all wavelengths, so it does not average down when
  channels are added. In one 50 A band the factor at one spaxel is only 1.2 to 2.2. The error map of a collapsed
  image is therefore not a usable noise for detection.
- A slowly varying background remains on blank sky. In some fields it is as large as the noise of one spaxel.

## Collapsed image

```python
from PyAPS import aps_ifu_noisemodel as NM

free = NM.free_pixels(white, source_mask, coverage)          # True where there is data and no source
curve = NM.image_noise(white, free, pixscale, error)         # error map optional
curve.rms_at(2.6)        # noise of the MEAN in an aperture of radius 2.6"
curve.sum_rms_at(2.6)    # noise of the SUM of its pixels
curve.factor_at(2.6)     # measured over expected from the error map
curve.background_rms     # the background that was taken off
```

`rms_at` returns NaN outside the measured radii; it never extrapolates. NaN also means too little free sky (fewer
than 200 pixels or apertures).

The same call on a noise-only image (for example differences of exposures) shows how well that image reproduces the
noise of the field at each size.

## Cube

```python
centres, k = NM.cube_noise(wave, flux, ivar, free_spaxels)   # flux, ivar (nspaxel, nwave); one arm
sigma_true = NM.channel_factor(wave, centres, k) / np.sqrt(ivar)
radii, f = NM.cube_aperture_factor(wave, flux, ivar, aps_ids, free_image, pixscale)
```

`cube_noise` works per 100 A on spaxels without sources, after each spaxel's own median of the block and the median
of all free spaxels per channel are taken off. `cube_aperture_factor` gives, per aperture radius, the factor by
which independent-spaxel errors are too small.

## Limits

- Needs source-free spaxels. A field filled by one object gives no measurement; use noise-only images there.
- Source light below the detection limit counts as noise or background.
- Apertures larger than about 5" are affected by the 6" background removal.
- High-resolution and mIFU data were not measured.
