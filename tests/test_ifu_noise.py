"""Noise-only images from single exposures, and the size-band image (synthetic data)."""
from __future__ import annotations

import numpy as np
from astropy.io import fits

from PyAPS import aps_ifu_collapse as C
from PyAPS import aps_ifu_noise as N

SHAPE = (60, 60)


def _header():
    hdr = fits.Header()
    for key, value in (("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", 150.0), ("CRVAL2", 30.0),
                       ("CRPIX1", 30.5), ("CRPIX2", 30.5), ("CDELT1", -0.5 / 3600), ("CDELT2", 0.5 / 3600),
                       ("CUNIT1", "deg"), ("CUNIT2", "deg")):
        hdr[key] = value
    return hdr


def _fibres(offset, seed, noise=1.0):
    """A dithered fibre pattern over the grid seeing a smooth source, with noise per fibre."""
    x, y = np.meshgrid(np.arange(-14, 14, 2.6), np.arange(-14, 14, 2.6))
    x, y = x.ravel() + offset[0], y.ravel() + offset[1]                  # arcsec from the field centre
    ra = 150.0 - x / 3600.0 / np.cos(np.radians(30.0))
    dec = 30.0 + y / 3600.0
    source = 5.0 * np.exp(-(x ** 2 + y ** 2) / (2 * 8.0 ** 2))
    return ra, dec, source + noise * np.random.default_rng(seed).standard_normal(x.size)


def test_differences_cancel_the_source_and_keep_the_noise():
    hdr = _header()
    offsets = [(0.0, 0.0), (1.3, 0.7), (-0.8, 1.2)]
    gridded = [N.grid_fibres(*_fibres(o, i), hdr, SHAPE) for i, o in enumerate(offsets)]
    assert 0.5 < np.isfinite(gridded[0]).mean() < 1.0 and gridded[0].shape == SHAPE   # one exposure has gaps
    images = N.difference_images(gridded)
    assert len(images) == 3
    yy, xx = np.indices(SHAPE)
    centre = np.hypot(xx - 30, yy - 30) < 10
    for image in images:
        assert abs(np.nanmedian(image[centre])) < 1.0          # the source (5 at the centre) is gone
        assert 0.6 < np.nanstd(image) < 2.0
    assert len(N.difference_images(gridded[:2])) == 1 and N.difference_images(gridded[:1]) == []


def test_noise_images_are_scaled_to_the_white_image():
    rng = np.random.default_rng(5)
    white = 3.0 * rng.standard_normal(SHAPE)
    out = N.scale_to([rng.standard_normal(SHAPE) + 7.0], white)
    assert len(out) == 1 and abs(np.std(out[0]) - 3.0) < 0.3 and abs(np.median(out[0])) < 0.2
    assert N.scale_to([np.full(SHAPE, np.nan)], white) == []


def test_band_image_uses_only_its_wavelengths():
    wave = np.arange(5000.0, 8001.0, 100.0)
    flux = np.where((wave >= 5500) & (wave <= 7000), 2.0, 50.0) * np.ones((4, wave.size))
    arms = [(wave, flux, np.ones_like(flux))]
    assert np.allclose(C.band_image(arms).image, 2.0)
    assert C.band_image([(wave[:4], flux[:, :4], np.ones((4, 4)))]) is None


def test_fibre_positions_come_with_the_spectra_not_from_the_id(monkeypatch):
    """APS ids of single exposures are not fibre numbers (gaps): value i must keep position i."""
    wave = np.arange(5000.0, 5100.0, 1.0)
    flux = np.array([1.0, 2.0, 3.0, 4.0])[:, None] * np.ones((4, wave.size))
    arms = [(wave, flux.astype(np.float32), np.ones_like(flux, dtype=np.float32))]
    ra, dec, use = np.array([10.0, 11.0, 12.0, 13.0]), np.array([1.0, 2.0, 3.0, 4.0]), np.array(["T", "S", "T", "T"])
    monkeypatch.setattr(C, "load_arms", lambda files, fibres=False, **kw: (arms, np.array([1, 2, 7, 9]), (ra, dec, use)))
    got_ra, got_dec, value = N.exposure_fibres(["x"])
    assert list(got_ra) == [10.0, 12.0, 13.0] and list(got_dec) == [1.0, 3.0, 4.0]
    assert np.allclose(value, [1.0, 3.0, 4.0])
