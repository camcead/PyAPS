"""Noise-only images from single exposures, and the size-band image (synthetic data)."""
from __future__ import annotations

import numpy as np
import pytest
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


def test_signed_images_cancel_the_source_and_cover_the_cube_area():
    hdr = _header()
    offsets = [(0.0, 0.0), (1.3, 0.7), (-0.8, 1.2)]
    exposures = [_fibres(o, i) for i, o in enumerate(offsets)]
    yy, xx = np.indices(SHAPE)
    reference = 5.0 * np.exp(-(((xx - 29.5) * 0.5) ** 2 + ((yy - 29.5) * 0.5) ** 2) / (2 * 8.0 ** 2))
    stack = N.grid_fibres(*[np.concatenate(v) for v in zip(*exposures)], hdr, SHAPE)
    images = N.signed_images(exposures, reference, hdr, SHAPE)
    assert len(images) == 3
    centre = np.hypot(xx - 30, yy - 30) < 10
    for image in images:
        assert np.array_equal(np.isfinite(image), np.isfinite(stack))       # the area of the cube
        assert abs(np.nanmedian(image[centre])) < 1.0                       # the source (5 at the centre) is gone
        assert 0.3 < np.nanstd(image) < 1.5
    assert [p.tolist() for p in N.sign_patterns(2)] == [[-1.0, 1.0]] and N.sign_patterns(1) == []
    assert all((p < 0).sum() == 2 for p in N.sign_patterns(4))


def test_noise_images_are_scaled_to_the_white_image():
    rng = np.random.default_rng(5)
    white = 3.0 * rng.standard_normal(SHAPE)
    out = N.scale_to([rng.standard_normal(SHAPE) + 7.0], white, None, 0.5)
    assert len(out) == 1 and abs(np.std(out[0]) - 3.0) < 0.5 and abs(np.median(out[0])) < 0.3
    assert N.scale_to([np.full(SHAPE, np.nan)], white, None, 0.5) == []


def test_light_in_the_white_image_is_not_taken_for_noise():
    """A wing of galaxy light over half the field: the noise images keep the noise level of the faint part."""
    rng = np.random.default_rng(6)
    yy, xx = np.indices((200, 200))
    wing = 100.0 * np.exp(-np.hypot(xx - 40, yy - 100) * 0.5 / 10.0)
    white = wing + rng.standard_normal((200, 200))
    assert np.std(white) > 5.0
    out = N.scale_to([rng.standard_normal((200, 200))], white, None, 0.5)
    assert np.std(out[0]) == pytest.approx(1.0, rel=0.25)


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


def test_arms_of_one_exposure_stay_together_across_a_rounding_step(monkeypatch):
    starts = {"r1": 61360.84565, "b1": 61360.84566, "r2": 61360.85954, "b2": 61360.85956}
    monkeypatch.setattr(N.aps_ifu_spaxel_contrib, "resolve_single_exposure_files", lambda stack: list(starts))
    monkeypatch.setattr(N.fits, "getheader", lambda path: {"MJD-OBS": starts[path]})
    assert N.exposure_groups(["stack_red", "stack_blue"]) == [["r1", "b1"], ["r2", "b2"]]
