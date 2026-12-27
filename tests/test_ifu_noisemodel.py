import numpy as np
import pytest
from scipy import ndimage

from PyAPS import aps_ifu_noisemodel as NM

PIX = 0.5


def white_noise(sigma=2.0, shape=(200, 200), seed=1):
    return np.random.default_rng(seed).normal(0.0, sigma, shape)


def correlated_noise(radius_arcsec, shape=(200, 200), seed=2):
    """White noise averaged over a disk, as fibres spread one value over many spaxels."""
    kernel = NM.disk(radius_arcsec, PIX)
    out = ndimage.convolve(white_noise(1.0, shape, seed), kernel / kernel.sum(), mode="wrap")
    return out / out.std()


def test_independent_noise_averages_down_as_expected():
    image = white_noise(2.0)
    free = np.ones(image.shape, bool)
    curve = NM.image_noise(image, free, PIX, error=np.full(image.shape, 2.0), radii=(0.25, 1.0, 2.0))
    assert curve.rms_at(0.25) == pytest.approx(2.0, rel=0.05)
    for radius in (0.25, 1.0, 2.0):
        assert curve.factor_at(radius) == pytest.approx(1.0, abs=0.12)
    assert curve.sum_rms_at(1.0) == pytest.approx(curve.rms_at(1.0) * NM.disk(1.0, PIX).sum())


def test_shared_fibres_raise_the_noise_of_apertures_not_of_pixels():
    image = correlated_noise(1.3)
    free = np.ones(image.shape, bool)
    spaxels = NM.disk(1.3, PIX).sum()
    curve = NM.image_noise(image, free, PIX, error=np.ones(image.shape), radii=(0.25, 1.0, 3.0))
    assert curve.factor_at(0.25) == pytest.approx(1.0, abs=0.1)
    assert curve.factor_at(1.0) > 2.0
    assert curve.factor_at(3.0) > curve.factor_at(1.0)
    assert curve.factor_at(3.0) < 1.2 * np.sqrt(spaxels)


def test_background_is_taken_off_and_reported():
    y, x = np.indices((200, 200))
    wave = 3.0 * np.sin(x / 40.0) * np.cos(y / 50.0)
    image = white_noise(1.0) + wave
    free = np.ones(image.shape, bool)
    curve = NM.image_noise(image, free, PIX, radii=(0.25,))
    kept = NM.image_noise(image, free, PIX, radii=(0.25,), background_arcsec=None)
    assert curve.rms_at(0.25) == pytest.approx(1.0, rel=0.1)
    assert kept.rms_at(0.25) > 1.5
    assert curve.background_rms > 1.0
    assert np.isnan(curve.expected).all()


def test_sources_are_left_out():
    image = white_noise(1.0)
    image[50:90, 50:90] += 100.0
    mask = np.zeros(image.shape, bool)
    mask[50:90, 50:90] = True
    free = NM.free_pixels(image, mask, grow_pix=2)
    assert not free[48:92, 50:90].any()
    curve = NM.image_noise(image, free, PIX, radii=(0.25, 2.0))
    assert curve.rms_at(0.25) == pytest.approx(1.0, rel=0.05)
    assert curve.rms_at(2.0) < 0.4


def test_no_number_without_enough_free_sky():
    image = white_noise(1.0, shape=(20, 20))
    free = np.zeros(image.shape, bool)
    free[:5, :5] = True
    curve = NM.image_noise(image, free, PIX)
    assert np.isnan(curve.rms).all()
    assert np.isnan(curve.rms_at(2.6))


def test_holes_between_fibres_do_not_stop_the_measurement():
    image = white_noise(1.0)
    image[::3, ::3] = np.nan
    free = NM.free_pixels(image)
    curve = NM.image_noise(image, free, PIX, radii=(0.25, 3.0))
    assert np.isfinite(curve.rms).all()
    assert curve.rms_at(3.0) < 0.2


def test_no_extrapolation_beyond_the_measured_radii():
    image = white_noise(1.0)
    curve = NM.image_noise(image, np.ones(image.shape, bool), PIX, radii=(0.25, 2.0))
    assert np.isnan(curve.rms_at(5.0)) and np.isnan(curve.rms_at(0.1))
    assert curve.rms_at(2.0) < curve.rms_at(1.0) < curve.rms_at(0.25)


def test_free_pixels_uses_coverage_and_data():
    image = np.zeros((10, 10))
    image[0, 0] = np.nan
    coverage = np.ones((10, 10))
    coverage[1, 1] = 0.2
    free = NM.free_pixels(image, coverage=coverage)
    assert not free[0, 0] and not free[1, 1] and free.sum() == 98


def make_cube(nspax=900, seed=3):
    rng = np.random.default_rng(seed)
    wave = np.arange(5000.0, 5600.0, 1.0)
    sigma = np.where(wave < 5300, 2.0, 0.5)             # true noise
    flux = rng.normal(0.0, 1.0, (nspax, wave.size)) * sigma
    flux += rng.normal(0.0, 5.0, (nspax, 1))            # an offset per spaxel, the same at all wavelengths
    ivar = np.full(flux.shape, 1.0)                     # the pipeline says 1 everywhere
    return wave, flux, ivar


def test_cube_noise_follows_wavelength_and_ignores_spaxel_offsets():
    wave, flux, ivar = make_cube()
    free = np.ones(len(flux), bool)
    centres, factors = NM.cube_noise(wave, flux, ivar, free)
    assert factors[centres < 5300] == pytest.approx(2.0, rel=0.05)
    assert factors[centres > 5300] == pytest.approx(0.5, rel=0.05)
    _, raw = NM.cube_noise(wave, flux, ivar, free, remove_continuum=False)
    assert raw.min() > 3.0
    full = NM.channel_factor(wave, centres, factors)
    assert full.shape == wave.shape and full[0] == pytest.approx(factors[0])
    assert np.all(NM.channel_factor(wave, [], []) == 1.0)


def test_cube_aperture_factor():
    ny = nx = 60
    wave = np.arange(5000.0, 6000.0, 2.0)
    kernel = NM.disk(1.3, PIX)
    noise = np.random.default_rng(4).normal(0.0, 1.0, (ny, nx, wave.size))
    shared = ndimage.convolve(noise, (kernel / np.sqrt((kernel ** 2).sum()))[:, :, None], mode="wrap")
    flux = shared.reshape(ny * nx, wave.size) / shared.std()
    ids = np.arange(1, ny * nx + 1)
    radii, factor = NM.cube_aperture_factor(wave, flux, np.ones_like(flux), ids, np.ones((ny, nx), bool), PIX,
                                            radii=(0.25, 2.0), nslices=8)
    assert list(radii) == [0.25, 2.0]
    assert factor[0] == pytest.approx(1.0, abs=0.15)
    assert factor[1] > 3.0
