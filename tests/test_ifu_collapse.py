"""APS-built white image (aps_ifu_collapse) on synthetic spectra."""
import numpy as np
import pytest

from PyAPS import aps_ifu_collapse as C


def _arm(nspax, lo, hi, sigma, level, rng=None, step=1.0):
    wave = np.arange(lo, hi, step)
    flux = np.full((nspax, len(wave)), float(level))
    if rng is not None:
        flux = flux + rng.normal(0.0, sigma, flux.shape)
    ivar = np.full(flux.shape, 1.0 / sigma ** 2)
    return wave, flux, ivar


@pytest.mark.parametrize("weighting", C.WEIGHTINGS)
def test_flat_spectrum_is_returned_whatever_the_weighting(weighting):
    white = C.collapse_spectra([_arm(5, 3700, 3900, 2.0, 7.0), _arm(5, 6000, 6300, 5.0, 7.0)], weighting)
    assert np.allclose(white.image, 7.0)
    assert np.allclose(white.coverage, 1.0)


def test_error_matches_the_scatter():
    rng = np.random.default_rng(1)
    arms = [_arm(4000, 3700, 3900, 2.0, 1.0, rng), _arm(4000, 6000, 6300, 6.0, 1.0, rng)]
    white = C.collapse_spectra(arms)
    assert np.std(white.image) == pytest.approx(np.median(white.error), rel=0.05)


def test_noisy_channels_are_down_weighted():
    wave, flux, ivar = _arm(6, 3700, 3900, 1.0, 1.0)
    flux[:, :20] = 100.0          # a noisy arm end with a wrong level
    ivar[:, :20] = 1.0 / 100.0 ** 2
    assert C.collapse_spectra([(wave, flux, ivar)]).image[0] == pytest.approx(1.0, abs=0.01)
    assert C.collapse_spectra([(wave, flux, ivar)], "uniform").image[0] > 9.0


def test_masked_and_uncovered_spaxels():
    wave, flux, ivar = _arm(4, 3700, 3900, 1.0, 3.0)
    ivar[1, :50] = 0.0            # a quarter masked: still measured
    flux[1, :50] = 999.0          # masked values must not enter
    ivar[2, :150] = 0.0           # three quarters masked: blank
    ivar[3, :] = 0.0              # no data
    white = C.collapse_spectra([(wave, flux, ivar)])
    assert white.image[1] == pytest.approx(3.0)
    assert white.coverage[1] == pytest.approx(0.75)
    assert np.isnan(white.image[2]) and np.isnan(white.image[3])
    assert white.coverage[3] == 0.0


def test_channels_without_data_do_not_count_against_coverage():
    wave, flux, ivar = _arm(3, 3700, 3900, 1.0, 3.0)
    ivar[:, 50:150] = 0.0         # a gap common to the whole field
    assert np.allclose(C.collapse_spectra([(wave, flux, ivar)]).coverage, 1.0)


def test_grid_follows_aps_id():
    image = C.to_grid(np.array([10.0, 20.0]), np.array([1, 6]), (2, 3))
    assert image[0, 0] == 10.0 and image[1, 2] == 20.0
    assert np.isnan(image[0, 1])


def test_unknown_weighting_is_rejected():
    with pytest.raises(ValueError):
        C.collapse_spectra([_arm(2, 3700, 3800, 1.0, 1.0)], "median")
