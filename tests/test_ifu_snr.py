"""Signal and noise of the spaxels (aps_ifu_snr): weighted, robust, and additive when spaxels are binned."""
import numpy as np
import pytest

from PyAPS import ExGalPrepare, aps_constants, aps_ifu_snr

WAVE = np.arange(4000.0, 6000.0, 0.5)
RNG = np.random.default_rng(5)


def patch(levels, sigma=1.0, seed=5):
    """(flux, error) of spaxels with flat spectra; `sigma` a number or one value per channel"""
    levels = np.asarray(levels, float)
    error = np.broadcast_to(np.asarray(sigma, float), WAVE.shape)[:, None] * np.ones(len(levels))
    return levels + error * np.random.default_rng(seed).normal(size=error.shape), error


def simple(flux, error):
    return flux.mean(0) / np.sqrt((error ** 2).mean(0))


def test_flat_spectra_give_level_and_error():
    flux, error = patch([0.2, 3.0, 40.0], sigma=2.0)
    signal, noise, snr = aps_ifu_snr.spaxel_signal_noise(flux, error, WAVE)
    assert signal == pytest.approx([0.2, 3.0, 40.0], abs=0.15)
    assert noise == pytest.approx([2.0] * 3)
    assert snr == pytest.approx(signal / noise)


def test_a_few_noisy_pixels_do_not_set_the_noise():
    """a noisy blue end as in the LR blue arm: the plain mean loses most of the S/N, the weighted one
    only the share of the range that carries no information (S/N per pixel over the whole range, as a fit sees it)"""
    sigma = np.where(WAVE < 4200, 30.0, 1.0)
    flux, error = patch([5.0] * 20, sigma)
    snr = aps_ifu_snr.spaxel_signal_noise(flux, error, WAVE)[2]
    assert np.median(simple(flux, error)) < 0.7
    assert np.median(snr) == pytest.approx(5.0 * np.sqrt(0.9), rel=0.03)


def test_sky_lines_and_cosmic_rays_are_left_out():
    flux, error = patch([2.0] * 20)
    clean = aps_ifu_snr.spaxel_signal_noise(flux, error, WAVE)
    flux[100:108] += 5000.0                     # a sky-line residual in every spaxel, its error not known
    flux[2500, 3] = 1e6                         # a cosmic ray in one
    error[3000:3010] = 500.0
    signal, noise, _snr = aps_ifu_snr.spaxel_signal_noise(flux, error, WAVE)
    assert signal == pytest.approx(clean[0], abs=0.1)
    assert noise == pytest.approx(clean[1], rel=0.02)


def test_gaps_and_spaxels_without_data():
    flux, error = patch([2.0] * 5)
    error[1000:1800] = aps_constants.large_error        # a gap of the detector
    flux[1000:1800] = 0.0
    flux[:3000, 1], error[:3000, 1] = 0.0, aps_constants.large_error
    error[:, 2] = aps_constants.large_error
    flux[:, 4] = np.nan
    signal, noise, snr = aps_ifu_snr.spaxel_signal_noise(flux, error, WAVE)
    assert signal[[0, 1, 3]] == pytest.approx([2.0] * 3, abs=0.2) and noise[[0, 1, 3]] == pytest.approx([1.0] * 3)
    assert np.isnan(signal[[2, 4]]).all() and np.isnan(noise[[2, 4]]).all() and (snr[[2, 4]] == 0).all()


def test_a_negative_spaxel_stays_negative():
    flux, error = patch([-1.0, 1.0])
    assert aps_ifu_snr.spaxel_signal_noise(flux, error, WAVE)[2] == pytest.approx([-1.0, 1.0], abs=0.15)


@pytest.mark.parametrize("n_wave", [1500, 60, 20])
def test_short_ranges(n_wave):
    flux, error = patch([10.0] * 4)
    snr = aps_ifu_snr.spaxel_signal_noise(flux[:n_wave], error[:n_wave], WAVE[:n_wave])[2]
    assert snr == pytest.approx([10.0] * 4, abs=1.2)


def test_the_bin_has_the_sn_of_its_spectrum():
    """sum(signal)/sqrt(sum(noise^2)), what the Voronoi binning uses, is the S/N measured on the summed spectrum, for spaxels of
    different brightness and noise and an error that changes with wavelength"""
    levels = np.geomspace(0.05, 20, 40)
    shape = 1.0 + 4.0 * np.exp(-(WAVE - 4000.0) / 150.0)
    error = shape[:, None] * np.sqrt(1.0 + levels)
    flux = levels * (WAVE / 5000.0)[:, None] + error * RNG.normal(size=error.shape)
    signal, noise, _snr = aps_ifu_snr.spaxel_signal_noise(flux, error, WAVE)
    whole, whole_error = ExGalPrepare.coadd_spectra(flux, error)
    measured = aps_ifu_snr.spaxel_signal_noise(whole[:, None], whole_error[:, None], WAVE)[2][0]
    assert ExGalPrepare.sn_func(np.arange(40), signal, noise) == pytest.approx(measured, rel=0.03)


def test_the_sum_keeps_the_flux_and_a_weighted_mean_does_not():
    """why the spectra of a bin are added and not weighted: the light of the bright spaxels has more photon noise"""
    levels = np.array([1.0, 1.0, 1.0, 30.0])
    error = np.sqrt(1.0 + levels) * np.ones((len(WAVE), 1))
    flux = levels + error * RNG.normal(size=error.shape)
    whole = ExGalPrepare.coadd_spectra(flux, error)[0]
    weighted = 4 * (flux / error ** 2).sum(1) / (1 / error ** 2).sum(1)
    assert np.median(whole) == pytest.approx(33.0, rel=0.01)
    assert np.median(weighted) < 0.4 * 33.0
