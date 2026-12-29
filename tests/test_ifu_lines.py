"""The emission-line image of seg2d: a line blob is found with no list; noise, sky residuals and stars give nothing."""
import numpy as np

from PyAPS import aps_ifu_lines as L

SHAPE = (60, 60)
WAVE = np.arange(4800.0, 5400.0, 0.5)


def _field(seed=1, continuum=None):
    rng = np.random.default_rng(seed)
    n = SHAPE[0] * SHAPE[1]
    flux = rng.normal(0, 1, (n, len(WAVE))).astype("f4")
    if continuum is not None:
        flux += continuum
    return flux, np.ones((n, len(WAVE)), "f4"), np.arange(1, n + 1)


def _blob(x=30, y=25, radius=6):
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    return (np.hypot(xx - x, yy - y) <= radius).ravel()


def test_a_line_blob_is_found_at_its_wavelength_with_no_list():
    flux, ivar, ids = _field()
    where = _blob()
    flux[where] += (8 * np.exp(-0.5 * ((WAVE - 5123.0) / 1.5) ** 2)).astype("f4")
    out = L.image_of([(WAVE, flux, ivar)], ids, SHAPE)
    assert len(out["lines"]) == 1 and abs(out["lines"][0]["wave"] - 5123) <= 1
    assert out["n_flipped"] == 0
    image = out["snr"].ravel()
    assert np.median(image[where]) > 10 and abs(np.median(image[~where])) < 1


def test_noise_alone_gives_nothing():
    flux, ivar, ids = _field(seed=2)
    out = L.image_of([(WAVE, flux, ivar)], ids, SHAPE)
    assert out["lines"] == [] and out["snr"] is None and out["n_flipped"] == 0


def test_a_residual_at_a_line_of_the_subtracted_sky_gives_nothing():
    flux, ivar, ids = _field(seed=3)
    where = _blob()
    flux[where] += (8 * np.exp(-0.5 * ((WAVE - 5200.0) / 1.5) ** 2)).astype("f4")
    sky = 100.0 + 80.0 * np.exp(-0.5 * ((WAVE - 5200.0) / 2.0) ** 2)
    assert L.image_of([(WAVE, flux, ivar)], ids, SHAPE, sky=[sky])["lines"] == []
    assert len(L.image_of([(WAVE, flux, ivar)], ids, SHAPE)["lines"]) == 1


def test_stars_with_absorption_and_steps_in_their_spectra_give_nothing():
    continuum = np.zeros((SHAPE[0] * SHAPE[1], len(WAVE)), "f4")
    spectrum = 200.0 * np.ones(len(WAVE))
    for centre in np.arange(4900, 5350, 37.0):               # absorption features
        spectrum -= 60.0 * np.exp(-0.5 * ((WAVE - centre) / 3.0) ** 2)
    spectrum[WAVE > 5167] *= 0.7                             # a molecular band head
    for x, y in ((15, 15), (40, 40), (20, 45)):
        continuum[_blob(x, y, 4)] = spectrum.astype("f4")
    flux, ivar, ids = _field(seed=4, continuum=continuum)
    assert L.image_of([(WAVE, flux, ivar)], ids, SHAPE)["lines"] == []


def test_masked_spaxels_are_neither_searched_nor_shown():
    flux, ivar, ids = _field()
    where = _blob()
    flux[where] += (8 * np.exp(-0.5 * ((WAVE - 5123.0) / 1.5) ** 2)).astype("f4")
    out = L.image_of([(WAVE, flux, ivar)], ids, SHAPE, mask=where.reshape(SHAPE))
    assert out["lines"] == []
    other = _blob(12, 45)
    flux[other] += (8 * np.exp(-0.5 * ((WAVE - 5000.0) / 1.5) ** 2)).astype("f4")
    out = L.image_of([(WAVE, flux, ivar)], ids, SHAPE, mask=where.reshape(SHAPE))
    assert [round(l["wave"]) for l in out["lines"]] == [5000]
    assert np.isnan(out["snr"].ravel()[where]).all() and np.median(out["snr"].ravel()[other]) > 10


def test_exposure_factors_scale_the_spectra_arm_by_arm_in_order_of_wavelength():
    ids = np.arange(1, 5)
    blue, red = np.arange(4000.0, 4010.0), np.arange(6000.0, 6010.0)
    arms = [(red, np.ones((4, 10), "f4"), np.ones((4, 10), "f4")),
            (blue, np.ones((4, 10), "f4"), np.ones((4, 10), "f4"))]
    out = L.scaled(arms, ids, [np.full((2, 2), 2.0), np.full((2, 2), 4.0)])
    assert np.all(out[1][1] == 2) and np.all(out[1][2] == 0.25)       # the blue arm, first in wavelength
    assert np.all(out[0][1] == 4) and np.all(out[0][2] == 0.0625)


def test_no_image_when_the_flipped_control_finds_as_much_as_the_search():
    flux, ivar, ids = _field(seed=5)
    where = _blob()
    flux[where] += (8 * np.exp(-0.5 * ((WAVE - 5120.0) / 1.5) ** 2)).astype("f4")
    flux[where] -= (8 * np.exp(-0.5 * ((WAVE - 5300.0) / 1.5) ** 2)).astype("f4")
    out = L.image_of([(WAVE, flux, ivar)], ids, SHAPE)
    assert out["lines"] == [] and out["snr"] is None and out["n_flipped"] >= 1
