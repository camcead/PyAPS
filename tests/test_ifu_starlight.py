"""A catalogued star on a white image: visible or not, where its light is, how far it reaches."""
import numpy as np
import pytest

from PyAPS import aps_ifu_starlight as sl

PIXEL, FWHM = 0.5, 2.8


def field(height, at=(60.0, 62.0), noise=1.0, seed=4, shape=(130, 130)):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(shape)
    r = np.hypot(xx - at[0], yy - at[1]) * PIXEL
    return 3.0 + 0.01 * xx + height * sl._moffat(r, FWHM) + rng.normal(0, noise, shape)


def test_a_bright_star_is_found_where_its_light_is():
    out = sl.measure(field(200.0), 58.5, 62.0, PIXEL, FWHM)       # catalogue position 0.75 arcsec off
    assert out["visible"] and out["point_like"]
    assert out["x"] == pytest.approx(60.0, abs=0.3) and out["y"] == pytest.approx(62.0, abs=0.3)
    assert out["height"] == pytest.approx(200.0, rel=0.05)


def test_the_radius_grows_with_brightness():
    radii = [sl.measure(field(h), 60.0, 62.0, PIXEL, FWHM)["radius"] for h in (20.0, 200.0, 5000.0)]
    assert 0 < radii[0] < radii[1] < radii[2]


def test_blank_sky_gets_no_mask():
    out = sl.measure(field(0.0), 60.0, 62.0, PIXEL, FWHM)
    assert not out["visible"] and out["radius"] == 0.0 and (out["x"], out["y"]) == (60.0, 62.0)


def test_a_broad_source_is_not_a_point_source():
    rng = np.random.default_rng(1)
    yy, xx = np.indices((130, 130))
    image = 200.0 * sl._moffat(np.hypot(xx - 60, yy - 62) * PIXEL, 2.3 * FWHM) + rng.normal(0, 1.0, xx.shape)
    out = sl.measure(image, 60.0, 62.0, PIXEL, FWHM)
    assert out["visible"] and not out["point_like"]


def test_no_data_round_the_position_says_nothing():
    image = field(200.0)
    image[40:85, 40:85] = np.nan
    assert sl.measure(image, 60.0, 62.0, PIXEL, FWHM) is None
