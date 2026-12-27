"""Isophotal sizes (aps_ifu_size) on synthetic galaxies with a known edge."""
import numpy as np
import pytest
from astropy.table import Table

from PyAPS import aps_ifu_size as Z

PIX = 0.5
LEVEL = Z.isophote_level()


def _disc(shape, x0, y0, q, theta, h_arcsec, edge_arcsec, noise=0.0, seed=0):
    """Exponential disc whose isophote at LEVEL has semi-major axis edge_arcsec."""
    r = Z._elliptical_radius(shape, x0, y0, q, theta, PIX)
    img = LEVEL * np.exp((edge_arcsec - r) / h_arcsec)
    if noise:
        img = img + np.random.default_rng(seed).normal(0.0, noise, shape)
    return img


def test_level_is_the_flux_of_the_surface_brightness():
    assert LEVEL == pytest.approx(3.78, rel=0.02)


@pytest.mark.parametrize("q,theta", [(1.0, 0.0), (0.5, 0.7), (0.35, -1.2)])
def test_radius_of_a_disc_inside_the_field(q, theta):
    img = _disc((181, 161), 80, 90, q, theta, 8.0, 25.0, noise=0.05 * LEVEL)
    out = Z.isophotal_sizes(img, [80], [90], [20], [20 * q], [theta], PIX)[0]
    assert out["method"] == "isophote" and not out["lower_limit"]
    assert out["radius"] == pytest.approx(25.0, abs=2.0)


def test_a_galaxy_larger_than_the_field_gives_a_lower_limit():
    img = _disc((181, 161), 80, 90, 0.8, 0.3, 20.0, 120.0)
    out = Z.isophotal_sizes(img, [80], [90], [20], [16], [0.3], PIX)[0]
    assert out["method"] == "isophote" and out["lower_limit"]
    assert 30.0 < out["radius"] < 120.0


def test_small_sources_keep_the_moment_size_and_clumps_get_their_parent():
    img = _disc((181, 161), 80, 90, 1.0, 0.0, 8.0, 30.0)
    yy, xx = np.indices(img.shape)
    img += 30 * LEVEL * np.exp(-0.5 * ((xx - 100) ** 2 + (yy - 90) ** 2) / 4.0)   # a clump in the disc
    img += 3 * LEVEL * np.exp(-0.5 * ((xx - 20) ** 2 + (yy - 20) ** 2) / 4.0)     # a star far outside
    out = Z.isophotal_sizes(img, [80, 100, 20], [90, 90, 20], [20, 2, 2], [20, 2, 2], [0, 0, 0], PIX)
    assert out[0]["method"] == "isophote"
    assert out[1]["method"] == "moments" and out[1]["parent"] == 0
    assert out[2]["method"] == "moments" and out[2]["parent"] == -1


def test_gaps_in_the_cube_do_not_move_the_radius():
    img = _disc((181, 161), 80, 90, 1.0, 0.0, 8.0, 25.0)
    img[::3] = np.nan
    out = Z.isophotal_sizes(img, [80], [91], [20], [20], [0], PIX)[0]
    assert out["radius"] == pytest.approx(25.0, abs=2.0)


def test_one_low_ring_at_the_edge_of_the_data_is_not_an_edge_of_the_galaxy():
    rows = [(0.75, 9.0, 1.0), (2.25, 6.0, 1.0), (3.75, 0.5 * LEVEL, 0.3), (5.25, 0.5 * LEVEL, 0.05)]
    assert Z.isophote_radius(rows, LEVEL) == (3.75, False)
    rows[3] = (5.25, 0.5 * LEVEL, 0.3)
    assert Z.isophote_radius(rows, LEVEL) == (3.75, True)


@pytest.mark.parametrize("columns", [("RA", "DEC", "SMA_SB24", "SMA_SB25", "GALAXY"),
                                     ("RAJ2000", "DEJ2000", "SMASB24", "SMASB25", "Name")])
def test_galaxy_table_match(tmp_path, columns):
    path = tmp_path / "sga.ecsv"
    Table([[10.0], [20.0], [30.0], [40.0], ["NGC1"]], names=columns).write(path)
    near, far = Z.match_galaxy_sizes(path, [10.0, 11.0], [20.0, 20.0])
    assert near["name"] == "NGC1" and near["r24"] == 30.0 and near["r25"] == 40.0
    assert far == {}
