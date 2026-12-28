"""brightness-weighted, grown region of a patch spectrum"""
import numpy as np
import pytest
from astropy.wcs import WCS
from scipy import sparse

from PyAPS import aps_cube_corrections as corr
from PyAPS import aps_ifu_region as region

RA0, DEC0 = 150.0, 30.0


def grid(n=60):
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval, wcs.wcs.crpix = [RA0, DEC0], [n / 2, n / 2]
    wcs.wcs.cdelt = [-0.5 / 3600, 0.5 / 3600]
    x, y = np.meshgrid(np.arange(n), np.arange(n))
    return wcs, *wcs.all_pix2world(x, y, 0), x, y


def scene():
    wcs, ra, dec, x, y = grid()
    white = 1.0 + 50 * np.exp(-((x - 20) ** 2 + (y - 30) ** 2) / 8) + 30 * np.exp(-((x - 34) ** 2 + (y - 30) ** 2) / 8)
    segmap = np.zeros(white.shape, int)
    segmap[(x - 20) ** 2 + (y - 30) ** 2 <= 16] = 1
    segmap[(x - 34) ** 2 + (y - 30) ** 2 <= 16] = 2
    return wcs, ra, dec, white, segmap


def test_pool_is_brightest_first_leaves_other_patches_and_repeats():
    wcs, ra, dec, white, segmap = scene()
    at = (float(ra[30, 20]), float(dec[30, 20]))
    ids, weight = region.light_pool(white, wcs, segmap, ra, dec, *at)
    assert ids[0] == 30 * 60 + 20 + 1
    assert np.all(np.diff(weight) <= 0) and np.all(weight > 0)
    iy, ix = np.divmod(ids - 1, 60)
    assert not np.any(segmap[iy, ix] == 2)
    assert np.all(np.hypot(ix - 34, iy - 30) > 4)          # the neighbour and the pixels round it
    again = region.light_pool(white, wcs, segmap, ra, dec, *at)
    assert np.array_equal(ids, again[0])


def test_no_segment_at_the_position_keeps_the_circle():
    wcs, ra, dec, white, segmap = scene()
    assert region.light_pool(white, wcs, segmap, ra, dec, float(ra[5, 5]), float(dec[5, 5])) is None


def test_combine_weights_and_leaves_out_missing_channels():
    flux = np.array([[2.0, 2.0], [4.0, 4.0]])
    ivar = np.array([[1.0, 1.0], [1.0, 0.0]])
    mean, var = region.combine(flux, ivar, [3.0, 1.0])
    assert mean == pytest.approx([2.5, 2.0])
    assert var == pytest.approx([10.0 / 16.0, 1.0])


def test_growth_stops_at_the_source():
    rng = np.random.default_rng(3)
    weight = np.concatenate([np.full(20, 10.0), np.full(400, 1e-3)])
    flux = np.concatenate([np.full((20, 200), 10.0), np.zeros((400, 200))]) + rng.normal(0, 1, (420, 200))
    ivar = np.ones_like(flux)
    sizes = region.steps(420)
    assert sizes[0] == 8 and sizes[-1] == 420
    size = region.grow([flux], [ivar], weight, [[1.0]] * len(sizes))
    assert 14 <= size <= 36


def test_weighted_shared_fibre_factor():
    # two pixels that are copies of one fibre: fully correlated, whatever their weights
    w = sparse.csr_matrix(np.array([[1.0], [1.0]]))
    plain = corr.eta_from_weights(w, [np.array([0, 1])])
    weighted = corr.eta_from_weights(w, [np.array([0, 1])], bin_weights=[np.array([3.0, 1.0])])
    assert plain[0] == pytest.approx(np.sqrt(2.0))
    assert weighted[0] == pytest.approx(4.0 / np.sqrt(10.0))
