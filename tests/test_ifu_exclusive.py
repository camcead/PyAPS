"""One owner per spaxel between IFU targets (aps_utils.lost_to_rivals, aps_ifu_utils.exclusive_apertures)."""
import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.wcs import WCS

from PyAPS.aps_ifu_utils import exclusive_apertures
from PyAPS.aps_utils import aperture_sky_region, lost_to_rivals, normalised_radius


def grid():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval, wcs.wcs.crpix = [150.0, 30.0], [50.5, 50.5]
    wcs.wcs.cdelt = [-0.5 / 3600, 0.5 / 3600]
    y, x = np.mgrid[:100, :100]
    return wcs, wcs.pixel_to_world(x.ravel(), y.ravel())


def test_radius_agrees_with_the_region_that_selects_the_spaxels():
    wcs, points = grid()
    aperture = [150.0, 30.0, 30.0, 10.0, 35.0]
    inside = aperture_sky_region(*aperture).contains(points, wcs)
    radius = normalised_radius(points, wcs, aperture)
    assert np.mean((radius <= 1.0) == inside) > 0.995


def test_shared_spaxels_go_to_the_nearer_target_and_no_spaxel_to_both():
    wcs, points = grid()
    left = [150.0 + 5.0 / 3600 / np.cos(np.radians(30.0)), 30.0, 20.0, 20.0, 0.0]
    right = [150.0 - 5.0 / 3600 / np.cos(np.radians(30.0)), 30.0, 20.0, 20.0, 0.0]
    in_left = aperture_sky_region(*left).contains(points, wcs)
    in_right = aperture_sky_region(*right).contains(points, wcs)
    keep_left = in_left & ~lost_to_rivals(points, wcs, left, [right])
    keep_right = in_right & ~lost_to_rivals(points, wcs, right, [left])
    assert (in_left & in_right).sum() > 100
    assert (keep_left & keep_right).sum() <= (in_left & in_right).sum() * 0.1     # the tie line only
    assert np.array_equal((keep_left | keep_right), (in_left | in_right))


def test_only_other_targets_compete():
    table = Table(dict(RA_icrs=[150.0, 150.001, 150.001, 150.002, 150.0], DEC_icrs=[30.0] * 5,
                       A_world=[0.02, 0.003, 0.003, 0.002, 0.001], B_world=[0.02, 0.003, 0.003, 0.002, 0.001],
                       angle=[0.0] * 5, type=["C", "T", "T", "T", "M"]))
    own, rivals = exclusive_apertures(table, table[1])
    assert len(rivals) == 1 and rivals[0][0] == 150.002          # its class twin is itself; C and M do not compete
    assert exclusive_apertures(table, table[0]) is None
