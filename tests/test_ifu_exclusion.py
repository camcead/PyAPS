"""The margin round the seg2d patches and the pixels the line search leaves alone (aps_ifu_exclusion)."""
import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from PyAPS import aps_ifu_exclusion as ex
from PyAPS import aps_ifu_segment as seg

SHAPE, PIX = (120, 140), 0.5


def header():
    h = fits.Header()
    h.update(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=150.0, CRVAL2=30.0, CRPIX1=70.5, CRPIX2=60.5,
             CD1_1=-PIX / 3600, CD2_2=PIX / 3600, CD1_2=0.0, CD2_1=0.0, CUNIT1="deg", CUNIT2="deg", RADESYS="ICRS")
    return h


def disc(x, y, r):
    yy, xx = np.indices(SHAPE)
    return np.hypot(xx - x, yy - y) <= r


def patch_table(path, rows, margin=None):
    """rows: (type, x, y, diameter arcsec)"""
    wcs = WCS(header())
    ra, dec = wcs.pixel_to_world_values([r[1] for r in rows], [r[2] for r in rows])
    table = Table(dict(id=np.arange(len(rows)), RA_icrs=ra, DEC_icrs=dec, A_world=[r[3] / 3600.0 for r in rows],
                       B_world=[r[3] / 3600.0 for r in rows], angle=np.zeros(len(rows)), type=[r[0] for r in rows]))
    if margin:
        table.meta[ex.MARGIN_CARD] = margin
    table.write(path, overwrite=True)
    return path


def test_the_margin_is_a_fibre_or_the_psf_when_wider():
    assert ex.margin_arcsec(None) == 2.6 and ex.margin_arcsec(2.0) == 2.6 and ex.margin_arcsec(3.4) == 3.4
    grown = ex.grow(disc(50, 50, 4), 5.0)
    assert grown[50, 59] and not grown[50, 60] and grown.sum() > disc(50, 50, 4).sum()


def test_an_ellipse_holds_its_region_and_the_margin_and_never_shrinks():
    region, outline = disc(60, 60, 6), np.ones(SHAPE, bool)
    for refit in (True, False):
        small = (60.0, 60.0, 6.0, 6.0, 0.0)                     # 12 pixels across: the region itself
        (x, y, a, b, angle), grown = ex.ellipse_with_margin(region, small, outline, PIX, 2.6, refit)
        inside = seg.inside_ellipse(SHAPE, x, y, a, b, angle, PIX)
        assert not (grown & ~inside).any() and (grown & ~region).sum() > 100 and a >= 6.0 and b >= 6.0
        wide = (60.0, 60.0, 30.0, 30.0, 0.0)
        assert ex.ellipse_with_margin(region, wide, outline, PIX, 2.6, refit)[0] == wide


def test_every_patch_and_star_mask_is_excluded_and_of_the_field_row_only_the_light(tmp_path):
    rng = np.random.default_rng(1)
    yy, xx = np.indices(SHAPE)
    image = rng.normal(0.0, 0.1, SHAPE) + 3.0 * np.exp(-((xx - 100) ** 2 + (yy - 60) ** 2) / 72.0)
    error = np.full(SHAPE, 0.1)
    rows = [("C", 70, 60, 80.0), ("T", 30, 60, 6.0), ("M", 60, 20, 5.0)]
    path = patch_table(tmp_path / "p.fits", rows)
    out = ex.exclude_map(path, header(), SHAPE, image=image, error=error, psf_arcsec=2.6)
    assert out[60, 30] and out[60, 30 + 6 + 4] and not out[60, 30 + 6 + 8]      # the patch and its margin
    assert out[20, 60] and not out[20, 60 + 8]                                  # the star mask as it stands
    assert out[60, 100] and not out[100, 70] and not out[10, 130]               # the light, not the field's ellipse
    assert out.mean() < 0.25
    without = ex.exclude_map(path, header(), SHAPE)                             # no image: the field row takes nothing
    assert not without[60, 100] and without[60, 30]
    held = ex.exclude_map(patch_table(tmp_path / "m.fits", rows, margin=2.6), header(), SHAPE, psf_arcsec=2.6)
    assert held[60, 30 + 5] and not held[60, 30 + 6 + 4]                        # margin already in the ellipse


def test_a_compact_patch_is_not_excluded_beyond_the_cap(tmp_path):
    yy, xx = np.indices(SHAPE)
    star = 100.0 * np.exp(-((xx - 70) ** 2 + (yy - 60) ** 2) / (2 * 2.2 ** 2))
    galaxy = 5.0 * np.exp(-((xx - 70) ** 2 + (yy - 60) ** 2) / (2 * 14.0 ** 2))
    path = patch_table(tmp_path / "p.fits", [("T", 70, 60, 30.0)], margin=2.6)
    psf = 2.6
    for image, capped in ((star, True), (galaxy, False)):
        out = ex.exclude_map(path, header(), SHAPE, image=image, error=np.full(SHAPE, 0.1), psf_arcsec=psf, cap=2.0)
        assert out[60, 70 + 9] and out[60, 70 + 25] == (not capped)
