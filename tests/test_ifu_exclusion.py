"""The margin round the seg2d patches and the pixels the line search leaves alone (aps_ifu_exclusion)."""
import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from PyAPS import aps_ifu_exclusion as ex
from PyAPS import aps_ifu_prepare as prep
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


def test_the_lit_pixels_take_their_noise_from_the_exposure_differences_when_given(tmp_path):
    rng = np.random.default_rng(2)
    yy, xx = np.indices(SHAPE)
    image = rng.normal(0.0, 0.6, SHAPE) + 12.0 * np.exp(-((xx - 100) ** 2 + (yy - 60) ** 2) / 72.0)
    error = np.full(SHAPE, 0.1)                                     # six times too small
    differences = [rng.normal(0.0, 0.6, SHAPE) for _ in range(3)]
    path = patch_table(tmp_path / "p.fits", [("C", 70, 60, 80.0)])
    wrong = ex.exclude_map(path, header(), SHAPE, image=image, error=error, psf_arcsec=2.6)
    right = ex.exclude_map(path, header(), SHAPE, image=image, error=error, psf_arcsec=2.6, noise_images=differences)
    assert wrong.mean() > 0.6 and right.mean() < 0.2 and right[60, 100] and not right[15, 20]


def test_light_on_an_over_subtracted_sky_is_still_lit(tmp_path):
    rng = np.random.default_rng(3)
    yy, xx = np.indices(SHAPE)
    image = rng.normal(-400.0, 0.1, SHAPE) + 50.0 * np.exp(-((xx - 100) ** 2 + (yy - 60) ** 2) / 72.0)
    path = patch_table(tmp_path / "p.fits", [("C", 70, 60, 80.0)])
    out = ex.exclude_map(path, header(), SHAPE, image=image, error=np.full(SHAPE, 0.1), psf_arcsec=2.6)
    assert out[60, 100] and not out[100, 30] and out.mean() < 0.25


def test_a_compact_patch_is_not_excluded_beyond_the_cap(tmp_path):
    yy, xx = np.indices(SHAPE)
    star = 100.0 * np.exp(-((xx - 70) ** 2 + (yy - 60) ** 2) / (2 * 2.2 ** 2))
    galaxy = 5.0 * np.exp(-((xx - 70) ** 2 + (yy - 60) ** 2) / (2 * 14.0 ** 2))
    path = patch_table(tmp_path / "p.fits", [("T", 70, 60, 30.0)], margin=2.6)
    psf = 2.6
    for image, capped in ((star, True), (galaxy, False)):
        out = ex.exclude_map(path, header(), SHAPE, image=image, error=np.full(SHAPE, 0.1), psf_arcsec=psf, cap=2.0)
        assert out[60, 70 + 9] and out[60, 70 + 25] == (not capped)


def test_the_margin_step_of_prepare_grows_a_tight_ellipse_and_keeps_a_wide_one(tmp_path):
    header = WCS(naxis=2)
    header.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header.wcs.crval, header.wcs.crpix = [150.0, 30.0], [50.0, 50.0]
    header.wcs.cdelt = [-0.5 / 3600.0, 0.5 / 3600.0]
    header.wcs.radesys = "ICRS"
    yy, xx = np.indices((100, 100))
    segmap = np.zeros((100, 100), np.int32)
    segmap[np.hypot(xx - 30, yy - 30) <= 6] = 1
    segmap[np.hypot(xx - 70, yy - 70) <= 6] = 2
    fits.writeto(tmp_path / "white.fits", np.ones((100, 100)), header.to_header())
    centres = header.pixel_to_world_values([30, 70, 50], [30, 70, 50])
    # object 1: an ellipse no wider than its pixels; object 2: one that holds them and the margin; 3: a mask row
    patches = Table(dict(id=[1, 2, 3], RA_icrs=centres[0], DEC_icrs=centres[1],
                         A_world=np.array([6.0, 20.0, 5.0]) / 3600.0, B_world=np.array([6.0, 20.0, 5.0]) / 3600.0,
                         angle=[0.0, 0.0, 0.0], flag=[0, 0, 0], type=["T", "T", "M"]))
    before = patches.copy()
    step = object.__new__(prep.ifu_seg2d)
    step.__dict__.update(extc_wcs=header, whiteimage=str(tmp_path / "white.fits"), segmap=segmap,
                         seg2d_summary={"psf_arcsec": 2.0}, _seg2d_est=None, margin=True)
    step._margin_ellipses(patches, Table(dict(id=[1, 2], label=[1, 2])))
    margin_pix = ex.margin_arcsec(2.0) / 0.5
    x, y = header.world_to_pixel_values(patches["RA_icrs"][0], patches["DEC_icrs"][0])
    needed = 2 * (6 + margin_pix - 1) * 0.5      # full axis, arcsec, to within a pixel
    assert patches["B_world"][0] * 3600.0 >= needed and np.hypot(x - 30, y - 30) < 1.0
    for row in (1, 2):
        assert all(patches[n][row] == before[n][row] for n in ("RA_icrs", "DEC_icrs", "A_world", "B_world"))
    assert patches.meta[ex.MARGIN_CARD] == ex.margin_arcsec(2.0)
