"""A point-like star in front of an extended patch is cut from it and has a patch of its own (seg2d_star_patches).
Synthetic field, no network."""
import numpy as np
from astropy.wcs import WCS

from PyAPS import aps_ifu_gaia as gaia
from PyAPS import aps_ifu_size as size

from test_ifu_gaia import SHAPE, field, patch_table, rows, sky

PSF = 2.6                                   # arcsec; pixels of 0.5 arcsec


def blob(x, y, sigma_pix, peak):
    yy, xx = np.indices(SHAPE)
    return peak * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma_pix ** 2))


def scene(*points):
    """a galaxy at the centre, and a point source at every (x, y, peak)"""
    sigma = PSF / 2.3548 / 0.5
    out = np.random.default_rng(3).normal(1.0, 0.01, SHAPE) + blob(100, 100, 16.0, 5.0)
    for x, y, peak in points:
        out += blob(x, y, sigma, peak)
    return out


def made(tmp_path, stars, targets, points, **kwargs):
    rules = field(tmp_path, stars=stars, star_patches=True, **kwargs)
    table = rules.apply(patch_table(*targets), scene(*points), fwhm=PSF)
    masks = [r for r in table if r["type"] == "M"]
    own = [r for r in table if r["type"] == "T" and float(r["flag"]) == size.STAR_PATCH_FLAG]
    return rules, table, masks, own


GALAXY = (100, 100, 30.0)


def test_a_star_on_a_galaxy_is_cut_and_has_its_own_patch(tmp_path):
    rules, table, masks, own = made(tmp_path, [(120, 100)], [GALAXY], [(120, 100, 4.0)])
    assert len(masks) == 1 and len(own) == 1 and rules.added == [0]
    assert np.allclose([own[0]["RA_icrs"], own[0]["DEC_icrs"]], sky(120, 100))
    assert own[0]["A_world"] == masks[0]["A_world"] and len(set(table["id"])) == len(table)
    # its own mask never applies to it; it does apply to the galaxy
    assert size.mask_rows_of(own[0], table) == []
    assert len(size.mask_rows_of(table[1], table)) == 1
    # it does not count as a target: the galaxy keeps the factor of a single target, the star gets none
    assert size.count_target_sources(table) == 1
    assert size.aperture_factor(own[0], 1, True) == 1.0 and size.aperture_factor(table[1], 1, True) == 3.0


def test_a_detected_star_gets_no_second_patch(tmp_path):
    _rules, table, masks, own = made(tmp_path, [(120, 100)], [GALAXY, (120, 100, 6.0)], [(120, 100, 4.0)])
    assert len(masks) == 1 and own == []
    assert size.mask_rows_of(table[2], table) == []          # the detected star is not emptied by its mask either


def test_a_star_is_not_cut_from_a_point_source_nor_at_a_patch_centre(tmp_path):
    # a second point source (not a star) with a star 4 arcsec away; and a "star" in the middle of the galaxy
    _rules, _table, masks, own = made(tmp_path, [(48, 40), (100, 100)], [GALAXY, (40, 40, 8.0)],
                                      [(40, 40, 10.0), (48, 40, 3.0), (100, 100, 3.0)])
    assert masks == [] and own == []


def test_a_star_with_a_poor_gaia_fit_is_not_cut(tmp_path):
    rules = field(tmp_path, stars=[(120, 100)], star_patches=True)
    rules.stars["point_like"][:] = False
    table = rules.apply(patch_table(GALAXY), scene((120, 100, 4.0)), fwhm=PSF)
    assert not [r for r in table if r["type"] == "M"]


def test_the_stars_follow_the_pair_of_positions_of_the_cube():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval, wcs.wcs.crpix = [150.0, 30.0], [100.5, 100.5]
    wcs.wcs.cdelt = [-0.5 / 3600, 0.5 / 3600]
    ra, dec = sky(120, 100)
    stars = dict(ra=np.array([ra]), dec=np.array([dec]))
    blank = np.ones(SHAPE)                                   # no star to measure: the plate geometry decides
    found = dict(cube="FIBRE", east=3.0, north=-1.0, plate="TARG")
    assert gaia.shift_to_cube(stars, found, blank, wcs) == (-3.0, 1.0)
    assert np.isclose((stars["ra"][0] - ra) * np.cos(np.radians(dec)) * 3600, -3.0, atol=0.01)
    assert np.isclose((stars["dec"][0] - dec) * 3600, 1.0, atol=0.01)
    assert gaia.shift_to_cube(stars, dict(found, plate="FIBRE"), blank, wcs) is None
    assert gaia.shift_to_cube(stars, None, blank, wcs) is None


def test_two_stars_that_agree_on_an_offset_move_all(tmp_path):
    # both stars' light lies 2 arcsec (4 pixels) north of the catalogue positions
    rules, _table, masks, own = made(tmp_path, [(120, 96), (80, 96)], [GALAXY], [(120, 100, 4.0), (80, 100, 4.0)])
    assert rules.offset is None and np.allclose(rules.peak, (0.0, 2.0), atol=0.3)
    assert len(masks) == 2 and len(own) == 2
    assert np.allclose(sorted(r["DEC_icrs"] for r in own), sky(120, 100)[1], atol=0.3 / 3600)


def test_one_star_alone_moves_nothing(tmp_path):
    rules, _table, _masks, own = made(tmp_path, [(120, 96)], [GALAXY], [(120, 100, 4.0)])
    assert rules.peak is None and np.allclose([own[0]["DEC_icrs"]], sky(120, 96)[1])


def test_what_the_detection_knows_of_a_patch_goes_before_the_width_of_its_light(tmp_path):
    rules = field(tmp_path, stars=[(120, 100)], star_patches=True)
    table = patch_table(GALAXY)
    row = table[1]
    rules.known_extended = [([float(row["RA_icrs"]), float(row["DEC_icrs"]), float(row["A_world"]) * 3600,
                              float(row["B_world"]) * 3600, float(row["angle"])], False)]
    out = rules.apply(table, scene((120, 100, 4.0)), fwhm=PSF)
    assert [r for r in out if r["type"] == "M"] == []           # nothing is cut from a patch known to be compact


def test_with_final_apertures_a_star_outside_the_ellipse_is_not_cut(tmp_path):
    # seg2d_region = segment or parents: the rows are extracted as they are, so no 3 x round a single target
    far = (140, 100)                                                        # 20 arcsec from a 30 arcsec patch
    _rules, _table, masks, _own = made(tmp_path, [far], [GALAXY], [(*far, 4.0)])
    assert len(masks) == 1                                                  # inside 3 x the ellipse
    rules = field(tmp_path, stars=[far], star_patches=True)
    rules.final_apertures = True
    table = rules.apply(patch_table(GALAXY), scene((*far, 4.0)), fwhm=PSF)
    assert [r for r in table if r["type"] == "M"] == []


def test_the_patch_of_a_detected_star_is_not_emptied_by_the_stars_mask_a_little_off():
    from astropy.table import Table
    table = Table(dict(RA_icrs=[150.0, 150.0, 150.0], DEC_icrs=[30.0, 30.0 + 1.3 / 3600, 30.0 + 2.0 / 3600],
                       flag=[4.0, 0.0, 0.0], type=["M", "T", "T"]))
    assert gaia.catalog.MATCH_RADIUS == size.STAR_OWN_ARCSEC
    assert size.mask_rows_of(table[1], table) == [] and len(size.mask_rows_of(table[2], table)) == 1
