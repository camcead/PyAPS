"""Foreground stars masked before sizing (seg2d_star_mask): synthetic fields, no network."""
import numpy as np
import pytest
from astropy.io import fits
from scipy import ndimage

from PyAPS import aps_ifu_beam as beam
from PyAPS import aps_ifu_gaia as gaia
from PyAPS import aps_ifu_patchmap as patchmap
from PyAPS import aps_ifu_size as size
from PyAPS import aps_ifu_starmask as starmask

from test_ifu_failures import capture_tasks, patch_table as class_table
from test_ifu_gaia import field, image, make_wcs, patch_table, sky


def disc(shape, x, y, r):
    return starmask.discs([x], [y], [r], shape)[0]


def test_a_filled_star_gives_back_the_light_under_it_and_no_data_where_none_was():
    y, x = np.indices((60, 60))
    light = 10.0 + 0.1 * x + 0.2 * y
    seen = light + 500.0 * np.exp(-0.5 * ((x - 30) ** 2 + (y - 30) ** 2) / 4.0)
    seen[30, 33] = np.nan
    out = starmask.fill(seen, disc(seen.shape, 30, 30, 8))
    assert np.isnan(out[30, 33])
    inside = disc(seen.shape, 30, 30, 8) & np.isfinite(seen)
    np.testing.assert_allclose(out[inside], light[inside], rtol=0.01)
    assert np.array_equal(out[~inside], seen[~inside], equal_nan=True)


def test_a_star_at_the_edge_is_filled_with_values_of_its_surroundings():
    from types import SimpleNamespace
    rng = np.random.default_rng(3)
    x, y = [v.ravel().astype(float) for v in np.meshgrid(np.arange(0, 60, 5.0), np.arange(0, 60, 5.0))]
    fibres = SimpleNamespace(x=x, y=y, value=100.0 + rng.normal(0, 10, len(x)), exposure=np.zeros(len(x), int),
                             radius=2.6)
    beam.fill_holes(fibres, [(-20.0, 30.0, 28.0), (30.0, -9.0, 15.0)])
    assert 60 < fibres.value.min() and fibres.value.max() < 140


def test_only_a_star_on_an_extended_source_is_excluded():
    shape = (100, 100)
    segmap = np.zeros(shape, int)
    segmap[disc(shape, 30, 30, 18)] = 1                        # a galaxy
    ring = disc(shape, 75, 75, 9) & ~disc(shape, 75, 75, 7)    # what is left of a star's own wings
    segmap[ring] = 2
    x, y, r = [36, 75, 75], [30, 75, 20], [6, 7, 6]
    masks = starmask.discs(x, y, r, shape)
    assert starmask.overlapping(segmap, [1, 2], masks, x, y, r) == [0]


def star_and_object(star_at, height, knot=0.0):
    """a galaxy centred at (45, 45), a star and, under the star, an extended knot; what `cores` says"""
    shape, fwhm = (90, 90), 5.6
    yy, xx = np.indices(shape)
    light = 50.0 * np.exp(-np.hypot(xx - 45, yy - 45) / 12.0)
    light += knot * np.exp(-0.5 * ((xx - star_at[0]) ** 2 + (yy - star_at[1]) ** 2) / (fwhm / 2.355 * 1.8) ** 2)
    light += np.random.default_rng(1).normal(0, 0.2, shape) + 1.0
    image_ = light + height * starmask.point_source(*star_at, shape, fwhm)
    x, y, radius = np.array([star_at[0]]), np.array([star_at[1]]), np.array([7.0])
    filled = starmask.fill(image_, disc(shape, star_at[0], star_at[1], 7.0))
    segmap = (filled > 3.0).astype(int)
    return starmask.cores(image_, filled, segmap, [1], x, y, radius, fwhm, [0])


@pytest.mark.parametrize("height", [20.0, 100.0, 1000.0, 10000.0])
def test_a_star_on_the_nucleus_is_left_in_the_galaxy(height):
    assert star_and_object((45.0, 45.0), height) == [0]
    assert star_and_object((47.0, 44.0), height) == [0]


@pytest.mark.parametrize("height", [20.0, 100.0, 1000.0, 10000.0])
def test_a_star_on_the_disc_of_the_galaxy_is_cut_out(height):
    assert star_and_object((65.0, 55.0), height) == []


def test_a_star_on_an_extended_knot_is_left_in_the_object():
    assert star_and_object((65.0, 55.0), 60.0, knot=60.0) == [0]


@pytest.mark.parametrize("on, beside, radius, crowd", [
    (30, 6, 3.0, True),         # a cluster: its stars take much of it and are rare beside it
    (60, 180, 5.0, True),       # a cluster that fills the field: nothing is left of the 'object' between its stars
    (30, 90, 3.0, False),       # a galaxy behind a rich field: as many stars beside it as on it
    (3, 0, 3.0, False),         # three stars on a galaxy take little of it
    (2, 0, 9.0, False),         # two bright stars: no crowd
])
def test_a_region_made_of_stars_is_no_extended_source(on, beside, radius, crowd):
    shape, rng = (120, 120), np.random.default_rng(4)
    segmap = np.where(disc(shape, 60, 60, 30), 7, 0)
    yy, xx = np.nonzero(disc(shape, 60, 60, 27))
    i = rng.choice(len(yy), on, replace=False)
    oy, ox = np.nonzero(~disc(shape, 60, 60, 35))
    j = rng.choice(len(oy), beside, replace=False)
    x, y = np.r_[xx[i], ox[j]].astype(float), np.r_[yy[i], oy[j]].astype(float)
    masks = [disc(shape, a, b, radius) for a, b in zip(x, y)]
    assert starmask.made_of_stars(segmap, [7], masks, x, y, np.ones(shape, bool)) == ([7] if crowd else [])


def test_no_star_of_a_cluster_is_masked():
    """through the stage's own step: the merged light of a cluster is one extended source"""
    shape, rng = (100, 100), np.random.default_rng(2)
    yy, xx = np.indices(shape)
    x, y = 50 + rng.normal(0, 11, 60), 50 + rng.normal(0, 11, 60)
    image = 40 * np.exp(-0.5 * np.hypot(xx - 50, yy - 50) ** 2 / 15 ** 2) + rng.normal(0, 1, shape)
    for a, b in zip(x, y):
        image += 200 * starmask.point_source(a, b, shape, 4.0)
    masks = starmask.discs(x, y, np.full(60, 4.0), shape)
    segmap = (ndimage.gaussian_filter(starmask.fill(image, starmask.union(masks, range(60), shape)), 2) > 5).astype(int)
    over = starmask.overlapping(segmap, [1], masks, x, y, np.full(60, 4.0))
    assert len(over) > 30                                                                       # the earlier rule
    assert starmask.made_of_stars(segmap, [1], masks, x, y, np.ones(shape, bool)) == [1]


def test_excluded_stars_get_the_mask_rows_and_no_other(tmp_path):
    rules = field(tmp_path, stars=[(130, 130), (40, 40)])
    rules.exclude({0: 3.5}, np.array([True, False]))
    out = rules.apply(patch_table((100, 100, 60), (40, 40, 8)), image())
    masks = out[out["type"] == "M"]
    assert len(masks) == 1 and masks["flag"][0] == gaia.MASK_FLAG
    assert masks["A_world"][0] * 3600 == pytest.approx(7.0)
    assert masks["RA_icrs"][0] == pytest.approx(sky(130, 130)[0])
    assert rules.is_star(out[2])                               # the free star is a target like any other
    assert fits.getheader(rules.sidecar(), 1)["STARMASK"] == "on"
    side = fits.getdata(rules.sidecar(), 1)
    assert list(side["excluded"]) == [True, False] and list(side["light_seen"]) == [True, False]
    from PyAPS import aps_ifu_prepare
    areas = aps_ifu_prepare.excluded_star_areas(rules, out[1], out)
    assert len(areas) == 1 and areas[0][2] == pytest.approx(7.0)
    assert aps_ifu_prepare.excluded_star_areas(None, out[1], out) is None


def test_the_gal_stage_leaves_an_excluded_star_out(tmp_path, monkeypatch):
    from PyAPS import aps_ifu_Gal

    table = class_table([(1, "T", 0.004), (2, "M", 0.001)])
    table["flag"][1] = size.STAR_MASK_FLAG
    table["DEC_icrs"][1] += 3.0 / 3600
    table["CLASS"][0] = ["STAR", "", ""]
    table["Z"][0] = [0.0001, np.nan, np.nan]
    table["ZERR"][0] = [1e-5, np.nan, np.nan]
    table["ZWARN"][0] = [0.0, np.nan, np.nan]
    tasks = capture_tasks(monkeypatch, aps_ifu_Gal, "ifu_Gal", table, tmp_path)
    assert len(tasks) == 1 and len(tasks[0]["mask_patch_area"]) == 1
    assert tasks[0]["mask_patch_area"][0][2] == pytest.approx(3.6)


def test_the_fibres_under_an_excluded_star_take_the_light_round_it():
    y, x = [v.ravel().astype(float) for v in np.mgrid[0:60:5, 0:60:5]]
    value = 2.0 + 0.1 * x
    value[(x == 30) & (y == 30)] = 500.0
    fibres = beam.Fibres(value.copy(), np.ones(len(x)), x, y, np.zeros(len(x), int), np.array([]), None, (60, 60),
                         1.3, 1.0)
    beam.fill_holes(fibres, [(30.0, 30.0, 6.0)])
    np.testing.assert_allclose(fibres.value, 2.0 + 0.1 * x, rtol=1e-6)


def test_gaia_entries_outside_the_observed_field_do_not_enter(tmp_path):
    rules = field(tmp_path, stars=[(50, 50), (153, 100), (190, 100)])      # G 15: a mask radius of 9 pixels
    footprint = np.zeros((200, 200), bool)
    footprint[:, :150] = True
    rules.restrict(footprint, starmask.radii_arcsec(rules.stars, 2.4) / 0.5)
    assert list(rules.where) == ["field", "wing"] and len(rules.stars["ra"]) == 2
    rules.exclude({1: 4.55}, np.array([True, False]))
    out = rules.apply(patch_table((50, 50, 8)), image())
    masks = out[out["type"] == "M"]
    assert len(masks) == 1 and masks["RA_icrs"][0] == pytest.approx(sky(153, 100)[0])      # the wing only
    side = fits.getdata(rules.sidecar(), 1)
    assert list(side["place"]) == ["field", "wing"] and len(side) == 2


def stage(tmp_path, **settings):
    """a preparation with only what _whole_field reads: a field of 100 x 100 pixels of 0.5 arcsec"""
    from PyAPS import aps_ifu_prepare

    out = aps_ifu_prepare.ifu_seg2d.__new__(aps_ifu_prepare.ifu_seg2d)
    cube = str(tmp_path / "cube.fits")
    fits.PrimaryHDU(header=fits.Header([("OBSMODE", "LIFU")])).writeto(cube, overwrite=True)
    out.infiles, out.outpath, out.headname, out.white_fill, out.seg2d_summary = [cube], str(tmp_path), "s", 1.0, {}
    out.area_regions, out.field_rules, out.star_mask = [], None, True
    out.whole_field, out.whole_field_share, out.whole_field_sources, out.keep_star_pixels = True, 0.5, True, False
    out.star_discs = [(40.0, 50.0, 6.0, starmask.EXCLUDED_STAR), (92.0, 92.0, 4.0, starmask.OTHER_STAR)]
    for name, value in settings.items():
        setattr(out, name, value)
    return out


def table_of(*rows):
    """patch rows (x, y, diameter in pixels) on the grid of make_wcs, as T rows with ids 1.."""
    table = patch_table(*[(x, y, d * 0.5) for x, y, d in rows])
    table.remove_row(0)
    return table


@pytest.mark.parametrize("keep, sources", [(False, True), (True, True), (False, False)])
def test_a_galaxy_over_half_the_field_is_analysed_over_the_whole_field(tmp_path, keep, sources):
    footprint = np.zeros((200, 200), bool)
    footprint[:100, :100] = True
    step = stage(tmp_path, keep_star_pixels=keep, whole_field_sources=sources)
    table = table_of((50, 50, 90.0), (90, 12, 10.0))
    step._whole_field(table, make_wcs(), footprint)
    [area] = step.area_regions
    analysis = area["region"]
    assert area["analysis"] and area["aperture"] == patchmap.aperture_of(table[0])
    assert analysis[2, 2] and not analysis[150, 150]                      # a corner outside the ellipse, in the field
    assert analysis[50, 40] == keep and analysis[92, 92] == keep          # the star pixels
    assert analysis[12, 90] == sources                                    # the other source
    assert step.seg2d_summary["whole_field"]["patch_id"] == 1
    assert step.map_extra["header"]["KEEPSTAR"] == keep and step.map_extra["header"]["WFID"] == 1
    assert step.map_extra["leftout"][50, 40] == starmask.EXCLUDED_STAR


def test_a_galaxy_below_the_share_keeps_its_ellipse(tmp_path):
    footprint = np.zeros((200, 200), bool)
    footprint[:100, :100] = True
    step = stage(tmp_path)
    step._whole_field(table_of((50, 50, 40.0)), make_wcs(), footprint)
    assert step.area_regions == [] and step.map_extra["header"]["WFID"] == 0


def test_the_stages_take_the_analysis_spaxels_of_the_map(tmp_path):
    table = table_of((50, 50, 90.0))
    row = table[0]
    path = tmp_path / "s_patchmap.fits"
    owner = np.zeros((200, 200), np.int32)
    spaxels = np.array([0, 5, 77], np.int32)
    patchmap.write_map(path, [dict(id=1, type="T", aperture=patchmap.aperture_of(row), spaxels=spaxels, area=True,
                                   analysis=True, rule="field")], owner, header=dict(KEEPSTAR=True))
    targets = tmp_path / "s_targets.fits"
    fits.table_to_hdu(table).writeto(targets)
    patchmap._mark(targets, path.name)
    regions = patchmap.PatchRegions(targets)
    ids, aperture, is_area = regions.for_row(row, patchmap.aperture_of(row, 3.0))
    assert list(ids) == [1, 6, 78] and is_area and aperture == patchmap.aperture_of(row)
    assert regions.keep_stars
