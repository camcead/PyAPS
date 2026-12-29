"""Foreground stars masked before sizing (seg2d_star_mask): synthetic fields, no network."""
import numpy as np
import pytest
from astropy.io import fits

from PyAPS import aps_ifu_beam as beam
from PyAPS import aps_ifu_gaia as gaia
from PyAPS import aps_ifu_size as size
from PyAPS import aps_ifu_starmask as starmask

from test_ifu_failures import capture_tasks, patch_table as class_table
from test_ifu_gaia import field, image, patch_table, sky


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


def test_only_a_star_on_an_extended_source_is_excluded():
    shape = (100, 100)
    segmap = np.zeros(shape, int)
    segmap[disc(shape, 30, 30, 18)] = 1                        # a galaxy
    ring = disc(shape, 75, 75, 9) & ~disc(shape, 75, 75, 7)    # what is left of a star's own wings
    segmap[ring] = 2
    x, y, r = [36, 75, 75], [30, 75, 20], [6, 7, 6]
    masks = starmask.discs(x, y, r, shape)
    assert starmask.overlapping(segmap, [1, 2], masks, x, y, r) == [0]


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
