"""Touching detections (seg2d_touching = dip), on synthetic images."""
import numpy as np

from PyAPS import aps_ifu_touch as touch

SHAPE = (100, 100)


def blob(x, y, sigma, peak):
    yy, xx = np.indices(SHAPE)
    return peak * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma ** 2))


def halves(image, column):
    """a segmentation that cuts everything above 1 along `column`"""
    segmap = np.where(image > 1.0, 1, 0).astype(np.int32)
    segmap[:, column:][segmap[:, column:] > 0] = 2
    objects = np.zeros(2, dtype=[(n, float) for n in ("x", "y", "a", "b", "theta", "flux", "peak", "npix")])
    for k in (1, 2):
        for name, value in touch.measure(image, segmap == k).items():
            objects[name][k - 1] = value
    return segmap, objects


def test_one_object_cut_in_two_is_joined():
    image = blob(45, 50, 10.0, 50.0) + blob(62, 50, 10.0, 40.0)        # no real dip between them
    segmap, objects = halves(image, 54)
    out, joined, own = touch.resolve(image, segmap, objects, image, 1.0)
    assert len(out) == 1 and joined.max() == 1 and own == {}
    assert 45 < out["x"][0] < 62 and out["npix"][0] == (segmap > 0).sum()


def test_a_faint_piece_that_touches_two_galaxies_does_not_make_them_one():
    image = blob(35, 50, 6.0, 60.0) + blob(62, 50, 6.0, 50.0)     # a deep dip between them
    segmap, _two = halves(image, 48)
    segmap[:, 47:51][image[:, 47:51] > 0.5] = 3             # a narrow bridge: no real dip from it to either
    objects = np.zeros(3, dtype=_two.dtype)
    for k in (1, 2, 3):
        for name, value in touch.measure(image, segmap == k).items():
            objects[name][k - 1] = value
    out, joined, _own = touch.resolve(image, segmap, objects, image, 1.0)
    assert len(out) == 2 and joined[50, 35] != joined[50, 62]
    assert set(np.unique(joined)) == {0, 1, 2}


def test_a_companion_keeps_its_own_light_and_not_the_halo():
    image = blob(35, 50, 8.0, 100.0) + blob(70, 50, 4.0, 30.0) + blob(35, 50, 25.0, 6.0)
    segmap, objects = halves(image, 57)
    out, _new, own = touch.resolve(image, segmap, objects, image, 1.0)
    assert len(out) == 2 and list(own) == [1]
    assert own[1][50, 70] and own[1].sum() < (segmap == 2).sum()


def test_a_line_knot_makes_its_galaxy_grow_and_is_its_child(monkeypatch):
    from astropy.table import Table
    from astropy.wcs import WCS

    from PyAPS import aps_ifu_gaia, aps_ifu_patchmap
    from PyAPS import aps_ifu_prepare as P

    wcs = WCS(naxis=2)
    wcs.wcs.ctype, wcs.wcs.crval = ["RA---TAN", "DEC--TAN"], [180.0, 30.0]
    wcs.wcs.cdelt, wcs.wcs.crpix = [-0.5 / 3600, 0.5 / 3600], [50.0, 50.0]
    monkeypatch.setattr(P.aps_cube_corrections, "reference_cube", lambda files: "cube")
    monkeypatch.setattr(P.aps_ifu_starmask, "beam_arcsec", lambda cube: 3.0)
    centres = [wcs.pixel_to_world_values(x, 50) for x in (40, 58, 90)]
    for children in (True, False):
        table = Table(dict(id=[1, 2, 3], RA_icrs=[float(c[0]) for c in centres],
                           DEC_icrs=[float(c[1]) for c in centres], A_world=[16 / 3600, 4 / 3600, 4 / 3600],
                           B_world=[16 / 3600, 4 / 3600, 4 / 3600], angle=[0.0, 0.0, 0.0], type=["T", "T", "T"]))
        o = object.__new__(P.ifu_seg2d)
        o.extc_wcs, o.observed, o.infiles, o.map_extra = wcs, np.ones(SHAPE, bool), [], None
        yy, xx = np.indices(SHAPE)
        o.line_regions = [np.hypot(xx - x, yy - 50) <= 4 for x in (58, 90)]
        # the areas are made by the step that runs before the links: it grows each region into an array of its own
        o.area_regions, o.seg2d_summary = [], dict(psf_arcsec=3.0)
        o.touch_own = {k: r for k, r in zip((1, 2), o.line_regions)}
        o._touch_ellipses(table, Table(dict(id=[1, 2, 3], label=[1, 2, 3])))
        assert len(o.area_regions) == 2 and all(a["region"] is not r for a in o.area_regions for r in o.line_regions)
        o.line_children = children
        o._link_lines(table)
        galaxy = aps_ifu_gaia.ellipse_pixels(wcs, SHAPE, table["RA_icrs"][0], table["DEC_icrs"][0],
                                             table["A_world"][0] * 3600, table["B_world"][0] * 3600,
                                             table["angle"][0])
        assert (galaxy & o.line_regions[0]).sum() >= 0.98 * o.line_regions[0].sum()
        assert list(table["id"]) == ([1, 2, 3] if children else [1, 3])
        parents = [a["parent_id"] for a in o.area_regions[:2 if children else 1]]
        assert parents == ([1, 0] if children else [0])
