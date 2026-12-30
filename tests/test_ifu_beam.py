"""Point sources from single-exposure fibres with a measured noise (aps_ifu_beam): made-up fibres, no files."""
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from PyAPS import aps_ifu_beam as beam
from PyAPS import aps_ifu_exclusion as exclusion
from PyAPS import aps_ifu_patchmap as patchmap
from PyAPS import aps_ifu_segment as seg

SHAPE, PIX = (90, 90), 0.5


def header():
    h = fits.Header()
    h.update(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=150.0, CRVAL2=30.0, CRPIX1=45.5, CRPIX2=45.5,
             CD1_1=-PIX / 3600, CD2_2=PIX / 3600, CD1_2=0.0, CD2_1=0.0, CUNIT1="deg", CUNIT2="deg", RADESYS="ICRS")
    return h


def made(sources=(), seed=0, gain=(1.0, 1.0, 1.0), offset=(0.0, 0.0, 0.0), bad=(), noise=1.0, blobs=()):
    """fibres of 2.6 arcsec on a hexagonal pattern, three exposures moved by the dither; noise of one unit and point
    sources (x, y, flux); the reported error is half the real one"""
    rng = np.random.default_rng(seed)
    step = 2.7 / PIX
    centres = [(x + (row % 2) * step / 2, row * step * 0.866) for row in range(int(90 / step / 0.866) + 1)
               for x in np.arange(0, 90, step)]
    x, y, k = [], [], []
    for exposure, (dx, dy) in enumerate(((0.0, 0.0), (step / 2, step * 0.29), (0.0, step * 0.58))):
        for cx, cy in centres:
            if 5 <= cx + dx <= 85 and 5 <= cy + dy <= 85:
                x.append(cx + dx)
                y.append(cy + dy)
                k.append(exposure)
    x, y, k = np.array(x), np.array(y), np.array(k)
    value = rng.normal(0.0, noise, x.size)
    distance, share = beam.beam_profile(1.0, 1.3)
    for sx, sy, flux in sources:
        value = value + flux * np.interp(np.hypot(x - sx, y - sy) * PIX, distance, share, right=0.0)
    value = value * np.asarray(gain)[k] + np.asarray(offset)[k]
    for sx, sy, sigma, level in blobs:             # smooth light: width in pixels, value of a fibre at the centre
        value = value + level * np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / (2.0 * sigma ** 2))
    for where, light in bad:
        value[where] = light
    sky = [rng.normal(0.0, noise, 60) * gain[k] + offset[k] for k in range(3)]
    return beam.Fibres(value, 0.5 * noise * np.asarray(gain)[k], x, y, k, sky, header(), SHAPE, 1.3)


def test_the_exposures_get_one_scale_the_bad_fibre_goes_and_the_noise_is_measured():
    lights = [(30.0, 30.0, 300.0), (60.0, 55.0, 500.0), (45.0, 65.0, 200.0)]
    fibres = made(lights, gain=(1.0, 1.3, 0.9), bad=((100, -200.0), (400, 200.0)))
    total = len(fibres.value)
    noise, record = beam.clean(fibres)
    assert record["bad_fibres"] == 2 and len(fibres.value) == total - 2       # the two planted, no other
    assert fibres.value.min() > -50 and not np.any((np.abs(fibres.value - 150.0) < 50) & (noise["sigma"] > 0)
                                                    & (np.hypot(fibres.x - 60, fibres.y - 55) * PIX > 8)
                                                    & (np.hypot(fibres.x - 30, fibres.y - 30) * PIX > 8)
                                                    & (np.hypot(fibres.x - 45, fibres.y - 65) * PIX > 8))
    gain = np.array(record["gain"])
    assert np.allclose(gain / gain[0], [1.0, 1.3, 0.9], atol=0.15)      # three stars: about 10 per cent
    assert 1.4 < record["f"] < 2.6 and record["exposures"] == 3          # the error given was half the real one
    assert noise["sigma"].shape == fibres.value.shape


def test_the_threshold_leaves_half_a_peak_per_noise_image():
    rng = np.random.default_rng(5)
    values = rng.normal(3.0, 0.5, 4000)
    t = beam.null_threshold(values, 80)
    assert (values > t).sum() == 40 and beam.null_threshold([], 80) == beam.THRESHOLD_FLOOR


def test_a_point_source_is_found_and_noise_gives_few_false_ones():
    fibres = made([(40.0, 45.0, 60.0)], seed=1)
    noise, record = beam.clean(fibres)
    detector = beam.Detector(fibres, noise, images=40, made_up=120)
    table = beam.source_table(detector, record)
    near = np.hypot(table["x"] - 40.0, table["y"] - 45.0) * PIX <= 2.0
    assert near.sum() == 1 and (~near).sum() <= 2
    assert table.meta["THRESH"] >= beam.THRESHOLD_FLOOR and table.meta["NEXP"] == 3
    assert detector.depth["snr50"] is not None


def test_run_writes_beside_the_patch_tables_and_leaves_them(tmp_path, monkeypatch):
    monkeypatch.setattr(beam, "load_fibres", lambda infiles, **flags: made([(40.0, 45.0, 60.0)], seed=2))
    patches = tmp_path / "x_targets.fits"
    Table(dict(id=[1])).write(patches)
    before = patches.read_bytes()
    (tmp_path / "x_seg2d_summary.json").write_text('{"mode": "sep"}')
    cube, mifu = str(tmp_path / "cube.fits"), str(tmp_path / "mifu.fits")
    for path, mode in ((cube, "LIFU"), (mifu, "mIFU")):
        fits.PrimaryHDU(header=fits.Header([("OBSMODE", mode)])).writeto(path)
    assert beam.run([mifu], tmp_path, "x", beam=True) is None and not (tmp_path / "x_beam_sources.fits").exists()
    record = beam.run([cube], tmp_path, "x", beam=False)
    assert not (tmp_path / "x_beam_sources.fits").exists() and record["exposures"] == 3
    beam.run([cube], tmp_path, "x", beam=True)
    assert (tmp_path / "x_beam_sources.fits").is_file() and patches.read_bytes() == before
    summary = (tmp_path / "x_seg2d_summary.json").read_text()
    assert '"mode": "sep"' in summary and '"fibre_noise"' in summary


def held_by_ellipse(region, pixscale=PIX):
    """share of a region inside the ellipse its patch gets: the smallest one round it and the margin"""
    grown = exclusion.grow(region, exclusion.margin_arcsec(1.0) / pixscale)
    x, y, a, b, angle = seg.enclosing_ellipse(grown, pixscale, 1e-3)
    return seg.inside_ellipse(region.shape, x, y, a, b, angle, pixscale)[grown].mean()


def test_parents_hold_point_sources_and_the_smooth_light_a_plane_takes_away():
    fibres = made([(25.0, 25.0, 80.0), (65.0, 25.0, 60.0)], seed=4, blobs=[(45.0, 62.0, 9.0, 4.0)])
    noise, _record = beam.clean(fibres)
    point = beam.Detector(fibres, noise, images=40, made_up=120, false=0.25)
    light = beam.Detector(fibres, noise, images=40, made_up=120, false=0.25, plane=False)
    objects, segmap, areas, info = beam.parents(point, light)
    assert len(objects) == len(areas) == info["n_parents"] == segmap.max()
    stars = [int(segmap[25, 25]), int(segmap[25, 65])]
    assert all(stars) and stars[0] != stars[1]
    smooth = int(segmap[62, 45])
    assert smooth and smooth not in stars
    # the plane takes the smooth light away: the point sources alone hold much less of it than the parent does
    yy, xx = np.indices(SHAPE)
    discs = np.zeros(SHAPE, bool)
    for x, y, *_rest in point.detect():
        discs |= np.hypot(xx - x, yy - y) <= 0.5 * point.fwhm
    truth = np.hypot(xx - 45, yy - 62) <= 12
    assert (segmap == smooth)[truth].mean() > 0.9 > 2 * discs[truth].mean()
    for area in areas:                       # nothing detected is lost by the ellipse, and there is a margin
        assert held_by_ellipse(area["region"]) == 1.0
        assert area["rule"] == "parent" and area["margin"] == pytest.approx(2.6) and area["parent"] == -1


def test_a_field_of_noise_gives_few_parents_and_an_mifu_bundle_none(tmp_path, monkeypatch):
    fibres = made(seed=7)
    noise, _record = beam.clean(fibres)
    point = beam.Detector(fibres, noise, images=40, made_up=60, false=0.25)
    light = beam.Detector(fibres, noise, images=40, made_up=60, false=0.25, plane=False)
    assert len(beam.parents(point, light)[0]) <= 2
    mifu = str(tmp_path / "mifu.fits")
    fits.PrimaryHDU(header=fits.Header([("OBSMODE", "mIFU")])).writeto(mifu)
    monkeypatch.setattr(beam.aps_ifu_collapse, "cube_grid", lambda infiles: (SHAPE, header()))
    monkeypatch.setattr(beam, "load_fibres", lambda *a, **k: pytest.fail("an mIFU bundle is not segmented"))
    objects, segmap, areas, info = beam.segment([mifu])
    assert len(objects) == 0 and areas == [] and segmap.shape == SHAPE and segmap.max() == 0 and info["mifu"]


def test_the_preparation_makes_parent_rows_that_take_no_size_factor(tmp_path, monkeypatch):
    from PyAPS import aps_ifu_prepare

    monkeypatch.setattr(beam, "load_fibres", lambda infiles, **flags: made(
        [(25.0, 25.0, 80.0)], seed=4, blobs=[(45.0, 62.0, 9.0, 4.0)]))
    cube = str(tmp_path / "cube.fits")
    fits.PrimaryHDU(header=fits.Header([("OBSMODE", "LIFU")])).writeto(cube)
    stage = aps_ifu_prepare.ifu_seg2d.__new__(aps_ifu_prepare.ifu_seg2d)
    wcs = beam.WCS(header())
    white = tmp_path / "x_white.fits"
    fits.writeto(white, np.ones(SHAPE, np.float32), header())
    stage.infiles, stage.white_flags, stage.region = [cube], {}, "parents"
    stage.extc_wcs, stage.whiteimage, stage.outpath, stage.headname = wcs, str(white), tmp_path, "x"
    stage.icrs_param = dict(RA_CENT=150.0, DEC_CENT=30.0, RA_WIDTH=0.01, DEC_WIDTH=0.01)
    stage.gaia_stars, stage.mask_stars, stage.field_rules, stage._class_ntop = None, False, None, 3
    stage.radii_factor = 8.0
    stage.objects, stage.segmap = stage._parents_extract(np.ones(SHAPE))
    monkeypatch.setattr(aps_ifu_prepare, "whole_field_axes", lambda infiles, a, b: (a, b))
    table = stage.create_aps_targets()
    targets = table[table["type"] == "T"]
    assert len(targets) == len(stage.area_regions) >= 2 and table.meta[exclusion.MARGIN_CARD] == 2.6
    for area in stage.area_regions:
        row = next(r for r in targets
                   if np.allclose(patchmap.aperture_of(r), area["aperture"], rtol=0.0, atol=1e-7))
        x, y = wcs.world_to_pixel_values(row["RA_icrs"], row["DEC_icrs"])
        inside = seg.inside_ellipse(SHAPE, float(x), float(y), row["A_world"] * 3600, row["B_world"] * 3600,
                                    row["angle"], PIX)
        assert inside.ravel()[area["spaxels"]].all()                 # P1: no pixel of a parent is left out
    assert fits.getheader(stage.targets_fname, 1)[exclusion.MARGIN_CARD] == 2.6


def arms_of(sources, blobs=(), seed=4):
    """the white light and the two arms of one made-up field: the same sources, noise of their own"""
    return [made(sources, seed=seed + k, blobs=blobs) for k in range(3)]


def test_two_blended_stars_become_two_children_and_the_parent_keeps_its_pixels():
    stars = [(40.0, 45.0, 120.0), (48.0, 45.0, 100.0)]                  # 4 arcsec apart: one region, two sources
    white, blue, red = arms_of(stars)
    noise, _record = beam.clean(white)
    point = beam.Detector(white, noise, images=40, made_up=120, false=0.25)
    light = beam.Detector(white, noise, images=40, made_up=120, false=0.25, plane=False)
    objects, segmap, areas, _info = beam.parents(point, light)
    assert len(areas) == 1 and areas[0]["blend"]
    both = [beam.ArmTest(blue), beam.ArmTest(red)]
    more, map2, found = beam.children(point, objects, segmap, areas, both)
    assert len(found) == 3 and [a["rule"] for a in found] == ["parent", "child", "child"]
    assert np.array_equal(found[0]["region"], areas[0]["region"]) and not found[0]["blend"]      # only add
    for child, (x, y, _flux) in zip(sorted(found[1:], key=lambda a: a["peaks"][0][0]), stars):
        assert child["parent"] == 0 and child["region"][int(y), int(x)]
        assert np.all(areas[0]["region"][child["region"]])
    assert sorted(np.unique(map2[map2 > 0])) == [1, 2, 3]
    # a source that one arm does not show gets no patch of its own; the parent says it may be a blend
    red_without = made(stars[:1], seed=6)
    _more, _map, kept = beam.children(point, objects, segmap, areas, [both[0], beam.ArmTest(red_without)])
    assert len(kept) == 1 and kept[0]["blend"]


def test_on_a_galaxy_only_compact_sources_away_from_its_middle_become_children():
    stars = [(34.0, 45.0, 60.0), (58.0, 45.0, 60.0)]
    galaxy = [(45.0, 45.0, 11.0, 8.0)]
    nucleus = [(45.0, 45.0, 60.0)]
    white, blue, red = arms_of(stars + nucleus, blobs=galaxy, seed=11)
    noise, _record = beam.clean(white)
    point = beam.Detector(white, noise, images=40, made_up=120, false=0.25)
    light = beam.Detector(white, noise, images=40, made_up=120, false=0.25, plane=False)
    objects, segmap, areas, _info = beam.parents(point, light)
    k = next(i for i, a in enumerate(areas) if a["region"][45, 45])
    host = areas[k]
    assert host["smooth"] and np.hypot(host["centre"][0] - 45, host["centre"][1] - 45) <= 4
    both = [beam.ArmTest(blue), beam.ArmTest(red)]
    _more, _map, found = beam.children(point, objects, segmap, areas, both)
    kids = [a for a in found if a["rule"] == "child" and a["parent"] == k]
    for x, y, _flux in stars:                               # each star on the galaxy has a patch of its own
        assert any(a["region"][int(y), int(x)] for a in kids)
    assert not any(a["region"][45, 45] for a in kids)       # the middle of the galaxy is the parent itself
    assert np.array_equal(found[k]["region"], host["region"])
    # full of catalogued stars, densely: a star cluster, whose middle is a source like any other
    crowd = [(30.0 + i % 8 * 4, 35.0 + i // 8 * 4) for i in range(48)]
    _more, _map, found = beam.children(point, objects, segmap, areas, both, crowd)
    assert any(a["rule"] == "child" and a["region"][45, 45] for a in found)


def test_the_wings_of_stars_do_not_join_them_into_one_parent():
    stars = [(25.0, 45.0, 3000.0), (48.0, 45.0, 3000.0), (70.0, 45.0, 3000.0)]       # 11 arcsec apart, bright
    fibres = made(stars, seed=9)
    noise, _record = beam.clean(fibres)
    point = beam.Detector(fibres, noise, images=40, made_up=120, false=0.25)
    light = beam.Detector(fibres, noise, images=40, made_up=120, false=0.25, plane=False)
    _objects, segmap, areas, _info = beam.parents(point, light)
    held = [int(segmap[int(y), int(x)]) for x, y, _flux in stars]
    assert all(held) and len(set(held)) == 3 and not any(areas[k - 1]["smooth"] for k in held)


def test_a_source_only_one_exposure_shows_is_kept_when_both_arms_show_it():
    fibres = made([(40.0, 45.0, 60.0)], seed=1)
    noise, record = beam.clean(fibres)
    detector = beam.Detector(fibres, noise, images=40, made_up=120)
    detector.second = 1e9                                   # nothing shows without its best exposure
    assert detector.detect() == []
    kept = detector.detect(lambda x, y: np.hypot(x - 40, y - 45) * PIX <= 2.0)
    assert len(kept) == 1


def test_a_refined_position_stays_inside_the_image():
    snr = np.zeros((6, 8))
    snr[5, 7], snr[5, 6], snr[4, 7] = 9.0, 1.0, 1.0          # a peak in the last pixel, rising outwards
    assert beam._refine(snr, 7, 5) == (7.0, 5.0)


@pytest.mark.parametrize("holes, used", [(0.05, "parents"), (0.5, "ellipse")])
def test_a_field_with_holes_keeps_the_ellipses(tmp_path, monkeypatch, holes, used):
    from PyAPS import aps_ifu_collapse, aps_ifu_prepare
    white = str(tmp_path / "white.fits")
    fits.writeto(white, np.ones((40, 40), dtype=np.float32))
    monkeypatch.setattr(aps_ifu_collapse, "build_white", lambda *a, **k: white)
    monkeypatch.setattr(aps_ifu_prepare.ifu_seg2d, "wcs_info", lambda self, frame: (None, None))
    monkeypatch.setattr(aps_ifu_prepare.ifu_seg2d, "create_aps_targets", lambda self: None)
    stage = aps_ifu_prepare.ifu_seg2d(["cube.fit"], "s", str(tmp_path), white_src="APS", search_gaia=False,
                                      extract=False, region="parents", holes=holes)
    assert stage.region == used


def test_a_place_on_the_slope_of_a_brighter_source_is_no_source_of_its_own():
    y, x = np.indices((41, 61))
    cusp = 100.0 * np.exp(-np.hypot(x - 20, y - 20) / 6.0)
    assert not beam._dips(cusp, (20, 20), (32, 20))
    second = cusp + 30.0 * np.exp(-0.5 * ((x - 36) ** 2 + (y - 20) ** 2) / 4.0)
    assert beam._dips(second, (20, 20), (36, 20))
