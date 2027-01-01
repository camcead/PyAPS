"""seg3d on what seg2d leaves (aps_ifu_seg3d_residual): made-up fields, no real data."""
import numpy as np
import pytest

from PyAPS import aps_ifu_seg3d_residual as X
from PyAPS import aps_ifu_sources as src

WAVE = 4500.0 + 0.5 * np.arange(1800)


def made_up(sources=(), seed=1, only_exposure=None, only_fibre=False):
    """three dithered exposures of a hexagonal array, noise one, and point sources (x, y, [(wave, S/N)])"""
    rng = np.random.default_rng(seed)
    F = src.Field()
    pitch, F.pixscale, F.diameter, F.seeing = 6.2, 0.5, 2.6, 1.2
    F.fwhm = float(np.hypot(F.diameter, F.seeing)) / F.pixscale
    F.shape = (90, 90)
    x, y = [v.ravel().astype(float) for v in np.meshgrid(np.arange(14), np.arange(16))]
    x, y = (x + 0.5 * (y % 2)) * pitch + 3, y * pitch * np.sqrt(0.75) + 3
    order = rng.permutation(len(x))
    F.x, F.y = (np.concatenate([v + d for d in shift]) for v, shift in ((x, (0, 3.1, 0)), (y, (0, 1.8, 3.6))))
    F.e, F.fid = np.repeat(np.arange(3), len(x)), np.tile(order, 3)
    F.use, F.star = np.ones(len(F.x), bool), np.zeros(len(F.x), bool)
    flux = rng.standard_normal((len(F.x), len(WAVE))).astype("f4")
    profile, sigma = src.point_source(F), 2.0 / 2.3548 / 0.5
    for sx, sy, lines in sources:
        share = src.fibre_response(F, profile, F.x - sx, F.y - sy)
        if only_exposure is not None:
            share = share * (F.e == only_exposure)
        if only_fibre:
            share = share * (F.fid == F.fid[np.argmin(np.hypot(F.x - sx, F.y - sy))])
        for wave, sn in lines:
            line = np.exp(-0.5 * ((WAVE - wave) / (sigma * 0.5)) ** 2)
            flux += (sn * np.outer(share, line) / np.sqrt((share ** 2).sum() * (line ** 2).sum())).astype("f4")
    F.arms = [(WAVE, flux, np.ones(flux.shape, bool))]
    F.sky_arms, F.v = [], np.ones(len(F.x))
    return F


def run(F, monkeypatch, patches=None):
    monkeypatch.setattr(src, "on_pixels", lambda F, v, use=None: np.full(F.shape, float(np.median(v))))
    patches = np.zeros(F.shape, bool) if patches is None else patches
    return X.search_field(F, "LOWRES", patches, nslide=4)


def test_two_lines_are_found_once_at_their_place_and_wavelengths(monkeypatch):
    R, area, r = run(made_up([(40, 42, [(4712.0, 14), (5120.0, 12)])]), monkeypatch)
    found, limit = X.accepted(r)
    assert len(found) == 1 and limit >= X.PAIR_SNR
    assert np.hypot(found[0]["x"] - 40, found[0]["y"] - 42) < 2
    assert sorted(l["wave"] for l in found[0]["lines"][:2]) == pytest.approx([4712.0, 5120.0], abs=1.1)
    region = X.region_of(R, found[0], area)
    assert region[42, 40] and np.pi / 4 * R.F.fwhm ** 2 * 0.8 < region.sum() < 400


@pytest.mark.parametrize("sources, more", [
    ((), {}),
    ([(40, 42, [(4712.0, 20)])], {}),                                           # one line
    ([(40, 42, [(4712.0, 14)]), (60, 42, [(5120.0, 14)])], {}),                 # two places
    ([(40, 42, [(4712.0, 20), (5120.0, 20)])], dict(only_exposure=1)),          # one exposure
    ([(40, 42, [(4712.0, 20), (5120.0, 20)])], dict(only_fibre=True)),          # one physical fibre
    ([(40, 42, [(4712.0, -14), (5120.0, -14)])], {})])                          # not emission
def test_nothing_is_accepted_without_two_lines_in_several_exposures_and_fibres(monkeypatch, sources, more):
    _R, _area, r = run(made_up(sources, **more), monkeypatch)
    assert X.accepted(r)[0] == []


def test_a_place_inside_a_patch_is_not_searched(monkeypatch):
    patches = np.zeros((90, 90), bool)
    patches[32:52, 30:50] = True
    _R, area, r = run(made_up([(40, 42, [(4712.0, 14), (5120.0, 12)])]), monkeypatch, patches)
    assert not (area & patches).any() and X.accepted(r)[0] == []


def test_lines_that_the_turned_copy_also_has_are_not_accepted(monkeypatch):
    F = made_up([(40, 42, [(4712.0, 9), (5120.0, 9)]), (58.6, 42, [(4712.0, -16), (5120.0, -16)])])
    _R, _area, r = run(F, monkeypatch)
    assert r["flipped"] and X.accepted(r)[0] == []


def test_forced_measurement_sees_the_source_in_another_visit_and_not_beside_the_lines(monkeypatch):
    first = made_up([(40, 42, [(4712.0, 14), (5120.0, 12)])])
    _R, _area, r = run(first, monkeypatch)
    q = X.accepted(r)[0][0]
    other = X.Residual(made_up([(40, 42, [(4712.0, 14), (5120.0, 12)])], seed=9), "LOWRES")
    shifts = np.r_[0.0, np.arange(12, 60, 6.0)]
    sn, expected = X.forced(other, q["x"], q["y"], q["lines"][:2], shifts)
    assert expected[0] == pytest.approx(sn[0], abs=4)
    assert sn[0].min() > 7 and np.nanmax(sn[1:].min(1)) < 4


def test_sky_lines_fixed_wavelengths_arm_ends_and_the_overlap_are_left_out():
    blue, red = np.arange(3600, 5950, 0.5), np.arange(5825, 9505, 0.5)
    b, r = X.searched_waves([blue, red], "LOWRES")
    assert not b[blue < 3700].any() and not b[blue >= 5825].any() and not b[np.abs(blue - 5577.4) < 2].any()
    assert not r[red < 5950].any() and not r[np.abs(red - 6188) < 3].any() and r[np.abs(red - 6700) < 1].all()


def test_forced_does_not_measure_where_a_wavelength_is_left_out(monkeypatch):
    R = X.Residual(made_up(), "LOWRES")
    line = dict(arm=0, wave=4520.0, width=4.0)
    assert np.isnan(X.forced(R, 40, 42, [line])[0]).all()


def test_a_whole_object_is_searched_and_its_sources_are_not():
    galaxy, knot, alone = (np.zeros((60, 60), bool) for _ in range(3))
    galaxy[5:45, 5:45], knot[10:16, 10:16], alone[50:56, 50:56] = True, True, True
    sources, objects = X.patch_mask((60, 60), [galaxy, knot, alone], [(30, 55, 3.0, 1)])
    assert (objects == galaxy).all() and sources[12, 12] and sources[52, 52] and sources[55, 30]
    assert not sources[30, 30]


def test_the_wing_of_a_source_of_seg2d_is_not_a_source_of_its_own(monkeypatch):
    bright = [(4712.0, 90), (5120.0, 80)]
    patches = np.zeros((90, 90), bool)
    patches[38:47, 36:45] = True                    # a patch too small for the light of its source
    _R, _area, r = run(made_up([(40, 42, bright)]), monkeypatch, patches)
    assert X.accepted(r)[0] == []
    _R, _area, r = run(made_up([(40, 42, bright), (40, 60, [(4712.0, 25), (5120.0, 25)])]), monkeypatch, patches)
    found = X.accepted(r)[0]
    assert len(found) == 1 and np.hypot(found[0]["x"] - 40, found[0]["y"] - 60) < 2


@pytest.mark.parametrize("sign", (1, -1))
def test_a_line_beside_a_much_brighter_one_on_the_slit_is_not_believed(monkeypatch, sign):
    F = made_up([(40, 42, [(4712.0, 14), (5120.0, 14)])])
    R, _area, r = run(F, monkeypatch)
    assert len(X.accepted(r)[0]) == 1
    line = dict(r["sources"][0]["lines"][0])
    fibre = np.argmin(np.hypot(F.x - line["x"], F.y - line["y"]))
    beside = np.flatnonzero((F.e == F.e[fibre]) & (np.abs(F.fid - F.fid[fibre]) == 1)
                            & (np.hypot(F.x - line["x"], F.y - line["y"]) > R.reach))
    g = R.filtered(line["arm"], line["width"])[0]
    g[beside[0], line["channel"]] = sign * 20 * g[:, line["channel"]].max()
    line.pop("stands")
    assert not X.stands(R, line)


def _list_on_disk(tmp_path, places, shape=(60, 60)):
    """the file of `run` for made-up sources (x, y), each a disc of radius 4 pixels of 0.5 arcsec"""
    from astropy.io import fits
    from astropy.table import Table
    from astropy.wcs import WCS

    wcs = WCS(naxis=2)
    wcs.wcs.ctype, wcs.wcs.crval, wcs.wcs.crpix = ["RA---TAN", "DEC--TAN"], [150.0, 20.0], [30.0, 30.0]
    wcs.wcs.cdelt, wcs.wcs.radesys = [-0.5 / 3600, 0.5 / 3600], "ICRS"
    label, (y, x) = np.zeros(shape, np.int16), np.mgrid[:shape[0], :shape[1]]
    for n, (px, py) in enumerate(places):
        label[np.hypot(x - px, y - py) <= 4] = n + 1
    table = Table(dict(id=np.arange(len(places)) + 1, X=[float(p[0]) for p in places], Y=[float(p[1]) for p in places]))
    path = tmp_path / "x_seg3d_residual.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.table_to_hdu(table),
                  fits.ImageHDU(label, wcs.to_header(), name="PATCH")]).writeto(path)
    return path, label, wcs


def _one_row_table(ra, dec, flag=0.0):
    from astropy import units as u
    from astropy.table import Table

    t = Table()
    t["id"] = [7]
    for name, value in (("RA_icrs", ra), ("DEC_icrs", dec), ("A_world", 0.001), ("B_world", 0.001), ("angle", 0.0)):
        t[name] = np.array([value]) * u.degree
    t["flag"], t["type"] = [flag], ["T"]
    for name in ("Z", "ZERR", "ZWARN"):
        t[name] = np.full((1, 3), np.nan)
    t["CLASS"] = np.full((1, 3), "", dtype="U18")
    return t


def test_the_sources_become_patches_with_their_pixels_and_their_object(tmp_path):
    from PyAPS import aps_ifu_patchmap, aps_ifu_seg3d

    path, label, wcs = _list_on_disk(tmp_path, [(20, 25), (45, 45)])
    field, galaxy = np.zeros(label.shape, bool), np.zeros(label.shape, bool)
    field[2:40, 2:40], galaxy[15:35, 10:30] = True, True
    areas = [dict(region=field, aperture=[1.0] * 5), dict(region=galaxy, aperture=[2.0] * 5)]
    before = _one_row_table(150.0, 20.0)
    table, new = X.add_patches(path, before, areas, class_ntop=3)
    assert table.colnames == before.colnames and list(table["id"]) == [7, 8, 9]
    assert list(table["flag"][1:]) == [aps_ifu_seg3d.SEG3D_PROVENANCE_FLAG] * 2 and list(table["type"][1:]) == ["T", "T"]
    assert new[0]["parent_aperture"] == [2.0] * 5 and new[1]["parent_aperture"] is None      # the smaller object; none
    for n, area in enumerate(new):
        assert (area["spaxels"] == np.flatnonzero(label == n + 1)).all()
        assert aps_ifu_patchmap.same(area["aperture"], aps_ifu_patchmap.aperture_of(table[n + 1]))
        assert 4.0 < table["A_world"][n + 1] * 3600 < 5.5                                    # round the disc of 4 arcsec
    assert np.allclose(wcs.world_to_pixel_values(*new[0]["class_at"]), (20, 25), atol=1e-3)


def test_a_source_that_is_a_seg3d_patch_already_is_not_added_twice(tmp_path):
    path, _label, wcs = _list_on_disk(tmp_path, [(20, 25)])
    ra, dec = (float(v) for v in wcs.pixel_to_world_values(20.5, 25))
    assert X.add_patches(path, _one_row_table(ra, dec, flag=3.0), [])[1] == []
    assert len(X.add_patches(path, _one_row_table(ra, dec), [])[1]) == 1


def test_an_empty_list_changes_nothing(tmp_path):
    path, _label, _wcs = _list_on_disk(tmp_path, [])
    before = _one_row_table(150.0, 20.0)
    table, new = X.add_patches(path, before, [])
    assert table is before and new == []


@pytest.mark.parametrize("waves, part", [((4712.0, 5120.0), True), ((4712.0, 5000.0), True), ((4650.0, 5000.0), False)])
def test_a_source_inside_an_object_is_a_part_of_it_when_the_object_shows_one_of_its_lines(waves, part):
    F = made_up([(40, 42, [(4712.0, 14), (5120.0, 12)])])
    shine = 1.5 * (np.hypot(F.x - 45, F.y - 45) < 35)
    for wave in waves:                                  # an object that turns: 100 km/s from its middle to its edge
        at = wave * (1 + (F.x - 40) / 35 * 100 / X.C_KMS)
        F.arms[0][1][:] += (shine[:, None] * np.exp(-0.5 * ((WAVE - at[:, None]) / 0.85) ** 2)).astype("f4")
    y, x = np.mgrid[:90, :90]
    source = dict(x=40.0, y=42.0, lines=[dict(arm=0, wave=w, width=4.0) for w in (4712.0, 5120.0)])
    assert X.is_part(X.Residual(F, "LOWRES"), source, np.hypot(x - 45, y - 45) < 35) == part
    small = np.hypot(x - 40, y - 42) < 6
    assert X.is_part(X.Residual(F, "LOWRES"), source, small)            # nothing of the object is left to look at


def test_the_place_decides_which_object():
    a, b = np.zeros((60, 60), bool), np.zeros((60, 60), bool)
    a[5:45, 5:45], b[10:20, 10:20] = True, True
    assert [X.object_of([a, b], *at, 2.0) for at in ((15, 15), (30, 30), (46, 30), (50, 30), (57, 30))] == [1, 0, 0, 0, None]      # the fourth in its ellipse


def test_a_part_gives_its_pixels_to_its_object_and_is_no_patch(tmp_path):
    from astropy.io import fits
    from astropy.table import Table
    from PyAPS import aps_ifu_patchmap, aps_ifu_segment

    path, label, wcs = _list_on_disk(tmp_path, [(20, 25), (45, 45)])
    with fits.open(path) as hdus:
        table = Table(hdus[1].data)
        table["PART"] = [1, 0]
        fits.HDUList([hdus[0].copy(), fits.table_to_hdu(table), hdus["PATCH"].copy()]).writeto(path, overwrite=True)
    row = _one_row_table(150.0, 20.0)
    whole = np.zeros(label.shape, bool)
    whole[20:40, 22:40] = True
    before = aps_ifu_patchmap.aperture_of(row[0])
    areas = [dict(region=whole, smooth=True, aperture=before)]
    moved = X.join_parts(path, row, areas)
    assert len(moved) == 1 and moved[0][0] == before and aps_ifu_patchmap.same(moved[0][1], aps_ifu_patchmap.aperture_of(row[0]))
    assert (areas[0]["region"] == (whole | (label == 1))).all() and (areas[0]["spaxels"] == np.flatnonzero(areas[0]["region"])).all()
    x, y = wcs.world_to_pixel_values(*moved[0][1][:2])
    assert not (areas[0]["region"] & ~aps_ifu_segment.inside_ellipse(label.shape, x, y, *moved[0][1][2:], 0.5)).any()
    grown, new = X.add_patches(path, row, areas, class_ntop=3)
    assert len(grown) == 2 and len(new) == 1 and new[0]["parent_aperture"] is None
    assert X.join_parts(path, row, areas) == []


def test_the_list_that_is_written_says_which_sources_are_parts(tmp_path, monkeypatch):
    """`run` writes what `join_parts` and `add_patches` read"""
    from types import SimpleNamespace
    from astropy.io import fits
    from astropy.table import Table
    from PyAPS import aps_ifu_patchmap

    _path, label, wcs = _list_on_disk(tmp_path, [(20, 25)])
    cube = tmp_path / "cube.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(label, wcs.to_header())]).writeto(cube)
    line = dict(wave=5000.0, sn=9.0, low=6.0, fibre=6.0, arm=0)
    sources = [dict(x=x, y=y, sn=12.0, lines=[line, dict(line, wave=6000.0)]) for x, y in ((20, 25), (22, 38), (55, 55))]
    monkeypatch.setattr(X.src, "load_field", lambda *a, **k: SimpleNamespace(shape=label.shape, fwhm=4.0, seeing=1.0))
    monkeypatch.setattr(X, "search_field", lambda *a: ("R", np.ones(label.shape, bool), dict(places=1, flipped=[], slid=[])))
    monkeypatch.setattr(X, "accepted", lambda result: (sources, 8.0))
    monkeypatch.setattr(X.aps_cube_corrections, "reference_cube", lambda files: files[0])
    monkeypatch.setattr(X.aps_cube_corrections, "ifu_mode", lambda header: "LIFU")
    monkeypatch.setattr(X, "region_of", lambda R, q, area: np.hypot(*(np.indices(label.shape) - np.array([q["y"], q["x"]])[:, None, None])) <= 4)
    monkeypatch.setattr(X, "is_part", lambda R, q, region: q["y"] != 38)
    galaxy = np.zeros(label.shape, bool)
    galaxy[20:40, 18:40] = True
    path = X.run([str(cube)], "f", str(tmp_path), [galaxy], objects=[galaxy])
    found, row = Table.read(path, hdu=1), _one_row_table(150.0, 20.0)
    assert list(found["PART"]) == [1, 0, 0]
    areas = [dict(region=galaxy, smooth=True, aperture=aps_ifu_patchmap.aperture_of(row[0]))]
    assert len(X.join_parts(path, row, areas)) == 1 and areas[0]["region"][25, 16]
    assert [round(float(a["region"].nonzero()[0].mean())) for a in X.add_patches(path, row, areas)[1]] == [38, 55]
