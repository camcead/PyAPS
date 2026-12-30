"""Which pair of position columns the cube follows (aps_ifu_positions): synthetic fibres, cubes and stars."""
import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from PyAPS import aps_ifu_positions as positions
from PyAPS import aps_ifu_spaxel_contrib as contrib

RA0, DEC0 = 150.0, 30.0
COS = np.cos(np.radians(DEC0))


def lifu(n=7, pitch=4.0):
    """offsets (arcsec east, north) of a small bundle with gaps between the fibres"""
    y, x = np.mgrid[0:n, 0:n]
    return (x.ravel() - (n - 1) / 2) * pitch, (y.ravel() - (n - 1) / 2) * pitch


def single(path, east=0.0, north=0.0, shift=(0.0, 0.0), mode="LIFU", angle=0.0):
    """a single exposure: FIBRE = bundle + shift, TARG = FIBRE + (east, north); the plate is turned by `angle` degrees
    on the sky, 17.73 arcsec per mm, the field centre at plate (0, 0)"""
    x, y = lifu()
    n = x.size
    turn = np.radians(angle)
    plate = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]]) @ np.array([x, y]) / 17.73
    ra = RA0 + (x + shift[0]) / 3600.0 / COS
    dec = DEC0 + (y + shift[1]) / 3600.0
    columns = [fits.Column(name="Nspec", format="J", array=np.arange(n) + 1),
               fits.Column(name="FIBRERA", format="D", array=ra), fits.Column(name="FIBREDEC", format="D", array=dec),
               fits.Column(name="TARGRA", format="D", array=ra + east / 3600.0 / COS),
               fits.Column(name="TARGDEC", format="D", array=dec + north / 3600.0),
               fits.Column(name="TARGUSE", format="1A", array=np.array(["T"] * n)),
               fits.Column(name="STATUS", format="1A", array=np.array(["A"] * n)),
               fits.Column(name="XPOSITION", format="D", array=plate[0]),
               fits.Column(name="YPOSITION", format="D", array=plate[1])]
    head = fits.Header([("OBSMODE", mode), ("FLDRA", RA0), ("FLDDEC", DEC0), ("PLATEX0", 0.0), ("PLATEY0", 0.0), ("CASUVERS", "0.95"),
                        ("CASUDATE", "2026-01-02"), ("DATE-OBS", "2026-01-01T00:00:00")])
    fits.HDUList([fits.PrimaryHDU(header=head), fits.BinTableHDU.from_columns(columns, name="FIBTABLE")]).writeto(path)
    return str(path)


def grid_wcs():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [RA0, DEC0]
    wcs.wcs.crpix = [30.5, 30.5]
    wcs.wcs.cdelt = [-0.5 / 3600.0, 0.5 / 3600.0]
    return wcs


def cube(path, singles, built_from):
    """a cube that has data where the fibres of `built_from` ("FIBRE" or "TARG") are"""
    wcs = grid_wcs()
    yy, xx = np.indices((60, 60))
    ra, dec = wcs.all_pix2world(xx, yy, 0)
    data = np.zeros((60, 60), bool)
    for name in singles:
        t = contrib.fibre_columns(name)
        a, d = (t["FIBRERA"], t["FIBREDEC"]) if built_from == "FIBRE" else (t["TARGRA"], t["TARGDEC"])
        for r, q in zip(a, d):
            data |= np.hypot((ra - r) * COS, dec - q) * 3600.0 <= 1.3
    hdu = fits.ImageHDU(np.repeat(data[None].astype(np.float32), 3, axis=0), wcs.to_header(), name="RED_IVAR")
    head = fits.Header([("OBSMODE", "LIFU")])
    for k, name in enumerate(singles):
        head["PROV%04d" % (k + 1)] = str(name).rsplit("/", 1)[-1]
    # CPS's collapsed image and its inverse variance are extensions 6 and 7; APS reads the footprint from them
    between = [fits.ImageHDU(name="UNUSED%d" % k) for k in range(2, 6)]
    flat = [fits.ImageHDU(data.astype(np.float32), wcs.to_header(), name=n) for n in ("RED_DATA_COLLAPSED3",
                                                                                   "RED_IVAR_COLLAPSED3")]
    fits.HDUList([fits.PrimaryHDU(header=head), hdu] + between + flat).writeto(path)
    return str(path)


@pytest.fixture(autouse=True)
def forget():
    positions._CACHE.clear()


def test_where_the_pairs_agree_nothing_is_done(tmp_path, capsys):
    s = single(tmp_path / "single_1.fit", east=0.05)
    c = cube(tmp_path / "stackcube_1.fit", [s], "FIBRE")
    assert positions.record([c]) is None and positions.cube_pair([c]) == "TARG"
    positions.report([c], tmp_path, "H")
    assert not (tmp_path / "H_positions.json").exists() and "WARNING" not in capsys.readouterr().out
    table = contrib.fibre_columns(s)
    assert np.array_equal(contrib.read_fibtable_positions(s, "TARG")[1], table["TARGRA"])


@pytest.mark.parametrize("built_from", ["FIBRE", "TARG"])
def test_the_fibres_follow_the_cube_whichever_pair_it_was_built_with(tmp_path, capsys, monkeypatch, built_from):
    monkeypatch.setenv("APS_FIBRE_PLACEMENT", "auto")
    s = single(tmp_path / "single_1.fit", east=3.0, north=1.0)
    c = cube(tmp_path / "stackcube_1.fit", [s], built_from)
    found = positions.record([c])
    assert found["cube"] == built_from and positions.placement_column([c]) == built_from
    assert found["offset"] == pytest.approx(np.hypot(3.0, 1.0), abs=1e-2)
    assert (found["casuvers"], found["dateobs"]) == ("0.95", "2026-01-01T00:00:00")
    assert "not changed" in capsys.readouterr().out
    fibres = contrib.resolve_single_exposure_fibres(c)
    table = contrib.fibre_columns(s)
    assert np.allclose(fibres["ra"], table["FIBRERA" if built_from == "FIBRE" else "TARGRA"], rtol=0, atol=1e-9)
    table_file = tmp_path / "patches.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(
        [fits.Column(name="id", format="J", array=[1])])]).writeto(table_file)
    positions.report([c], tmp_path, "H")
    positions.mark_tables(tmp_path, "H", [table_file])
    head = fits.getheader(table_file, 1)
    assert head["APSPOSCU"] == built_from and head["APSPOSPL"] == built_from
    assert head["CASUDATE"] == "2026-01-02" and head["APSPOSOF"] == pytest.approx(3.16, abs=0.01)


def test_the_plate_geometry_supports_the_pair_that_agrees_with_it(tmp_path):
    bad_fibre = single(tmp_path / "single_8.fit", shift=(0.0, 4.0), north=-4.0, angle=75.0)
    bad_targ = single(tmp_path / "single_9.fit", east=4.0, angle=10.0)
    assert positions.plate_test([bad_fibre])[0] == "TARG"
    support, miss = positions.plate_test([bad_targ])
    assert support == "FIBRE" and miss["TARG"] == pytest.approx(4.0, abs=0.05) and miss["FIBRE"] < 0.05
    both_off = single(tmp_path / "single_7.fit", shift=(3.0, 0.0), east=-1.0)     # neither: no verdict
    assert positions.plate_test([both_off])[0] is None
    assert positions.plate_test([single(tmp_path / "single_6.fit", mode="MIFU")]) == (None, {})


@pytest.mark.parametrize("cube_pair,truth", [("FIBRE", "TARG"), ("FIBRE", "FIBRE"), ("TARG", "FIBRE")])
def test_gaia_stars_support_the_pair_that_puts_them_in_place(cube_pair, truth):
    wcs = grid_wcs()
    yy, xx = np.indices((60, 60))
    east, north = 4.0, 0.0                                   # TARG - FIBRE
    star_ra, star_dec = np.array([RA0 + 2.0 / 3600.0 / COS]), np.array([DEC0 - 3.0 / 3600.0])
    shift = {"FIBRE": 0.0, "TARG": east}                     # where each pair is, relative to FIBRE
    error = shift[cube_pair] - shift[truth]                  # the cube's light is off the star by this, eastwards
    x, y = wcs.all_world2pix(star_ra + error / 3600.0 / COS, star_dec, 0)
    image = np.random.default_rng(1).normal(0.0, 0.05, (60, 60)) + 5 * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / 4)
    support, used = positions.gaia_column(image, wcs, star_ra, star_dec, east, north, cube_pair)
    assert support == truth and used == 1
    assert positions.gaia_column(image, wcs, star_ra, star_dec, east, north, None) == (None, 0)


def test_the_gaia_verdict_is_added_to_the_record(tmp_path):
    s = single(tmp_path / "single_1.fit", east=4.0)
    c = cube(tmp_path / "stackcube_1.fit", [s], "FIBRE")
    positions.report([c], tmp_path, "H")
    wcs = grid_wcs()
    yy, xx = np.indices((60, 60))
    ra, dec = np.array([RA0 + 4.0 / 3600.0 / COS]), np.array([DEC0])
    x, y = wcs.all_world2pix(RA0, DEC0, 0)
    image = np.random.default_rng(1).normal(0.0, 0.05, (60, 60)) + 5 * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / 4)
    stars = dict(ra=ra, dec=dec, pmra=np.array([0.0]), pmdec=np.array([0.0]), ref_epoch=np.array([2016.0]))
    positions.add_gaia(tmp_path, "H", image, wcs, stars)
    assert json.load(open(tmp_path / "H_positions.json"))["gaia"] == "TARG"
    positions.add_gaia(tmp_path, "none", image, wcs, stars)                     # no record: nothing happens


def test_without_the_setting_the_older_steps_place_fibres_as_before_and_the_new_ones_by_the_cube(tmp_path, monkeypatch):
    monkeypatch.delenv("APS_FIBRE_PLACEMENT", raising=False)
    monkeypatch.delenv("APS_LSF_FIBRE_POSITION", raising=False)
    s = single(tmp_path / "single_1.fit", east=3.0, north=1.0)
    c = cube(tmp_path / "stackcube_1.fit", [s], "TARG")
    assert positions.placement_column([c]) == "FIBRE" and positions.cube_pair([c]) == "TARG"
    assert np.array_equal(contrib.resolve_single_exposure_fibres(c)["ra"], contrib.fibre_columns(s)["FIBRERA"])
    monkeypatch.setenv("APS_LSF_FIBRE_POSITION", "TARG")
    assert np.array_equal(contrib.resolve_single_exposure_fibres(c)["ra"], contrib.fibre_columns(s)["TARGRA"])


def test_the_proper_motion_shift_does_not_change_the_pair_of_the_cube(tmp_path, monkeypatch):
    """the shift moves the cube on the sky by TARG - FIBRE; its fibres still sit where CPS put them"""
    s = single(tmp_path / "single_1.fit", east=3.0, north=1.0)
    c = cube(tmp_path / "stackcube_1.fit", [s], "FIBRE")
    cos = np.cos(np.radians(float(fits.getheader(c, 1)["CRVAL2"])))
    monkeypatch.setattr(positions.aps_cube_corrections, "position_shift",
                        lambda path, *a, **k: (3.0 / 3600.0 / cos, 1.0 / 3600.0))
    assert positions.cube_pair([c]) == "FIBRE"
