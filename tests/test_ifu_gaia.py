"""Gaia stars and the whole-field target in the IFU preparation (aps_ifu_gaia): synthetic field, no network."""
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
import astropy.units as u

from PyAPS import aps_ifu_catalog as cat
from PyAPS import aps_ifu_gaia as gaia

SHAPE = (200, 200)
RA0, DEC0 = 150.0, 30.0


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(cat.time, "sleep", lambda seconds: None)


def make_wcs():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [RA0, DEC0]
    wcs.wcs.crpix = [100.5, 100.5]
    wcs.wcs.cdelt = [-0.5 / 3600, 0.5 / 3600]        # x grows to the East
    return wcs


def sky(x, y):
    point = make_wcs().pixel_to_world(x, y)
    return float(point.ra.deg), float(point.dec.deg)


def rows(*positions, g=15.0):
    out = []
    for i, (x, y) in enumerate(positions):
        ra, dec = sky(x, y)
        values = dict(source_id=100 + i, ra=ra, dec=dec, ref_epoch=2016.0, parallax=1.0,
                      parallax_over_error=20.0, pmra=0.0, pmra_error=0.1, pmdec=0.0, pmdec_error=0.1, ruwe=1.0,
                      phot_g_mean_mag=g, in_galaxy_candidates=False, in_qso_candidates=False, p_star=0.99,
                      p_galaxy=0.0, p_quasar=0.0)
        out.append([values[name] for name in cat.COLUMNS])
    return out


def patch_table(*targets):
    """a whole-field row and T rows (x, y, diameter arcsec)"""
    table = Table()
    table["id"] = np.arange(len(targets) + 1)
    where = [(RA0, DEC0)] + [sky(x, y) for x, y, _ in targets]
    sizes = [100.0] + [d for _, _, d in targets]
    table["RA_icrs"] = [p[0] for p in where] * u.degree
    table["DEC_icrs"] = [p[1] for p in where] * u.degree
    table["A_world"] = np.array(sizes) / 3600 * u.degree
    table["B_world"] = np.array(sizes) / 3600 * u.degree
    table["angle"] = np.zeros(len(where)) * u.degree
    table["flag"] = np.zeros(len(where))
    table["type"] = ["C"] + ["T"] * len(targets)
    return table


def field(tmp_path, stars=(), galaxies=None, target="current", fail=False, **kwargs):
    header = fits.Header()
    header["MJD-OBS"] = 61084.0
    tmp_path.mkdir(exist_ok=True)
    infile = tmp_path / "cube.fits"
    fits.PrimaryHDU(header=header).writeto(infile, overwrite=True)

    def query(ra, dec, radius):
        if fail:
            raise cat.CatalogueError("offline")
        return rows(*stars), cat.TAP_SERVICES[0], cat.adql(ra, dec, radius)

    table = None
    if galaxies is not None:
        table = tmp_path / "galaxies.ecsv"
        Table(rows=galaxies, names=("ra", "dec", "d26", "ba", "pa")).write(table, overwrite=True)
    return gaia.FieldRules(str(infile), make_wcs(), SHAPE, tmp_path, "h", use_gaia=True, field_target=target,
                           galaxy_table=table, query=query, **kwargs)


def image():
    return np.random.default_rng(1).normal(1.0, 0.01, SHAPE)


def test_saved_catalogue_is_reused_offline(tmp_path):
    first = field(tmp_path, stars=[(50, 50)])
    again = field(tmp_path, fail=True)
    assert np.array_equal(first.stars["ra"], again.stars["ra"])
    assert "error" not in again.stars["provenance"]


def test_saved_catalogue_of_another_query_is_not_used(tmp_path, monkeypatch):
    field(tmp_path, stars=[(50, 50)])
    monkeypatch.setattr(cat, "RELEASE", "gaiadr4")
    again = field(tmp_path, fail=True)
    assert "error" in again.stars["provenance"] and not len(again.stars["ra"])


def test_no_catalogue_is_recorded(tmp_path):
    rules = field(tmp_path, fail=True)
    out = rules.apply(patch_table((60, 60, 10)), image())
    assert list(out["type"]) == ["C", "T"]
    assert fits.getheader(rules.sidecar(), 1)["GAIACAT"] == "failed"


def test_star_beside_a_target_gets_a_mask_row_and_its_own_target_does_not(tmp_path):
    # one star on a target of its own, one inside the large target, one far from everything
    rules = field(tmp_path, stars=[(40, 40), (130, 130), (190, 20)])
    out = rules.apply(patch_table((40, 40, 8), (140, 130, 40)), image())
    masks = out[out["type"] == "M"]
    assert len(masks) == 1 and masks["flag"][0] == gaia.MASK_FLAG
    assert masks["RA_icrs"][0] == pytest.approx(sky(130, 130)[0])
    assert rules.is_star(out[1]) and not rules.is_star(out[2])
    assert len(out[out["type"] == "T"]) == 2


def test_mask_discs_never_take_more_than_the_cap(tmp_path):
    rules = field(tmp_path, stars=[(84, 100), (116, 100), (100, 84), (100, 116)])
    rules.apply(patch_table((100, 100, 10)), image())      # a single target is tripled downstream: 30 arcsec
    assert rules.crowded and max(rules.removed) <= gaia.AREA_CAP


def test_star_wins_only_as_best_class_or_within_the_margin(tmp_path):
    rules = field(tmp_path, stars=[(40, 40)], chi2_margin=0.0)
    out = rules.apply(patch_table((40, 40, 8)), image())
    assert list(rules.keep_classes(out[1], ["STAR", "GALAXY", "QSO"])) == [True, False, False]
    assert rules.keep_classes(out[1], ["GALAXY", "STAR", "QSO"], [10.0, 12.0, 30.0]).all()
    rules.chi2_margin = 9.0
    assert list(rules.keep_classes(out[1], ["GALAXY", "STAR", "QSO"], [10.0, 12.0, 30.0])) == [False, True, False]


@pytest.mark.parametrize("pa", [0.0, 45.0, 90.0, 135.0])
def test_patch_angle_follows_the_position_angle(pa):
    wcs = make_wcs()
    mask = gaia.ellipse_pixels(wcs, SHAPE, RA0, DEC0, 60.0, 10.0, gaia.patch_angle(wcs, RA0, DEC0, pa))
    ys, xs = np.nonzero(mask)
    ra, dec = wcs.pixel_to_world(xs, ys).ra.deg, wcs.pixel_to_world(xs, ys).dec.deg
    galaxy = (RA0, DEC0, 30.5, 10.5 / 60.5, pa)
    assert cat.inside_galaxy(ra, dec, galaxy).mean() > 0.97


def test_catalogued_galaxy_keeps_the_field_target(tmp_path):
    rules = field(tmp_path, target="galaxy", galaxies=[(RA0, DEC0, 3.0, 0.8, 30.0)])
    out = rules.apply(patch_table((100, 100, 8), (60, 60, 8)), image())
    assert rules.keep_field and rules.rule == "catalogue"
    assert out["A_world"][0] * 3600 == pytest.approx(180.0)
    assert list(out["type"]) == ["C", "T"]          # the nucleus is part of the whole-field target


def test_filled_segmentation_keeps_the_field_target(tmp_path):
    segmap = np.zeros(SHAPE, int)
    segmap[:, :140] = 1
    rules = field(tmp_path, target="galaxy")
    rules.apply(patch_table((70, 100, 50)), image(), segmap=segmap, labels=[1])
    assert rules.keep_field and rules.rule == "segmentation"
    compact = field(tmp_path, target="galaxy")
    compact.apply(patch_table((70, 100, 10)), image(), segmap=(segmap > 0) * 0, labels=[1])
    assert not compact.keep_field


def test_mask_rows_are_numbered_after_the_targets_and_not_split():
    from PyAPS.aps_ifu_prepare import update_patch_table
    table = patch_table((60, 60, 10), (140, 140, 20), (100, 100, 7))
    table["type"][3] = "M"
    table["flag"][3] = gaia.MASK_FLAG
    table["Z"] = [[0.1, np.nan, np.nan]] * 3 + [[np.nan] * 3]
    table["ZERR"] = table["Z"]
    table["ZWARN"] = table["Z"]
    table["CLASS"] = np.array([["GALAXY", "STAR", ""]] * 3 + [["", "", ""]], dtype="U18")
    out = update_patch_table(table, debug=False)
    assert list(out["type"]).count("M") == 1 and out["type"][-1] == "M"
    assert out["id"][-1] == max(out["id"]) and len(set(out["id"])) == len(out)


def classified(table, z, names):
    for name, fill, kind in (("Z", np.nan, float), ("ZERR", np.nan, float), ("ZWARN", np.nan, float),
                             ("CLASS", "", "U18")):
        table[name] = np.full((len(table), 3), fill, dtype=kind)
    for i in range(len(table)):
        if str(table["type"][i]) != "M":
            table["Z"][i], table["CLASS"][i] = z, names
    return table


def test_a_wrong_field_redshift_gives_the_field_as_without_the_rule(tmp_path):
    rules = field(tmp_path, stars=[(70, 50)], target="galaxy", galaxies=[(RA0, DEC0, 3.0, 0.8, 30.0)])
    plain = patch_table((100, 100, 8), (60, 60, 8))
    out = rules.apply(plain.copy(), image())
    assert rules.keep_field and len(out[out["type"] == "T"]) == 1          # the central target is merged
    good = classified(out, [0.01, 0.0, np.nan], ["GALAXY", "STAR", ""])
    assert rules.field_usable(good[good["type"] == "C"][0])
    bad = classified(out, [0.0, 0.19, np.nan], ["STAR", "GALAXY", ""])
    assert not rules.field_usable(bad[bad["type"] == "C"][0])
    back = rules.fall_back(bad)
    assert not rules.keep_field and rules.class_radec is None
    for name in ("RA_icrs", "DEC_icrs", "A_world", "angle"):
        assert back[name][0] == plain[name][0]
    targets = back[back["type"] == "T"]
    assert list(targets["id"]) == list(plain["id"][plain["type"] == "T"])
    assert np.isnan(back["Z"][0]).all()
    assert np.isnan(targets["Z"][0]).all() and targets["Z"][1][1] == pytest.approx(0.19)
    assert fits.getheader(rules.sidecar(), 1)["FIELDTGT"] == "fallback"
    assert rules.field_usable(back[0])


def test_old_gaia_query_passes_the_radius_and_survives_a_failure(monkeypatch):
    import sys
    import types

    from PyAPS.aps_ifu_prepare import ifu_seg2d

    seen = {}

    class Gaia:
        @staticmethod
        def cone_search_async(coordinate, *, radius=None, table_name=None):
            seen.update(radius=radius)
            raise ConnectionError("offline")

    monkeypatch.setitem(sys.modules, "astroquery.gaia", types.SimpleNamespace(Gaia=Gaia))
    seg = ifu_seg2d.__new__(ifu_seg2d)
    seg.wcs = make_wcs()
    seg.wcs.wcs.radesys = "ICRS"
    seg.fk5_param = {"MAX_WIDTH": 0.03}
    seg.gaia_stars = None
    assert seg.search_gaia(parallax_over_error=1.0) is None
    assert seen["radius"] is not None


def test_a_field_across_ra_zero_has_its_centre_on_the_field():
    from PyAPS.aps_ifu_prepare import ra_extent

    centre, width = ra_extent([359.99, 0.01, 359.99, 0.01])
    assert min(centre, 360 - centre) < 1e-6 and width == pytest.approx(0.02)
    assert ra_extent([10.0, 10.5]) == (10.25, 0.5)


def test_a_whole_sky_galaxy_table_is_cut_to_the_field():
    near, big, far = (RA0, DEC0, 30.0), (RA0, DEC0 + 0.5, 1800.0), (RA0, DEC0 + 5.0, 30.0)
    assert gaia.galaxies_near([near, big, far], RA0, DEC0, 0.02) == [near, big]


def test_line_candidates_on_a_star_are_labelled_kept_and_not_made_patches(tmp_path):
    rules = field(tmp_path, stars=[(40, 40)])
    near, far = sky(42, 40), sky(150, 150)
    table = Table(dict(id=[1, 2], RA_icrs=[near[0], far[0]], DEC_icrs=[near[1], far[1]]))
    out = rules.label_candidates(table)
    assert list(out["label"]) == ["star", ""] and list(out["promote"]) == [False, True]
    assert list(out["star_source_id"]) == [100, 0] and len(out) == 2
    unknown = field(tmp_path / "off", fail=True).label_candidates(table[["id", "RA_icrs", "DEC_icrs"]])
    assert "promote" not in unknown.colnames


def test_star_rule_reads_redrock_output_as_it_comes(tmp_path):
    rules = field(tmp_path, stars=[(40, 40)])
    out = rules.apply(patch_table((40, 40, 8)), image())
    keep = rules.keep_classes(out[1], np.array([[b"STAR", b"STAR", b"GALAXY"]]), np.array([[10.0, 11.0, 40.0]]))
    assert list(keep) == [True, True, False]
