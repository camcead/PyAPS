"""Gaia catalogue of an IFU field: services and saved file, star rule, mask radius, line candidates."""
import numpy as np
import pytest

from PyAPS import aps_ifu_catalog as cat


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(cat.time, "sleep", lambda seconds: None)

MJD_2026 = 61084.0        # about 2026.1


def source(source_id=1, ra=150.0, dec=30.0, **values):
    row = dict(source_id=source_id, ra=ra, dec=dec, ref_epoch=2016.0, parallax=1.0, parallax_over_error=20.0,
               pmra=0.0, pmra_error=0.1, pmdec=0.0, pmdec_error=0.1, ruwe=1.0, phot_g_mean_mag=15.0,
               in_galaxy_candidates=False, in_qso_candidates=False, p_star=0.99, p_galaxy=0.0, p_quasar=0.0)
    row.update(values)
    return [row[name] for name in cat.COLUMNS]


def table(*rows):
    return cat._table(list(rows))


@pytest.mark.parametrize("values, galaxies, expected", [
    (dict(), (), cat.STAR),
    (dict(parallax_over_error=1.0, pmra=5.0), (), cat.STAR),                  # distant star: moves only
    (dict(parallax_over_error=1.0, pmra=0.1), (), cat.UNDECIDED),
    (dict(parallax_over_error=np.nan, pmra=np.nan, pmdec=np.nan, ruwe=np.nan), (), cat.UNDECIDED),
    (dict(parallax_over_error=1.0, pmra=5.0, p_galaxy=0.9), (), cat.GALAXY_LIKE),
    (dict(parallax_over_error=1.0, pmra=5.0, in_galaxy_candidates=True), (), cat.GALAXY_LIKE),
    (dict(parallax_over_error=20.0, in_qso_candidates=True), (), cat.STAR),   # a significant parallax wins
    (dict(ruwe=3.0), (), cat.STAR),                                          # binary, kept by probability
    (dict(ruwe=3.0, p_star=0.2), (), cat.UNDECIDED),
    (dict(ruwe=3.0), ((150.0, 30.001, 60.0, 0.5, 0.0),), cat.UNDECIDED),       # inside a galaxy: RUWE only
    (dict(), ((150.0, 30.0001, 60.0, 0.5, 0.0),), cat.GALAXY_CENTRE),
])
def test_star_rule(values, galaxies, expected):
    assert cat.classify(table(source(**values)), galaxies)[0] == expected


def test_galaxy_ellipse_uses_the_position_angle():
    north = (np.array([150.0]), np.array([30.0 + 50.0 / 3600]))
    assert cat.inside_galaxy(*north, (150.0, 30.0, 60.0, 0.5, 0.0))[0]
    assert not cat.inside_galaxy(*north, (150.0, 30.0, 60.0, 0.5, 90.0))[0]


def test_positions_move_with_the_proper_motion():
    ra, dec = cat.positions_at(table(source(pmra=100.0, pmdec=-50.0), source(pmra=np.nan, pmdec=np.nan)), MJD_2026)
    years = (MJD_2026 - 51544.5) / 365.25 + 2000.0 - 2016.0
    assert (ra[0] - 150.0) * np.cos(np.radians(30.0)) * 3600 == pytest.approx(0.1 * years, rel=1e-3)
    assert (dec[0] - 30.0) * 3600 == pytest.approx(-0.05 * years, rel=1e-3)
    assert ra[1] == 150.0 and dec[1] == 30.0


def test_mask_radius_grows_with_brightness_and_seeing():
    assert cat.mask_radius(19.0) == pytest.approx(3.25)
    assert cat.mask_radius(12.0) == pytest.approx(7.1)
    assert cat.mask_radius(np.nan) == pytest.approx(3.25)
    assert cat.mask_radius(12.0, fwhm=3.6) == pytest.approx(10.65)


def test_matching_and_field_offset():
    star_ra = 150.0 + np.array([0.0, 30.0, 60.0]) / 3600
    star_dec = np.full(3, 30.0)
    found_dec = star_dec + 0.5 / 3600
    assert list(cat.match(star_ra, found_dec, star_ra, star_dec)) == [0, 1, 2]
    assert list(cat.match(star_ra, star_dec + 3.0 / 3600, star_ra, star_dec)) == [-1, -1, -1]
    east, north = cat.field_offset(star_ra, found_dec, star_ra, star_dec)
    assert east == pytest.approx(0.0, abs=1e-6) and north == pytest.approx(0.5, abs=1e-6)
    assert cat.field_offset(star_ra[:2], found_dec[:2], star_ra[:2], star_dec[:2]) is None


def test_line_candidates_on_stars_are_labelled_and_not_promoted():
    stars = table(source(source_id=7, phot_g_mean_mag=15.0),
                  source(source_id=8, ra=150.02, parallax_over_error=0.5, pmra=0.0))
    classes = cat.classify(stars)
    ra = np.array([150.0, 150.0, 150.02])
    dec = np.array([30.0 + 2.0 / 3600, 30.0 + 30.0 / 3600, 30.0])
    result = cat.label_candidates(ra, dec, stars, classes, MJD_2026)
    assert [r["label"] for r in result] == ["star", "", ""]
    assert [r["promote"] for r in result] == [False, True, True]     # every candidate stays in the list
    assert result[0]["source_id"] == 7 and result[0]["separation"] == pytest.approx(2.0, abs=1e-3)
    assert [r["promote"] for r in cat.label_candidates(ra, dec, None, [], MJD_2026)] == [True] * 3


TAP_ANSWER = ("source_id," + ",".join(cat.COLUMNS[1:]) + "\n"
              "123,150.0,30.0,2016.0,1.0,20.0,0.5,0.1,,0.1,1.0,15.0,false,true,0.9,0.0,0.1\n")
VIZIER_ANSWER = "#RESOURCE=x\n" + "\t".join(["Source", "RA_ICRS", "DE_ICRS", "Plx", "e_Plx", "pmRA", "e_pmRA",
                                               "pmDE", "e_pmDE", "RUWE", "Gmag", "Gal", "QSO", "PSS", "PGal",
                                               "PQSO"]) + "\n" + \
    "\t".join([""] * 16) + "-\n" + "\t".join(["---"] * 16) + "\n" + \
    "\t".join(["123", "150.0", "30.0", "1.0", "0.05", "0.5", "0.1", "", "0.1", "1.0", "15.0", "0", "1", "0.9", "0.0",
               "0.1"]) + "\n"


def test_both_answer_formats_give_the_same_row():
    a, b = cat.parse_tap(TAP_ANSWER)[0], cat.parse_vizier(VIZIER_ANSWER)[0]
    assert a[0] == b[0] == 123
    np.testing.assert_allclose(np.array(a[1:], float), np.array(b[1:], float), equal_nan=True)


def test_next_service_is_used_when_one_fails():
    asked = []

    def read(url, data=None):
        asked.append(url)
        if len(asked) == 1:
            raise OSError("unavailable")
        return TAP_ANSWER

    rows, service, _ = cat.query_gaia(150.0, 30.0, 0.01, read=read)
    assert len(rows) == 1 and service == cat.TAP_SERVICES[1]


def test_vizier_answers_when_no_tap_service_does():
    def read(url, data=None):
        if data is not None:
            return "no available server"
        return VIZIER_ANSWER

    rows, service, _ = cat.query_gaia(150.0, 30.0, 0.01, read=read)
    assert len(rows) == 1 and service == cat.VIZIER_SERVICES[0]


def test_a_truncated_cone_is_an_error(monkeypatch):
    monkeypatch.setattr(cat, "MAX_ROWS", 1)
    with pytest.raises(cat.CatalogueError, match="truncated"):
        cat.query_gaia(150.0, 30.0, 0.01, read=lambda url, data=None: TAP_ANSWER)


def test_saved_catalogue_is_reused_offline(tmp_path):
    path = tmp_path / "field_gaia.json"
    calls = []

    def query(ra, dec, radius):
        calls.append(radius)
        return [source(pmdec=np.nan)], "service", "query"

    first, provenance = cat.get_catalogue(150.0, 30.0, 0.02, path, query=query)
    again, saved = cat.get_catalogue(150.0, 30.0, 0.01, path, query=query)     # smaller cone: covered
    assert calls == [0.02] and saved == provenance and provenance["n_rows"] == 1
    assert list(again["source_id"]) == list(first["source_id"]) and np.isnan(again["pmdec"][0])
    cat.get_catalogue(150.0, 30.0, 0.05, path, query=query)                    # larger cone: asked again
    assert calls == [0.02, 0.05]


def test_no_catalogue_is_reported_not_raised(tmp_path):
    def query(ra, dec, radius):
        raise cat.CatalogueError("no Gaia service answered")

    stars, provenance = cat.get_catalogue(150.0, 30.0, 0.02, tmp_path / "x.json", query=query)
    assert stars is None and "no Gaia service" in provenance["error"]
    assert not (tmp_path / "x.json").exists()


def test_empty_cone_is_a_valid_catalogue(tmp_path):
    stars, provenance = cat.get_catalogue(150.0, 30.0, 0.02, tmp_path / "x.json",
                                          query=lambda *a: ([], "service", "query"))
    assert len(stars) == 0 and provenance["n_rows"] == 0
    assert len(cat.classify(stars)) == 0


def test_a_vizier_error_is_not_an_empty_cone():
    error = "#\n#INFO\trequest=x\n#INFO\tError=Table or Catalog not found: I/355/gaiadr3\t\n"
    with pytest.raises(cat.CatalogueError, match="not found"):
        cat.parse_vizier(error)
    with pytest.raises(cat.CatalogueError):
        cat.parse_vizier("#\n#INFO\tservice_protocol=ASU\n")      # cut off before the table
    empty = "#\n#INFO\trequest=x\n#Table\tI_355_gaiadr3:\n#Column\tSource\t(I19)\tidentifier\n"
    assert cat.parse_vizier(empty) == []


@pytest.mark.parametrize("damage", ['{"provenance": {"ra": 15', "{}", "[1, 2]"])
def test_a_damaged_saved_catalogue_is_asked_again(tmp_path, damage):
    path = tmp_path / "x.json"
    path.write_text(damage)
    stars, provenance = cat.get_catalogue(150.0, 30.0, 0.02, path,
                                          query=lambda *a: ([source()], "service", "query"))
    assert len(stars) == 1 and provenance["n_rows"] == 1
    again, _ = cat.get_catalogue(150.0, 30.0, 0.02, path, query=None)         # the new file is complete
    assert len(again) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]


def test_a_catalogue_that_cannot_be_saved_is_still_returned(tmp_path):
    stars, provenance = cat.get_catalogue(150.0, 30.0, 0.02, tmp_path / "missing" / "x.json",
                                          query=lambda *a: ([source()], "service", "query"))
    assert len(stars) == 1 and provenance["n_rows"] == 1


def test_a_busy_archive_is_asked_once_more(tmp_path, monkeypatch):
    waits, calls = [], []
    monkeypatch.setattr(cat.time, "sleep", waits.append)

    def query(ra, dec, radius):
        calls.append(1)
        if len(calls) == 1:
            raise cat.CatalogueError("HTTP Error 503")
        return [], "service", "query"

    table, provenance = cat.get_catalogue(150.0, 30.0, 0.02, str(tmp_path / "g.json"), query=query)
    assert table is not None and "error" not in provenance and waits == [cat.RETRY_SECONDS[0]] and len(calls) == 2
    again, _provenance = cat.get_catalogue(150.0, 30.0, 0.02, str(tmp_path / "g.json"), query=None)
    assert len(again) == 0

    def down(*a):
        raise cat.CatalogueError("HTTP Error 503")
    waits.clear()
    table, provenance = cat.get_catalogue(150.0, 30.0, 0.02, str(tmp_path / "h.json"), query=down)
    assert table is None and "503" in provenance["error"] and waits == list(cat.RETRY_SECONDS)
