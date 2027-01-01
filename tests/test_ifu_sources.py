"""Sources from local contrast in units of the measured noise (aps_ifu_sources, aps_ifu_linesearch): made-up fibres,
no files."""
import numpy as np
import pytest
from astropy.io import fits
from scipy import sparse

from PyAPS import aps_cube_corrections, aps_ifu_linesearch, aps_ifu_prepare, aps_ifu_slit
from PyAPS import aps_ifu_sources as src, aps_ifu_starfit
from PyAPS.aps_ifu_noise import on_array

SHAPE, PIX, DIAMETER = (100, 100), 0.5, 2.6
NOISE = 1.0


def field(light=None, seed=0, exposures=3):
    """a round array of fibres in three dither steps, noise 1 per fibre; `light(x, y)` in units of that noise"""
    pitch = 6.2
    y, x = np.mgrid[0:16, 0:15]
    x0, y0 = (x + 0.5 * (y % 2)).ravel() * pitch + 5.0, y.ravel() * pitch * np.sqrt(0.75) + 5.0
    F = src.Field()
    steps = [(0.0, 0.0), (pitch / 2, pitch * np.sqrt(3) / 6), (0.0, pitch / np.sqrt(3))]
    F.x = np.concatenate([x0 + steps[e % 3][0] for e in range(exposures)])
    F.y = np.concatenate([y0 + steps[e % 3][1] for e in range(exposures)])
    F.e = np.repeat(np.arange(exposures), len(x0))
    # neighbours on the slit are apart on the sky, as in the array
    F.fid = np.tile(np.random.default_rng(99).permutation(len(x0)), exposures)
    F.shape, F.pixscale, F.diameter, F.seeing = SHAPE, PIX, DIAMETER, 1.0
    F.fwhm = float(np.hypot(DIAMETER, 1.0)) / PIX
    F.use, F.star = np.ones(len(F.x), bool), np.zeros(len(F.x), bool)
    F.W = sparse.csr_matrix(aps_cube_corrections.cps_weight_matrix(F.x + 1, F.y + 1, SHAPE[1], SHAPE[0],
                                                                   0.5 * DIAMETER / PIX, "old")).astype("f4")
    src.to_light_frame(F)
    rng = np.random.default_rng(seed)
    F.v = NOISE * rng.standard_normal(len(F.x)) + (0.0 if light is None else light(F.x, F.y))
    F.sky = dict(x=np.repeat([-60.0, 160.0, 50.0], 8) + np.tile(np.arange(8), 3), y=np.repeat([50.0, 50.0, 190.0], 8),
                 v=NOISE * rng.standard_normal(24), e=np.tile(np.arange(24) % exposures, 1), fid=np.arange(24) * len(x0) // 24)
    F.sky_rows, F.arms, F.sky_arms = np.ones(24, bool), [], []
    return F


def star(F, x, y, height):
    """light of a point source of that height (in its best fibre) in the fibres of F"""
    p = src.fibre_response(F, src.point_source(F), F.x - x, F.y - y)
    return height * p / p.max()


def galaxy(x, y):
    return 400.0 * np.exp(-np.hypot(x - 50, (y - 50) / 0.7) / 14.0)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(src, "NNULL", 100)
    monkeypatch.setattr(src, "NNULL_FIRST", 40)


def near(objects, x, y, reach=3.5):
    return [q for q in objects if np.hypot(q["x"] - x, q["y"] - y) <= reach]


def test_noise_alone_gives_no_patch():
    found = [len(src.detect(field(seed=s))[0]) + len(src.detect(field(seed=s))[1]) for s in range(3)]
    assert sum(found) <= 1


def test_the_noise_is_the_one_put_in():
    noise = src.Noise(field(seed=5))
    assert 0.85 < noise.floor < 1.15


def test_a_knot_on_a_bright_galaxy_is_found_and_the_galaxy_is_one_object():
    F = field(galaxy, seed=1)
    F.v = F.v + star(F, 72.0, 50.0, 45.0)               # there the galaxy is brighter than the knot
    white = src.detect(F)
    assert near(white[0], 72, 50) and len(white[1]) == 1
    found = src.with_beam(F, src.assemble(F, white, ([], [])), np.isfinite(src.on_pixels(F, F.v)))
    hosts = [q for q in found if q["kind"] == "host"]
    knot = near([q for q in found if q["kind"] == "source"], 72, 50)[0]
    assert len(hosts) == 1 and knot["parent"] == 0
    assert (hosts[0]["mask"] & knot["mask"]).sum() == knot["mask"].sum()        # the parent encloses it


def test_a_smooth_galaxy_is_not_split():
    hot, cold = src.detect(field(galaxy, seed=2))
    assert len(cold) == 1 and len(hot) <= 1


def test_light_of_one_exposure_alone_is_no_source():
    F = field(seed=3)
    F.v[np.flatnonzero(F.e == 1)[np.argmin(np.hypot(F.x - 50, F.y - 50)[F.e == 1])]] += 60.0
    assert not near(src.detect(F)[0], 50, 50, 6)


def slit(F):
    """what aps_ifu_slit finds in F: (light per fibre, per sky fibre, info)"""
    light, _slope, steep = src.light_maps(F)
    noise = src.noise_law(F, src.other_exposures(F, F.v), light, steep)[0]
    return aps_ifu_slit.slit_light(F, 0.0, noise, steep)


def test_the_slit_residual_goes_and_a_source_stays():
    """six exposures, a remainder that is the same at a slit place in each, in the sky fibres as well"""
    F = field(seed=4, exposures=6)
    source = star(F, 50.0, 50.0, 30.0)
    F.v = F.v + source
    light, _dark, info = slit(F)
    assert np.abs(light).max() < 1.0                    # nothing there: next to nothing taken
    F.v = F.v + 6.0 * (F.fid < 40)
    F.sky["v"] = F.sky["v"] + 6.0 * (F.sky["fid"] < 40)
    light, dark, info = slit(F)
    step = np.median(light[F.fid < 40]) - np.median(light[F.fid >= 40])
    assert step == pytest.approx(6.0, abs=1.2) and info["prior"]
    assert np.median(dark[F.sky["fid"] < 40]) - np.median(dark[F.sky["fid"] >= 40]) == pytest.approx(6.0, abs=1.5)
    assert (light - 6.0 * (F.fid < 40))[source > 10].mean() - np.median(light[F.fid >= 40]) < 3.0


def test_a_pattern_that_the_sky_fibres_do_not_show_is_left():
    F = field(seed=4, exposures=6)
    F.v = F.v + 6.0 * (F.fid < 40)
    light, _dark, info = slit(F)
    assert info["prior"] is None and np.abs(light).max() < 1.0


def test_smooth_light_on_the_sky_is_no_slit_residual():
    """neighbours on the slit side by side on the sky: a slope of the sky and one of the slit look alike"""
    F = field(seed=4, exposures=6)
    F.fid = np.argsort(np.argsort(F.x[F.e == 0] + 1e-3 * F.y[F.e == 0]))
    F.fid = np.tile(F.fid, 6)
    F.v = F.v + 0.2 * F.x
    light, _dark, _info = slit(F)
    assert np.polyfit(F.x, F.v - light, 1)[0] > 0.17


def test_the_light_of_a_bright_fibre_beside_it_on_the_slit_goes():
    F = field(seed=5, exposures=6)
    height = 1e5
    F.v = F.v + star(F, 50.0, 50.0, height)
    clean = F.v.copy()
    given = aps_ifu_slit.shares(F, 0.0, F.e, F.fid) @ aps_ifu_slit.SPREAD
    F.v = F.v + given
    light, _dark, info = slit(F)
    far = (np.hypot(F.x - 50, F.y - 50) > 20) & (given > 10)
    assert far.sum() > 5 and np.abs(F.v - light - clean)[far].mean() < 0.2 * given[far].mean()
    assert info["spread"] == pytest.approx(list(aps_ifu_slit.SPREAD * 1e4), rel=0.4)


def test_a_split_needs_a_significant_dip():
    x = np.arange(60)
    R = np.tile(20 * np.exp(-0.5 * ((x - 20) / 5) ** 2) + 18 * np.exp(-0.5 * ((x - 34) / 5) ** 2), (20, 1))
    seg = np.where(x < 27, 1, 2) * np.ones((20, 1), int)
    one = np.ones_like(R)
    dip = 18 - R[0, 24:30].min()
    assert len(np.unique(src.merge_insignificant(R, seg, dip - 1, one, 0.0))) == 2
    assert len(np.unique(src.merge_insignificant(R, seg, dip + 1, one, 0.0))) == 1


def spectra(F, seed=7):
    rng = np.random.default_rng(seed)
    wave = np.arange(5000.0, 5900.0, 0.5)
    flux = rng.standard_normal((len(F.x), len(wave))).astype("f4")
    sky = rng.standard_normal((24, len(wave))).astype("f4")
    F.arms, F.sky_arms = [(wave, flux, np.ones(flux.shape, bool))], [(wave, sky, np.ones(sky.shape, bool))]
    return wave, flux


def test_a_source_of_one_line_is_found_without_a_line_list():
    F = field(seed=6)
    wave, flux = spectra(F)
    flux += (star(F, 40.0, 60.0, 9.0)[:, None] * np.exp(-0.5 * ((wave - 5321.0) / 0.7) ** 2)).astype("f4")
    info = {}
    hot, _cold = aps_ifu_linesearch.detect_lines(F, info)
    assert near(hot, 40, 60) and len(hot) == 1
    assert [round(line["wave"]) for line in info["lines"]] == [5321]


def test_a_ripple_that_every_star_has_is_no_line_and_the_lines_of_a_nebula_and_of_a_galaxy_are():
    rng, ripple = np.random.default_rng(3), aps_ifu_linesearch.is_ripple
    white = np.r_[rng.exponential(2.0, 500), rng.exponential(300.0, 60)]
    noise = rng.normal(0, 0.2, 560)
    assert ripple(0.04 * white + noise, white, white)
    assert not ripple(3.0 * white + noise, white, white)                             # a nebula: it is the white light
    assert not ripple(0.04 * white * rng.uniform(0, 2, 560) + noise, white, white)   # knots: more here, less there


@pytest.mark.parametrize("waves, patch", [((5321.0,), False), ((5321.0, 5700.0), True)])
def test_a_source_of_one_line_is_a_candidate_and_of_two_lines_a_patch(monkeypatch, waves, patch):
    F = field(seed=6)
    wave, flux = spectra(F)
    for line in waves:
        flux += (star(F, 40.0, 60.0, 9.0)[:, None] * np.exp(-0.5 * ((wave - line) / 0.7) ** 2)).astype("f4")
    _objects, _segmap, areas, info = segment(monkeypatch, F)
    assert (len(areas), len(info["candidates"])) == ((1, 0) if patch else (0, 1))
    if not patch:
        found = info["candidates"][0]
        assert np.hypot(found["x"] - 40, found["y"] - 60) < 3.5 and round(found["wave"]) == 5321
        assert found["inside"] == -1 and found["sn"] > 5 and found["a_arcsec"] >= found["b_arcsec"] > 0
        _objects, _segmap, areas, info = segment(monkeypatch, F, single_line=True)
        assert len(areas) == 1 and not info["candidates"] and info["patches"][0]["light"] == "line"


def test_one_line_seen_in_white_light_as_well_is_a_patch():
    shape = (100, 100)
    yy, xx = np.indices(shape)
    F = field()

    def spot(x, y, **more):
        return dict(x=x, y=y, sn=8.0, scale=0, mask=np.hypot(xx - x, yy - y) < 4, **more)
    big = dict(x=50, y=50, sn=9.0, scale=src.NSCALE, mask=np.hypot(xx - 50, yy - 50) < 30)
    apart = []
    found = src.assemble(F, ([spot(40, 50)], [big]), ([spot(40, 50, one_line=(5321.0, 0, 640)), spot(60, 50, one_line=(5321.0, 0, 640)),
                                                       spot(50, 65, one_line=None)], []), candidates=apart)
    assert sorted((q["x"], q["y"]) for q in found if q["kind"] == "source" and not q.get("nucleus")) == [(40, 50), (50, 65)]
    assert [(q["x"], q["inside"] is found[0]) for q in apart] == [(60, True)]


def test_an_emission_knot_under_a_star_is_seen_and_a_bare_star_is_not():
    F = field(seed=3)
    wave, flux = spectra(F)
    lines = [dict(arm=0, start=c - 5, stop=c + 6, peaks=[None] * 4) for c in (500, 1200)]
    knot = np.exp(-0.5 * ((F.x - 60) ** 2 + (F.y - 60) ** 2) / (F.fwhm / 2.355) ** 2)
    for line in lines:
        flux += 20.0 * knot[:, None] * np.exp(-0.5 * ((np.arange(len(wave)) - line["start"] - 5) / 2.0) ** 2)
    for x, y in ((60, 60), (35, 45)):       # two equal stars, continuum only
        flux += 200.0 * np.exp(-0.5 * ((F.x - x) ** 2 + (F.y - y) ** 2) / (F.fwhm / 2.355) ** 2)[:, None]
    holes = [(60, 60, 7.0), (35, 45, 7.0)]
    assert aps_ifu_linesearch.knots_under_stars(F, dict(lines=lines, weight=np.ones(2)), holes) == [0]
    assert aps_ifu_linesearch.knots_under_stars(F, dict(lines=lines[:1], weight=np.ones(1)), holes) == []


def test_noise_spectra_have_no_line():
    F = field(seed=8)
    spectra(F, seed=9)
    assert aps_ifu_linesearch.detect_lines(F, {}) == ([], [])


def segment(monkeypatch, F, **options):
    monkeypatch.setattr(src, "load_field", lambda *a, **k: F)
    monkeypatch.setattr(src.fits, "getheader", lambda *a, **k: fits.Header())
    monkeypatch.setattr(src.aps_cube_corrections, "ifu_mode", lambda header: "LIFU")
    return src.segment(["cube"], **options)


def test_a_failed_line_image_is_recorded_and_the_white_patches_stay(monkeypatch, capsys):
    F = field(galaxy, seed=1)
    F.v = F.v + star(F, 72.0, 50.0, 45.0)

    def broken(*a, **k):
        raise ValueError("no spectra")

    monkeypatch.setattr(aps_ifu_linesearch, "detect_lines", broken)
    objects, segmap, areas, info = segment(monkeypatch, F, children=True)
    assert info["lines"]["error"] == "ValueError: no spectra" and "NO LINE IMAGE" in capsys.readouterr().out
    assert len(objects) == len(areas) >= 2 and sorted(a["rule"] for a in areas) == ["child"] * (len(areas) - 2) + ["nucleus", "parent"]
    assert areas[1]["parent"] == 0 and set(np.unique(segmap)) == set(range(len(areas) + 1))
    alone = segment(monkeypatch, F)
    assert [a["rule"] for a in alone[2]] == ["parent"]


def test_no_patch_without_an_observed_spaxel():
    F = field(seed=1)
    disc = np.hypot(*(np.indices(SHAPE) - 50.0)) < 6
    observed = np.indices(SHAPE)[1] > 60
    found = [dict(x=50, y=50, sn=9.0, mask=disc.copy(), kind="host", light="white", parent=-1),
             dict(x=58, y=50, sn=9.0, mask=np.roll(disc, 8, 1), kind="source", light="white", parent=0),
             dict(x=80, y=50, sn=9.0, mask=np.roll(disc, 30, 1), kind="source", light="white", parent=0)]
    observed[:, :64] = False
    kept = src.with_beam(F, found, observed)
    assert [q["x"] for q in kept] == [50, 80] or [q["x"] for q in kept] == [80]
    assert all((q["mask"] & observed).any() for q in kept)


def test_a_row_without_data_leaves_the_patch_table():
    from astropy.table import Table
    from astropy.wcs import WCS

    h = fits.Header()
    h.update(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=150.0, CRVAL2=30.0, CRPIX1=50.5, CRPIX2=50.5,
             CD1_1=-PIX / 3600, CD2_2=PIX / 3600, CUNIT1="deg", CUNIT2="deg", RADESYS="ICRS")
    s = object.__new__(aps_ifu_prepare.ifu_seg2d)
    s.extc_wcs, s.white_fill, s.area_regions = WCS(h), 1.0, []
    s.observed, s.region = np.indices(SHAPE)[1] > 60, "contrast"
    ra, dec = s.extc_wcs.pixel_to_world_values([80.0, 20.0], [50.0, 50.0])
    table = Table(dict(id=[1, 2], RA_icrs=ra, DEC_icrs=dec, A_world=[5 / 3600] * 2, B_world=[5 / 3600] * 2,
                       angle=[0.0, 0.0], type=["T", "T"]))
    assert list(s._drop_empty(table)["id"]) == [1]


def test_sky_fibres_inside_the_array_belong_to_it():
    y, x = np.mgrid[0:10, 0:10] * 3.1 / 3600
    ra = np.r_[150 + x.ravel() / np.cos(np.radians(30)), 150.05 + np.arange(6) * 3.1 / 3600]
    dec = np.r_[30 + y.ravel(), np.full(6, 30.05)]
    use = np.array(["T"] * 60 + ["S"] * 46)
    assert on_array(ra, dec, use).tolist() == [True] * 100 + [False] * 6
    bundles = np.r_[np.zeros(7), np.ones(7), 2 * np.ones(7)]        # mIFU: no group holds most fibres
    assert on_array(150 + bundles, 30 + np.tile(np.arange(7), 3) / 3600.0, np.array(["T"] * 14 + ["S"] * 7)).sum() == 14


@pytest.mark.parametrize("cusp", [0.0, 120.0])
def test_a_galaxy_always_has_a_patch_on_its_nucleus_and_its_spectrum_is_taken_there(monkeypatch, cusp):
    """a lopsided galaxy, smooth or with a bright nucleus: the ellipse round it is not centred on the nucleus"""
    def light(x, y):
        return 300.0 * np.exp(-np.hypot(x - 35, y - 50) / np.where(x > 35, 22.0, 6.0))

    F = field(light, seed=3)
    F.v = F.v + star(F, 35.0, 50.0, max(cusp, 1e-3))
    for children in (True, False):
        monkeypatch.setattr(aps_ifu_linesearch, "detect_lines", lambda *a, **k: ([], []))
        _objects, _segmap, areas, info = segment(monkeypatch, F.copy(v=F.v.copy()), children=children)
        assert [a["rule"] for a in areas].count("parent") == 1
        galaxy = next(a for a in areas if a["rule"] == "parent")
        nucleus = [a for a in areas if a["rule"] == "nucleus"]
        assert len(nucleus) == (1 if children else 0) and all(a["parent"] == 0 and a["region"][50, 35] for a in nucleus)
        for area in (galaxy, *nucleus):
            assert np.hypot(area["spectrum_at"][0] - 35, area["spectrum_at"][1] - 50) <= 2.5
        ys, xs = np.nonzero(galaxy["region"])
        assert abs(xs.mean() - 35) > 4                      # where the spectrum was taken before


def real_star(F, x, y, height, slope=2.5):
    """a star with wings: Moffat of slope 2.5, of a different width in each exposure"""
    r, out = np.hypot(F.x - x, F.y - y) * PIX, np.zeros(len(F.x))
    tables = [aps_ifu_starfit.profile(width, slope, DIAMETER) for width in (0.8, 1.1, 1.4)]
    for e, table in enumerate(tables):                      # the same light in every exposure
        out[F.e == e] = aps_ifu_starfit.at(table, r[F.e == e])
    return height * out / np.mean([table[0] for table in tables])


def test_a_bright_star_is_one_patch_that_grows_with_it_without_rings_or_a_halo_object(monkeypatch):
    monkeypatch.setattr(aps_ifu_linesearch, "detect_lines", lambda *a, **k: ([], []))
    sizes = []
    for height in (60.0, 4000.0):
        F = field(seed=11)
        F.v = F.v + real_star(F, 40.0, 55.0, height)
        _objects, _segmap, areas, info = segment(monkeypatch, F, stars=[(40.3, 54.8)])
        others = [p for p in info["patches"] if not p["star"]]      # no ring, no halo; one chance peak of the noise at most
        assert info["n_whole"] == 0 and len(others) <= 1 and all(p["sn"] < 5 for p in others)
        assert info["patches"][0]["star"] and areas[0]["region"][55, 40]
        sizes.append(int(areas[0]["region"].sum()))
    assert sizes[1] > 3 * sizes[0]


def test_a_star_field_is_no_extended_object(monkeypatch):
    monkeypatch.setattr(aps_ifu_linesearch, "detect_lines", lambda *a, **k: ([], []))
    rng = np.random.default_rng(2)
    F = field(seed=12)
    places = [(x + rng.uniform(-3, 3), y + rng.uniform(-3, 3)) for x in range(15, 90, 14) for y in range(15, 90, 14)]
    for x, y in places:
        F.v = F.v + real_star(F, x, y, 10 ** rng.uniform(1.6, 3.3))
    _objects, _segmap, _areas, info = segment(monkeypatch, F, stars=places)
    assert info["n_whole"] == 0 and info["n_children"] == 0
    assert sum(p["star"] for p in info["patches"]) >= 0.9 * len(places) and len(info["patches"]) <= 1.1 * len(places)


def test_a_star_at_the_edge_is_found_beside_its_catalogued_place_and_wide_light_at_a_star_stays():
    F = field(seed=13)
    edge = F.x.max() - 2.0
    blob = 900 * np.exp(-0.5 * np.hypot(F.x - 40, F.y - 40) ** 2 / 14.0 ** 2)          # far wider than a star
    F.v = F.v + real_star(F, edge, 50.0, 3000.0) + blob
    level = aps_ifu_starfit.smooth_level(F, 4 * F.fwhm)
    fit = aps_ifu_starfit.Stars(F, [(edge - 2.0, 51.5), (38.0, 41.5)], np.ones(len(F.v)), level)
    assert np.hypot(fit.x[0] - edge, fit.y[0] - 50.0) < 0.8 and abs(fit.height[0] / 3000.0 - 1) < 0.15
    assert list(fit.star) == [True, False] and fit.height[1] == 0          # its light stays
    near = F.use & (np.hypot(F.x - edge, F.y - 50) < F.fwhm)
    assert np.abs(F.v - fit.model)[near].max() < 0.15 * 3000


def test_the_stars_of_a_blend_keep_the_places_of_the_catalogue_and_exposures_their_own_gain_and_shift():
    F, near_, far = field(seed=14), (46.0, 50.0), (52.5, 53.0)
    gain, move = np.array([0.7, 1.0, 1.3]), np.array([[0.6, 0.0], [-0.3, 0.5], [-0.3, -0.5]])
    for (x, y), height in ((near_, 9000.0), (far, 5000.0), ((20.0, 75.0), 3000.0), ((78.0, 30.0), 2000.0)):
        for e in range(3):
            m = F.e == e
            F.v[m] += gain[e] * real_star(F, x + move[e, 0], y + move[e, 1], height)[m]
    level = aps_ifu_starfit.smooth_level(F, 4 * F.fwhm)
    # catalogue and cube differ by one shift
    fit = aps_ifu_starfit.Stars(F, [(x + 1.2, y - 0.8) for x, y in (near_, far, (20.0, 75.0), (78.0, 30.0))], np.ones(len(F.v)), level)
    assert fit.height / np.array([9000.0, 5000.0, 3000.0, 2000.0]) == pytest.approx(1.0, abs=0.1)
    assert np.array(list(fit.gain.values())) / np.mean(list(fit.gain.values())) == pytest.approx(gain, abs=0.08)
    assert fit.free.all() and fit.miss < 0.1


def test_a_star_at_the_middle_of_an_object_is_one_only_when_it_looks_like_the_others():
    F = field(seed=16)
    others = [(20.0, 75.0, 3000.0), (78.0, 30.0, 2000.0), (75.0, 78.0, 2500.0)]
    bright, middle = (48.0, 60.0, 9000.0), (40.0, 30.0)
    for x, y, height in (*others, bright):
        F.v = F.v + real_star(F, x, y, height)
    F.v = F.v + 3000.0 * np.exp(-np.hypot(F.x - middle[0], F.y - middle[1]) / 6.0)        # a galaxy
    level = aps_ifu_starfit.smooth_level(F, 4 * F.fwhm)
    places = [q[:2] for q in others] + [bright[:2], middle]
    fit = aps_ifu_starfit.Stars(F, places, np.ones(len(F.v)), level, core=2)
    assert list(fit.star) == [True] * 4 + [False] and fit.height[4] == 0
    assert fit.model[np.hypot(F.x - middle[0], F.y - middle[1]) < 6].max() < 100


def test_a_star_on_a_galaxy_is_taken_off_and_has_a_patch_of_its_own(monkeypatch):
    monkeypatch.setattr(aps_ifu_linesearch, "detect_lines", lambda *a, **k: ([], []))
    F = field(galaxy, seed=15)
    F.v = F.v + real_star(F, 66.0, 50.0, 2500.0)
    _objects, _segmap, areas, info = segment(monkeypatch, F, cut=[(66.0, 50.0)], holes=[(66.0, 50.0, 9.0)])
    stars = [p for p in info["patches"] if p["star"]]
    assert len(stars) == 1 and np.hypot(stars[0]["x"] - 66, stars[0]["y"] - 50) < 2 and stars[0]["parent"] == -1
    assert info["n_whole"] == 1 and sum(p["kind"] == "host" for p in info["patches"]) == 1


def test_the_lines_of_an_object_come_from_the_light_round_a_knot_and_no_sky_line():
    """a rotating disc with one line everywhere, a bright knot with another line, a sky line and a cosmic ray"""
    F, rng = field(), np.random.default_rng(6)
    inside = np.hypot(*(np.indices(SHAPE) - 50)) < 40
    channel, wave = np.arange(2000), 5000.0 + 0.5 * np.arange(2000)
    centre = 640 + 0.3 * (F.x - 50)                         # channels: the motion across the disc
    def line(at, height):
        return np.asarray(height)[:, None] * np.exp(-0.5 * ((channel - np.asarray(at)[:, None]) / 2.0) ** 2)
    n = len(F.x)
    rest = rng.normal(0, 1, (n, 2000)) + line(centre, np.full(n, 3.0)) + line(np.full(n, 900), np.full(n, 3.0))
    rest += line(np.full(n, 1200), 60 * np.exp(-0.5 * (np.hypot(F.x - 60, F.y - 40) / (F.fwhm / 2.355)) ** 2))
    rest += line(np.full(n, 1500), 6.0 * (F.e == 1))        # one exposure only
    rest[:, 1650:1800] += 4.0                               # a step of the continuum
    F.sky = dict(x=np.repeat([200.0, 400, 600, 800], 10), y=np.tile(np.arange(10) * 6.0, 4))
    left = np.repeat([1.0, 5.0, 3.0, 2.0], 10)              # what the sky line leaves differs along the slit
    dark = rng.normal(0, 1, (40, 2000)) + line(np.full(40, 900), left)
    info = dict(arms=[dict(rest=rest, wave=wave, live=np.ones(2000, bool), dark=dark)])
    lines = aps_ifu_linesearch.object_lines(F, info, inside, 60, 40)
    assert [abs(l["wave"] - 5321.5) < 3 for l in lines] == [True] and lines[0]["n"] >= 5
    match = aps_ifu_linesearch.on_own_line
    assert match(lines, 0, 643) is lines[0] and 4 <= lines[0]["high"] - lines[0]["low"] <= 12
    assert not any(match(lines, 0, c) for c in (628, 660, 900, 1200, 1500)) and match(lines, 1, 643) is None
    left = aps_ifu_linesearch.object_lines(F, info, inside, 25, 50)
    assert match(left, 0, 632) and not match(left, 0, 643)              # there the disc moves the other way


@pytest.mark.parametrize("own_line, channel, patch", [(True, 640, True), (True, 700, False), (False, 640, False)])
def test_a_knot_on_the_line_of_its_own_object_is_a_patch_when_asked_for(own_line, channel, patch):
    yy, xx = np.indices(SHAPE)
    F = field()
    big = dict(x=50, y=50, sn=9.0, scale=src.NSCALE, mask=np.hypot(xx - 50, yy - 50) < 30)
    knots = [dict(x=x, y=50, sn=8.0, scale=0, mask=np.hypot(xx - x, yy - 50) < 4, one_line=(5320.0, 0, channel))
             for x in (60, 90)]                                      # the second lies in no object
    shown = [dict(arm=0, low=637, high=643, wave=5320.0, n=4, sn=9.0)]
    apart = []
    found = src.assemble(F, ([], [big]), (knots, []), candidates=apart, lines_of=lambda mask, x, y: shown,
                         own_line=own_line)
    kept = [q for q in found if q["kind"] == "source" and not q.get("nucleus")]
    assert [q["x"] for q in kept] == ([60] if patch else []) and all(found[q["parent"]]["kind"] == "host" for q in kept)
    assert [q["x"] for q in apart] == ([90] if patch else [60, 90])
    if not patch:
        assert apart[0]["match"] == (5320.0 if channel == 640 else None) and apart[0]["shown"] == shown


def test_the_nucleus_is_the_centre_of_the_light_and_not_a_bright_knot_or_a_shifted_ellipse():
    yy, xx = np.indices(SHAPE)
    F, mask = field(), np.hypot(xx - 50, yy - 50) < 45
    galaxy = 60 * np.exp(-np.hypot(xx - 62, yy - 58) / 12)
    knot = 90 * np.exp(-0.5 * np.hypot(xx - 30, yy - 45) ** 2 / (F.fwhm / src.SIGMA) ** 2)
    x, y = src.centre_of(F, galaxy + knot, mask)
    assert np.hypot(x - 62, y - 58) <= 2
    bulge = dict(x=62, y=58, sn=50.0, scale=1, light="white", kind="source", parent=0, star=False,
                 mask=np.hypot(xx - 62, yy - 58) < 6)
    beside = dict(bulge, x=52, y=50, mask=np.hypot(xx - 52, yy - 50) < 4)
    host = dict(x=48, y=48, sn=30.0, mask=mask)         # the peak of the wide light, once the bulge was filled
    assert src.nucleus(F, 0, host, [beside, bulge], galaxy + knot) == []
    assert bulge.get("nucleus") and not beside.get("nucleus") and np.hypot(host["at"][0] - 62, host["at"][1] - 58) <= 2


def test_the_slices_go_through_the_filter_in_tiles_as_they_do_at_once():
    F = field(seed=3)
    at = aps_ifu_linesearch.places(F)
    matrix = aps_ifu_linesearch.contrast_matrix(F, F.use, at)
    values = np.random.default_rng(1).normal(0, 1, (len(F.x), 7)).astype("f4")
    tiles = aps_ifu_linesearch.Tiles(matrix, at, 4 * F.fwhm)
    assert np.allclose(tiles @ values, matrix @ values, atol=2e-5)
    assert np.allclose(tiles.squared() @ values ** 2, matrix ** 2 @ values ** 2, atol=2e-6)
    assert sum(part.size for _r, _n, part in tiles.blocks) < 0.8 * matrix.size


def spot(x, y, r=4, **more):
    yy, xx = np.indices(SHAPE)
    return dict(dict(x=x, y=y, sn=8.0, scale=0, mask=np.hypot(xx - x, yy - y) < r), **more)


def test_a_galaxy_with_all_its_knots_is_one_patch_and_no_pixel_of_a_knot_is_lost(monkeypatch):
    monkeypatch.setattr(aps_ifu_linesearch, "detect_lines", lambda *a, **k: ([], []))
    F = field(galaxy, seed=1)
    for x in (30.0, 72.0):
        F.v = F.v + star(F, x, 50.0, 60.0)
    parts = segment(monkeypatch, F.copy(v=F.v.copy()), children=True)[2]
    _objects, segmap, areas, info = segment(monkeypatch, F)
    assert len(parts) > 2 and [a["rule"] for a in areas] == ["parent"] and set(np.unique(segmap)) == {0, 1}
    assert info["n_children"] == len(parts) - 1 == len(areas[0]["parts"])
    for part in parts:
        assert not (part["region"] & ~areas[0]["region"]).any()


@pytest.mark.parametrize("x, light, shared, own", [
    (84, "line", (2, 1), False), (84, "line", (1, 0), False), (84, "line", (0, None), False),   # its pixels reach the object
    (86, "line", (2, 0), True), (60, "line", (2, 0), True),     # clearly another source, beside the object and on it
    (98, "line", (1, 0), True), (98, "line", (1, 1), True),     # too far
    (86, "both", (2, 1), True), (80, "both", (2, 1), False),    # seen in white light: its peak must be at the edge,
    (86, "both", (2, 2), False), (86, "both", (1, 1), False), (98, "both", (2, 2), True)])   # or its lines are those of the object
def test_a_knot_at_the_edge_belongs_to_the_object_unless_it_is_clearly_another_source(x, light, shared, own):
    F = field()
    big = spot(50, 50, 30, sn=9.0, scale=src.NSCALE)
    found = src.assemble(F, ([spot(x, 50)] if light == "both" else [], [big]), ([spot(x, 50)], []), shared=lambda mask, q: shared)
    knot = next(q for q in found if q["kind"] == "source" and not q.get("nucleus"))
    assert knot["light"] == light and (knot["parent"] == -1) == own
    assert own or found[0]["mask"][knot["mask"]].all()


@pytest.mark.parametrize("seen, own", [(1, False), (0, True), (None, True)])
def test_a_knot_in_the_ellipse_of_an_object_needs_a_line_of_it(seen, own):
    F = field()
    big = spot(50, 50, 30, sn=9.0, scale=src.NSCALE)
    big["mask"][62:, 62:] = False                       # a bay in the outline, inside the ellipse
    found = src.assemble(F, ([], [big]), ([spot(70, 70, 2)], []), shared=lambda mask, q: (1, seen))
    assert (found[-1]["parent"] == -1) == own


def test_what_is_linked_to_a_part_is_part_of_the_object():
    """a chain of knots, each 2.6 beams from the last one: only the first is near the outline"""
    F = field()
    big = spot(30, 50, 25, sn=9.0, scale=src.NSCALE)
    places = [30 + 25 + int(k * 2.6 * F.fwhm) for k in (1, 2, 3)]
    for q in (lambda mask, q: (1, 1)), (lambda mask, q: (1, 0)):
        found = src.assemble(F, ([], [dict(big)]), ([spot(x, 50, 2) for x in places[::-1]], []), shared=q)
        knots = [p for p in found if p["kind"] == "source" and not p.get("nucleus")]
        assert {p["parent"] for p in knots} == ({0} if q(None, None)[1] else {-1}) and len(knots) == 3
        assert all(found[0]["mask"][50, x] == bool(q(None, None)[1]) for x in places)


@pytest.mark.parametrize("waves, seen", [((640, 1200), 2), ((640, 1500), 1), ((900, 1500), 0)])
def test_the_lines_that_a_source_shares_with_an_object(waves, seen):
    """an object that turns, with lines at the channels 640 and 1200; the source at (60, 40) has two lines"""
    F, rng, channel = field(), np.random.default_rng(6), np.arange(2000)
    inside = np.hypot(*(np.indices(SHAPE) - 50)) < 40
    rest = rng.normal(0, 1, (len(F.x), 2000))
    for at in (640, 1200):
        rest += 1.0 * np.exp(-0.5 * ((channel - (at + 0.3 * (F.x - 50))[:, None]) / 2.0) ** 2)
    knot = np.exp(-0.5 * (np.hypot(F.x - 60, F.y - 40) / (F.fwhm / 2.355)) ** 2)
    for at in waves:
        rest += 30 * knot[:, None] * np.exp(-0.5 * ((channel - at) / 2.0) ** 2)
    lines = [dict(arm=0, start=at - 4, stop=at + 5) for at in waves]
    info = dict(arms=[dict(rest=rest, wave=5000.0 + 0.5 * channel, live=np.ones(2000, bool))], lines=lines, weight=np.ones(2),
                noise=np.ones(2), values=np.stack([rest[:, q["start"]:q["stop"]].sum(1) for q in lines], 1))
    source = dict(x=60, y=40, sn=30.0, scale=1)
    assert aps_ifu_linesearch.lines_shared(F, info, inside, source) == (2, seen)
    info.update(lines=lines[:1], weight=np.ones(1), noise=np.ones(1), values=info["values"][:, :1], parts={})
    assert aps_ifu_linesearch.lines_shared(F, info, inside, source) == (1, min(seen, 1))
    assert aps_ifu_linesearch.lines_shared(F, info, inside & False, source) == (1, None)


@pytest.mark.parametrize("case, seen", [("line", True), ("line behind a sky line", True), ("rest of a sky line", False), ("masked", False),
                                        ("320 km/s away", False), ("turns", True), ("nothing", False)])
def test_what_counts_as_a_line_of_an_object(case, seen):
    """300 fibres: their mean has so little noise that the rest of a sky line stands far above it, and the sky fibres show the same"""
    rng, channel = np.random.default_rng(8), np.arange(3000)
    wave, at = 6000.0 + 0.5 * channel, 1500
    shape = np.exp(-0.5 * ((channel - at) / 2.5) ** 2)
    bundles = np.repeat(np.arange(8), 12)
    rest, dark, ok = rng.normal(0, 1, (300, 3000)), rng.normal(0, 1, (96, 3000)), np.ones(3000, bool)
    if "sky line" in case:
        rest += 1.0 * shape
        dark += (1.0 + 0.2 * rng.normal(0, 1, 8))[bundles][:, None] * shape
    if case.startswith("line"):
        rest += 2.0 * shape
    if case == "turns":
        rest += 1.0 * np.exp(-0.5 * ((channel - at - 9 * np.linspace(-1, 1, 300)[:, None]) / 2.5) ** 2)
    if case == "320 km/s away":
        rest += 2.0 * np.exp(-0.5 * ((channel - at - 320 / 299792.458 * wave[at] / 0.5) / 2.5) ** 2)
    if case == "masked":
        rest[:, at - 8:at + 9] += 5.0
        ok[at - 8:at + 9] = False
    sky = aps_ifu_linesearch.sky_lines(dark, bundles)
    assert aps_ifu_linesearch.shows_line(rest, ok, wave, at, np.arange(300), sky) == seen
    if case == "rest of a sky line":
        assert aps_ifu_linesearch.shows_line(rest, ok, wave, at, np.arange(300))       # without the sky fibres nobody can tell
    assert aps_ifu_linesearch.sky_lines(dark[:10], bundles[:10]) == (0.0, 0.0)


@pytest.mark.parametrize("x, shared, own", [(84, (1, 0), False), (90, (3, 1), False), (90, (3, 0), True), (86, (3, 0), True)])
def test_light_of_the_lines_beside_a_galaxy_is_part_of_it(x, shared, own):
    F = field()
    big, arm = spot(50, 50, 30, sn=9.0, scale=src.NSCALE), spot(x, 50, 6, scale=src.NSCALE)
    single = spot(x, 50, 2, one_line=(5320.0, 0, 640))
    apart = []
    found = src.assemble(F, ([], [big]), ([spot(x, 53, 2), single], [arm]), candidates=apart,
                         shared=lambda mask, q: shared if mask[50, 50] else (3, 3))
    hosts = [q for q in found if q["kind"] == "host"]
    assert len(hosts) == (2 if own else 1) and (hosts[0]["mask"] & arm["mask"]).any() == (not own)
    knot = next(q for q in found if q["kind"] == "source" and q["light"] == "line")
    assert found[knot["parent"]] is hosts[-1] and apart[0]["inside"] is hosts[-1]


def test_two_pieces_of_a_knot_closer_than_the_beam_are_one_source_and_a_star_keeps_its_place():
    F = field()
    assert len(src.assemble(F, ([spot(40, 50, 2)], []), ([spot(44, 50, 2)], []))) == 1
    assert len(src.assemble(F, ([spot(40, 50, 2)], []), ([spot(47, 50, 2)], []))) == 2
    assert len(src.assemble(F, ([spot(40, 50, 2, catalogued=True)], []), ([spot(44, 50, 2)], []))) == 2


def test_a_cosmic_ray_is_taken_out_of_the_white_light_and_emission_lines_stay():
    """the hit has the height that doubled the white light of a fibre; the lines are of a knot that sits anywhere among the fibres"""
    F = field(seed=4)
    rng, channel = np.random.default_rng(1), np.arange(3000)
    flux = rng.standard_normal((len(F.x), 3000)).astype("f4") + 1.0
    good = np.ones(flux.shape, bool)
    lines = np.sum([np.exp(-0.5 * ((channel - c) / s) ** 2) for c, s in ((700, 1.0), (1500, 2.5))], 0)
    for x, y in rng.uniform(15, 85, (12, 2)):
        flux += (star(F, x, y, 3000.0)[:, None] * lines).astype("f4")
    assert not src.spikes(F, flux, good).any()
    hit = int(np.argmin(np.hypot(F.x - 50, F.y - 50)))
    flux[hit, 2200:2203] += [300.0, 1500.0, 200.0]
    flux[hit, 1500] += 60000.0                          # on the line of a knot as well
    found = src.spikes(F, flux, good)
    assert found[hit, 2200:2203].all() and found.sum() <= 12 and set(np.flatnonzero(found.any(1))) == {hit}
    F.use[(F.e != F.e[hit]) & (np.hypot(F.x - F.x[hit], F.y - F.y[hit]) < 6)] = False
    assert not src.spikes(F, flux, good).any()          # no other exposure looked there: not known


def test_the_slope_beside_a_nucleus_does_not_hold_up_a_source_of_one_exposure():
    F = field(seed=2)
    def nucleus(x, y):
        return 3000.0 * np.exp(-np.hypot(x - 50, y - 50) / 9.0)
    F.v = F.v + nucleus(F.x, F.y)
    fibre = int(np.argmin(np.abs(np.hypot(F.x - 50, F.y - 50) - 12) + 100 * (F.e != 1)))
    F.v[fibre] += 400.0
    x, y = int(round(F.x[fibre])), int(round(F.y[fibre]))
    sigma, profile, tree = np.full(len(F.v), 10.0), src.point_source(F), src.cKDTree(np.column_stack([F.x, F.y]))
    light = src.light_maps(F)[0]
    assert src.lowest_snr(F, F.v - light, sigma, x, y, profile, tree) > src.LEVEL
    assert src.lowest_snr(F, F.v - src.light_round(F, x, y, tree, light), sigma, x, y, profile, tree) < src.LEVEL
    F.v = F.v + star(F, x, y, 400.0)                    # a source is there in every exposure
    assert src.lowest_snr(F, F.v - src.light_round(F, x, y, tree, light), sigma, x, y, profile, tree) > src.LEVEL


@pytest.mark.parametrize("second, star, hole, parts", [(300.0, False, False, 2), (300.0, False, True, 2), (60.0, False, False, 1), (300.0, True, False, 1)])
def test_two_galaxies_in_one_light_are_two_and_a_knot_or_a_star_is_none(second, star, hole, parts):
    """`hole`: the middle of the second one is not in the extended light, most of it is"""
    F, xx = field(seed=3), np.indices(SHAPE)[1]
    for at, height in ((28, 400.0), (72, second)):
        distance = np.hypot(F.x - at, F.y - 50)
        F.v = F.v + height * np.exp(-distance / 5.0) + 8.0 * np.exp(-distance / 25.0)
    host, other = spot(50, 50, 45, light="white"), spot(72, 50, 10, light="white")
    whole = host["mask"]
    if hole:
        host["mask"] = whole & ~spot(72, 50, 5)["mask"]
    found = src.galaxies_of(F, host, [spot(28, 50, light="white"), other], [(72, 50)] if star else [])
    assert len(found) == parts and (sum(q["mask"].astype(int) for q in found) == whole).all()             # every pixel, once
    for q in found if parts == 2 else []:               # each has its half of the common light
        assert (np.abs(xx[q["mask"]] - q["x"]) <= np.abs(100 - q["x"] - xx[q["mask"]]) + 8).mean() > 0.9
