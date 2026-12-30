"""Sources from local contrast in units of the measured noise (aps_ifu_sources, aps_ifu_linesearch): made-up fibres,
no files."""
import numpy as np
import pytest
from astropy.io import fits
from scipy import sparse

from PyAPS import aps_cube_corrections, aps_ifu_linesearch, aps_ifu_prepare, aps_ifu_sources as src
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
                 v=NOISE * rng.standard_normal(24))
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


def test_the_slit_residual_goes_and_a_source_stays():
    F = field(seed=4)
    F.v = F.v + star(F, 50.0, 50.0, 30.0)
    plain = src.slit_pattern(F)
    assert np.abs(plain).max() == 0.0
    F.v = F.v + 6.0 * (F.fid < 14)
    pattern = src.slit_pattern(F)
    assert np.median(pattern[F.fid < 14]) == pytest.approx(6.0, abs=1.2)
    assert np.abs(pattern[F.fid > 40]).max() == 0.0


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
    objects, segmap, areas, info = segment(monkeypatch, F)
    assert info["lines"]["error"] == "ValueError: no spectra" and "NO LINE IMAGE" in capsys.readouterr().out
    assert len(objects) == len(areas) >= 2 and sorted(a["rule"] for a in areas) == ["child"] * (len(areas) - 2) + ["nucleus", "parent"]
    assert areas[1]["parent"] == 0 and set(np.unique(segmap)) == set(range(len(areas) + 1))
    alone = segment(monkeypatch, F, children=False)
    assert [a["rule"] for a in alone[2]] == ["parent", "nucleus"]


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
        assert len(nucleus) == 1 and nucleus[0]["parent"] == areas.index(galaxy) or nucleus[0]["parent"] == 0
        for area in (galaxy, nucleus[0]):
            assert np.hypot(area["spectrum_at"][0] - 35, area["spectrum_at"][1] - 50) <= 2.5
        assert nucleus[0]["region"][50, 35]
        ys, xs = np.nonzero(galaxy["region"])
        assert abs(xs.mean() - 35) > 4                      # where the spectrum was taken before


def real_star(F, x, y, height, slope=2.5):
    """a star with wings: Moffat of slope 2.5, of a different width in each exposure"""
    from PyAPS import aps_ifu_starfit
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


def test_a_star_at_the_edge_is_found_beside_its_catalogued_place_and_what_is_no_star_is_not_taken_off():
    from PyAPS import aps_ifu_starfit
    F = field(seed=13)
    edge = F.x.max() - 2.0
    blob = 900 * np.exp(-0.5 * np.hypot(F.x - 40, F.y - 40) ** 2 / 14.0 ** 2)          # far wider than a star
    F.v = F.v + real_star(F, edge, 50.0, 3000.0) + blob
    level = aps_ifu_starfit.smooth_level(F, 4 * F.fwhm)
    fit = aps_ifu_starfit.Stars(F, [(edge - 2.0, 51.5), (40.0, 40.0)], np.ones(len(F.v)), level)
    assert np.hypot(fit.x[0] - edge, fit.y[0] - 50.0) < 0.8 and abs(fit.height[0] / 3000.0 - 1) < 0.15
    assert list(fit.free) == [True, False] and fit.model[np.hypot(F.x - 40, F.y - 40) < 5].max() < 30
    near = F.use & (np.hypot(F.x - edge, F.y - 50) < F.fwhm)
    assert np.abs(F.v - fit.model)[near].max() < 0.15 * 3000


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
