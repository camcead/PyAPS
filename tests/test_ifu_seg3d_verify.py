"""seg3d verification on the single exposures (aps_ifu_seg3d_verify): synthetic fibre spectra only."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from PyAPS import aps_ifu_seg3d as seg3d
from PyAPS import aps_ifu_seg3d_verify as verify

RA, DEC = 150.0, 30.0
STEP = 0.5
WAVE = np.arange(5000.0, 5600.0, STEP)
LINE = 5300.0
WIDTH = 2.5                                    # FWHM of the line template, A
DITHERS = ((0.0, 0.0), (1.7, 0.0), (0.85, 1.47))
MODEL = verify.SourceModel()


def hex_fibres(dither, pitch=3.4, half=20.0):
    """offsets (arcsec) of a hexagonal fibre array, moved by the dither"""
    out = []
    for row, y in enumerate(np.arange(-half, half, pitch * np.sqrt(3) / 2)):
        for x in np.arange(-half, half, pitch) + (row % 2) * pitch / 2:
            out.append((x + dither[0], y + dither[1]))
    return np.array(out)


def line_profile(wave_A, centre=LINE, fwhm=WIDTH):
    sigma = fwhm / verify.FWHM_SIGMA
    return np.exp(-0.5 * ((wave_A - centre) / sigma) ** 2) * STEP / (np.sqrt(2 * np.pi) * sigma)


def load_synthetic(path, pair="FIBRE", noss=True):
    """the synthetic single files of these tests (APSOB reads real L1 headers, which they lack)"""
    with fits.open(path) as hdul:
        arm = hdul[1].name.split("_")[0]
        header = hdul[arm + "_DATA"].header
        table = hdul["FIBTABLE"].data
        return dict(wave=header["CRVAL1"] + np.arange(header["NAXIS1"]) * header["CD1_1"], noss=None,
                    data=np.asarray(hdul[arm + "_DATA"].data, np.float32), ivar=np.asarray(hdul[arm + "_IVAR"].data, np.float32),
                    ra=np.asarray(table["FIBRERA"], float), dec=np.asarray(table["FIBREDEC"], float),
                    use=np.array([str(x).strip() for x in table["TARGUSE"]]) == "T")


@pytest.fixture(autouse=True)
def synthetic_reader(monkeypatch):
    monkeypatch.setattr(verify, "load_single", load_synthetic)
    monkeypatch.setattr(verify.aps_ifu_positions, "placement_column", lambda cubes: "FIBRE")


def write_field(path, sources=(), *, spikes=(), gap=None, dithers=DITHERS, seed=1, continuum=()):
    """A cube file and its single exposures on disk.

    sources: (x, y, sigma, total line flux, exposures that see it or None for all); spikes: (exposure, x, y, flux)
    added to the one fibre nearest (x, y); gap: (exposure, x, y, radius) fibres without data;
    continuum: (x, y, sigma, flux per channel, factor per exposure)."""
    rng = np.random.default_rng(seed)
    cube = fits.Header()
    cube["MODE"], cube["OBSMODE"] = "LOWRES", "LIFU"
    for k, dither in enumerate(dithers):
        at = hex_fibres(dither)
        data = rng.normal(0.0, 1.0, (len(at), len(WAVE)))
        ivar = np.ones_like(data)
        for x, y, sigma, flux, seen in sources:
            if seen is None or k in seen:
                share = MODEL.fraction(sigma, np.hypot(at[:, 0] - x, at[:, 1] - y))
                data += flux * share[:, None] * line_profile(WAVE)
        for x, y, sigma, level, factors in continuum:
            share = MODEL.fraction(sigma, np.hypot(at[:, 0] - x, at[:, 1] - y))
            data += level * factors[k] * share[:, None]
        for exposure, x, y, flux in spikes:
            if exposure == k:
                data[np.argmin(np.hypot(at[:, 0] - x, at[:, 1] - y))] += flux * line_profile(WAVE)
        if gap is not None and gap[0] == k:
            gone = np.hypot(at[:, 0] - gap[1], at[:, 1] - gap[2]) < gap[3]
            data[gone], ivar[gone] = 0.0, 0.0
        table = fits.BinTableHDU.from_columns([
            fits.Column("FIBRERA", "D", array=RA + at[:, 0] / 3600 / np.cos(np.radians(DEC))),
            fits.Column("FIBREDEC", "D", array=DEC + at[:, 1] / 3600),
            fits.Column("TARGUSE", "1A", array=np.full(len(at), "T"))], name="FIBTABLE")
        header = fits.Header()
        header["CRVAL1"], header["CD1_1"], header["CRPIX1"] = WAVE[0], STEP, 1.0
        fits.HDUList([fits.PrimaryHDU(),
                      fits.ImageHDU(data.astype(np.float32), header, name="BLUE_DATA"),
                      fits.ImageHDU(ivar.astype(np.float32), header, name="BLUE_IVAR"), table]
                     ).writeto(path / f"single_{k}.fit", overwrite=True)
        cube[f"PROV{k + 1:04d}"] = f"single_{k}.fit"
    name = str(path / "stackcube_0.fit")
    fits.PrimaryHDU(header=cube).writeto(name, overwrite=True)
    return name


def score(cube, x=0.0, y=0.0, wave=LINE, sign=1, flux_error=verify.FLUX_ERROR_DEFAULT, **config):
    candidate = seg3d.Candidate(0, 0, 0, wave, 8.0, 9)
    place = (RA + x / 3600 / np.cos(np.radians(DEC)), DEC + y / 3600)
    out = verify.verify_candidates([candidate], [place], [wave], [WIDTH], [sign], [cube], [],
                                   verify.VerifyConfig(flux_error=flux_error, **config))
    return out["results"][0]


def test_a_cosmic_ray_in_one_fibre_of_one_exposure_has_no_score(tmp_path):
    result = score(write_field(tmp_path, spikes=[(1, 0.0, 0.0, 60.0)]))
    assert result["single"] > 250                       # bright in that exposure
    assert result["score"] < 9                          # and still explained by it alone


def test_a_point_source_seen_by_the_dithers_scores_high(tmp_path):
    result = score(write_field(tmp_path, [(0.3, -0.2, 0.45, 60.0, None)]))
    assert result["score"] > 100 and result["reason"] == verify.SCORED
    assert np.hypot(result["dx"] - 0.3, result["dy"] + 0.2) <= 0.8
    assert result["sigma"] <= 0.8 and result["n_exp"] == 3


def test_a_point_source_on_one_fibre_of_one_exposure_cannot_be_told_from_a_cosmic_ray(tmp_path):
    """the source falls in the gaps of the other dithers: the score stays low however bright it is"""
    at = hex_fibres(DITHERS[0])
    x, y = at[np.argmin(np.hypot(*at.T))]
    result = score(write_field(tmp_path, spikes=[(0, x, y, 200.0)],
                               gap=None), x, y)
    assert result["score"] < 9
    seen_once = score(write_field(tmp_path, [(x, y, 0.45, 60.0, (0,))],
                                  dithers=((0.0, 0.0), (1.7, 0.98), (1.7, 0.98))), x, y)
    assert seen_once["score"] < 9 and seen_once["reason"] == verify.SEEN_ONCE


def test_an_extended_source_scores_high_and_wide(tmp_path):
    result = score(write_field(tmp_path, [(0.0, 0.0, 3.0, 150.0, None)]))
    assert result["score"] > 100 and result["sigma"] >= 1.5


def test_a_fibre_gap_counts_as_nothing(tmp_path):
    source = [(0.0, 0.0, 1.5, 80.0, None)]
    full = score(write_field(tmp_path, source))
    gapped = score(write_field(tmp_path, source, gap=(2, 0.0, 0.0, 4.0)))
    assert gapped["score"] > 40 and gapped["score"] < full["score"]
    assert gapped["n_exp"] >= 2


def test_a_fibre_that_should_have_seen_the_source_counts_against_it(tmp_path):
    both = score(write_field(tmp_path, [(0.0, 0.0, 1.5, 80.0, None)]))
    one = score(write_field(tmp_path, [(0.0, 0.0, 1.5, 80.0, (0,))]))
    assert one["score"] < 9 < both["score"]


def test_the_sign_flipped_detection_is_scored_the_same_way(tmp_path):
    cube = write_field(tmp_path, [(0.0, 0.0, 1.5, -80.0, None)])
    assert score(cube, sign=-1)["score"] > 100
    assert score(cube, sign=1)["score"] < 9


def test_one_exposure_is_not_verifiable(tmp_path):
    result = score(write_field(tmp_path, [(0.0, 0.0, 1.5, 80.0, None)], dithers=DITHERS[:1]))
    assert result["reason"] == verify.NOT_VERIFIABLE and "score" not in result


def test_the_flux_error_is_measured_on_continuum_sources(tmp_path):
    places = [(-8.0, -8.0), (8.0, -8.0), (-8.0, 8.0), (8.0, 8.0)]
    for factors, low, high in (((1.0, 1.0, 1.0), 0.0, 0.05), ((0.75, 1.0, 1.25), 0.15, 0.35)):
        cube = write_field(tmp_path, continuum=[(x, y, 1.5, 100.0, factors) for x, y in places])
        sky = [(RA + x / 3600 / np.cos(np.radians(DEC)), DEC + y / 3600) for x, y in places]
        value, n = verify.measure_flux_error([verify.read_arm(cube)], sky, MODEL)
        assert n == 12 and low <= value <= high
    assert verify.measure_flux_error([verify.read_arm(cube)], sky[:1], MODEL)[0] == verify.FLUX_ERROR_DEFAULT


# ------------------------------------------------------------------ through run_seg3d
NY = NX = 48
PIX = 0.5


def cube_header():
    h = fits.Header()
    for key, value in (("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", RA), ("CRVAL2", DEC),
                       ("CRPIX1", (NX + 1) / 2), ("CRPIX2", (NY + 1) / 2), ("CD1_1", -PIX / 3600),
                       ("CD2_2", PIX / 3600)):
        h[key] = value
    return h


def cube_with_line(monkeypatch, cube_file):
    """noise cube with one line at the field centre, written to the cube file and returned by the L1 loader"""
    rng = np.random.default_rng(3)
    data = rng.normal(0, 1, (len(WAVE), NY, NX))
    yy, xx = np.mgrid[:NY, :NX]
    spatial = np.exp(-0.5 * ((yy - (NY - 1) / 2) ** 2 + (xx - (NX - 1) / 2) ** 2) / 3.0 ** 2)
    data += 3.0 * np.exp(-0.5 * ((WAVE - LINE) / 1.2) ** 2)[:, None, None] * spatial
    header = cube_header()
    header["CTYPE3"], header["CRVAL3"], header["CD3_3"], header["CRPIX3"] = "AWAV", WAVE[0], STEP, 1.0
    primary = fits.getheader(cube_file, 0)
    fits.HDUList([fits.PrimaryHDU(header=primary),
                  fits.ImageHDU(data.astype(np.float32), header, name="BLUE_DATA"),
                  fits.ImageHDU(np.ones(data.shape, np.float32), header, name="BLUE_IVAR")]
                 ).writeto(cube_file, overwrite=True)

    def load(infiles, lmin, lmax, **kwargs):
        return seg3d.Cube(data, np.ones_like(data), cube_header(), WAVE, np.ones((NY, NX)), np.ones((NY, NX)))

    monkeypatch.setattr(seg3d, "load_wavelength_range", load)
    monkeypatch.setattr(seg3d, "_native_wave_range", lambda f: (WAVE[0], WAVE[-1]))


def run(tmp_path, cube_file, **kwargs):
    return seg3d.run_seg3d([cube_file], "x", str(tmp_path), spatial_bin=1, pixscale_arcsec=PIX,
                           spatial_fwhm_arcsec=3.0, no_bright_mask=True, **kwargs)


def at_line(table):
    return table[np.abs(table["wave_A"] - LINE) < 3]


def test_run_seg3d_writes_the_score_of_both_signs(tmp_path, monkeypatch):
    cube = write_field(tmp_path, [(0.0, 0.0, 1.5, 80.0, None)])
    cube_with_line(monkeypatch, cube)
    out = run(tmp_path, cube, verify=verify.VerifyConfig())
    row = at_line(out["table"])[0]
    assert row["exp_score"] > 100
    assert "exposure_snr" not in out["table"].colnames              # the older test is replaced
    assert out["flipped_table"].colnames == out["table"].colnames
    assert out["verification"]["flux_error"] == verify.FLUX_ERROR_DEFAULT
    # one line alone cannot meet a false fraction of 5 %: the upper limit of no event is not zero
    assert row["verify_outcome"] == verify.UNCERTAIN and out["verification"]["threshold"] is None
    path = tmp_path / "x_seg3d_candidates.fits"
    verify.write_candidates(path, out)
    with fits.open(path) as hdul:
        assert hdul[1].header["SEG3DVER"] and hdul["SEG3DFLIP"].data is not None
        assert "exp_score" in hdul[1].columns.names and "SEG3DSHIFT" in hdul
    side = tmp_path / "x_seg3d_uncertain.fits"
    verify.write_uncertain(side, out["uncertain_table"], out["uncertain_stamps"], {"S3ALPHA": 0.05})
    with fits.open(side) as hdul:
        assert len(hdul[1].data) == len(out["uncertain_table"])
        if len(out["uncertain_table"]):
            assert hdul["STAMPS"].data.shape[0] == len(out["uncertain_table"])


def test_static_exclusions_follow_the_line_spread_function_and_drop_the_low_resolution_overlap():
    lr = seg3d.static_exclusions("LOWRES", [(3600.0, 5950.0), (5825.0, 9505.0)])
    for arm in lr:
        assert (5825.0, 5950.0, "overlap of the arms") in arm
    assert (3600.0, 3700.0, "arm end") in lr[0] and (9405.0, 9505.0, "arm end") in lr[1]
    window = [r for r in lr[1] if r[2] == "sky line" and r[0] < 6300.3 < r[1]][0]
    assert window[1] - window[0] == pytest.approx(2 * 6300.3 / 2500)
    hr = seg3d.static_exclusions("HIGHRES", [(4700.0, 5490.0), (5945.0, 6820.0)])
    assert not any(r[2] == "overlap of the arms" for arm in hr for r in arm)
    window = [r for r in hr[1] if r[2] == "sky line" and r[0] < 6300.3 < r[1]][0]
    assert window[1] - window[0] == pytest.approx(2 * 6300.3 / 20000)
    wave = np.arange(6290.0, 6310.0, 0.5)
    assert not seg3d.wavelength_mask(wave, excluded=lr[1])[wave == 6300.0][0]
    assert seg3d.wavelength_mask(wave).all()


@pytest.mark.parametrize("config", [None, verify.VerifyConfig()])
def test_an_excluded_source_is_not_found_and_a_field_that_is_all_excluded_says_so(tmp_path, monkeypatch, config):
    cube = write_field(tmp_path, [(0.0, 0.0, 1.5, 80.0, None)])
    cube_with_line(monkeypatch, cube)
    nothing = np.zeros((NY, NX), bool)
    out = run(tmp_path, cube, verify=config, exclude=nothing)
    assert len(at_line(out["table"])) and out["searched"].all()
    centre = nothing.copy()
    yy, xx = np.mgrid[:NY, :NX]
    centre[np.hypot(yy - (NY - 1) / 2, xx - (NX - 1) / 2) <= 12] = True
    out = run(tmp_path, cube, verify=config, exclude=centre)
    assert not len(at_line(out["table"])) and np.array_equal(out["searched"], ~centre)
    np.testing.assert_array_equal(fits.getdata(tmp_path / "searched.fits"), (~centre).astype(np.uint8))
    out = run(tmp_path, cube, verify=config, exclude=~nothing)
    assert len(out["table"]) == 0 and out["table"].meta["SRCHAREA"] == 0


def test_run_seg3d_is_unchanged_without_verification(tmp_path, monkeypatch):
    cube = write_field(tmp_path, [(0.0, 0.0, 1.5, 80.0, None)])
    cube_with_line(monkeypatch, cube)
    out = run(tmp_path, cube)
    assert "exp_score" not in out["table"].colnames and "exposure_snr" in out["table"].colnames
    assert out["verification"] is None and out["flipped_table"] is None


def test_a_cube_whose_size_is_no_multiple_of_the_bin(tmp_path, monkeypatch):
    cube = write_field(tmp_path, [(0.0, 0.0, 1.5, 80.0, None)])
    cube_with_line(monkeypatch, cube)
    load = seg3d.load_wavelength_range
    yy, xx = np.mgrid[:NY, :NX]

    def with_a_star(*args, **kwargs):
        found = load(*args, **kwargs)
        found.collapse = 1.0 + 500.0 * np.exp(-0.5 * ((yy - 10) ** 2 + (xx - 10) ** 2) / 4.0)
        return found

    monkeypatch.setattr(seg3d, "load_wavelength_range", with_a_star)
    out = seg3d.run_seg3d([cube], "x", str(tmp_path), spatial_bin=5, pixscale_arcsec=PIX, spatial_fwhm_arcsec=3.0)
    whole = NY // 5 * 5
    assert out["n_bright_masked"] > 0 and out["searched"].shape == (NY, NX)
    assert not out["searched"][whole:].any() and not out["searched"][:, whole:].any()
    assert out["searched"][30, 30] and not out["searched"][10, 10]


def test_the_same_input_gives_the_same_tables(tmp_path, monkeypatch):
    cube = write_field(tmp_path, [(0.0, 0.0, 1.5, 80.0, None)])
    cube_with_line(monkeypatch, cube)
    first, second = (run(tmp_path, cube, verify=verify.VerifyConfig()) for _ in range(2))
    for name in ("table", "flipped_table"):
        assert first[name].colnames == second[name].colnames
        for column in first[name].colnames:
            np.testing.assert_array_equal(first[name][column], second[name][column])


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_the_fibre_model_holds_all_the_light_of_a_small_source_at_the_centre(scale):
    model = verify.SourceModel(scale)
    assert model.fraction(0.2 * scale, 0.0)[0] == pytest.approx(1.0, abs=0.02)
    assert model.fraction(0.45 * scale, 5.0 * scale)[0] < 1e-6


# ------------------------------------------------------------------ fixed wavelengths and absorption
def waves_file(path, rows):
    table = Table(rows=rows, names=("mode", "lo_A", "hi_A", "n_fields", "n_searched"))
    table.write(path, format="ascii.ecsv", overwrite=True)
    return str(path)


def test_a_candidate_at_a_fixed_instrument_wavelength_is_marked(tmp_path):
    cube = write_field(tmp_path, [(0.0, 0.0, 1.5, 80.0, None)])
    table = waves_file(tmp_path / "w.ecsv", [("LOWRES", LINE - 3, LINE + 3, 4, 20)])
    assert score(cube, fixed_waves=table)["fixed"]
    assert not score(cube, fixed_waves="none")["fixed"]
    assert verify.load_fixed_waves(table, "HIGHRES") == []


def test_the_table_of_the_package_is_read():
    for mode in ("LOWRES", "HIGHRES"):
        assert all(3000 < lo < hi < 10000 for lo, hi in verify.load_fixed_waves(mode=mode))


def test_a_negative_line_within_its_continuum_is_absorption(tmp_path):
    cube = write_field(tmp_path, [(0.0, 0.0, 1.5, -30.0, None)],
                       continuum=[(0.0, 0.0, 1.5, 60.0, (1.0, 1.0, 1.0))])
    result = score(cube, sign=-1)
    assert result["score"] > 9 and result["absorption"]
    assert result["cont_sigma"] > verify.CONTINUUM_DETECTED_SIGMA and result["line_to_cont"] <= 1
    assert not score(write_field(tmp_path, [(0.0, 0.0, 1.5, -30.0, None)]), sign=-1)["absorption"]


def table_script():
    path = Path(__file__).resolve().parents[1] / "tools" / "make_seg3d_fixed_waves.py"
    spec = importlib.util.spec_from_file_location("make_seg3d_fixed_waves", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_table_script_finds_the_wavelength_that_piles_up_in_many_fields():
    script = table_script()
    rng = np.random.default_rng(5)
    waves = np.concatenate([rng.uniform(4000, 9000, 60), 6187 + rng.normal(0, 1, 12)])
    fields = np.concatenate([rng.integers(0, 40, 60), np.arange(12)])
    found = script.windows(waves, fields, 40, 5000.0, 2500.0)
    assert len(found) == 1 and found[0][0] < 6187 < found[0][1] and found[0][2] >= 12
    assert script.windows(np.full(12, 6187.0), np.zeros(12, int), 40, 5000.0, 2500.0) == []     # one field
    spread = np.array([7872.0, 7878.0, 7884.0])      # counted together, but no window holds three of them
    assert script.windows(spread, np.arange(3), 40, 5000.0, 2500.0) == []
    assert script.group_fields([(10.0, 0.0), (10.01, 0.0), (11.0, 0.0)]) == ([0, 0, 1], 2)


# ------------------------------------------------------------------ threshold and outcomes
def event(score_, shift=0, wave=5000.0, ts=100.0, ra=RA):
    return dict(shift=shift, score=score_, ts=ts, wave=wave, ra=ra, dec=DEC, width=2.0, weight=1.0)


def test_events_of_one_shift_at_one_place_count_once():
    events = [event(50), event(40, wave=5003), event(30, shift=1), event(20, wave=5100), event(15, ts=10),
              event(12, ra=RA + 0.01)]
    assert [e["score"] for e in verify.count_events(events, 25.0, [], 6.0)] == [50, 30, 20, 12]
    assert [e["score"] for e in verify.count_events(events, 25.0, [(4990.0, 5010.0)], 6.0)] == [20]


def test_the_threshold_is_the_lowest_score_with_a_false_fraction_within_alpha():
    expected = verify.ExpectedFalse([event(20 + n, wave=4000 + 50 * n) for n in range(10)], n_shifts=20)
    assert expected(100.0) == pytest.approx(1.84 / 20, abs=0.01)          # no event: the upper limit, not zero
    assert verify.field_threshold([200.0], expected, 0.05) is None         # one line cannot meet 5 %
    lines = [200.0] * 8
    threshold = verify.field_threshold(lines, expected, 0.05)
    assert expected(threshold) / 8 <= 0.05
    assert expected(np.nextafter(threshold, 0)) / 8 > 0.05
    assert verify.field_threshold([200.0] * 100, expected, 0.05) == verify.UNCERTAIN_MIN_SCORE


def row(score_, wave=5000.0, x=0.0, sign=1, **extra):
    base = dict(sign=sign, wave=wave, width=2.0, snr=8.0, ra=RA + x / 3600, dec=DEC, pos_error=0.3, score=score_,
                ts=score_ + 50 if np.isfinite(score_) else np.nan, fixed=False, absorption=False)
    return dict(base, **extra)


def judged(rows, events=(), high=True, n_trials=1000):
    return verify.judge(rows, list(events), alpha=0.05, n_shifts=20, n_trials=n_trials, windows=[],
                        high_resolution=high, psf=2.8, reach=6.0)


def test_the_three_outcomes():
    rows = [row(200, 5000), row(180, 5100), row(5.0, 5200), row(np.nan, 5300, x=30),
            row(150, 5400, fixed=True)]
    verdicts, summary = judged(rows, [event(20, wave=4500)])
    assert [v["outcome"] for v in verdicts] == ["confirmed", "confirmed", "rejected", "rejected", "uncertain"]
    assert verdicts[0]["source"] == verdicts[1]["source"] >= 0
    assert verdicts[3]["reason"] == verify.NOT_VERIFIABLE
    assert summary["threshold"] is not None and summary["n_confirmed"] == 2 and not summary["warning"]


def test_without_a_control_nothing_is_confirmed():
    """no event because nothing was tried is not the same as no event in many tries"""
    rows = [row(200, 5000), row(180, 5100)]
    assert [v["outcome"] for v in judged(rows)[0]] == ["confirmed", "confirmed"]
    verdicts, summary = judged(rows, n_trials=0)
    assert summary["threshold"] is None and [v["outcome"] for v in verdicts] == ["uncertain"] * 2
    assert verdicts[0]["reason"] == "no control in this field"
    assert [v["outcome"] for v in judged([row(5.0)])[0]] == ["rejected"]          # no event, low score


def test_without_a_threshold_nothing_is_confirmed():
    verdicts, summary = judged([row(30)], [event(40, shift=n, wave=4000 + 20 * n) for n in range(20)])
    assert summary["threshold"] is None and verdicts[0]["outcome"] == "uncertain"


def test_at_low_resolution_a_place_with_one_line_stays_uncertain():
    rows = [row(200, 5000), row(180, 5100), row(190, 5000, x=20), row(170, 5002, x=20)]
    verdicts, _ = judged(rows, high=False)
    assert [v["outcome"] for v in verdicts] == ["confirmed", "confirmed", "uncertain", "uncertain"]
    assert verdicts[2]["reason"] == "single line at low resolution"
    assert [v["outcome"] for v in judged(rows, high=True)[0]] == ["confirmed"] * 4


def test_several_lines_at_an_untested_place_are_uncertain():
    verdicts, _ = judged([row(np.nan, 5000), row(np.nan, 5100), row(np.nan, 5200, x=30)])
    assert [v["outcome"] for v in verdicts] == ["uncertain", "uncertain", "rejected"]


def test_more_flipped_than_expected_raises_the_warning_and_absorption_does_not_count():
    lines = [row(200, 5000), row(180, 5100)]
    absorbed = row(200, 5300, sign=-1, absorption=True)
    assert not judged(lines + [absorbed])[1]["warning"]
    verdicts, summary = judged(lines + [row(200, 5300, sign=-1)])
    assert summary["warning"] and summary["n_flipped"] == 1 and verdicts[0]["warning"]
    assert verdicts[2]["outcome"] == ""


def test_shifted_exposures_cannot_match_a_line(tmp_path):
    cube = write_field(tmp_path, [(0.0, 0.0, 1.5, 80.0, None)])
    arm = verify.read_arm(cube)
    lines = [verify.filtered(e, WIDTH) for e in arm]
    config = verify.VerifyConfig()
    first, kept, trials = verify.shifted_events(MODEL, arm, lines, WIDTH, [], 0.15, config, np.random.default_rng(1))
    again = verify.shifted_events(MODEL, arm, lines, WIDTH, [], 0.15, config, np.random.default_rng(1))[0]
    assert first == again and 0.9 < kept < 1.0 and trials > 0
    # a field covered by one continuum source has no seeds, so no control
    assert verify.shifted_events(MODEL, arm, lines, WIDTH, [(RA, DEC, 30.0)], 0.15, config,
                                 np.random.default_rng(1))[2] == 0
    assert all(abs(e["wave"] - LINE) >= 2 for e in first)
    assert max((e["score"] for e in first), default=0) < 100          # the line itself scores several hundred


def test_with_local_zones_no_shifted_read_is_near_a_real_detection(tmp_path):
    """Two lines of one object 40 A apart, and the object excluded from the seeds: read shifted, one line would
    meet the other in the other exposures. With local zones the control does not look there."""
    cube = write_field(tmp_path, [(0.0, 0.0, 1.5, 80.0, None)])
    arm = verify.read_arm(cube)
    lines = [verify.filtered(e, WIDTH) for e in arm]
    real = [(RA, DEC, LINE), (RA, DEC, LINE + 40.0)]
    events = verify.shifted_events(MODEL, arm, lines, WIDTH, [], 0.15, verify.VerifyConfig(local_zones=True),
                                   np.random.default_rng(1), real)[0]
    zone = max(verify.LIT_HALF_WIDTHS * WIDTH, verify.LIT_MIN_CHANNELS * STEP)
    for e in events:
        near = np.hypot((e["ra"] - RA) * np.cos(np.radians(DEC)), e["dec"] - DEC) * 3600
        if near < MODEL.reach:
            assert all(abs(e["wave"] - w) >= zone for _, _, w in real)
    # far from every real detection the control still runs
    assert verify.shifted_events(MODEL, arm, lines, WIDTH, [], 0.15, verify.VerifyConfig(local_zones=True),
                                 np.random.default_rng(1), real)[2] > 0


def test_a_pooled_control_gives_a_threshold_to_a_field_with_no_real_line(tmp_path):
    pool = dict(events=[dict(score=20.0 + n, weight=1.0) for n in range(10)], trials=200000)
    events = [event(12.0, wave=4200)]
    alone = verify.judge([row(3.0)], events, alpha=0.05, n_shifts=20, n_trials=1000, windows=[],
                         high_resolution=True, psf=2.8, reach=6.0)[1]
    pooled = verify.judge([row(3.0)], events, alpha=0.05, n_shifts=20, n_trials=1000, windows=[],
                          high_resolution=True, psf=2.8, reach=6.0, pool=pool)[1]
    assert alone["threshold"] is None
    assert pooled["threshold"] is not None and pooled["expected_false"] <= 0.05
    verdicts = verify.judge([row(200.0)], events, alpha=0.05, n_shifts=20, n_trials=1000, windows=[],
                            high_resolution=True, psf=2.8, reach=6.0, pool=pool)[0]
    assert verdicts[0]["outcome"] == "confirmed"


def test_the_pool_file_keeps_the_events_and_the_number_of_fits(tmp_path):
    names = []
    for k in range(2):
        main = fits.BinTableHDU(Table({"x": [1]}))
        main.header["S3MODE"], main.header["S3NTRIAL"] = "LOWRES", 500 * (k + 1)
        shifted = fits.BinTableHDU(Table({"score": [10.0 + k], "weight": [1.5]}), name="SEG3DSHIFT")
        names.append(str(tmp_path / f"f{k}.fits"))
        fits.HDUList([fits.PrimaryHDU(), main, shifted]).writeto(names[-1])
    path = str(tmp_path / "pool.fits")
    assert verify.write_pool(path, names) == 2
    pool = verify.load_pool(path, "LOWRES")
    assert pool["trials"] == 1500 and sorted(e["score"] for e in pool["events"]) == [10.0, 11.0]
    assert verify.load_pool(None, "LOWRES") is None
    with pytest.raises(ValueError):
        verify.load_pool(path, "HIGHRES")


# ------------------------------------------------------------------ the strict accepted list through run_seg3d

def add_second_line(tmp_path, cube_file, data, centre, flux, sigma):
    """the line of the field again at another wavelength, in the single files and in the cube array"""
    for k, dither in enumerate(DITHERS):
        at = hex_fibres(dither)
        with fits.open(tmp_path / f"single_{k}.fit", mode="update") as hdul:
            share = MODEL.fraction(sigma, np.hypot(at[:, 0], at[:, 1]))
            hdul["BLUE_DATA"].data += (flux * share[:, None] * line_profile(WAVE, centre=centre)).astype(np.float32)
    yy, xx = np.mgrid[:NY, :NX]
    spatial = np.exp(-0.5 * ((yy - (NY - 1) / 2) ** 2 + (xx - (NX - 1) / 2) ** 2) / 3.0 ** 2)
    data += 3.0 * np.exp(-0.5 * ((WAVE - centre) / 1.2) ** 2)[:, None, None] * spatial


@pytest.mark.parametrize("second", [True, False])
def test_the_strict_list_needs_two_lines(tmp_path, monkeypatch, second):
    cube = write_field(tmp_path, [(0.0, 0.0, 0.8, 80.0, None)])
    cube_with_line(monkeypatch, cube)
    if second:
        data = seg3d.load_wavelength_range([cube], 0, 0).data
        add_second_line(tmp_path, cube, data, 5420.0, 80.0, 0.8)
    out = run(tmp_path, cube, verify=verify.VerifyConfig(), strict_outside=np.zeros((NY, NX), bool))
    sources = out["accepted"]["sources"]
    if second:
        assert len(sources) == 1, [(r["sign"], r["wave"], r["failed"]) for r in out["accepted"]["records"]]
        assert sorted(round(r["wave"]) for r in sources[0]["lines"]) == [5300, 5420]
        assert len(out["accepted"]["table"]) == 2 and len(at_line(out["table"])) == 1
    else:
        assert sources == [] and len(at_line(out["table"])) == 0 and len(out["uncertain_table"]) == 0
    path = tmp_path / "x_seg3d_candidates.fits"
    verify.write_candidates(path, out)
    with fits.open(path) as hdul:
        assert hdul[1].header["S3STRICT"]


def test_the_strict_list_needs_the_verification(tmp_path, monkeypatch):
    cube = write_field(tmp_path)
    cube_with_line(monkeypatch, cube)
    with pytest.raises(ValueError, match="verif"):
        run(tmp_path, cube, strict_outside=np.zeros((NY, NX), bool))
