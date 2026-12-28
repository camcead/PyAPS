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
    """noise cube with one line at the field centre, in place of the L1 loader"""
    def load(infiles, lmin, lmax, **kwargs):
        rng = np.random.default_rng(3)
        data = rng.normal(0, 1, (len(WAVE), NY, NX))
        yy, xx = np.mgrid[:NY, :NX]
        spatial = np.exp(-0.5 * ((yy - (NY - 1) / 2) ** 2 + (xx - (NX - 1) / 2) ** 2) / 3.0 ** 2)
        data += 3.0 * np.exp(-0.5 * ((WAVE - LINE) / 1.2) ** 2)[:, None, None] * spatial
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
    assert row["exp_score"] > 100 and row["verify_reason"] == verify.SCORED
    assert "exposure_snr" not in out["table"].colnames              # the older test is replaced
    assert out["flipped_table"].colnames == out["table"].colnames
    assert out["verification"]["flux_error"] == verify.FLUX_ERROR_DEFAULT
    path = tmp_path / "x_seg3d_candidates.fits"
    verify.write_candidates(path, out)
    with fits.open(path) as hdul:
        assert hdul[1].header["SEG3DVER"] and hdul["SEG3DFLIP"].data is not None
        assert "exp_score" in hdul[1].columns.names


def test_run_seg3d_is_unchanged_without_verification(tmp_path, monkeypatch):
    cube = write_field(tmp_path, [(0.0, 0.0, 1.5, 80.0, None)])
    cube_with_line(monkeypatch, cube)
    out = run(tmp_path, cube)
    assert "exp_score" not in out["table"].colnames and "exposure_snr" in out["table"].colnames
    assert out["verification"] is None and out["flipped_table"] is None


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
