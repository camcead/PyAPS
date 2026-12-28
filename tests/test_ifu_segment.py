"""Patch areas from the segments of a gap-aware detection (aps_ifu_segment)."""
import numpy as np
import pytest
from astropy.io import fits

from PyAPS import aps_ifu_segment as seg


def single_file(path, east_arcsec=0.0, north_arcsec=0.0, n=20):
    """a single exposure with a FIBTABLE: TARG = FIBRE + the offset"""
    ra = 150.0 + np.arange(n) * 2.0 / 3600.0
    dec = np.full(n, 30.0)
    use = np.array(["T"] * (n - 4) + ["S"] * 4)
    columns = [fits.Column(name="Nspec", format="J", array=np.arange(n) + 1),
               fits.Column(name="FIBRERA", format="D", array=ra), fits.Column(name="FIBREDEC", format="D", array=dec),
               fits.Column(name="TARGRA", format="D", array=ra + east_arcsec / 3600.0 / np.cos(np.radians(30.0))),
               fits.Column(name="TARGDEC", format="D", array=dec + north_arcsec / 3600.0),
               fits.Column(name="TARGUSE", format="1A", array=use)]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(columns, name="FIBTABLE")]).writeto(path)
    return str(path), ra, dec, fits.getdata(path, "FIBTABLE")


def test_fibres_are_placed_on_the_cube_by_their_fibre_position(tmp_path):
    path, ra, dec, table = single_file(tmp_path / "single_1.fit", east_arcsec=3.0, north_arcsec=2.0)
    order = np.array([5, 0, 19, 7])
    r = np.append(table["TARGRA"][order], [10.0, np.nan])
    d = np.append(table["TARGDEC"][order], [30.0, np.nan])
    out_ra, out_dec, nspec = seg.place_on_cube([path], r, d)
    assert np.allclose(out_ra[:4], ra[order], rtol=0, atol=1e-10) and np.allclose(out_dec[:4], dec[order])
    assert list(nspec) == [6, 1, 20, 8, -1, -1] and np.isnan(out_ra[4:]).all()


def test_an_observation_with_two_different_position_columns_is_flagged(tmp_path, capsys):
    good = single_file(tmp_path / "single_1.fit", east_arcsec=0.5)[0]
    bad = single_file(tmp_path / "single_2.fit", east_arcsec=3.0, north_arcsec=3.0)[0]
    assert seg.position_offset([bad]) == (pytest.approx(3.0, abs=1e-3), pytest.approx(3.0, abs=1e-3))
    worst, flagged = seg.offset_flag([[good]])
    assert worst == pytest.approx(0.5, abs=1e-3) and not flagged and "WARNING" not in capsys.readouterr().out
    worst, flagged = seg.offset_flag([[good], [bad]])
    assert worst == pytest.approx(3.0 * np.sqrt(2), abs=1e-2) and flagged and "report it to CPS" in capsys.readouterr().out


def bundles_on_the_slit(pattern, noise=0.002, seed=0, lit=None):
    """8 sky bundles of 7 fibres at scattered slit places, with a residual that follows the slit"""
    rng = np.random.default_rng(seed)
    place = rng.permutation(np.arange(1, 601))[:56].astype(float)
    bundle = np.repeat(np.arange(8), 7)
    value = pattern(place) + rng.normal(0.0, noise, place.size)
    if lit is not None:
        value[bundle == lit] += 0.2
    return place, value, bundle


def wave(place):
    return 0.03 * np.sin(np.asarray(place) / 90.0) - 0.01


def test_a_residual_that_follows_the_slit_is_corrected():
    fit = seg.SlitFit(*bundles_on_the_slit(wave))
    at = np.arange(20.0, 580.0)
    assert fit.apply and not fit.lit and fit.gain > 3 * fit.gain_error
    assert np.sqrt(np.mean((fit.predict(at) - wave(at)) ** 2)) < 0.006
    assert fit.sigma < 0.008


def test_the_gate_refuses_noise_and_bundles_with_light_are_left_out():
    refused = [not seg.SlitFit(*bundles_on_the_slit(lambda p: 0.0 * p, seed=s)).apply for s in range(20)]
    assert sum(refused) >= 17
    fit = seg.SlitFit(*bundles_on_the_slit(wave, lit=3))
    assert fit.lit == [3] and fit.apply
    at = np.arange(20.0, 580.0)
    assert np.sqrt(np.mean((fit.predict(at) - wave(at)) ** 2)) < 0.007
    assert not seg.SlitFit([1.0, 2.0], [0.1, 0.1], [0, 1]).apply


def test_sky_fibres_are_grouped_into_their_bundles():
    ra = 10.0 + np.array([0, 3, 6, 100, 103, 200]) / 3600.0
    assert list(seg.sky_bundles(ra, np.zeros(6))) == [0, 0, 0, 1, 1, 2]


def test_the_residual_is_a_share_of_the_subtracted_sky():
    sky = np.linspace(50.0, 60.0, 100)
    share = np.array([0.02, -0.03, 0.0])
    data = share[:, None] * sky
    out = seg.sky_residual(data, data + sky, np.ones_like(data))
    assert np.allclose(out, share, atol=2e-3)


def test_the_correction_takes_the_share_of_the_sky_off_the_blue_arm(tmp_path, monkeypatch):
    from PyAPS import aps_ifu_collapse, aps_ifu_noise

    path, ra, dec, table = single_file(tmp_path / "single_1.fit")
    fits.setval(path, "CAMERA", value="WEAVEBLUE")
    n = ra.size
    blue = (np.linspace(4000.0, 5000.0, 50), np.ones((n, 50), np.float32), np.ones((n, 50), np.float32))
    red = (np.linspace(6000.0, 7000.0, 50), np.ones((n, 50), np.float32), np.ones((n, 50), np.float32))
    sky = np.full((n, 50), 100.0, np.float32)
    targets = (table["TARGRA"].copy(), table["TARGDEC"].copy(), table["TARGUSE"].copy())

    def load_arms(files, fibres=False, skysub=True, **flags):
        arms = [blue if skysub else (blue[0], blue[1] + sky, blue[2]), red]
        return arms, np.arange(n), targets

    class Fit:
        apply, width, gain, gain_error, lit, sigma = True, 30.0, 0.01, 0.001, [], 0.002

        def predict(self, place):
            return np.full(np.shape(place), 0.02)

    monkeypatch.setattr(aps_ifu_collapse, "load_arms", load_arms)
    monkeypatch.setattr(seg, "slit_fit", lambda p: Fit())
    r, d, delta, info = seg.exposure_correction([path])
    assert delta.size == n - 4 and np.allclose(r, ra[: n - 4])
    assert np.allclose(delta, -1.0, atol=1e-5)          # 2% of 100 off the blue arm, half of the white value
    assert info["sigma"] == pytest.approx(0.002 * 50.0, rel=1e-4) and not info["pooled"]
    monkeypatch.setattr(aps_ifu_noise, "exposure_groups", lambda files: [[path], ["missing.fit"]])
    monkeypatch.setattr(aps_ifu_noise, "grid_fibres", lambda r, d, v, header, shape: np.where(
        np.arange(shape[0] * shape[1]).reshape(shape) < 4, v.mean(), np.nan))
    correction, sigma, infos = seg.slit_correction(["stackcube_1.fit"], None, (4, 5))
    assert np.allclose(correction.ravel()[:4], -1.0, atol=1e-5) and np.all(correction.ravel()[4:] == 0)
    assert len(infos) == 1 and sigma == pytest.approx(0.1, rel=1e-4)


def lattice(shape):
    """fibre footprints with gaps, as an undithered cube"""
    yy, xx = np.indices(shape)
    return ((xx % 8) < 5) & ((yy % 8) < 5)


def test_the_noise_map_follows_the_noise_and_counts_the_gaps():
    rng = np.random.default_rng(1)
    shape = (120, 120)
    foot = lattice(shape)
    sigma = np.where(np.indices(shape)[1] < 60, 1.0, 3.0)        # a bright half
    images = [np.where(foot, rng.normal(0.0, 1.0, shape) * sigma, np.nan) for _ in range(3)]
    outline = seg.field_outline(foot)
    kernel = seg.psf_kernel(5.2)
    noise = seg.NoiseMap(outline, 16, images=images).of_filtered(kernel)
    truth = np.nanstd([seg.filtered(np.where(foot, rng.normal(0.0, 1.0, shape), np.nan), kernel)[8:-8, 8:-8]
                       for _ in range(20)])
    assert np.nanmedian(noise[20:100, 10:40]) == pytest.approx(truth, rel=0.15)
    assert np.nanmedian(noise[20:100, 80:110]) == pytest.approx(3 * truth, rel=0.15)
    one = seg.NoiseMap(outline, 16, variance=np.where(foot, sigma ** 2, np.nan)).of_filtered(kernel)
    assert np.nanmedian(one[20:100, 10:40]) == pytest.approx(truth, rel=0.25)
    assert np.isnan(noise[~outline]).all()
    with pytest.raises(ValueError):
        seg.NoiseMap(outline, 16)


def test_a_source_on_gaps_keeps_its_place_in_the_filtered_image():
    shape = (80, 80)
    foot = lattice(shape)
    yy, xx = np.indices(shape)
    source = np.where(foot, np.exp(-0.5 * ((xx - 39.0) ** 2 + (yy - 46.0) ** 2) / 2.2 ** 2), np.nan)
    smooth = seg.filtered(source, seg.psf_kernel(5.2))
    peak = np.unravel_index(np.nanargmax(smooth), shape)
    assert abs(peak[1] - 39) <= 1 and abs(peak[0] - 46) <= 1
    assert np.isfinite(smooth[seg.field_outline(foot)]).all()


def test_the_threshold_keeps_the_false_detections_and_finds_a_source_on_gaps():
    rng = np.random.default_rng(3)
    shape = (160, 160)
    foot = lattice(shape)
    outline = seg.field_outline(foot)
    kernel = seg.psf_kernel(5.2)
    element = np.pi * 2.6 ** 2
    yy, xx = np.indices(shape)
    source = 8.0 * np.exp(-0.5 * ((xx - 60.0) ** 2 + (yy - 90.0) ** 2) / 2.2 ** 2)
    images = [np.where(foot, rng.normal(0.0, 1.0, shape), np.nan) for _ in range(3)]
    white = np.where(foot, source + rng.normal(0.0, 1.0, shape), np.nan)
    noise = seg.NoiseMap(outline, 10.4, images=images)
    real = seg.snr_map(white, noise, kernel)
    nulls = [seg.snr_map(i, noise, kernel) for i in images]
    find = lambda snr, k: seg.extract(snr, k, outline, 5)
    k = seg.calibrated_threshold(nulls, real, outline, element, find)
    assert seg.gauss_threshold(outline, element) <= k < 8.0
    objects, segmap = find(real, k)
    assert len(objects) == 1
    assert segmap[90, 60] == 1 and abs(objects["x"][0] - 60) < 1.5 and abs(objects["y"][0] - 90) < 1.5
    assert sum(len(find(sign * n, k)[0]) for n in nulls for sign in (1, -1)) <= 3
    assert not segmap[~outline].any()
    assert seg.calibrated_threshold([], real, outline, element, find) == seg.gauss_threshold(outline, element)


def scene(rng, shape, sources):
    """white image on fibre footprints with unit noise, and three difference images"""
    foot = lattice(shape)
    yy, xx = np.indices(shape)
    light = sum(peak * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / width ** 2) for x, y, width, peak in sources)
    white = np.where(foot, light + rng.normal(0.0, 1.0, shape), np.nan)
    images = [np.where(foot, rng.normal(0.0, 1.0, shape), np.nan) for _ in range(3)]
    return white, images, seg.field_outline(foot)


def test_the_large_pass_takes_the_galaxy_and_not_the_star():
    rng = np.random.default_rng(5)
    white, images, outline = scene(rng, (200, 200), [(70, 100, 20.0, 2.0), (160, 40, 2.2, 20.0)])
    noise = seg.NoiseMap(outline, 10.4, images=images)
    found = seg.large_pass(white, noise, 10.4)
    assert len(found["objects"]) == 1 and found["segmap"][100, 70] == 1 and found["segmap"][40, 160] == 0
    assert 2.0 < found["threshold"] < 4.5
    # a sky error as large as the galaxy removes it
    assert len(seg.large_pass(white, noise, 10.4, sigma_sky=1.5)["objects"]) == 0
    one = seg.large_pass(white, seg.NoiseMap(outline, 10.4, variance=np.where(np.isfinite(white), 1.0, np.nan)), 10.4)
    assert len(one["objects"]) == 1 and one["segmap"][100, 70] == 1
    flat = seg.median_filtered(np.where(lattice((60, 60)), 3.0, np.nan), 8.0)
    assert np.allclose(flat[np.isfinite(flat)], 3.0)


def test_the_compact_pass_splits_what_sits_on_a_galaxy_and_keeps_its_centre():
    rng = np.random.default_rng(7)
    sources = [(70, 100, 20.0, 3.0), (70, 100, 2.2, 25.0), (100, 100, 2.2, 25.0), (160, 40, 2.2, 20.0)]
    white, images, outline = scene(rng, (200, 200), sources)
    noise = seg.NoiseMap(outline, 10.4, images=images)
    large = seg.large_pass(white, noise, 10.4)
    compact = seg.compact_pass(white, noise, 5.2, large)
    objects, segmap = seg.combine_passes(large, compact, 5.2)
    real = [k for k, o in enumerate(objects) if compact["snr"][int(o["y"]), int(o["x"])] > 6]
    assert [objects[k]["rule"] for k in real] == ["large", "compact", "compact"]
    assert len(objects) <= 4                     # at most the false detections the rate allows
    assert segmap[100, 70] == 1 and segmap[115, 70] == 1
    on, star = segmap[100, 100], segmap[40, 160]
    assert {on, star} == {real[1] + 1, real[2] + 1}
    assert abs(objects[on - 1]["x"] - 100) < 2 and abs(objects[star - 1]["y"] - 40) < 2
    assert not segmap[~outline].any()
