"""Layered seg2d: large objects first, their light removed, compact ones on the rest, threshold from noise."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from PyAPS import aps_ifu_layered as L
from PyAPS import aps_ifu_size as SZ

PIX = 0.5
PSF = 2.6
NOISE = 0.5


def _noise(shape, seed=1, rms=NOISE):
    """Noise correlated on the fibre scale, with standard deviation `rms`."""
    n = ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=shape), 1.0 / PIX * 0.8)
    return n * rms / n.std()


def _exp_disc(shape, x0, y0, peak, scale_arcsec, q=1.0, theta=0.0):
    r = SZ._elliptical_radius(shape, x0, y0, q, theta, PIX)
    return peak * np.exp(-r / scale_arcsec)


def _star(shape, x0, y0, peak):
    y, x = np.indices(shape)
    r2 = (x - x0) ** 2 + (y - y0) ** 2
    return peak * np.exp(-4 * np.log(2) * r2 * PIX ** 2 / PSF ** 2)


MINAREA = L.beam_area(PSF, PIX)


@pytest.fixture(scope="module")
def thresh():
    """The threshold a field gets: calibrated on noise-only images (0.5 false detections per 100" x 100")."""
    return L.calibrate_threshold([_noise((200, 200), seed) for seed in (3, 4, 5)], MINAREA, false_rate=0.5,
                                 rms=NOISE)["thresh"]


def _near(objects, x, y, tol=2.0):
    return [o for o in objects if np.hypot(o["x"] - x, o["y"] - y) * PIX <= tol]


def test_large_galaxy_is_one_object_sized_on_the_isophote(thresh):
    shape = (200, 200)
    image = _exp_disc(shape, 100, 100, 100.0, 6.0, q=0.6, theta=0.5) + _noise(shape)
    out = L.detect(image, image, PIX, PSF, thresh, rms=NOISE)
    large = [o for o in out["objects"] if o["kind"] == "large"]
    assert len(large) == 1 and not large[0]["lower_limit"]
    expected = 6.0 * np.log(100.0 / SZ.isophote_level())
    assert large[0]["a"] == pytest.approx(expected, rel=0.12)
    assert large[0]["b"] / large[0]["a"] == pytest.approx(0.6, abs=0.1)
    # a smooth disc must not be split into extra sources
    assert [o for o in out["objects"] if o["kind"] == "compact"] == []


def test_compact_objects_on_and_off_the_galaxy_are_found_and_linked(thresh):
    shape = (200, 200)
    image = _exp_disc(shape, 100, 100, 100.0, 6.0) + _star(shape, 130, 100, 30.0) + _star(shape, 30, 40, 8.0)
    out = L.detect(image + _noise(shape), image + _noise(shape, 2), PIX, PSF, thresh, rms=NOISE)
    on_disc = _near(out["objects"], 130, 100)
    away = _near(out["objects"], 30, 40)
    assert len(on_disc) == 1 and on_disc[0]["parent"] == 0
    assert len(away) == 1 and away[0]["parent"] == -1
    assert len(out["objects"]) == 3
    assert out["segmap"][100, 130] == out["objects"].index(on_disc[0]) + 1


def test_close_pair_is_two_objects(thresh):
    shape = (80, 80)
    image = _star(shape, 34, 40, 20.0) + _star(shape, 46, 40, 14.0) + _noise(shape)   # 6 arcsec apart
    out = L.detect(image, image, PIX, PSF, thresh, rms=NOISE)
    assert len(_near(out["objects"], 34, 40)) == 1 and len(_near(out["objects"], 46, 40)) == 1
    assert len(out["objects"]) == 2


def test_galaxy_larger_than_the_field_is_a_lower_limit(thresh):
    shape = (80, 80)
    image = _exp_disc(shape, 40, 40, 100.0, 15.0) + _noise(shape)
    out = L.detect(image, image, PIX, PSF, thresh, rms=NOISE)
    large = [o for o in out["objects"] if o["kind"] == "large"]
    assert len(large) == 1 and large[0]["lower_limit"]


def test_a_confirmed_star_is_not_taken_for_a_galaxy(thresh):
    shape = (120, 120)
    image = _star(shape, 60, 60, 3000.0) + _noise(shape)
    assert [o["kind"] for o in L.detect(image, image, PIX, PSF, thresh, rms=NOISE, stars_xy=[(60, 60)])["objects"]] == ["compact"]


def test_pixels_without_data_are_not_searched(thresh):
    shape = (100, 100)
    image = _noise(shape)
    image[:, :30] = np.nan
    image += _star(shape, 70, 50, 10.0)
    out = L.detect(image, image, PIX, PSF, thresh, rms=NOISE)
    assert len(out["objects"]) == 1 and out["segmap"][:, :30].max() == 0


def test_threshold_gives_the_stated_false_rate():
    noise = [_noise((200, 200), seed) for seed in (3, 4, 5)]
    result = L.calibrate_threshold(noise, MINAREA, false_rate=0.5)
    assert result["rms"] == pytest.approx(NOISE, rel=0.15)
    counts = dict(result["counts"])
    assert result["thresh"] is not None and counts[result["thresh"]] <= 0.5
    assert counts[1.0] > 0.5
    # on fresh noise the rate holds to within counting errors
    fresh = L.false_counts([_noise((200, 200), seed) for seed in range(10, 16)], MINAREA, result["rms"],
                           thresholds=(result["thresh"],))
    assert fresh[0] <= 2.0
    assert L.calibrate_threshold([], MINAREA, 0.5)["thresh"] is None
    # an image that still holds sources is counted on the inverted side only
    with_star = noise[0] + _star((200, 200), 100, 100, 20.0)
    one_side = L.false_counts([with_star], MINAREA, NOISE, thresholds=(5.0,), signs=(-1.0,))
    assert one_side[0] == 0 and L.false_counts([with_star], MINAREA, NOISE, thresholds=(5.0,))[0] >= 0.5


def _write_field(tmp_path, image):
    from astropy.io import fits
    hdr = fits.Header()
    for key, value in (("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", 150.0), ("CRVAL2", 30.0),
                       ("CRPIX1", 100.5), ("CRPIX2", 100.5), ("CDELT1", -PIX / 3600), ("CDELT2", PIX / 3600),
                       ("CUNIT1", "deg"), ("CUNIT2", "deg")):
        hdr[key] = value
    fits.writeto(tmp_path / "white.fits", image.astype(np.float32), hdr)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(image.astype(np.float32), hdr, name="SIZEBAND")]).writeto(
        tmp_path / "maps.fits")
    return tmp_path / "white.fits", tmp_path / "maps.fits"


def test_field_run_gives_the_patch_table_form_and_the_sidecar(tmp_path):
    from astropy.table import Table
    shape = (200, 200)
    image = _exp_disc(shape, 100, 100, 100.0, 6.0) + _star(shape, 130, 100, 30.0) + _star(shape, 30, 40, 8.0) \
        + _noise(shape)
    white, maps = _write_field(tmp_path, image)
    result = L.run_field([], white, maps, false_rate=0.5)
    assert result["calibration"]["noise_source"] == "inverted image"   # no single exposures given
    assert 2.0 <= result["thresh"] <= 6.0
    objects, segmap, layers = L.as_seg2d_objects(result, radii_factor=8.0)
    assert len(objects) == 3 and [row["id"] for row in layers] == [1, 2, 3]
    assert np.all(np.diff(objects["flux"]) <= 0)
    big = [row for row in layers if row["kind"] == "large"]
    assert len(big) == 1
    # the stage multiplies a by radii_factor to get the full axis: it must be the isophotal diameter
    assert objects["a"][big[0]["id"] - 1] * 8.0 * PIX == pytest.approx(2 * big[0]["radius_arcsec"])
    linked = [row for row in layers if row["parent_id"] == big[0]["id"]]
    assert len(linked) == 1 and segmap[100, 130] == linked[0]["id"]
    L.write_layers(tmp_path / "layers.fits", layers, result)
    table = Table.read(tmp_path / "layers.fits")
    assert list(table["id"]) == [1, 2, 3] and table.meta["THRFROM"] == "inverted image"
    assert result["thresh"] >= L.FALLBACK_THRESH           # a single exposure does not go below it
    star = [i for i, row in enumerate(layers) if row["id"] == linked[0]["id"]][0]
    assert table["ra"][star] == pytest.approx(150.0 - 30 * PIX / 3600 / np.cos(np.radians(30.0)), abs=2 * PIX / 3600)
    L.write_noise(tmp_path / "noise.fits", result)
    assert (tmp_path / "noise.fits").exists()
    fixed = L.run_field([], white, maps, thresh=4.0)
    assert fixed["thresh"] == 4.0 and fixed["calibration"] is None


def test_gaps_between_fibres_do_not_break_a_galaxy():
    shape = (200, 200)
    image = _exp_disc(shape, 100, 100, 100.0, 6.0) + _noise(shape)
    yy, xx = np.indices(shape)
    lattice = ((xx % 6) < 4) & ((yy % 6) < 4)                 # an undithered cube: 44 % of pixels have data
    large = L.find_large(np.where(lattice, image, np.nan), PIX)
    assert len(large) == 1 and np.hypot(large[0]["x"] - 100, large[0]["y"] - 100) * PIX < 3.0
    assert large[0]["radius"] == pytest.approx(6.0 * np.log(100.0 / SZ.isophote_level()), rel=0.15)


def test_a_galaxy_filling_the_field_gets_the_blank_field_threshold(tmp_path, monkeypatch):
    from PyAPS import aps_ifu_noise
    shape = (120, 120)
    image = _exp_disc(shape, 60, 60, 100.0, 20.0) + _noise(shape)          # isophote beyond the field
    white, maps = _write_field(tmp_path, image)
    monkeypatch.setattr(aps_ifu_noise, "field_noise_images",
                        lambda *a, **k: [_noise(shape, seed) for seed in (7, 8, 9)])
    result = L.run_field(["cube"], white, maps)
    assert result["large"] and result["large"][0]["lower_limit"]
    assert result["calibration"]["noise_source"] == "blank-field threshold"
    assert result["thresh"] == L.FALLBACK_THRESH and result["rms"] == pytest.approx(NOISE, rel=0.5)


def test_noise_images_are_used_where_part_of_the_field_is_free(tmp_path, monkeypatch):
    from PyAPS import aps_ifu_noise
    shape = (200, 200)
    image = _exp_disc(shape, 100, 100, 100.0, 6.0) + _noise(shape)
    white, maps = _write_field(tmp_path, image)
    monkeypatch.setattr(aps_ifu_noise, "field_noise_images",
                        lambda *a, **k: [_noise(shape, seed) for seed in (7, 8, 9)])
    result = L.run_field(["cube"], white, maps)
    assert result["calibration"]["noise_source"] == "exposure differences"
    assert 2.0 <= result["thresh"] <= 5.0


def test_without_a_usable_threshold_the_blank_field_one_is_taken(tmp_path, monkeypatch):
    from PyAPS import aps_ifu_noise
    shape = (200, 200)
    white, maps = _write_field(tmp_path, _noise(shape))
    spikes = [_noise(shape, seed) for seed in (7, 8, 9)]
    for image in spikes:                       # defects no threshold of the grid can exclude
        for y in range(20, 200, 40):
            for x in range(20, 200, 40):
                image[y - 4:y + 4, x - 4:x + 4] += 100.0 * NOISE
    monkeypatch.setattr(aps_ifu_noise, "field_noise_images", lambda *a, **k: spikes)
    result = L.run_field(["cube"], white, maps)
    assert result["calibration"]["noise_source"] == "blank-field threshold"
    assert result["thresh"] == L.FALLBACK_THRESH


def test_a_lopsided_galaxy_does_not_hide_a_faint_source_beside_it():
    """The rings of a lopsided galaxy are uneven; that unevenness must not count as noise of a source on them."""
    shape = (200, 200)
    image = _exp_disc(shape, 100, 100, 200.0, 7.0) + _exp_disc(shape, 122, 100, 60.0, 4.0) + _noise(shape) \
        + _star(shape, 100 - 36, 100, 12.0 * NOISE)
    result = L.detect(image, image, PIX, 2.6, 4.0, rms=NOISE)
    assert result["large"]
    near = [o for o in result["objects"] if np.hypot(o["x"] - 64, o["y"] - 100) * PIX < 2.5]
    assert len(near) == 1 and near[0]["kind"] == "compact"


def test_fixed_threshold_on_a_field_filled_by_a_galaxy_still_finds_the_star():
    shape = (100, 100)
    image = _exp_disc(shape, 50, 50, 200.0, 25.0) + _star(shape, 80, 30, 40.0) + _noise(shape)
    out = L.detect(image, image, PIX, PSF, 5.0)
    assert np.isfinite(out["rms"]) and out["rms"] == pytest.approx(NOISE, rel=0.6)
    assert len(_near(out["objects"], 80, 30)) == 1


def test_star_on_a_nucleus_keeps_the_galaxy_and_a_bright_halo_is_no_galaxy():
    shape = (200, 200)
    galaxy = _exp_disc(shape, 100, 100, 100.0, 6.0) + _star(shape, 100, 100, 100.0) + _noise(shape)
    assert len(L.find_large(galaxy, PIX, stars_xy=[(100.0, 100.0)])) == 1
    r = SZ._elliptical_radius(shape, 100, 100, 1.0, 0.0, PIX)
    bright = 3000.0 * (1.0 + (r / 2.3) ** 2) ** -2.5 + _noise(shape)     # a saturating star with its wings
    assert len(L.find_large(bright, PIX)) == 1
    assert L.find_large(bright, PIX, stars_xy=[(100.0, 100.0)]) == []


@pytest.mark.parametrize("image", [np.full((200, 200), np.nan), np.full((200, 200), 3.0), np.zeros((200, 200))],
                         ids=["no data", "one value", "zeros"])
def test_an_image_with_nothing_to_measure_gives_no_objects(tmp_path, image, capsys):
    white, maps = _write_field(tmp_path, image)
    result = L.run_field([], white, maps)
    assert result["objects"] == [] and result["calibration"]["noise_source"] == "no usable image"
    assert "no objects" in capsys.readouterr().out          # never silently
    objects, segmap, layers = L.as_seg2d_objects(result, radii_factor=8.0)
    assert len(objects) == 0 and layers == [] and not segmap.any()
    L.write_layers(tmp_path / "layers.fits", layers, result)
    L.write_noise(tmp_path / "noise.fits", result)


def test_a_crowded_field_is_reported(tmp_path, capsys):
    shape = (200, 200)
    rng = np.random.default_rng(4)
    image = _noise(shape)
    for x, y in rng.uniform(10, 190, (150, 2)):
        image += _star(shape, x, y, 60.0 * NOISE)
    white, maps = _write_field(tmp_path, image)
    result = L.run_field([], white, maps)
    assert result["crowded"] and result["n_peaks"] > L.CROWDED_PEAKS
    assert "crowded field" in capsys.readouterr().out
    (tmp_path / "one").mkdir()
    white, maps = _write_field(tmp_path / "one", _noise(shape) + _star(shape, 100, 100, 30.0))
    assert not L.run_field([], white, maps)["crowded"]
