"""the seg2d options of the benchmark on synthetic fields"""
import numpy as np
import pytest

from test_ifu_segment import scene

from PyAPS import aps_ifu_segment as seg
from PyAPS import aps_ifu_segment_options as options

SOURCES = [(60, 80, 14.0, 4.0), (140, 60, 2.6, 20.0), (60, 80, 2.2, 25.0), (100, 140, 2.6, 8.0)]


def channels(how="one", n=1, plain=False, seed=4, sources=SOURCES):
    rng = np.random.default_rng(seed)
    images, nulls = [], []
    for _ in range(n):
        white, differences, outline = scene(rng, (180, 180), sources)
        images.append(white)
        nulls.append(differences)
    variances = [np.where(np.isfinite(i), 1.0, np.nan) for i in images]
    return options.Channels(outline, 10.4, images, nulls, variances, how=how, plain=plain), white, outline


def found(patches, x, y):
    return [p for p in patches if p["region"][y, x]]


@pytest.mark.parametrize("detection", ["D1", "D2", "D3"])
@pytest.mark.parametrize("how,n,plain", [("one", 1, False), ("one", 1, True), ("max", 3, False), ("chi", 6, False)])
def test_every_image_and_detection_finds_the_bright_sources(detection, how, n, plain):
    data, white, outline = channels(how, n, plain)
    parts = [seg.arm_snr(white, 5.2, outline)] * 2
    patches, snr, thresholds = options.detect(detection, data, 5.2, parts)
    assert snr.shape == outline.shape and thresholds["threshold"] > 2.0
    assert found(patches, 140, 60) and found(patches, 60, 80)
    for p in patches:
        if p["parent"] >= 0:
            assert patches[p["parent"]]["parent"] < 0


def test_a_parent_keeps_every_pixel_of_the_union_of_scales():
    data, white, outline = channels()
    parts = [seg.arm_snr(white, 5.2, outline)] * 2
    two, _snr, t2 = options.detect("D2", data, 5.2, parts)
    three, _snr, t3 = options.detect("D3", data, 5.2, parts)
    galaxy2 = max(found(two, 60, 80), key=lambda p: p["region"].sum())
    galaxy3 = max(found(three, 60, 80), key=lambda p: p["region"].sum())
    assert galaxy3["region"].sum() >= 0.9 * galaxy2["region"].sum() and galaxy3["parent"] == -1


def test_a_single_exposure_uses_the_variance_and_the_gaussian_threshold():
    data, white, outline = channels()
    data.nulls = [[]]
    patches, _snr, thresholds = options.detect("D2", data, 5.2, [])
    assert thresholds["threshold"] == pytest.approx(data.floor(outline.sum() / (np.pi * 2.6 ** 2)))
    assert found(patches, 140, 60) and not any(p["parent"] >= 0 for p in patches)


def test_spectra_and_bands():
    wave = np.linspace(3700.0, 9000.0, 100)
    for shape in options.SPECTRA:
        assert np.all(shape(wave) > 0)
    cut = options.bands([(3600.0, 6000.0), (5800.0, 9600.0)])
    assert len(cut) == 6 and cut[0](np.array([3700.0, 5000.0])).tolist() == [1.0, 0.0]


def test_i3_takes_the_area_of_i1_and_drops_a_hole():
    mask = np.zeros((20, 20), bool)
    mask[2:6, 2:6] = True
    hole = np.zeros((20, 20), bool)
    hole[12:15, 12:15] = True
    wide = np.zeros((20, 20), bool)
    wide[1:8, 1:8] = True
    snr = np.where(mask, 3.0, 0.0) - np.where(hole, 3.0, 0.0)

    def patch(region, x, parent=-1):
        return dict(x=x, y=x, rule="sep", region=region, parent=parent, blend=False)

    out = options.area_from_first([patch(mask, 3.0), patch(hole, 13.0), patch(mask[:, :] & (snr > 0), 4.0, 0)],
                                  [patch(wide, 4.0)], snr)
    assert len(out) == 2 and np.array_equal(out[0]["region"], wide) and out[0]["x"] == 4.0
    assert out[1]["parent"] == 0


def test_a_field_filled_by_light_is_one_parent_of_all():
    rng = np.random.default_rng(6)
    white, _images, outline = scene(rng, (180, 180), [(90, 90, 70.0, 30.0)])
    variance = np.where(np.isfinite(white), 1.0, np.nan)
    filled, sectors = options.field_filled(white, variance, outline, 0.1, None, 0.5)
    assert filled and len(sectors) == 8
    small, _i, edge = scene(np.random.default_rng(7), (180, 180), [(90, 90, 3.0, 30.0), (20, 20, 3.0, 30.0)])
    assert not options.field_filled(small, variance, edge, 0.1, None, 0.5)[0]
    assert not options.field_filled(white, variance, outline, 30.0, None, 0.5)[0]      # the sky is not known so well


def test_a_field_filled_by_small_sources_is_marked_as_crowded():
    rng = np.random.default_rng(10)
    stars = [(x, y, 2.6, 60.0) for x in range(20, 170, 22) for y in range(20, 170, 22)]
    white, _images, outline = scene(rng, (180, 180), stars)
    noise = seg.NoiseMap(outline, 10.4, variance=np.where(np.isfinite(white), 1.0, np.nan))
    parts = [seg.arm_snr(white, 5.2, outline)] * 2
    disk = outline & (np.hypot(*np.indices(outline.shape)[::-1] - np.array([20, 20])[:, None, None]) < 6)
    own = [options._patch(20.0, 20.0, "compact", disk)]
    out = options.whole_field(own, white, noise, 5.2, np.zeros(outline.shape, bool), parts)
    assert out[0]["rule"] == "crowd" and np.array_equal(out[0]["region"], outline)
    assert len(out) == 2 and out[1]["parent"] == 0 and np.array_equal(out[1]["region"], disk)
    galaxy, _i, edge = scene(rng, (180, 180), [(90, 90, 70.0, 30.0)])
    assert options.smooth_share(galaxy, edge, 5.2) > 0.8 > options.CROWDED_SHARE > options.smooth_share(white, outline, 5.2)


def test_the_zero_level_moves_only_for_an_image_below_zero():
    rng = np.random.default_rng(9)
    outline = np.ones((100, 100), bool)
    variance = np.ones(outline.shape)
    noise = rng.normal(0.0, 1.0, outline.shape)
    assert options.zero_level(noise, variance, outline, 0.1, None)[0] == 0.0
    assert options.zero_level(noise + 5.0, variance, outline, 0.1, None)[0] == 0.0     # light is never taken off
    level, median, error = options.zero_level(noise - 4.0, variance, outline, 0.1, None)
    assert level == median and abs(level + 4.0) < 0.1 and level < -3 * error
    assert options.zero_level(noise - 4.0, variance, outline, 2.0, None)[0] == 0.0     # the sky is not known so well
    assert options.zero_level(np.full(outline.shape, np.nan), variance, outline, 0.1, None)[0] == 0.0


def test_the_sources_on_a_filled_field_are_judged_against_the_local_light():
    rng = np.random.default_rng(8)
    # a wide galaxy with a bright centre, one source alone on its side, two sources that touch
    sources = [(90, 90, 60.0, 20.0), (90, 90, 3.0, 30.0), (40, 90, 2.6, 25.0), (130, 120, 2.6, 25.0),
               (144, 120, 2.6, 25.0)]
    white, _images, outline = scene(rng, (180, 180), sources)
    noise = seg.NoiseMap(outline, 10.4, variance=np.where(np.isfinite(white), 1.0, np.nan))
    parts = [seg.arm_snr(white, 5.2, outline)] * 2
    stars = np.zeros(outline.shape, bool)
    stars[30:36, 80:86] = True
    out = options.whole_field([], white, noise, 5.2, stars, parts)
    assert out[0]["rule"] == "field" and np.array_equal(out[0]["region"], outline & ~stars)
    alone = [p for p in out[1:] if p["region"][90, 40]]
    assert len(alone) == 1 and alone[0]["parent"] == 0
    pair = [p for p in out[1:] if p["region"][120, 130] or p["region"][120, 144]]
    assert len(pair) in (1, 3) and pair[0]["parent"] == 0
    assert all(p["parent"] == out.index(pair[0]) for p in pair[1:])
    assert len(pair) == 3 or pair[0]["blend"]
    far = np.zeros(outline.shape, bool)
    far[150:156, 60:66] = True
    own = dict(x=62.0, y=152.0, rule="sep", region=far, parent=-1, blend=False)
    more = options.whole_field([own], white, noise, 5.2, stars, parts)
    assert len(more) == len(out) + 1 and more[-1]["parent"] == 0
