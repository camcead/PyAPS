"""The strict accepted list of seg3d (aps_ifu_seg3d_strict): the conditions on made-up records and fibres."""
import numpy as np
import pytest

from PyAPS import aps_ifu_seg3d_strict as strict
from PyAPS import aps_ifu_seg3d_verify as verify


def ctx():
    return dict(model=verify.SourceModel(), fibre=2.6, seeing=1.0, mode="LOWRES")


def record(wave, snr=8.0, sign=1, ra=10.0, dec=20.0, peak=(5.0, 5.0), failed=""):
    return dict(sign=sign, ra=ra, dec=dec, pos_error=0.2, wave=wave, width=4.0, snr=snr, peak=peak, failed=failed,
                beams=1.5, width_factor=1.0, p_agree=0.5, n_seen=3, exp_snr=[4.0, 4.0, 4.0])


def test_two_lines_at_one_place_are_accepted():
    sources = strict.classify([record(5000.0), record(6500.0, snr=6.0)], ctx(), limit=0.0)
    assert len(sources) == 1
    assert sources[0]["snr"] == pytest.approx(10.0)
    assert [r["wave"] for r in sources[0]["lines"]] == [5000.0, 6500.0]
    assert len(strict.accepted_table(sources)) == 2


@pytest.mark.parametrize("records", [
    [record(5000.0)],                                                   # one line
    [record(5000.0), record(5003.0)],                                   # the same line twice
    [record(5000.0), record(6500.0, dec=20.01)],                        # two places
    [record(5000.0), record(6500.0, peak=(7.0, 5.0))],                  # images peak apart
    [record(5000.0), record(6500.0, failed="width")],                   # one line fails
    [record(5000.0, snr=5.5), record(6500.0, snr=5.5)],                 # below the floor
])
def test_refused(records):
    assert strict.classify(records, ctx(), limit=0.0) == []


def test_flipped_pairs_set_the_limit():
    records = [record(5000.0), record(6500.0), record(4500.0, snr=9.0, sign=-1), record(7000.0, snr=9.0, sign=-1)]
    limit = strict.flipped_limit(records, ctx())
    assert limit == pytest.approx(np.hypot(9, 9))
    assert strict.classify(records, ctx(), limit) == []
    assert len(strict.classify(records, ctx(), 0.0)) == 1


def test_loosest_limit_leaves_a_tenth_of_a_source_per_field():
    assert strict.loosest_limit([20.0, 15.0, 12.0, 9.0], n_fields=20) == 12.0
    assert strict.loosest_limit([20.0, 15.0], n_fields=20) == 0.0
    assert strict.loosest_limit([20.0, 15.0], n_fields=5) == 20.0


def test_exposures_must_agree_and_all_covering_ones_see_it():
    weight, t = 1.0 / 2.0 ** 2, [100.0] * 3                                          # error 2 in each exposure
    each = lambda *flux: [(f / 2.0, weight, k, f) for k, f in enumerate(flux)]
    p, seen = strict.agreement(each(10.0, 11.0, 9.0), t, 0.0)
    assert p > 0.5 and seen
    p, seen = strict.agreement(each(30.0, 8.0, 8.0), t, 0.0)
    assert p < strict.AGREE_P and seen
    p, seen = strict.agreement(each(10.0, 10.0, 1.0), t, 0.0)
    assert not seen
    faint = [(5.0, weight, 0, 10.0), (5.0, weight, 1, 10.0), (0.1, weight / 100, 2, 2.0)]   # barely covers the place
    assert strict.agreement(faint, t, 0.0)[1]


def test_lists_keep_only_places_with_two_lines():
    places = [(10.0, 20.0, 0.2), (10.0, 20.0, 0.2), (10.0, 20.01, 0.2), (10.0, 20.02, 0.2), (10.0, 20.02, 0.2)]
    keep = strict.with_two_lines(places, [5000, 6500, 5000, 5000, 5002], [4] * 5, psf=2.8)
    assert keep.tolist() == [True, True, False, False, False]


def test_width_of_a_spike_is_refused():
    wave = np.arange(4900.0, 5100.0, 0.5)
    rng = np.random.default_rng(1)
    noise = rng.standard_normal(len(wave)) * 0.01
    variance = np.full(len(wave), 1e-4)
    spike = noise.copy()
    spike[200] += 1.0
    best, factor, _, broad = strict.width_fit(wave, spike, variance, wave[200], 2.0, 1.0)
    assert factor < 1 and best - broad > strict.WIDTH_DCHI2
    line = noise + 0.3 * np.exp(-0.5 * ((wave - 5000.0) / (2.0 / verify.FWHM_SIGMA)) ** 2)
    best, factor, centre, broad = strict.width_fit(wave, line, variance, 5000.3, 2.0, 1.0)
    assert factor >= 0.85 and best - broad <= strict.WIDTH_DCHI2 and abs(centre - 5000.0) < 0.5


def test_extent_is_the_connected_area():
    top = np.random.default_rng(2).standard_normal((101, 101)) * 0.3
    weight = np.ones_like(top)
    yy, xx = np.indices(top.shape)
    top[np.hypot(xx - 50, yy - 50) <= 4] += 5.0                                        # 2 arcsec radius at 0.5"
    area, region = strict.extent_area(top, weight, np.ones(top.shape, bool), 50, 50, 0.5)
    assert area == pytest.approx(np.pi * 4, rel=0.25)
    assert strict.image_peak(top, weight, region, 0.5) == pytest.approx((25.0, 25.0), abs=1.0)
    searched = np.hypot(xx - 50, yy - 50) > 6
    assert strict.extent_area(top, weight, searched, 50, 50, 0.5)[0] == 0.0


def test_the_noise_of_the_image_is_measured_where_nothing_is_searched_too():
    top = np.random.default_rng(3).standard_normal((101, 101)) * 0.3
    yy, xx = np.indices(top.shape)
    top[np.hypot(xx - 50, yy - 50) <= 4] += 5.0
    searched = np.hypot(xx - 50, yy - 50) <= 7                        # all of the noise ring is excluded
    area, _ = strict.extent_area(top, np.ones_like(top), searched, 50, 50, 0.5)
    assert area == pytest.approx(np.pi * 4, rel=0.25)
