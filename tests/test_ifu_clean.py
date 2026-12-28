import numpy as np

from PyAPS import aps_ifu_clean as C


def _noise(seed=1, shape=(40, 600)):
    return np.random.default_rng(seed).normal(0, 1, shape), np.ones(shape)


def _line(height, centre, fwhm, n=600):
    return height * np.exp(-4 * np.log(2) * ((np.arange(n) - centre) / fwhm) ** 2)


def test_a_spike_of_either_sign_is_an_event_and_a_line_of_the_instrument_width_is_not():
    d, iv = _noise()
    d[3, 100] += 40
    d[4, 200] -= 40
    d[5] += _line(40, 300, 4.0)
    d[6] -= _line(40, 400, 4.0)
    flags = C.narrow_features(d, iv, 4.0)
    assert flags[3, 100] == 1 and flags[4, 200] == -1
    assert not flags[5].any() and not flags[6].any()
    assert (flags != 0).sum() == 2


def test_both_signs_are_treated_alike():
    d, iv = _noise(2)
    d[1, 50] += 30
    d[2, 60:62] += 30
    d[7] += _line(25, 500, 6.0)
    np.testing.assert_array_equal(C.narrow_features(-d, iv, 4.0), -C.narrow_features(d, iv, 4.0))
    flags = C.narrow_features(d, iv, 4.0)
    assert flags[2, 60:62].tolist() == [1, 0] or flags[2, 60:62].tolist() == [0, 1]


def test_no_data_next_to_a_peak_means_not_judged():
    d, iv = _noise(3)
    d[0, 100] += 40
    iv[0, 102] = 0
    assert C.narrow_features(d, iv, 4.0)[0, 100] == 0


def test_the_flag_covers_the_peak_and_its_bright_neighbours_only():
    d, iv = _noise(4)
    d[0, 99:102] += (8, 40, 8)
    bad = C.flag_width(C.narrow_features(d, iv, 6.0), d, iv)
    assert bad[0, 99:102].all()
    assert bad.sum() <= 5
