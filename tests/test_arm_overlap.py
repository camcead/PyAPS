"""Arm overlap test of APSTARG.join_arms: noise must not remove data, a real step or fault must."""
import numpy as np
import pytest

from PyAPS import aps_constants
from PyAPS.aps_utils import APSSPEC, APSTARG, arm_overlap_state

N = 140


def arm(level, sigma, rng, n=N):
    return level + rng.normal(0.0, sigma, n), np.full(n, 1.0 / sigma ** 2)


def state(level_b, level_r, sigma, seed=0, valid=None):
    rng = np.random.default_rng(seed)
    fb, ib = arm(level_b, sigma, rng)
    fr, ir = arm(level_r, sigma, rng)
    return arm_overlap_state(fb, ib, fr, ir, np.ones(N, bool) if valid is None else valid)


def test_blank_sky_noise_is_never_flagged():
    # the old test (difference of two medians over their maximum) flagged almost all of these
    assert {state(0.0, 0.0, 3.0, seed) for seed in range(500)} == {"ok"}


def test_faint_source_noise_is_not_flagged():
    assert {state(1.0, 1.0, 3.0, seed) for seed in range(500)} == {"ok"}


def test_small_calibration_offset_is_averaged():
    assert state(110.0, 100.0, 2.0) == "ok"


def test_significant_step_drops_only_the_overlap():
    assert state(100.0, 70.0, 2.0) == "step"


def test_faulty_arm_is_a_fault():
    assert state(100.0, 20.0, 2.0) == "fault"
    assert state(50.0, -50.0, 2.0) == "fault"


def test_both_arms_negative_but_equal_is_ok():
    assert state(-5.0, -5.0, 2.0) == "ok"


def test_too_few_common_pixels_is_not_judged():
    valid = np.zeros(N, bool)
    valid[:aps_constants.bad_overlap_min_pixels - 1] = True
    assert state(100.0, 0.0, 1.0, valid=valid) == "ok"


def joined(level_b, level_r, sigma, mask_bad_overlap=True):
    """Join a synthetic low-resolution blue/red pair and return (wave, ivar)."""
    rng = np.random.default_rng(3)
    spectra = []
    for lo, hi, level in ((5500.0, 5955.0, level_b), (5820.0, 7000.0, level_r)):
        wave = np.arange(lo, hi, 0.5)
        flux, ivar = arm(level, sigma, rng, wave.size)
        spectra.append(APSSPEC(wave, flux, ivar, np.ones(wave.size)))
    meta = [{"mode": "LIFU"}, {"mode": "LIFU"}]
    target = APSTARG(1, "c", "t", 0.0, 0.0, "s", "c", "A", "T", "p", spectra, meta=meta,
                     mask_bad_overlap=mask_bad_overlap)
    target.join_arms(None)
    spec = target.spectra[0]
    return spec.wave, spec.ivar


def usable(wave, ivar, lo, hi):
    sel = (wave > lo) & (wave < hi)
    return np.mean(ivar[sel] > 0)


@pytest.mark.parametrize("levels", [(0.0, 0.0, 3.0), (1.0, 1.0, 3.0), (100.0, 105.0, 2.0)])
def test_join_keeps_all_data_when_arms_agree(levels):
    wave, ivar = joined(*levels)
    assert usable(wave, ivar, 5800, 6800) == 1.0


def test_join_step_keeps_data_outside_the_overlap():
    wave, ivar = joined(100.0, 70.0, 2.0)
    assert usable(wave, ivar, 5825, 5950) == 0.0
    assert usable(wave, ivar, 5960, 6800) == 1.0


def test_join_fault_masks_the_region():
    wave, ivar = joined(100.0, 10.0, 2.0)
    assert usable(wave, ivar, 5801, 6799) == 0.0
    wave, ivar = joined(100.0, 10.0, 2.0, mask_bad_overlap=False)
    assert usable(wave, ivar, 5960, 6800) == 1.0
