"""Arm overlap test of APSTARG.join_arms: noise must not remove data, a real step or fault must. A fault removes only the
part of the arm that is bad, or 5800-6800 A when the data do not show which part that is."""
import numpy as np
import pytest

from PyAPS import aps_constants
from PyAPS.aps_utils import APSSPEC, APSTARG, arm_fault_ranges, arm_overlap_state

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


# ---- the bad part of a faulty arm ----
WAVE_B, WAVE_R = np.arange(5300.0, 5920.0, 0.5), np.arange(5850.0, 7400.0, 0.5)
WHOLE = [tuple(aps_constants.bad_overlap_mask)]


def sky_source(wave, lines=(6752.0,)):
    """Continuum with a slope and some curvature, and emission lines."""
    x = (wave - 6300.0) / 800.0
    flux = 100.0 - 15.0 * x + 5.0 * x ** 2
    for centre in lines:
        flux = flux + 150.0 * np.exp(-0.5 * ((wave - centre) / 2.5) ** 2)
    return flux


def two_arms(fault_b=None, fault_r=None, sigma=4.0, seed=1):
    """Arms of one source; the faults are factors on the flux."""
    rng = np.random.default_rng(seed)
    out = []
    for wave, fault in ((WAVE_B, fault_b), (WAVE_R, fault_r)):
        flux = sky_source(wave) * (1.0 if fault is None else fault(wave)) + rng.normal(0.0, sigma, wave.size)
        out += [wave, flux, np.full(wave.size, sigma ** -2.0)]
    return out


def join(arms):
    spectra = [APSSPEC(*arms[:3], np.ones(arms[0].size)), APSSPEC(*arms[3:], np.ones(arms[3].size))]
    target = APSTARG(1, "c", "t", 0.0, 0.0, "s", "c", "A", "T", "p", spectra, meta=[{"mode": "LIFU"}, {"mode": "LIFU"}],
                     mask_bad_overlap=True)
    target.join_arms(None)
    return target.spectra[0].wave, target.spectra[0].flux, target.spectra[0].ivar


def lost_edge(wave):
    """No light at the blue end of the red arm, normal from about 5950 A."""
    return 1.0 / (1.0 + np.exp(-(wave - 5920.0) / 8.0))


def raised_edge(wave):
    return 1.0 + 3.0 * np.exp(-(wave - 5850.0) / 60.0)


@pytest.mark.parametrize("fault", [lost_edge, raised_edge])
@pytest.mark.parametrize("seed", range(5))
def test_only_the_faulty_edge_of_the_red_arm_is_dropped(fault, seed):
    arms = two_arms(fault_r=fault, seed=seed)
    assert arm_fault_ranges(*arms) != WHOLE
    wave, flux, ivar = join(arms)
    assert usable(wave, ivar, 5800, 5845) == 1.0       # the blue arm is good
    assert usable(wave, ivar, 6250, 6800) == 1.0       # with the line at 6752 A
    # nothing that is left is off by more than the step at which arms are not averaged
    kept = (ivar > 0) & (wave > 5800) & (wave < 6800)
    left = np.abs(np.where(wave > 5900, fault(wave), 1.0) - 1.0)[kept]
    assert left.max() < aps_constants.bad_overlap_epsilon


def test_line_in_the_recovered_range_has_its_flux():
    wave, flux, ivar = join(two_arms(fault_r=lost_edge))
    k = (wave > 6735) & (wave < 6769)
    assert (ivar[k] > 0).all()
    measured = np.sum(flux[k] - (sky_source(wave[k], lines=()))) * 0.5
    assert measured == pytest.approx(150.0 * 2.5 * np.sqrt(2.0 * np.pi), rel=0.1)


def test_faulty_edge_of_the_blue_arm():
    arms = two_arms(fault_b=lambda w: 1.0 - 0.99 / (1.0 + np.exp(-(w - 5830.0) / 5.0)))
    (start, stop), = arm_fault_ranges(*arms)
    assert 5780.0 < start < 5830.0 and stop == WAVE_B[-1]


@pytest.mark.parametrize("fault_b, fault_r", [
    (None, lambda w: np.full(w.size, 0.3)),                         # wrong level of the whole arm
    (None, lambda w: np.full(w.size, 3.0)),
    (lambda w: np.full(w.size, 0.3), None),
    (lambda w: np.zeros(w.size), None),                             # dead arm
    (None, lambda w: np.zeros(w.size)),
    (None, lambda w: 1.0 + 4.0 * np.exp(-(w - 5850.0) / 500.0)),    # no end within the region
])
def test_broken_arm_still_drops_the_whole_region(fault_b, fault_r):
    arms = two_arms(fault_b, fault_r)
    assert arm_fault_ranges(*arms) == WHOLE
    wave, _, ivar = join(arms)
    assert usable(wave, ivar, 5801, 6799) == 0.0
    assert usable(wave, ivar, 6801, 7300) == 1.0


def test_faint_or_short_spectrum_drops_the_whole_region():
    assert arm_fault_ranges(*two_arms(fault_r=lost_edge, sigma=400.0)) == WHOLE
    arms = two_arms(fault_r=lost_edge)
    k = WAVE_R < 6400
    assert arm_fault_ranges(*arms[:3], *(a[k] for a in arms[3:])) == WHOLE
    arms[5] = arms[5] * 0.0
    assert arm_fault_ranges(*arms) == WHOLE
