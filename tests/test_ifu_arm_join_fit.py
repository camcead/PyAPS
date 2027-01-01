"""Stellar kinematics of bins in which the two arms do not meet, or whose dispersion ends at the limit of pPXF."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("ppxf")
from PyAPS import IFUExGalPPXF as mod          # noqa: E402

Z = 0.03
LAM = np.arange(3700.0, 6000.0, 0.5)
RANGES = [[3800.0, 5950.0], [5900.0, 9280.0]]
JOIN = mod.arm_join(RANGES, Z)
GOOD = np.arange(len(LAM))


def test_where_the_arms_meet():
    assert JOIN == pytest.approx((5900.0 / 1.03, 5950.0 / 1.03))
    assert mod.arm_join([[4760.0, 5480.0], [6050.0, 6780.0]], Z) is None        # high resolution: a gap
    assert mod.arm_join([[3800.0, 5950.0]], Z) is None and mod.arm_join(None, Z) is None


def one_arm(offset, level=1.0, sigma=0.05, model=None, lam=LAM):
    rng = np.random.default_rng(3)
    model = np.full(len(lam), level) if model is None else model
    flux = model + rng.normal(scale=sigma, size=len(lam)) + np.where(lam > JOIN[0], offset, 0.0)
    return mod.one_arm_pixels(lam, flux, np.full(len(lam), sigma), model, np.arange(len(lam)), JOIN, Z)


def test_a_step_at_the_join_leaves_the_longer_arm():
    pixels = one_arm(-0.8)
    assert LAM[pixels].max() < JOIN[0] and LAM[pixels].min() == LAM[0]
    high = np.arange(5600.0, 8000.0, 0.5)               # a window that is mostly in the red arm
    assert high[one_arm(0.8, lam=high)].min() > JOIN[1]


def test_no_step_no_change():
    assert one_arm(0.0) is None
    assert one_arm(0.1) is None                         # significant, but below the limit for averaging the arms
    assert one_arm(0.3, sigma=3.0) is None              # large, but noise


def test_a_break_of_the_galaxy_at_the_join_is_no_step():
    assert one_arm(0.0, model=np.where(LAM < JOIN[0], 0.5, 1.0)) is None


class Fake:
    """pPXF that ends at its limit unless a condition on its input holds"""
    calls = []

    def __init__(self, templates, galaxy, noise, velscale, start, goodpixels=None, mdegree=0, moments=2, **kw):
        Fake.calls.append((len(goodpixels), mdegree))
        self.weights, self.error, self.chi2 = np.ones(templates.shape[1]), np.ones(moments), 1.0
        self.bestfit = np.full(len(galaxy), np.median(galaxy))
        self.sol = np.array([10.0, 80.0 if Fake.fine(goodpixels, mdegree) else 1000.0] + [0.0] * (moments - 2))


def run(monkeypatch, fine, flux, join=JOIN):
    Fake.calls, Fake.fine = [], staticmethod(fine)
    monkeypatch.setattr(mod, "ppxf", Fake)
    return mod.run_ppxf(np.ones((len(LAM), 2)), flux, np.full(len(LAM), 0.05), 50.0, [0.0, 100.0], GOOD, 1e18, 4, -1, 4, 0.0, 1,
                        0, 1, LAM, LAM, 0, join=join, redshift=Z)


def test_good_bins_have_one_fit(monkeypatch):
    out = run(monkeypatch, lambda g, m: True, np.ones(len(LAM)))
    assert Fake.calls == [(len(LAM), 4)] and out[0][1] == 80.0 and len(out[5]) == len(LAM)


def test_a_bin_with_a_step_is_fitted_on_one_arm(monkeypatch):
    out = run(monkeypatch, lambda g, m: len(g) < len(LAM), np.where(LAM < JOIN[0], 1.0, 0.2))
    assert len(Fake.calls) == 2 and out[0][1] == 80.0
    assert LAM[out[5]].max() < JOIN[0] and (out[1][LAM > JOIN[0]] == 0).all()


def test_a_dispersion_at_the_limit_is_fitted_once_more(monkeypatch):
    out = run(monkeypatch, lambda g, m: m == 8, np.ones(len(LAM)))
    assert [m for _n, m in Fake.calls] == [4, 8] and out[0][1] == 80.0
    out = run(monkeypatch, lambda g, m: False, np.ones(len(LAM)))
    assert out[0][1] == 1000.0                          # nothing helps: the value stays and is reported at the limit


@pytest.mark.parametrize("h4, better, calls", [(0.1, True, [4]), (0.3, True, [4, 2, 4]), (-0.3, False, [4, 2, 4])])
def test_a_fit_with_a_moment_at_its_limit_starts_again(h4, better, calls):
    """the search ends at 54 km/s with h4 at the limit; from the fit without h3 and h4 it finds the 80 km/s"""
    seen = []

    def fit(start, moments):
        seen.append(moments)
        new = len(seen) == 3
        assert start == ([10.0, 78.0, 0.0, 0.0] if new else [0.0, 200.0])
        sol = {2: [10.0, 78.0], 4: [11.0, 80.0, 0.0, 0.0] if new else [12.0, 54.0, 0.0, h4]}[moments]
        return SimpleNamespace(sol=np.array(sol), chi2=(0.9 if better else 1.1) if new else 1.0)
    out = mod.fit_moments(fit, [0.0, 200.0], 4)
    assert seen == calls and out.sol[1] == (80.0 if better and len(calls) == 3 else 54.0)
    seen.clear()
    assert mod.fit_moments(lambda start, moments: SimpleNamespace(sol=np.array([0.0, 50.0]), chi2=1.0), [0.0, 200.0], 2).sol[1] == 50.0


def test_the_simulations_start_again_too(monkeypatch):
    """their scatter is the error of the dispersion"""
    class Stuck(Fake):
        def __init__(self, *args, moments=2, **kw):
            super().__init__(*args, moments=moments, **kw)
            Stuck.order.append(moments)
            if moments == 4 and args[4] == [0.0, 200.0]:
                self.sol[1], self.sol[3], self.chi2 = 54.0, 0.3, 2.0
    Stuck.order, Fake.calls, Fake.fine = [], [], staticmethod(lambda g, m: True)
    monkeypatch.setattr(mod, "ppxf", Stuck)
    out = mod.run_ppxf(np.ones((len(LAM), 2)), np.ones(len(LAM)), np.full(len(LAM), 0.05), 50.0, [0.0, 200.0], GOOD, 1e18, 4, -1, 4, 0.0, 1,
                       3, 1, LAM, LAM, 0)
    assert Stuck.order == [4, 2, 4] * 4 and out[0][1] == 80.0 and out[3][1] == 0.0


@pytest.mark.parametrize("height, sigma, cut", [(1.0, 0.05, True), (0.0, 0.05, False), (0.02, 0.005, False), (0.3, 1.0, False), (-1.0, 0.05, False)])
def test_helium_is_left_out_only_where_it_shows(height, sigma, cut):
    """strong emission; none; significant but below 5 % of the continuum (a template that does not fit); noise; Na I in absorption"""
    lam = np.exp(np.arange(np.log(5700.0), np.log(6000.0), 20 / 299792.458))
    rng, line = np.random.default_rng(4), np.exp(-0.5 * ((lam - mod.HELIUM * (1 + 100 / 299792.458)) / 1.5) ** 2)
    flux, good = 1.0 + height * line + rng.normal(scale=sigma, size=len(lam)), np.arange(len(lam))
    out = mod.without_helium(lam, flux, np.full(len(lam), sigma), np.ones(len(lam)), good, 100.0)
    assert (out is not None) == cut
    if cut:
        gone = lam[np.setdiff1d(good, out)]
        assert 5869.0 < gone.min() < 5870.5 and 5884.5 < gone.max() < 5886.0        # Na D at 5890 and 5896 stays
    assert mod.without_helium(lam[lam < 5860], flux[lam < 5860], np.full((lam < 5860).sum(), sigma), np.ones((lam < 5860).sum()),
                              np.arange((lam < 5860).sum()), 100.0) is None
