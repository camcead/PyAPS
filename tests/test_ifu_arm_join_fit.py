"""Stellar kinematics of bins in which the two arms do not meet, or whose dispersion ends at the limit of pPXF."""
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
