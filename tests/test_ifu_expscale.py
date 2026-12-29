"""Exposure levels of a LIFU cube brought together for detection: gains from common places, on made-up fibres."""
import numpy as np
import pytest

expscale = pytest.importorskip("PyAPS.aps_ifu_expscale")

DIAMETER = 2.6


def field(gains, stars=40, noise=0.02, level=1.0, seed=1):
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(0, 90, 3.6), np.arange(0, 80, 3.1))
    base = np.column_stack([(gx + 1.8 * (np.arange(gx.shape[0]) % 2)[:, None]).ravel(), gy.ravel()])
    sources = rng.uniform(0, 80, (stars, 2))
    x, y, v, e = [], [], [], []
    for k, (gain, shift) in enumerate(zip(gains, [(0, 0), (1.8, 1.0), (0, 2.1)])):
        pos = base + shift
        light = level * (20 / (1 + ((pos - 45) ** 2).sum(1) / 150)
                         + sum(8 * np.exp(-((pos - s) ** 2).sum(1) / 4) for s in sources))
        x.append(pos[:, 0]), y.append(pos[:, 1])
        v.append(gain * light + rng.normal(0, noise, len(pos))), e.append(np.full(len(pos), noise))
    exposure = np.concatenate([np.full(len(base), k) for k in range(len(gains))])
    return [np.concatenate(a) for a in (x, y, v, e)] + [exposure]


@pytest.mark.parametrize("gains", [(1.0, 2.8, 7.4), (1.0, 1.0, 1.0), (1.0, 0.8, 1.3)])
def test_gains_are_recovered(gains):
    x, y, v, e, exposure = field(gains)
    log_gain, sigma = expscale.fit_gains(x, y, v, e, exposure, DIAMETER)
    truth = np.log(gains) - np.mean(np.log(gains))
    assert np.abs(log_gain - truth).max() < 0.07
    assert np.isfinite(sigma).all()


def test_blank_field_keeps_every_gain():
    x, y, v, e, exposure = field((1.0, 3.0, 1.0), level=0.0, noise=1.0)
    log_gain, sigma = expscale.fit_gains(x, y, v, e, exposure, DIAMETER)
    assert not (np.abs(log_gain) > sigma).any()


def test_spaxel_factor_undoes_the_mix():
    x1 = np.array([10.0, 13.0]); y1 = np.array([10.0, 10.0]); exposure = np.array([0, 1])
    factor = expscale.spaxel_factor(x1, y1, exposure, [1.0, 2.0], (20, 24), 2.6, 1.0)
    assert factor[9, 8] == pytest.approx(1.0) and factor[9, 14] == pytest.approx(0.5) and factor[0, 0] == 1.0


def test_cps_weights_choice_is_explicit(monkeypatch):
    from PyAPS import aps_cube_corrections as corr

    monkeypatch.delenv("APS_CPS_WEIGHTS", raising=False)
    assert corr.cps_weights_choice() == "old"
    x, y = np.array([10.0]), np.array([10.0])          # a fibre on the centre of pixel (9, 9), 0-based
    for choice, centre in (("fixed", (9.0, 9.0)), ("old", (10.0, 10.0))):
        w = corr.cps_weight_matrix(x, y, 20, 20, 2.6, choice).toarray().reshape(20, 20)
        rows, cols = np.indices(w.shape)
        found = ((rows * w).sum() / w.sum(), (cols * w).sum() / w.sum())
        assert np.allclose(found, centre, atol=0.35)
