"""Stellar fit of MOS: a second start when h3 or h4 ends at its limit, and He I 5876 left out where it shows."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("ppxf")
from PyAPS import MOSExGalPPXF as mod          # noqa: E402

LOGLAM = np.arange(np.log(5000.0), np.log(6000.0), 20 / 299792.458)
LAM, GOOD = np.exp(LOGLAM), np.arange(len(LOGLAM))


def run(monkeypatch, fit, flux, **kw):
    calls = []

    def fake(templates, galaxy, noise, velscale, start, goodpixels=None, moments=2, bias=None, **rest):
        calls.append((moments, list(start), len(goodpixels), bias))
        sol, chi2 = fit(list(start), moments)
        return SimpleNamespace(sol=np.array(sol), chi2=chi2, error=np.ones(moments), weights=np.ones(templates.shape[1]), bestfit=np.ones(len(galaxy)))

    monkeypatch.setattr(mod, "ppxf", fake)
    out = mod.run_ppxf(np.ones((len(LAM), 2)), flux, np.full(len(LAM), 0.01), 20.0, [0.0, 200.0], GOOD, 4, -1, 4, 0.0, 1, 2, 1, LOGLAM, LOGLAM, False, 0, **kw)
    return out, calls


def good_fit(start, moments):
    return [0.0, 80.0, 0.0, 0.0][:moments], 1.0


def test_a_fit_at_the_limit_of_h4_starts_again_also_in_the_simulations(monkeypatch):
    def stuck(start, moments):
        return ([0.0, 54.0, 0.0, 0.3], 2.0) if moments == 4 and start == [0.0, 200.0] else good_fit(start, moments)
    out, calls = run(monkeypatch, stuck, np.ones(len(LAM)), bias=0.25)
    assert [c[0] for c in calls] == [4, 2, 4] * 3 and [c[3] for c in calls] == [0.25] * 3 + [0.0] * 6
    assert out[0][1] == 80.0 and out[3][1] == 0.0 and len(out[5]) == len(LAM)


def test_helium_is_left_out_only_where_it_shows_and_only_when_asked(monkeypatch):
    line = np.exp(-0.5 * ((LAM - 5875.6) / 1.5) ** 2)
    for flux, helium, cut in ((1 + line, True, True), (1 + line, False, False), (np.ones(len(LAM)), True, False)):
        out, calls = run(monkeypatch, good_fit, flux, helium=helium)
        assert len(calls) == (4 if cut else 3) and (len(out[5]) < len(LAM)) == cut
        assert calls[-1][2] == len(out[5])                     # the simulations use the same pixels
        if cut:
            assert np.abs(LAM[np.setdiff1d(GOOD, out[5])] - 5875.6).max() < 8.0
