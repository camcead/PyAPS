"""keep_better_archetype: the APS fallback does not replace an archetype answer whose chi2 is the lower one. Synthetic."""
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
from PyAPS import aps_rr  # noqa: E402


def tables(replacement_chi2):
    """Archetype says STAR at z=0.001; the coarse scan says GALAXY at z=0.58, which is rank 1."""
    zfitall = Table(dict(APS_ID=[1, 1], ZNUM=[0, 1], CHI2=[900.0, replacement_chi2], Z=[0.001, 0.58],
                         ZERR=[1e-4, 1e-4], ZWARN=[0, 0], CLASS=["STAR", "GALAXY"], DELTACHI2=[50.0, 0.0]))
    scandata = {1: {"GALAXY:::": dict(redshifts=np.array([0.1, 0.58]), zchi2=np.array([2000.0, 1000.0]))}}
    return zfitall, scandata


def run(monkeypatch, replacement_chi2, **kwargs):
    monkeypatch.setattr(aps_rr, "_pca_reliability_check", lambda *a: dict(z_pca=0.58, reliable=True, dv_coarse=0.0))
    zfitall, scandata = tables(replacement_chi2)
    out, _ = aps_rr._apply_archetype_fallback(zfitall, scandata, {}, **kwargs)
    return out[out["ZNUM"] == 0][0]


@pytest.mark.parametrize("kwargs", [{}, {"keep_better_archetype": False}])
def test_default_swaps(monkeypatch, kwargs):
    best = run(monkeypatch, 1500.0, **kwargs)
    assert best["CLASS"] == "GALAXY" and best["ZWARN"] >> 19 & 1


def test_keeps_the_archetype_with_the_lower_chi2(monkeypatch):
    best = run(monkeypatch, 1500.0, keep_better_archetype=True)
    assert best["CLASS"] == "STAR" and best["Z"] == 0.001
    assert not best["ZWARN"] >> 19 & 1 and not best["ZWARN"] >> 20 & 1
    assert best["ZWARN"] >> 16 & 1  # the class disagreement stays recorded


def test_swaps_when_the_replacement_has_the_lower_chi2(monkeypatch):
    best = run(monkeypatch, 800.0, keep_better_archetype=True)
    assert best["CLASS"] == "GALAXY" and best["ZWARN"] >> 19 & 1
