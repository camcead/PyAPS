"""Fallback rule and weak-answer mark in aps_rr (off by default)."""
import numpy as np
import pytest
from astropy.table import Table

aps_rr = pytest.importorskip("PyAPS.aps_rr")


def test_defaults_off():
    assert aps_rr._RR_SWAP_RULE == "off" and aps_rr._RR_GAP_CUT == 0 and aps_rr._RR_ARM_BALANCE


def test_rank0_deltachi2():
    chi2, z = [100.0, 90.0, 130.0, 101.0], [0.5, 0.1, 0.2, 0.5001]
    assert aps_rr._rank0_deltachi2(chi2, z, [0] * 4, ["GALAXY"] * 4) == -10.0
    assert aps_rr._rank0_deltachi2([5.0, 6.0], [0.1, 0.1001], [0, 0], ["GALAXY"] * 2) == 0.0


def test_mark_small_gap():
    t = Table(dict(ZNUM=[0, 1, 0, 0], NPIXELS=[110] * 4, NCOEFF=[10] * 4, CHI2=[400.0, 500.0, 50.0, 100.0],
                   DELTACHI2=[90.0, 0.0, 30.0, np.nan], ZWARN=[0, 0, 0, 0]))
    aps_rr._mark_small_gap(t, 25)
    assert list(t["ZWARN"]) == [4096, 0, 0, 4096]
