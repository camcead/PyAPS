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


@pytest.mark.parametrize("mode,z0,warn0", [("choose", 0.0001, 8192), ("warn", 0.5, 4096)])
def test_class_hint(mode, z0, warn0):
    t = Table(dict(APS_ID=[1, 1, 2, 2], ZNUM=[0, 1, 0, 1], TARGCLASS=["STAR_FGK"] * 2 + ["UNKNOWN"] * 2,
                   CLASS=["GALAXY", "STAR", "GALAXY", "STAR"], Z=[0.5, 0.0001, 0.7, 0.0], ZWARN=[0, 0, 0, 0],
                   CHI2=[10.0, 12.0, 10.0, 11.0], DELTACHI2=[2.0, 0.0, 1.0, 0.0]))
    aps_rr._apply_class_hint(t, mode)
    assert t["Z"][0] == z0 and t["ZWARN"][0] == warn0 and t["Z"][2] == 0.7 and t["ZWARN"][2] == 0


def test_astrometry_hint(tmp_path):
    from astropy.io import fits
    fib = Table(dict(CNAME=["a", "b", "c"], TARGPMRA=[10.0, 0.0, np.nan], TARGPMDEC=[0.0, 1.0, np.nan],
                     TARGPARAL=[0.0, 0.1, np.nan]))
    files = []
    for mode in ("MOS", "LIFU"):
        primary = fits.PrimaryHDU()
        primary.header["OBSMODE"] = mode
        hdu = fits.table_to_hdu(fib)
        hdu.name = "FIBTABLE"
        files.append(str(tmp_path / (mode + ".fit")))
        fits.HDUList([primary, hdu]).writeto(files[-1])
    assert aps_rr._moving_cnames(files[:1]) == {"a"}
    assert aps_rr._moving_cnames(files[1:]) == set()

    t = Table(dict(APS_ID=[1, 1], ZNUM=[0, 1], CNAME=["a", "a"], CLASS=["GALAXY", "STAR"], Z=[0.5, 0.0001],
                   ZWARN=[0, 0], CHI2=[10.0, 12.0], DELTACHI2=[2.0, 0.0]))
    aps_rr._apply_class_hint(t, "choose", stars={"a"})
    assert t["CLASS"][0] == "STAR" and t["ZWARN"][0] == 8192
