"""Fallback rule and weak-answer mark in aps_rr (off by default)."""
import numpy as np
import pytest
from astropy.table import Table

aps_rr = pytest.importorskip("PyAPS.aps_rr")
WEAK, HINT = 4 | 1 << 27, 1 << 28       # doubtful answer (bit 2, and bit 27 = set by APS); chosen with a hint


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
    assert list(t["ZWARN"]) == [WEAK, 0, 0, WEAK]


@pytest.mark.parametrize("mode,z0,warn0", [("choose", 0.0001, HINT), ("warn", 0.5, WEAK)])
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
    assert t["CLASS"][0] == "STAR" and t["ZWARN"][0] == HINT


def test_astrometry_hint_reads_the_full_path(tmp_path, monkeypatch):
    """apsmeta['files'] holds names without the folder; the hint must read the paths given to read_spectra."""
    from astropy.io import fits
    path = tmp_path / "stack_1.fit"
    head = fits.PrimaryHDU()
    head.header["OBSMODE"] = "MOS"
    tab = fits.BinTableHDU(Table(dict(CNAME=["A", "B"], TARGPMRA=[9.0, 0.0], TARGPMDEC=[0.0, 0.0], TARGPARAL=[0.0, 0.0])),
                           name="FIBTABLE")
    fits.HDUList([head, tab]).writeto(path)
    t = Table(dict(APS_ID=[1, 1, 2, 2], ZNUM=[0, 1, 0, 1], CNAME=["A", "A", "B", "B"], CLASS=["QSO", "STAR"] * 2,
                   Z=[2.0, 0.0001] * 2, ZWARN=[0] * 4, CHI2=[10.0, 12.0] * 2, DELTACHI2=[2.0, 0.0] * 2))
    monkeypatch.setattr(aps_rr, "_RR_ASTROM_HINT", "choose")
    monkeypatch.setattr(aps_rr, "_INPUT_FILES", [str(path)])
    out, _ = aps_rr._apply_archetype_fallback(t, {}, dict(files=["stack_1.fit"]))
    assert list(out["CLASS"]) == ["STAR", "QSO", "QSO", "STAR"] and list(out["ZWARN"]) == [HINT, 0, 0, 0]


def test_marks_are_seen_by_the_documented_masks():
    """A doubtful answer must be caught by zwarn != 0, by bits 0-9 (0x3FF) and by the bits of the WEAVE data model."""
    assert aps_rr._ZWARN_APS_WEAK == WEAK and WEAK & 0x3FF and WEAK & (1 << 2)
    assert aps_rr._ZWARN_APS_HINT == HINT and not HINT & 0xFFFF
    assert (WEAK | HINT) < 2 ** 31


@pytest.mark.parametrize("rule", ["off", "none"])
def test_no_valid_rank_is_marked_with_and_without_swaps(rule, monkeypatch):
    """Coarse scan GALAXY, answer STAR, and no GALAXY candidate at all: bit 20 under both rules."""
    z = np.linspace(0, 1, 101)
    chi = np.full(101, 900.0)
    chi[30] = 100.0
    scan = {1: {"GALAXY:::": dict(redshifts=z, zchi2=chi), "STAR:::G": dict(redshifts=z[:5] * 0.01, zchi2=np.full(5, 500.0))}}
    t = Table(dict(APS_ID=[1, 1], ZNUM=[0, 1], CLASS=["STAR", "STAR"], SUBCLASS=["G", "K"], Z=[0.0001, 0.0002], ZERR=[1e-5] * 2,
                   ZWARN=[0, 0], CHI2=[400.0, 420.0], DELTACHI2=[20.0, 0.0], NPIXELS=[100] * 2, NCOEFF=[5] * 2))
    monkeypatch.setattr(aps_rr, "_RR_SWAP_RULE", rule)
    out, n = aps_rr._apply_archetype_fallback(t, scan, dict(files=[]))
    assert n == 0 and out["CLASS"][0] == "STAR" and out["ZWARN"][0] & (1 << 20) and out["ZWARN"][0] & (1 << 16)
