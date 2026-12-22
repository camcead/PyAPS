"""FLAG_FR bitmask, opfmerge failed-grid handling and *_ERR_CAL for bad errors (aps_ferre 2.3, 2026-12-22).

No data needed: FERRE output files are written by hand in tmp_path.

Run with:
    cd <PYAPS_DIR> && pytest tests/test_ferre_flag_fr.py -v
"""
from __future__ import annotations

import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from PyAPS import aps_ferre as F
from PyAPS import aps_stellar_err_cal as EC
from PyAPS import aps_ifu_ferre

NAMES5 = F.FR_GRID_COLUMNS[5]                      # MH, ALPHA, MICRO, TEFF, LOGG (grid / .opf order)
# limits of m_rweave1 (MOS): [M/H] -5..1, [alpha/M] -1..1, log10 vmicro -0.30103..0.90309, Teff 3500..6000, logg 0..5
LIM1 = (np.array([-5.0, -1.0, -0.301029995663981, 3500.0, 0.0]),
        np.array([1.0, 1.0, 0.903089986991944, 6000.0, 5.0]))
MID5 = np.array([-0.5, 0.1, 0.3, 4750.0, 2.5])
ERR5 = np.array([0.02, 0.03, 0.02, 30.0, 0.05])
UNITS = {"wave": "Angstrom", "flux": "normalised"}


# --------------------------------------------------------------------------------------------------------------
# _flag_fr: every bit
# --------------------------------------------------------------------------------------------------------------
def test_clean_fit_has_no_bits():
    flag, bad = F._flag_fr(NAMES5, MID5, ERR5, 40.0, 0.1, limits=LIM1)
    assert flag == 0 and not any(bad.values()) and set(bad) == set(NAMES5)


@pytest.mark.parametrize("snr, lchi, merge_failed, want", [
    (40.0, -np.inf, False, 1),            # no valid pixel: FERRE lchi = -Infinity
    (40.0, -999.999, False, 1),           # FERRE fit status failed
    (40.0, -1000.0, False, 1),            # the same as written with 4 decimals
    (np.nan, 0.1, False, 1),              # no fitted pixel
    (40.0, 0.1, True, 1),                 # opfmerge: every grid failed
    (-0.5, -np.inf, False, 3),            # failed and no signal
    (-0.5, 0.1, False, 2),                # no signal only
    (0.0, 0.1, False, 2),
])
def test_fit_failed_and_no_signal(snr, lchi, merge_failed, want):
    flag, bad = F._flag_fr(NAMES5, MID5, ERR5, snr, lchi, limits=LIM1, merge_failed=merge_failed)
    assert flag == want
    assert all(bad.values()) == bool(want & F.FLAG_FR_FIT_FAILED)


@pytest.mark.parametrize("k, err", [(1, -1000.0), (2, np.nan), (3, 0.0), (0, 6.01), (4, 5.5)])
def test_bad_error(k, err):
    e = ERR5.copy()
    e[k] = err
    flag, bad = F._flag_fr(NAMES5, MID5, e, 40.0, 0.1, limits=LIM1)
    assert flag == F.FLAG_FR_ERR_BAD
    assert [n for n in NAMES5 if bad[n]] == [NAMES5[k]]


def test_error_range_test_needs_limits():
    e = ERR5.copy()
    e[0] = 7.0                                   # larger than the [M/H] range (6 dex), but no limits given
    assert F._flag_fr(NAMES5, MID5, e, 40.0, 0.1)[0] == 0
    e[0] = -1000.0                               # <= 0 is bad without limits too
    assert F._flag_fr(NAMES5, MID5, e, 40.0, 0.1)[0] == F.FLAG_FR_ERR_BAD


@pytest.mark.parametrize("k", range(5))
@pytest.mark.parametrize("side", ["lo", "hi"])
def test_edge_bit_per_parameter(k, side):
    lo, hi = LIM1
    rng = hi - lo
    for frac, edge in [(0.004, True), (0.006, False), (0.0, True)]:
        p = MID5.copy()
        p[k] = lo[k] + frac * rng[k] if side == "lo" else hi[k] - frac * rng[k]
        flag, _ = F._flag_fr(NAMES5, p, ERR5, 40.0, 0.1, limits=LIM1)
        assert flag == (F.FLAG_FR_EDGE[NAMES5[k]] if edge else 0), (k, side, frac)


def test_all_edges_and_values():
    assert list(F.FLAG_FR_EDGE.items()) == [("TEFF", 8), ("LOGG", 16), ("MH", 32), ("ALPHA", 64), ("MICRO", 128)]
    flag, _ = F._flag_fr(NAMES5, LIM1[0], ERR5, 40.0, 0.1, limits=LIM1)
    assert flag == 8 + 16 + 32 + 64 + 128


def test_wd_and_3d_grids():
    wd_lim = (np.array([6000.0, 7.0]), np.array([20000.0, 9.5]))
    assert F._flag_fr(F.FR_GRID_COLUMNS[2], [12000.0, 9.5], [100.0, 0.05], 20.0, 0.1, limits=wd_lim)[0] == 16
    n_lim = (np.array([-5.0, 3500.0, 0.0]), np.array([0.5, 6000.0, 5.0]))
    assert F._flag_fr(F.FR_GRID_COLUMNS[3], [0.5, 5000.0, 2.0], [0.05, 50.0, 0.1], 20.0, 0.1, limits=n_lim)[0] == 32
    with pytest.raises(ValueError):
        F._flag_fr(NAMES5, MID5, ERR5, 40.0, 0.1, limits=wd_lim)


def test_grid_limits_from_header():
    h = {"N_OF_DIM": "5", "LLIMITS": "-5.0 -1.0 -0.301029995663981 3500.0 0.0",
         "STEPS": "0.25 0.25 0.301029995663981 250.0 0.5", "N_P": "25 9 5 11 11"}
    lo, hi = F._grid_limits(h)
    np.testing.assert_allclose(lo, LIM1[0])
    np.testing.assert_allclose(hi, LIM1[1])
    with pytest.raises(ValueError):
        F._grid_limits(dict(h, N_P="25 9 5 11"))


def test_grid_limits_real_template_if_present():
    tdir = os.environ.get("PYAPS_TEMPLATES_DIR")
    hdr = os.path.join(tdir or "", "templates_FR", "m_rweave1-MOS_BLUEH11.hdr")
    if not tdir or not os.path.exists(hdr):
        pytest.skip("FERRE templates not available")
    h = F.head_synth(hdr)
    labels = [h[f"LABEL({i + 1})"].strip("'").strip() for i in range(int(h["N_OF_DIM"]))]
    assert labels == ["METALS", "O Mg Si S Ca Ti", "LOG10VDOP", "TEFF", "LOGG"]   # = FR_GRID_COLUMNS[5]
    lo, hi = F._grid_limits(h)
    np.testing.assert_allclose(lo, LIM1[0])
    np.testing.assert_allclose(hi, LIM1[1])


# --------------------------------------------------------------------------------------------------------------
# opfmerge: a failed grid never wins; objects whose grids all failed
# --------------------------------------------------------------------------------------------------------------
def _opf5(obj, params, errs, snr, lchi):
    vals = list(params) + list(errs) + [0.0, snr, lchi] + list(np.eye(5).ravel() * 1e-4)
    return f"{obj} " + " ".join("-Infinity" if v == -np.inf else f"{v:.4E}" for v in vals) + "\n"


def _write_grids(path, pixel, rows_by_grid, npix=4):
    for g, rows in rows_by_grid.items():
        with open(os.path.join(path, f"{pixel}.opf{g}"), "w") as fo, \
             open(os.path.join(path, f"{pixel}.mdl{g}"), "w") as fm, \
             open(os.path.join(path, f"{pixel}.nrd{g}"), "w") as fn:
            for obj, params, errs, snr, lchi in rows:
                fo.write(_opf5(obj, params, errs, snr, lchi))
                fm.write(" ".join([f"{float(g):.3f}"] * npix) + "\n")   # model line marks its grid
                fn.write(" ".join([f"{float(g) + 0.5:.3f}"] * npix) + "\n")


def _merge(tmp_path, keep_failed):
    pixel = "p"
    p_ok = [-0.5, 0.1, 0.3, 7000.0, 3.5]
    rows = {
        "1": [("101", MID5, ERR5, 40.0, -np.inf),          # grid 1 failed: old code chose it (-inf < anything)
              ("102", MID5, ERR5, 40.0, 0.20),
              ("103", MID5, -1000 * np.ones(5), 0.0, -np.inf)],
        "2": [("101", p_ok, ERR5, 40.0, 0.10),
              ("102", p_ok, ERR5, 40.0, 0.30),
              ("103", p_ok, -1000 * np.ones(5), 0.0, -999.999)],
    }
    _write_grids(str(tmp_path), pixel, rows)
    res = F.opfmerge(pixel, ["1", "2"], grid_prefix="m", path=str(tmp_path), min_grids_required=2,
                     wait_time=0, max_wait=1, cooldown=0, keep_failed=keep_failed)
    opf = open(tmp_path / f"{pixel}.opf").read().splitlines()
    mdl = open(tmp_path / f"{pixel}.mdl").read().splitlines()
    nrd = open(tmp_path / f"{pixel}.nrd").read().splitlines()
    grd = open(tmp_path / f"{pixel}.grd").read().splitlines()
    return res, opf, mdl, nrd, grd, rows


def test_opfmerge_failed_grid_never_wins(tmp_path):
    res, opf, mdl, nrd, grd, rows = _merge(tmp_path, keep_failed=False)
    assert res["success"] and dict(res["chosen_grid"]) == {"101": "2", "102": "1"}
    assert opf == [_opf5(*rows["2"][0]).rstrip("\n"), _opf5(*rows["1"][1]).rstrip("\n")]
    assert [l.split()[0] for l in mdl] == ["2.000", "1.000"] and [l.split()[0] for l in nrd] == ["2.500", "1.500"]
    assert grd == ["101 2", "102 1"]                    # 103 (every grid failed) skipped, as before (IFU)


def test_opfmerge_keep_failed(tmp_path):
    res, opf, mdl, nrd, grd, rows = _merge(tmp_path, keep_failed=True)
    assert dict(res["chosen_grid"]) == {"101": "2", "102": "1", "103": "0"}
    assert len(opf) == len(mdl) == len(nrd) == 3       # rows stay aligned
    assert opf[2] == _opf5(*rows["1"][2]).rstrip("\n") and mdl[2].split()[0] == "1.000"
    assert grd == ["101 2", "102 1", "103 0"]


def test_ifu_bin_with_all_grids_failed_gets_no_result(tmp_path):
    pixel = "bin0001"
    bad = -1000 * np.ones(5)
    _write_grids(str(tmp_path), pixel, {"1": [("1", MID5, bad, 0.0, -np.inf)], "2": [("1", MID5, bad, 0.0, -np.inf)]})
    F.opfmerge(pixel, ["1", "2"], grid_prefix="m", path=str(tmp_path), min_grids_required=2,
               wait_time=0, max_wait=1, cooldown=0)          # IFU call: default keep_failed=False
    assert aps_ifu_ferre.parse_ferre_output_ifu(str(tmp_path), pixel, 1, "m") is None
    # a bin with one good grid gets that grid's values
    _write_grids(str(tmp_path), pixel, {"1": [("1", MID5, bad, 0.0, -np.inf)],
                                        "2": [("1", [-0.5, 0.1, 0.3, 7000.0, 3.5], ERR5, 40.0, 0.1)]})
    F.opfmerge(pixel, ["1", "2"], grid_prefix="m", path=str(tmp_path), min_grids_required=2,
               wait_time=0, max_wait=1, cooldown=0)
    r = aps_ifu_ferre.parse_ferre_output_ifu(str(tmp_path), pixel, 1, "m")
    assert r["TEFF_FERRE"] == 7000.0 and r["SNR_FERRE"] == 40.0


# --------------------------------------------------------------------------------------------------------------
# ferre_outdict end to end on a hand-made merged work directory
# --------------------------------------------------------------------------------------------------------------
def _outdict(tmp_path):
    pixel, npix = "p", 6
    rows = [("11", MID5, ERR5, 40.0, 0.1),                                    # clean
            ("12", [-0.5, 1.0, 0.3, 4750.0, 5.0], ERR5, 40.0, 0.1),           # ALPHA and LOGG at the upper limit
            ("13", MID5, [0.02, -1000.0, -1000.0, 30.0, 0.05], 40.0, 0.1),     # two errors not computed
            ("14", [-2.0, 0.0, 0.30103, 4750.0, 2.5], -1000 * np.ones(5), 0.0, -np.inf)]   # no valid pixel
    with open(tmp_path / f"{pixel}.opf", "w") as f:
        for r in rows:
            f.write(_opf5(*r))
    for ext in ("mdl", "nrd", "frd", "err", "wav", ""):
        name = tmp_path / (f"{pixel}.{ext}" if ext else f"{pixel}-BLUEH11.wav")
        np.savetxt(name, np.tile(np.linspace(5000.0, 5005.0, npix), (len(rows), 1)))
    info = {int(r[0]): {"CNAME": f"C{r[0]}", "TARGID": f"T{r[0]}"} for r in rows}
    stats = {int(r[0]): {"snr": s, "n_all": npix, "n_pos": npix, "n_fitpos": npix}
             for r, s in zip(rows, [40.0, 40.0, 40.0, np.nan])}
    chosen = {"11": "1", "12": "1", "13": "1", "14": "0"}
    return F.ferre_outdict(pixel, info, ["BLUEH11"], grid_prefix="m", path=str(tmp_path), fit_stats_by_id=stats,
                           chosen_grid=chosen, grid_limits={"1": LIM1})


def test_ferre_outdict_flags_and_failed_row(tmp_path):
    t = _outdict(tmp_path)
    assert list(t["FLAG_FR"]) == [0, 16 + 64, 4, 1]
    assert t["FLAG_FR"].dtype.kind == "i" and t["FLAG_FR"].dtype.itemsize == 8
    np.testing.assert_array_equal(t["_ERR_BAD"][2], [False, False, False, True, True])   # FR_PARAMS order
    assert t["TEFF"][0] == 4750.0 and t["ALPHA"][0] == pytest.approx(0.1)       # columns from the right cells
    failed = t[3]
    for p in F.FR_PARAMS:
        assert np.isnan(failed[p]) and np.isnan(failed[p + "_ERR"])
    assert np.isnan(failed["CHISQ_TOT"]) and np.isnan(failed["COVAR"]).all() and np.isnan(failed["SNR_FR"])
    assert np.isfinite(t["CHISQ_TOT"][:3]).all() and np.isfinite(t["COVAR"][0]).all()


def test_ferre_outdict_without_grid_info(tmp_path):
    """Without chosen_grid / grid_limits / fit statistics: only bits 1, 2 and 4 (<= 0 / not finite)."""
    t = _outdict(tmp_path)
    t2 = F.ferre_outdict("p", {i: {"CNAME": "", "TARGID": ""} for i in (11, 12, 13, 14)}, ["BLUEH11"],
                         grid_prefix="m", path=str(tmp_path))
    assert list(t2["FLAG_FR"]) == [0, 0, 4, 3]           # FERRE's own SNR of the failed row is 0: bit 2 too
    assert len(t) == len(t2)


# --------------------------------------------------------------------------------------------------------------
# ferre_write_fits: FLAG_FR as written, internal column dropped, *_ERR_CAL NaN for bad errors
# --------------------------------------------------------------------------------------------------------------
def test_ferre_write_fits_flag_and_err_cal(tmp_path, monkeypatch):
    monkeypatch.setattr(EC, "setup_key", lambda infiles: "blue1")
    t = _outdict(tmp_path)
    p, s = tmp_path / "fr.fits", tmp_path / "fr_spec.fits"
    F.ferre_write_fits(t, ["stack_3097460.fit", "stack_3097461.fit"], ["BLUEH11"], False, UNITS, str(p),
                       spec_file=str(s), err_cal=EC.prepare("ferre"))
    with fits.open(p) as h:
        hdr, d = h[1].header, Table(h[1].data)
        tform = {hdr[f"TTYPE{i}"]: hdr[f"TFORM{i}"] for i in range(1, hdr["TFIELDS"] + 1)}
    assert tform["FLAG_FR"] == "K" and "_ERR_BAD" not in d.colnames
    assert list(d["FLAG_FR"]) == [0, 80, 4, 1]
    assert any("FLAG_FR bits" in str(c) for c in hdr.get("COMMENT", []))
    assert np.isfinite([d[c][2] for c in ("TEFF_ERR_CAL", "LOGG_ERR_CAL", "MH_ERR_CAL")]).all()
    assert np.isnan(d["ALPHA_ERR_CAL"][2]) and np.isnan(d["MICRO_ERR_CAL"][2])   # -1000 -> NaN, not a big number
    assert np.isfinite([d[c][0] for c in ("TEFF_ERR_CAL", "ALPHA_ERR_CAL", "MICRO_ERR_CAL")]).all()
    assert np.isnan(d["TEFF_ERR_CAL"][3])
    with fits.open(s) as h:
        assert "_ERR_BAD" not in h[1].columns.names and "FLAG_FR" not in h[1].columns.names


def test_err_cal_bad_error_rules():
    ec = EC.prepare("ferre", "constant_f_floor")
    t = Table()
    for c, e, _ in EC.PRODUCTS["ferre"]["columns"]:
        t[c] = np.zeros(3)
        t[e] = np.array([0.05, -1000.0, 7.0])
    t["SNR_FR"] = np.full(3, 50.0)
    cols, _ = EC.calibrate(t, ec, "blue1", 1)
    assert np.isfinite(cols["TEFF_ERR_CAL"][[0, 2]]).all() and np.isnan(cols["TEFF_ERR_CAL"][1])
    bad = {"MH": np.array([False, False, True])}                   # e.g. larger than the grid range
    cols, _ = EC.calibrate(t, ec, "blue1", 1, bad_err=bad)
    assert np.isnan(cols["MH_ERR_CAL"][2]) and np.isfinite(cols["TEFF_ERR_CAL"][2])


def test_rvs_err_cal_unchanged_for_negative_error():
    ec = EC.prepare("rvs", "constant_f_floor")
    t = Table()
    for c, e, _ in EC.PRODUCTS["rvs"]["columns"]:
        t[c] = np.zeros(2)
        t[e] = np.array([0.5, -1.0])
    t["SNR_RVS"] = np.full(2, 50.0)
    t["RVS_WARN"] = np.zeros(2, dtype=int)
    cols, _ = EC.calibrate(t, ec, "blue1", 1)
    assert np.isfinite(cols["VRAD_ERR_CAL"]).all()
