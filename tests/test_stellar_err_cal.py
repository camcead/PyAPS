"""Calibrated FERRE and RVSpecFit errors (aps_stellar_err_cal, configs/err_cal JSON; aps_ferre 2.2, aps_rvs 2.1, 2026-11-30).

No data needed: the L1 header lookup is replaced by a stub where a setup is needed.

Run with:
    cd <PYAPS_DIR> && pytest tests/test_stellar_err_cal.py -v
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from PyAPS import aps_stellar_err_cal as EC
from PyAPS import aps_ferre, aps_rvs

UNITS = {"wave": "Angstrom", "flux": "normalised"}
JSON = "fr_rvs_err_cal_v001.json"
LABEL = "v001"
FR_COLS = [c for c, _, _ in EC.PRODUCTS["ferre"]["columns"]]
RV_COLS = [c for c, _, _ in EC.PRODUCTS["rvs"]["columns"]]


# --------------------------------------------------------------------------------------------------------------
# formulas, config and coefficient files
# --------------------------------------------------------------------------------------------------------------
def test_formulas():
    e, s = np.array([1.0, 2.0, 0.5]), np.array([10.0, 100.0, 4.0])
    np.testing.assert_allclose(EC.sigma("constant_f_floor", [2.0, 0.3], e, s), np.sqrt((2 * e) ** 2 + 0.3 ** 2))
    f = 1.5 * s / np.sqrt(s ** 2 + 20.0 ** 2)
    np.testing.assert_allclose(EC.sigma("fsnr_floor", [1.5, 20.0, 0.3], e, s), np.sqrt((f * e) ** 2 + 0.3 ** 2))
    # S0 = 0: the same as constant f + floor with f = f_inf
    np.testing.assert_allclose(EC.sigma("fsnr_floor", [2.0, 0.0, 0.3], e, s),
                               EC.sigma("constant_f_floor", [2.0, 0.3], e, s))
    np.testing.assert_allclose(EC.sigma("snr_minimum", [1.2, 0.1, 3.0, 0.05, 0.2], e, s),
                               np.maximum(1.2 * e + 0.1, 3.0 * np.exp(-0.05 * s) + 0.2))
    with pytest.raises(ValueError):
        EC.sigma("other", [1.0], e, s)


def test_shipped_config_defaults():
    for product in ("ferre", "rvs"):
        ec = EC.prepare(product)
        assert (ec.method, ec.file, ec.version, ec.missing) == ("fsnr_floor", JSON, LABEL, [])


@pytest.mark.parametrize("product", ["ferre", "rvs"])
@pytest.mark.parametrize("method", EC.METHODS)
def test_shipped_json_has_three_setups_by_five_columns(product, method):
    ec = EC.prepare(product, method)
    assert ec.setups == {"blue1", "blue2", "lr"}
    cols = FR_COLS if product == "ferre" else RV_COLS
    assert set(ec.coefs) == {(s, c) for s in ("blue1", "blue2", "lr") for c in cols}
    assert all(len(t) == len(EC.COEFS[method]) for t in ec.coefs.values())


def _doc(cols=None, label="test-1"):
    """A small JSON in the format of aps_error_calibration: one setup (lr), FERRE, fsnr_floor only."""
    cols = FR_COLS if cols is None else cols
    entry = lambda: {"methods": {"fsnr_floor": {"coef": {"f_inf": 2.0, "S0": 10.0, "s": 0.01},
                                                "coef_err": {"f_inf": 0.1, "S0": 1.0, "s": 0.001}}}}
    return {"label": label, "methods": {"fsnr_floor": {"coefficients": ["f_inf", "S0", "s"]}},
            "coefficients": {"ferre": {"lr": {c: entry() for c in cols}}}}


def _config(tmp_path, doc):
    (tmp_path / "cal.json").write_text(json.dumps(doc))
    y = tmp_path / "err_cal.yaml"
    y.write_text("coefficients: cal.json\nferre:\n  default_method: fsnr_floor\nrvs:\n  default_method: fsnr_floor\n")
    return str(y)


def test_none_and_bad_method(tmp_path):
    ec = EC.prepare("ferre", "none")
    assert (ec.method, ec.file, ec.version, ec.coefs) == ("none", "none", "none", {})
    with pytest.raises(ValueError):
        EC.prepare("ferre", "linear")
    ec = EC.prepare("ferre", config_path=_config(tmp_path, _doc()))
    assert (ec.file, ec.version, ec.setups) == ("cal.json", "test-1", {"lr"})
    with pytest.raises(ValueError, match="label"):
        EC.prepare("ferre", config_path=_config(tmp_path, _doc(label="")))
    bad = _doc()
    bad["coefficients"]["ferre"]["lr"]["FEH"] = bad["coefficients"]["ferre"]["lr"].pop("MH")
    with pytest.raises(ValueError, match="unknown columns"):
        EC.prepare("ferre", config_path=_config(tmp_path, bad))
    with pytest.raises(ValueError, match="coefficients"):       # declared coefficient names must match the formula
        d = _doc()
        d["methods"]["fsnr_floor"]["coefficients"] = ["S0", "f_inf", "s"]
        EC.prepare("ferre", config_path=_config(tmp_path, d))


def test_missing_entry_gives_nan_for_that_column_only(tmp_path, capsys):
    ec = EC.prepare("ferre", config_path=_config(tmp_path, _doc(cols=["TEFF", "LOGG", "MH", "ALPHA"])))
    assert ec.missing == [("lr", "MICRO")] and "WARNING" in capsys.readouterr().out
    cols, flag = EC.calibrate(_fr_table(), ec, "lr", 1)
    assert np.isnan(cols["MICRO_ERR_CAL"]).all() and np.isfinite(cols["TEFF_ERR_CAL"][:2]).all()
    assert list(flag) == [0, 1, 0, 0, 0]


def test_shipped_json_is_complete_and_full_precision():
    path = os.path.join(os.path.dirname(EC.default_config_path()), JSON)
    doc = json.load(open(path))
    assert doc["label"] == LABEL
    for product, cols in (("ferre", FR_COLS), ("rvs", RV_COLS)):
        assert set(doc["coefficients"][product]) == {"blue1", "blue2", "lr"}
        for s in doc["coefficients"][product].values():
            assert list(s) == cols
            assert set(s[cols[0]]["methods"]) == set(EC.METHODS)


def test_setup_keys(monkeypatch):
    def fake(res, cams):
        return lambda infiles: {"res_mode": [res] * len(cams), "camera": cams}
    for res, cams, key in [("LR", ["BLUE", "RED"], "lr"), ("HR", ["BLUE", "RED"], "blue1"),
                           ("HR", ["GREEN", "RED"], "blue2"), ("LR", ["BLUE"], "lr_blue"), ("LR", ["RED"], "lr_red"),
                           ("HR", ["BLUE"], "hr_blue1"), ("HR", ["GREEN"], "hr_blue2"), ("HR", ["RED"], "hr_red")]:
        monkeypatch.setattr(EC, "l1_fileinfo", fake(res, cams))
        assert EC.setup_key(["a.fit"] * len(cams)) == key


def test_stacking_level():
    assert EC.stacking_level(["/x/stack_3097460.fit", "/x/stack_3097461.fit"]) == 1
    assert EC.stacking_level(["/x/single_3097460.fit"]) == 0
    assert EC.stacking_level(["/x/superstack_1.fit"]) == 3


# --------------------------------------------------------------------------------------------------------------
# rules for the rows and flags
# --------------------------------------------------------------------------------------------------------------
def _fr_table():
    """Rows: 0 normal, 1 S/N 120, 2 S/N 5 (not > 5), 3 3-D fit (no ALPHA/MICRO errors), 4 S/N NaN."""
    t = Table()
    for c, err, _ in EC.PRODUCTS["ferre"]["columns"]:
        t[c] = np.full(5, 1.0)
        t[err] = np.array([30.0, 5.0, 30.0, 30.0, 30.0]) if c == "TEFF" else np.full(5, 0.05)
    t["ALPHA_ERR"][3] = np.nan
    t["MICRO_ERR"][3] = np.nan
    t["SNR_FR"] = [20.0, 120.0, 5.0, 20.0, np.nan]
    return t


def _rv_table():
    """Rows: 0 normal, 1 RVS_WARN 16, 2 S/N 3, 3 S/N 150 and RVS_WARN 1."""
    t = Table()
    for c, err, _ in EC.PRODUCTS["rvs"]["columns"]:
        t[c] = np.full(4, 1.0)
        t[err] = np.full(4, 0.2)
    t["SNR_RVS"] = [20.0, 20.0, 3.0, 150.0]
    t["RVS_WARN"] = [0, 16, 0, 1]
    return t


def test_ferre_rows_and_flags():
    ec = EC.prepare("ferre", "constant_f_floor")
    t = _fr_table()
    cols, flag = EC.calibrate(t, ec, "lr", 1)
    f, s = ec.coefs[("lr", "TEFF")]
    np.testing.assert_allclose(cols["TEFF_ERR_CAL"][:2], np.sqrt((f * np.array([30.0, 5.0])) ** 2 + s ** 2))
    for cal in cols.values():
        assert np.isfinite(cal[:2]).all() and np.isnan(cal[2:]).all()
    assert list(flag) == [0, 1, 0, 0, 0]                 # 1 = S/N > 100; bit 8 never in FERRE


def test_rvs_rows_and_flags():
    ec = EC.prepare("rvs", "fsnr_floor")
    t = _rv_table()
    cols, flag = EC.calibrate(t, ec, "blue2", 1)
    th = ec.coefs[("blue2", "VRAD")]
    np.testing.assert_allclose(cols["VRAD_ERR_CAL"][[0, 1, 3]],
                               EC.sigma("fsnr_floor", th, np.full(3, 0.2), np.array([20.0, 20.0, 150.0])))
    assert np.isnan(cols["VRAD_ERR_CAL"][2])
    assert list(flag) == [0, 8, 0, 1 | 8]


def test_level_and_setup_rules():
    ec = EC.prepare("ferre", "fsnr_floor")
    t = _fr_table()
    for setup, level, want in [("lr", 0, 0), ("lr", 3, 4), ("lr", 4, 4), ("lr_blue", 1, 2), (None, 1, 2),
                               ("lr_blue", 3, 6), ("lr_blue", 0, 0)]:
        cols, flag = EC.calibrate(t, ec, setup, level)
        assert all(np.isnan(c).all() for c in cols.values()), (setup, level)
        assert set(flag) == {want}, (setup, level)


def test_none_method_gives_nan_and_zero_flags():
    t = _fr_table()
    EC.apply(t, EC.prepare("ferre", "none"), ["stack_1.fit"])
    assert all(np.isnan(t[c]).all() for _, _, c in EC.PRODUCTS["ferre"]["columns"])
    assert set(t["ERR_CAL_FLAG_FR"]) == {0}
    assert [t.meta[k][0] for k in ("ECALMFR", "ECALFFR", "ECALVFR")] == ["none", "none", "none"]


# --------------------------------------------------------------------------------------------------------------
# writers: new columns in FR_TABLE / RVS_TABLE only, existing columns and cards unchanged
# --------------------------------------------------------------------------------------------------------------
def _fr_outdict(n=3):
    t = Table()
    t["APS_ID"] = np.arange(1, n + 1)
    t["TARGID"] = [f"T{i}" for i in range(n)]
    t["CNAME"] = [f"WVE_{i:08d}" for i in range(n)]
    for k, c in enumerate(["TEFF", "TEFF_ERR", "LOGG", "LOGG_ERR", "MH", "MH_ERR", "ALPHA", "ALPHA_ERR", "MICRO",
                           "MICRO_ERR"]):
        t[c] = np.full(n, 0.1 * (k + 1), dtype=np.float32)
        t[c].unit = "K" if c.startswith("TEFF") else "dex"
    t["COVAR"] = np.zeros((n, 5, 5))
    t["ELEM"] = np.full((n, 2), np.nan)
    t["ELEM_ERR"] = np.full((n, 2), np.nan)
    t["SNR_FR"] = np.array([30.0, 150.0, 4.0])[:n]
    t["CHISQ_TOT"] = np.full(n, 1.2)
    t["FLAG_FR"] = np.ones(n, dtype=int)
    for c in ("LAMBDA_FR_B", "FLUX_FR_B", "ERROR_FR_B", "MODEL_FR_B"):
        t[c] = np.tile(np.linspace(4000.0, 4010.0, 8), (n, 1))
    return t


def _hdus(path):
    with fits.open(path) as h:
        return h[1].header.copy(), Table(h[1].data)


def test_ferre_write_fits(tmp_path, monkeypatch):
    monkeypatch.setattr(EC, "setup_key", lambda infiles: "lr")
    infiles = ["stack_3097460.fit", "stack_3097461.fit"]
    ref_p, ref_s = tmp_path / "ref.fits", tmp_path / "ref_spec.fits"
    new_p, new_s = tmp_path / "new.fits", tmp_path / "new_spec.fits"
    aps_ferre.ferre_write_fits(_fr_outdict(), infiles, ["BLUE"], False, UNITS, str(ref_p), spec_file=str(ref_s))
    aps_ferre.ferre_write_fits(_fr_outdict(), infiles, ["BLUE"], False, UNITS, str(new_p), spec_file=str(new_s),
                               err_cal=EC.prepare("ferre"))
    h0, t0 = _hdus(ref_p)
    h1, t1 = _hdus(new_p)
    new = [c for _, _, c in EC.PRODUCTS["ferre"]["columns"]] + ["ERR_CAL_FLAG_FR"]
    assert t1.colnames == t0.colnames + new                         # appended; existing order unchanged
    for c in t0.colnames:
        np.testing.assert_array_equal(np.asarray(t1[c]), np.asarray(t0[c]))
    for k in h0:                                                     # every existing card unchanged
        if not k.startswith(("TTYPE", "TFORM", "TUNIT", "TDIM", "NAXIS", "TFIELDS")):
            assert h1[k] == h0[k], k
    assert (h1["ECALMFR"], h1["ECALFFR"], h1["ECALVFR"]) == ("fsnr_floor", JSON, LABEL)
    assert t1["TEFF_ERR_CAL"].dtype == t1["TEFF_ERR"].dtype
    assert (t1["ERR_CAL_FLAG_FR"].dtype.kind, t1["ERR_CAL_FLAG_FR"].dtype.itemsize) == ("i", 2)   # int16 (FITS: >i2)
    assert np.isfinite(t1["TEFF_ERR_CAL"][:2]).all() and np.isnan(t1["TEFF_ERR_CAL"][2])
    assert list(t1["ERR_CAL_FLAG_FR"]) == [0, 1, 0]
    # FR_SPEC unchanged
    hs0, ts0 = _hdus(ref_s)
    hs1, ts1 = _hdus(new_s)
    assert ts1.colnames == ts0.colnames and not any("ERR_CAL" in c for c in ts1.colnames)
    assert "ECALMFR" not in hs1


def test_ferre_write_fits_default_has_no_calibration(tmp_path):
    p = tmp_path / "f.fits"
    aps_ferre.ferre_write_fits(_fr_outdict(), ["stack_1.fit"], ["BLUE"], False, UNITS, str(p))
    h, t = _hdus(p)
    assert not any("ERR_CAL" in c for c in t.colnames) and "ECALMFR" not in h


def _rvs_tabs(n=3):
    t = Table()
    t["APS_ID"] = np.arange(1, n + 1)
    t["TARGID"] = [f"T{i}" for i in range(n)]
    t["CNAME"] = [f"WVE_{i:08d}" for i in range(n)]
    for c in ['VRAD', 'VRAD_ERR', 'VRAD_CCF', 'SKEWNESS_RVS', 'KURTOSIS_RVS', 'LOGG_RVS', 'TEFF_RVS', 'VSINI_RVS',
              'FEH_RVS', 'ALPHA_RVS', 'LOGG_ERR_RVS', 'TEFF_ERR_RVS', 'FEH_ERR_RVS', 'ALPHA_ERR_RVS', 'CHISQ_TOT_RVS',
              'DELTA_CHISQ']:
        t[c] = np.full(n, 0.5)
    t["SNR_RVS"] = np.array([30.0, 30.0, 2.0])[:n]
    t["RVS_WARN"] = np.array([0, 16, 0])[:n]
    t["FLUX_B"] = np.ones((n, 8))
    return t


def test_rvs_write_fits(tmp_path, monkeypatch):
    monkeypatch.setattr(EC, "setup_key", lambda infiles: "blue1")
    infiles = ["stack_3097460.fit", "stack_3097461.fit"]
    ref_p, ref_s = tmp_path / "ref.fits", tmp_path / "ref_spec.fits"
    new_p, new_s = tmp_path / "new.fits", tmp_path / "new_spec.fits"
    aps_rvs.rvs_write_fits(_rvs_tabs(), infiles, str(ref_p), spec_fits=str(ref_s))
    aps_rvs.rvs_write_fits(_rvs_tabs(), infiles, str(new_p), spec_fits=str(new_s), err_cal=EC.prepare("rvs"))
    h0, t0 = _hdus(ref_p)
    h1, t1 = _hdus(new_p)
    new = [c for _, _, c in EC.PRODUCTS["rvs"]["columns"]] + ["ERR_CAL_FLAG_RVS"]
    assert t1.colnames == t0.colnames + new
    for c in t0.colnames:
        np.testing.assert_array_equal(np.asarray(t1[c]), np.asarray(t0[c]))
    assert (h1["ECALMRV"], h1["ECALFRV"], h1["ECALVRV"]) == ("fsnr_floor", JSON, LABEL)
    assert list(t1["ERR_CAL_FLAG_RVS"]) == [0, 8, 0]
    assert np.isfinite(t1["VRAD_ERR_CAL"][:2]).all() and np.isnan(t1["VRAD_ERR_CAL"][2])
    hs1, ts1 = _hdus(new_s)
    _, ts0 = _hdus(ref_s)
    assert ts1.colnames == ts0.colnames and "ECALMRV" not in hs1


def test_cli_options_exist():
    import inspect
    assert "--err_cal_method_fr" in inspect.getsource(aps_ferre.ferre_weave)
    assert "--err_cal_method_rvs" in inspect.getsource(aps_rvs.rvsweave)
    assert os.path.isfile(EC.default_config_path())
