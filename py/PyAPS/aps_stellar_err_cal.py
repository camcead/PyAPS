"""Calibrated errors of the FERRE and RVSpecFit parameters (``*_ERR_CAL`` columns).

The pipeline errors of FERRE (``<P>_ERR``) and RVSpecFit (``VRAD_ERR``, ``<P>_ERR_RVS``) are rescaled with one of
three error models, calibrated on stars observed in two or more different OBs (stacked spectra of the same star):

    constant_f_floor   sigma = sqrt((f e)^2 + s^2)
    fsnr_floor         sigma = sqrt((f_inf S / sqrt(S^2 + S0^2) e)^2 + s^2)
    snr_minimum        sigma = max(a e + b, c1 exp(-c2 S) + c3)

e = pipeline error of the row, S = its S/N (``SNR_FR`` or ``SNR_RVS``). The coefficients are given per setup
(``blue1`` = HR BLUE1+RED, ``blue2`` = HR BLUE2+RED, ``lr`` = LR BLUE+RED) and column in the JSON written by the
standalone error calibration (aps_error_calibration;
``coefficients.<product>.<setup>.<column>.methods.<method>.coef``), kept in ``configs/err_cal/`` as
``fr_rvs_err_cal_v<NNN>.json``;
``configs/err_cal/err_cal.yaml`` names the JSON and sets the default method per product. The JSON's file name and its
``label`` (the version of the calibration) are written to the header.

Which rows get a value
    rows of single-OB stacks (stacking level 1) with S/N > 5; for FERRE only 5-D fits (finite ALPHA_ERR and
    MICRO_ERR). Single exposures, S/N <= 5 and non-5-D FERRE rows get NaN without a flag.
    FERRE only: a column is also NaN where its pipeline error is bad: not finite or <= 0 (FERRE writes -1000 when
    it cannot compute an error), or marked bad by aps_ferre (``bad_err``; also errors larger than the grid range,
    the FLAG_FR bit 4 rule). The rest of the row is calibrated as usual.

Flag column (``ERR_CAL_FLAG_FR`` / ``ERR_CAL_FLAG_RVS``, int16 bitmask)
    1  S/N > 100 (the row has a value)
    2  setup without coefficients in the JSON, e.g. single-arm OBs (NaN)
    4  super product, stacking level 3/4 (NaN)
    8  RVS only: RVS_WARN != 0, the fit is outside the calibrated sample (the row has a value)

Header keywords (written whenever the calibration step runs, also with method ``none``)
    ECALMFR / ECALMRV  method,  ECALFFR / ECALFRV  coefficient file,  ECALVFR / ECALVRV  coefficient version.

Use: ``ec = prepare("ferre", method)`` once at the start of a run (reads and checks the config, so a bad config stops
the run before any fitting), then ``apply(table, ec, infiles)`` on the output table before it is written.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import yaml

from PyAPS.aps_utils import get_pyaps_repo_root, l1_fileinfo, stack_level

METHODS = ("constant_f_floor", "fsnr_floor", "snr_minimum")
NONE = "none"
CHOICES = METHODS + (NONE,)
COEFS = {"constant_f_floor": ["f", "s"], "fsnr_floor": ["f_inf", "S0", "s"],
         "snr_minimum": ["a", "b", "c1", "c2", "c3"]}

# (value column, pipeline error column, calibrated error column)
PRODUCTS = {
    "ferre": {
        "columns": [("TEFF", "TEFF_ERR", "TEFF_ERR_CAL"), ("LOGG", "LOGG_ERR", "LOGG_ERR_CAL"),
                    ("MH", "MH_ERR", "MH_ERR_CAL"), ("ALPHA", "ALPHA_ERR", "ALPHA_ERR_CAL"),
                    ("MICRO", "MICRO_ERR", "MICRO_ERR_CAL")],
        "snr": "SNR_FR", "flag": "ERR_CAL_FLAG_FR", "keys": ("ECALMFR", "ECALFFR", "ECALVFR"), "label": "FERRE"},
    "rvs": {
        "columns": [("VRAD", "VRAD_ERR", "VRAD_ERR_CAL"), ("TEFF_RVS", "TEFF_ERR_RVS", "TEFF_ERR_CAL_RVS"),
                    ("LOGG_RVS", "LOGG_ERR_RVS", "LOGG_ERR_CAL_RVS"), ("FEH_RVS", "FEH_ERR_RVS", "FEH_ERR_CAL_RVS"),
                    ("ALPHA_RVS", "ALPHA_ERR_RVS", "ALPHA_ERR_CAL_RVS")],
        "snr": "SNR_RVS", "flag": "ERR_CAL_FLAG_RVS", "keys": ("ECALMRV", "ECALFRV", "ECALVRV"),
        "label": "RVSpecFit"},
}

FLAG_HIGH_SNR = 1
FLAG_NO_SETUP = 2
FLAG_SUPER = 4
FLAG_RVS_WARN = 8
SNR_MIN = 5.0      # rows with S/N <= SNR_MIN get NaN
SNR_HIGH = 100.0   # rows with S/N > SNR_HIGH get flag 1

# (resolution mode, cameras from l1_fileinfo) -> setup key; GREEN = blue camera with the HighRes2 VPH (BLUE2)
SETUP_KEYS = {
    ("LR", frozenset({"BLUE", "RED"})): "lr",
    ("HR", frozenset({"BLUE", "RED"})): "blue1",
    ("HR", frozenset({"GREEN", "RED"})): "blue2",
    ("LR", frozenset({"BLUE"})): "lr_blue",
    ("LR", frozenset({"RED"})): "lr_red",
    ("HR", frozenset({"BLUE"})): "hr_blue1",
    ("HR", frozenset({"GREEN"})): "hr_blue2",
    ("HR", frozenset({"RED"})): "hr_red",
}


@dataclass
class ErrCal:
    """The calibration of one product for one run (from prepare())."""
    product: str
    method: str
    file: str = NONE
    version: str = NONE
    coefs: dict = field(default_factory=dict)     # (setup, column) -> np.ndarray of the coefficients
    missing: list = field(default_factory=list)   # (setup, column) of a setup in the JSON without coefficients

    @property
    def setups(self):
        return {s for s, _ in self.coefs}


def default_config_path() -> str:
    return os.path.join(get_pyaps_repo_root(), "configs", "err_cal", "err_cal.yaml")


def sigma(method: str, theta, e, snr):
    """Calibrated error for the coefficients theta (in the order of COEFS[method])."""
    e = np.asarray(e, float)
    snr = np.asarray(snr, float)
    if method == "constant_f_floor":
        return np.sqrt((theta[0] * e) ** 2 + theta[1] ** 2)
    if method == "fsnr_floor":
        return np.sqrt((theta[0] * snr / np.sqrt(snr ** 2 + theta[1] ** 2) * e) ** 2 + theta[2] ** 2)
    if method == "snr_minimum":
        return np.maximum(theta[0] * e + theta[1], theta[2] * np.exp(-theta[3] * snr) + theta[4])
    raise ValueError(f"unknown error calibration method {method!r}")


def read_coefficients(path: str, product: str, method: str):
    """Coefficients of one product and method from an error-calibration JSON (format of aps_error_calibration).
    Returns (label, {(setup, column): coefficients}, [(setup, column) missing in a setup that has coefficients])."""
    with open(path) as fh:
        doc = json.load(fh)
    label = doc.get("label")
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"{path}: no 'label' (the version of the calibration)")
    names = COEFS[method]
    declared = (doc.get("methods") or {}).get(method, {}).get("coefficients")
    if declared is not None and list(declared) != names:
        raise ValueError(f"{path}: method {method} has coefficients {declared}, expected {names}")
    columns = [c for c, _, _ in PRODUCTS[product]["columns"]]
    blocks = (doc.get("coefficients") or {}).get(product) or {}
    out, missing = {}, []
    for setup, cols in blocks.items():
        unknown = sorted(set(cols) - set(columns))
        if unknown:
            raise ValueError(f"{path}: {product} setup {setup!r}: unknown columns {unknown} (expected {columns})")
        for col in columns:
            m = ((cols.get(col) or {}).get("methods") or {}).get(method)
            if m is None:
                missing.append((setup, col))
                continue
            try:
                theta = np.array([float(m["coef"][n]) for n in names])
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"{path}: {product} {setup} {col} {method}: bad coefficients ({e})")
            if not np.all(np.isfinite(theta)):
                raise ValueError(f"{path}: {product} {setup} {col} {method}: non-finite coefficient")
            out[(setup, col)] = theta
    return label.strip(), out, missing


def prepare(product: str, method: str | None = None, config_path: str | None = None) -> ErrCal:
    """Read and check the calibration of one product. method None = default_method of the config; 'none' = no
    calibration (NaN columns, flags 0, keywords 'none'). Raises ValueError/OSError on a bad config, so call it at the
    start of a run."""
    if product not in PRODUCTS:
        raise ValueError(f"unknown product {product!r}")
    if method is not None and str(method).lower() == NONE:
        return ErrCal(product, NONE)
    config_path = config_path or default_config_path()
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh) or {}
    pc = cfg.get(product)
    if not isinstance(pc, dict):
        raise ValueError(f"{config_path}: no block {product!r}")
    method = method or pc.get("default_method")
    if method not in CHOICES:
        raise ValueError(f"{config_path}: error calibration method {method!r} is not one of {CHOICES}")
    if method == NONE:
        return ErrCal(product, NONE)
    fname = cfg.get("coefficients")
    if not fname:
        raise ValueError(f"{config_path}: needs 'coefficients' (the error-calibration JSON)")
    if os.path.basename(fname) != fname:
        raise ValueError(f"{config_path}: give the JSON file name only (in the config directory), not {fname!r}")
    label, coefs, missing = read_coefficients(
        os.path.join(os.path.dirname(os.path.abspath(config_path)), fname), product, method)
    if missing:
        print(f"[err_cal] WARNING {PRODUCTS[product]['label']}: no {method} coefficients in {fname} for "
              f"{missing}; these columns stay NaN for that setup")
    return ErrCal(product, method, fname, label, coefs, missing)


def setup_key(infiles) -> str | None:
    """Setup key of the L1 input files (see SETUP_KEYS); None for an unknown combination."""
    info = l1_fileinfo(list(infiles))
    res = set(info["res_mode"])
    if len(res) != 1:
        return None
    return SETUP_KEYS.get((res.pop(), frozenset(info["camera"])))


def stacking_level(infiles) -> int:
    """aps_utils.stack_level of the input files (the highest one if they differ)."""
    return max(stack_level(f) for f in infiles)


def header_cards(ec: ErrCal) -> list:
    km, kf, kv = PRODUCTS[ec.product]["keys"]
    lab = PRODUCTS[ec.product]["label"]
    return [(km, (ec.method, f"error calibration method ({lab})")),
            (kf, (ec.file, f"error calibration coefficient file ({lab})")),
            (kv, (ec.version, f"error calibration version ({lab})"))]


def calibrate(table, ec: ErrCal, setup: str | None, level: int, bad_err: dict | None = None):
    """Calibrated error columns and flag column for the rows of table (columns as written by aps_ferre/aps_rvs).
    bad_err (FERRE only): {value column, e.g. 'TEFF': bool array}, True where aps_ferre found that error bad.
    Returns ({calibrated column: float array}, int16 flag array)."""
    spec = PRODUCTS[ec.product]
    n = len(table)
    cols = {cal: np.full(n, np.nan) for _, _, cal in spec["columns"]}
    flag = np.zeros(n, dtype=np.int16)
    if ec.method == NONE or level == 0:
        return cols, flag
    if level >= 3:
        flag |= FLAG_SUPER
    if setup not in ec.setups:
        flag |= FLAG_NO_SETUP
    if level != 1 or setup not in ec.setups:
        return cols, flag
    snr = np.asarray(table[spec["snr"]], float)
    ok = np.isfinite(snr) & (snr > SNR_MIN)
    if ec.product == "ferre":
        ok &= np.isfinite(np.asarray(table["ALPHA_ERR"], float)) & np.isfinite(np.asarray(table["MICRO_ERR"], float))
    for col, err, cal in spec["columns"]:
        if (setup, col) not in ec.coefs:                 # listed in ec.missing, warned in prepare()
            continue
        e = np.asarray(table[err], float)
        v = sigma(ec.method, ec.coefs[(setup, col)], e, snr)
        good = ok.copy()
        if ec.product == "ferre":                         # bad pipeline error: no calibrated error
            with np.errstate(invalid="ignore"):
                good &= np.isfinite(e) & (e > 0)
            if bad_err is not None and col in bad_err:
                good &= ~np.asarray(bad_err[col], dtype=bool)
        cols[cal][good] = v[good]
    flag[ok & (snr > SNR_HIGH)] |= FLAG_HIGH_SNR
    if ec.product == "rvs":
        flag[ok & (np.asarray(table["RVS_WARN"]) != 0)] |= FLAG_RVS_WARN
    return cols, flag


def apply(table, ec: ErrCal, infiles, setup: str | None = None, level: int | None = None,
          bad_err: dict | None = None):
    """Add the calibrated error columns (dtype and unit of the pipeline error column), the flag column and the
    header cards to an astropy Table, in place. setup/level are found from infiles unless given.
    bad_err: see calibrate (FERRE only; None = only the not-finite / <= 0 test)."""
    spec = PRODUCTS[ec.product]
    if ec.method != NONE:
        setup = setup_key(infiles) if setup is None else setup
        level = stacking_level(infiles) if level is None else level
    cols, flag = calibrate(table, ec, setup, level if level is not None else 0, bad_err=bad_err)
    for _, err, cal in spec["columns"]:
        dt = table[err].dtype if table[err].dtype.kind == "f" else np.float64
        table[cal] = cols[cal].astype(dt)
        table[cal].unit = table[err].unit
    table[spec["flag"]] = flag
    for k, card in header_cards(ec):
        table.meta[k] = card
    print(f"[err_cal] {spec['label']}: method {ec.method}, setup {setup}, stacking level {level}: "
          f"{int(np.isfinite(cols[spec['columns'][0][2]]).sum())} of {len(table)} rows calibrated")
    return table
