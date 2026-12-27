"""The sky-subtraction quality flag of IFU observations (synthetic files only)."""
from __future__ import annotations

import json

import numpy as np
from astropy.io import fits
from astropy.table import Table

from PyAPS import aps_ifu_skyqc as Q


def _write_single(path, sky_level=0.0, sky_spread=0.1, obj_level=0.0, nsky=40, nobj=200, seed=1):
    """One single-exposure file: unit noise per pixel, per-fibre offsets for sky and object fibres."""
    rng = np.random.default_rng(seed)
    n = nsky + nobj
    offsets = np.concatenate([sky_level + sky_spread * rng.standard_normal(nsky),
                              obj_level + 0.3 * rng.standard_normal(nobj)])
    data = offsets[:, None] + rng.standard_normal((n, 400))
    data_hdu = fits.ImageHDU(data.astype(np.float32), name='RED_DATA')
    ivar_hdu = fits.ImageHDU(np.ones_like(data, dtype=np.float32), name='RED_IVAR')
    fib = fits.BinTableHDU(Table(dict(TARGUSE=['S'] * nsky + ['T'] * nobj)), name='FIBTABLE')
    fits.HDUList([fits.PrimaryHDU(), data_hdu, ivar_hdu, fib]).writeto(path, overwrite=True)


def _stack(tmp_path, singles):
    hdr = fits.Header()
    hdr['PROV0000'] = 'stackcube_1.fit'
    for i, name in enumerate(singles, 1):
        hdr['PROV%04d' % i] = name
    path = tmp_path / 'stackcube_1.fit'
    fits.PrimaryHDU(header=hdr).writeto(path, overwrite=True)
    return str(path)


def _check(tmp_path, *exposures):
    names = []
    for i, kwargs in enumerate(exposures):
        names.append('single_%d.fit' % i)
        _write_single(tmp_path / names[-1], seed=i + 1, **kwargs)
    return Q.check_observation([_stack(tmp_path, names)])


def test_good_and_blank_field_exposures_are_ok(tmp_path):
    assert _check(tmp_path, {}, {})['flag'] == 'ok'
    # many negative object fibres with sky fibres at zero: a blank field, not a failure
    assert _check(tmp_path, dict(obj_level=-0.3))['flag'] == 'ok'


def test_over_subtracted_exposure_is_failed(tmp_path):
    res = _check(tmp_path, {}, dict(sky_level=-0.5, sky_spread=5.0, obj_level=-3.0))
    assert res['flag'] == 'failed'
    assert [e['state'] for e in res['exposures']] == ['ok', 'failed']
    assert _check(tmp_path, dict(sky_level=-1.5))['flag'] == 'failed'    # sky fibres off zero
    assert _check(tmp_path, dict(sky_level=1.5))['flag'] == 'failed'     # under-subtracted: all sky fibres high


def test_sky_fibres_on_stars_are_suspect_not_failed(tmp_path):
    assert _check(tmp_path, dict(sky_spread=6.0, obj_level=2.0))['flag'] == 'suspect'
    assert _check(tmp_path, dict(sky_level=1.5, sky_spread=6.0, obj_level=2.0))['flag'] == 'suspect'   # on nebulosity


def test_nothing_to_judge_is_unknown(tmp_path):
    assert Q.check_observation([_stack(tmp_path, ['single_missing.fit'])])['flag'] == 'unknown'
    assert _check(tmp_path, dict(nsky=2))['flag'] == 'unknown'


def test_report_writes_the_flag_and_warns(tmp_path, capsys):
    _write_single(tmp_path / 'single_0.fit', sky_spread=5.0, obj_level=-3.0)
    Q.report([_stack(tmp_path, ['single_0.fit'])], str(tmp_path), 'head')
    out = capsys.readouterr().out
    assert 'SKYQC flag=failed' in out and 'WARNING: sky subtraction of single_0.fit' in out
    assert json.load(open(tmp_path / 'head_skyqc.json'))['flag'] == 'failed'
