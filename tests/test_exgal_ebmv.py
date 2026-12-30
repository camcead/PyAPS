"""EBMV columns and the low-latitude flag of the galaxy products"""
import numpy as np
import pytest
from astropy.io import fits

from PyAPS import ExGalPrepare as P


def test_patch_value_and_low_latitude(capsys):
    configs = {'EBmV_APPLIED': 0.5}
    P.record_sfd(configs, 192.86, 27.13, 0.5)                                  # Galactic pole
    value, error = P.ebmv_columns(configs, 3)
    assert np.allclose(value, 0.5) and np.allclose(error, 0.08) and len(value) == 3
    header = fits.Header()
    P.write_ebmv_header(header, configs)
    assert header['EBMVFLAG'] == 0 and header['EBMVAPPL'] == 0.5 and 'WARNING' not in capsys.readouterr().out
    P.record_sfd(configs, 266.4, -28.9, 0.5)                                   # Galactic centre
    value, error = P.ebmv_columns(configs, 2)
    assert np.allclose(value, 0.5) and np.isnan(error).all()                   # the applied value stays, without an error
    P.write_ebmv_header(header, configs)
    assert header['EBMVFLAG'] == 1 and 'WARNING' in capsys.readouterr().out


def test_each_target_has_its_own_value():
    configs = {'EBmV_APPLIED': 0.2}
    P.record_sfd(configs, [192.86, 266.4], [27.13, -28.9], [0.1, 3.0], aps_ids=[7, 5])
    value, error = P.ebmv_columns(configs, [5, 7, 9])
    assert value[:2] == pytest.approx([3.0, 0.1]) and np.isnan(value[2])
    assert np.isnan(error[0]) and error[1] == pytest.approx(0.016)
    header = fits.Header()
    P.write_ebmv_header(header, configs)
    assert header['EBMVFLAG'] == 1 and header['EBMVNLOW'] == 1


def test_without_the_map():
    assert np.allclose(P.ebmv_columns({'EBmV_APPLIED': 'OFF'}, 2), 0.0)
    value, error = P.ebmv_columns({'EBmV_APPLIED': 0.3}, 2)                    # set in the parameter file
    assert np.allclose(value, 0.3) and np.isnan(error).all()
    assert np.isnan(P.ebmv_columns({'EBmV_APPLIED': 'AUTO (per-target SFD98)'}, 2)).all()
