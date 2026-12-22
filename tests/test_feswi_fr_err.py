"""aps_feswi --feswi_fr_err {raw,cal}: which FR errors FESWI v2 propagates into the abundance errors.

raw (default) = FERRE's FR covariance; cal = the covariance rescaled to the calibrated *_ERR_CAL columns of the FR
table (FESWI v2 option fr_err, github.com/thastro/feswi_2.0 70c8c5d). The runner passes the optional config key
FESWI_fr_err (missing = raw).

Run with:
    cd <PYAPS_DIR> && pytest tests/test_feswi_fr_err.py -v
"""
from __future__ import annotations

import inspect
import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest

from PyAPS import aps_feswi, aps_runner

ROOT = Path(__file__).resolve().parents[1]


def _action(dest):
    return next(a for a in aps_feswi._get_feswi_parser()._actions if a.dest == dest)


def test_option_defaults_to_raw_and_accepts_only_raw_or_cal():
    a = _action("feswi_fr_err")
    assert a.option_strings == ["--feswi_fr_err"] and a.default == "raw" and list(a.choices) == ["raw", "cal"]
    assert not a.required


def _proc_args(fr_err):
    return Namespace(param_fits="ferre_x.fits", spec_fits="ferre_spec_x.fits", infiles=["b.fit", "r.fit"],
                     feswi_spectral_windows="win.json", feswi_cold_blue_grid="/g/grid_cold-blue.dat",
                     outpath="/out/", aps_ids=None, ferre_exe="ferre.x", feswi_ferre_nthreads=1, overwrite=True,
                     feswi_fr_err=fr_err)


@pytest.fixture
def fake_feswi_v2(monkeypatch):
    calls = []
    mod = types.ModuleType("feswi_v2")
    mod.read_setup = lambda infiles: None
    mod.feswi = lambda *a, **kw: calls.append((a, kw)) or "ferre_x-feswi.fits"
    monkeypatch.setitem(sys.modules, "feswi_v2", mod)
    monkeypatch.setattr(aps_feswi, "feswi_v2_zero_points", lambda w: "zp.json")
    return calls


@pytest.mark.parametrize("fr_err", ["raw", "cal"])
def test_call_feswi_v2_passes_fr_err(fake_feswi_v2, fr_err):
    assert aps_feswi._call_feswi_v2(_proc_args(fr_err)) == "ferre_x-feswi.fits"
    (args, kw), = fake_feswi_v2
    assert kw["fr_err"] == fr_err
    assert kw["solar_zero_points"] == "zp.json" and kw["spectral_windows_file"] == "win.json"   # rest unchanged


def test_non_hr_stack_does_not_call_feswi(fake_feswi_v2, monkeypatch):
    def not_hr(infiles):
        raise ValueError("not HR")
    monkeypatch.setattr(sys.modules["feswi_v2"], "read_setup", not_hr)
    assert aps_feswi._call_feswi_v2(_proc_args("cal")) is None and fake_feswi_v2 == []


def test_runner_passes_the_optional_config_key_with_raw_default():
    src = inspect.getsource(aps_runner)
    i = src.index("command_dict['CS_FESWI']=")
    block = src[i:src.index("\n\n", i)]
    assert "' --feswi_fr_err '+ str(conf.get('FESWI_fr_err', 'raw'))" in block
    assert "'FESWI_fr_err'" not in src[src.index("PATH_checklist"):src.index("for i_p_check in PATH_checklist")]


def test_example_config_has_the_key():
    assert "FESWI_fr_err: 'raw'" in (ROOT / "configs/script_params.yaml.example").read_text()
