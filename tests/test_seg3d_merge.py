"""seg3d: group purity scan settings, purity threshold grid and merged-list duplicates (synthetic data only)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from PyAPS import aps_ifu_seg3d as sg

ROOT = Path(__file__).resolve().parent.parent


def _cube(nwave=60, ny=24, nx=24, seed=3):
    rng = np.random.default_rng(seed)
    hdr = fits.Header()
    for key, value in (("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", 150.0), ("CRVAL2", 30.0),
                       ("CRPIX1", nx / 2), ("CRPIX2", ny / 2), ("CDELT1", -0.5 / 3600), ("CDELT2", 0.5 / 3600),
                       ("CUNIT1", "deg"), ("CUNIT2", "deg")):
        hdr[key] = value
    data = rng.normal(0.0, 1.0, (nwave, ny, nx)).astype(np.float32)
    ivar = np.ones_like(data)
    wave = 5000.0 + np.arange(nwave, dtype=float)
    return sg.Cube(data=data, ivar=ivar, header=hdr, wave=wave, collapse=data.mean(axis=0),
                   collapse_ivar=ivar.sum(axis=0))


def _run(monkeypatch, **kw):
    monkeypatch.setattr(sg, "load_wavelength_range", lambda *a, **k: _cube())
    seen = {}
    real = sg.post_veto_group_purity_scan

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(sg, "post_veto_group_purity_scan", spy)
    out = sg.run_seg3d(["x"], "x", ".", spatial_bin=2, continuum_method="running", ivar_calibration="global", **kw)
    return out, seen


def test_group_purity_scan_uses_the_configured_minimum_number_of_lines(monkeypatch):
    assert _run(monkeypatch, group_min_lines=3)[1]["min_lines"] == 3
    assert _run(monkeypatch)[1]["min_lines"] == 2
    assert _run(monkeypatch, group_min_lines=None)[1]["min_lines"] == 2    # group path off: scan still reported
    text = (ROOT / "py/PyAPS/aps_ifu_prepare.py").read_text()
    assert "group_min_lines=seg3d_merge_group_min_lines,\n            )\n            candidates_fname" in text
