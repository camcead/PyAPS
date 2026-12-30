"""a ferre.x that does not finish is stopped; pixels outside a grid are not given to it"""
import os
import time

import numpy as np

from PyAPS import aps_ferre, aps_ifu_ferre


def fake_bin(tmp_path):
    exe = tmp_path / "ferre.x"
    exe.write_text("#!/bin/sh\n: > bin0000.opf1\nexec sleep 60\n")
    exe.chmod(0o755)
    (tmp_path / "bin0000.vrd").write_text("1 0 0 0\n")
    (tmp_path / "bin0000.nml1").write_text("&LISTA\nPFILE='%s'\nOPFILE='%s'\n /\n" % (tmp_path / "bin0000.vrd", tmp_path / "bin0000.opf1"))
    return exe, tmp_path / "bin0000.nml1"


def test_ferre_is_stopped_at_its_time_limit(tmp_path, monkeypatch):
    exe, nml = fake_bin(tmp_path)
    monkeypatch.setenv("PYAPS_FERRE_TIMEOUT", "1")
    start = time.time()
    ok, code, message = aps_ferre.ferre_exe_worker([str(nml), str(exe), False])
    assert time.time() - start < 30
    assert not ok and code == aps_ferre.FERRE_TIMEOUT_CODE and "stopped" in message
    assert not os.path.exists(tmp_path / "bin0000.opf1")


def test_incomplete_mos_results_are_removed(tmp_path, monkeypatch):
    """in MOS runs the control file (input.nml_1) and the results (<head>.opf1) have different names"""
    exe, _ = fake_bin(tmp_path)
    exe.write_text("#!/bin/sh\nfor k in opf mdl nrd; do echo part > head.${k}1; echo done > head.${k}2; done\nexec sleep 60\n")
    nml = tmp_path / "input.nml_1"
    nml.write_text("&LISTA\nOPFILE='head.opf1'\nOFFILE='head.mdl1'\nSFFILE='head.nrd1'\n /\n")
    monkeypatch.setenv("PYAPS_FERRE_TIMEOUT", "1")
    assert aps_ferre.ferre_exe_worker([str(nml), str(exe), False])[1] == aps_ferre.FERRE_TIMEOUT_CODE
    assert sorted(x.name for x in tmp_path.glob("head.*")) == ["head.mdl2", "head.nrd2", "head.opf2"]


def limit(tmp_path, spectra, pixels, ndim, size, name="g"):
    with open(tmp_path / f"{name}.unf", "wb") as grid:
        grid.truncate(int(size * 1e9))               # a sparse file: no space is used
    (tmp_path / "s.vrd").write_text("1 0\n" * spectra)
    (tmp_path / "s.frd").write_text(" ".join(["1"] * pixels) + "\n")
    nml = tmp_path / "input.nml_1"
    nml.write_text(f"&LISTA\nNDIM={ndim}\nSYNTHFILE(1)='{name}.hdr'\nPFILE='s.vrd'\nFFILE='s.frd'\n /\n")
    return aps_ferre.ferre_time_limit(str(nml))


def test_time_limit(tmp_path, monkeypatch):
    monkeypatch.delenv("PYAPS_FERRE_TIMEOUT", raising=False)
    assert limit(tmp_path, 3, 5000, 3, 0) == 600 + 3 * 120
    assert limit(tmp_path, 24, 10000, 5, 10) == 600 + 10 * 120 + 24 * 120 * 2.5
    # 60 HR spectra with a small 3D grid took more than 4261 s
    assert limit(tmp_path, 60, 26800, 3, 0.2) > 4 * 4261
    # a PCA file is small, but without --regrid its fits take as long as with the full grid (more than 5039 s for 40 HR stars)
    full, pca = limit(tmp_path, 40, 26800, 5, 27), limit(tmp_path, 40, 26800, 5, 0.5, "p")
    assert pca > 4 * 5039 and full - pca == 26.5 * 120


def test_pixels_outside_the_grid_are_left_out(tmp_path):
    (tmp_path / "n_rweave1-LIFU_REDH11.hdr").write_text(" &SYNTH\n NPIX = 101\n WAVE = 6000.0 1.0\n LOGW = 0\n /\n")
    wave = np.arange(5950.0, 6150.0)
    arm = dict(setup="REDH11", wave=wave, flux=wave * 2, error=wave * 0 + 1)
    out = aps_ifu_ferre.clip_to_grids([arm], str(tmp_path), ["1"], "n", "LIFU")[0]
    assert out["wave"][0] == 6000 and out["wave"][-1] == 6100
    assert np.array_equal(out["flux"], out["wave"] * 2) and len(out["error"]) == 101
    inside = dict(setup="REDH11", wave=wave[60:80], flux=wave[60:80], error=wave[60:80])
    assert aps_ifu_ferre.clip_to_grids([inside], str(tmp_path), ["1"], "n", "LIFU")[0] is inside
