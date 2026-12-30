"""The line-spread function in the IFU star fits (RVSpecFit, FERRE), and the wavelengths of PCA grids."""
import numpy as np
import pytest

from PyAPS import aps_ifu_star_lsf as star


def _header(tmp_path, name, npix, step, fwhm, npca=None, logw=0):
    lines = [" &SYNTH", f" NPIX = {npix}", f" WAVE = 5000.0 {step}", f" LOGW = {logw}", " N_OF_DIM = 3"]
    if npca:
        lines.append(" NPCA = " + " ".join(str(n) for n in npca))
    if fwhm:
        lines += [" COMMENTS1 = 'made for a test'", f" COMMENTS2 = 'FWHM:{fwhm}'"]
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n /\n")
    return str(path)


def test_extra_width():
    assert np.allclose(star.extra_fwhm([2.5, 1.0, np.nan], 1.5), [2.0, 0.0, 0.0])


def test_part_sharper_than_the_templates_is_reported(capsys):
    assert star.report(np.array([1.0, 2.0, 2.0, 2.0]), 1.5, "x") == 0.25
    assert "25%" in capsys.readouterr().out
    assert star.report(np.array([2.0, 2.0]), 1.5, "x") == 0.0
    assert capsys.readouterr().out == ""


def test_rvs_template_width():
    pytest.importorskip("rvspecfit")
    assert star.rvs_template_fwhm("LIFU", "REDL11") == pytest.approx(1.5, abs=0.01)
    assert star.rvs_template_fwhm("LIFU", "GREENH21") == pytest.approx(0.3, abs=0.01)
    assert star.rvs_template_fwhm("MIFU", "BLUEL11") == pytest.approx(1.0, abs=0.01)


def test_rvs_matrix_broadens_a_line_to_the_data():
    pytest.importorskip("rvspecfit")
    wave = np.arange(5000.0, 5200.0, 0.5)
    line = np.exp(-0.5 * ((wave - 5100.0) / (1.5 / 2.3548)) ** 2)
    out = star.rvs_resolution(wave, np.full(len(wave), 2.5), 1.5).mat @ line
    width = np.sqrt(np.sum(out * (wave - 5100.0) ** 2) / np.sum(out))
    assert width * 2.3548 == pytest.approx(2.5, rel=0.01)
    assert out.sum() == pytest.approx(line.sum(), rel=1e-3)
    same = star.rvs_resolution(wave, np.full(len(wave), 1.2), 1.5).mat @ line        # sharper than the template
    assert np.allclose(same, line)


def test_ferre_lsf_line(tmp_path):
    from PyAPS.aps_ferre import head_synth
    from PyAPS.aps_ifu_ferre import mknml_ifu, write_lsf_file
    a = _header(tmp_path, "a.hdr", 100, 0.5, 1.8)
    b = _header(tmp_path, "b.hdr", 40, 0.25, 2.0)
    wave = np.arange(4990.0, 5100.0, 0.5)
    curve = 1.9 + 0.01 * (wave - 5000.0)
    out = tmp_path / "bin.lsf1"
    assert write_lsf_file([a, b], (wave, curve), str(out), "t")
    values = np.loadtxt(out)
    assert len(values) == 140
    assert values[50] == pytest.approx(np.sqrt((1.9 + 0.25) ** 2 - 1.8 ** 2) / 0.5, rel=1e-3)
    assert values[100] == star.FERRE_MIN_PIXELS                                       # 1.9 < 2.0
    assert star.grid_fwhm(head_synth(a)) == 1.8
    assert "LSF" not in mknml_ifu([a], str(tmp_path), "bin", "1", 3)
    assert mknml_ifu([a], str(tmp_path), "bin", "1", 3, lsf=True)["LSF"] == 14
    assert not write_lsf_file([_header(tmp_path, "c.hdr", 10, 0.5, None)], (wave, curve), str(tmp_path / "x"), "t")


def test_pca_grid_has_the_decompressed_wavelengths(tmp_path):
    """ferre.x convolves after decompression: sum(NPCA) wavelengths, not the NPIX compressed values"""
    from PyAPS.aps_ferre import head_synth, lambda_synth
    path = _header(tmp_path, "p.hdr", 60, 0.5, 1.8, npca=[100, 100, 50])
    wave = lambda_synth(path)
    assert len(wave) == 250 and wave[-1] == pytest.approx(5000.0 + 249 * 0.5)
    assert np.allclose(star.grid_wavelengths(head_synth(path)), wave)
    assert len(lambda_synth(_header(tmp_path, "q.hdr", 60, 0.5, 1.8))) == 60


def test_mifu_takes_the_mos_rvs_templates_only_when_it_has_none(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(star, "_reported", set())
    for name in ("LIFU_BLUEL11", "MOS_BLUEL11", "MOS_REDL11"):
        (tmp_path / f"interp_{name}.h5").touch()
    lib = str(tmp_path) + "/"
    assert star.rvs_template_mode(lib, "mIFU", "BLUEL11") == "MOS"
    assert star.rvs_template_mode(lib, "MIFU", "BLUEL11") == "MOS"
    assert capsys.readouterr().out.count("the MOS templates are used") == 1            # logged once per setup
    assert star.rvs_template_mode(lib, "LIFU", "BLUEL11") == "LIFU"
    assert star.rvs_template_mode(lib, "LIFU", "REDL11") == "LIFU"                    # LIFU never falls back
    assert star.rvs_template_mode(lib, "MIFU", "REDH11") == "MIFU"                    # nothing to fall back to: fails by name
    (tmp_path / "interp_MIFU_BLUEL11.h5").touch()
    assert star.rvs_template_mode(lib, "MIFU", "BLUEL11") == "MIFU"                   # its own are preferred
    assert star.rvs_template_fwhm("MOS", "BLUEL11") == pytest.approx(star.rvs_template_fwhm("MIFU", "BLUEL11"))
