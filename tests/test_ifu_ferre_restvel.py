"""IFU FERRE: every bin is shifted to rest velocity before the fit (FERRE_RESTVEL), with RVS, patch redshift or no velocity."""
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from PyAPS import aps_ifu_ferre as F

C = 299792.458


def _rvs(tmp_path, rows):
    path = str(tmp_path / 'rvs_x.fits')
    Table(rows=rows, names=['BIN_ID', 'VRAD', 'VRAD_ERR'], dtype=[int, float, float]).write(path, overwrite=True)
    return path


def test_source_of_the_velocity(tmp_path, capsys):
    path = _rvs(tmp_path, [(3, -212.5, 1.2), (4, 50.0, np.nan), (5, 998.0, 2.0), (6, 40.0, 80.0), (7, np.nan, 1.0)])
    v = F.rest_velocities([3, 4, 5, 6, 7, 8], path, 1e-4)
    assert v[3] == (-212.5, 'RVS')
    assert all(v[b][1] == 'patch redshift' and v[b][0] == pytest.approx(C * 1e-4) for b in (4, 5, 6, 7, 8))
    log = capsys.readouterr().out
    assert 'bin 3' not in log and 'bin 8: no RVS result' in log and log.count('redshift of the patch') == 5
    for z in (None, np.nan, 0.3):
        assert F.rest_velocities([8], path, z)[8] == (0.0, 'none')
        assert 'WARNING' in capsys.readouterr().out
    assert F.rest_velocities([8], str(tmp_path / 'missing.fits'), None)[8] == (0.0, 'none')


def _run(tmp_path, monkeypatch, config, rvs=((1, 300.0, 1.0), (2, -300.0, 1.0)), z=None):
    """proc_ferre_ifu up to ferre.x: what each bin hands over. The observed line of each bin comes from 5000 A at rest."""
    wave = np.arange(4900.0, 5100.0, 0.5)
    rows = [(b, wave, 1 - 0.5 * np.exp(-0.5 * ((wave - 5000 * (1 + v / C)) / 1.0) ** 2), np.full(wave.size, 0.01)) for b, v in ((1, 300.0), (2, -300.0))]
    hdu = fits.table_to_hdu(Table(rows=rows, names=['BIN_ID', 'SPEC_LIN_WAVE', 'SPEC_LIN_FLUX', 'SPEC_LIN_ERR']))
    hdu.name = 'BIN_SPECTRA'
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(tmp_path / 'x_BINSpectra_linear.fits', overwrite=True)
    (tmp_path / 'ferre.x').write_text('')
    seen = {}

    def bin_run(bin_id, pixel, work, exe, templates, ids, prefix, cfg, nthreads, lsf):
        w, f = np.loadtxt(f'{work}/{pixel}.wav'), np.loadtxt(f'{work}/{pixel}.frd')
        seen[int(bin_id)] = (np.sum(w * (1 - f)) / np.sum(1 - f), w, f, lsf)

    monkeypatch.setattr(F, 'run_ferre_on_bin', bin_run)
    F.proc_ferre_ifu('x', str(tmp_path), str(tmp_path / 'ferre.x'), str(tmp_path), ['1'], 'n', dict(config, orig_wlranges=[[4900, 5100]], orig_setups=['GREENH11']),
                     overwrite=True, lsf=np.linspace(1.0, 2.0, wave.size), rvs_file=_rvs(tmp_path, list(rvs)) if rvs else None, z_patch=z)
    return wave, rows, seen


def test_line_lands_on_its_rest_wavelength(tmp_path, monkeypatch, capsys):
    wave, rows, seen = _run(tmp_path, monkeypatch, {})
    assert [seen[b][0] for b in (1, 2)] == pytest.approx([5000.0, 5000.0], abs=0.01)
    assert '2 bins with their RVS velocity' in capsys.readouterr().out
    for b, v in ((1, 300.0), (2, -300.0)):
        _, w, f, (lw, lf) = seen[b]
        np.testing.assert_allclose(f, rows[b - 1][2], rtol=1e-5)                        # no interpolation: the same pixels
        np.testing.assert_allclose(lw, wave / (1 + v / C))
        np.testing.assert_allclose(lf, np.linspace(1.0, 2.0, wave.size) / (1 + v / C))   # the LSF in the same frame


def test_switch_restores_the_old_behaviour(tmp_path, monkeypatch, capsys):
    wave, _, seen = _run(tmp_path, monkeypatch, {'FERRE_RESTVEL': 0})
    assert [seen[b][0] for b in (1, 2)] == pytest.approx([5005.0, 4995.0], abs=0.02)
    np.testing.assert_allclose(seen[1][3][0], wave)
    assert 'shifted to rest' not in capsys.readouterr().out


def test_without_rvs_the_patch_redshift_is_used(tmp_path, monkeypatch):
    seen = _run(tmp_path, monkeypatch, {}, rvs=None, z=300.0 / C)[2]
    assert seen[1][0] == pytest.approx(5000.0, abs=0.01)
    seen = _run(tmp_path, monkeypatch, {}, rvs=None, z=None)[2]
    assert seen[1][0] == pytest.approx(5005.0, abs=0.02)
