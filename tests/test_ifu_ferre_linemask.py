"""IFU FERRE: the line mask of the MOS FERRE (use_linemasks_FR, linemask_FR) is used for high-resolution cubes."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from PyAPS import aps_ferre, aps_ifu_ferre as F, aps_runner
from PyAPS.aps_constants import large_error

C = 299792.458
MASK = Path(__file__).resolve().parents[1] / 'configs' / 'ferre_linemasks' / 'fr_lm_v001.csv'


@pytest.fixture
def mask(tmp_path):
    path = tmp_path / 'mask.csv'
    path.write_text('band,start,end,width\nG,4990.0,4995.0,5.0\nG,5020.0,5022.0,2.0\n')
    return str(path)


def test_only_high_resolution_and_only_with_a_file(mask, tmp_path, capsys):
    assert F.line_windows(mask, True, ['GREENH11', 'REDH11']).tolist() == [[4990.0, 4995.0], [5020.0, 5022.0]]
    assert F.line_windows(mask, True, ['BLUEH11']).shape == (2, 2)
    assert F.line_windows(mask, False, ['GREENH11']) is None and not capsys.readouterr().out
    assert F.line_windows(mask, True, ['BLUEL11', 'REDL11']) is None and 'high resolution only' in capsys.readouterr().out
    assert F.line_windows(str(tmp_path / 'no.csv'), True, ['GREENH11']) is None and 'not found' in capsys.readouterr().out
    assert F.line_windows(None, True, ['GREENH11']) is None
    assert len(F.line_windows(MASK, True, ['GREENH11'])) == 180                                     # the shipped file


def _run(tmp_path, monkeypatch, setups, velocity=300.0, **kw):
    """proc_ferre_ifu up to ferre.x for one bin; the files that ferre.x would read, the answer of the merge, and the products"""
    wave = np.arange(4900.03, 5100.0, 0.1)                                                          # no pixel on an edge of a window
    flux, err = np.full(wave.size, 100.0), np.full(wave.size, 1.0)
    err[5] = 0.0                                                                                    # a bad pixel
    hdu = fits.table_to_hdu(Table(rows=[(1, wave, flux, err)], names=['BIN_ID', 'SPEC_LIN_WAVE', 'SPEC_LIN_FLUX', 'SPEC_LIN_ERR']))
    hdu.name = 'BIN_SPECTRA'
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(tmp_path / 'x_BINSpectra_linear.fits', overwrite=True)
    (tmp_path / 'ferre.x').write_text('')
    seen = {}

    def bin_run(bin_id, pixel, work, exe, templates, ids, prefix, cfg, nthreads, lsf, **extra):
        seen.update({x: np.loadtxt(f'{work}/{pixel}.{x}') for x in ('wav', 'frd', 'err')}, **extra)
        # 3D grid: id, 3 parameters, 3 errors, cphot, S/N, log chi^2, covariance; S/N as ferre.x gives it, over all pixels
        Path(work, f'{pixel}.opf').write_text('1 0.1 5800 4.4 0.01 10 0.02 0 50.0 0.0 ' + ' '.join(['0'] * 9) + '\n')
        return F.parse_ferre_output_ifu(work, pixel, bin_id, prefix, **extra)

    monkeypatch.setattr(F, 'run_ferre_on_bin', bin_run)
    assert F.run_ferre_for_ifu_gal('x', str(tmp_path), str(tmp_path / 'ferre.x'), str(tmp_path), ['1'], 'n', dict(orig_wlranges=[[4900, 5100]], orig_setups=setups),
                                   z_patch=velocity / C, **kw)
    return seen, fits.open(tmp_path / 'ferre_x.fits')[1], fits.open(tmp_path / 'ferre_spec_x.fits')[1]


@pytest.mark.parametrize('velocity', [0.0, 300.0, -250.0])
def test_windows_are_left_out_at_rest_as_in_mos(tmp_path, monkeypatch, mask, velocity):
    seen, table, spec = _run(tmp_path, monkeypatch, ['GREENH11'], velocity, linemask=mask, uselinemasks=True)
    w = seen['wav']
    inside = ((w >= 4990) & (w <= 4995)) | ((w >= 5020) & (w <= 5022))
    assert 60 < inside.sum() < 80
    assert (seen['err'][inside] == large_error).all() and seen['err'][5] == large_error
    keep = ~inside
    keep[5] = False
    assert (seen['err'][keep] == 1.0).all() and (seen['frd'][inside] == 100.0).all()                # the flux stays, for the continuum
    # S/N and chi^2 over the fitted pixels, as SNR_FR and CHISQ_TOT
    n = w.size
    assert table.data['SNR_FERRE'][0] == pytest.approx(100.0)
    assert table.data['CHISQ_FERRE'][0] == pytest.approx(aps_ferre._corrected_chisq(1.0, 3, n, n, int(keep.sum()))) and table.data['CHISQ_FERRE'][0] > 1
    assert table.header['LMASKUSE'] == 1 and table.header['LMASK'] == 'mask.csv' and spec.header['LMASK'] == 'mask.csv'
    shown = spec.data['ERROR_NORM_FERRE'][0]                                                        # the measured errors in the product
    assert (shown[inside] == 1.0).all() and shown[5] == large_error


@pytest.mark.parametrize('setups, kw', [(['GREENL11'], dict(uselinemasks=True)), (['GREENH11'], dict(uselinemasks=False)), (['GREENH11'], {})])
def test_low_resolution_and_switched_off_are_unchanged(tmp_path, monkeypatch, mask, setups, kw):
    seen, table, _ = _run(tmp_path, monkeypatch, setups, linemask=mask, **kw)
    assert (seen['err'] == large_error).sum() == 1 and 'fit_stats' not in seen
    assert table.data['SNR_FERRE'][0] == 50.0 and table.data['CHISQ_FERRE'][0] == 1.0
    assert table.header['LMASKUSE'] == 0 and table.header['LMASK'] == 'None'


@pytest.mark.parametrize('mode', ['LIFU', 'MIFU'])
@pytest.mark.parametrize('switch', ['True', 'False'])
def test_the_runner_gives_the_keys_of_mos_to_ifu_gal(tmp_path, monkeypatch, mode, switch):
    from slurm_script_harness import generate
    keys = {'use_linemasks_FR': switch, 'linemask_FR': str(MASK)}
    generate(Path(aps_runner.__file__), mode, 'HR', 1, 'm', tmp_path, monkeypatch, conf_extra=keys)
    words = next(tmp_path.rglob('*_IFU_Gal.sh')).read_text().split()
    if switch == 'True':
        assert words[words.index('--uselinemasks') + 1] == 'True' and words[words.index('--linemask') + 1] == str(MASK)
    else:
        assert '--uselinemasks' not in words and '--linemask' not in words
    assert aps_runner.ifu_linemask_arg({}) == '' == aps_runner.ifu_linemask_arg({'use_linemasks_FR': 'True'})     # older settings files


def test_the_command_line_of_ifu_gal_reaches_ferre(tmp_path, monkeypatch):
    """--uselinemasks / --linemask -> ifu_Gal -> the patch -> run_ferre_for_ifu_gal"""
    from PyAPS import aps_ifu_Gal as G, aps_ifu_rvs
    got = {}
    monkeypatch.setattr(G, 'ifu_Gal', lambda **kw: got.update(kw))
    monkeypatch.setattr(G, 'resolve_common_args', lambda args: SimpleNamespace(wlranges=None, arms_ratio=None, aps_ids=None, targsrvy=None, targclass=None, mask_aps_ids=None))
    argv = ['--infiles', 'a.fit', 'b.fit', '--headname', 'x', '--outpath', str(tmp_path), '--patch_file', 'p.fits']
    monkeypatch.setattr(G.sys, 'argv', ['aps_ifu_Gal.py', *argv])
    G.gal_runner()
    assert got['uselinemasks'] is False and got['linemask'] is None
    monkeypatch.setattr(G.sys, 'argv', ['aps_ifu_Gal.py', *argv, '--uselinemasks', 'True', '--linemask', str(MASK)])
    G.gal_runner()
    assert got['uselinemasks'] is True and got['linemask'] == str(MASK)

    given = {}
    prep = dict(configs_gal=dict(FERRE_GRID_IDS='1'), lsf_values=None, figdir='', bin_to_bucket=None, lsf_by_bucket=None)
    monkeypatch.setattr(G, 'ifu_Gal_prepare', lambda *a, **k: prep)
    monkeypatch.setattr(aps_ifu_rvs, 'run_rvs_for_ifu_gal', lambda **k: True)
    monkeypatch.setattr(F, 'run_ferre_for_ifu_gal', lambda **k: bool(given.update(k)) or True)
    monkeypatch.setattr(G, 'ifuGalL2merge', lambda *a, **k: 0)

    class Context(dict):
        def __missing__(self, key):
            return None
    ctx = Context(headname='x', outpath=str(tmp_path), infiles=['a.fit'], ferre_exe='f', ferre_templates='t', rvs_config='r', linemask=str(MASK), uselinemasks=True)
    assert G._run_gal_patch(dict(id=1, z=0.0, zerr=0.0, class_value='STAR', patch_area=None), 1, ctx)['outcome'] == 'written'
    assert given['linemask'] == str(MASK) and given['uselinemasks'] is True
