"""mIFU has no FERRE grids of its own: the MOS grids are used (same fibres and resolution), and the log says so."""
import os

import pytest

from PyAPS import aps_ferre, aps_ferre_pca, aps_ferre_regrid, aps_ifu_ferre

SETUPS = [('BLUEL11', 'REDL11'), ('BLUEH11', 'REDH11'), ('GREENH11', 'REDH11')]
HDR = (" &SYNTH\n N_OF_DIM = 3\n N_P = 4 4 4\n LLIMITS = 0 0 0\n STEPS = 1 1 1\n NPIX = 101\n WAVE = 4000.0 1.0\n LOGW = 0\n"
       " COMMENTS6 = 'FWHM:1.31'\n /\n")


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(aps_ferre, '_mifu_reported', set())
    monkeypatch.delenv(aps_ferre_pca.ENV, raising=False)
    monkeypatch.delenv(aps_ferre_regrid.ENV, raising=False)


def _grids(folder, mode, setups, grids=('1',)):
    for g in grids:
        for s in setups:
            (folder / f'n_rweave{g}-{mode}_{s}.hdr').write_text(HDR)


@pytest.mark.parametrize('setups', SETUPS)
def test_fibre_wrapper_takes_the_mos_grid_and_says_so_once(tmp_path, capsys, setups):
    _grids(tmp_path, 'MOS', setups)
    for s in setups:
        for _ in range(2):
            assert aps_ferre.find_template_file(str(tmp_path / f'n_rweave1-MIFU_{s}.hdr')) == str(tmp_path / f'n_rweave1-MOS_{s}.hdr')
    assert capsys.readouterr().out.count('the MOS grid') == 2          # one line per grid


def test_a_mifu_grid_is_preferred(tmp_path):
    _grids(tmp_path, 'MOS', ['BLUEL11'])
    _grids(tmp_path, 'MIFU', ['BLUEL11'])
    own = str(tmp_path / 'n_rweave1-MIFU_BLUEL11.hdr')
    assert aps_ferre.find_template_file(own) == own
    assert aps_ferre.find_template_file(own.replace('L11', 'L21')) == own
    assert aps_ifu_ferre._grid_file(str(tmp_path), 'n', '1', 'MIFU', 'BLUEL11') == own


def test_binned_setups_and_other_modes(tmp_path):
    _grids(tmp_path, 'MOS', ['BLUEH11'])
    assert aps_ferre.find_template_file(str(tmp_path / 'n_rweave1-MIFU_BLUEH21.hdr')).endswith('-MOS_BLUEH11.hdr')
    for missing in ('n_rweave1-LIFU_BLUEH11.hdr', 'n_rweave1-MIFU_REDH11.hdr'):     # LIFU has half the resolution: never the MOS grid
        with pytest.raises(FileNotFoundError):
            aps_ferre.find_template_file(str(tmp_path / missing))


@pytest.mark.parametrize('setups', SETUPS)
def test_ifu_wrapper(tmp_path, monkeypatch, setups):
    tmpl, work = tmp_path / 'templates', tmp_path / 'work'
    tmpl.mkdir(), work.mkdir()
    _grids(tmpl, 'MOS', setups, ('1', '2', '3'))
    (tmpl / 'n_rweave1.hdr').write_text(HDR)                             # the bare grid must not win over the MOS one
    seen = []

    def fake_worker(cmd):
        seen.append(open(cmd[0]).read())
        return False, 1, 'not run'
    monkeypatch.setattr(aps_ferre, 'ferre_exe_worker', fake_worker)
    aps_ifu_ferre.run_ferre_on_bin(0, 'bin0', str(work), 'ferre.x', str(tmpl), ['1', '2', '3'], 'n', {'orig_setups': list(setups), 'targs_mode': 'MIFU'})
    assert len(seen) == 3
    for g, nml in zip('123', seen):
        for i, s in enumerate(setups, 1):
            assert f"SYNTHFILE({i})='{tmpl}{os.sep}n_rweave{g}-MOS_{s}.hdr'" in nml
    arm = {'setup': setups[0], 'wave': [3990., 4050.], 'flux': [1., 1.], 'error': [1., 1.]}
    assert len(aps_ifu_ferre.clip_to_grids([arm], str(tmpl), ['1'], 'n', 'MIFU')[0]['wave']) == 1


def test_the_pca_grid_of_mifu_is_the_mos_one(tmp_path):
    _grids(tmp_path, 'MOS', ['BLUEL11', 'REDL11'])
    files = [aps_ferre.find_template_file(str(tmp_path / f'n_rweave1-MIFU_{s}.hdr')) for s in ('BLUEL11', 'REDL11')]
    assert os.path.basename(aps_ferre_pca.pca_file(files, '/pca')) == 'n_rweave1-MOS_BLUEL11+REDL11.hdr'
