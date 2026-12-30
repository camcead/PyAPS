"""A ferre.x that dies leaves part of its results: they are not used, a star never gets the parameters of a wrong grid for it,
and rows of different grids belong to the same star."""
import inspect
import os
import signal
from multiprocessing.pool import ThreadPool

import numpy as np
import pytest

from PyAPS import aps_ferre as F, aps_ferre_regrid, aps_ifu_ferre

IDS = ['11', '12', '13', '14']


def row(name, teff, lchi):
    """3D .opf row: id, [M/H], Teff, log g, 3 errors, photometry, S/N, log chi^2, covariance"""
    return f"{name} -0.5 {teff:.1f} 4.0 0.1 50. 0.1 0.0 40.0 {lchi:.3f} " + " ".join(["1e-3"] * 9) + "\n"


def write_grid(path, grid, ids=IDS, teff=5000.0, lchi=0.1, head='head', cut=False):
    """results of one grid; the model of star 11 is 11.<grid>, so that a mix-up shows"""
    (path / f'{head}.opf{grid}').write_text(''.join(row(i, teff + int(i), lchi) for i in ids))
    text = ''.join(' '.join([f'{i}.{grid}'] * 5) + '\n' for i in ids)
    for ext in ('mdl', 'nrd'):
        (path / f'{head}.{ext}{grid}').write_text(text[:-6] if cut else text)


def control(path, grid='1', head='head', nml='input.nml_1'):
    (path / f'{head}.vrd').write_text(''.join(f'{i} 0 0 0\n' for i in IDS))
    (path / nml).write_text(f"&LISTA\nPFILE='{head}.vrd'\nOPFILE='{head}.opf{grid}'\nOFFILE='{head}.mdl{grid}'\nSFFILE='{head}.nrd{grid}'\n /\n")
    return str(path / nml)


def fake_ferre(path, last):
    """a ferre.x that 'writes' what lies ready in out/ and then does ``last``"""
    exe = path / 'ferre.x'
    exe.write_text(f'#!/bin/sh\ncp out/* . 2>/dev/null\n{last}\n')
    exe.chmod(0o755)
    return str(exe)


@pytest.mark.parametrize('case,ids,cut,last,ok', [
    ('complete', IDS, False, 'exit 0', True),
    ('complete with floating-point notes', IDS, False, 'echo IEEE_UNDERFLOW_FLAG >&2; exit 1', True),
    ('killed after two stars', IDS[:2], False, 'kill -9 $$', False),
    ('killed after the last star', IDS, False, 'kill -9 $$', False),
    ('died with an exit code', IDS[:3], False, 'exit 2', False),
    ('stopped early without a sign', IDS[:3], False, 'exit 0', False),
    ('last model cut', IDS, True, 'exit 1', False),
    ('rows not sorted yet (several threads)', IDS[::-1], False, 'exit 1', False),
])
def test_only_complete_results_count(tmp_path, case, ids, cut, last, ok):
    (tmp_path / 'out').mkdir()
    write_grid(tmp_path / 'out', '1', ids, cut=cut)
    write_grid(tmp_path, '2')                                              # another grid of the run is not touched
    good, code, message = F.ferre_exe_worker([control(tmp_path), fake_ferre(tmp_path, last), False])
    assert good is ok and (ok or 'did not finish' in message)
    assert [os.path.exists(tmp_path / f'head.{e}1') for e in ('opf', 'mdl', 'nrd')] == [ok] * 3
    assert os.path.exists(tmp_path / 'head.opf2')
    assert (code == -signal.SIGKILL) == ('kill -9' in last)


def test_results_of_an_earlier_run_do_not_count(tmp_path):
    write_grid(tmp_path, '1')
    assert not F.ferre_exe_worker([control(tmp_path), fake_ferre(tmp_path, 'exit 0'), False])[0]


def merge(path, grids, **options):
    options.setdefault('min_grids_required', len(grids))
    return F.opfmerge('head', grids, path=str(path), wait_time=0, max_wait=1, cooldown=0, keep_failed=True, **options)


def test_rows_are_matched_by_identifier(tmp_path):
    write_grid(tmp_path, '1', lchi=0.5)
    write_grid(tmp_path, '2', IDS[::-1], teff=6500.0, lchi=0.1)             # the better grid, in another order
    assert set(merge(tmp_path, ['1', '2'])['chosen_grid'].values()) == {'2'}
    assert [x.split()[:3:2] for x in open(tmp_path / 'head.opf')] == [[i, f'{6500 + int(i):.1f}'] for i in IDS]
    assert [x.split()[0] for x in open(tmp_path / 'head.mdl')] == [f'{i}.2' for i in IDS]


@pytest.mark.parametrize('fault', [dict(ids=IDS[:3]), dict(cut=True), dict(ids=['11', '12', '13', '99'])])
@pytest.mark.parametrize('first', [False, True])
def test_an_incomplete_grid_is_not_merged(tmp_path, fault, first):
    (tmp_path / 'head.vrd').write_text(''.join(f'{i} 0\n' for i in IDS))
    bad, good = ('1', '2') if first else ('2', '1')
    write_grid(tmp_path, good, teff=6500.0, lchi=0.5)
    write_grid(tmp_path, bad, teff=6500.0, lchi=0.1, **fault)
    with pytest.raises(RuntimeError, match='Insufficient FERRE grids'):
        merge(tmp_path, ['1', '2'])
    result = merge(tmp_path, ['1', '2'], min_grids_required=1)
    assert result['grids_failed'] == [bad] and set(result['chosen_grid'].values()) == {good}


@pytest.mark.parametrize('dies', [True, False])
def test_mos_run_without_one_of_its_grids_fails(tmp_path, dies):
    """before, two grids of nine were enough for a product and exit code 0"""
    (tmp_path / 'out').mkdir()
    commands = []
    for g in '123':
        write_grid(tmp_path / 'out', g, teff=8000.0, lchi=float(g) / 10)
        commands.append([control(tmp_path, g, nml=f'input.nml_{g}'), None, True])
    exe = tmp_path / 'ferre.x'
    exe.write_text('#!/bin/sh\ng=${1##*_}\n' + ('[ $g = 1 ] && { head -2 out/head.opf1 > head.opf1; kill -9 $$; }\n' if dies else '') + 'cp out/*$g .\n')
    exe.chmod(0o755)
    for c in commands:
        c[1] = str(exe)
    run = lambda **k: F.fit_and_merge(commands, list('123'), ThreadPool(3), 'head', 'n', str(tmp_path), {}, wait_time=0, **k)
    if dies:
        with pytest.raises(RuntimeError, match='Insufficient FERRE grids'):
            run()
        assert not os.path.exists(tmp_path / 'head.opf')
        assert run(min_grids_required=2)['grids_failed'] == ['1']            # only on request
    else:
        assert run()['num_grids_used'] == 3
    assert inspect.signature(F.proc_ferre).parameters['min_grids_required'].default is None


@pytest.mark.parametrize('code,patch_fails', [(-9, True), (F.FERRE_TIMEOUT_CODE, True), (2, False)])
def test_ifu_bin_with_a_failed_grid_has_no_result(tmp_path, monkeypatch, code, patch_fails):
    tmpl, work = tmp_path / 't', tmp_path / 'w'
    tmpl.mkdir(), work.mkdir()
    for g in '134':                                                        # grid 2 has no template file: the others keep their numbers
        (tmpl / f'n_rweave{g}.hdr').write_text('x')
    asked, merged = [], []

    def worker(cmd):
        grid = cmd[0].rsplit('.nml', 1)[1]
        asked.append(grid)
        return (False, code, 'x') if grid == '3' else (True, 0, None)
    monkeypatch.setattr(F, 'ferre_exe_worker', worker)
    monkeypatch.setattr(F, 'head_synth', lambda f: {'N_OF_DIM': '3'})
    monkeypatch.setattr(F, 'opfmerge', lambda **kw: merged.append(kw) or {'success': True})
    monkeypatch.setattr(aps_ifu_ferre, 'parse_ferre_output_ifu', lambda *a: {'BIN_ID': 1})
    run = lambda grids: aps_ifu_ferre.run_ferre_on_bin(1, 'bin1', str(work), 'x', str(tmpl), list(grids), 'n', {'orig_setups': [''], 'targs_mode': 'IFU'})
    if patch_fails:
        with pytest.raises(aps_ifu_ferre.FerreTimeout):
            run('1234')
    else:
        assert run('1234') is None and asked == ['1', '3', '4']
    assert not merged
    assert run('124') == {'BIN_ID': 1} and merged[0]['grid_ids'] == ['1', '4']
