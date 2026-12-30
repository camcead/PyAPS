"""PCA-compressed FERRE grids: file made by tools/ferre_pca/build_pca.py, and the switch of the wrappers (off by default)."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from PyAPS import aps_ferre, aps_ferre_pca, aps_ifu_ferre, aps_runner

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('build_pca', ROOT / 'tools' / 'ferre_pca' / 'build_pca.py')
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

N_P = (6, 5, 4)
ARMS = {'BLUEL11': (700, 4000., 0.5, 1.8), 'REDL11': (900, 4300., 0.6, 2.3)}


def _full_grid(folder, name='m_rweave1-LIFU_%s'):
    x = np.stack(np.meshgrid(*[np.linspace(0, 1, n) for n in N_P], indexing='ij'), -1).reshape(-1, 3)
    out = []
    for arm, (npix, w0, dw, fwhm) in ARMS.items():
        wave = w0 + dw * np.arange(npix)
        lines = [1 - (0.2 + 0.1 * k * x[:, k % 3, None]) * np.exp(-0.5 * ((wave - w0 - 30 * (k + 1)) / (2 + k)) ** 2) for k in range(8)]
        flux = 10 ** (3 + 2 * x[:, :1]) * (1 + 0.3 * x[:, 1:2] * (wave - w0) / 500) * np.prod(lines, 0)
        stem = folder / (name % arm)
        flux.astype('<f4').tofile(str(stem) + '.unf')
        Path(str(stem) + '.hdr').write_text(
            f" &SYNTH\n ID = 'x'\n N_OF_DIM = 3\n N_P = {' '.join(map(str, N_P))}\n LABEL(1) = 'METALS'\n LABEL(2) = 'TEFF'\n LABEL(3) = 'LOGG'\n"
            f" LLIMITS = -5.0 3500.0 0.0\n STEPS = 0.5 250.0 0.5\n NPIX = {npix}\n WAVE = {w0} {dw}\n LOGW = 0\n RESOLUTION = 2500.0\n COMMENTS6 = 'FWHM:{fwhm}'\n /\n")
        out.append(str(stem) + '.hdr')
    return out


@pytest.fixture()
def grids(tmp_path, monkeypatch):
    monkeypatch.delenv(aps_ferre_pca.ENV, raising=False)
    full, pca = tmp_path / 'full', tmp_path / 'pca'
    full.mkdir(), pca.mkdir()
    files = _full_grid(full)
    names = [os.path.basename(f)[:-4] for f in files]
    for n in names:
        B.build(str(full), str(pca), n, 40, 0.3, 300)
    B.join(str(pca), *names)
    final = tmp_path / 'final'
    final.mkdir()
    B.publish(str(pca), str(final), verified=False)
    return files, final


def _read_as_ferre(hdr):
    """The numbers behind the namelist blocks, in the order FERRE reads them: mean, scale, then one row per component."""
    h = aps_ferre_pca.read_header(hdr)
    npca = [int(x) for x in h['NPCA'].split()]
    blocks = Path(hdr).read_text().split('\n /\n')
    assert len(blocks) - 1 == 1 + int(h['MULTI'])
    rows = [np.array(r.split(), float) for r in blocks[-1].strip().split('\n')]
    k = int(h['NPIX']) // len(npca)
    assert len(rows) == 2 + k and all(len(r) == sum(npca) for r in rows)
    coef = np.fromfile(hdr[:-4] + '.unf', '<f4').reshape(-1, int(h['NPIX']))
    w, ed = np.array(rows[2:]).T, np.r_[0, np.cumsum(npca)]
    return rows[0] + np.concatenate([coef[:, i * k:(i + 1) * k] @ w[ed[i]:ed[i + 1]].T for i in range(len(npca))], 1), h, blocks


def test_joined_file_expands_to_the_full_grids(grids):
    files, pca = grids
    model, h, blocks = _read_as_ferre(str(pca / 'p_rweave1-LIFU_BLUEL11+REDL11.hdr'))
    full = np.concatenate([np.fromfile(f[:-4] + '.unf', '<f4').reshape(np.prod(N_P), -1) for f in files], 1)
    assert np.abs(model / full - 1).max() < 1e-4
    # FERRE takes the wavelengths of every arm from its own block, with the number of expanded pixels
    for block, (npix, w0, dw, fwhm) in zip(blocks[1:3], ARMS.values()):
        assert f'NPIX = {npix}\n' in block + '\n' and f'WAVE = {w0} {dw}' in block and f'FWHM:{fwhm}' in block
    assert 'FWHM' in blocks[0]
    assert max(len(x) for b in blocks[:3] for x in b.split('\n')) < 2048        # header buffer of FERRE


def test_width_is_the_largest_within_the_bias_limit(grids, tmp_path):
    g = B.Grid(str(tmp_path / 'full' / 'm_rweave1-LIFU_BLUEL11'))
    best, tests = B.choose_widths(g, [8, 40], 0.3, nsamp=100, nnode=40)
    assert best
    for k, t in best.items():
        assert t['bias_rms'] <= 0.3 and t['width'] == max(x['width'] for x in tests if x['components'] == k and x['bias_rms'] <= 0.3)


def test_plan_gives_all_arms_the_same_number_of_components(grids, tmp_path):
    names = [os.path.basename(f)[:-4] for f in grids[0]]
    out = tmp_path / 'planned'
    out.mkdir()
    B.plan(str(tmp_path / 'full'), str(out), names, [8, 16, 40], 0.3)
    for n in names:
        B.build(str(tmp_path / 'full'), str(out), n)
    B.join(str(out), *names)
    assert len({json.loads((out / (n + '.json')).read_text())['components'] for n in names}) == 1


def test_builder_does_not_touch_the_full_grids(grids, tmp_path):
    with pytest.raises(SystemExit):
        B.build(str(tmp_path / 'full'), str(tmp_path / 'full'), 'm_rweave1-LIFU_BLUEL11', 40, 0.3, 300)


def _nml(files, ifu, tmp_path):
    return aps_ifu_ferre.mknml_ifu(files, str(tmp_path), 'bin0', '1', 3) if ifu else aps_ferre.mknml(files, str(tmp_path), 'x', '1', 3, setups=['BLUEL11', 'REDL11'])


@pytest.mark.parametrize('ifu', [False, True])
def test_switch(grids, tmp_path, monkeypatch, ifu):
    files, pca = grids
    off = _nml(files, ifu, tmp_path)
    assert [off[f'SYNTHFILE({i})'] for i in (1, 2)] == [f"'{f}'" for f in files]
    monkeypatch.setenv(aps_ferre_pca.ENV, str(pca))
    on = _nml(files, ifu, tmp_path)
    assert on['SYNTHFILE(1)'] == f"'{pca / 'p_rweave1-LIFU_BLUEL11+REDL11.hdr'}'" and 'SYNTHFILE(2)' not in on
    assert {k: v for k, v in on.items() if 'SYNTH' not in k} == {k: v for k, v in off.items() if 'SYNTH' not in k}
    assert aps_ferre_pca.synthfiles_for_run(files[:1]) == [str(pca / 'p_rweave1-LIFU_BLUEL11.hdr')]


def test_grid_without_or_with_wrong_pca_version_uses_the_full_files(grids, tmp_path, capsys):
    files, pca = grids
    other = [f.replace('rweave1', 'rweave6') for f in files]
    assert aps_ferre_pca.synthfiles_for_run(other, str(pca)) == other
    text = Path(files[0]).read_text()
    Path(files[0]).write_text(text.replace('STEPS = 0.5 250.0', 'STEPS = 0.5 200.0'))
    assert aps_ferre_pca.synthfiles_for_run(files, str(pca)) == files and 'STEPS differs' in capsys.readouterr().out
    Path(files[0]).write_text(text)
    unf = pca / 'p_rweave1-LIFU_BLUEL11+REDL11.unf'
    unf.write_bytes(unf.read_bytes()[:-4])
    assert aps_ferre_pca.synthfiles_for_run(files, str(pca)) == files and 'incomplete' in capsys.readouterr().out


def test_beside_the_full_grids_and_never_over_a_file(grids, tmp_path):
    files, final = grids
    names = sorted(x.name for x in final.iterdir())
    assert names == sorted(f'p_rweave1-LIFU_{a}.{e}' for a in ('BLUEL11', 'REDL11', 'BLUEL11+REDL11') for e in ('hdr', 'unf'))
    full = tmp_path / 'full'
    before = {f.name: f.read_bytes() for f in full.iterdir()}
    B.publish(str(tmp_path / 'pca'), str(full), verified=False)
    assert all((full / k).read_bytes() == v for k, v in before.items()) and (full / names[0]).exists()
    assert aps_ferre_pca.synthfiles_for_run(files, 'True') == [str(full / 'p_rweave1-LIFU_BLUEL11+REDL11.hdr')]
    with pytest.raises(SystemExit):
        B.publish(str(tmp_path / 'pca'), str(full), verified=False)          # the files are there already


def test_unverified_grid_is_not_published(grids, tmp_path):
    (tmp_path / 'other').mkdir()
    with pytest.raises(SystemExit):
        B.publish(str(tmp_path / 'pca'), str(tmp_path / 'other'))
    assert not list((tmp_path / 'other').iterdir())


def test_letters():
    assert os.path.basename(aps_ferre_pca.pca_file(['/x/n_rweave2-MOS_BLUEH11.hdr', '/x/n_rweave2-MOS_REDH11.hdr'], '/y')) == 'q_rweave2-MOS_BLUEH11+REDH11.hdr'


def test_enable_prefix_and_runner_option(tmp_path, monkeypatch):
    monkeypatch.setenv(aps_ferre_pca.ENV, '')
    for off in (None, '', 'None', 'False', False):
        assert aps_ferre_pca.enable(off) is None and not os.environ[aps_ferre_pca.ENV]
    with pytest.raises(FileNotFoundError):
        aps_ferre_pca.enable(tmp_path / 'missing')
    assert [aps_ferre_pca.full_prefix(x) for x in ('m', 'n')] == ['m', 'n'] and not os.environ[aps_ferre_pca.ENV]
    assert [aps_ferre_pca.full_prefix(x) for x in ('p', 'q')] == ['m', 'n'] and os.environ[aps_ferre_pca.ENV] == 'True'
    assert aps_ferre_pca.enable(tmp_path) == str(tmp_path) == os.environ[aps_ferre_pca.ENV]
    assert aps_ferre_pca.full_prefix('p') == 'm' and os.environ[aps_ferre_pca.ENV] == str(tmp_path)      # a folder stays
    assert aps_runner.pca_grids_arg({}) == '' == aps_runner.pca_grids_arg({'pca_grids_FR': 'False'})
    assert aps_runner.pca_grids_arg({'pca_grids_FR': 'True', 'regrid_FR': 'True'}) == ' --regrid True --pca_grids True'
    assert aps_runner.pca_grids_arg({'pca_grids_FR': '/a/b'}) == ' --pca_grids /a/b'


def test_record_of_the_build(grids, tmp_path):
    j = json.loads((tmp_path / 'pca' / 'm_rweave1-LIFU_BLUEL11.json').read_text())
    assert sum(j['npca']) == 700 and j['components'] == 40
