"""Spectra on the pixels of the FERRE grid (WINTER=0) and the results back on the observed pixels."""
import os

import numpy as np
import pytest

from PyAPS import aps_ferre_regrid as R

LARGE = 1e18
W = 4000 + 0.25 * np.arange(2000)
G = 3990.1 + 0.2325 * np.arange(2300)


def _line(w, fwhm=1.3):
    return 100 * (1 - 0.6 * np.exp(-0.5 * ((w - 4200.3) / (fwhm / 2.355)) ** 2) - 0.3 * np.exp(-0.5 * ((w - 4350.77) / (fwhm / 2.355)) ** 2))


def test_flux_and_error():
    f, e = R.regrid(W, _line(W), np.full(W.size, 2.0), G, LARGE)
    inside = (G >= W[0]) & (G <= W[-1])
    assert np.abs(f - _line(G))[inside].max() < 0.1                     # 0.1% of the continuum
    assert np.all(e[~inside] == LARGE) and np.all(f > 0)
    # the information is that of the observed pixels
    assert np.sum(1 / e[inside] ** 2) == pytest.approx(W.size / 4, rel=0.002)


def test_noise_keeps_its_weight():
    rng = np.random.default_rng(1)
    f, e = R.regrid(W, 100 + rng.normal(0, 2, W.size), np.full(W.size, 2.0), G, LARGE)
    ok = e < LARGE
    assert 0.8 < np.std(f[ok]) / 2.0 < 1.0


def test_masked_pixels_stay_masked_and_do_not_leak():
    flux, err = _line(W), np.full(W.size, 2.0)
    flux[800:810], err[800:810] = 1e6, LARGE
    flux[900] = np.nan
    f, e = R.regrid(W, flux, err, G, LARGE)
    near = (G > W[799]) & (G < W[810])
    assert np.all(e[near] == LARGE) and np.isfinite(f).all()
    assert np.abs(f - _line(G))[e < LARGE].max() < 0.5


def test_edges_are_masked_only_where_the_grid_goes_on():
    err = np.full(W.size, 2.0)
    e = R.regrid(W, _line(W), err, G, LARGE, edge=25)[1]
    inside = np.flatnonzero((G >= W[0]) & (G <= W[-1]))
    assert np.all(e[inside[:25]] == LARGE) and e[inside[25]] < LARGE
    assert np.all(e[inside[-25:]] == LARGE) and e[inside[-26]] < LARGE
    e = R.regrid(W, _line(W), err, G[(G > 4010) & (G < 4400)], LARGE, edge=25)[1]      # the data go on on both sides
    assert np.all(e < LARGE)


def test_same_pixels_change_nothing():
    f, e = R.regrid(W, _line(W), np.full(W.size, 2.0), W, LARGE)
    np.testing.assert_allclose(f, _line(W), rtol=1e-9)
    np.testing.assert_allclose(e, 2.0, rtol=1e-6)


@pytest.mark.parametrize('n', [50, 51, 600])
def test_running_mean_is_that_of_ferre(n):
    x = np.random.default_rng(2).uniform(1, 2, 900)
    left, right = n // 2 + n % 2, n // 2                                # filter1.f90
    xx = np.r_[np.repeat(x[0], left), x, np.repeat(x[-1], right)]
    np.testing.assert_allclose(R.running_mean(x, n), [xx[j:j + n + 1].sum() / (n + 1) for j in range(x.size)], rtol=1e-10)


def test_prepare_and_finish(tmp_path):
    """ferre.x is played by a function that returns the model of the grid; the spectra finish in another order."""
    root, grids, sizes = str(tmp_path / 'x'), [G, 6000 + 0.26 * np.arange(1500)], [2000, 1400]
    wave = np.r_[W, 6010 + 0.25 * np.arange(1400)]
    truth = lambda w: _line(w) * (1 + 1e-4 * (w - 4000))
    rng, err = np.random.default_rng(3), np.full(3400, 1.0)
    flux = np.array([s * (truth(wave) + rng.normal(0, 1, 3400)) for s in (1, 7)])
    nml = dict(NOV=3, NCONT=50, WINTER=2, WFILE="'w'")
    job = R.prepare(nml, root, '1', [11, 22], [wave, wave], flux, [err, 7 * err], sizes, grids, LARGE)
    assert nml['WINTER'] == 0 and 'WFILE' not in nml and nml['FFILE'] == f"'{root}.frdg1'" and nml['OFFILE'] == f"'{root}.mdlg1'"
    assert nml['NCONT'] == round(50 * (0.25 / 0.2325 + 0.25 / 0.26) / 2)
    given = np.loadtxt(root + '.frdg1')
    assert given.shape == (2, G.size + 1500)
    model = np.concatenate([truth(g) / R.running_mean(truth(g), nml['NCONT']) for g in grids])
    R._write_rows(root + '.mdlg1', [model, model])
    head = '  4.0E+00  5.0E+03  2.0E+00  1.0E-01  5.0E+01  2.0E-01  0.0E+00  3.0E+01  9.9999E+00  1.0E-02\n'
    with open(root + '.opf1', 'w') as f:
        f.write('  22 ' + head + '  11 ' + head)
    R.finish(job)
    mdl, nrd = np.loadtxt(root + '.mdl1'), np.loadtxt(root + '.nrd1')
    assert mdl.shape == nrd.shape == (2, 3400)
    np.testing.assert_allclose(nrd[0, 40:1960], flux[1, 40:1960] / R.running_mean(flux[1, :2000], 50)[40:1960], rtol=2e-2)    # row 0 is spectrum 22
    rows = [x.split() for x in open(root + '.opf1')]
    assert [r[0] for r in rows] == ['22', '11'] and rows[0][10] == '1.0E-02' and rows[0][2] == '5.0E+03'
    assert abs(float(rows[0][9])) < 0.03 and abs(float(rows[1][9])) < 0.03      # log chi^2 of a perfect model is about 0
    assert not os.path.exists(root + '.frdg1')


def test_every_spectrum_has_its_own_wavelengths(tmp_path):
    """Rows may be shifted by different velocities: all lines land on the rest wavelengths of the grid in the one interpolation."""
    z, rest = np.array([0.0, 300.0, -250.0]) / 299792.458, 3990 + 0.25 * np.arange(2100)
    wave = rest[None, :] * 1.0 / (1 + z[:, None])                       # rest wavelengths of the same observed pixels
    flux = np.array([_line(w) for w in wave])
    root, nml = str(tmp_path / 'v'), dict(NOV=3, NCONT=50, WINTER=2)
    R.prepare(nml, root, '1', [1, 2, 3], wave, flux, np.ones_like(flux), [2100], [G], LARGE)
    f, e = np.loadtxt(root + '.frdg1'), np.loadtxt(root + '.errg1')
    for a, b in zip(f, e):
        assert (b < LARGE).sum() > 2000 and np.abs(a - _line(G))[b < LARGE].max() < 0.1


def test_switch(monkeypatch):
    monkeypatch.setenv(R.ENV, 'False')
    assert not R.enabled()
    R.enable(None)
    assert not R.enabled()
    R.enable('True')
    assert R.enabled()

@pytest.mark.parametrize('gap', [False, True])
@pytest.mark.parametrize('ncont,step,steps', [(50, 0.5, (0.45, 0.62)), (600, 0.05, (0.0386, 0.063))])
def test_model_and_spectrum_have_the_same_continuum(tmp_path, ncont, step, steps, gap):
    """One NCONT for two arms with different steps, as for the HR grids 2-4 (windows of 776 and 489 observed pixels for 600): a
    noiseless star must still have chi^2 near 0, also in a broad line, and for every grid alike. ``gap``: no data (flux 0) between two detectors."""
    root, n = str(tmp_path / 'c'), 5000
    arms = [4100 + step * np.arange(n), 6200 + step * np.arange(n)]
    star = lambda w, c: 100 * (1 + 1e-4 * (w - 5000)) * (1 - 0.7 / (1 + ((w - c) / (12 * step)) ** 2) - 0.4 * np.exp(-0.5 * ((w - c - 200 * step) / (3 * step)) ** 2))
    centres = [a.mean() for a in arms]
    grids = [np.arange(a[0] - 40 * step, a[-1] + 40 * step, s) for a, s in zip(arms, steps)]
    wave, flux = np.concatenate(arms), np.concatenate([star(a, c) for a, c in zip(arms, centres)])
    nml = dict(NOV=3, NCONT=ncont, WINTER=2)
    err, hole = np.full(2 * n, 1.0), slice(n + 3000, n + 3000 + 2 * ncont)
    if gap:
        flux[hole], err[hole] = 0.0, LARGE
    job = R.prepare(nml, root, '1', [1], [wave], [flux], [err], [n, n], grids, LARGE)          # S/N 100
    R._write_rows(root + '.mdlg1', [np.concatenate([star(g, c) / R.running_mean(star(g, c), nml['NCONT']) for g, c in zip(grids, centres)])])
    with open(root + '.opf1', 'w') as f:
        f.write('1 0. 5000. 4. 0.1 50. 0.1 0. 100. 9.9 ' + ' '.join(['1.'] * 9) + '\n')
    R.finish(job)
    assert 10 ** float(open(root + '.opf1').read().split()[9]) < 0.01                                           # was 0.14 and 0.33
    mdl, nrd = np.loadtxt(root + '.mdl1'), np.loadtxt(root + '.nrd1')
    middle = np.r_[ncont:n - ncont, n + ncont:2 * n - ncont]
    if gap:
        middle = middle[err[middle] < LARGE]
    assert np.abs(mdl - nrd)[middle].max() < (0.01 if gap else 0.001)


def test_fill_gaps():
    flux = np.r_[np.full(50, 10.0), np.zeros(9), np.full(50, 20.0), [np.nan]]
    out = R.fill_gaps(flux, np.r_[np.full(50, True), np.full(9, False), np.full(51, True)])
    np.testing.assert_allclose(out[50:59], 10 + np.arange(1, 10))
    assert out[-1] == 20 and (out[:50] == 10).all() and flux[50] == 0
    flux[60] = 0                                                                # a valid pixel may be 0
    assert R.fill_gaps(flux, np.full(110, True))[60] == 0
    assert (R.fill_gaps(np.full(5, np.nan), np.zeros(5, bool)) == 1).all()


def test_same_chi2_for_a_wrong_model_on_every_grid(tmp_path):
    """The same model on grids with other steps, so with other continuum windows, must get the same chi^2: the best grid is chosen by it."""
    n, rng = 4000, np.random.default_rng(8)
    wave, x = 4100 + 0.5 * np.arange(n), rng.uniform(4080, 6120, 150)
    star = lambda w, depth: 100 * (1 - depth * np.exp(-0.5 * ((w[:, None] - x) / 2.5) ** 2).sum(1).clip(0, 1.5))
    chi2 = []
    for k, step in enumerate((0.42, 0.5, 0.58)):
        root, grid = str(tmp_path / f'g{k}'), np.arange(4080, 6120, step)
        nml = dict(NOV=3, NCONT=50, WINTER=2)
        job = R.prepare(nml, root, '1', [1], [wave], [star(wave, 0.5)], [np.full(n, 1.0)], [n], [grid], LARGE)
        nml['NCONT'] = job['ncont'] = 50                                        # one number for two arms: here it does not fit
        R._write_rows(root + '.mdlg1', [star(grid, 0.4) / R.running_mean(star(grid, 0.4), 50)])
        open(root + '.opf1', 'w').write('1 0. 5000. 4. 0.1 50. 0.1 0. 100. 9.9 ' + ' '.join(['1.'] * 9) + '\n')
        R.finish(job)
        chi2.append(10 ** float(open(root + '.opf1').read().split()[9]))
    assert chi2[1] > 2 and np.ptp(chi2) / chi2[1] < 0.02, chi2


def test_masked_edges_do_not_lower_chi2():
    rng = np.random.default_rng(6)
    flux, err, model = 1 + rng.normal(0, 0.05, 4000), np.full(4000, 0.05), np.ones(4000)
    err[1000:1400] = LARGE                                                                                      # masked in every grid
    every = R.lchi_of_ferre(flux, err, model, 3)
    for edge in (0, 100, 400):
        used = np.r_[np.zeros(edge, bool), np.ones(4000 - 2 * edge, bool), np.zeros(edge, bool)]
        assert R.lchi_of_ferre(flux, err, model, 3, used, LARGE) == pytest.approx(every, abs=0.012)
    assert R.lchi_of_ferre(flux, np.where(used, err, LARGE), model, 3) < every - 0.08                           # without the correction


def test_result_for_every_spectrum_or_none(tmp_path):
    root, err = str(tmp_path / 'm'), np.full(W.size, 1.0)
    job = R.prepare(dict(NOV=3, NCONT=50, WINTER=2), root, '1', [1, 2], [W, W], [_line(W)] * 2, [err] * 2, [W.size], [G], LARGE)
    R._write_rows(root + '.mdlg1', [np.ones(G.size)])
    open(root + '.opf1', 'w').write('1 0. 5000. 4. 0.1 50. 0.1 0. 100. 0.1 ' + ' '.join(['1.'] * 9) + '\n')
    with pytest.raises(RuntimeError, match='not one for each'):
        R.finish(job)
    assert not os.path.exists(root + '.mdl1')
