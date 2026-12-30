#!/usr/bin/env python
"""Spectra on the pixels of the FERRE grid, so that ferre.x does not interpolate every model (WINTER=0; off by default).

With WINTER=2 ferre.x interpolates every trial model to the observed wavelengths and looks for the right grid pixel from
the first one each time; that is about 90% of its CPU time. Here each spectrum is put once on the wavelengths of the grid
(they already are in the rest frame of the star), ferre.x compares pixel by pixel, and model and spectrum are put back on
the observed pixels afterwards, so the files that the rest of the pipeline reads keep their layout.

Flux: cubic (4 pixels), so little is smoothed; linear next to a masked pixel. A grid pixel is masked if one of its two
neighbours is. Error: that of the neighbours times sqrt(observed step / grid step), which keeps the information
content (sum of 1/sigma^2) when the two samplings differ.

Continuum: ferre.x divides model and spectrum by their running mean over NCONT grid pixels, one number for both arms, so its
width in Angstrom differs a little between arms and grids, and chi^2 grows with it. For the products and chi^2 the model is
therefore put back to what it was before that division (undo_continuum), and then both are divided by their own running mean over
the NCONT observed pixels of the present method: the same window for every grid.
Pixels without data (gaps between detectors) are filled with a straight line first, because the continuum is taken over them too.
"""
import os
import re

import numpy as np
from scipy.interpolate import CubicSpline

ENV = 'PYAPS_FERRE_REGRID'


def used_range(wave, grid, edge):
    """Shortest and longest wavelength of one arm that take part in the fit: the grid pixels inside the data without the
    first and last ``edge`` of them on a side where the grid goes on beyond the data (see ``regrid``)."""
    inside = np.flatnonzero((grid >= wave[0]) & (grid <= wave[-1]))
    if not len(inside):
        return np.inf, -np.inf
    low = grid[min(inside[0] + edge, len(grid) - 1)] if edge and inside[0] > 0 else wave[0]
    high = grid[max(inside[-1] - edge, 0)] if edge and inside[-1] < len(grid) - 1 else wave[-1]
    return low, high


def fill_gaps(flux, good, n=25):
    """Flux with a straight line over the masked pixels that have no data (0 or not finite), between the medians of the
    nearest ``n`` pixels with data on both sides. ferre.x takes the continuum over masked pixels too: with zeros in a gap
    between detectors it falls to half next to it, by an amount that depends on the width of the window and so on the grid."""
    empty = ~np.isfinite(flux) | (~good & (flux == 0))
    if not empty.any():
        return flux
    have = np.flatnonzero(~empty)
    if not len(have):
        return np.ones_like(flux)
    out = flux.copy()
    change = np.flatnonzero(np.diff(np.r_[0, empty.astype(int), 0]))
    for a, b in zip(change[::2], change[1::2]):
        k = np.searchsorted(have, a)
        left, right = have[max(k - n, 0):k], have[k:k + n]
        ends = [np.median(flux[j]) for j in (left, right) if len(j)]
        out[a:b] = np.interp(np.arange(a, b), [a - 1, b], [ends[0], ends[-1]])
    return out


def regrid(wave, flux, err, grid, large, edge=0):
    """One arm of one spectrum on the wavelengths ``grid``. Pixels with err >= 0.01 ``large`` are masked; so are grid
    pixels outside the data, and the first and last ``edge`` pixels inside it where the grid goes on beyond the data: the
    running mean of the model uses grid pixels there that the data do not have. Returns flux and error."""
    wave, flux, err, grid = (np.asarray(a, dtype=float) for a in (wave, flux, err, grid))
    n = len(wave)
    good = np.isfinite(flux) & np.isfinite(err) & (err > 0) & (err < 0.01 * large)
    filled = fill_gaps(flux, good)
    i = np.clip(np.searchsorted(wave, grid, side='right') - 1, 0, n - 2)
    t = (grid - wave[i]) / (wave[i + 1] - wave[i])
    inside = (t >= -1e-6) & (t <= 1 + 1e-6)
    t = np.clip(t, 0.0, 1.0)
    out = (1 - t) * filled[i] + t * filled[i + 1]
    a, b = i - 1, i + 2
    cubic = inside & (a >= 0) & (b < n)
    k = np.flatnonzero(cubic)
    k = k[good[a[k]] & good[i[k]] & good[i[k] + 1] & good[b[k]]]
    x, p = t[k], [filled[j[k]] for j in (a, i, i + 1, b)]
    out[k] = (-x * (x - 1) * (x - 2) / 6 * p[0] + (x + 1) * (x - 1) * (x - 2) / 2 * p[1]
              - (x + 1) * x * (x - 2) / 2 * p[2] + (x + 1) * x * (x - 1) / 6 * p[3])
    step = np.sqrt(np.median(np.diff(wave)) / np.median(np.diff(grid)))
    e2 = np.where(good, err, 0.0) ** 2
    sigma = np.sqrt((1 - t) * e2[i] + t * e2[i + 1]) * step
    on_left, on_right = t < 1e-6, t > 1 - 1e-6
    ok = inside & (good[i] | on_right) & (good[i + 1] | on_left)
    k = np.flatnonzero(inside)
    if edge and len(k):
        if k[0] > 0:
            ok[:k[0] + edge] = False
        if k[-1] < len(grid) - 1:
            ok[max(k[-1] + 1 - edge, 0):] = False
    return out, np.where(ok & (sigma > 0), sigma, large)


def regrid_arms(wave, flux, err, sizes, grids, large, edge=0):
    """All arms of one spectrum: ``sizes`` = observed pixels per arm (concatenated arrays), ``grids`` = wavelengths per arm."""
    edges = np.r_[0, np.cumsum(sizes)]
    parts = [regrid(wave[a:b], flux[a:b], err[a:b], g, large, edge) for a, b, g in zip(edges[:-1], edges[1:], grids)]
    return tuple(np.concatenate(p) for p in zip(*parts))


def back(wave, values, sizes, grids, cubic=False):
    """Values on the grid pixels, one row, on the observed wavelengths. ``cubic`` for a model: linear interpolation would
    smooth its lines, and more so with a coarser grid."""
    edges, start, out = np.r_[0, np.cumsum(sizes)], 0, []
    for a, b, g in zip(edges[:-1], edges[1:], grids):
        part = values[start:start + len(g)]
        out.append(CubicSpline(g, part)(np.clip(wave[a:b], g[0], g[-1])) if cubic else np.interp(wave[a:b], g, part))
        start += len(g)
    return np.concatenate(out)


def running_mean(x, n):
    """Continuum of ferre.x with CONT=3, NCONT=n: mean of n + 1 pixels, the end values repeated."""
    left = n // 2 + (n % 2)
    c = np.cumsum(np.r_[0.0, np.repeat(x[0], left), x, np.repeat(x[-1], n // 2)])
    return (c[n + 1:] - c[:-n - 1]) / (n + 1)


def undo_continuum(model, cont, n, steps=20):
    """Model before ferre.x divided it by its own running mean, from a first guess ``cont`` of that mean (the one of the
    spectrum): model = normalised model x running mean of model, solved by repeating it. What is left of the difference is
    much wider than the window, and the next running mean takes it out."""
    for _ in range(steps):
        cont = running_mean(model * cont, n)
    return model * cont


def ncont_on_grid(ncont, wave, sizes, grids):
    """NCONT that spans the same number of Angstrom on the grid as ``ncont`` observed pixels (mean over the arms)."""
    edges = np.r_[0, np.cumsum(sizes)]
    ratio = [np.median(np.diff(wave[a:b])) / np.median(np.diff(g)) for a, b, g in zip(edges[:-1], edges[1:], grids)]
    return int(round(ncont * float(np.mean(ratio))))


def enabled(value=None):
    """True if the switch is on: the argument, else the environment variable PYAPS_FERRE_REGRID (set by enable)."""
    text = os.environ.get(ENV, 'False') if value is None else value
    return str(text).strip().lower() == 'true'


def enable(value):
    """Set the switch for this process and its children (IFU workers); anything but 'True' leaves it as it is."""
    if enabled(value if value is not None else 'False'):
        os.environ[ENV] = 'True'


def lchi_of_ferre(flux, err, model, nov, used=None, large=np.inf):
    """
    LOG(chi^2/dof) as ferre.x writes it, for a normalised spectrum, its error and the normalised model on the same pixels.
    ``used``: pixels that took part in the fit. Those left out are given the mean chi^2 of the others (pixels with an error
    of ``large`` count as masked and stay at 0), so that grids with wider masked edges do not get a smaller chi^2 for it.
    """
    if used is not None:
        valid = err < 0.01 * large
        kept = valid & used
        if not kept.any():
            return 0.0
        err = np.where(used, err, np.inf)
        return lchi_of_ferre(flux, err, model, nov) + float(np.log10(valid.sum() / kept.sum()))
    n, positive = len(flux), flux > 0
    chi2 = np.sum(((flux - model)[positive] / err[positive]) ** 2) * n / max(positive.sum(), 1) / (n - nov + 1)
    return float(np.log10(chi2)) if chi2 > 0 else 0.0


def _write_rows(filename, rows):
    with open(filename, 'w') as f:
        for row in rows:
            np.asarray(row, dtype=float).tofile(f, sep=' ', format='%0.6e')
            f.write('\n')


def prepare(nml, root, k, ids, wave, flux, err, sizes, grids, large):
    """Change the control file ``nml`` of grid ``k`` to WINTER=0 and write its spectra. ``wave``, ``flux``, ``err``: one row
    per spectrum as in the .wav/.frd/.err files. Returns what ``finish`` needs."""
    job = dict(root=root, k=str(k), ids=[str(i) for i in ids], wave=np.atleast_2d(wave), flux=np.atleast_2d(flux), err=np.atleast_2d(err),
               sizes=list(sizes), grids=grids, nov=int(nml['NOV']), large=large)
    job['ncont_observed'] = int(nml['NCONT'])
    ncont = job['ncont'] = ncont_on_grid(int(nml['NCONT']), job['wave'][0], sizes, grids)
    edge = job['edge'] = (ncont + 1) // 2
    rows = [regrid_arms(w, f, e, sizes, grids, large, edge=edge) for w, f, e in zip(job['wave'], job['flux'], job['err'])]
    for ext, i in (('frd', 0), ('err', 1)):
        _write_rows(f'{root}.{ext}g{k}', [r[i] for r in rows])
    nml.pop('WFILE', None)
    nml.update(WINTER=0, NCONT=ncont, FFILE=f"'{root}.frdg{k}'", ERFILE=f"'{root}.errg{k}'",
               OFFILE=f"'{root}.mdlg{k}'", SFFILE=f"'{root}.nrdg{k}'")
    return job


def finish(job):
    """Model and normalised spectrum of ferre.x on the observed pixels (.mdl<k>, .nrd<k>), chi^2 in .opf<k> on them.

    The rows of the three output files are in the order in which ferre.x finished the spectra; the ids are in .opf<k>."""
    root, k = job['root'], job['k']
    with open(f'{root}.opf{k}') as f:
        lines = [x for x in f.read().split('\n') if x.strip()]
    row_of = {name: i for i, name in enumerate(job['ids'])}
    if sorted(x.split()[0] for x in lines) != sorted(job['ids']):
        raise RuntimeError(f'{root}.opf{k}: {len(lines)} results, not one for each of the {len(job["ids"])} spectra')
    models, spectra, out = [], [], []
    grid_edges = np.r_[0, np.cumsum([len(g) for g in job['grids']])]
    with open(f'{root}.mdlg{k}') as f:
        for line, model in zip(lines, f):
            i = row_of[line.split()[0]]
            wave, flux, err = job['wave'][i], job['flux'][i], job['err'][i]
            edges = np.r_[0, np.cumsum(job['sizes'])]
            arms = list(zip(edges[:-1], edges[1:], job['grids']))
            given = regrid_arms(wave, flux, err, job['sizes'], job['grids'], job['large'])[0]        # what ferre.x was given
            model = np.array(model.split(), dtype=float)
            model = np.concatenate([undo_continuum(model[a:b], running_mean(given[a:b], job['ncont']), job['ncont'])
                                    for a, b in zip(grid_edges[:-1], grid_edges[1:])])
            limits = [used_range(wave[a:b], g, job['edge']) for a, b, g in arms]
            used = np.concatenate([(wave[a:b] >= low) & (wave[a:b] <= high) for (a, b, _), (low, high) in zip(arms, limits)])
            model = back(wave, model, job['sizes'], job['grids'], cubic=True)
            filled = np.concatenate([fill_gaps(flux[a:b], err[a:b] < 0.01 * job['large']) for a, b, _ in arms])
            cont, model_cont = (np.concatenate([running_mean(x[a:b], job['ncont_observed']) for a, b, _ in arms]) for x in (filled, model))
            cont, model_cont = (np.where(c != 0, c, 1.0) for c in (cont, model_cont))
            model = model / model_cont
            models.append(model)
            spectra.append(flux / cont)
            # columns after the id: ndim parameters, ndim errors, cphot, median S/N, log chi^2, covariance
            field = 2 * job['nov'] + 3
            numbers = list(re.finditer(r'\S+', line))
            if float(numbers[1].group()) > -900 and len(numbers) > field:
                m = numbers[field]
                new = f"{lchi_of_ferre(flux / cont, np.where(err < 0.01 * job['large'], err / np.abs(cont), job['large']), model, job['nov'], used, job['large']):.4E}"
                line = line[:m.start()] + new.rjust(len(m.group())) + line[m.end():]
            out.append(line)
    if len(out) != len(lines):
        raise RuntimeError(f'{root}.mdlg{k}: {len(out)} models for {len(lines)} results')
    _write_rows(f'{root}.mdl{k}', models)
    _write_rows(f'{root}.nrd{k}', spectra)
    with open(f'{root}.opf{k}', 'w') as f:
        f.write('\n'.join(out) + '\n')
    for ext in ('mdlg', 'nrdg', 'frdg', 'errg'):
        if os.path.exists(f'{root}.{ext}{k}'):
            os.remove(f'{root}.{ext}{k}')
