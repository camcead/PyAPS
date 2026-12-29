#!/usr/bin/env python
"""Build PCA-compressed FERRE grids (NPCA) from full .hdr/.unf grids.

  build_pca.py plan   GRIDDIR OUTDIR NAME [NAME ...]        choose components and section widths; all arms of one grid together
  build_pca.py build  GRIDDIR OUTDIR NAME [NAME ...]        one PCA grid per full grid (one arm), same file name
  build_pca.py join   OUTDIR NAME1 NAME2                    one file for the two arms of a run: <grid>-<MODE>_<ARM1>+<ARM2>
                                                            (FERRE cannot read two PCA files in one run)
  build_pca.py publish OUTDIR DEST                          copy the finished files with their final names (m_ -> p_, n_ -> q_), for
                                                            example into the folder of the full grids; no file is overwritten
  build_pca.py verify GRIDDIR OUTDIR NAME [NAME ...]        rebuild every spectrum and compare with the full grid

The basis is uncentred (mean = 0) and made from spectra divided by their mean flux in the section, and the coefficients
belong to the unscaled flux: F = W c exactly as F itself scales. The Bezier interpolation of FERRE is linear in F, so
interpolating c and expanding gives the same spectrum as interpolating F, up to the truncation.
Section width: the largest one whose truncation biases the parameters by less than --bias (rms, in noise sigma) at the
reference S/N per pixel of the setup (LR 100, HR 50; photon noise)."""
import argparse, os, re, shutil, sys, json, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import uniform_filter1d

WIDTHS = (128, 192, 256, 320, 384, 448, 512, 640, 768, 1024, 1536, 2048, 3072, 4096)


def head(stem):
    """first namelist block of a grid header as text lines and as a dict"""
    lines, h = [], {}
    with open(stem + '.hdr') as f:
        next(f)
        for l in f:
            if l.strip() == '/':
                break
            lines.append(l.rstrip())
            if '=' in l:
                k, v = l.split('=', 1); h[k.strip()] = v.strip()
    return lines, h


class Grid:
    def __init__(self, stem):
        self.stem = stem; self.lines, self.h = head(stem)
        self.npix = int(self.h['NPIX']); self.n_p = np.array([int(x) for x in self.h['N_P'].split()]); self.ntot = int(np.prod(self.n_p))
        self.steps = np.array([float(x) for x in self.h['STEPS'].split()])
        if int(self.h.get('TRANSPOSED', 0)) or int(self.h.get('MULTI', 0)) or 'NPCA' in self.h:
            sys.exit(stem + ': transposed, multi or PCA grid: not supported as input')
        if os.path.getsize(stem + '.unf') != 4 * self.npix * self.ntot:
            sys.exit(stem + ': file size does not match N_P x NPIX x 4')
        self.fd = os.open(stem + '.unf', os.O_RDONLY)
        self.ncont = 600 if re.search(r'_(BLUE|GREEN|RED)H', stem) else 50   # as mknml of aps_ferre.py
        self.snr = 50. if self.ncont == 600 else 100.

    def rows(self, start, n):
        b = 4 * self.npix * n; out = bytearray(); off = 4 * self.npix * start
        while len(out) < b:
            r = os.pread(self.fd, b - len(out), off + len(out))
            if not r: raise IOError(self.stem)
            out += r
        return np.frombuffer(out, '<f4').reshape(n, self.npix)

    def take(self, rec):
        with ThreadPoolExecutor(16) as ex:
            return np.stack(list(ex.map(lambda i: self.rows(int(i), 1)[0], rec)))

    def blocks(self, mb=256, workers=4):
        n = max(1, mb * 1024**2 // (4 * self.npix)); starts = list(range(0, self.ntot, n))
        with ThreadPoolExecutor(workers) as ex:                          # read ahead, bounded memory
            for i in range(0, len(starts), workers):
                for s, x in zip(starts[i:i + workers], ex.map(lambda s: self.rows(s, min(n, self.ntot - s)), starts[i:i + workers])):
                    yield s, x


def edges(npix, w):
    return np.linspace(0, npix, max(1, round(npix / w)) + 1).astype(int)


def moment(a, s, e):
    x = a[:, s:e].astype('f8'); x /= x.mean(1, keepdims=True)
    return x.T @ x


def basis(m, k):
    lam, v = np.linalg.eigh(m); return v[:, ::-1][:, :k], lam[::-1]


def choose_widths(g, ks, bias, seed=11, nsamp=5000, nnode=250):
    """For every number of components in `ks`: the largest section width that keeps the truncation bias below `bias`.
    Returns {K: test} (K left out if no width does) and the list of all tests."""
    rng = np.random.default_rng(seed); nd = len(g.n_p); ks = sorted(ks)
    samp = g.take(np.sort(rng.choice(g.ntot, min(nsamp, g.ntot), replace=False)))
    node = np.stack([rng.integers(0, m, nnode) for m in g.n_p], 1)
    lo = np.repeat(node[:, None], nd, 1); hi = lo.copy()
    for d in range(nd):
        lo[:, d, d] = np.maximum(node[:, d] - 1, 0); hi[:, d, d] = np.minimum(node[:, d] + 1, g.n_p[d] - 1)
    rec = np.ravel_multi_index(np.concatenate([node[:, None], lo, hi], 1).reshape(-1, nd).T, g.n_p)
    uniq, inv = np.unique(rec, return_inverse=True)
    f = g.take(uniq)[inv].reshape(nnode, 1 + 2 * nd, g.npix).astype('f8')
    cont = lambda x: uniform_filter1d(x, g.ncont + 1, axis=-1, mode='nearest')
    nrm = f / cont(f); c = cont(f[:, 0]); wt = g.snr**2 * np.minimum(c / np.median(c, 1, keepdims=True), 4)
    dn = (hi - lo)[:, range(nd), range(nd)]
    j = (nrm[:, 1 + nd:] - nrm[:, 1:1 + nd]) / dn[..., None]; jw = j * wt[:, None]
    cov = np.linalg.pinv(np.einsum('ndp,nep->nde', jw, j)); sig = np.sqrt(np.einsum('ndd->nd', cov))
    tests, best, alive = [], {}, set(ks)
    for w in [x for x in WIDTHS if x <= g.npix]:
        ed = edges(g.npix, w); use = [k for k in ks if k in alive and np.diff(ed).min() >= 1.5 * k]
        if not use: continue
        r = {k: np.empty_like(f[:, 0]) for k in use}
        for s, e in zip(ed[:-1], ed[1:]):
            v, _ = basis(moment(samp, s, e), max(use)); co = f[:, 0, s:e] @ v
            for k in use: r[k][:, s:e] = co[:, :k] @ v[:, :k].T
        for k in use:
            d = r[k] / cont(r[k]) - nrm[:, 0]; b = np.einsum('nde,ne->nd', cov, np.einsum('ndp,np->nd', jw, d)); z = np.abs(b / sig)
            t = dict(components=k, width=int(w), sections=len(ed) - 1, bias_rms=float(np.sqrt((z**2).mean())), bias_99=float(np.percentile(z, 99)), bias_max=float(z.max()),
                     median_abs_bias=[float(x) for x in np.median(np.abs(b), 0) * g.steps], p99_abs_bias=[float(x) for x in np.percentile(np.abs(b), 99, 0) * g.steps],
                     noise_weighted_rms_median=float(np.median(np.sqrt((d**2 * wt).mean(1)) / g.snr)))
            tests.append(t)
            if t['bias_rms'] <= bias: best[k] = t
            else: alive.discard(k)
    return best, tests


def plan(griddir, outdir, names, ks, bias):
    """One number of components for all arms of a grid (they are joined later), the one with the lowest cost of a model:
    coefficients x 4**ndim (interpolation) + pixels x K (expansion). Written to _build/<name>.plan.json."""
    gs = [Grid(os.path.join(griddir, n)) for n in names]; res = []
    for g, n in zip(gs, names):
        best, tests = choose_widths(g, [k for k in ks if k <= g.ntot], bias); res.append((best, tests)); print(n, {k: v['width'] for k, v in best.items()}, flush=True)
    common = set.intersection(*[set(b) for b, _ in res])
    if not common: sys.exit(f'{names}: no number of components in {ks} keeps the bias below {bias} in every arm')
    cost = {k: sum(b[k]['sections'] * k * 4**len(g.n_p) + g.npix * k for g, (b, _) in zip(gs, res)) for k in common}
    k = min(cost, key=cost.get); full = sum(g.npix * 4**len(g.n_p) for g in gs)
    for (b, t), n in zip(res, names):
        json.dump(dict(components=k, chosen=b[k], relative_cost=cost[k] / full, cost={str(a): cost[a] / full for a in sorted(cost)}, tests=t), open(os.path.join(work(outdir), n + '.plan.json'), 'w'), indent=1)
    print(names, 'K', k, 'cost relative to the full grid %.3f' % (cost[k] / full), flush=True)


def work(outdir):
    d = os.path.join(outdir, '_build'); os.makedirs(d, exist_ok=True); return d


def nml_block(lines, h, drop, add):
    keep = [l for l in lines if l.split('=')[0].strip() not in drop]
    return ' &SYNTH\n' + '\n'.join(keep + [f' {k} = {v}' for k, v in add]) + '\n /\n'


def wrap(vals, n=12):
    return '\n   '.join(' '.join(map(str, vals[i:i + n])) for i in range(0, len(vals), n))


def write_header(path, arms, npca, k, w, extra=()):
    """arms: [(lines, dict)]; first block describes the PCA file, then one block per arm (MULTI)"""
    l0, h0 = arms[0]; ncoef = k * len(npca)
    drop = ('NPIX', 'MULTI', 'NPCA')
    with open(path + '.tmp', 'w') as f:
        f.write(nml_block(l0, h0, drop, [('NPIX', ncoef), ('MULTI', len(arms)), ('NPCA', wrap(npca)), *extra]))
        for l, h in arms:
            f.write(nml_block(l, h, drop, [('NPIX', h['NPIX'])]))
        tot = int(np.sum(npca)); assert w.shape == (tot, k)
        f.write(' '.join(['0.0'] * tot) + '\n' + ' '.join(['1.0'] * tot) + '\n')     # meanspca; vpca (scale of the projection: 1 for an orthonormal basis)
        for i in range(k):
            f.write(' '.join(f'{x:.8e}' for x in w[:, i]) + '\n')
    os.replace(path + '.tmp', path)


def build(griddir, outdir, name, k=None, bias=0.3, width=None):
    t0 = time.time(); g = Grid(os.path.join(griddir, name)); out = os.path.join(outdir, name)
    if os.path.realpath(outdir) == os.path.realpath(griddir): sys.exit('the output folder must not be the grid folder')
    if os.path.exists(out + '.json'): print(name, 'exists'); return
    if width: best, tests, kk = dict(width=width), [], min(k, g.ntot, g.npix)
    else:
        pl = json.load(open(os.path.join(work(outdir), name + '.plan.json'))); best, tests, kk = pl['chosen'], pl['tests'], pl['components']
    print(name, 'npix', g.npix, 'spectra', g.ntot, 'K', kk, 'width', best['width'], flush=True)
    ed = edges(g.npix, best['width']); sec = list(zip(ed[:-1], ed[1:])); m = [np.zeros((e - s, e - s)) for s, e in sec]
    lohi = [np.inf, -np.inf]
    for _, x in g.blocks():
        if not np.isfinite(x).all() or x.min() < 0: sys.exit(name + ': bad fluxes in the full grid')
        lohi = [min(lohi[0], float(x.min())), max(lohi[1], float(x.max()))]
        for i, (s, e) in enumerate(sec): m[i] += moment(x, s, e)
    v = [basis(a, kk)[0] for a in m]; w = np.zeros((g.npix, kk))
    for (s, e), a in zip(sec, v): w[s:e] = a
    with open(out + '.unf.tmp', 'wb') as f:
        for _, x in g.blocks():
            c = np.concatenate([x[:, s:e].astype('f8') @ a for (s, e), a in zip(sec, v)], 1); c.astype('<f4').tofile(f)
    os.replace(out + '.unf.tmp', out + '.unf')
    write_header(out + '.hdr', [(g.lines, g.h)], np.diff(ed), kk, w)
    np.save(os.path.join(work(outdir), name + '.basis.npy'), w.astype('f4'))
    json.dump(dict(name=name, components=kk, chosen=best, tests=tests, tolerance=bias, snr=g.snr, npix=g.npix, spectra=g.ntot, npca=[int(x) for x in np.diff(ed)],
                   flux_range=lohi, full_bytes=4 * g.npix * g.ntot, pca_bytes=os.path.getsize(out + '.unf') + os.path.getsize(out + '.hdr'), seconds=round(time.time() - t0)),
              open(out + '.json', 'w'), indent=1)
    print(name, 'written; ratio %.1f' % (g.npix / kk / len(sec)), 'time %.0f s' % (time.time() - t0), flush=True)


def join(outdir, n1, n2):
    s1, s2 = (os.path.join(outdir, n) for n in (n1, n2)); out = s1 + '+' + n2.rsplit('_', 1)[1]
    if os.path.exists(out + '.json'): print(out, 'exists'); return
    j1, j2 = (json.load(open(s + '.json')) for s in (s1, s2)); k = j1['components']
    if k != j2['components']: sys.exit('the arms have different numbers of components')
    (l1, h1), (l2, h2) = (strip_pca(*head(s), j) for s, j in ((s1, j1), (s2, j2)))
    w = np.concatenate([np.load(os.path.join(work(outdir), n + '.basis.npy')) for n in (n1, n2)])
    a, b = (np.memmap(s + '.unf', '<f4', 'r').reshape(j['spectra'], -1) for s, j in ((s1, j1), (s2, j2)))
    with open(out + '.unf.tmp', 'wb') as f:
        for i in range(0, len(a), 5000): np.concatenate([a[i:i + 5000], b[i:i + 5000]], 1).tofile(f)
    os.replace(out + '.unf.tmp', out + '.unf')
    write_header(out + '.hdr', [(l1, h1), (l2, h2)], j1['npca'] + j2['npca'], k, w)
    json.dump(dict(name=os.path.basename(out), arms=[n1, n2], components=k, spectra=j1['spectra'], npca=j1['npca'] + j2['npca']), open(out + '.json', 'w'), indent=1)
    print(out, 'written', flush=True)


LETTER = {'m': 'p', 'n': 'q'}


def publish(outdir, dest, verified=True):
    """All or nothing: stops before the first copy if a grid was not verified, is incomplete or exists in ``dest``."""
    todo, bad = [], []
    for f in sorted(x for x in os.listdir(outdir) if x.endswith('.json')):
        n = f[:-5]; j = json.load(open(os.path.join(outdir, f))); _, h = head(os.path.join(outdir, n))
        ok = [json.load(open(os.path.join(outdir, a + '.json'))) for a in j['arms']] if 'arms' in j else [j]
        if verified and not all('verify' in x for x in ok): bad.append(n + ': not verified')
        if os.path.getsize(os.path.join(outdir, n + '.unf')) != 4 * int(h['NPIX']) * j['spectra']: bad.append(n + ': incomplete')
        for e in ('.unf', '.hdr'):                                # the header last: no header, no grid
            new = os.path.join(dest, LETTER[n[0]] + n[1:] + e); todo.append((os.path.join(outdir, n + e), new))
            if os.path.lexists(new): bad.append(new + ' exists')
    if bad: sys.exit('nothing copied:\n' + '\n'.join(bad))
    for a, b in todo:
        shutil.copyfile(a, b + '.part')
        if os.path.getsize(a) != os.path.getsize(b + '.part'): sys.exit(b + ': copy is incomplete')
        os.rename(b + '.part', b)
    print(len(todo), 'files copied to', dest)


def strip_pca(lines, h, j):
    """header block of the arm in uncompressed pixels, from its PCA header"""
    txt = '\n'.join(lines); txt = txt[:txt.index(' NPIX = ')].rstrip()
    return txt.split('\n'), dict(h, NPIX=str(j['npix']))


def verify(griddir, outdir, name):
    g = Grid(os.path.join(griddir, name)); out = os.path.join(outdir, name); j = json.load(open(out + '.json')); w = np.load(os.path.join(work(outdir), name + '.basis.npy')).astype('f8')
    c = np.memmap(out + '.unf', '<f4', 'r').reshape(g.ntot, -1); k = j['components']; ed = np.r_[0, np.cumsum(j['npca'])]; q = np.empty(g.ntot); p = np.empty(g.ntot)
    for s0, x in g.blocks():
        cc = c[s0:s0 + len(x)].astype('f8')
        r = np.concatenate([cc[:, i * k:(i + 1) * k] @ w[ed[i]:ed[i + 1]].T for i in range(len(ed) - 1)], 1); x = x.astype('f8')
        cx, cr = (uniform_filter1d(y, g.ncont + 1, axis=1, mode='nearest') for y in (x, r)); d = r / cr - x / cx
        wt = np.minimum(cx / np.median(cx, 1, keepdims=True), 1); q[s0:s0 + len(x)] = np.sqrt((d**2 * wt).mean(1)); p[s0:s0 + len(x)] = np.abs(d * np.sqrt(wt)).max(1)
    i = int(q.argmax()); node = np.array(np.unravel_index(i, g.n_p)); ll = np.array([float(x) for x in g.h['LLIMITS'].split()])
    res = dict(all_spectra=g.ntot, rms_median=float(np.median(q)), rms_99=float(np.percentile(q, 99)), rms_max=float(q.max()), pixel_99=float(np.percentile(p, 99)), worst_at=[float(x) for x in ll + node * g.steps])
    j['verify'] = res; json.dump(j, open(out + '.json', 'w'), indent=1); print(name, 'VERIFY', res, flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('cmd', choices=['plan', 'build', 'join', 'verify', 'publish']); a.add_argument('args', nargs='+')
    a.add_argument('-k', default='16,24,32,48,64,96,128', help='components per section to try (the same in every section: FERRE needs it)')
    a.add_argument('--bias', type=float, default=0.3); a.add_argument('--width', type=int, help='build without a plan: this width and the first number of -k')
    o = a.parse_args()
    ks = [int(x) for x in o.k.split(',')]
    if o.cmd == 'join': join(*o.args)
    elif o.cmd == 'publish': publish(*o.args)
    elif o.cmd == 'plan': plan(o.args[0], o.args[1], o.args[2:], ks, o.bias)
    else:
        for n in o.args[2:]:
            build(o.args[0], o.args[1], n, ks[0], o.bias, o.width) if o.cmd == 'build' else verify(o.args[0], o.args[1], n)
