#!/usr/bin/env python
"""Full grid against PCA grid on synthetic spectra.
synth_test.py GRIDDIR PCADIR BASE ARM1[,ARM2] WAVFILE OUT [--n 40] [--snr 20,50,100] [--full EXE] [--pca EXE] [--threads 8]
BASE e.g. m_rweave1-MOS ; WAVFILE: .wav of a real run of the same setup (observed wavelengths)."""
import argparse, glob, os, re, subprocess, json, resource, time
import numpy as np
from build_pca import head
from PyAPS import aps_ferre_regrid as rg
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d as uf
P = argparse.ArgumentParser(); [P.add_argument(x) for x in ('grid', 'pca', 'base', 'arms', 'wav', 'out')]
P.add_argument('--n', type=int, default=40); P.add_argument('--snr', default='20,50,100'); P.add_argument('--threads', type=int, default=8)
P.add_argument('--ferre', required=True, help='the installed, unmodified ferre.x'); P.add_argument('--modes', default='full2,full0,pca0')
P.add_argument('--truth', default='', help='folder of the grids that make the synthetic spectra; default: the grids under test'); P.add_argument('--keep', default=''); a = P.parse_args(); a.full = a.exe = a.ferre; a.grid, a.pca = os.path.abspath(a.grid), os.path.abspath(a.pca); arms = a.arms.split(','); os.makedirs(a.out, exist_ok=True); out = os.path.abspath(a.out)
full = [f'{a.grid}/{a.base}_{x}' for x in arms]; pca = f'{a.pca}/{a.base}_' + '+'.join(arms); hs = [head(f)[1] for f in full]; h = hs[0]
n_p = np.array([int(x) for x in h['N_P'].split()]); nd = len(n_p); ll = np.array([float(x) for x in h['LLIMITS'].split()]); st = np.array([float(x) for x in h['STEPS'].split()]); span = st * (n_p - 1)
gid = re.search(r'rweave(\d)', a.base).group(1)
order = ({'4': 2, '5': 1} if a.base[0] == 'n' else {'5': 2}).get(gid, 3)
waves = [float(h_['WAVE'].split()[0]) + float(h_['WAVE'].split()[1]) * np.arange(int(h_['NPIX'])) for h_ in hs]
wav = np.array([float(x) for x in open(a.wav).readline().split()]); cut = np.r_[0, np.cumsum([len(open(glob.glob(f'{a.wav[:-4]}-{x}.w*')[0]).readline().split()) for x in arms])]; assert cut[-1] == len(wav), (cut, len(wav))   # start of the second arm
w_ = [x[(x > g[0] + 1) & (x < g[-1] - 1)] for x, g in zip(np.split(wav, cut[1:-1]), waves)]; sizes = [len(x) for x in w_]; wav = np.concatenate(w_); ncont = 600 if arms[0].split('L')[0] != arms[0] and 'H11' in arms[0] else 50
snrs = [float(x) for x in a.snr.split(',')]; rng = np.random.default_rng(3); n = a.n
p = rng.uniform(0.001, 0.998, (n, nd)); edge = rng.random((n, nd)) < 0.15; p = np.where(edge, np.where(rng.random((n, nd)) < .5, p * 0.4 / (n_p - 1), 1 - .002 - p * .4 / (n_p - 1)), p)
phys = ll + p * span
fw = np.concatenate([np.full(int(x['NPIX']), max(.3, .5 * float(re.search(r'FWHM:([\d.]+)', ' '.join(x.values())).group(1)) / float(x['WAVE'].split()[1]))) for x in hs])
def files(tag, rows, par, flux, err):
    r = f'{out}/{tag}'
    with open(r + '.vrd', 'w') as f: [f.write(f's{i} ' + ' '.join(f'{v:.7g}' for v in q) + '\n') for i, q in enumerate(par)]
    np.savetxt(r + '.frd', flux, '%.6e'); np.savetxt(r + '.err', err, '%.6e')
    with open(r + '.wav', 'w') as f: f.write((' '.join(f'{v:.7e}' for v in wav) + '\n') * rows)
    with open(r + '.lsf', 'w') as f: f.write((' '.join(f'{v:.5e}' for v in fw) + '\n') * rows)
def run(tag, res, grids, exe, nov, winter=2, ncont=ncont):
    g = '\n'.join(f"SYNTHFILE({i + 1})='{x}.hdr'" for i, x in enumerate(grids)); r = f'{out}/{tag}'; o = f'{out}/{res}'
    for e in ('opf', 'mdl', 'nrd'):
        if os.path.exists(f'{o}.{e}'): os.remove(f'{o}.{e}')
    open(o + '.nml', 'w').write(f"&LISTA\nNDIM={nd}\nNOV={nov}\nINDV={' '.join(str(i + 1) for i in range(nd))}\n{g}\nPFILE='{r}.vrd'\nFFILE='{r}.frd'\nERFILE='{r}.err'\nOPFILE='{o}.opf'\nOFFILE='{o}.mdl'\nSFFILE='{o}.nrd'\nWFILE='{r}.wav'\nERRBAR=1\nCOVPRINT=1\nWINTER={winter}\nINTER={order}\nALGOR=3\nNTHREADS={a.threads if nov else 1}\nF_FORMAT=1\nF_ACCESS=0\nCONT={3 if nov else 0}\nNCONT={ncont}\nLSFFILE='{r}.lsf'\nLSF=14\n /\n")
    t = time.time(); q = subprocess.run(['/usr/bin/time', '-f', 'TIME %e %U %S %M', exe, o + '.nml'], capture_output=True, text=True, cwd=out)
    load = [float(x) for x in re.findall(r'ellapsed time: *([\d.]+)', q.stdout)]; open(o + '.log', 'w').write(q.stdout[-20000:] + q.stderr)
    e, u, s, m = map(float, q.stderr.split('TIME')[-1].split()); return dict(wall=e, cpu=u + s, user=u, gb=m / 1e6, load=load[0] if load else None)
# the truth is made on the pixels of the grid and put on the observed pixels with a spline: the linear interpolation of WINTER=2 is part of what is tested
tfull = [f'{os.path.abspath(a.truth or a.grid)}/{a.base}_{x}' for x in arms]; th = [head(f)[1] for f in tfull]; tw = [float(x['WAVE'].split()[0]) + float(x['WAVE'].split()[1]) * np.arange(int(x['NPIX'])) for x in th]; fw_ = fw; ng = sum(len(x) for x in tw)
fw = np.concatenate([np.full(len(q), max(.3, .5 * float(re.search(r'FWHM:([\d.]+)', ' '.join(x.values())).group(1)) / float(x['WAVE'].split()[1]))) for x, q in zip(th, tw)]); one = np.ones((n, ng)); files('truth', n, phys, one, one); T = run('truth', 'truthm', tfull, a.full, 0, 0)
gm = np.loadtxt(out + '/truthm.mdl', ndmin=2); assert gm.shape == one.shape, gm.shape
e_ = np.r_[0, np.cumsum([len(x) for x in tw])]; fw = fw_; mod = np.concatenate([CubicSpline(g, gm[:, u:v], axis=1)(w) for g, u, v, w in zip(tw, e_[:-1], e_[1:], w_)], 1); one = np.ones_like(mod)
files('all', n * len(snrs), np.tile(phys * 0 + ll + span / 2, (len(snrs), 1)), np.zeros((1, 1)), np.zeros((1, 1)))
F, E = [], []
for s in snrs:
    c = uf(mod, ncont + 1, axis=1, mode='nearest'); sg = np.median(c, 1, keepdims=True) / s * np.sqrt(np.maximum(c / np.median(c, 1, keepdims=True), .02)); F.append(mod + sg * rng.standard_normal(mod.shape)); E.append(sg)
np.savetxt(out + '/all.frd', np.concatenate(F), '%.6e'); np.savetxt(out + '/all.err', np.concatenate(E), '%.6e')
raw = [np.concatenate(F), np.concatenate([np.broadcast_to(e, mod.shape) for e in E])]
np.savetxt(out + '/all.err', raw[1], '%.6e')
nc0 = rg.ncont_on_grid(ncont, wav, sizes, waves); rf = [rg.regrid_arms(wav, f_, e_, sizes, waves, 1e18, (nc0 + 1) // 2) for f_, e_ in zip(*raw)]
for e in ('vrd', 'lsf', 'wav'): os.system(f"cp {out}/all.{e} {out}/reg.{e}")
np.savetxt(out + '/reg.frd', [x[0] for x in rf], '%.6e'); np.savetxt(out + '/reg.err', [x[1] for x in rf], '%.6e')
R = {}
for md in a.modes.split(','):
    if os.path.exists(f'{out}/{md}.time') and md in a.keep.split(','): R[md] = json.load(open(f'{out}/{md}.time')); continue          # same seed, same spectra
    g_ = full if md[:-1] == 'full' else [pca]; R[md] = run('all', md, g_, a.ferre, nd) if md[-1] == '2' else run('reg', md, g_, a.ferre, nd, 0, nc0); json.dump(R[md], open(f'{out}/{md}.time', 'w')); print(md, R[md], flush=True)
def opf(x):
    ids, rows = [], []
    for l in open(f'{out}/{x}.opf'):
        t = l.split(); ids.append(int(t[0][1:])); rows.append([float(v) if '*' not in v else np.nan for v in t[1:2 * nd + 4]])
    o = np.argsort(ids); assert len(ids) == n * len(snrs); return np.array(rows)[o]
O = {m: opf(m) for m in R}; ref = O[a.modes.split(',')[0]]; tr = np.tile(phys, (len(snrs), 1)); sid = np.repeat(np.arange(len(snrs)), n)
par = lambda d: d[:, :nd]; er = lambda d: d[:, nd:2 * nd]; bad = lambda d: (par(d) < -900).any(1) | (er(d) <= 0).any(1) | ~np.isfinite(d).all(1)
res = dict(base=a.base, arms=arms, labels=[h[f'LABEL({i + 1})'] for i in range(nd)], n=n, timing=R)
allok = np.all([~bad(O[m]) for m in O], 0)
for j, s in enumerate(snrs):
    for m in O:
        g = (sid == j) & allok; z = np.abs(par(O[m]) - par(ref))[g] / er(ref)[g]; t_ = (par(O[m]) - tr)[g]
        q = dict(failed=int(bad(O[m])[sid == j].sum()), used=int(g.sum()), diff_sigma_median=np.median(z), diff_sigma_95=np.percentile(z, 95), truth_med=np.median(np.abs(t_), 0), truth_p90=np.percentile(np.abs(t_), 90, 0), truth_bias=np.median(t_, 0), pull68=np.percentile(np.abs(t_) / er(O[m])[g], 68, 0), err_ratio=np.median(er(O[m])[g] / er(ref)[g]), dlogchi2=np.median((O[m] - ref)[g][:, 2 * nd + 2]))
        q = {k_: (np.round(v, 4).tolist()) for k_, v in q.items()}; res[f'{m}_snr{s:g}'] = q; print(f'  S/N {s:g} {m}:', q)
json.dump(res, open(out + '/result.json', 'w'), indent=1)
