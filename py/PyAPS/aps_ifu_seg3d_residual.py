"""Faint emission sources in what the 2D segmentation leaves (seg3d_residual, off by default; doc/aps_ifu_seg3d_residual.md).

seg2d finds the sources of a LIFU field. This step looks only at the sky that no patch covers, in the fibre spectra of
the single exposures, for places where a point source (fibre and seeing) shows TWO OR MORE emission lines. It is made
to be believed, not to be complete: most fields give nothing.

* one place, one wavelength: in every exposure alone a point source on a constant level is fitted to the fibres round
  the place, so the exposures stay independent measurements;
* a line must be there without any one exposure and without any one physical fibre, with fluxes that agree, and not
  beside a much brighter line on the slit;
* a source needs two such lines at one place. No redshift, no line list and no single line enters;
* the same search runs on the spectra with their sign turned and on exposures shifted against each other in wavelength.
  What it finds there is reported beside the sources, and a source must stand above it.

Lengths are pixels of the cube grid unless a name says arcsec."""
import numpy as np
from astropy.table import Table
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import chi2

from PyAPS import aps_ifu_linesearch as ls
from PyAPS import aps_ifu_sources as src

LINE_SNR = 4.5              # of each line, all exposures
WITHOUT_ONE_EXPOSURE = 2.5  # of each line, whichever exposure is left out
WITHOUT_ONE_FIBRE = 2.0     # the same for a physical fibre (a detector defect follows its fibre through the dithers)
AGREE_P = 0.01              # the fluxes of the exposures agree: chi-square not rarer than this
FLUX_ERROR = 0.15           # of one exposure against another (level, seeing), for that chi-square
PAIR_SNR = 8.0              # root of the sum of the squares of the two best lines, at least
PAIR_REACH_ARCSEC = 1.3     # the two lines lie within one fibre radius
MIN_EXPOSURES = 3           # exposures that cover the place: full dithering
MAX_HOLES = 0.10            # share of the field never observed
COVER = 0.5                 # an exposure covers the place: its weight at least this part of the mean
SLIT_BESIDE = 3             # places on the slit whose light can leak into a fibre
SLIT_TIMES = 10.0           # and how much brighter their line must be to be suspected
VELOCITIES_KMS = (0.0, 100.0, 250.0)     # FWHM of the lines looked for, on top of the instrument profile
RESOLVING_POWER = {"LOWRES": 2500.0, "HIGHRES": 10000.0}      # LIFU, when no calibration is given
ARM_TRIM_A = 100.0          # left out at both ends of an arm
NSLIDE = 8                  # shifted copies of the exposures
SLIDE_A = 65.0
PEAK = 3.5                  # sigma: peaks looked at
C_KMS = 299792.458

#: night-sky emission lines (air, A): the sky_ regions of configs/ExGal_configs/ppxf-emission-lines.yaml
SKY_LINES_A = (
    5577.40, 5889.90, 5895.90, 6157.50, 6300.30, 6363.80, 7275.05, 7282.99, 7314.78, 7339.48, 7400.41, 7522.58,
    7711.57, 7715.83, 7749.48, 7759.06, 7793.17, 7807.86, 7839.90, 7852.27, 7859.77, 7869.39, 7912.33, 7920.30,
    7930.87, 7948.00, 7963.93, 7992.44, 8024.99, 8061.98, 8280.99, 8288.57, 8344.57, 8352.76, 8382.35, 8399.12,
    8415.21, 8430.08, 8451.99, 8465.21, 8493.34, 8504.63, 8538.57, 8761.28, 8767.88, 8776.20, 8778.31, 8791.17,
    8827.07, 8836.54, 8867.54, 8885.80, 8903.08, 8919.73, 8943.39, 8957.92, 8988.32, 9001.58, 9049.85, 9313.32,
    9323.71, 9375.93, 9439.70, 9476.96, 9519.53)
#: observed wavelengths (air, A) where line-like residuals of the instrument pile up in unrelated fields
FIXED_WAVES_A = {
    "HIGHRES": ((6249.5, 6272.7),),
    "LOWRES": ((3692.5, 3699.5), (4335.5, 4342.0), (4432.0, 4439.0), (4581.5, 4588.5), (4619.0, 4626.0),
               (4748.5, 4755.5), (4768.0, 4774.5), (5027.0, 5033.5), (5233.5, 5251.5), (5645.5, 5652.5),
               (5769.0, 5782.0), (5912.5, 5922.0), (6182.5, 6192.0), (6546.5, 6558.0), (6689.5, 6698.5),
               (7000.5, 7011.5), (7062.0, 7076.0), (7078.0, 7086.0), (8566.6, 8577.9), (8822.5, 8840.5))}


def searched_waves(waves, mode):
    """per arm the channels that are searched: not the arm ends, sky lines, fixed instrument wavelengths, nor (LR) what
    two arms share"""
    out = []
    for a, wave in enumerate(waves):
        ok = (wave > wave[0] + ARM_TRIM_A) & (wave < wave[-1] - ARM_TRIM_A)
        for line in SKY_LINES_A:
            ok &= np.abs(wave - line) > 1.5 * line / RESOLVING_POWER["LOWRES" if mode == "LOWRES" else "HIGHRES"]
        for lo, hi in FIXED_WAVES_A[mode]:
            ok &= (wave < lo) | (wave > hi)
        for b, other in enumerate(waves):
            if mode == "LOWRES" and b != a:
                ok &= (wave < other[0]) | (wave > other[-1])
        out.append(ok)
    return out


def widths_of(wave, mode, lsf=None):
    """FWHM in channels of the line templates of an arm. `lsf`: function wavelength -> FWHM in A of the calibration"""
    step, centre = abs(float(wave[1] - wave[0])), float(np.median(wave))
    profile = centre / RESOLVING_POWER[mode] if lsf is None else float(np.nanmedian(lsf(wave)))
    out = []
    for v in VELOCITIES_KMS:
        w = max(np.hypot(profile, centre * v / C_KMS) / step, 2.0)
        if not out or w > 1.3 * out[-1]:
            out.append(float(w))
    return out


class Residual:
    """Fibre spectra ready for the search: continuum and slit residual off, noise per fibre and channel, and the fit of
    a point source at any place in each exposure. `free`: fibres that may be used (default: all good ones)"""

    def __init__(self, F, mode, free=None, lsf=None):
        self.F, self.mode, self.arms = F, mode, []
        self.use = F.use.copy() if free is None else F.use & free
        self.profile = src.point_source(F)
        self.exposure = np.unique(F.e, return_inverse=True)[1]
        self.nexp = int(self.exposure.max()) + 1
        self.slit = ls.SlitResidual(F, F.use)
        self.xy = np.column_stack([F.x, F.y])
        self.reach = 1.8 * F.fwhm
        waves = [w for w, _f, _g in F.arms]
        for a, (ok, (wave, flux, good)) in enumerate(zip(searched_waves(waves, mode), F.arms)):
            step = abs(wave[1] - wave[0])
            level, _b = ls.continuum(np.where(good, flux, 0), good, step)
            rest = np.where(good & F.use[:, None], flux - level, 0).astype("f4")
            ok = ok & (good[F.use].mean(0) > 0.5)
            self.arms.append(dict(wave=wave, rest=rest, ok=ok, step=step, widths=widths_of(wave, mode, lsf)))
        self.cache = {}

    def filtered(self, arm, width):
        """(values, noise of a channel, noise factor of a fibre there) after the line filter"""
        key = (arm, width)
        if key not in self.cache:
            A = self.arms[arm]
            g = ndimage.gaussian_filter1d(A["rest"], width / src.SIGMA, axis=1)
            g = np.where(self.F.use[:, None], self.slit(g), 0).astype("f4")
            quiet = self.use if self.use.sum() > 50 else self.F.use
            s0 = ls.robust(g[quiet])
            nb = max(int(400 / A["step"]), 50)
            factor = np.ones(g.shape, "f4")
            edges = list(range(0, g.shape[1], nb))
            for i in edges:
                j = slice(i, min(i + nb, g.shape[1]))
                inside = A["ok"][j]
                if inside.sum() > 20:
                    z = g[:, j][:, inside] / s0[j][inside]
                    factor[:, j] = np.maximum(1.4826 * np.median(np.abs(z), 1), 0.7)[:, None]
            self.cache[key] = g, s0.astype("f4"), factor, nb
        return self.cache[key]

    def kernels(self, at, factor, use=None):
        """per exposure (rows of places, fibres): (K, 1/variance): amplitude = K @ values, for a point source on a
        constant level, weights 1/factor^2; variance in units of the channel noise"""
        use = self.use if use is None else use
        out = []
        for e in range(self.nexp):
            i = np.flatnonzero(use & (self.exposure == e))
            dx, dy = at[:, :1] - self.xy[i, 0], at[:, 1:] - self.xy[i, 1]
            near = np.hypot(dx, dy) < self.reach
            P = np.where(near, src.fibre_response(self.F, self.profile, dx, dy), 0).astype("f4")
            w = near / factor[i] ** 2
            sw, sp, spp = w.sum(1), (w * P).sum(1), (w * P * P).sum(1)
            info = np.where(sw > 0, spp - sp ** 2 / np.maximum(sw, 1e-9), 0)
            info = np.where(near.sum(1) >= 4, np.maximum(info, 0), 0)
            K = w * (P - (sp / np.maximum(sw, 1e-9))[:, None]) / np.maximum(info, 1e-9)[:, None]
            out.append((i, np.where(info[:, None] > 1e-6, K, 0).astype("f4"), np.where(info > 1e-6, info, 0)))
        return out

    def amplitudes(self, arm, width, at, use=None):
        """(amplitude, 1/variance): arrays exposure x place x channel"""
        g, s0, factor, nb = self.filtered(arm, width)
        n = g.shape[1]
        a = np.zeros((self.nexp, len(at), n), "f4")
        q = np.zeros_like(a)
        for i in range(0, n, nb):
            j = slice(i, min(i + nb, n))
            for e, (rows, K, info) in enumerate(self.kernels(at, factor[:, i], use)):
                a[e][:, j] = K @ g[rows][:, j]
                q[e][:, j] = info[:, None] / s0[j] ** 2
        return a, q


def combine(a, q):
    """S/N of the exposures together"""
    total = q.sum(0)
    return np.where(total > 0, (a * q).sum(0) / np.sqrt(np.maximum(total, 1e-30)), 0).astype("f4")


def local_scale(S, ok, nb):
    """what the S/N is divided by, so that its scatter is one: over the wavelengths round it at one place, and over the
    places at one wavelength (a sky line is a noisy channel). Never below one"""
    place = np.ones_like(S)
    for i in range(0, S.shape[1], nb):
        j = slice(i, min(i + nb, S.shape[1]))
        if ok[j].sum() > 20:
            place[:, j] = np.maximum(1.4826 * np.median(np.abs(S[:, j][:, ok[j]]), 1), 1)[:, None]
    channel = np.maximum(1.4826 * np.median(np.abs(S / place), 0), 1) if len(S) >= 60 else np.ones(S.shape[1])
    return (place * channel).astype("f4")


def grid(F, open_area):
    """the places searched: steps of a third of the beam"""
    step = max(F.fwhm / 3.0, 1.0)
    x, y = np.meshgrid(np.arange(0, F.shape[1] - 0.5, step), np.arange(0, F.shape[0] - 0.5, step))
    inside = open_area[np.round(y).astype(int), np.round(x).astype(int)]
    return np.column_stack([x[inside], y[inside]]).astype("f4")


def open_area(F, patches, holes=None):
    """spaxels searched: half a beam and more from every patch, a beam from the edge and from spots never observed"""
    seen = np.isfinite(src.on_pixels(F, F.v))
    inner = ndimage.distance_transform_edt(np.pad(seen, 1))[1:-1, 1:-1] > F.fwhm
    away = ndimage.distance_transform_edt(~patches) > 0.5 * F.fwhm if patches.any() else np.ones(F.shape, bool)
    out = inner & away
    return out if holes is None else out & ~holes


def _peaks(S, ok, near, half, level=PEAK):
    """(place, channel) of the local maxima in place and wavelength"""
    ii, jj = np.nonzero((S > level) & ok)
    if not len(ii):
        return ii, jj
    n = S.shape[1]
    top = np.ones(len(ii), bool)
    here = S[ii, jj]
    for shift in range(-half, half + 1):
        c = np.clip(jj + shift, 0, n - 1)
        if shift:
            top &= here >= S[ii, c]
    ii, jj, here = ii[top], jj[top], here[top]
    top = np.ones(len(ii), bool)
    for k in range(1, near.shape[1]):
        for shift in (-1, 0, 1):
            top &= here >= S[near[ii, k], np.clip(jj + shift, 0, n - 1)]
    return ii[top], jj[top]


def exposures_agree(a, q):
    """(lowest S/N without one exposure, p of the chi-square of their fluxes, exposures that cover the place)"""
    have = q > 0
    if have.sum() < 2:
        return -np.inf, 0.0, int(have.sum())
    a, q = a[have], q[have]
    low = min(float((a * q)[m].sum() / np.sqrt(q[m].sum())) for m in (np.arange(len(a)) != k for k in range(len(a))))
    mean = float((a * q).sum() / q.sum())
    v = 1 / q + (FLUX_ERROR * mean) ** 2
    mean = float((a / v).sum() / (1 / v).sum())
    p = float(chi2.sf(((a - mean) ** 2 / v).sum(), len(a) - 1))
    return low, p, int((q > COVER * q.mean()).sum())


def without_a_fibre(R, arm, width, place, channel, sign):
    """(lowest S/N when any one physical fibre is left out, a much brighter line beside its fibres on the slit)"""
    g, s0, factor, _nb = R.filtered(arm, width)
    F = R.F
    close = np.flatnonzero(R.use & (np.hypot(*(R.xy - place).T) < R.reach))
    strong = close[np.argsort(-src.fibre_response(F, R.profile, *(R.xy[close] - place).T))][:12]
    low = np.inf
    for fid in np.unique(F.fid[strong]):
        num = den = 0.0
        for rows, K, info in R.kernels(place[None], factor[:, channel], R.use & (F.fid != fid)):
            num += float(K[0] @ g[rows, channel]) * info[0]
            den += info[0]
        low = min(low, sign * num / np.sqrt(max(den, 1e-9)) / s0[channel])
    light = sign * g[:, channel]
    own = max(float(light[strong].max()), 1e-9)
    beside = np.zeros(len(F.x), bool)
    for i in strong[:6]:
        beside |= (F.e == F.e[i]) & (np.abs(F.fid - F.fid[i]) <= SLIT_BESIDE)
    beside &= np.hypot(*(R.xy - place).T) > R.reach
    return low, bool((light[beside] > SLIT_TIMES * own).any())


def lines_of(R, at, nslide=NSLIDE, level=LINE_SNR):
    """lines at the places `at`: {"data": [...], "flipped": [...], "slid": [[...] per shift]}; each line a dict"""
    near = cKDTree(at).query(at, k=min(20, len(at)), distance_upper_bound=0.5 * R.F.fwhm + 1)[1]
    near = np.where(near == len(at), np.arange(len(at))[:, None], near)
    out = dict(data=[], flipped=[], slid=[[] for _ in range(nslide)])
    for arm, A in enumerate(R.arms):
        for width in A["widths"]:
            a, q = R.amplitudes(arm, width, at)
            nb, half = R.filtered(arm, width)[3], max(int(round(width)), 2)
            S = combine(a, q)
            scale = local_scale(S, A["ok"], nb)

            def collect(a_, q_, S_, sign, store, fibres):
                # `scale` is of the data: the noise of a shifted copy is its own
                ii, jj = _peaks(sign * S_, A["ok"], near, half, level)
                for i, j in zip(ii, jj):
                    low, p, n = exposures_agree(sign * a_[:, i, j], q_[:, i, j] / scale[i, j] ** 2)
                    if low < WITHOUT_ONE_EXPOSURE or p < AGREE_P or n < MIN_EXPOSURES:
                        continue
                    line = dict(arm=arm, channel=int(j), width=float(width), place=int(i), x=float(at[i, 0]),
                                y=float(at[i, 1]), wave=float(A["wave"][j]), sn=float(sign * S_[i, j]), low=low, p=p,
                                each=[float(v) for v in sign * a_[:, i, j] * np.sqrt(q_[:, i, j]) / scale[i, j]])
                    if fibres:
                        line["fibre"], line["leak"] = without_a_fibre(R, arm, width, at[i].astype(float), j, sign)
                        line["fibre"] /= float(scale[i, j])
                        if line["fibre"] < WITHOUT_ONE_FIBRE or line["leak"]:
                            continue
                    store.append(line)

            collect(a, q, S / scale, 1, out["data"], True)
            collect(a, q, S / scale, -1, out["flipped"], True)
            for k in range(nslide):
                shift = int(round(SLIDE_A * (k + 1) / A["step"]))
                b = np.stack([np.roll(a[e], (e - R.nexp // 2) * shift, axis=1) for e in range(R.nexp)])
                c = np.stack([np.roll(q[e], (e - R.nexp // 2) * shift, axis=1) for e in range(R.nexp)])
                good = np.all([np.roll(A["ok"], (e - R.nexp // 2) * shift) for e in range(R.nexp)], 0)
                T = combine(b, c)
                collect(b, c, np.where(good, T / local_scale(T, A["ok"] & good, nb), 0), 1, out["slid"][k], False)
            del a, q, S
    for key in ("data", "flipped"):
        out[key] = one_per_line(out[key], R)
    out["slid"] = [one_per_line(v, R) for v in out["slid"]]
    return out


def one_per_line(lines, R):
    """the best width and place of every line"""
    kept = []
    for q in sorted(lines, key=lambda q: -q["sn"]):
        if not any(p["arm"] == q["arm"] and abs(p["channel"] - q["channel"]) <= 1.5 * max(p["width"], q["width"])
                   and np.hypot(p["x"] - q["x"], p["y"] - q["y"]) < R.F.fwhm for p in kept):
            kept.append(q)
    return kept


def pairs(lines, F):
    """sources: places with two or more lines, strongest first. sn: of the two best lines together"""
    reach = PAIR_REACH_ARCSEC / F.pixscale
    out, taken = [], set()
    found = []
    for i, p in enumerate(lines):
        for j in range(i + 1, len(lines)):
            q = lines[j]
            apart = 3 * max(p["width"], q["width"])
            same = abs(p["wave"] - q["wave"]) <= 5.0 or (p["arm"] == q["arm"]
                                                         and abs(p["channel"] - q["channel"]) <= apart)
            if not same and np.hypot(p["x"] - q["x"], p["y"] - q["y"]) <= reach:
                found.append((float(np.hypot(p["sn"], q["sn"])), i, j))
    for sn, i, j in sorted(found, reverse=True):
        if i in taken or j in taken:
            continue
        p, q = lines[i], lines[j]
        w = np.array([p["sn"], q["sn"]]) ** 2
        x, y = (float(np.average([p[k], q[k]], weights=w)) for k in ("x", "y"))
        members = [k for k, l in enumerate(lines) if k not in taken and np.hypot(l["x"] - x, l["y"] - y) <= reach]
        taken.update(members + [i, j])
        out.append(dict(x=x, y=y, sn=sn, lines=[lines[k] for k in sorted(set(members + [i, j]),
                                                                         key=lambda k: -lines[k]["sn"])]))
    return out


def search(R, area, nslide=NSLIDE):
    """dict: `sources` (all places with two lines above LINE_SNR), the same for the controls `flipped` and `slid`
    (list per shift), counts of lines, places searched"""
    at = grid(R.F, area)
    empty = dict(sources=[], flipped=[], slid=[[] for _ in range(nslide)], n_lines=0, n_flipped=0, n_slid=0.0,
                 places=len(at))
    if len(at) < 20:
        return empty
    found = lines_of(R, at, nslide)
    return dict(sources=pairs(found["data"], R.F), flipped=pairs(found["flipped"], R.F),
                slid=[pairs(v, R.F) for v in found["slid"]], n_lines=len(found["data"]),
                n_flipped=len(found["flipped"]), n_slid=float(np.mean([len(v) for v in found["slid"]] or [0])),
                places=len(at), lines=found["data"], flipped_lines=found["flipped"])


def accepted(result, floor=PAIR_SNR):
    """(sources, limit): those above the floor and above everything the two controls of the field give"""
    control = [q["sn"] for q in result["flipped"]] + [q["sn"] for v in result["slid"] for q in v]
    highest = max(control, default=0.0)
    return [q for q in result["sources"] if q["sn"] >= floor and q["sn"] > highest], max(floor, highest)


def forced(R, x, y, lines, shifts_A=(0.0,), wander=1.0, sign=1):
    """The lines of a source measured in another field (visit) at its place: array shift x line of S/N. The place may
    move by `wander` pixels and the wavelength by one channel; the combined S/N picks the place"""
    d = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)], float) * wander
    at = (np.array([x, y]) + d).astype("f4")
    out = np.full((len(shifts_A), len(lines), len(at)), np.nan)
    for n, line in enumerate(lines):
        for arm, A in enumerate(R.arms):
            if not A["wave"][0] < line["wave"] < A["wave"][-1] or (arm != line["arm"] and len(R.arms) > line["arm"]):
                continue
            width = min(A["widths"], key=lambda w: abs(w - line["width"]))
            a, q = R.amplitudes(arm, width, at)
            S = sign * combine(a, q)
            S = S / local_scale(S, A["ok"], R.filtered(arm, width)[3])
            for k, shift in enumerate(shifts_A):
                c = int(round((line["wave"] + shift - A["wave"][0]) / (A["wave"][1] - A["wave"][0])))
                if 2 <= c < len(A["wave"]) - 2 and A["ok"][c - 1:c + 2].all():
                    out[k, n] = S[:, c - 1:c + 2].max(1)
    total = np.where(np.isfinite(out).all(1), (np.maximum(out, 0) ** 2).sum(1), -1)      # shift x place
    best = total.argmax(1)
    return np.take_along_axis(out, best[:, None, None], 2)[:, :, 0]


def line_map(R, source):
    """S/N image of the two best lines together, on the pixels round the source (a circle of three beams)"""
    F = R.F
    y, x = np.mgrid[:F.shape[0], :F.shape[1]]
    m = np.hypot(x - source["x"], y - source["y"]) < 3 * F.fwhm
    at = np.column_stack([x[m], y[m]]).astype("f4")
    total = np.zeros(len(at))
    for line in source["lines"][:2]:
        g, s0, factor, _nb = R.filtered(line["arm"], line["width"])
        num = den = 0.0
        for rows, K, info in R.kernels(at, factor[:, line["channel"]]):
            num, den = num + (K @ g[rows, line["channel"]]) * info, den + info
        total += line["sn"] * num / np.sqrt(np.maximum(den, 1e-9)) / s0[line["channel"]]
    out = np.full(F.shape, np.nan)
    out[m] = total / np.hypot(source["lines"][0]["sn"], source["lines"][1]["sn"])
    return out


def region_of(R, source, area):
    """the patch: connected pixels above half of the peak of the line map, at least a circle of one beam"""
    image = np.nan_to_num(line_map(R, source))
    y, x = np.mgrid[:R.F.shape[0], :R.F.shape[1]]
    r = np.hypot(x - source["x"], y - source["y"])
    beam = r <= 0.5 * R.F.fwhm
    label = ndimage.label((image > 0.5 * image[beam].max()) & (r < 2 * R.F.fwhm))[0]
    own = [k for k in np.unique(label[beam]) if k]
    return beam | (np.isin(label, own) & area)


def table_of(sources, wcs, limit, result, F):
    """the list that is written: one row per source, two best lines, and the numbers of the controls in the header"""
    rows = []
    for n, q in enumerate(sources):
        ra, dec = wcs.all_pix2world(q["x"], q["y"], 0)
        p, s = q["lines"][:2]
        rows.append((n + 1, float(ra), float(dec), q["x"], q["y"], q["sn"], len(q["lines"]), p["wave"], p["sn"],
                     p["low"], p["fibre"], s["wave"], s["sn"], s["low"], s["fibre"]))
    names = ("id", "RA_icrs", "DEC_icrs", "X", "Y", "SNR", "N_LINES", "WAVE1", "SNR1", "SNR1_LESS_EXP",
             "SNR1_LESS_FIBRE", "WAVE2", "SNR2", "SNR2_LESS_EXP", "SNR2_LESS_FIBRE")
    t = Table(rows=rows or None, names=names, dtype=[int] + [float] * 5 + [int] + [float] * 8)
    t.meta.update(S3LIMIT=round(limit, 2), S3PLACES=result["places"], S3FLIP=len(result["flipped"]),
                  S3FLIPSN=round(max([q["sn"] for q in result["flipped"]], default=0.0), 2),
                  S3SLID=round(float(np.mean([len(v) for v in result["slid"]] or [0])), 3),
                  S3SLIDSN=round(max([q["sn"] for v in result["slid"] for q in v], default=0.0), 2),
                  S3SEEING=round(F.seeing, 2))
    return t
