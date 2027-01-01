"""Faint emission sources in what the 2D segmentation leaves (seg3d_residual, on for LIFU; doc/aps_ifu_seg3d_residual.md).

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
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy import ndimage
from scipy.stats import chi2

from PyAPS import aps_cube_corrections, aps_ifu_threads
from PyAPS import aps_ifu_linesearch as ls
from PyAPS import aps_ifu_sources as src

LINE_SNR = 4.5              # a line, all exposures
PAIR_LINE_SNR = 5.5         # each of the two lines that make a source: beside one strong line, chance gives a second one
                            # of 4.5 to 5.4 somewhere in the spectrum too often
WITHOUT_ONE_EXPOSURE = 3.0  # of each line, whichever exposure is left out,
LEAST_SHARE = 0.85          # and at least this part, less two sigma, of what is left of a steady source there: a cosmic
                            # ray stands in one exposure
WITHOUT_ONE_FIBRE = 2.5     # the same for a physical fibre (a detector defect follows its fibre through the dithers)
ABOVE_SKY = 3.0             # S/N of the line without taking off the level round it: a gap in extended light is no dark source
NARROW = 6.0                # chi-square by which a line may prefer to be narrower than the instrument (cosmic rays do)
NARROW_BELOW = 0.75         # of the instrument profile
AGREE_P = 0.01              # the fluxes of the exposures agree: chi-square not rarer than this
FLUX_ERROR = 0.3            # of one exposure against another (level, seeing, place between two fibres), for it
PAIR_SNR = 8.0              # root of the sum of the squares of the two best lines, at least
LINES_APART_A = 30.0        # the two lines: structure of the instrument is not two sources of light
BESIDE_A = 60.0             # spectrum of the place beside a line: its scatter counts as noise,
DIP = 0.6                   # and it has no dip deeper than this part of the line (or DIP_SNR)
DIP_SNR = 4.0
FAINT = 1.5                 # continuum of a searched place, in units of the noise of one fibre and channel: then the
                            # lines and bands of the stars in it lie below the noise
MIN_EXPOSURES = 3           # of the field: full dithering
MIN_COVER = 2               # exposures that can see a source at the place
SEEING_MIN = 1.0            # arcsec: stars in the single exposures are wider than a smaller value of the header
APART = 3.0                 # sigma: the line image falls by this between the source and anything brighter: else it is
                            # the wing of a source that seg2d has
RIPPLE = 0.15               # and it has at least this part of the brightest light within RIPPLE_BEAMS: the pattern of the
RIPPLE_BEAMS = 2.5          # fibres puts false peaks of up to this beside a bright source (aps_ifu_sources)
MAX_HOLES = 0.10            # share of the field never observed
COVER = 0.02                # an exposure can see it: its weight at least this part of the best one (a fibre
                            # centred on the source weighs ten times one at its side)
SLIT_BESIDE = 3             # places on the slit whose light can leak into a fibre
SLIT_TIMES = 5.0            # and how much stronger their light must be, of either sign (the correction of the cross-talk
                            # leaves a negative line beside a bright one), to be suspected
VELOCITIES_KMS = (0.0, 100.0, 250.0)     # FWHM of the lines looked for, on top of the instrument profile
PROFILE_A = {"LOWRES": 2.4, "HIGHRES": 0.65}      # FWHM of the instrument (LIFU), middle of the calibration LSF
GAP_A = {"LOWRES": 12.0, "HIGHRES": 5.0}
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


def searched_waves(waves, mode, ends=None):
    """per arm the channels that are searched: not the arm ends, sky lines, fixed instrument wavelengths, nor (LR) what
    two arms share. `ends`: (first, last) wavelength of the arms (default: of `waves`, which may be a part of them)"""
    ends = ends or [(wave[0], wave[-1]) for wave in waves]
    out = []
    for a, wave in enumerate(waves):
        ok = (wave > ends[a][0] + ARM_TRIM_A) & (wave < ends[a][1] - ARM_TRIM_A)
        for line in SKY_LINES_A:
            ok &= np.abs(wave - line) > 1.5 * PROFILE_A[mode]
        for lo, hi in FIXED_WAVES_A[mode]:
            ok &= (wave < lo) | (wave > hi)
        for b, other in enumerate(ends):
            if mode == "LOWRES" and b != a:
                ok &= (wave < other[0]) | (wave > other[-1])
        out.append(ok)
    return out


def widths_of(wave, mode, lsf=None):
    """FWHM in channels of the line templates of an arm. `lsf`: function wavelength -> FWHM in A of the calibration"""
    step, centre = abs(float(wave[1] - wave[0])), float(np.median(wave))
    profile = PROFILE_A[mode] if lsf is None else float(np.nanmedian(lsf(wave)))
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
        self.profile = src.point_source(F.copy(seeing=max(F.seeing, SEEING_MIN)))
        self.exposure = np.unique(F.e, return_inverse=True)[1]
        self.nexp = int(self.exposure.max()) + 1
        self.slit = ls.SlitResidual(F, F.use)
        self.xy = np.column_stack([F.x, F.y])
        self.reach, self.sources = 1.8 * F.fwhm, None
        waves = [w for w, _f, _g in F.arms]
        for a, (ok, (wave, flux, good)) in enumerate(zip(searched_waves(waves, mode, getattr(F, "ends", None)), F.arms)):
            step = abs(wave[1] - wave[0])
            level, _b = ls.continuum(np.where(good, flux, 0), good, step)
            rest = np.where(good & F.use[:, None], flux - level, 0).astype("f4")
            seen = good[F.use].mean(0)          # and nothing within GAP_A of a gap of the detector
            ok = ok & ~ndimage.binary_dilation(seen < 0.5 * np.median(seen), iterations=max(int(GAP_A[mode] / step), 1))
            self.arms.append(dict(wave=wave, rest=rest, ok=ok, step=step, widths=widths_of(wave, mode, lsf),
                                  level=np.median(level[:, ok], 1) if ok.any() else np.zeros(len(level))))
        self.cache = {}

    def restrict(self, free):
        """use only these fibres from now on"""
        self.use = self.F.use & free
        self.cache = {}

    def continuum(self):
        """per fibre the continuum in units of the noise of one channel after the narrowest line filter, brighter arm"""
        out = []
        for a, A in enumerate(self.arms):
            g, s0, _factor, _nb = self.filtered(a, A["widths"][0])
            quiet = self.F.use & (A["level"] <= np.percentile(A["level"][self.F.use], 40))
            out.append(A["level"] / np.median(ls.robust(g[quiet][:, A["ok"]])))
        return np.max(out, 0)

    def filtered(self, arm, width):
        """(values, noise of a channel, noise factor of a fibre there) after the line filter"""
        key = (arm, width)
        if key not in self.cache:
            A = self.arms[arm]
            g = ndimage.gaussian_filter1d(A["rest"], width / src.SIGMA, axis=1)
            g = np.where(self.F.use[:, None], self.slit(g), 0).astype("f4")
            quiet = self.use if self.use.sum() > 50 else self.F.use
            quiet = quiet & (A["level"] <= np.percentile(A["level"][quiet], 60))
            s0 = ls.robust(g[quiet])
            s0 = np.maximum(s0, 0.5 * ndimage.median_filter(s0, int(100 / A["step"]) | 1))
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

        def fit(i):
            j = slice(i, min(i + nb, n))
            for e, (rows, K, info) in enumerate(self.kernels(at, factor[:, i], use)):
                a[e][:, j] = K @ g[rows, j]
                q[e][:, j] = info[:, None] / s0[j] ** 2

        aps_ifu_threads.run(fit, range(0, n, nb))
        return a, q


def combine(a, q):
    """S/N of the exposures together"""
    return _root((a * q).sum(0), q.sum(0))


def _root(top, total):
    return np.where(total > 0, top / np.sqrt(np.maximum(total, 1e-30)), 0).astype("f4")


def _rolled_sum(values, slide):
    """sum over the exposures, each moved by its number of channels (np.roll)"""
    out, n = np.zeros_like(values[0]), values.shape[2]
    for v, d in zip(values, slide):
        d %= n
        out[:, d:] += v[:, :n - d]
        out[:, :d] += v[:, n - d:]
    return out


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
    """the places searched: steps of a quarter of the beam"""
    step = max(F.fwhm / 4.0, 1.0)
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


def _peaks(S, ok, half, level):
    """(place, channel) of the local maxima in wavelength above `level`"""
    ii, jj = np.nonzero((S > level) & ok)
    top, here = np.ones(len(ii), bool), S[ii, jj]
    for shift in range(-half, half + 1):
        if shift:
            top &= here >= S[ii, np.clip(jj + shift, 0, S.shape[1] - 1)]
    return ii[top], jj[top]


def beside(S, ok, channel, width, step):
    """(scatter of the S/N of a place beside a line, never below one; whether it has a dip too deep for noise)"""
    reach, own = int(BESIDE_A / step), int(np.ceil(1.5 * width))
    c = np.arange(max(channel - reach, 0), min(channel + reach + 1, len(S)))
    v = S[c[ok[c] & (np.abs(c - channel) > own)]]
    if len(v) < 20:
        return np.inf, True
    return max(1.4826 * float(np.median(np.abs(v))), 1.0), bool(v.min() < -max(DIP * S[channel], DIP_SNR))


def exposures_agree(a, q):
    """(lowest S/N without one exposure, what a steady source would leave there, p of the chi-square of their fluxes,
    exposures that can see the place)"""
    have = q > 0
    if have.sum() < 2:
        return -np.inf, np.inf, 0.0, int(have.sum())
    a, q = a[have], q[have]
    low = min(float((a * q)[m].sum() / np.sqrt(q[m].sum())) for m in (np.arange(len(a)) != k for k in range(len(a))))
    mean = float((a * q).sum() / q.sum())
    v = 1 / q + (FLUX_ERROR * mean) ** 2
    mean = float((a / v).sum() / (1 / v).sum())
    p = float(chi2.sf(((a - mean) ** 2 / v).sum(), len(a) - 1))
    expected = float((a * q).sum() / np.sqrt(q.sum()) * np.sqrt(max(1 - q.max() / q.sum(), 0)))
    return low, expected, p, int((q > COVER * q.max()).sum())


def without_a_fibre(R, arm, width, place, channel, sign, slide=None):
    """(lowest S/N when any one physical fibre is left out, a much brighter line beside its fibres on the slit).
    `slide`: channels by which each exposure of a shifted copy was moved"""
    g, s0, factor, _nb = R.filtered(arm, width)
    F = R.F
    at_ = np.array([(channel - k) % g.shape[1] for k in (slide or [0] * R.nexp)])
    close = np.flatnonzero(R.use & (np.hypot(*(R.xy - place).T) < R.reach))
    strong = close[np.argsort(-src.fibre_response(F, R.profile, *(R.xy[close] - place).T))][:12]
    low = np.inf
    for fid in np.unique(F.fid[strong]):
        num = den = 0.0
        for e, (rows, K, info) in enumerate(R.kernels(place[None], factor[:, channel], R.use & (F.fid != fid))):
            num += float(K[0] @ g[rows, at_[e]]) * info[0] / s0[at_[e]] ** 2
            den += info[0] / s0[at_[e]] ** 2
        low = min(low, sign * num / np.sqrt(max(den, 1e-30)))
    light = sign * g[np.arange(len(g)), at_[R.exposure]]
    own = max(float(light[strong].max()), 1e-9)
    beside = np.zeros(len(F.x), bool)
    for i in strong[:6]:
        beside |= (F.e == F.e[i]) & (np.abs(F.fid - F.fid[i]) <= SLIT_BESIDE)
    beside &= np.hypot(*(R.xy - place).T) > R.reach
    return low, bool((np.abs(light[beside]) > SLIT_TIMES * own).any())


def above_sky(R, arm, width, place, channel, sign, slide):
    """S/N of the line when no level round the place is taken off"""
    g, s0, factor, _nb = R.filtered(arm, width)
    num = den = 0.0
    for e in range(R.nexp):
        c = (channel - slide[e]) % g.shape[1]
        i = np.flatnonzero(R.use & (R.exposure == e) & (np.hypot(*(R.xy - place).T) < R.reach))
        P = src.fibre_response(R.F, R.profile, *(R.xy[i] - place).T)
        w = 1 / (factor[i, channel] * s0[c]) ** 2
        num, den = num + float((w * P * g[i, c]).sum()), den + float((w * P * P).sum())
    return sign * num / np.sqrt(max(den, 1e-30))


def narrow(R, arm, place, channel, exposure, sign, slide):
    """chi-square by which the line prefers, in the exposure that shows it best, a profile narrower than the instrument"""
    A = R.arms[arm]
    profile = A["widths"][0]
    c, half = (channel - slide[exposure]) % len(A["wave"]), int(BESIDE_A / A["step"])
    factor = R.filtered(arm, profile)[2]
    rows, K, _info = R.kernels(place[None], factor[:, channel])[exposure]
    lo, hi = max(c - half, 0), min(c + half + 1, len(A["wave"]))
    y, x = sign * (K[0] @ A["rest"][rows, lo:hi]), np.arange(lo, hi) - c
    noise = max(1.4826 * float(np.median(np.abs(y[np.abs(x) > 2 * profile]))), 1e-9)
    gain = {True: 0.0, False: 0.0}
    for share in (0.3, 0.45, 0.6, NARROW_BELOW, 1.0, 1.3, 1.8, 2.5, 4.0):
        for middle in np.arange(-1.5, 1.6, 0.5):
            T = np.exp(-0.5 * ((x - middle) * src.SIGMA / (share * profile)) ** 2)
            gain[share < NARROW_BELOW] = max(gain[share < NARROW_BELOW], max(float(T @ y), 0) ** 2 / (T @ T))
    return (gain[True] - gain[False]) / noise ** 2


def lines_of(R, at, nslide=NSLIDE, level=LINE_SNR):
    """lines at the places `at`: {"data": [...], "flipped": [...], "slid": [[...] per shift]}; each line a dict. The
    tests that need single fibres are left to `pairs`"""
    out = dict(data=[], flipped=[], slid=[[] for _ in range(nslide)])
    still = [0] * R.nexp
    for arm, A in enumerate(R.arms):
        for width in A["widths"]:
            a, q = R.amplitudes(arm, width, at)
            nb, half = R.filtered(arm, width)[3], max(int(round(width)), 2)
            S = combine(a, q)
            scale = local_scale(S, A["ok"], nb)

            def collect(S_, sign, store, slide):
                ii, jj = _peaks(sign * S_, A["ok"], half, level)
                exposures, channels = np.arange(R.nexp), S_.shape[1]
                for i, j in zip(ii, jj):
                    here = (exposures, i, (j - np.array(slide)) % channels)     # the shifted copies are not made
                    a_, q_ = a[here], q[here]
                    noisy, dip = beside(sign * S_[i], A["ok"], j, width, A["step"])
                    sn = float(sign * S_[i, j] / noisy)
                    if sn < level or dip:
                        continue
                    noise = float(scale[i, j] * noisy)
                    low, left, p, n = exposures_agree(sign * a_, q_ / noise ** 2)
                    if low < max(WITHOUT_ONE_EXPOSURE, LEAST_SHARE * left - 2) or p < AGREE_P or n < MIN_COVER:
                        continue
                    store.append(dict(
                        arm=arm, channel=int(j), width=float(width), place=int(i), x=float(at[i, 0]), y=float(at[i, 1]),
                        wave=float(A["wave"][j]), sn=sn, low=low, p=p, sign=sign, slide=slide, noise=noise,
                        flux=float(sign * (a_ * q_).sum() / q_.sum()),
                        each=[float(v) for v in sign * a_ * np.sqrt(q_) / noise]))

            collect(S / scale, 1, out["data"], still)
            collect(S / scale, -1, out["flipped"], still)
            weighted = a * q

            def shifted(k):
                slide = [(e - R.nexp // 2) * int(round(SLIDE_A * (k + 1) / A["step"])) for e in range(R.nexp)]
                good = np.all([np.roll(A["ok"], d) for d in slide], 0)
                T = _root(_rolled_sum(weighted, slide), _rolled_sum(q, slide))
                T /= local_scale(T, A["ok"] & good, nb)
                T[:, ~good] = 0
                collect(T, 1, out["slid"][k], slide)

            aps_ifu_threads.run(shifted, range(nslide), most=4)
            del a, q, S, weighted
    return out


def stands(R, line):
    """whether a line passes the tests on single fibres; what they give is kept in it"""
    if "stands" not in line:
        place = np.array([line["x"], line["y"]])
        here = (R, line["arm"], line["width"], place, line["channel"], line["sign"], line["slide"])
        line["fibre"], leak = without_a_fibre(*here)
        line["fibre"] /= line["noise"]
        line["stands"] = line["fibre"] >= WITHOUT_ONE_FIBRE and not leak
        if line["stands"]:
            line["above"] = above_sky(*here) / line["noise"]
            line["narrow"] = narrow(R, line["arm"], place, line["channel"], int(np.argmax(line["each"])), line["sign"],
                                    line["slide"])
            line["stands"] = line["above"] >= ABOVE_SKY and line["narrow"] <= NARROW
    return line["stands"]


def line_image(R, lines, x, y, half):
    """S/N of these lines together, all good fibres used, on pixels up to `half` from the place (square array)"""
    F, total = R.F, 0.0
    dy, dx = np.mgrid[-half:half + 1, -half:half + 1]
    at = np.column_stack([(x + dx).ravel(), (y + dy).ravel()]).astype("f4")
    for line in lines:
        g, s0, factor, _nb = R.filtered(line["arm"], line["width"])
        num = den = 0.0
        for e, (rows, K, info) in enumerate(R.kernels(at, factor[:, line["channel"]], F.use)):
            c = (line["channel"] - line["slide"][e]) % g.shape[1]
            num, den = num + (K @ g[rows, c]) * info / s0[c] ** 2, den + info / s0[c] ** 2
        total = total + line["sn"] * line["sign"] * num / np.sqrt(np.maximum(den, 1e-30))
    return (total / np.sqrt(sum(q["sn"] ** 2 for q in lines))).reshape(dx.shape)


def is_separate(R, pair, x, y):
    """whether the light of the two lines has a peak of its own here, and not that of a source of seg2d beside it"""
    F, half = R.F, int(np.ceil(RIPPLE_BEAMS * R.F.fwhm))
    image = line_image(R, pair, x, y, half)
    dy, dx = np.mgrid[-half:half + 1, -half:half + 1]
    r = np.hypot(dx, dy)
    i = j = half
    while True:                                                  # uphill from the place
        part = image[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]
        a, b = np.unravel_index(np.argmax(part), part.shape)
        a, b = a + max(i - 1, 0), b + max(j - 1, 0)
        if (a, b) == (i, j):
            break
        i, j = a, b
    peak = image[i, j]
    py, px = int(round(y + dy[i, j])), int(round(x + dx[i, j]))
    inside = 0 <= py < F.shape[0] and 0 <= px < F.shape[1]
    if r[i, j] > 0.5 * F.fwhm or not inside or (R.sources is not None and R.sources[py, px]):
        return False
    round_ = r <= RIPPLE_BEAMS * F.fwhm
    if peak < RIPPLE * image[round_].max():
        return False
    label = ndimage.label((image > peak - APART) & round_)[0]
    return bool(image[label == label[i, j]].max() <= peak)


def one_per_line(lines):
    """the best width of every line of one place, strongest first"""
    kept = []
    for q in sorted(lines, key=lambda q: -q["sn"]):
        if not any(p["arm"] == q["arm"] and abs(p["channel"] - q["channel"]) <= 1.5 * max(p["width"], q["width"])
                   for p in kept):
            kept.append(q)
    return kept


def best_pair(lines):
    """the strongest two lines above PAIR_LINE_SNR and further apart than LINES_APART_A, or None"""
    lines = [q for q in lines if q["sn"] >= PAIR_LINE_SNR]
    for n, q in enumerate(lines):
        for p in lines[:n]:
            if abs(p["wave"] - q["wave"]) > LINES_APART_A:
                return p, q                          # lines are sorted: the first partner of the first pair
    return None


def pairs(R, lines):
    """sources: places where two or more lines stand, both measured at that place; strongest first, one per beam.
    sn: of the two best lines together"""
    places = {}
    for q in lines:
        places.setdefault(q["place"], []).append(q)
    todo, out = [], []
    for k, v in places.items():
        v = one_per_line(v)
        pair = best_pair(v)
        if pair:
            todo.append([float(np.hypot(pair[0]["sn"], pair[1]["sn"])), k, v])
    todo.sort(key=lambda t: -t[0])
    while todo:
        sn, k, v = todo.pop(0)
        x, y = v[0]["x"], v[0]["y"]
        if any(np.hypot(x - q["x"], y - q["y"]) < R.F.fwhm for q in out):
            continue
        fallen = [q for q in best_pair(v) if not stands(R, q)]
        if fallen:                                   # the next best pair of this place waits for its turn
            v = [q for q in v if not any(q is p for p in fallen)]
            pair = best_pair(v)
            if pair:
                todo.append([float(np.hypot(pair[0]["sn"], pair[1]["sn"])), k, v])
                todo.sort(key=lambda t: -t[0])
            continue
        pair = best_pair(v)
        if not is_separate(R, pair, x, y):
            continue
        rest = [q for q in v if not any(q is p for p in pair) and stands(R, q)]
        out.append(dict(x=x, y=y, sn=sn, lines=list(pair) + rest))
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
    return dict(sources=pairs(R, found["data"]), flipped=pairs(R, found["flipped"]),
                slid=[pairs(R, v) for v in found["slid"]], n_lines=len(found["data"]),
                n_flipped=len(found["flipped"]), n_slid=float(np.mean([len(v) for v in found["slid"]] or [0])),
                places=len(at), lines=found["data"], flipped_lines=found["flipped"])


def accepted(result, floor=PAIR_SNR):
    """(sources, limit): those above the floor and above everything the two controls of the field give"""
    control = [q["sn"] for q in result["flipped"]] + [q["sn"] for v in result["slid"] for q in v]
    highest = max(control, default=0.0)
    return [q for q in result["sources"] if q["sn"] >= floor and q["sn"] > highest], max(floor, highest)


def forced(R, x, y, lines, shifts_A=(0.0,), wander=1.0, sign=1):
    """The lines of a source measured in another field (visit) at its place: (S/N, expected S/N), arrays shift x line.
    The place may move by `wander` pixels and the wavelength by one channel; the combined S/N picks the place. The
    same is done at wavelengths `shifts_A` away: the chance rate"""
    d = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)], float) * wander
    at = (np.array([x, y]) + d).astype("f4")
    out = np.full((len(shifts_A), len(lines), len(at)), np.nan)
    depth = np.full_like(out, np.nan)
    for n, line in enumerate(lines):
        for arm, A in enumerate(R.arms):
            if not A["wave"][0] < line["wave"] < A["wave"][-1] or (arm != line["arm"] and len(R.arms) > line["arm"]):
                continue
            width = min(A["widths"], key=lambda w: abs(w - line["width"]))
            a, q = R.amplitudes(arm, width, at)
            S = sign * combine(a, q)
            scale = local_scale(S, A["ok"], R.filtered(arm, width)[3])
            S = S / scale
            for k, shift in enumerate(shifts_A):
                c = int(round((line["wave"] + shift - A["wave"][0]) / (A["wave"][1] - A["wave"][0])))
                if 2 <= c < len(A["wave"]) - 2 and A["ok"][c - 1:c + 2].all():
                    out[k, n] = S[:, c - 1:c + 2].max(1)
                    depth[k, n] = line.get("flux", np.nan) * np.sqrt(q[:, :, c].sum(0)) / scale[:, c]
    total = np.where(np.isfinite(out).all(1), (np.maximum(out, 0) ** 2).sum(1), -1)      # shift x place
    best = total.argmax(1)
    return tuple(np.take_along_axis(v, best[:, None, None], 2)[:, :, 0] for v in (out, depth))


def region_of(R, source, area):
    """the patch: connected pixels above half of the peak of the line map, at least a circle of one beam"""
    y, x = np.mgrid[:R.F.shape[0], :R.F.shape[1]]
    half, image = int(3 * R.F.fwhm), np.zeros(R.F.shape)
    dy, dx = np.mgrid[-half:half + 1, -half:half + 1]
    iy, ix = np.round(source["y"] + dy).astype(int), np.round(source["x"] + dx).astype(int)
    on = (iy >= 0) & (ix >= 0) & (iy < R.F.shape[0]) & (ix < R.F.shape[1])
    image[iy[on], ix[on]] = line_image(R, source["lines"][:2], source["x"], source["y"], half)[on]
    r = np.hypot(x - source["x"], y - source["y"])
    beam = r <= 0.5 * R.F.fwhm
    label = ndimage.label((image > 0.5 * image[beam].max()) & (r < 2 * R.F.fwhm))[0]
    own = [k for k in np.unique(label[beam]) if k]
    return beam | (np.isin(label, own) & area)


def patch_mask(shape, regions, stars=()):
    """(pixels of the sources of seg2d and of its masked stars (x, y, radius), pixels of its whole objects). A whole
    object is a region that holds another region of the list: its faint light is searched, its sources are not"""
    regions = [np.asarray(r, bool) for r in regions]
    sources, objects = np.zeros(shape, bool), np.zeros(shape, bool)
    for i, r in enumerate(regions):
        whole = any(k != i and q.sum() < r.sum() and (q & r).sum() >= 0.9 * q.sum() > 0 for k, q in enumerate(regions))
        (objects if whole else sources)[r] = True
    y, x = np.mgrid[:shape[0], :shape[1]]
    for star in stars:
        sources |= np.hypot(x - star[0], y - star[1]) <= star[2]
    return sources, objects


def search_field(F, mode, sources, nslide=NSLIDE, lsf=None):
    """(Residual, area, result of `search`) of a Field and the pixels of its seg2d sources; None without full
    dithering"""
    if len(np.unique(F.e)) < MIN_EXPOSURES:
        return None
    ix = np.clip(np.round(F.x).astype(int), 0, F.shape[1] - 1)
    iy = np.clip(np.round(F.y).astype(int), 0, F.shape[0] - 1)
    R = Residual(F, mode, lsf=lsf)
    R.sources = sources
    bright = R.continuum()
    lit = np.nan_to_num(src.on_pixels(F, bright, F.use)) > FAINT
    free = ~sources[iy, ix] & (bright <= 2 * FAINT)
    if free.sum() < 50:
        return R, np.zeros(F.shape, bool), search(R, np.zeros(F.shape, bool), nslide)
    R.restrict(free)
    area = open_area(F, sources) & ~lit
    return R, area, search(R, area, nslide)


def object_of(objects, x, y, reach):
    """number of the smallest of the regions `objects` that has this place in it, else within `reach` pixels (half a beam), else in the ellipse
    round it (what the stages extract) or within NEAR_BEAMS, else None"""
    from PyAPS import aps_ifu_segment

    at = int(round(y)), int(round(x))

    def away(r):
        return np.min(np.hypot(*(np.argwhere(r) - (y, x)).T))

    def ellipse(r):
        return aps_ifu_segment.inside_ellipse(r.shape, *aps_ifu_segment.enclosing_ellipse(r, 1.0, 1e-3), 1.0)
    tests = (lambda r: r[at], lambda r: away(r) <= reach, lambda r: away(r) <= 2 * src.NEAR_BEAMS * reach or ellipse(r)[at])
    for test in tests:
        near = [i for i, r in enumerate(objects) if r.any() and test(r)]
        if near:
            return min(near, key=lambda i: objects[i].sum())
    return None


def is_part(R, source, region):
    """whether a source inside an object belongs to it: the object shows one of its two best lines at the same wavelength, away from the
    source. No redshift and no line list. Where too little of the object is left to tell, it does"""
    fibres = ls.fibres_of(R.F, region, source["x"], source["y"])
    if len(fibres) < 10:
        return True

    def shown(q):
        arm = R.arms[q["arm"]]
        if "sky" not in arm:
            arm["sky"] = ls.sky_lines(ls.dark_fibres(R.F, q["arm"]), src.sky_bundles(R.F)) if len(R.F.sky_arms) else (0.0, 0.0)
        return ls.shows_line(arm["rest"], arm["ok"], arm["wave"], int(np.argmin(np.abs(arm["wave"] - q["wave"]))), fibres, arm["sky"])
    return any(shown(q) for q in source["lines"][:2])


def run(infiles, headname, outpath, regions, stars=(), holes=0.0, objects=(), **apsob_flags):
    """The step of the pipeline: writes <headname>_seg3d_residual.fits (table of the accepted sources, map of their
    pixels, the area searched) and returns its path, or None when the field is not searched. It changes no patch.
    `regions`: every source of seg2d, the parts of an object too (they are known: not searched). `objects`: the regions of the extended
    objects. A source in one of them, or beside it (`object_of`), has its number, from 1, as PART when it belongs to it (`is_part`), else 0"""
    header = fits.getheader(infiles[0])
    if aps_cube_corrections.ifu_mode(header) == "MIFU" or holes > MAX_HOLES:
        print("INFO: seg3d: not searched (mIFU, or part of the field was not observed)")
        return None
    F = src.load_field(infiles, **apsob_flags)
    mode = "HIGHRES" if "HIGH" in str(header.get("MODE", "")).upper() else "LOWRES"
    done = search_field(F, mode, patch_mask(F.shape, regions, stars)[0])
    if done is None:
        print("INFO: seg3d: not searched (fewer than %d exposures)" % MIN_EXPOSURES)
        return None
    R, area, result = done
    sources, limit = accepted(result)
    grid_header = fits.getheader(aps_cube_corrections.reference_cube(infiles), 1)
    wcs = WCS(grid_header).celestial
    table = table_of(sources, wcs, limit, result, F)
    label = np.zeros(F.shape, np.int16)
    for n, q in enumerate(sources):
        label[region_of(R, q, area) & (label == 0)] = n + 1
    whole, where, part, more = [np.array(o, bool) for o in objects], [None] * len(sources), np.zeros(len(sources), np.int16), True
    while more:                             # a part may be what links the next source to the object
        more = False
        for n, q in enumerate(sources):
            where[n] = where[n] if part[n] else object_of(whole, q["x"], q["y"], 0.5 * F.fwhm)
            if not part[n] and where[n] is not None and is_part(R, q, whole[where[n]]):
                part[n], more = where[n] + 1, True
                whole[where[n]] |= label == n + 1
    table["PART"] = part
    name = "%s/%s_seg3d_residual.fits" % (outpath, headname)
    fits.HDUList([fits.PrimaryHDU(), fits.table_to_hdu(table), fits.ImageHDU(label, wcs.to_header(), name="PATCH"),
                  fits.ImageHDU(area.astype(np.uint8), wcs.to_header(), name="SEARCHED")]).writeto(name, overwrite=True)
    for row, i in zip(table, where):
        if i is not None:
            print("INFO: seg3d: source %d lies in or beside an extended object, which %s" % (row["id"], "shows its lines: a part of it, no patch"
                  if row["PART"] else "shows neither of its lines (%.1f, %.1f A): another source" % (row["WAVE1"], row["WAVE2"])))
    print("INFO: seg3d: %d source(s) above S/N %.1f; turned spectra: %d place(s) with two lines, highest %.1f; "
          "shifted exposures: %.2f per copy, highest %.1f" % (
              len(sources), limit, len(result["flipped"]), table.meta["S3FLIPSN"], table.meta["S3SLID"],
              table.meta["S3SLIDSN"]))
    return name


def join_parts(path, patch_table, areas):
    """The sources of the list `path` that are PART of an object give it their pixels: its area and its row (the smallest ellipse round it)
    grow where they stick out. Returns [(aperture before, aperture after)] of the rows that changed"""
    from PyAPS import aps_ifu_patchmap, aps_ifu_segment

    with fits.open(path) as hdus:
        found, label, wcs = Table(hdus[1].data), np.asarray(hdus["PATCH"].data), WCS(hdus["PATCH"].header).celestial
    pixscale, moved = float(wcs.proj_plane_pixel_scales()[0].to_value("arcsec")), []
    whole = [a for a in areas if a.get("smooth") and a.get("region") is not None]
    for row in found:
        region = label == int(row["id"])
        if "PART" not in found.colnames or not row["PART"] or not region.any():
            continue
        area = whole[int(row["PART"]) - 1]          # the objects that `run` was given
        old = area["aperture"]
        if not (region & ~area["region"]).any():
            continue
        k = next((k for k in range(len(patch_table)) if str(patch_table["type"][k]).strip() == "T"
                  and aps_ifu_patchmap.same(old, aps_ifu_patchmap.aperture_of(patch_table[k]))), None)
        if k is None:
            continue
        area["region"] = area["region"] | region
        x, y, a, b, angle = aps_ifu_segment.enclosing_ellipse(area["region"], pixscale)
        at = wcs.pixel_to_world(x, y).transform_to("icrs")
        for name, value in zip(("RA_icrs", "DEC_icrs", "A_world", "B_world", "angle"),
                               (at.ra.deg, at.dec.deg, a / 3600.0, b / 3600.0, angle)):
            column = patch_table[name]
            column[k] = value * column.unit if hasattr(column, "to_value") else value       # a quantity, or a plain column with a unit
        area.update(spaxels=np.flatnonzero(area["region"]), aperture=aps_ifu_patchmap.aperture_of(patch_table[k]))
        moved.append((old, area["aperture"]))
    return moved


def add_patches(path, patch_table, areas, class_ntop=1):
    """The sources of the list `path` (written by `run`) as patches of the field:
    (patch table with their rows, their areas for the patch map). A row is the smallest ellipse round the pixels of the
    source and has flag 3, as every target that comes from a 3D search; its area has RULE seg3d and belongs to the smallest
    object of `areas` it lies in. A source inside a flag 3 patch that is already there is left out"""
    from PyAPS import aps_ifu_patchmap, aps_ifu_seg3d, aps_ifu_segment

    with fits.open(path) as hdus:
        found, label, wcs = Table(hdus[1].data), np.asarray(hdus["PATCH"].data), WCS(hdus["PATCH"].header).celestial
    pixscale = float(wcs.proj_plane_pixel_scales()[0].to_value("arcsec"))
    earlier = [row for row in patch_table if float(row["flag"]) == aps_ifu_seg3d.SEG3D_PROVENANCE_FLAG]
    edge = ~ndimage.binary_erosion(np.ones(label.shape, bool))
    ellipses, new = [], []
    for row in found:
        region = label == int(row["id"])
        if not region.any() or ("PART" in found.colnames and row["PART"]):
            continue
        at = wcs.pixel_to_world(float(row["X"]), float(row["Y"])).transform_to("icrs")
        if earlier and aps_ifu_seg3d._on_a_patch(at.reshape(1), earlier, 0.5 * SEEING_MIN)[0]:
            continue
        x, y, a, b, angle = aps_ifu_segment.enclosing_ellipse(region, pixscale)
        centre = wcs.pixel_to_world(x, y).transform_to("icrs")
        iy, ix = int(round(float(row["Y"]))), int(round(float(row["X"])))
        round_ = [q for q in areas if q.get("region") is not None and q["region"][iy, ix]]
        parent = min(round_, key=lambda q: q["region"].sum())["aperture"] if round_ else None
        ellipses.append((centre.ra.deg, centre.dec.deg, a / 3600.0, b / 3600.0, angle))
        new.append(dict(region=region, spaxels=np.flatnonzero(region), rule="seg3d", blend=False,
                        truncated=bool((region & edge).any()), parent_aperture=parent, class_at=(at.ra.deg, at.dec.deg)))
    if not new:
        return patch_table, []
    table = aps_ifu_seg3d.append_targets(patch_table, *np.array(ellipses).T, class_ntop=class_ntop)
    for area, row in zip(new, table[len(patch_table):]):
        area["aperture"] = aps_ifu_patchmap.aperture_of(row)
    return table, new


def table_of(sources, wcs, limit, result, F):
    """the list that is written: one row per source, two best lines, and the numbers of the controls in the header"""
    rows = []
    for n, q in enumerate(sources):
        at = wcs.pixel_to_world(q["x"], q["y"]).transform_to("icrs")
        p, s = q["lines"][:2]
        rows.append((n + 1, at.ra.deg, at.dec.deg, q["x"], q["y"], q["sn"], len(q["lines"]), p["wave"], p["sn"],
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
