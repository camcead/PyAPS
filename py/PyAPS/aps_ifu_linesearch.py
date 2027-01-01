"""Emission lines of a LIFU field, found without a line list and without a redshift, for aps_ifu_sources.

Every wavelength slice of the single-exposure fibre spectra, their running continuum removed, is searched for local
contrast on the scale of the beam. The noise of a slice is measured in that slice (from the exposures against each
other), so a sky line is a noisy slice and needs no list. A peak counts when it stands without any one exposure and
without any one fibre, and above what the same search finds in noise. The slices that hold peaks are summed, each with
the weight that is best for its own signal and noise, to one line image, which then goes through the two passes of the
white light (aps_ifu_sources.detect). Detection only: no flux of a product is measured here.

Matched filtering of slices: Herenz & Wisotzki 2017 (A&A 602, A111)."""
import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree
from scipy.stats import norm

from PyAPS import aps_ifu_sources as src

LINE_APART = 30             # channels: closer than this, two peaks can be one line
BLOCK_ANGSTROM = 120.0      # of the running median continuum: wide against a line, narrow against the sensitivity
WIDTHS = (3, 9)             # channels, FWHM of the line filters: the instrument profile and three times it
FALSE = src.FALSE           # false peaks allowed per field, over all slices
PEAK_MIN = 4.0              # sigma: peaks looked at to learn the tail of the noise; no source is accepted at this level
CHECK_MIN = 5.0             # sigma: peaks tested without each exposure and fibre
BRIGHT = 10.0               # sigma per channel: a continuum whose own structure (bands, lines) rules, not the noise
SLIDE_ANGSTROM = 65.0       # more than a line is wide; no two strong lines are this, twice or four times this apart
NOISE_PEAKS = 1000          # highest peaks of a noise search that are tested: the tail is fitted to 200
NEAR, FAR = 1.5, 4.0        # beams: round a knot, outside its own light, where the object moves as it does at the knot
FOLLOWS = 0.95              # correlation of a line with the white light (lines of galaxies: 0.92 and less)
LINES_OWN = 5.0             # sigma: a line that a source shows by itself
PART_KMS = 200.0            # a source belongs to an object that shows light at one of its lines within this velocity,
PART_SNR = 4.5              # this many times the scatter
PART_BESIDE = 300.0         # of the spectrum within this many A
SHARED = 3                  # places that shine at one wavelength: a line of the field, not a chance


def continuum(flux, good, step):
    """running median continuum, linear between blocks, and the block length in channels"""
    n = flux.shape[1]
    count = max(n // max(int(round(BLOCK_ANGSTROM / step)), 30), 2)
    b = n // count
    x, middle = np.arange(n), (np.arange(count) + 0.5) * b
    a = np.where(good, flux, np.nan)
    level = np.stack([np.nanmedian(a[:, i * b:(i + 1) * b if i < count - 1 else n], 1) for i in range(count)], 1)
    level = np.nan_to_num(level)
    i = np.clip(np.searchsorted(middle, x) - 1, 0, count - 2)
    w = np.clip((x - middle[i]) / b, 0, 1).astype("f4")
    return (level[:, i] * (1 - w) + level[:, i + 1] * w).astype("f4"), b


def places(F):
    """where the slices are looked at: a grid of one sigma of the beam over the field"""
    step = int(max(round(F.fwhm / src.SIGMA), 1))
    ok = np.isfinite(src.on_pixels(F, F.v))
    y, x = np.mgrid[0:F.shape[0]:step, 0:F.shape[1]:step]
    m = ok[y, x]
    return np.column_stack([x[m], y[m]]).astype("f4")


def contrast_matrix(F, use, at):
    """local contrast of the one-beam scale at the places `at` from the fibre values"""
    s = src.scales(F)
    d2 = ((at[:, None] - np.column_stack([F.x, F.y])[None]) ** 2).sum(-1).astype("f4")
    fibre = (F.diameter / F.pixscale / 4) ** 2
    means = []
    for q in (s[1], s[2]):
        w = np.exp(-0.5 * d2 / (q * q + fibre)) * use
        means.append(w / np.maximum(w.sum(1, keepdims=True), 1e-9))
    return (means[0] - means[1]).astype("f4")


class Tiles:
    """The product of the contrast matrix with many slices, in blocks: the places of a tile of the field need only the
    fibres near them. What is left out is below the precision of the numbers."""

    def __init__(self, matrix, at, size):
        tile = np.floor(at / size).astype(int)
        number = np.unique(tile, axis=0, return_inverse=True)[1].ravel()
        self.n, self.blocks = len(at), []
        for k in range(number.max() + 1):
            rows = np.flatnonzero(number == k)
            part = matrix[rows]
            near = np.flatnonzero(np.abs(part).max(0) > 1e-6 * np.abs(part).max())
            self.blocks.append((rows, near, part[:, near]))

    def squared(self):
        out = object.__new__(Tiles)
        out.n, out.blocks = self.n, [(rows, near, part ** 2) for rows, near, part in self.blocks]
        return out

    def __matmul__(self, values):
        out = np.empty((self.n, values.shape[1]), np.result_type(self.blocks[0][2], values))
        for rows, near, part in self.blocks:
            out[rows] = part @ values[near]
        return out


def robust(d):
    s = 1.4826 * np.median(np.abs(d), 0)
    return np.maximum(s, 1e-3 * np.median(s[s > 0])) if (s > 0).any() else np.ones_like(s)


class SlitResidual:
    """Takes off slices what a sky line leaves along the slit (aps_ifu_sources.slit_pattern, for many slices at once):
    the median, over a window of the slit and all exposures, of each fibre minus the fibres beside it on the sky that
    sit elsewhere on the slit. Only where it is significant"""

    def __init__(self, F, use):
        places_, n = np.column_stack([F.x, F.y]), len(F.x)
        pairs = cKDTree(places_).query_pairs(1.6 * F.diameter / F.pixscale, output_type="ndarray")
        i, j = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
        keep = use[i] & use[j] & (np.abs(F.fid[i] - F.fid[j]) > src.SLIT_NEAR)
        near = sparse.csr_matrix((np.ones(keep.sum()), (i[keep], j[keep])), shape=(n, n))
        count = np.asarray(near.sum(1)).ravel()
        self.near = (sparse.diags(1.0 / np.maximum(count, 1)) @ near).tocsr().astype("f4")
        step, last = src.SLIT_WINDOW // 2, int(F.fid.max())
        self.centre = np.arange(0, last + step, step)
        have = count >= 2
        self.rows = [np.flatnonzero(have & (np.abs(F.fid - k) <= src.SLIT_WINDOW)) for k in self.centre]
        self.limit = norm.isf(0.5 * FALSE / len(self.centre))
        at = np.clip(F.fid / step, 0, len(self.centre) - 1)
        self.low = np.minimum(at.astype(int), len(self.centre) - 2)
        self.part = (at - self.low).astype("f4")[:, None]

    def __call__(self, g):
        excess = g - self.near @ g
        level = np.zeros((len(self.centre), g.shape[1]), "f4")
        self.scatter = np.zeros_like(level)         # of the fibres of a window about their level
        for k, rows in enumerate(self.rows):
            if len(rows) >= 10:
                a = excess[rows]
                middle = np.median(a, 0)
                self.scatter[k] = 1.4826 * np.median(np.abs(a - middle), 0)
                error = 1.25 * self.scatter[k] / np.sqrt(len(rows))
                level[k] = np.where(np.abs(middle) > self.limit * error, middle, 0)
        self.scatter = self.scatter[np.where(self.part[:, 0] < 0.5, self.low, self.low + 1)]
        return g - level[self.low] * (1 - self.part) - level[self.low + 1] * self.part


def least_shared(F, A, profile):
    """(neighbours, share): the overlapping fibres of the other exposures of every fibre (-1: none), and the least part
    of its light that the best of them gets from a point source anywhere inside the fibre"""
    most = max(int(np.diff(A.indptr).max()), 1)
    beside, share = np.full((len(F.x), most), -1), np.zeros(len(F.x))
    radius = 0.5 * F.diameter / F.pixscale
    angle = np.arange(8) * np.pi / 4
    dx = np.r_[0.0, 0.5 * radius * np.cos(angle), radius * np.cos(angle)]
    dy = np.r_[0.0, 0.5 * radius * np.sin(angle), radius * np.sin(angle)]
    own = src.fibre_response(F, profile, dx, dy)
    for i in range(len(F.x)):
        j = A.indices[A.indptr[i]:A.indptr[i + 1]]
        beside[i, :len(j)] = j
        if len(j):
            other = src.fibre_response(F, profile, (F.x[j] - F.x[i])[:, None] - dx, (F.y[j] - F.y[i])[:, None] - dy)
            share[i] = (other / own).max(0).min()
    return beside, share


def thin(peaks, at, reach):
    """one peak per source and line"""
    kept, index = [], {}
    for q in sorted(peaks, key=lambda q: -q[4]):
        arm, c = q[0], q[1] // 30
        if any(abs(g[1] - q[1]) <= 15 and np.hypot(*(at[g[3]] - at[q[3]])) < reach
               for z in (-1, 0, 1) for g in index.get((arm, c + z), [])):
            continue
        kept.append(q)
        index.setdefault((arm, c), []).append(q)
    return kept


def supported(peaks, at, reach, alone, lowest, key):
    """the peaks above `alone`, and those that an independent one supports: at another place in the same channel (when
    the turned spectra show nothing like it there, and not on a sky line, whose residual is all over the field), or at
    the same place in another channel"""
    places_, channels = at[[q[3] for q in peaks]] if peaks else np.zeros((0, 2)), np.array([q[1] for q in peaks])
    arm = np.array([q[0] for q in peaks])
    out = []
    for q in peaks:
        if q[4] <= alone[q[5]]:
            distance = np.hypot(*(places_ - at[q[3]]).T)
            line = (not q[6]) & (arm == q[0]) & (np.abs(channels - q[1]) <= 4) & (distance > reach)
            place = ((arm != q[0]) | (np.abs(channels - q[1]) > LINE_APART)) & (distance <= 0.25 * reach)
            if not ((line.any() and q[4] > 2 * lowest.get(key(q), 0)) or place.any()):
                continue
        out.append(q)
    return out


def search(F, nnull=2):
    """dict: peaks [(arm, channel, width, place, S/N)] above `threshold`, `flipped`: the highest peak of the
    sign-flipped spectra, `at`: the places, `arms`: residual spectra per arm"""
    use = F.use & ~F.star
    G = F.copy(use=use)
    src.other_exposures(G, G.v)
    A = G.A
    square = np.asarray(A.multiply(A).sum(1)).ravel()
    has = np.asarray((A != 0).sum(1)).ravel() > 0
    overlap = (A > 0).astype("f4")
    at = places(G)
    C = Tiles(contrast_matrix(G, use, at), at, 4 * F.fwhm)
    C2 = C.squared()
    near = cKDTree(at).query(at, k=min(30, len(at)), distance_upper_bound=F.fwhm)[1]
    near = np.where(near == len(at), np.arange(len(at))[:, None], near)
    several = len(np.unique(F.e)) > 1
    profile, tree = src.point_source(F), cKDTree(np.column_stack([F.x, F.y]))
    beside = [np.array(q, int) for q in tree.query_ball_point(at, F.fwhm)]
    light = src.light_maps(G)[0]
    faint = use & has & (light <= np.nanpercentile(light[use], 40))
    slit = SlitResidual(G, use)
    neighbours, share = least_shared(G, A, profile)
    lone_limit = norm.isf(0.5 / use.sum())
    found, flipped, null, arms = [], [], [], []

    def against_others(g):
        d = (g - A @ g) / np.sqrt(1 + square)[:, None]
        d[~has] = 0
        return d

    for arm, (wave, flux, good) in enumerate(F.arms):
        step = abs(wave[1] - wave[0])
        level, block = continuum(np.where(good, flux, 0), good, step)
        rest = np.where(good & use[:, None], flux - level, 0).astype("f4")
        live = good[use].mean(0) > 0.5
        live[:block // 4] = live[-(block // 4):] = False
        arms.append(dict(rest=rest, wave=wave, live=live))
        dark = arms[-1]["dark"] = dark_fibres(F, arm)
        for width in WIDTHS:
            stride = max(width // 3, 1)
            ch = np.arange(stride // 2, len(wave), stride)
            ch = ch[live[ch]]
            if not len(ch):
                continue
            g = ndimage.gaussian_filter1d(rest, width / src.SIGMA, axis=1)[:, ch]
            g = np.where(use[:, None], slit(g), 0).astype("f4")
            scatter = slit.scatter
            d = against_others(g)
            # what the subtraction of a sky line leaves is the same in every exposure: the dedicated sky fibres show it
            left = np.zeros(len(ch))
            if len(dark) >= 20:
                q = ndimage.gaussian_filter1d(dark, width / src.SIGMA, axis=1)[:, ch]
                left = 1.4826 * np.median(np.abs(q - np.median(q, 0)), 0)
            s0 = np.maximum(robust(d[faint]), left)
            # one exposure alone: a cosmic ray
            up = (overlap @ (g > src.LEVEL * s0).astype("f4")) > 0
            down = (overlap @ (g < -src.LEVEL * s0).astype("f4")) > 0
            lone = (np.abs(d) > lone_limit * s0) & ~(up & (d > 0)) & ~(down & (d < 0))
            # or shared by less than any place of a point source would: a cosmic ray beside a chance peak
            best = {}
            for sign in (1, -1):
                best[sign] = np.max([np.where((k >= 0)[:, None], sign * g[k], -np.inf) for k in neighbours.T], 0)
            for sign in (1, -1):
                lone |= (sign * d > lone_limit * s0) & (best[sign] + src.LEVEL * s0 < share[:, None] * sign * g)
            if lone.any():
                g = np.where(lone, 0, g)
                d = against_others(g)
            s0 = np.maximum(robust(d[faint]), left)     # the noise of the slice: a sky line is a noisy slice
            factor, nb = np.ones(g.shape, "f4"), max(block // stride, 20)
            for i in range(0, g.shape[1], nb):      # and of the fibre there, against the faint ones
                last = g.shape[1] - i < nb // 2
                j = slice(max(g.shape[1] - nb, 0) if last else i, min(i + nb, g.shape[1]))
                one = 1.4826 * np.median(np.abs(d[:, j] / s0[j]), 1)
                two = 1.4826 * np.median(np.abs(g[:, j] / s0[j]), 1)
                factor[:, j] = np.maximum(np.maximum(one, two), 1)[:, None]
            # absorption lines and structure of the continuum: the negative side of residual / continuum
            c = level[:, ch]
            lit = use[:, None] & (c > BRIGHT * factor * s0)
            below = lit & (g < 0)
            kappa = float(np.sqrt(np.mean((g[below] / c[below]) ** 2))) if below.sum() > 1000 else 0.0
            # a slice noisier than the quiet fifth of those round it holds a sky line, whose residual differs from
            # fibre to fibre more at some places of the slit (its ends) than at others
            error = 1.17 / np.sqrt(faint.sum())                 # of s0
            sky_line = s0 > (1 + 4 * error) * ndimage.percentile_filter(s0, 20, 2 * nb + 1, mode="nearest")
            uneven = np.where(sky_line, scatter / np.sqrt(1.1), 0)       # neighbours taken off add a tenth of variance
            sigma = np.sqrt(np.maximum(factor * s0, uneven) ** 2 + (kappa * np.maximum(c, 0)) ** 2)
            unit = np.sqrt(C2 @ np.where(use[:, None], sigma ** 2, 0)).astype("f4")

            def peaks(values, store, most=20000, need=None, sign=0):
                """local maxima in place and wavelength that no single exposure or fibre makes; the level that asks"""
                R = whole * sign if sign else (C @ np.where(use[:, None], values, 0).astype("f4")) / unit
                ii, jj = np.nonzero(R > PEAK_MIN)
                for shift in (-2, -1, 1, 2):
                    top = R[ii, jj] >= R[ii, np.clip(jj + shift, 0, R.shape[1] - 1)]
                    ii, jj = ii[top], jj[top]
                top = np.ones(len(ii), bool)
                for k in range(near.shape[1]):
                    for shift in (0, -1, 1, -2, 2):
                        top &= R[ii, jj] >= R[near[ii, k], np.clip(jj + shift, 0, R.shape[1] - 1)]
                ii, jj = ii[top], jj[top]
                height = R[ii, jj]
                if several and len(height):
                    q = np.flatnonzero(height > CHECK_MIN)
                    q = q[np.argsort(-height[q])][:most]
                    low = np.array([src.lowest_snr(G, values[:, jj[h]], sigma[:, jj[h]], *at[ii[h]], profile, tree,
                                                   fibres=True) for h in q])
                    # among N peaks one exposure makes alone, chance lifts some over any fixed level: the level that
                    # lets FALSE of them through
                    if need is None:
                        single = max(int((low < src.LEVEL).sum()), 1)
                        need = max(norm.isf(min(FALSE / single, norm.sf(src.LEVEL))), src.LEVEL)
                    q = q[low > need] if len(q) else q
                    ii, jj, height = ii[q], jj[q], height[q]
                store += [(arm, int(ch[b]), width, int(a), float(z), bool(lit[beside[a], b].any()),
                           bool(sky_line[b]))
                          for a, b, z in zip(ii, jj, height)]
                return need

            whole = (C @ np.where(use[:, None], g, 0).astype("f4")) / unit
            need = peaks(g, found, sign=1)
            peaks(-g, flipped, NOISE_PEAKS, need, sign=-1)
            # noise: the exposures shifted against each other in wavelength. A line then stands in one exposure only,
            # chance peaks and coincidences of two cosmic rays stay as frequent as they are
            z = g / sigma
            for turn in range(nnull):
                slid = np.empty_like(z)
                for k, e in enumerate(np.unique(F.e)):
                    m = F.e == e
                    slid[m] = np.roll(z[m], k * (turn + 1) * int(round(SLIDE_ANGSTROM / step / stride)), axis=1)
                peaks(slid * sigma, null, NOISE_PEAKS, need)

    reach = 2 * F.fwhm

    def key(q):
        return q[0], q[1] // 15

    # what a source leaves in the noise and in the turned spectra (its fibres with other signs, the dark ring of the
    # filter) stands at its own wavelength and place, and is lower than the source
    by_channel = {}
    for q in found:
        by_channel.setdefault((q[0], q[1] // 30), []).append(q)

    def of_a_source(q):
        near_ = [p for z in (-1, 0, 1) for p in by_channel.get((q[0], q[1] // 30 + z), ())
                 if abs(p[1] - q[1]) <= 15 and p[4] > q[4]]
        return any(np.hypot(*(at[p[3]] - at[q[3]])) < 2 * reach for p in near_)

    null = [q for q in null if not of_a_source(q)]
    flipped = [q for q in flipped if not of_a_source(q)]

    highest, lowest, shared = {}, {}, {}
    for q in found:
        highest[key(q)] = max(highest.get(key(q), 0), q[4])
    for q in flipped:
        lowest[key(q)] = max(lowest.get(key(q), 0), q[4])
    for q in thin(found, at, reach):
        shared[key(q)] = shared.get(key(q), 0) + (q[4] > CHECK_MIN + 1)

    # two heights. `chance`: what Gaussian noise reaches FALSE times per field over all places and channels. `alone`:
    # what the noise search reaches, with its coincidences of two cosmic rays (exponential tail through its peaks), and
    # the highest peak of the turned spectra. A peak between the two counts when a second one, independent of it,
    # supports it: another place at the same wavelength, or another line at the same place. Places with a bright
    # continuum have an `alone` of their own: the bands of one cool star must not hide a faint line elsewhere
    trials = len(at) / 4.0 * sum(a["live"].sum() / w * 2 for a in arms for w in WIDTHS)
    chance = float(norm.isf(FALSE / trials))

    def tail(peaks_):
        top = np.array(sorted((q[4] for q in peaks_), reverse=True))[:200]
        if len(top) < 10:
            return max(chance, 1.0 * top[0] if len(top) else 0.0)
        return max(chance, top[-1] + np.log(len(top) / (0.5 * FALSE * nnull)) * max(np.mean(top - top[-1]), 0.05))

    def lines_above(t):
        return {k for k, v in highest.items() if v > t and v > 2 * lowest.get(k, 0) and shared.get(k, 0) >= SHARED}

    # the residuals of a real line are not noise: its slices leave the noise sample
    noise_peaks, lines = thin(null, at, reach), lines_above(chance)
    left_out = {(a, c + z) for a, c in lines for z in (-1, 0, 1)}
    noise_peaks = [q for q in noise_peaks if key(q) not in left_out]
    turned = [max((q[4] for q in flipped if q[5] == kind), default=0.0) for kind in (False, True)]
    alone = [max(tail([q for q in noise_peaks if q[5] == kind]), turned[kind]) for kind in (False, True)]
    good = [q for q in found if q[4] > chance and q[4] > lowest.get(key(q), 0)]
    good = supported(good, at, reach, alone, lowest, key)
    return dict(peaks=good, turned_peaks=thin([q for q in flipped if q[4] > chance], at, reach), threshold=chance, alone=[float(v) for v in alone], at=at,
                flipped=turned, noise_peaks=len(noise_peaks),
                arms=arms, slit=slit)


def is_ripple(line, continuum, white):
    """whether a line (its light, and that of the continuum under it, per fibre) is lower than the continuum and the same
    part of it in every fibre: a feature that all stars of the field have, or a step of the calibration. It says no more than the
    white light, and its image is that of the stars. The lines of a nebula also follow its white light, which is made of
    them, but they stand high above the continuum."""
    lit = white >= np.percentile(white, 90)
    return bool(np.corrcoef(line, white)[0, 1] > FOLLOWS and np.median(line[lit]) < np.median(continuum[lit]))


def line_field(F, info):
    """(sum of the lines per fibre, its peaks); (None, []) without a line. info: lines, threshold, extra noise"""
    s = search(F)
    at, reach = s["at"], 2 * F.fwhm
    info.update(slit=s["slit"], threshold=round(s["threshold"], 2), alone=[round(v, 2) for v in s["alone"]],
                noise_peaks=s["noise_peaks"],
                flipped=[round(v, 2) for v in s["flipped"]], lines=[], arms=s["arms"])
    lines = []
    for a, arm in enumerate(s["arms"]):
        channels = np.zeros(len(arm["wave"]), bool)
        for q in s["peaks"]:
            if q[0] == a:
                half = max(int(round(1.5 * q[2] / src.SIGMA)), 1)
                channels[max(q[1] - half, 0):q[1] + half + 1] = True
        label, _n = ndimage.label(channels & arm["live"])
        for (part,) in ndimage.find_objects(label):
            own = [q for q in s["peaks"] if q[0] == a and part.start - 1 <= q[1] < part.stop + 1]
            if own:
                best = max(own, key=lambda q: q[4])
                lines.append(dict(arm=a, start=part.start, stop=part.stop, wave=float(arm["wave"][best[1]]), sn=best[4],
                                  peaks=thin(own, at, reach)))
    if not lines:
        return None, []
    G = F.copy(use=F.use & ~F.star)
    values = np.stack([s["arms"][l["arm"]]["rest"][:, l["start"]:l["stop"]].sum(1) for l in lines], 1)
    values = s["slit"](values)
    same = []
    for i, l in enumerate(lines):
        (_w, flux, good), part = F.arms[l["arm"]], slice(l["start"], l["stop"])
        below = (np.where(good, flux, 0)[:, part] - s["arms"][l["arm"]]["rest"][:, part]).sum(1)
        same.append(is_ripple(values[:, i][G.use], below[G.use], F.v[G.use]))
    if any(same):
        gone = {id(q) for l, out in zip(lines, same) if out for q in l["peaks"]}
        info["follow_continuum"] = [round(l["wave"], 1) for l, out in zip(lines, same) if out]
        inside = [(l["arm"], l["start"], l["stop"]) for l, out in zip(lines, same) if out]
        s["peaks"] = [q for q in s["peaks"] if id(q) not in gone
                      and not any(q[0] == a and i - 1 <= q[1] < j + 1 for a, i, j in inside)]
        lines, values = [l for l, out in zip(lines, same) if not out], values[:, ~np.array(same)]
        if not lines:
            return None, []
    light = src.light_maps(G)[0]
    faint = G.use & (light <= np.nanpercentile(light[G.use], 40))
    noise = np.array([src.mad(src.other_exposures(G, values[:, i])[faint]) for i in range(len(lines))])
    noise = np.maximum(noise, 1e-3 * np.median(noise))
    fibre = cKDTree(np.column_stack([F.x, F.y])).query(at)[1]
    height = np.array([max(float(np.median(values[fibre[[q[3] for q in l["peaks"]]], i])), 0)
                       for i, l in enumerate(lines)])
    weight = height / noise ** 2                    # best for a source with these lines
    if not weight.any():
        return None, []
    weight = weight / np.sqrt((weight ** 2 * noise ** 2).sum())
    # what the structure of a bright continuum adds to each fibre: the same sum at wrong wavelengths
    rng, wrong = np.random.default_rng(4), []
    for _ in range(24):
        v = 0.0
        for l, w in zip(lines, weight):
            arm = s["arms"][l["arm"]]
            n, step = l["stop"] - l["start"], abs(arm["wave"][1] - arm["wave"][0])
            shift = int(rng.uniform(15, 60) / step) * rng.choice([-1, 1])
            start = int(np.clip(l["start"] + shift, 0, arm["rest"].shape[1] - n))
            v = v + w * arm["rest"][:, start:start + n].sum(1)
        wrong.append(v)
    info.update(lines=lines, weight=weight, values=values, noise=noise,
                extra=1.4826 * np.median(np.abs(np.stack(wrong) - np.median(wrong, 0)), 0))

    def named(peaks_):
        return [dict(x=float(at[q[3]][0]), y=float(at[q[3]][1]), arm=q[0], channel=q[1], width=q[2], sn=q[4],
                     bright=q[5], sky=q[6]) for q in peaks_]

    peaks = named(thin(s["peaks"], at, reach))
    info.update(peaks=peaks, turned_peaks=named(s["turned_peaks"]))
    return values @ weight, peaks


def knots_under_stars(F, info, holes, draws=80):
    """indices of `holes` (x, y, radius) whose middle is brighter in the lines of the field than what is round them:
    a moving star has no emission line, so a bright knot lies under it. Only lines seen at SHARED places or more count,
    and two of them, more than a continuum window apart, must each be brighter there: the residual of an absorption band
    of the air is as bright as the star, in one stretch of the spectrum. The error is that of the same sum at wrong
    wavelengths in the same fibres, so the bands of the star are in it; no exposure may make it alone"""
    exposures = np.unique(F.e)
    known = [(l, w) for l, w in zip(info.get("lines") or [], info.get("weight", ())) if len(l["peaks"]) >= SHARED]
    if len(known) < 2 or not len(holes):
        return []
    centre = np.array([np.mean(F.arms[l["arm"]][0][l["start"]:l["stop"]]) for l, _w in known])
    limit, rng, out = float(norm.isf(src.FALSE / len(holes))), np.random.default_rng(5), []
    for h, (x, y, radius) in enumerate(holes):
        away = np.hypot(F.x - x, F.y - y)
        near = np.flatnonzero(F.use & (away <= radius + 1.5 * F.fwhm))
        middle = away[near] <= 0.5 * F.fwhm
        ring = (away[near] > max(radius, F.fwhm)) & ~F.star[near]
        rest = []
        for wave, flux, good in F.arms:
            g, f = good[near], np.where(good[near], flux[near], 0)
            rest.append(np.where(g, f - continuum(f, g, abs(wave[1] - wave[0]))[0], 0))
        parts = np.zeros((len(known), draws + 1, len(near)))         # the first draw at the lines themselves
        for k in range(draws + 1):
            for i, (l, w) in enumerate(known):
                wave, n = F.arms[l["arm"]][0], l["stop"] - l["start"]
                shift = int(rng.uniform(15, 60) / abs(wave[1] - wave[0])) * rng.choice([-1, 1]) if k else 0
                start = int(np.clip(l["start"] + shift, 0, len(wave) - n))
                parts[i, k] = w * rest[l["arm"]][:, start:start + n].sum(1)

        def excess(sums):
            return [np.mean(sums[:, middle & (F.e[near] == e)], 1) - np.median(sums[:, ring & (F.e[near] == e)], 1)
                    for e in exposures if (middle & (F.e[near] == e)).any() and (ring & (F.e[near] == e)).sum() > 3]

        def height(each):
            v = np.mean(each, 0)
            return (v[0] - np.median(v[1:])) / max(1.4826 * np.median(np.abs(v[1:] - np.median(v[1:]))), 1e-9)

        each = excess(parts.sum(0))
        if len(each) < 2 or height(each) <= limit \
                or min(height(each[:i] + each[i + 1:]) for i in range(len(each))) <= src.LEVEL:
            continue
        seen = centre[[height(excess(p)) > src.LEVEL for p in parts]]
        if len(seen) and np.ptp(seen) > BLOCK_ANGSTROM:
            out.append(h)
    return out


def line_zero(F, info):
    """(zero, error) of the summed line light from the dedicated sky fibres: the bundle with the LEAST of it, so that a
    nebula that also covers sky fibres does not take itself away"""
    if len(F.sky["x"]) < 5:
        return 0.0, 0.0
    rest = [flux - continuum(flux, good, abs(wave[1] - wave[0]))[0] for wave, flux, good in F.sky_arms]
    v = sum(w * rest[l["arm"]][:, l["start"]:l["stop"]].sum(1) for l, w in zip(info["lines"], info["weight"]))
    v = v[F.sky_rows]
    bundle = src.sky_bundles(F)
    groups = [v[bundle == b] for b in np.unique(bundle)]
    level = np.array([np.median(g) for g in groups])
    error = float(np.median([1.25 * src.mad(g) / np.sqrt(len(g)) for g in groups]))
    n = len(level)          # the lowest of n equal bundles lies this much below them by chance
    return float(level.min() + error * (np.sqrt(2 * np.log(n)) - 0.6 if n > 2 else 0)), error


def object_lines(F, info, mask, x, y):
    """The lines that an object shows round the place (x, y) but not at it: list of dict(arm, low, high: channels at half
    of the peak; wave, sn, n: directions of six that show it).

    The spectra of the fibres of `mask` from NEAR to FAR beams from the place, continuum off, are averaged, and what the
    dedicated sky fibres show on average is taken off. A line stands above the channels beside it (LINE_APART on both
    sides), by more than chance passes FALSE times in the whole spectrum, in every exposure, and in each direction
    counted by LEVEL. The error of a channel: the scatter of the fibres, that of the sky bundles, which sit at different
    places of the slit (what a sky line leaves), and the structure of the average spectrum round it (what stars leave).
    Near the place the motion of the object is that of the place, so the range is the instrument profile and the motion
    there, as measured."""
    away = np.hypot(F.x - x, F.y - y)
    inside = mask[np.clip(np.round(F.y).astype(int), 0, mask.shape[0] - 1),
                  np.clip(np.round(F.x).astype(int), 0, mask.shape[1] - 1)]
    ring = np.flatnonzero(F.use & ~F.star & inside & (away >= NEAR * F.fwhm) & (away <= FAR * F.fwhm))
    if len(ring) < 4 * SHARED:
        return []
    exposure, sector = F.e[ring], np.floor(np.arctan2(F.y[ring] - y, F.x[ring] - x) / (np.pi / 3)).astype(int) % 6
    s, lines, side = WIDTHS[0] / src.SIGMA, [], (2 * LINE_APART + 1)
    limit = norm.isf(FALSE * WIDTHS[0] / max(sum(int(q["live"].sum()) for q in info.get("arms", ())), 1))

    def narrow(spectrum):
        return spectrum - ndimage.median_filter(spectrum, side, mode="nearest")
    for a, arm in enumerate(info.get("arms", ())):
        rest = ndimage.gaussian_filter1d(arm["rest"][ring], s, axis=1)
        dark, sky_error = 0.0, 0.0
        if arm.get("dark") is not None and len(arm["dark"]) >= 20:
            sky, bundle = ndimage.gaussian_filter1d(arm["dark"], s, axis=1), src.sky_bundles(F)
            sky = np.array([narrow(np.median(sky[bundle == b], 0)) for b in np.unique(bundle)])
            dark, sky_error = np.median(sky, 0), 1.4826 * np.median(np.abs(sky - np.median(sky, 0)), 0)
        level = np.where(arm["live"], narrow(rest.mean(0)) - dark, 0)
        structure = 1.4826 * ndimage.median_filter(np.abs(level), 2 * side + 1, mode="nearest")
        error = np.sqrt(rest.var(0) / len(ring) + sky_error ** 2 + structure ** 2)
        z = level / np.where(error > 0, error, np.inf)
        for c in np.flatnonzero((z > limit) & (level >= ndimage.maximum_filter1d(level, 2 * WIDTHS[0] + 1))):
            low, high = c, c
            while low > 0 and level[low - 1] > 0.5 * level[c]:
                low -= 1
            while high < len(level) - 1 and level[high + 1] > 0.5 * level[c]:
                high += 1
            window = slice(low, high + 1)
            beside = np.r_[max(low - LINE_APART, 0):low, high + 1:min(high + 1 + LINE_APART, len(level))]
            each = arm["rest"][ring][:, window].mean(1) - np.median(arm["rest"][ring][:, beside], 1)
            each = each - np.mean(dark[window] if np.ndim(dark) else 0.0)

            def stands(rows):
                return rows.sum() > 2 and each[rows].mean() > src.LEVEL * each[rows].std() / np.sqrt(rows.sum())
            if all(stands(exposure == e) for e in np.unique(F.e)):
                lines.append(dict(arm=a, low=int(low), high=int(high), sn=float(z[c]), n=int(sum(
                    stands(sector == k) for k in range(6))), wave=round(float(arm["wave"][c]), 1)))
    return lines


def on_own_line(lines, arm, channel):
    """the line of `lines` (object_lines) seen in SHARED directions or more whose range holds this channel, else None"""
    return next((l for l in lines if l["n"] >= SHARED and l["arm"] == arm and l["low"] <= channel <= l["high"]), None)


def lines_shared(F, info, mask, q):
    """(number of lines that a source of the summed lines shows by themselves, above LINES_OWN sigma each, or 1, its strongest, when none is;
    how many of them the object with these pixels shows as well, `shows_line`). None instead of the second where too little of the object is
    left to tell"""
    if q.get("single") is not None or not info.get("lines"):
        return 0, None
    light, noise = _light_of_lines(F, info, q), info["weight"] * info["noise"]
    sn = q["sn"] * light / max(light.sum(), 1e-30) * np.sqrt((noise ** 2).sum()) / noise
    own = [l for l, s in zip(info["lines"], sn) if s > LINES_OWN] or [info["lines"][int(np.argmax(sn))]]
    fibres = fibres_of(F, mask, q["x"], q["y"])
    if len(fibres) < 10:
        return len(own), None
    arms = [info["arms"][l["arm"]] for l in own]
    for arm in arms:
        if "sky" not in arm:
            arm["sky"] = sky_lines(arm.get("dark"), src.sky_bundles(F) if arm.get("dark") is not None else None)
    return len(own), sum(shows_line(arm["rest"], arm["live"], arm["wave"], (l["start"] + l["stop"]) // 2, fibres, arm["sky"])
                         for arm, l in zip(arms, own))


def fibres_of(F, region, x, y):
    """numbers of the good fibres in a region, without those within a beam of a place"""
    at = tuple(np.clip(np.round(q).astype(int), 0, n - 1) for q, n in ((F.y, F.shape[0]), (F.x, F.shape[1])))
    return np.flatnonzero(F.use & region[at] & (np.hypot(F.x - x, F.y - y) > F.fwhm))


def dark_fibres(F, arm):
    """spectra of the dedicated sky fibres in one arm, continuum off (fibre x channel): those of F.sky, without dead ones"""
    if len(F.sky_arms) <= arm:
        return np.zeros((0, len(F.arms[arm][0])))
    wave, dark, good = F.sky_arms[arm]
    if len(dark) >= 20:
        dark = np.where(good, dark - continuum(np.where(good, dark, 0), good, abs(wave[1] - wave[0]))[0], 0)
    return dark[F.sky_rows] if len(dark) == len(F.sky_rows) else dark


def sky_lines(dark, bundles):
    """(light, error) per channel that the dedicated sky fibres `dark` (fibre x channel, continuum off) still show after the sky
    subtraction: the median over the bundles, and the scatter between them. (0, 0) without enough sky fibres"""
    if dark is None or len(dark) < 20:
        return 0.0, 0.0
    each = np.array([dark[bundles == b].mean(0) for b in np.unique(bundles)])
    light = np.median(each, 0)
    return light, 1.4826 * np.median(np.abs(each - light), 0)


def shows_line(rest, ok, wave, channel, fibres, sky=(0.0, 0.0)):
    """whether the light of `fibres` (rows of `rest`, continuum off) has an emission line within PART_KMS of this channel: a peak
    of their mean spectrum, or light in the whole range (an object that turns spreads its line over it), PART_SNR times the error.
    The error: the scatter of the same measure in the channels beside it, and for a peak what the sky lines leave at that channel.
    `sky`: `sky_lines`, whose light is taken off. The mean of many fibres has so little noise that the rest of a sky line would
    count as a line. Channels that are not `ok` are left out"""
    step = abs(float(wave[1] - wave[0]))
    reach = max(int(np.ceil(wave[channel] * PART_KMS / 299792.458 / step)), 2)
    channels = np.arange(len(wave))
    near = slice(max(channel - reach, 0), channel + reach + 1)
    away = ok & (np.abs(channels - channel) > 3 * reach) & (np.abs(channels - channel) <= PART_BESIDE / step)
    if away.sum() < 50 or not ok[near].any():
        return False

    def peak(values):
        return ndimage.gaussian_filter1d(values, WIDTHS[0] / src.SIGMA)

    def wide(values):
        return ndimage.uniform_filter1d(values, 2 * reach + 1)
    live = ok.astype(float)
    mean, error = np.where(ok, rest[fibres].mean(0) - sky[0], 0.0), np.where(ok, sky[1], 0.0)
    for smooth, window in ((peak, near), (wide, slice(channel, channel + 1))):
        share = smooth(live)
        seen = share > 0.3                      # of the filter lies on channels in use
        level = np.where(seen, smooth(mean) / np.maximum(share, 0.3), 0.0)
        left = np.sqrt(np.maximum(smooth(error ** 2) / np.maximum(share, 0.3), 0.0)) if smooth is peak else np.zeros(len(wave))
        middle = np.median(level[away])
        noise = np.hypot(1.4826 * np.median(np.abs(level[away] - middle)), left)
        if (seen & (level - middle > PART_SNR * noise))[window].any():
            return True
    return False


def _light_of_lines(F, info, q):
    """light of every line at the peak of a source, through the filter the source was found with"""
    k, parts = q["scale"], info.setdefault("parts", {})
    if k not in parts:
        images = [src.on_pixels(F, info["values"][:, i] * w) for i, w in enumerate(info["weight"])]
        ok = np.isfinite(images[0])
        op = src.contrast(k, src.scales(F), ok) if k < src.NSCALE else (    # extended light: as aps_ifu_sources.cold sees it
            lambda image: np.nan_to_num(src.smooth(image, 2 * F.fwhm / src.SIGMA, ok)))
        parts[k] = np.array([op(np.where(ok, np.nan_to_num(image), 0)) for image in images])
    return parts[k][:, q["y"], q["x"]]


def lone_line(F, info, q):
    """(wavelength, arm, channel) of the line that a source of the summed lines rests on alone, else None. Alone: without that line (and
    what is within LINE_APART channels of it) less than LEVEL sigma of the source is left"""
    lines, weight = info["lines"], info["weight"]
    arm = np.array([l["arm"] for l in lines])
    channel = np.array([0.5 * (l["start"] + l["stop"]) for l in lines])
    light = _light_of_lines(F, info, q)
    if light.sum() <= 0:
        return None
    share, noise = light / light.sum(), (weight * info["noise"]) ** 2
    for i in np.argsort(-light):
        other = (arm != arm[i]) | (np.abs(channel - channel[i]) > LINE_APART)
        if not other.any() or q["sn"] * share[other].sum() <= src.LEVEL * np.sqrt(noise[other].sum() / noise.sum()):
            # the channel of this source, not of the brightest place with that line
            line, near = lines[i], np.hypot(F.x - q["x"], F.y - q["y"])
            low, high = max(line["start"] - LINE_APART // 2, 0), line["stop"] + LINE_APART // 2
            rest = info["arms"][line["arm"]]["rest"][:, low:high]
            inner, ring = F.use & (near <= F.fwhm / 2), F.use & (near > F.fwhm) & (near <= 2 * F.fwhm)
            excess = rest[inner].mean(0) - (np.median(rest[ring], 0) if ring.sum() > 3 else 0)
            excess = ndimage.gaussian_filter1d(excess, WIDTHS[0] / src.SIGMA)
            inside = slice(line["start"] - low, line["stop"] - low)
            at = line["start"] + int(np.argmax(excess[inside]))
            return round(float(F.arms[line["arm"]][0][at]), 1), int(line["arm"]), at
    return None


def detect_lines(F, info=None):
    """(compact sources, extended light) of the summed emission lines, as aps_ifu_sources.detect gives them"""
    info = {} if info is None else info
    value, peaks = line_field(F, info)
    if value is None:
        return [], []
    zero = line_zero(F, info)
    info["zero"], info["detection"] = [round(float(z), 3) for z in zero], {}
    G = F.copy(v=value, use=F.use & ~F.star, extra=info["extra"])
    compact, extended = src.detect(G, zero, info["detection"])
    # a source with one line can drown in the sum of many: it is added from its own slice. The line must not be one
    # that shines all over the field (the sum has it), and be higher than anything in the sign-flipped spectra
    s, image = src.scales(F), info["detection"]["image"]
    ok = np.isfinite(image)
    have = np.any([q["mask"] for q in compact] + [np.zeros(ok.shape, bool)], 0)
    yy, xx = np.indices(ok.shape)
    fibre_pixels = int(round(np.pi * (0.5 * F.diameter / F.pixscale) ** 2))
    for p in sorted(peaks, key=lambda p: -p["sn"]):
        x, y = int(round(p["x"])), int(round(p["y"]))
        common = any(l["arm"] == p["arm"] and l["start"] - 2 <= p["channel"] <= l["stop"] + 2
                     and len(l["peaks"]) >= SHARED for l in info["lines"])
        if common or p["sn"] <= info["flipped"][p["bright"]] or not ok[y, x] \
                or have[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].any() \
                or any(np.hypot(q["x"] - x, q["y"] - y) < F.fwhm for q in compact):
            continue
        arm, half = info["arms"][p["arm"]], max(int(round(p["width"] / 2)), 1)
        one = arm["rest"][:, max(p["channel"] - half, 0):p["channel"] + half + 1].sum(1)
        one = info["slit"](one[:, None])[:, 0]
        R = src.contrast(1, s, ok)(np.where(ok, np.nan_to_num(src.on_pixels(G, one)), 0))
        seg = src.run_sep(R / max(src.mad(R[ok]), 1e-9), ok, src.LEVEL, fibre_pixels, split=False)
        disc = (np.hypot(xx - x, yy - y) <= F.fwhm / 2) & ok
        mask = (seg == seg[y, x]) if seg[y, x] else disc
        if mask.sum() > 4 * np.pi * F.fwhm ** 2:        # wider than four beams: not what one slice can outline
            mask = disc
        compact.append(dict(x=x, y=y, sn=p["sn"], scale=0, mask=(mask | disc) & ok,
                            single=round(float(arm["wave"][p["channel"]]), 1)))
        have |= compact[-1]["mask"]
        if not any(np.hypot(o["x"] - p["x"], o["y"] - p["y"]) <= F.fwhm / 2
                   and (o["arm"] != p["arm"] or abs(o["channel"] - p["channel"]) > LINE_APART) for o in peaks):
            compact[-1]["one_line"] = compact[-1]["single"], int(p["arm"]), int(p["channel"])
    for q in compact + extended:
        if "single" not in q:
            q["one_line"] = lone_line(G, info, q)
    return compact, extended
