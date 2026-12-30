"""The light of catalogued stars in the fibres of the single exposures (seg2d_region = contrast).

A bright star has faint light many beams away from its peak. Without a model that light is taken for rings and arcs of
small sources, for a halo that looks like a galaxy, or for extended light over a whole star field. A catalogued moving
star IS a point source, so its light is known once the point spread is: here the point spread of the field is measured on
its own bright stars (width of each exposure, slope of the wings), every star is fitted with it, and the detection runs
on what is left. Detection only: no spectrum and no flux is changed.

Nothing is fitted where no star is known (no catalogue, no star on the field).
"""
import functools

import numpy as np
from scipy import ndimage, signal
from scipy.spatial import cKDTree

WIDTHS = 0.4 * 1.15 ** np.arange(18)            # arcsec, FWHM of the seeing: 0.4 to 4.3
SLOPES = (1.6, 2.0, 2.5, 3.0, 4.0, 5.0)         # Moffat beta
STEP, HALF = 0.1, 40.0                          # arcsec, of the profile
POOR = 0.3                                      # of its light: a star the model misses by more is not taken off
WIDER = 1.5                                     # times the narrowest star of the field, fitted alike: no star
HALO_FROM, FALL = 5.0, 10.0                     # arcsec; a star whose light 1000 times down is a tenth of sigma or more
HALO_MOST = 0.001                               # of the height, at HALO_FROM: fields of many stars give 0.0002 to 0.0008
SHAPE_STARS = 6                                 # the shape comes from this many stars at most


@functools.lru_cache(maxsize=256)
def profile(width, slope, diameter):
    """light a round fibre gets from a unit point source at 0, STEP, 2 STEP ... arcsec from it: Moffat times fibre"""
    n = int(4.0 * max(width, diameter) / STEP) + int(diameter / STEP)
    y, x = np.mgrid[-n:n + 1, -n:n + 1] * STEP
    alpha = width / (2 * np.sqrt(2 ** (1 / slope) - 1))
    norm = (slope - 1) / (np.pi * alpha ** 2)
    psf = norm * (1 + (x * x + y * y) / alpha ** 2) ** -slope
    m = int(0.5 * diameter / STEP) + 1
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1] * STEP
    disc = (np.hypot(xx, yy) <= 0.5 * diameter).astype(float)
    inner = signal.fftconvolve(psf, disc, mode="same")[n, n:] * STEP ** 2
    r = np.arange(int(HALF / STEP) + 1) * STEP
    out = norm * (1 + r ** 2 / alpha ** 2) ** -slope * np.pi * (0.5 * diameter) ** 2      # far out the fibre is a point
    good = int(3.0 * max(width, diameter) / STEP)
    out[:good] = inner[:good]
    return out


def at(table, distance):
    """the profile at distances in arcsec"""
    return np.interp(distance, np.arange(len(table)) * STEP, table, right=0.0)


def _linear(p, v, w):
    """amplitude, level and robust cost of v = amplitude p + level (two rounds, outliers beyond 4 sigma cut)"""
    use = np.ones(len(v), bool)
    for _ in range(2):
        if use.sum() < 5:
            return 0.0, 0.0, np.inf
        design = np.column_stack([p[use], np.ones(use.sum())]) * w[use, None]
        a, b = np.linalg.lstsq(design, v[use] * w[use], rcond=None)[0]
        z = (v - a * p - b) * w
        use = np.abs(z) < max(4.0, 4 * 1.4826 * np.median(np.abs(z)))
    return a, b, float(np.minimum(np.abs(z), 20.0).sum())


class Stars:
    """`x`, `y` pixels, `height` (light in a fibre centred on the star, mean of the exposures), `error`, `model` (light of all in every fibre),
    `each` {star: its light in every fibre}, `miss` (part of the light that the fit leaves, median of the bright stars), `doubt` (that light in every fibre),
    `free` (False: not taken off, since the model does not describe it; all its light is then in `doubt`), `width` per exposure,
    `slope`"""

    def __init__(self, F, places, sigma, background):
        self.x, self.y = (np.array([p[k] for p in places], float) for k in (0, 1))
        n = len(self.x)
        self.height, self.error = np.zeros(n), np.full(n, np.inf)
        self.model, self.each, self.miss, self.doubt = np.zeros(len(F.v)), {}, 0.0, np.zeros(len(F.v))
        self.halo = (0.0, 2.0)
        self.free, self.misses, self.start = np.ones(n, bool), np.zeros(n), (self.x.copy(), self.y.copy())
        self.width, self.slope = {int(e): F.seeing for e in np.unique(F.e)}, 3.0
        if n:
            self._fit(F, sigma, background)

    def _distance(self, F, k, dx=0.0, dy=0.0):
        return np.hypot(F.x - self.x[k] - dx, F.y - self.y[k] - dy) * F.pixscale

    def _round(self, F, k):
        """whether every exposure has fibres in two quarters round the star or more, out to one beam and a half: in the
        corner of the field a width cannot be measured"""
        angle, r = np.arctan2(F.y - self.y[k], F.x - self.x[k]), self._distance(F, k) / (F.fwhm * F.pixscale)
        near = F.use & (r > 0.3) & (r < 1.5)
        sector = np.floor(angle / (np.pi / 2)).astype(int) % 4
        return all(len(np.unique(sector[near & (F.e == e)])) >= 2 for e in self.width)

    def _miss(self, F):
        """`misses`: the part of the light of every bright star that the model leaves (median); which stars are bright"""
        left, bright = np.abs(F.v - self.model - self.level), self.height > 30 * self.error
        self.misses[:] = 0.0
        for k in np.flatnonzero(bright):
            lit = F.use & (self.each[k] > 0.1)
            self.misses[k] = np.median(left[lit]) / np.median(self.height[k] * self.each[k][lit]) if lit.any() else 1.0
        return bright

    def _halo(self, F, sigma):
        """the faint halo far from a star, which falls much slower than the wings of its image: one size and one power for
        the field, from the fibres 5 arcsec and more from the stars bright enough to show it"""
        best = (np.inf, 0.0, 2.0)
        bright = np.flatnonzero((self.height > 1e3 * np.median(sigma) / FALL) & (self.misses <= POOR))
        if len(bright) < 3:         # one or two stars cannot tell a halo from the light of a galaxy beside them
            return
        near = np.min([self._distance(F, k) for k in range(len(self.x))], 0)
        rest, m = F.v - self.model, F.use & (near >= HALO_FROM)
        if m.sum() < 30:
            return
        for power in (1.0, 1.5, 2.0, 2.5, 3.0):
            p = np.sum([self.height[k] * (np.maximum(self._distance(F, k), HALO_FROM) / HALO_FROM) ** -power
                        for k in bright], 0)[m]
            # near the stars against far from them: a level of the whole field is no halo
            high, low = rest[m][p > np.percentile(p, 67)], rest[m][p < np.percentile(p, 33)]
            across = np.median(p[p > np.percentile(p, 67)]) - np.median(p[p < np.percentile(p, 33)])
            error = 1.25 * 1.4826 * np.sqrt(sum(np.median(np.abs(q - np.median(q))) ** 2 / len(q) for q in (high, low)))
            size = float(np.median(high) - np.median(low))
            size = min(size / across, HALO_MOST) if size > 2 * error else 0.0
            left = rest[m] - size * p
            best = min(best, (float(np.median(np.abs(left - np.median(left)))), size, power))
        self.halo = (float(best[1]), best[2])

    def core(self, F, k):
        """light of star k in every fibre without the faint halo: what a patch is drawn round"""
        return self.height[k] * self._light(F, k, halo=False)

    def _light(self, F, k, halo=True):
        r, out = self._distance(F, k), np.zeros(len(F.v))
        for e, table in self.tables.items():
            m = F.e == e
            out[m] = at(table, r[m]) / self.top
        size, power = self.halo
        if not (halo and size):
            return out
        return out + size * (np.maximum(r, HALO_FROM) / HALO_FROM) ** -power

    def _set_tables(self, F):
        self.tables = {e: profile(self.width[e], self.slope, F.diameter) for e in self.width}
        self.top = float(np.mean([table[0] for table in self.tables.values()]))

    def _fit(self, F, sigma, background):
        beam = F.fwhm * F.pixscale
        self._set_tables(F)
        self._heights(F, sigma, background)
        for turn in range(4):           # places first: a width measured from a wrong centre is too wide
            order = np.argsort(-self.height / self.error)
            clear = [k for k in order if self.height[k] > 30 * self.error[k] and not any(
                j != k and self.height[j] > 0.1 * self.height[k] and
                np.hypot(self.x[j] - self.x[k], self.y[j] - self.y[k]) * F.pixscale < 2 * beam for j in order)]
            clear = [k for k in clear if self._round(F, k)][:SHAPE_STARS]
            if clear and turn:
                self._shape(F, clear, sigma)
            for k in order[self.height[order] > 30 * self.error[order]]:
                self._centre(F, k, sigma)
            self._heights(F, sigma, background)
        self._miss(F)
        self._halo(F, sigma)
        self._heights(F, sigma, background)
        bright = self._miss(F)
        self.free = self.misses <= POOR         # the others are not what a star looks like: not taken off, but their light,
        light = {k: self.height[k] * self.each[k] for k in np.flatnonzero(self.height)}         # rings and halo are theirs
        self.model = np.sum([v for k, v in light.items() if self.free[k]] + [np.zeros(len(F.v))], 0)
        self.miss = float(1.4826 * np.median(self.misses[bright])) if bright.any() else 0.0
        self.doubt = np.sum([v * (1.4826 * self.misses[k] if self.free[k] else 1.0) for k, v in light.items()]
                            + [np.zeros(len(F.v))], 0)

    def _shape(self, F, clear, sigma):
        """width of every exposure and one slope, from the clear stars"""
        tables = {(w, b): profile(w, b, F.diameter) for w in WIDTHS for b in SLOPES}
        stars = []
        for k in clear:
            others = self.model - self.height[k] * self.each[k]
            r = self._distance(F, k)
            m = F.use & (r < 12.0) & (others < 0.2 * np.maximum(self.model, sigma))
            if m.sum() >= 8:
                v = (F.v - others)[m]
                stars.append((r[m], v, 1.0 / np.sqrt(sigma[m] ** 2 + (0.03 * np.maximum(v, 0)) ** 2), F.e[m]))
        if not stars:
            return
        def lines(star, table_of):
            """(light, level, cost) of a star in all exposures together"""
            r, v, w, e = star
            p = np.zeros(len(r))
            for k in self.width:
                p[e == k] = at(table_of(k), r[e == k])
            return _linear(p, v, w)

        # nothing is narrower than a star: what fits a wider profile than the narrowest of them is none
        own = [min(WIDTHS, key=lambda w_: lines(q, lambda e: tables[w_, 3.0])[2]) for q in stars]
        stars = [q for q, w_ in zip(stars, own) if w_ <= WIDER * min(own)]
        # a star has the same light in every exposure, and the few fibres that one exposure has on it cannot tell a faint
        # wide star from a bright narrow one: one width for all first, then each exposure with the light that all give
        best = (np.inf, None, None)
        for b in SLOPES:
            joint = min(WIDTHS, key=lambda w_: sum(lines(q, lambda e: tables[w_, b])[2] for q in stars))
            width = {e: joint for e in self.width}
            for _ in range(3):
                light = [lines(q, lambda e: tables[width[e], b]) for q in stars]
                for e in self.width:
                    cost = {w_: 0.0 for w_ in WIDTHS}
                    for (r, v, w, each), (height, level, _c) in zip(stars, light):
                        m = each == e
                        for w_ in WIDTHS:
                            z = (v[m] - height * at(tables[w_, b], r[m]) - level) * w[m]
                            cost[w_] += float(np.minimum(np.abs(z), 20.0).sum())
                    low = min(cost, key=cost.get)
                    width[e] = low if cost[low] < cost[width[e]] else width[e]
            total = sum(lines(q, lambda e: tables[width[e], b])[2] for q in stars)
            if total < best[0]:
                best = (total, width, b)
        _total, width, b = best
        misses = []
        for q in stars:
            height, level, _c = lines(q, lambda e: tables[width[e], b])
            p = height * np.array([at(tables[width[e], b], r) for r, e in zip(q[0], q[3])])
            lit = p > 0.1 * p.max()
            misses.append(np.median(np.abs(q[1] - p - level)[lit]) / np.median(p[lit]) if height > 0 else np.inf)
        if min(misses) > POOR:          # none of them is a star
            return
        self.width, self.slope = {e: float(w_) for e, w_ in width.items()}, b
        self._set_tables(F)

    def _centre(self, F, k, sigma):
        """the place of a bright star, to an eighth of a pixel, at most half a beam from the catalogued one. In good
        seeing one fibre of each exposure has nearly all the light and a small step moves it across the edge of a fibre,
        so every place on a grid is tried before the best is refined"""
        rest = F.v - self.model + self.height[k] * self.each.get(k, 0.0)
        reach, (x0, y0) = F.fwhm / 2, (self.start[0][k], self.start[1][k])
        near = np.flatnonzero(F.use & (np.hypot(F.x - x0, F.y - y0) < 2 * F.fwhm))
        if len(near) < 5:
            return
        v, e = rest[near], F.e[near]
        w = 1.0 / np.sqrt(sigma[near] ** 2 + (0.03 * np.maximum(v, 0)) ** 2)

        def cost(x, y):
            r, p = np.hypot(F.x[near] - x, F.y[near] - y) * F.pixscale, np.zeros(len(near))
            for each, table in self.tables.items():
                p[e == each] = at(table, r[e == each])
            return _linear(p, v, w)[2]
        best = (cost(self.x[k], self.y[k]), self.x[k], self.y[k])
        for step, half in ((0.5, reach), (0.25, 0.5), (0.125, 0.25)):
            _cost, cx, cy = best if step < 0.5 else (0.0, x0, y0)
            steps = np.arange(-np.floor(half / step), np.floor(half / step) + 1) * step
            for dy in steps:
                for dx in steps:
                    if np.hypot(cx + dx - x0, cy + dy - y0) <= reach:
                        best = min(best, (cost(cx + dx, cy + dy), cx + dx, cy + dy))
        self.x[k], self.y[k] = best[1:]

    def _heights(self, F, sigma, background, turns=4):
        """the heights of all stars together over the light `background(v)` that is left; a star is kept when its height
        is above zero"""
        n = len(self.x)
        self.each = {k: self._light(F, k) for k in range(n)}
        keep, self.level = np.ones(n, bool), background(F.v)
        for _ in range(turns):
            index = np.flatnonzero(keep)
            if not len(index):
                self.height[:], self.error[:], self.model = 0.0, np.inf, np.zeros(len(F.v))
                break
            design = np.column_stack([self.each[k] for k in index])
            near = F.use & (design.max(1) > 0.02)
            w = 1.0 / np.sqrt(sigma ** 2 + (0.03 * self.model) ** 2)
            A, b = (design * w[:, None])[near], ((F.v - self.level) * w)[near]
            cov = np.linalg.pinv(A.T @ A)
            height = cov @ (A.T @ b)
            self.height[:], self.error[:] = 0.0, np.inf
            self.height[index], self.error[index] = height, np.sqrt(np.maximum(np.diag(cov), 1e-30))
            keep = self.height > 0
            self.height[~keep] = 0.0
            self.model = np.sum([self.height[k] * self.each[k] for k in np.flatnonzero(keep)] + [np.zeros(len(F.v))], 0)
            self.level = background(F.v - self.model)


def smooth_level(F, reach):
    """function: the median of a fibre quantity within `reach` pixels of every fibre"""
    use = np.flatnonzero(F.use)
    near = [use[q] for q in cKDTree(np.column_stack([F.x, F.y])[use]).query_ball_point(np.column_stack([F.x, F.y]), reach)]

    def level(v):
        return np.array([np.median(v[q]) if len(q) else 0.0 for q in near])
    return level
