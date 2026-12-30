"""The light of catalogued stars in the fibres of the single exposures (seg2d_region = contrast).

A bright star has faint light many beams away from its peak. Without a model that light is taken for rings and arcs of
small sources, for a halo that looks like a galaxy, or for extended light over a whole star field. A catalogued moving
star IS a point source, so its light is known once the point spread is: here the point spread of the field is measured on
its own bright stars (width of each exposure, slope of the wings), every star is fitted with it, and the detection runs
on what is left. Detection only: no spectrum and no flux is changed.

Nothing is fitted where no star is known (no catalogue, no star on the field).
"""
import numpy as np
from scipy import ndimage, signal
from scipy.spatial import cKDTree

WIDTHS = 0.4 * 1.15 ** np.arange(18)            # arcsec, FWHM of the seeing: 0.4 to 4.3
SLOPES = (1.6, 2.0, 2.5, 3.0, 4.0, 5.0)         # Moffat beta
STEP, HALF = 0.1, 40.0                          # arcsec, of the profile
SHAPE_STARS = 6                                 # the shape comes from this many stars at most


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
    """`x`, `y` pixels, `height` (light in a fibre centred on the star), `error`, `model` (light of all in every fibre),
    `each` {star: its light in every fibre}, `miss` (part of the model that the fit leaves, robust), `width` per exposure,
    `slope`"""

    def __init__(self, F, places, sigma, background):
        self.x, self.y = (np.array([p[k] for p in places], float) for k in (0, 1))
        n = len(self.x)
        self.height, self.error = np.zeros(n), np.full(n, np.inf)
        self.model, self.each, self.miss = np.zeros(len(F.v)), {}, 0.0
        self.width, self.slope = {int(e): F.seeing for e in np.unique(F.e)}, 3.0
        if n:
            self._fit(F, sigma, background)

    def _distance(self, F, k, dx=0.0, dy=0.0):
        return np.hypot(F.x - self.x[k] - dx, F.y - self.y[k] - dy) * F.pixscale

    def _round(self, F, k):
        """whether every exposure has fibres on all sides of the star, out to one beam and a half: at the edge of the
        field a width cannot be measured"""
        angle, r = np.arctan2(F.y - self.y[k], F.x - self.x[k]), self._distance(F, k) / (F.fwhm * F.pixscale)
        near = F.use & (r > 0.3) & (r < 1.5)
        sector = np.floor(angle / (np.pi / 2)).astype(int) % 4
        return all(len(np.unique(sector[near & (F.e == e)])) == 4 for e in self.width)

    def _light(self, F, k):
        r, out = self._distance(F, k), np.zeros(len(F.v))
        for e, table in self.tables.items():
            m = F.e == e
            out[m] = at(table, r[m]) / table[0]
        return out

    def _set_tables(self, F):
        self.tables = {e: profile(self.width[e], self.slope, F.diameter) for e in self.width}

    def _fit(self, F, sigma, background):
        beam = F.fwhm * F.pixscale
        self._set_tables(F)
        self._heights(F, sigma, background)
        for _ in range(2):
            order = np.argsort(-self.height / self.error)
            clear = [k for k in order if self.height[k] > 30 * self.error[k] and not any(
                j != k and self.height[j] > 0.1 * self.height[k] and
                np.hypot(self.x[j] - self.x[k], self.y[j] - self.y[k]) * F.pixscale < 2 * beam for j in order)]
            clear = [k for k in clear if self._round(F, k)][:SHAPE_STARS]
            if not clear:
                break
            self._shape(F, clear, sigma)
            for k in clear:
                self._centre(F, k, sigma)
            self._heights(F, sigma, background)
        lit = F.use & (self.model > 20 * sigma)
        if lit.sum() >= 5:
            left = np.abs(F.v - self.model - self.level)[lit] / self.model[lit]
            self.miss = float(1.4826 * np.median(left))

    def _shape(self, F, clear, sigma):
        """width of every exposure and one slope, from the clear stars"""
        tables = {(w, b): profile(w, b, F.diameter) for w in WIDTHS for b in SLOPES}
        cost = {}
        for e in self.width:
            for key in tables:
                cost[e, key] = 0.0
            for k in clear:
                rest = F.v - self.model + self.height[k] * self.each.get(k, 0.0)
                r = self._distance(F, k)
                m = (F.e == e) & F.use & (r < 12.0) & (self.model - self.height[k] * self.each.get(k, 0.0)
                                                        < 0.2 * np.maximum(self.model, sigma))
                if m.sum() < 8:
                    continue
                w = 1.0 / np.sqrt(sigma[m] ** 2 + (0.03 * np.maximum(rest[m], 0)) ** 2)
                for key, table in tables.items():
                    cost[e, key] += _linear(at(table, r[m]), rest[m], w)[2]
        total = {b: sum(min(cost[e, (w, b)] for w in WIDTHS) for e in self.width) for b in SLOPES}
        self.slope = min(total, key=total.get)
        for e in self.width:
            if min(cost[e, (w, self.slope)] for w in WIDTHS) > 0:
                self.width[e] = float(min(WIDTHS, key=lambda w: cost[e, (w, self.slope)]))
        self._set_tables(F)

    def _centre(self, F, k, sigma):
        """the place of a bright star, to a quarter pixel"""
        rest = F.v - self.model + self.height[k] * self.each.get(k, 0.0)
        for step in (1.0, 0.5, 0.25):
            best = (np.inf, 0.0, 0.0)
            for dy in (-step, 0.0, step):
                for dx in (-step, 0.0, step):
                    r = self._distance(F, k, dx, dy)
                    m = F.use & (r < 2 * F.fwhm * F.pixscale)
                    p = np.zeros(len(r))
                    for e, table in self.tables.items():
                        q = m & (F.e == e)
                        p[q] = at(table, r[q])
                    w = 1.0 / np.sqrt(sigma[m] ** 2 + (0.03 * np.maximum(rest[m], 0)) ** 2)
                    best = min(best, (_linear(p[m], rest[m], w)[2], dx, dy))
            self.x[k] += best[1]
            self.y[k] += best[2]

    def _heights(self, F, sigma, background, turns=4):
        """the heights of all stars together over the light `background(v)` that is left; a star is kept when its height
        is above zero"""
        n = len(self.x)
        self.each = {k: self._light(F, k) for k in range(n)}
        keep, self.level = np.ones(n, bool), background(F.v)
        for _ in range(turns):
            index = np.flatnonzero(keep)
            if not len(index):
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
