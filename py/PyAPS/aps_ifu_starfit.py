"""The light of catalogued stars in the fibres of the single exposures (seg2d_region = contrast).

A bright star has faint light many beams away from its peak. Without a model that light is taken for rings and arcs of
small sources, for a halo that looks like a galaxy, or for extended light over a whole star field. A catalogued moving
star IS a point source, so its light is known once the point spread is: here the point spread of the field is measured on
its own bright stars, every star is fitted with it, and the detection runs on what is left. The stars keep the places
that the catalogue gives them relative to each other, which is what tells the members of a blend apart; each exposure
has a shift, a transmission and a width of its own (`_together`), measured on all stars at once. Detection only: no spectrum and no flux is changed.

Nothing is fitted where no star is known (no catalogue, no star on the field).
"""
import copy
import functools

import numpy as np
from scipy import ndimage, optimize, signal
from scipy.spatial import cKDTree

WIDTHS = 0.4 * 1.15 ** np.arange(18)            # arcsec, FWHM of the seeing: 0.4 to 4.3
SLOPES = (1.6, 2.0, 2.5, 3.0, 4.0, 5.0)         # Moffat beta
STEP, HALF = 0.1, 40.0                          # arcsec, of the profile
POOR = 0.3                                      # of its light: a star the model misses by more does not tell the shape of stars
WIDER = 1.5                                     # times the narrowest star of the field, fitted alike: no star
NODES = 2.5 * np.r_[1.0, 2.0, 2.8, 4.0, 5.6, 8.0, 11.2, 16.0]      # arcsec: radii of the wing, which starts at the second
HALO_MOST = 0.001                               # of the height, at the second: fields of many stars give 0.0002 to 0.0008
HALO_SCATTER = 0.0003                           # and differ by this: what no fit in the light of one bright star can tell
UNDER = (2.0, 4.0, 8.0)                         # times the width of a star: light that a star may have under it
SHAPE_STARS = 6                                 # the shape comes from this many stars at most
FRAME_STARS = 12                                # shifts and transmissions of the exposures: this many at most
START = dict(shift=0.5, gain=0.5, width=0.3)    # arcsec, ln, ln: first guess of the scatter between exposures, and the most; then measured
# The places of the fibres in the headers are not quite those on the sky: a star x, y from the middle of the field shows at
# x + G[0] x + G[1] y, y + G[2] x + G[3] y. Measured with a free fit in ten fields of many stars from 2024 to 2026: the same
# in all, with the scatter TURN. At the edge of the field it is half an arcsec
GEOMETRY, TURN = np.array([-0.0085, 0.0035, -0.0120, -0.0025]), 0.003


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
    good = min(int(3.0 * max(width, diameter) / STEP), len(r))
    out[:good] = inner[:good]
    return out


@functools.lru_cache(maxsize=32)
def _grid(slope, diameter):
    """ln of the profiles of all WIDTHS"""
    return np.log([profile(w, slope, diameter) for w in WIDTHS])


def between(width, slope, diameter):
    """the profile of any width and slope within WIDTHS and SLOPES, interpolated in ln"""
    q = np.clip(np.log(width / WIDTHS[0]) / np.log(WIDTHS[1] / WIDTHS[0]), 0, len(WIDTHS) - 1.001)
    j = int(np.clip(np.searchsorted(SLOPES, slope) - 1, 0, len(SLOPES) - 2))
    t = (slope - SLOPES[j]) / (SLOPES[j + 1] - SLOPES[j])
    k = int(q)
    low, high = _grid(SLOPES[j], diameter), _grid(SLOPES[j + 1], diameter)
    return np.exp((1 - t) * ((k + 1 - q) * low[k] + (q - k) * low[k + 1])
                  + t * ((k + 1 - q) * high[k] + (q - k) * high[k + 1]))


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
    `halo` (how much light the halos of the stars may have beyond the model: smooth, so it matters for extended light alone),
    `free` (False: the model misses more than POOR of it, and that part of its light is in `doubt`), `width`, `gain`
    (transmission), `star` (False: far wider than the stars of this field, or one of the last `core` places, which may be the middle of a
    galaxy, and not what a star looks like; it is not in the fit and its light stays) and `move` (dx, dy pixels) per exposure, `slope`, `law` (relative error of the model, error of the places in arcsec)"""

    def __init__(self, F, places, sigma, background, zero=0.0, core=0, limit=5.0):
        self.x, self.y = (np.array([p[k] for p in places], float) for k in (0, 1))
        n = len(self.x)
        self.turn = np.zeros(4)
        self._linear_term(F, GEOMETRY)
        self.height, self.error, self.least = np.zeros(n), np.full(n, np.inf), np.full(n, np.inf)     # least: noise alone
        self.model, self.each, self.miss, self.doubt = np.zeros(len(F.v)), {}, 0.0, np.zeros(len(F.v))
        self.wing, self.unsure = np.ones(len(NODES)), np.zeros(len(NODES))
        self.free, self.misses = np.ones(n, bool), np.zeros(n)
        self.width, self.slope = {int(e): F.seeing for e in np.unique(F.e)}, 3.0
        self.move, self.gain = {e: (0.0, 0.0) for e in self.width}, {e: 1.0 for e in self.width}
        self.law = (0.03, 0.0)
        self.halo = np.zeros(len(F.v))
        self.under, self.hidden, self.rough = [], np.zeros(len(F.v)), np.zeros(len(F.v))
        self.sure, self.star = np.arange(n) < n - core, np.ones(n, bool)
        if n:
            self._fit(F, sigma, background, zero, limit)

    def _linear_term(self, F, term):
        """turns, stretches and shears the places of the stars about the middle of the field"""
        a, b, c, d = term
        x, y = self.x - 0.5 * (F.shape[1] - 1), self.y - 0.5 * (F.shape[0] - 1)
        self.x, self.y = self.x + a * x + b * y, self.y + c * x + d * y
        self.turn = self.turn + np.asarray(term)

    def _distance(self, F, k, dx=0.0, dy=0.0):
        mx, my = (np.array([self.move[int(e)][i] for e in self.each_e])[self.which] for i in (0, 1))
        return np.hypot(F.x - self.x[k] - mx - dx, F.y - self.y[k] - my - dy) * F.pixscale

    def _round(self, F, k):
        """whether every exposure has fibres in two quarters round the star or more, out to one beam and a half: in the
        corner of the field a width cannot be measured"""
        angle, r = np.arctan2(F.y - self.y[k], F.x - self.x[k]), self._distance(F, k) / (F.fwhm * F.pixscale)
        near = F.use & (r > 0.3) & (r < 1.5)
        sector = np.floor(angle / (np.pi / 2)).astype(int) % 4
        return all(len(np.unique(sector[near & (F.e == e)])) >= 2 for e in self.width)

    def _miss(self, F, also=()):
        """`misses`: the part of the light at every bright star that the model leaves (median); which stars are bright (`also`: these as well). In
        a blend the light is that of all its stars"""
        left, bright = np.abs(F.v - self.model - self.hidden - self.level), self.height > 30 * self.error
        total = np.sum([self.height[k] * self.each[k] for k in np.flatnonzero(self.height)] + [self.hidden], 0)
        self.misses[:] = 0.0
        for k in np.union1d(np.flatnonzero(bright), [k for k in also if self.height[k] > 0]).astype(int):
            lit = F.use & (self.each[k] > 0.1)
            self.misses[k] = np.median(left[lit]) / np.median(total[lit]) if lit.any() else 1.0
        return bright

    def _wing(self, F, sigma, zero):
        """`wing`: factor on the profile at the radii NODES, one for the field; `unsure`: its error. The faint light far from a star does not
        follow the profile that fits its middle: it can fall faster, and there is a halo that falls much slower. All
        stars together, over a smooth level. One or two stars cannot tell a halo from a galaxy beside them, but light only
        adds: with them the wing can only be lower than the profile, never above what is seen over the sky `zero`"""
        bright = np.flatnonzero((self.height > 30 * self.error) & (self.misses <= POOR))
        if not len(bright):
            return
        many = len(bright) >= 3
        distance = [self._distance(F, k) for k in range(len(self.x))]
        far = F.use & (np.min([r for k, r in enumerate(distance) if self.height[k] > 0], 0) >= NODES[1])
        if far.sum() < 30:
            return
        mean = np.mean(list(self.tables.values()), 0) / self.top
        knots, r, n = np.log(NODES), NODES[1:], len(NODES) - 1
        each = {k: np.column_stack([self.height[k] * at(mean, distance[k][far]) * np.interp(
            np.log(np.maximum(distance[k][far], 0.1)), knots, hat) for hat in np.eye(n + 1)[1:]]) for k in bright}
        v, w0 = (F.v - self.hidden)[far] - zero, 1.0 / sigma[far]
        x, y = (2 * q[far] / size - 1 for q, size in zip((F.x, F.y), F.shape[::-1]))
        plane = np.column_stack([x ** i * y ** j for i in range(3) for j in range(3 - i)]) if many else np.zeros((len(v), 0))

        def solve(stars):
            A, w = np.column_stack([np.sum([each[k] for k in stars], 0), plane]), w0
            prior = np.eye(n, A.shape[1])
            low = np.r_[np.zeros(n), np.full(plane.shape[1], -np.inf)]
            for _ in range(5):
                c = optimize.lsq_linear(np.vstack([A * w[:, None], prior]), np.r_[v * w, np.ones(n)], (low, np.inf)).x
                left = np.abs(v - A @ c) * w0
                w = w0 / np.sqrt(np.maximum(1.0, left / (2 * max(np.median(left), 0.1))))
            return c[:n]
        ratio, trust, error = solve(bright), np.ones(n), np.zeros(n)
        seen = ratio
        if many:                        # a factor that hangs on one star, or on what lies beside it, is none of the field
            top = bright[np.argsort(-self.height[bright])][:FRAME_STARS]
            without = np.array([solve([k for k in bright if k != q]) for q in top])
            error = np.sqrt((len(top) - 1) / len(top) * np.sum((without - without.mean(0)) ** 2, 0))
            trust = np.maximum(0.0, 1 - (error / np.maximum(np.abs(ratio - 1), 1e-6)) ** 2)
        ratio = 1 + trust * (ratio - 1)
        most = HALO_MOST * r[0] / r / at(mean, r) if many else np.zeros(n)
        self.wing = np.r_[1.0, np.minimum(ratio, np.maximum(1.0, most))]
        # what the data ask for and do not get is not known; with one or two stars it may be a galaxy, and is not counted
        self.unsure = np.r_[0.0, np.hypot(self.wing[1:] - seen, error)] if many else np.zeros(n + 1)

    def core(self, F, k):
        """light of star k in every fibre without a halo above its profile: what a patch is drawn round"""
        return self.height[k] * self._light(F, k, halo=False)

    def _light(self, F, k, halo=True, dx=0.0, dy=0.0, factor=None):
        r, out = self._distance(F, k, dx, dy), np.zeros(len(F.v))
        for e, table in self.tables.items():
            m = F.e == e
            out[m] = at(table, r[m]) * self.gain[e] / self.top
        if factor is None:
            factor = self.wing if halo else np.minimum(self.wing, 1.0)
        return out * np.interp(np.log(np.maximum(r, 0.1)), np.log(NODES), factor)

    def _set_tables(self, F):
        self.tables = {e: between(self.width[e], self.slope, F.diameter) for e in self.width}
        self.top = float(np.mean([table[0] for table in self.tables.values()]))

    def _fit(self, F, sigma, background, zero, limit):
        beam = F.fwhm * F.pixscale
        self.each_e, self.which = np.unique(F.e, return_inverse=True)
        self._set_tables(F)
        self._heights(F, sigma, background)
        wide = []
        for turn in range(4):           # places first: a width measured from a wrong centre is too wide
            order = np.argsort(-self.height / self.error)
            bright = [k for k in order if self.height[k] > 30 * self.error[k] and self.sure[k]]
            if len(bright) < 3:         # as long as the fit is poor it is the fit that makes the errors large, not the field
                order = np.argsort(-self.height / self.least)
                bright = [k for k in order if self.height[k] > 30 * self.least[k] and self.sure[k]]
            if not bright:
                break
            clear = [k for k in bright if not any(
                j != k and self.height[j] > 0.1 * self.height[k] and
                np.hypot(self.x[j] - self.x[k], self.y[j] - self.y[k]) * F.pixscale < 2 * beam for j in order)]
            wide = self._wide(F, clear, sigma)
            bright, clear = ([k for k in q if k not in wide] for q in (bright, clear))
            clear = [k for k in clear if self._round(F, k)][:SHAPE_STARS]
            if turn == 0:
                self._shift(F, bright[:FRAME_STARS], sigma)
            elif turn == 1:
                if clear:
                    self._better(F, bright, [lambda: self._shape(F, clear, sigma)], sigma, background)
            elif turn == 2:
                self._better(F, bright, self._ways(F, bright[:FRAME_STARS], wide, sigma), sigma, background)
            else:                       # what this fit does not describe is no star and does not tell their shape
                self._miss(F)
                poor = [k for k in bright if self.misses[k] > POOR]
                if not poor or len(poor) == len(bright):
                    break
                good = [k for k in bright if k not in poor][:FRAME_STARS]
                self._better(F, bright, self._ways(F, good, poor + wide, sigma, shift=True), sigma, background)
            self._heights(F, sigma, background)
        self._miss(F)                   # a galaxy under a star is no fault of the star: wider light at the same place
        width = np.mean(list(self.width.values()))

        def under(stars):
            found = [at(profile(round(q * width, 2), 3.0, F.diameter), self._distance(F, k)) for k in stars for q in UNDER]
            return [q / q.max() for q in found if q.max() > 0]
        doubtful = np.flatnonzero(~self.sure & (self.height > 0))
        poor = np.union1d(np.flatnonzero(self.misses > POOR), doubtful)
        dim = np.flatnonzero((self.height > 0) & (self.height <= limit * self.error))
        dim = self._wide(F, dim, sigma, usual=width, rough=False)
        if len(dim):                    # hardly told from what lies round it, and wide: no star when wider light alone will do
            self.under = under(np.union1d(poor, dim))
            self._heights(F, sigma, background)
            self.star[[k for k in dim if not self.height[k] > 0]] = False
            self._heights(F, sigma, background)
        self.under = under(poor)
        if self.under or len(dim):
            self._heights(F, sigma, background)
            self._miss(F)
        lost = [k for k in wide if self.misses[k] > POOR]
        if lost:                        # far wider than a star, and no star with something under it either
            self.star[lost] = False
            self._heights(F, sigma, background)
        if (~self.sure).any():          # what is the middle of a galaxy has a galaxy round it
            self._miss(F)
            for k in np.flatnonzero(~self.sure):
                near = F.use & (self._distance(F, k) < 2 * beam)
                self.star[k] = self.height[k] > 0 and self.misses[k] <= POOR and \
                    self.hidden[near].sum() < POOR * self.model[near].sum()
            self.under = under(np.flatnonzero(self.star & (self.misses > POOR)))
            self._heights(F, sigma, background)
        for _ in range(2):              # the wings of all change the heights a little
            self._miss(F)
            self._wing(F, sigma, zero)
            self._heights(F, sigma, background)
        bright = self._miss(F)
        self.free = self.misses <= POOR         # the others have something under or beside them, or are not what a star
        light = {k: self.height[k] * self.each[k] for k in np.flatnonzero(self.height)}     # looks like: taken off all
        self.model = np.sum(list(light.values()) + [np.zeros(len(F.v))], 0)                # the same, as uncertain as seen
        self.miss = float(1.4826 * np.median(self.misses[bright])) if bright.any() else 0.0
        self.law = self._law(F, sigma)
        self.doubt = np.sqrt((self.law[0] * self.model) ** 2 + (self.law[1] * self._steep(F, self.height > 0)) ** 2 + np.sum(
            [(self.misses[k] * v) ** 2 for k, v in light.items() if not self.free[k]] + [np.zeros(len(F.v))], 0)
            + np.sum([self.height[k] * self._light(F, k, factor=self.unsure) for k in light] + [np.zeros(len(F.v))], 0) ** 2)
        self.halo = np.zeros(len(F.v))
        for k in light:
            r = np.maximum(self._distance(F, k), NODES[1])
            self.halo += HALO_SCATTER * self.height[k] * np.where(r > NODES[1], NODES[1] / r, 0.0)

    def _wide(self, F, clear, sigma, usual=None, rough=True):
        """those of `clear` that fit a much wider profile than most of them do: no stars, whatever the catalogue
        says. They would move and widen what is measured on all together. The width is that at the best place within half a beam"""
        sigma = np.maximum(sigma, self.rough) if rough else sigma
        widths = [*WIDTHS, 5.5, 7.0, 10.0]
        tables = [profile(w, 3.0, F.diameter) for w in widths]
        steps = [(dx, dy) for dx in (-0.5, -0.25, 0.0, 0.25, 0.5) for dy in (-0.5, -0.25, 0.0, 0.25, 0.5) if np.hypot(dx, dy) <= 0.5]
        own = {}
        for k in clear:
            r = self._distance(F, k)
            m = F.use & (r < 12.0)
            if m.sum() >= 8:
                v = (F.v - self.model + self.height[k] * self.each[k])[m]
                w = 1.0 / np.sqrt(sigma[m] ** 2 + (0.03 * np.maximum(v, 0)) ** 2)
                away = [self._distance(F, k, dx * F.fwhm, dy * F.fwhm)[m] for dx, dy in steps]
                own[k] = widths[int(np.argmin([min(_linear(at(table, q), v, w)[2] for q in away) for table in tables]))]
        if usual is None:
            usual = sorted(own.values())[(len(own) - 1) // 2] if own else 0.0
        return [k for k, width in own.items() if width > 2 * WIDER * usual]

    def _ways(self, F, top, poor, sigma, shift=False):
        """`_together` as it is, with the seeing of the header as the start instead of what was found so far, and both with
        wider light allowed under every star"""
        def way(under, anew):
            if anew:
                self.width, self.slope = {e: float(np.clip(F.seeing, WIDTHS[0], WIDTHS[-1])) for e in self.width}, 2.5
                self._set_tables(F)
            if shift:
                self._shift(F, top, sigma)
            self._together(F, top, poor, sigma, under)
        return [functools.partial(way, under, anew) for under in (False, True) for anew in (False, True)]

    def _better(self, F, bright, ways, sigma, background):
        """the first of `ways` that describes the stars `bright` well, else the best of them, or things as they were: a few
        stars beside or on a galaxy can lead a fit astray. One or two stars may both lie on a galaxy, so there every way is
        tried. A state that leaves more of the light of all stars than before is no better, however well it does for a few"""
        lit = F.use & (np.min([self._distance(F, k) for k in range(len(self.x))], 0) < 0.5 * F.fwhm * F.pixscale)
        def state():
            return {k: copy.deepcopy(v) for k, v in self.__dict__.items() if k != "tables"}, self.tables

        def score():
            self._miss(F, bright)
            return float(np.mean([min(self.misses[k], 1.0) if self.height[k] > 0 else 1.0 for k in bright]))

        def left():
            return float(np.abs(F.v - self.model - self.hidden - self.level)[lit].sum())
        before, most = state(), left()
        best = score(), before
        for way in ways:
            way()
            self._heights(F, sigma, background)
            value = score() if left() <= most else np.inf
            if value < best[0]:
                best = value, state()
            if len(bright) > 2 and value <= POOR / 3:
                break
            self.__dict__.update(copy.deepcopy(before[0]), tables=before[1])
        self.__dict__.update(best[1][0], tables=best[1][1])

    def _steep(self, F, which):
        """gradient (per arcsec) of the light of the stars `which` in every fibre"""
        d, light = 0.1 / F.pixscale, []
        for dx, dy in ((d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d)):
            light.append(np.sum([self.height[k] * self._light(F, k, halo=False, dx=dx, dy=dy)
                                 for k in np.flatnonzero((self.height > 0) & which)] + [np.zeros(len(F.v))], 0))
        return np.hypot(light[0] - light[1], light[2] - light[3]) / 0.2

    def _law(self, F, sigma):
        """(c, h): what is left of the stars is as large as sqrt((c light)^2 + (h gradient)^2): the profile and the
        transmission are not exact, and neither is the place of a fibre. Maximum likelihood with exponential tails"""
        steep, left = self._steep(F, self.height > 0), np.abs(F.v - self.model - self.hidden - self.level)
        other = np.sum([self.height[k] * self.each[k] for k in np.flatnonzero((self.height > 0) & ~self.free)]
                       + [np.zeros(len(F.v))], 0)
        lit = F.use & (self.model > 10 * sigma) & (other < 0.1 * self.model)
        if lit.sum() < 20:
            return max(self.miss, 0.03), 0.0

        def cost(p):
            s = np.sqrt(sigma[lit] ** 2 + (p[0] * self.model[lit]) ** 2 + (p[1] * steep[lit]) ** 2)
            return np.sum(np.log(s) + 1.0277 * left[lit] / s)
        best = min((optimize.minimize(cost, p, method="Nelder-Mead") for p in ((0.03, 0.03), (0.1, 0.0), (0.02, 0.15))),
                   key=lambda r: r.fun).x
        return abs(float(best[0])), abs(float(best[1]))

    def _shift(self, F, bright, sigma):
        """one shift of all stars, at most half a beam: the catalogue and the cube may disagree by it"""
        sigma = np.maximum(sigma, self.rough)
        near = F.use & (np.min([self._distance(F, k) for k in bright], 0) < 2 * F.fwhm * F.pixscale)
        v, reach = (F.v - self.level)[near], F.fwhm / 2
        w = 1.0 / np.sqrt(sigma[near] ** 2 + (0.03 * np.maximum(v, 0)) ** 2)
        lights = [k for k in np.flatnonzero(self.height) if self.height[k] > 0.01 * self.height[bright[0]] or k in bright]

        def cost(dx, dy):
            A = np.column_stack([self._light(F, k, halo=False, dx=dx, dy=dy)[near] for k in lights]) * w[:, None]
            c = np.linalg.lstsq(A, v * w, rcond=None)[0]
            return float(np.minimum(np.abs(v * w - A @ np.maximum(c, 0)), 20.0).sum())
        best = (cost(0.0, 0.0), 0.0, 0.0)
        for step, half in ((1.0, reach), (0.5, 0.5), (0.25, 0.25)):
            _c, cx, cy = best
            steps = np.arange(-np.floor(half / step), np.floor(half / step) + 1) * step
            for dy in steps:
                for dx in steps:
                    if np.hypot(cx + dx, cy + dy) <= reach:
                        best = min(best, (cost(cx + dx, cy + dy), cx + dx, cy + dy))
        self.x, self.y = self.x + best[1], self.y + best[2]

    def _together(self, F, top, poor, sigma, under=False):
        """shift, transmission and width of every exposure, one slope, and one linear term of the places (turn, scale, shear
        about the middle of the field), from the stars all at once, with their heights free. An exposure in which few fibres see a star keeps to the others: the differences between the exposures are
        held to their own scatter, which is measured. `under`: wider light under every star of `top` is fitted too"""
        sigma = np.maximum(sigma, self.rough)
        beam, ok = F.fwhm * F.pixscale, F.use.copy()
        for k in poor:
            ok &= self._distance(F, k) > beam
        near = np.flatnonzero(ok & (np.min([self._distance(F, k) for k in top], 0) < 2 * beam))
        if len(near) < 4 * len(self.each_e) + 3:
            return
        lights = [k for k in np.flatnonzero(self.height) if min(np.hypot(
            self.x[k] - self.x[j], self.y[k] - self.y[j]) for j in top) * F.pixscale < 4 * beam]
        n, v, e = len(self.each_e), (F.v - self.level)[near], self.which[near]
        dx = (F.x[near, None] - self.x[lights]) * F.pixscale
        dy = (F.y[near, None] - self.y[lights]) * F.pixscale
        names = [int(q) for q in self.each_e]
        middle = [0.5 * (F.shape[1] - 1), 0.5 * (F.shape[0] - 1)]
        px, py = ((a[lights] - m) * F.pixscale for a, m in zip((self.x, self.y), middle))

        def light(p):
            a, b, c, d = p[-4:]
            r = np.hypot(dx - p[1 + e, None] - a * px - b * py, dy - p[1 + n + e, None] - c * px - d * py)
            out = np.empty_like(r)
            for i in range(n):
                m = e == i
                out[m] = at(between(np.exp(p[1 + 3 * n + i]), p[0], F.diameter), r[m]) * np.exp(p[1 + 2 * n + i])
            return out

        wide = np.mean(list(self.width.values()))
        more = np.column_stack([at(profile(round(q * wide, 2), 3.0, F.diameter), self._distance(F, k)[near]) for k in top
                                for q in UNDER]) if under else np.zeros((len(near), 0))

        def solve(p):
            A = np.hstack([light(p), more])
            c = np.linalg.lstsq(A * w[:, None], v * w, rcond=None)[0]
            return A, c
        low, high = np.log(WIDTHS[0]), np.log(WIDTHS[-1])
        p = np.r_[np.clip(self.slope, SLOPES[0], SLOPES[-1] - 0.01), np.zeros(3 * n),
                  np.clip(np.log([self.width[q] for q in names]), low, high), np.zeros(4)]
        first = scatter = np.repeat([START["shift"], START["shift"], START["gain"], START["width"]], n)
        model = np.sum([self.height[k] * self.each[k][near] for k in lights], 0)
        for _ in range(3):
            w = 1.0 / np.sqrt(sigma[near] ** 2 + (self.law[0] * np.maximum(model, 0)) ** 2 + (0.1 * np.sqrt(
                sigma[near] * np.maximum(model, 0))) ** 2)

            def rest(q):
                A, c = solve(q)
                parts = q[1:-4].reshape(4, n)
                centre = np.array([0.0, 0.0, 0.0, np.median(parts[3])])[:, None] if n > 1 else parts
                return np.r_[(v - A @ c) * w, (parts - centre).ravel() / scatter, (self.turn + q[-4:] - GEOMETRY) / TURN]
            found = optimize.least_squares(
                rest, p, loss="soft_l1", f_scale=2.0, max_nfev=20, x_scale=np.r_[0.5, np.maximum(scatter, 0.05), np.full(4, TURN)],
                bounds=(np.r_[SLOPES[0], np.full(2 * n, -0.5 * beam), np.full(n, -3.0), np.full(n, low - 1e-6), np.full(4, -10 * TURN)],
                        np.r_[SLOPES[-1], np.full(2 * n, 0.5 * beam), np.full(n, 3.0), np.full(n, high + 1e-6), np.full(4, 10 * TURN)]))
            p = found.x
            A, c = solve(p)
            model = A @ np.maximum(c, 0)
            parts = p[1:-4].reshape(4, n)
            spread = [np.sqrt(np.mean((q - np.median(q)) ** 2)) for q in parts]
            shift = max(np.hypot(spread[0], spread[1]) / np.sqrt(2), 0.02)
            scatter = np.minimum(np.repeat([shift, shift, max(spread[2], 0.02), max(spread[3], 0.02)], n), first)
        gain = np.exp(parts[2] - np.mean(parts[2]))
        self._linear_term(F, p[-4:])
        self.slope = float(p[0])
        self.width = {q: float(np.exp(z)) for q, z in zip(names, parts[3])}
        self.gain = dict(zip(names, gain.tolist()))
        middle = np.mean(parts[:2], 1)          # what all exposures share is the place of the stars
        self.x, self.y = self.x + middle[0] / F.pixscale, self.y + middle[1] / F.pixscale
        self.move = {q: (float(a - middle[0]) / F.pixscale, float(b - middle[1]) / F.pixscale)
                     for q, a, b in zip(names, parts[0], parts[1])}
        self._set_tables(F)

    def _shape(self, F, clear, sigma):
        """width of every exposure and one slope, from the clear stars"""
        sigma = np.maximum(sigma, self.rough)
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

    def _heights(self, F, sigma, background, turns=4):
        """the heights of all stars together over the light `background(v)` that is left; a star is kept when its height
        is above zero"""
        n, noise = len(self.x), sigma
        self.each = {k: self._light(F, k) for k in range(n)}
        columns = [self.each[k] for k in range(n)] + self.under
        keep, self.level = np.r_[self.star, np.ones(len(self.under), bool)], background(F.v)
        lit = self.model + self.hidden
        for _ in range(turns):
            sigma = np.maximum(noise, self.rough)
            self.height[:], self.error[:] = 0.0, np.inf
            self.model, self.hidden = np.zeros(len(F.v)), np.zeros(len(F.v))
            index = np.flatnonzero(keep)
            if not len(index):
                break
            design = np.column_stack([columns[k] for k in index])
            near = F.use & (design.max(1) > 0.02)
            w = 1.0 / np.sqrt(sigma ** 2 + (0.03 * lit) ** 2)
            A, b = (design * w[:, None])[near], ((F.v - self.level) * w)[near]
            cov = np.linalg.pinv(A.T @ A)
            height, error = np.zeros(len(columns)), np.full(len(columns), np.inf)
            height[index], error[index] = cov @ (A.T @ b), np.sqrt(np.maximum(np.diag(cov), 1e-30))
            keep = height > 0
            height[~keep] = 0.0
            self.height[:], self.error[:] = height[:n], error[:n]
            alone = (design / np.sqrt(noise ** 2 + (0.03 * lit) ** 2)[:, None])[near]
            least = np.full(len(columns), np.inf)
            least[index] = np.sqrt(np.maximum(np.diag(np.linalg.pinv(alone.T @ alone)), 1e-30))
            self.least[:] = least[:n]
            self.model = np.sum([height[k] * columns[k] for k in np.flatnonzero(keep[:n])] + [np.zeros(len(F.v))], 0)
            self.hidden = np.sum([height[k] * columns[k] for k in np.flatnonzero(keep) if k >= n] + [np.zeros(len(F.v))], 0)
            lit = self.model + self.hidden
            self.level = background(F.v - lit)
            # on a galaxy the light round a star is far from smooth: what is left there, and not the noise, limits the fit
            self.rough = 1.4826 * background(np.abs(F.v - lit - self.level))


def smooth_level(F, reach):
    """function: the median of a fibre quantity within `reach` pixels of every fibre"""
    use = np.flatnonzero(F.use)
    near = [use[q] for q in cKDTree(np.column_stack([F.x, F.y])[use]).query_ball_point(np.column_stack([F.x, F.y]), reach)]

    def level(v):
        return np.array([np.median(v[q]) if len(q) else 0.0 for q in near])
    return level
