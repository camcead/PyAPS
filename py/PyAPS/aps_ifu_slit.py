"""Light that belongs to the slit of the spectrograph and not to the sky (seg2d_region = contrast).

Fibres that are neighbours on the slit are often a column of the array, so what they share looks like a stripe on the sky.
Two things are shared: a little of the light of a bright fibre falls on the fibres beside it (`spread`), and the sky
subtraction leaves the same remainder at the same slit place in every exposure (`pattern`). Both are measured where
fibres of two exposures overlap: these saw the same sky, so their difference is noise, slit light, and the
gradient of what is there, which is in the error of the pair. Detection only: no spectrum and no flux is changed.
"""
import itertools

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import t as student

FALSE = 0.05                        # chance that a pattern is taken where there is none
EDGES = (2, 3, 5, 9, 17)            # slit places: bins of the distance from the bright fibre
# part of the light of a fibre that a fibre at that distance gets. Measured in twelve fields of 2023 to 2026, low and high
# resolution, two to fourteen exposures: the same in all. The scatter is that between the fields
SPREAD, SCATTER = np.array([4.0e-4, 2.35e-4, 1.25e-4, 0.3e-4]), np.array([0.8e-4, 0.4e-4, 0.25e-4, 0.25e-4])
STEPS = (0.1, 0.3, 1.0)             # of the fibre noise: change of the pattern from one slit place to the next
SIZES = (1e-3, 0.3, 1.0, 3.0)       # of the fibre noise: size of the pattern; the first is none


class Pairs:
    """overlapping fibres i, j of different exposures, the variance of their difference and its weight `trust`"""

    def __init__(self, F, noise, steep):
        places, reach = np.column_stack([F.x, F.y]), F.diameter / F.pixscale
        i, j = cKDTree(places).query_pairs(reach, output_type="ndarray").T
        keep = (F.e[i] != F.e[j]) & F.use[i] & F.use[j] & (F.fid[i] != F.fid[j]) & np.isfinite(F.v[i] + F.v[j])
        self.i, self.j = i[keep], j[keep]
        distance = np.hypot(*(places[self.i] - places[self.j]).T)
        self.variance = 2 * noise ** 2 + (np.maximum(steep[self.i], steep[self.j]) * distance) ** 2

    def __len__(self):
        return len(self.i)

    def difference(self, v):
        return v[self.i] - v[self.j]


def shares(F, zero, e_at, fid_at):
    """for the slit places fid_at of the exposures e_at, per bin of EDGES: the light over the sky of the fibres of the same exposure at that slit distance"""
    exposures, e = np.unique(F.e, return_inverse=True)
    light = np.zeros((len(exposures), int(max(F.fid.max(), np.max(fid_at, initial=0))) + 1))
    light[e, F.fid] = np.where(np.isfinite(F.v), F.v - zero, 0.0)
    far = np.abs(np.arange(-EDGES[-1], EDGES[-1] + 1))
    out = []
    for low, high in zip(EDGES[:-1], EDGES[1:]):
        kernel = ((far >= low) & (far < high)).astype(float)
        full = np.array([np.convolve(q, kernel)[EDGES[-1]:-EDGES[-1]] for q in light])
        out.append(full[np.searchsorted(exposures, e_at), fid_at])
    return np.column_stack(out)


def spread(F, zero, pairs):
    """the light every fibre gets from bright fibres on the slit, the same for the sky fibres, and the parts per bin"""
    X = shares(F, zero, F.e, F.fid)
    D, z = X[pairs.i] - X[pairs.j], pairs.difference(F.v)
    weight, part = 1 / pairs.variance, SPREAD
    for _ in range(8):
        A = D.T @ (D * weight[:, None]) + np.diag(1 / SCATTER ** 2)
        part = np.linalg.solve(A, D.T @ (z * weight) + SPREAD / SCATTER ** 2)
        left = np.abs(z - D @ part) / np.sqrt(pairs.variance)
        weight = 1 / pairs.variance / np.maximum(1.0, left / 1.5)
    part = np.maximum(part, 0)
    return X @ part, shares(F, zero, F.sky["e"], F.sky["fid"]) @ part, part


def sky_parts(F):
    """smooth functions that together make any light of the field wider than four beams"""
    step = 4 * F.fwhm
    grid = [np.arange(np.min(q[F.use]) - step / 2, np.max(q[F.use]) + step, step) for q in (F.x, F.y)]
    x, y = (q.ravel() for q in np.meshgrid(*grid))
    near = np.min(np.hypot(F.x[F.use][:, None] - x, F.y[F.use][:, None] - y), 0) < step
    r2 = (F.x[:, None] - x[near]) ** 2 + (F.y[:, None] - y[near]) ** 2
    return np.exp(-0.5 * r2 / step ** 2)


def _splits(a, b, exposures, most=5):
    """[[(pairs fitted, pairs left out), ...], ...] for pairs of the exposures a, b: the exposures in two halves, one predicts
    the other and the other way round. Pairs that share an exposure share its noise, and would predict it. Three
    exposures have no two such halves: there each pair of exposures is predicted from the other two"""
    if exposures < 4:
        kinds = np.unique(np.sort(np.column_stack([a, b]), 1), axis=0, return_inverse=True)[1].ravel()
        return [[(kinds != k, kinds == k)] for k in range(kinds.max() + 1)]
    halves = [h for h in itertools.combinations(range(exposures), exposures // 2) if 2 * len(h) < exposures or 0 in h]
    chosen = np.random.default_rng(1).permutation(len(halves))[:most]
    out = []
    for h in (halves[k] for k in chosen):
        one, two = np.isin(a, h) & np.isin(b, h), ~np.isin(a, h) & ~np.isin(b, h)
        if one.any() and two.any():
            out.append([(one, two), (two, one)])
    return out


def pattern(F, v, dark, noise, pairs, steep):
    """the same remainder at a slit place in every exposure, zero in the median: of the size and the change along the
    slit (SIZES, STEPS) that predict best the pairs of exposures left out; (per slit place, prior).

    A smooth pattern looks like smooth light on the sky to fibres that overlap. The same fibre in two exposures tells
    them apart, since the sky moved and the slit did not. So both are fitted together with a level per exposure, the sky
    free and the pattern held: what the exposures cannot tell apart stays on the sky.

    The sky fibres (light `dark`) see the slit and no light of the field. They are the test: the pattern is taken only when
    it makes them more alike (in a field full of stars it is made of stars, and fails). They take no part in the fit"""
    exposures, e = np.unique(F.e, return_inverse=True)
    n, m = int(max(F.fid.max(), np.max(F.sky["fid"], initial=0))) + 1, len(exposures)
    where = np.full((m, n), -1)
    good = np.flatnonzero(F.use & np.isfinite(v))
    where[e[good], F.fid[good]] = good
    a, b = np.triu_indices(m, 1)
    i, j = where[a].ravel(), where[b].ravel()
    both = (i >= 0) & (j >= 0)
    i, j = i[both], j[both]
    apart = np.hypot(F.x[i] - F.x[j], F.y[i] - F.y[j])
    variance = np.r_[pairs.variance, 2 * noise ** 2 + (np.maximum(steep[i], steep[j]) * apart) ** 2]
    i, j = np.r_[pairs.i, i], np.r_[pairs.j, j]
    z, k = v[i] - v[j], np.arange(len(i))
    sky = sky_parts(F)
    A = sparse.hstack([sparse.csr_matrix((np.r_[np.ones(len(k)), -np.ones(len(k))], (np.r_[k, k], np.r_[q[i], q[j]])),
                                         shape=(len(k), size)) for q, size in ((F.fid, n), (e, m))]).tocsr()
    S = sky[i] - sky[j]
    others = m + sky.shape[1]
    walk = sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n)).tocsr()
    walk = sparse.block_diag([(walk.T @ walk) / noise ** 2, sparse.csr_matrix((others, others))]).toarray()
    held = np.diag(np.r_[np.ones(n), np.zeros(others)]) / noise ** 2
    free = np.diag(np.r_[np.zeros(n), np.ones(others)]) / (100 * noise) ** 2

    def model(p):
        return A @ p[:n + m] + S @ p[n + m:]

    def solve(use, size, step):
        w, p = use / variance, np.zeros(n + others)
        for _ in range(4):
            cross = A.T @ (S * w[:, None])
            normal = np.block([[(A.T @ sparse.diags(w) @ A).toarray(), cross], [cross.T, S.T @ (S * w[:, None])]])
            p = np.linalg.solve(normal + walk / step ** 2 + held / size ** 2 + free, np.r_[A.T @ (w * z), S.T @ (w * z)])
            w = use / variance / np.maximum(1.0, np.abs(z - model(p)) / np.sqrt(variance) / 1.5)
        return p
    none = np.zeros(n), None
    tests = _splits(e[i], e[j], m)
    if len(tests) < 2:
        return none
    choice = [(SIZES[0], STEPS[0])] + [(size, step) for size in SIZES[1:] for step in STEPS]
    cost = np.zeros((len(choice), len(tests)))
    for row, prior in zip(cost, choice):
        for q, both in enumerate(tests):
            row[q] = np.mean([np.minimum(np.abs(z - model(solve(fitted.astype(float), *prior)))[left] / np.sqrt(variance[left]),
                                         4.0).mean() for fitted, left in both])
    best = int(np.argmin(cost.mean(1)))
    gain = cost[0] - cost[best]             # it must help in the exposures left out, not on average only
    limit = student.isf(FALSE / (len(choice) - 1), len(gain) - 1) * gain.std(ddof=1) / np.sqrt(len(gain))
    if not best or gain.mean() <= limit:
        return none
    every, prior = np.ones(len(z)), choice[best]
    p = solve(every, *prior)[:n]
    if len(dark) >= 5:
        places = [F.sky["fid"] == k for k in np.unique(F.sky["fid"])]
        before, after = (_scatter([np.median(q[m]) for m in places]) for q in (dark, dark - p[F.sky["fid"]]))
        if after >= before:
            return none
    return p - np.median(p[F.fid]), prior


def slit_light(F, zero, noise, steep):
    """(light of the slit in every fibre, in every sky fibre, info) for the light F.v over the sky `zero`"""
    if not len(F.v) or len(np.unique(F.e)) < 2:
        return np.zeros(len(F.v)), np.zeros(len(F.sky["v"])), {}
    pairs = Pairs(F, noise, steep)
    if len(pairs) < 100:
        return np.zeros(len(F.v)), np.zeros(len(F.sky["v"])), {}
    light, dark, part = spread(F, zero, pairs)
    p, prior = pattern(F, F.v - light, F.sky["v"] - dark, noise, pairs, steep)
    info = dict(spread=[round(float(q) * 1e4, 2) for q in part], most=float(light.max()), prior=prior,
                pattern=float(np.percentile(p[F.fid], 95) - np.percentile(p[F.fid], 5)))
    return light + p[F.fid], dark + p[F.sky["fid"]], info


def _scatter(v):
    return 1.4826 * np.median(np.abs(v - np.median(v)))
