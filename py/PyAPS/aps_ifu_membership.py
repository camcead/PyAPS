"""Does a compact detection move with the large object it lies on or near? (step 4 of the layered seg2d)

For a detection inside a large object's ellipse, its spectrum minus that of a ring around it is cross-correlated
with the ring's: the velocity is relative to the disc at that place, so rotation does not matter. For one
outside, the reference is the centre of the nearest large object. Both arms are used.

  same       |velocity difference| <= SAME_KMS and a clear correlation peak  -> linked to the large object
  different  a clear peak at more than DIFFERENT_KMS                          -> an object of its own
  unknown    no clear peak, or in between

Membership only labels a target; it never changes an aperture, and every detection keeps its own spectrum.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

CKMS = 299792.458
SAME_KMS = 150.0
DIFFERENT_KMS = 600.0
MIN_PEAK = 0.4             # correlation coefficient below which the velocity is not known
MAX_KMS = 3000.0           # search range; a larger difference gives no clear peak (unknown)
RING_PIX = (3, 10)         # inner and outer dilation of the surroundings, pixels
CENTRE_ARCSEC = 3.0
CONTINUUM_PIX = 151        # running median removed before correlating
BAD_RANGES = ((5570.0, 5585.0), (6290.0, 6320.0), (6355.0, 6372.0), (6860.0, 6960.0), (7580.0, 7700.0))
EDGE = 30.0                # A at each end of an arm left out
RED_LIMIT = 9000.0         # sky residuals dominate beyond
MIN_PIXELS = 10
MIN_RING_PIXELS = 30


class Cube:
    """Flux and variance of every arm on the (ny, nx) grid of the cube."""

    def __init__(self, arms, aps_ids, shape, ends=None):
        self.shape = shape
        self.arms = []
        position = np.asarray(aps_ids, dtype=int) - 1
        size = shape[0] * shape[1]
        for k, (wave, flux, ivar) in enumerate(arms):
            wave = np.asarray(wave, dtype=np.float64)
            ok = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
            f = np.zeros((size, len(wave)), np.float32)
            v = np.zeros_like(f)
            m = np.zeros(f.shape, bool)
            f[position] = np.where(ok, flux, 0.0)
            v[position] = np.where(ok, 1.0 / np.where(ok, ivar, 1.0), 0.0)
            m[position] = ok
            first, last = ends[k] if ends else (wave.min(), wave.max())
            use = (wave > first + EDGE) & (wave < min(last - EDGE, RED_LIMIT))
            for lo, hi in BAD_RANGES:
                use &= ~((wave > lo) & (wave < hi))
            self.arms.append((wave, f, v, m, use))

    def spectrum(self, mask):
        """[(spectrum, has data)] per arm: the mean flux over the pixels of `mask`."""
        s = mask.ravel()
        out = []
        for _wave, flux, _var, valid, _use in self.arms:
            n = valid[s].sum(axis=0)
            out.append((np.divide(flux[s].sum(axis=0), n, out=np.zeros(n.shape), where=n > 0), n > 0))
        return out


def _prepare(wave, use, spec, has, step):
    """The spectrum on a log-wavelength grid of velocity step `step`, continuum removed, deep dips clipped."""
    lw = np.log(wave[use])
    grid = np.arange(lw[0], lw[-1], step / CKMS)
    s = np.where(has[use], spec[use], np.nan)
    if not np.isfinite(s).any():
        return np.zeros(len(grid))
    s = np.where(np.isfinite(s), s, np.nanmedian(s))
    s = s - ndimage.median_filter(s, CONTINUUM_PIX)
    scatter = 1.4826 * np.median(np.abs(s))
    s = np.clip(s, -15 * scatter, None)
    return np.interp(grid, lw, s)


def cross_correlate(cube: Cube, a, b, max_kms: float = MAX_KMS):
    """(velocity of a relative to b in km/s, correlation coefficient at the peak); arms are averaged by length."""
    step = min(float(np.median(np.diff(np.log(wave[use])))) * CKMS for wave, _f, _v, _m, use in cube.arms
               if use.sum() > 2 * CONTINUUM_PIX)
    n = int(max_kms / step)
    lags = np.arange(-n, n + 1)
    total, weight = np.zeros(len(lags)), 0.0
    for (wave, _f, _v, _m, use), (sa, ga), (sb, gb) in zip(cube.arms, a, b):
        both = ga & gb
        if (use & both).sum() < 2 * CONTINUUM_PIX:
            continue
        x, y = _prepare(wave, use, sa, both, step), _prepare(wave, use, sb, both, step)
        x, y = x - x.mean(), y - y.mean()
        norm = float(np.sqrt((x ** 2).sum() * (y ** 2).sum()))
        if norm <= 0:
            continue
        cc = np.array([(x[max(k, 0):len(x) + min(k, 0)] * y[max(-k, 0):len(y) - max(k, 0)]).sum() for k in lags])
        total += len(x) * cc / norm
        weight += len(x)
    if weight == 0:
        return float("nan"), 0.0
    cc = total / weight
    i = int(np.argmax(cc))
    shift = 0.0
    if 0 < i < len(cc) - 1:
        curve = cc[i - 1] - 2 * cc[i] + cc[i + 1]
        if curve != 0:
            shift = 0.5 * (cc[i - 1] - cc[i + 1]) / curve
    return float((lags[i] + shift) * step), float(cc[i])


def velocity_class(dv: float, peak: float) -> str:
    if not np.isfinite(dv) or peak < MIN_PEAK:
        return "unknown"
    if abs(dv) <= SAME_KMS:
        return "same"
    return "different" if abs(dv) > DIFFERENT_KMS else "unknown"


def classify(cube: Cube, segmap: np.ndarray, layers: list[dict], centres: dict, footprint: np.ndarray,
             pixscale: float) -> list[dict]:
    """Add velocity_class, dv_kms, ccf_peak to every row of `layers` (in place) and return it.

    `centres`: {id of a large object: (x, y)}. A compact row with parent_id > 0 is compared with its ring; one
    without is compared with the centre of the nearest large object. Large rows get class ''."""
    compact = np.isin(segmap, [row["id"] for row in layers if row["kind"] != "large"])
    yy, xx = np.indices(segmap.shape)
    centre_spectra = {}
    for row in layers:
        row.update(velocity_class="", dv_kms=np.nan, ccf_peak=np.nan)
        if row["kind"] == "large" or not centres:
            continue
        row["velocity_class"] = "unknown"
        mask = (segmap == row["id"]) & footprint
        if mask.sum() < MIN_PIXELS:
            continue
        ring = (ndimage.binary_dilation(mask, iterations=RING_PIX[1])
                & ~ndimage.binary_dilation(mask, iterations=RING_PIX[0]) & footprint & ~compact)
        if ring.sum() < MIN_RING_PIXELS:
            continue
        clump, around = cube.spectrum(mask), cube.spectrum(ring)
        own = [(c - a, gc & ga) for (c, gc), (a, ga) in zip(clump, around)]
        if row["parent_id"] > 0:
            reference = around
        else:
            iy, ix = np.nonzero(mask)
            nearest = min(centres, key=lambda i: np.hypot(centres[i][0] - ix.mean(), centres[i][1] - iy.mean()))
            if nearest not in centre_spectra:
                x0, y0 = centres[nearest]
                centre_spectra[nearest] = cube.spectrum(
                    (np.hypot(xx - x0, yy - y0) * pixscale < CENTRE_ARCSEC) & footprint)
            reference = centre_spectra[nearest]
        dv, peak = cross_correlate(cube, own, reference)
        row.update(velocity_class=velocity_class(dv, peak), dv_kms=dv, ccf_peak=peak)
    return layers
