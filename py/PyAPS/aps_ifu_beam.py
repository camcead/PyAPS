"""Point sources from the fibres of the single exposures of an IFU field, with the noise measured from the data.

Three steps, all off by default, none of which changes a patch or a spectrum:

1. The exposures are brought to one scale from fibres that overlap on the sky, fibres that cannot be right are left
   out, and the noise of a fibre is measured: sigma^2 = (f e)^2 + (c L)^2 with e its variance error, L the light
   around it and f from the data.
2. Noise images are made from the residuals of fibres with no source near, and a threshold is the value that leaves
   FALSE_PER_IMAGE peaks on them (null_threshold).
3. At every pixel a point source plus a tilted plane is fitted to the white image (the plane is the local sky or
   galaxy light). The source is measured on all exposures and again with each exposure left out in turn; the second,
   lower, value keeps out what only one exposure shows, at a limit chosen on made-up sources in this field's noise.

The spectra are read with APSOB (aps_ifu_collapse.load_arms); no catalogue is used and no source is classified.
"""
import copy
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy import ndimage, sparse, stats
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from PyAPS import aps_constants, aps_cube_corrections, aps_ifu_collapse, aps_ifu_exclusion, aps_ifu_noise
from PyAPS import aps_ifu_positions, aps_ifu_spaxel_contrib
from PyAPS import aps_ifu_segment as seg

LIGHT_SHARE = 0.05          # c: share of the local light in the noise of a fibre (pairs of visits, development)
LIGHT_RADIUS = 3.4          # arcsec: the light round a fibre is the median within this
WIDE_RADIUS = 8.0           # arcsec: a bad fibre is judged against the median within this
SOURCE_OFF = 2.0            # arcsec: how far from a fibre a source that lights it is looked for
BELOW_FACTOR = 2.0
SAME_LIGHT = 2.5            # arcsec: a fibre with as much light this close vouches for a bright one
BAD_FACTOR = 1.5            # a fibre is bad above this times what the other exposures allow (gain, seeing, position)
LIT_LEVEL, LIT_FIBRES = 5.0, 30     # gain: fibres this many errors above the median have light, at least so many
LIT_REACH = 4.0             # arcsec: the patch of sky round a fibre with light
LIT_SNR = 10.0              # the mean light of the patches, in its errors, from which a gain is measured
NULL_IMAGES = 80
FALSE_PER_IMAGE = 0.5
THRESHOLD_FLOOR = 2.0
FIT_WIDTHS = 2.0            # radius of the fit window, in FWHM of the source on the grid
SECOND_LIMITS = (-9.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)      # tried for the S/N without the best exposure
MADE_UP, MADE_UP_SNR = 300, (3.0, 15.0)
SEEING_DEFAULT = 1.0        # arcsec, when the header value is not usable
SEED = 1
ARM_REACH = 0.5             # FWHM: how far from a source its peak in one arm is looked for (half the least distance
                            # of two sources)
ARM_PASS = 0.05             # share of the places of the noise images of an arm that pass its limit
SMOOTH_SHARE = 0.5          # light of a region that stays after a median over 2 PSF: below this it is in small sources
CROWD_STARS, CROWD_DENSITY = 10, 0.05       # catalogued stars in a parent, and per beam area of it, from which its
                                            # smooth light is a star cluster, not a galaxy
SUFFIX = "_beam_sources.fits"


def mad(values):
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


class Fibres:
    """The object fibres of every exposure of a field.

    value, error : white-light value and its variance error; x, y : cube pixel; exposure : 0 .. n-1;
    sky : values of the sky fibres, one array per exposure; header, shape : the grid of the cube; radius : of a fibre,
    arcsec; seeing : arcsec"""

    def __init__(self, value, error, x, y, exposure, sky, header, shape, radius, seeing=SEEING_DEFAULT):
        self.value, self.error = np.asarray(value, float).copy(), np.asarray(error, float).copy()
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        self.exposure, self.sky = np.asarray(exposure, int), list(sky)
        self.header, self.shape, self.radius, self.seeing = header, tuple(shape), float(radius), float(seeing)
        self.pixscale = float(np.sqrt(abs(np.linalg.det(WCS(header).celestial.pixel_scale_matrix)))) * 3600.0
        self.n = int(self.exposure.max()) + 1

    def keep(self, mask):
        for name in ("value", "error", "x", "y", "exposure"):
            setattr(self, name, getattr(self, name)[mask])

    def places(self):
        """positions in arcsec"""
        return np.column_stack([self.x, self.y]) * self.pixscale


def load_fibres(infiles, **apsob_flags):
    """Fibres of the single exposures behind the cube(s) `infiles`, on the grid of the cube"""
    return load_views(infiles, **apsob_flags)[0]


def load_views(infiles, views=((None, None),), **apsob_flags):
    """the Fibres of each of `views` (aps_ifu_collapse.collapse_view: all arms, or one), the files read once"""
    shape, header = aps_ifu_collapse.cube_grid(infiles)
    wcs = WCS(aps_cube_corrections.as_built(header)).celestial
    pair = aps_ifu_positions.cube_pair(infiles)
    columns, sky, seeing = [[[] for _ in range(5)] for _ in views], [[] for _ in views], []
    groups = aps_ifu_noise.exposure_groups(infiles)
    if not groups:
        raise ValueError("no single exposure of %s was found" % infiles)
    for k, files in enumerate(groups):
        arms, _ids, (ra, dec, use) = aps_ifu_collapse.load_arms(
            files, fibres=True, pair=pair, **aps_ifu_collapse.flags_for(files, infiles, apsob_flags))
        for v, view in enumerate(views):
            light = aps_ifu_collapse.collapse_view(arms, view)
            ok = np.isfinite(light.image) & np.isfinite(ra) & np.isfinite(dec) & (light.error > 0)
            sky[v].append(np.asarray(light.image[ok & (use == "S")], float))
            ok &= use != "S"
            x, y = wcs.all_world2pix(ra[ok], dec[ok], 0)
            for column, values in zip(columns[v], (light.image[ok], light.error[ok], x, y, np.full(int(ok.sum()), k))):
                column.append(values)
        seeing.append(float(fits.getheader(files[0]).get("SEEINGE") or 0.0))
    mode = str(fits.getheader(infiles[0]).get("OBSMODE", "LIFU")).strip().upper()
    diameter = aps_constants.WEAVE_FIBRE_DIAMETER_ARCSEC.get(mode, aps_constants.WEAVE_FIBRE_DIAMETER_ARCSEC["LIFU"])
    seen = float(np.median(seeing))
    seen = seen if 0.3 < seen < 4.0 else SEEING_DEFAULT
    return [Fibres(*[np.concatenate(c) for c in columns[v]], sky[v], header, shape, 0.5 * diameter, seen)
            for v in range(len(views))]


# ---------------------------------------------------------------- step 1: one scale, bad fibres, noise
def overlaps(fibres):
    """sparse (n, n): share of the area that two fibres of different exposures have in common"""
    places, diameter = fibres.places(), 2.0 * fibres.radius
    pairs = cKDTree(places).query_pairs(diameter, output_type="ndarray")
    pairs = pairs[fibres.exposure[pairs[:, 0]] != fibres.exposure[pairs[:, 1]]] if len(pairs) else pairs
    n = len(fibres.value)
    if not len(pairs):
        return sparse.csr_matrix((n, n))
    t = np.clip(np.hypot(*(places[pairs[:, 0]] - places[pairs[:, 1]]).T) / diameter, 0.0, 1.0)
    share = 2.0 / np.pi * (np.arccos(t) - t * np.sqrt(1.0 - t * t))
    half = sparse.csr_matrix((share, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return (half + half.T).tocsr()


def predict(shares, values):
    """(each fibre from the overlapping fibres of the other exposures, nan where too little overlaps; the noise of the
    residual in units of the noise of one fibre)"""
    total = np.asarray(shares.sum(axis=1)).ravel()
    squares = np.asarray(shares.multiply(shares).sum(axis=1)).ravel()
    safe = np.maximum(total, 1e-9)
    out = np.where(total > 0.3, shares @ values / safe, np.nan)
    return out, np.sqrt(1.0 + squares / safe ** 2)


def balance_exposures(fibres, shares, rounds=6):
    """bring the exposures to one gain and offset (in place); returns (gain, offset) with new = old / gain - offset.
    Offset: from the faintest third of the fibres that overlap. Gain: the mean light of each exposure over the same
    patches of sky, round the fibres that have light; the sum over fibres keeps the flux of a star or a galaxy where
    pairs of fibres do not. 1 where fewer than LIT_FIBRES have light."""
    gain, offset = np.ones(fibres.n), np.zeros(fibres.n)
    if fibres.n < 2:
        return gain, offset
    places = fibres.places()
    tree = cKDTree(places)
    for _ in range(rounds):
        predicted, _level = predict(shares, fibres.value)
        a = np.zeros(fibres.n)
        for i in range(fibres.n):
            here = (fibres.exposure == i) & np.isfinite(predicted)
            if here.sum() < 30:
                continue
            p, v = predicted[here], fibres.value[here]
            level = 0.5 * (p + v)
            a[i] = np.median((v - p)[level <= np.percentile(level, 33)])
        a -= a.mean()
        light = fibres.value - a[fibres.exposure]
        light = light - np.median(light)
        lit = np.nonzero(light > LIT_LEVEL * fibres.error)[0]
        g = np.ones(fibres.n)
        if lit.size >= LIT_FIBRES:
            region = np.unique(np.concatenate([np.asarray(k, int) for k in tree.query_ball_point(places[lit], LIT_REACH)]))
            parts = [region[fibres.exposure[region] == i] for i in range(fibres.n)]
            means = np.array([light[k].mean() if k.size else np.nan for k in parts])
            errors = np.array([np.sqrt(np.sum(fibres.error[k] ** 2)) / k.size if k.size else np.nan for k in parts])
            if np.all(np.isfinite(means) & (means > LIT_SNR * errors)):     # too little light: no gain from it
                g = np.clip(means / np.exp(np.mean(np.log(means))), 0.5, 2.0)
        for i in range(fibres.n):
            here = fibres.exposure == i
            step = 1.0 + 0.7 * (g[i] - 1.0)
            fibres.value[here] = (fibres.value[here] - 0.7 * a[i]) / step
            fibres.error[here] /= step
            fibres.sky[i] = (fibres.sky[i] - 0.7 * a[i]) / step
            gain[i] *= step
            offset[i] = (offset[i] + 0.7 * a[i]) / step
    return gain, offset


def rescale(fibres, gain, offset):
    """a copy of `fibres` with each exposure at new = old / gain - offset"""
    out = copy.copy(fibres)
    out.value = fibres.value / gain[fibres.exposure] - offset[fibres.exposure]
    out.error = fibres.error / gain[fibres.exposure]
    out.sky = [s / g - a for s, g, a in zip(fibres.sky, gain, offset)]
    return out


def local_median(places, values, radius):
    near = cKDTree(places).query_ball_point(places, radius)
    return np.array([np.median(values[k]) for k in near])


def noise_model(fibres, shares):
    """dict(sigma, f, f_object, f_sky, residual, used): the noise of every fibre. f is the lower of two upper limits:
    the scatter of the fainter fibres against the overlapping ones (holds real structure), and the scatter of the sky
    fibres (holds their fixed pattern); one exposure has the second only."""
    error = fibres.error
    predicted, level = predict(shares, fibres.value)
    residual = (fibres.value - predicted) / level
    used = np.isfinite(residual)
    sky = [mad(s) for s in fibres.sky if s.size > 5]
    f_sky = float(np.median(sky) / np.median(error)) if sky else np.nan
    f_object = np.nan
    if used.sum() >= 30:
        light = np.maximum(predicted[used], 0.0)
        faint = np.argsort(light)[:used.sum() // 3]
        f_object = mad((residual[used] / error[used])[faint])
    limits = [v for v in (f_object, f_sky) if np.isfinite(v)]
    f = min(limits) if limits else 1.0
    around = local_median(fibres.places(), fibres.value, LIGHT_RADIUS)
    light = np.maximum(np.maximum(around, fibres.value), 0.0)
    return dict(sigma=np.hypot(f * error, LIGHT_SHARE * light), f=f, f_object=f_object, f_sky=f_sky,
                residual=np.where(used, residual, 0.0), used=used)


def beam_profile(seeing, radius):
    """(distance arcsec, share of the flux of a point source that a fibre at that distance takes): a Moffat (beta 3)
    of FWHM `seeing` seen through the fibre"""
    step, half = 0.1, 8.0
    n = int(half / step)
    y, x = np.mgrid[-n:n + 1, -n:n + 1] * step
    r = np.hypot(x, y)
    alpha = seeing / (2.0 * np.sqrt(2.0 ** (1.0 / 3.0) - 1.0))
    psf = (1.0 + (r / alpha) ** 2) ** -3.0
    psf /= psf.sum()
    taken = fftconvolve(psf, (r <= radius).astype(float), mode="same")
    return r[n, n:], np.clip(taken[n, n:], 0.0, None)


def bad_fibres(fibres, sigma):
    """True for a fibre with more light than the other exposures allow for a point source anywhere on it and than any
    of their fibres close by has, or far below
    the sky (light is not negative: no source is lost): BELOW_FACTOR times what Gaussian noise gives once per field,
    because the real low tail is longer than the Gaussian one"""
    places = fibres.places()
    around = local_median(places, fibres.value, WIDE_RADIUS)
    excess = fibres.value - around
    h = excess / sigma
    limit = stats.norm.isf(0.5 / h.size)
    distance, share = beam_profile(fibres.seeing, fibres.radius)
    share = share / share[0]
    reach = float(distance[share > 0.01].max())

    def seen(d):
        return np.interp(d, distance, share, right=0.0)

    step = np.arange(-SOURCE_OFF, SOURCE_OFF + 0.01, 0.25)
    offsets = np.array([(a, b) for a in step for b in step])         # places of a source round the fibre
    tree = cKDTree(places)
    bad = np.zeros(h.size, bool)
    for _round in range(3):         # a fibre found bad is no witness for its neighbours in the next round
        found = np.zeros(h.size, bool)
        for i in np.nonzero(h > limit)[0]:
            near = np.array(tree.query_ball_point(places[i], reach + SOURCE_OFF), int)
            near = near[(fibres.exposure[near] != fibres.exposure[i]) & ~bad[near]]
            if not (near.size and (np.hypot(*(places[near] - places[i]).T) < reach).any()):
                continue
            close = near[np.hypot(*(places[near] - places[i]).T) < SAME_LIGHT]
            if (excess[close] >= excess[i]).any():      # as much light next to it: a source (and its wings) has both
                continue
            apart = places[i] + offsets[:, None, :] - places[near][None, :, :]
            taken = np.maximum(seen(np.hypot(apart[..., 0], apart[..., 1])), 1e-3)
            flux = ((np.maximum(excess[near], 0.0) + 3.0 * sigma[near]) / taken).min(axis=1)
            allowed = np.max(flux * seen(np.hypot(*offsets.T)))
            found[i] = excess[i] - 3.0 * sigma[i] > BAD_FACTOR * allowed
        if np.array_equal(found, bad):
            break
        bad = found
    low = (fibres.value - min(float(np.median(fibres.value)), 0.0)) / sigma
    bad |= np.maximum(h, low) < -BELOW_FACTOR * limit
    return bad


def clean(fibres):
    """step 1 (in place): one scale for the exposures, bad fibres left out, the noise. Returns (noise, record).
    A bad fibre counts as light in the gain, so where there are any the gains are measured again without them and
    every fibre is judged again."""
    total = len(fibres.value)
    bad, rounds = np.zeros(total, bool), 0
    while True:
        part = copy.copy(fibres)
        part.keep(~bad)
        gain, offset = balance_exposures(part, overlaps(part))
        scaled = rescale(fibres, gain, offset)
        sigma = noise_model(scaled, overlaps(scaled))["sigma"]
        found = bad_fibres(scaled, sigma)
        rounds += 1
        if rounds == 2 or not found.any():
            bad = found
            break
        bad = found
    fibres.value, fibres.error, fibres.sky = scaled.value, scaled.error, scaled.sky
    fibres.keep(~bad)
    shares = overlaps(fibres)
    noise = noise_model(fibres, shares)

    def rounded(value):
        return None if not np.isfinite(value) else round(float(value), 4)

    noise["shares"] = shares
    record = dict(exposures=fibres.n, fibres=total, bad_fibres=int(bad.sum()), gain=[rounded(g) for g in gain],
                  offset=[rounded(a) for a in offset], f=rounded(noise["f"]), f_object=rounded(noise["f_object"]),
                  f_sky=rounded(noise["f_sky"]), c=LIGHT_SHARE, seeing_arcsec=rounded(fibres.seeing))
    return noise, record


# ---------------------------------------------------------------- step 2: noise images and threshold
def quiet_fibres(fibres, noise):
    """fibres where no other exposure has anything above 3 sigma over the local light within one fibre diameter; with
    one exposure, no other fibre within 4 arcsec"""
    places, sigma = fibres.places(), noise["sigma"]
    h = (fibres.value - local_median(places, fibres.value, WIDE_RADIUS)) / sigma
    reach = 2.0 * fibres.radius if fibres.n > 1 else 4.0
    out = np.zeros(h.size, bool)
    for i, near in enumerate(cKDTree(places).query_ball_point(places, reach)):
        others = [j for j in near if j != i and (fibres.n == 1 or fibres.exposure[j] != fibres.exposure[i])]
        out[i] = bool(others) and max(h[j] for j in others) < 3.0
    return out & noise["used"] if fibres.n > 1 else out


def null_values(fibres, noise, count=NULL_IMAGES, seed=SEED):
    """`count` sets of fibre values with no source: the residuals of the quiet fibres, drawn at random with random
    signs, on the noise of the fibre they land on. They keep the tails of the real noise."""
    rng = np.random.default_rng(seed)
    if fibres.n > 1:
        z = (noise["residual"] / noise["sigma"])[quiet_fibres(fibres, noise) & noise["used"]]
        if z.size < 100:
            z = (noise["residual"] / noise["sigma"])[noise["used"]]
    else:
        z = rng.standard_normal(4000)
    z = z - np.median(z)
    z = z / max(mad(z), 1e-9)
    size = len(fibres.value)
    return [noise["sigma"] * rng.choice(z, size) * rng.choice([-1.0, 1.0], size) for _ in range(count)]


def peaks(snr, threshold, separation, outline):
    """[(x, y, value)] of the local maxima from `threshold`, the higher of two closer than `separation` pixels"""
    top = ndimage.maximum_filter(snr, size=3)
    y, x = np.nonzero((snr >= top) & (snr >= threshold) & outline)
    kept = []
    for i in np.argsort(-snr[y, x]):
        if all((x[i] - a) ** 2 + (y[i] - b) ** 2 >= separation ** 2 for a, b, _v in kept):
            kept.append((int(x[i]), int(y[i]), float(snr[y[i], x[i]])))
    return kept


def null_threshold(null_peaks, images, false=FALSE_PER_IMAGE, floor=THRESHOLD_FLOOR):
    """the value above which the peaks of `images` noise images number `false` per image; `null_peaks`: the values of
    all of them. The one rule for the threshold of a detection."""
    values = np.sort(np.asarray(null_peaks, float))[::-1]
    allowed = int(false * images)
    return max(float(values[allowed]) if len(values) > allowed else floor, floor)


# ---------------------------------------------------------------- step 3: a point source over a plane
class PlaneFit:
    """the amplitude of a source of shape `kernel` fitted with a tilted plane under it, in a window of radius `radius`
    pixels, to the pixels of `mask` (gaps are left out)"""

    def __init__(self, mask, kernel, radius, outline, plane=True):
        h = int(np.ceil(radius))
        yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
        window = (np.hypot(xx, yy) <= radius).astype(float)
        half = kernel.shape[0] // 2
        cut = min(h, half)
        source = np.zeros_like(window)
        source[h - cut:h + cut + 1, h - cut:h + cut + 1] = kernel[half - cut:half + cut + 1, half - cut:half + cut + 1]
        self.basis = [source, window, xx * window / radius, yy * window / radius] if plane else [source]
        data, n = mask.astype(float), len(self.basis)
        normal = np.zeros(mask.shape + (n, n))
        for i in range(n):
            for j in range(i, n):
                product = (self.basis[i] * self.basis[j])[::-1, ::-1]
                normal[..., i, j] = normal[..., j, i] = fftconvolve(data, product, mode="same")
        normal[~outline] = np.eye(n)
        normal += np.eye(n) * 1e-9 * np.trace(normal, axis1=-2, axis2=-1)[..., None, None]
        self.inverse = np.linalg.pinv(normal, hermitian=True)
        self.mask = mask
        information = 1.0 / np.maximum(self.inverse[..., 0, 0], 1e-12)
        self.ok = outline & (information > 0.15 * np.median(information[outline]))

    def amplitude(self, image):
        data = np.where(self.mask, np.nan_to_num(image), 0.0)
        sums = np.stack([fftconvolve(data, b[::-1, ::-1], mode="same") for b in self.basis], -1)
        return np.where(self.ok, np.einsum("...j,...j", self.inverse[..., 0, :], sums), 0.0)


class Detector:
    """steps 2 and 3 for the fibres of one field (after clean).

    plane=False: the source alone is fitted, no plane under it, so that extended light stays (parents); a sky that was
    subtracted too strongly (negative median of the fibres) is then taken off the data. exposures=False: no values with
    an exposure left out. choose=False: the noise images and their scatter only, no threshold."""

    def __init__(self, fibres, noise, images=NULL_IMAGES, seed=SEED, made_up=MADE_UP, plane=True,
                 false=FALSE_PER_IMAGE, exposures=True, choose=True):
        self.fibres, self.noise, self.false = fibres, noise, false
        self.zero = 0.0 if plane else min(0.0, float(np.median(fibres.value)))
        px = fibres.pixscale
        wcs = WCS(fibres.header).celestial
        yy, xx = np.indices(fibres.shape)
        ra, dec = wcs.all_pix2world(xx.ravel(), yy.ravel(), 0)
        fibre_ra, fibre_dec = wcs.all_pix2world(fibres.x, fibres.y, 0)
        weights = aps_ifu_spaxel_contrib.contributing_fibre_weights(
            ra, dec, fibre_ra, fibre_dec, fibres.radius / 3600.0, px / 3600.0 / np.sqrt(np.pi)).tocsr()
        total = np.asarray(weights.sum(axis=1)).ravel()
        self.footprint = (total > 0).reshape(fibres.shape)
        self.outline = seg.field_outline(self.footprint)
        self.grids = [(weights, self.footprint)]
        for i in range(fibres.n if fibres.n > 1 and exposures else 0):
            cut = (weights @ sparse.diags((fibres.exposure != i).astype(float))).tocsr()
            left = np.asarray(cut.sum(axis=1)).ravel()
            self.grids.append(((sparse.diags(1.0 / np.maximum(left, 1e-9)) @ cut).tocsr(),
                               (left > 1e-3).reshape(fibres.shape)))
        self.profile = beam_profile(fibres.seeing, fibres.radius)
        self.inner = ndimage.binary_erosion(self.outline, iterations=6)
        self.kernel, self.fwhm = self._kernel(seed)
        self.fits = [PlaneFit(mask, self.kernel, FIT_WIDTHS * self.fwhm, self.outline, plane)
                     for _w, mask in self.grids]
        self.nulls = null_values(fibres, noise, images, seed + 1)
        amplitudes = [self._amplitudes(v) for v in self.nulls]
        self.scatter = []
        for j, fit in enumerate(self.fits):
            spread = 1.4826 * np.median(np.abs(np.array([a[j] for a in amplitudes])), axis=0)
            smooth = ndimage.uniform_filter(np.where(fit.ok, spread ** 2, 0.0), 5) / \
                np.maximum(ndimage.uniform_filter(fit.ok.astype(float), 5), 1e-6)
            self.scatter.append(np.where(fit.ok, np.maximum(np.sqrt(np.maximum(smooth, 0.0)), 1e-12), np.inf))
        if not choose:
            return
        found = []
        for amplitude in amplitudes:
            first, second = self._statistic(amplitude)
            found += [(v, second[y, x]) for x, y, v in peaks(first, THRESHOLD_FLOOR, 0.5 * self.fwhm, self.outline)]
        self.null_peaks = np.array(found).reshape(-1, 2)
        self._choose(seed + 4, made_up)

    def flux(self, x, y):
        """fibre values of a point source of unit flux at pixel (x, y)"""
        distance = np.hypot(self.fibres.x - x, self.fibres.y - y) * self.fibres.pixscale
        return np.interp(distance, self.profile[0], self.profile[1], right=0.0)

    def image(self, values, which=0):
        weights, mask = self.grids[which]
        return np.where(mask, np.asarray(weights @ values).reshape(self.fibres.shape), np.nan)

    def _kernel(self, seed, places=60, half=11):
        """mean image of a point source put through the real fibres and grid at random places, made round"""
        rng = np.random.default_rng(seed)
        ys, xs = np.nonzero(self.inner)
        total, count = np.zeros((2 * half + 1,) * 2), np.zeros((2 * half + 1,) * 2)
        for i in rng.choice(len(ys), min(places, len(ys))):
            y, x = ys[i], xs[i]
            if not (half <= y < self.fibres.shape[0] - half and half <= x < self.fibres.shape[1] - half):
                continue
            cut = self.image(self.flux(x, y))[y - half:y + half + 1, x - half:x + half + 1]
            have = np.isfinite(cut)
            total[have] += cut[have]
            count[have] += 1
        mean = total / np.maximum(count, 1)
        yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
        r = np.hypot(xx, yy)
        rings = np.arange(0, half * 1.42, 0.5)
        profile = np.array([mean[np.abs(r - q) < 0.6].mean() if (np.abs(r - q) < 0.6).any() else 0.0 for q in rings])
        below = rings[np.argmax(profile < 0.5 * profile[0])]
        return np.interp(r, rings, profile), float(2.0 * below)

    def _amplitudes(self, values):
        return [fit.amplitude(self.image(values, j)) for j, fit in enumerate(self.fits)]

    def _statistic(self, amplitudes):
        """(S/N from all exposures, lowest S/N with one exposure left out)"""
        first = amplitudes[0] / self.scatter[0]
        if len(amplitudes) == 1:
            return first, first
        return first, np.min([a / s for a, s in zip(amplitudes[1:], self.scatter[1:])], axis=0)

    def _choose(self, seed, count, per_image=12):
        """of the pairs (threshold, second limit) with the same false rate, the one that finds most made-up point
        sources of ideal S/N MADE_UP_SNR put on noise images; also the depth"""
        limits = SECOND_LIMITS if len(self.fits) > 1 else SECOND_LIMITS[:1]
        pairs = [(null_threshold(self.null_peaks[self.null_peaks[:, 1] >= second, 0], len(self.nulls), self.false),
                  second) for second in limits]
        rng = np.random.default_rng(seed)
        ys, xs = np.nonzero(self.inner)
        trials = []
        for image in range(max(1, count // per_image)):
            values = self.nulls[image % len(self.nulls)].copy()
            made = []
            for _ in range(per_image):
                i = rng.integers(len(ys))
                snr = np.exp(rng.uniform(*np.log(MADE_UP_SNR)))
                flux = self.flux(xs[i], ys[i])
                ideal = np.sqrt(np.sum((flux / self.noise["sigma"]) ** 2))
                if not ideal > 0:
                    continue
                values += snr / ideal * flux * (1 + 0.1 * rng.standard_normal(self.fibres.n))[self.fibres.exposure]
                made.append((xs[i], ys[i], snr))
            first, second = self._statistic(self._amplitudes(values))
            trials.append((made, [(x, y, v, second[y, x]) for x, y, v
                                  in peaks(first, THRESHOLD_FLOOR, 0.5 * self.fwhm, self.outline)]))
        reach = 2.0 / self.fibres.pixscale

        def found(pair):
            out = []
            for made, got in trials:
                places = [(x, y) for x, y, a, b in got if a >= pair[0] and b >= pair[1]]
                out += [(snr, any(np.hypot(x - a, y - b) <= reach for a, b in places)) for x, y, snr in made]
            return np.array(out, float).reshape(-1, 2)

        results = [found(pair) for pair in pairs]
        best = int(np.argmax([r[:, 1].mean() if len(r) else 0.0 for r in results]))
        self.threshold, self.second = pairs[best]
        chosen = results[best]
        edges = np.array([3.0, 4.0, 5.0, 6.0, 7.0, 8.5, 10.0, 12.0, 15.0])
        share = np.array([chosen[(chosen[:, 0] >= lo) & (chosen[:, 0] < hi), 1].mean()
                          if ((chosen[:, 0] >= lo) & (chosen[:, 0] < hi)).any() else 0.0
                          for lo, hi in zip(edges[:-1], edges[1:])])
        middle = np.sqrt(edges[:-1] * edges[1:])
        self.depth = {name: (float(np.round(middle[np.argmax(share >= level)], 1)) if (share >= level).any() else None)
                      for name, level in (("snr50", 0.5), ("snr90", 0.9))}
        self.completeness = float(chosen[:, 1].mean()) if len(chosen) else 0.0

    def statistic(self):
        """(amplitudes, S/N, S/N without the best exposure) of the data"""
        amplitudes = self._amplitudes(self.fibres.value - self.zero)
        return (amplitudes, *self._statistic(amplitudes))

    def detect(self, confirm=None):
        """[(x, y, S/N, S/N without the best exposure, flux)] of the point sources of the data. `confirm(x, y)`: other
        evidence (the two arms) that keeps a source only one exposure shows, as a star in a three-point dither does"""
        amplitudes = self._amplitudes(self.fibres.value - self.zero)
        first, second = self._statistic(amplitudes)
        return [(x, y, v, float(second[y, x]), float(amplitudes[0][y, x] * self.kernel.max()))
                for x, y, v in peaks(first, self.threshold, 0.5 * self.fwhm, self.outline)
                if second[y, x] >= self.second or (confirm is not None and confirm(x, y))]


# ---------------------------------------------------------------- step 4: parents
def _position(region, weight):
    """(x, y) of the weighted centre of a region, or its pixel nearest to that centre when it lies outside"""
    ys, xs = np.nonzero(region)
    w = np.clip(np.nan_to_num(weight[ys, xs]), 0.0, None)
    w = w if w.sum() > 0 else np.ones(xs.size)
    x, y = float(np.sum(xs * w) / w.sum()), float(np.sum(ys * w) / w.sum())
    if not region[int(round(y)), int(round(x))]:
        near = int(np.argmin((xs - x) ** 2 + (ys - y) ** 2))
        x, y = float(xs[near]), float(ys[near])
    return x, y


def _refine(snr, x, y):
    """the peak of a parabola through the S/N at (x, y) and its neighbours, along each axis; within half a pixel and
    inside the image"""
    out = []
    for before, here, after, value in ((snr[y, max(x - 1, 0)], snr[y, x], snr[y, min(x + 1, snr.shape[1] - 1)], x),
                                       (snr[max(y - 1, 0), x], snr[y, x], snr[min(y + 1, snr.shape[0] - 1), x], y)):
        curve = before - 2.0 * here + after
        step = 0.5 * (before - after) / curve if np.isfinite(curve) and curve < 0 else 0.0
        out.append(value + float(np.clip(step, -0.5, 0.5)))
    return min(max(out[0], 0.0), snr.shape[1] - 1.0), min(max(out[1], 0.0), snr.shape[0] - 1.0)


def _objects(rows):
    """the structured array the patch table is made from (the columns of aps_ifu_segment)"""
    objects = np.zeros(len(rows), dtype=seg.OBJECT_COLUMNS)
    for i, row in enumerate(rows):
        for name, value in row.items():
            objects[name][i] = value
    return objects


def _object(region, x, y, image, pixscale):
    a, b, angle = seg.moments_ellipse(region, x, y, pixscale)
    light = np.clip(np.nan_to_num(image[region]), 0.0, None)
    return dict(x=x, y=y, a=0.5 * a / pixscale, b=0.5 * b / pixscale, theta=np.radians(angle), flux=float(light.sum()),
                peak=float(light.max()), flag=0, npix=int(region.sum()))


def parents(point, light, arms=()):
    """step 4: (objects, segmap, areas, info), one patch per connected region, without deblending.

    `point`: a Detector (a source over a plane); `light`: a Detector without the plane, on the same fibres, which keeps
    the extended light the plane takes away. A region joins: where a point source is above its threshold, a disc of one
    beam at every point source, and where the light is above its threshold (with one exposure left out, its second limit
    somewhere in it) if that light is mostly smooth (SMOOTH_SHARE; else it is the wings of stars, which would join
    every star of a field into one patch). An area is dict(region, rule='parent', truncated, parent=-1, blend,
    smooth: it holds smooth light, margin arcsec, peaks: the point sources in it)."""
    fibres, px = point.fibres, point.fibres.pixscale
    footprint, outline = point.footprint, point.outline
    _amplitudes, first, second = light.statistic()
    labels, n = ndimage.label((first >= light.threshold) & outline, structure=np.ones((3, 3)))
    image = point.image(fibres.value - light.zero)
    shining = np.clip(np.nan_to_num(image), 0.0, None)
    model = np.clip(np.nan_to_num(seg.median_filtered(image, seg.LARGE_RADIUS_PSF * point.fwhm)), 0.0, None)
    found = point.detect((lambda x, y: all(arm(x, y) for arm in arms)) if len(arms) == 2 else None)
    held = {int(labels[y, x]) for x, y, *_rest in found}        # a source confirmed by the arms keeps its region too
    keep = [k for k in range(1, n + 1) if (second[labels == k].max() >= light.second or k in held)
            and model[labels == k].sum() >= SMOOTH_SHARE * shining[labels == k].sum()]
    smooth = np.isin(labels, keep)
    light_labels = labels
    _amplitudes, snr, _second = point.statistic()
    around, _n = ndimage.label((snr >= point.threshold) & outline, structure=np.ones((3, 3)))
    region = smooth | np.isin(around, [around[y, x] for x, y, *_rest in found if around[y, x]])
    yy, xx = np.indices(fibres.shape)

    def beam_disc(x, y):
        return (np.hypot(xx - x, yy - y) <= 0.5 * point.fwhm) & outline

    for x, y, *_rest in found:
        region |= beam_disc(x, y)
    for k in keep:          # nothing is smaller than the beam
        here = light_labels == k
        if here.sum() < np.pi * (0.5 * point.fwhm) ** 2:
            y, x = np.unravel_index(int(np.argmax(np.where(here, first, -np.inf))), here.shape)
            region |= beam_disc(x, y)
    region &= footprint
    labels, n = ndimage.label(region, structure=np.ones((3, 3)))
    for k in range(1, n + 1):       # a scrap cut off by the edge, smaller than half a beam and with no source
        here = labels == k
        if here.sum() < 0.5 * np.pi * (0.5 * point.fwhm) ** 2 and not any(here[f[1], f[0]] for f in found):
            region &= ~here
    labels, n = ndimage.label(region, structure=np.ones((3, 3)))
    edge = outline & ~ndimage.binary_erosion(outline)
    margin = aps_ifu_exclusion.margin_arcsec(fibres.seeing)
    rows, areas = [], []
    for k in range(1, n + 1):
        here = labels == k
        inside = sorted((f for f in found if here[f[1], f[0]]), key=lambda f: -f[2])
        x, y = _refine(snr, inside[0][0], inside[0][1]) if inside else _position(here, image)
        if not here[int(round(y)), int(round(x))]:
            x, y = _position(here, image)
        rows.append(_object(here, x, y, image, px))
        apart = [f for f in inside[1:] if np.hypot(f[0] - inside[0][0], f[1] - inside[0][1]) >= point.fwhm]
        centre = None               # of the smooth light: where the middle of a galaxy is
        if (here & smooth).any():
            cy, cx = np.unravel_index(int(np.argmax(np.where(here & smooth, model, -np.inf))), here.shape)
            centre = (int(cx), int(cy))
        areas.append(dict(region=here, rule="parent", truncated=bool((here & edge).any()), parent=-1,
                          blend=bool(apart), smooth=centre is not None, centre=centre, margin=margin, peaks=inside))
    info = dict(psf_arcsec=round(float(point.fwhm * px), 3), margin_arcsec=round(float(margin), 3),
                threshold=round(float(point.threshold), 3), second_limit=float(point.second),
                threshold_light=round(float(light.threshold), 3), second_limit_light=float(light.second),
                n_parents=len(areas), n_peaks=len(found), n_blend=sum(a["blend"] for a in areas),
                snr50=point.depth["snr50"], snr90=point.depth["snr90"])
    return _objects(rows), np.where(region, labels, 0).astype(np.int32), areas, info


# ---------------------------------------------------------------- step 5: the arm test and children
class ArmTest:
    """whether a source shows in one arm: a peak of the S/N over a local plane in that arm close to it (the wing of a
    neighbour is no peak), at the value that ARM_PASS of the places of the noise images of the arm reach, THRESHOLD_FLOOR
    or more"""

    def __init__(self, fibres):
        noise, _record = clean(fibres)
        detector = Detector(fibres, noise, exposures=False, choose=False)
        yy, xx = np.mgrid[-4:5, -4:5]
        disc = np.hypot(xx, yy) <= max(ARM_REACH * detector.fwhm, 1.0)

        def reached(values):
            snr = detector._amplitudes(values)[0] / detector.scatter[0]
            top = np.where(snr >= ndimage.maximum_filter(snr, size=3), snr, -np.inf)
            return ndimage.maximum_filter(top, footprint=disc, mode="constant", cval=-np.inf)

        self.map = reached(fibres.value)
        noise_places = np.concatenate([reached(v)[detector.inner] for v in detector.nulls])
        noise_places = np.nan_to_num(noise_places, neginf=-1e9)
        self.limit = max(float(np.quantile(noise_places, 1.0 - ARM_PASS)), THRESHOLD_FLOOR)

    def __call__(self, x, y):
        return bool(self.map[y, x] >= self.limit)


def _dips(image, a, b):
    """whether the light falls below that at `b` somewhere on the line from `b` to `a`: a peak of its own, not a
    place on the slope of the light round `a`"""
    steps = int(2 * np.hypot(b[0] - a[0], b[1] - a[1])) + 2
    xs = np.clip(np.round(np.linspace(b[0], a[0], steps)).astype(int), 0, image.shape[1] - 1)
    ys = np.clip(np.round(np.linspace(b[1], a[1], steps)).astype(int), 0, image.shape[0] - 1)
    along = image[ys, xs]
    return bool(np.nanmin(along) < along[0])


def children(point, objects, segmap, areas, arms, stars=()):
    """step 5: (objects, segmap, areas) with a patch of its own for every secure source inside a parent; the parents
    keep every pixel (children only add).

    A source is secure when it passes the arm test of every arm, is one FWHM or more from a secure brighter one, and
    the light dips between the two (a source found on a slope, which a plane does not fit, shows no dip).
    In a parent without smooth light (its light is in small sources), or in a star cluster (CROWD_STARS catalogued
    stars or more and CROWD_DENSITY per beam area; `stars`: their (x, y)), every secure source gets a child when there
    are two or more. In a galaxy (smooth light otherwise) only a compact secure source does (its light above the light
    round it is no wider than COMPACT_WIDTH beams): a star or a knot on it, and not its middle. A parent with a source
    that has no patch of its own is marked as a possible blend."""
    image = point.image(point.fibres.value)
    yy, xx = np.indices(point.fibres.shape)
    snr = point.statistic()[1]
    rows = [{name: objects[name][i] for name in objects.dtype.names} for i in range(len(objects))]
    new_areas = [dict(area) for area in areas]
    segmap = segmap.copy()
    for k, area in enumerate(areas):
        secure = []
        for source in area["peaks"]:                # brightest first
            x, y = source[0], source[1]
            if len(arms) == 2 and all(arm(x, y) for arm in arms) and \
                    all(np.hypot(x - a[0], y - a[1]) >= point.fwhm and _dips(image, a, source) for a in secure):
                secure.append(source)
        region = area["region"]
        held = sum(bool(0 <= round(y) < region.shape[0] and 0 <= round(x) < region.shape[1]
                        and region[int(round(y)), int(round(x))]) for x, y in stars)
        beam_area = np.pi * (0.5 * point.fwhm) ** 2
        galaxy = area["smooth"] and not (held >= CROWD_STARS and held * beam_area >= CROWD_DENSITY * region.sum())

        def disc_of(source):
            return (np.hypot(xx - source[0], yy - source[1]) <= 0.5 * point.fwhm) & region

        if galaxy:
            own = [a for a in secure if np.hypot(a[0] - area["centre"][0], a[1] - area["centre"][1]) >= point.fwhm
                   and aps_ifu_exclusion.light_width(image, a[0], a[1], disc_of(a), point.fwhm)
                   <= aps_ifu_exclusion.COMPACT_WIDTH * point.fwhm]
        else:
            own = secure if len(secure) >= 2 else []
        if not own:
            continue
        for source in own:
            disc = disc_of(source)
            x, y = _refine(snr, source[0], source[1])
            rows.append(_object(disc, x, y, image, point.fibres.pixscale))
            new_areas.append(dict(region=disc, rule="child", truncated=area["truncated"], parent=k, blend=False,
                                  margin=area["margin"], peaks=[source]))
            segmap[disc] = len(rows)
        left = [p for p in area["peaks"] if p not in own]
        if galaxy:              # its middle is the parent itself
            left = [p for p in left if np.hypot(p[0] - area["centre"][0], p[1] - area["centre"][1]) >= point.fwhm]
        new_areas[k]["blend"] = bool(left)
    return _objects(rows), segmap, new_areas


def fill_holes(fibres, holes):
    """give every fibre inside a disc of `holes` [(x, y, radius) pixels] the value of a plane fitted, without its
    brightest and faintest tenth, to the fibres of its exposure in the ring round the disc (a star that is excluded:
    aps_ifu_starmask); the values are used to detect and to size, never in a spectrum"""
    ring_width = 2.0 * 2.0 * fibres.radius
    original = fibres.value.copy()
    covered = np.zeros(len(original), bool)
    for x, y, radius in holes:
        covered |= np.hypot(fibres.x - x, fibres.y - y) <= radius
    for x, y, radius in holes:
        distance = np.hypot(fibres.x - x, fibres.y - y)
        for k in np.unique(fibres.exposure):
            inside = (distance <= radius) & (fibres.exposure == k)
            ring = (distance <= radius + ring_width) & (fibres.exposure == k) & ~covered
            if not inside.any() or ring.sum() < 3:
                continue
            low, high = np.percentile(original[ring], [10, 90])
            use = ring & (original >= low) & (original <= high)
            if use.sum() < 3:
                use = ring
            design = np.column_stack([np.ones(use.sum()), fibres.x[use] - x, fibres.y[use] - y])
            c = np.linalg.lstsq(design, original[use], rcond=None)[0]
            # a disc at the edge of the field has a ring on one side only: the plane must not run away from its values
            fibres.value[inside] = np.clip(c[0] + c[1] * (fibres.x[inside] - x) + c[2] * (fibres.y[inside] - y),
                                           original[use].min(), original[use].max())


def segment(infiles, with_children=False, stars=(), holes=(), **apsob_flags):
    """the patches of a field from the fibres of its single exposures: (objects, segmap, areas, info).

    The two detections (a point source over a plane; light without the plane) share the false rate. An mIFU bundle is
    not segmented (one patch per bundle): nothing is returned for it but an empty map."""
    if aps_cube_corrections.ifu_mode(fits.getheader(infiles[0])) == "MIFU":
        shape, _header = aps_ifu_collapse.cube_grid(infiles)
        return _objects([]), np.zeros(shape, np.int32), [], dict(psf_arcsec=None, mifu=True)
    views = [(None, None)] + ([(None, 0), (None, 1)] if len(infiles) > 1 else [])
    loaded = [load_fibres(infiles, **apsob_flags)] if len(views) == 1 else load_views(infiles, views, **apsob_flags)
    for one in loaded:
        fill_holes(one, holes)
    fibres = loaded[0]
    noise, record = clean(fibres)
    point = Detector(fibres, noise, false=0.5 * FALSE_PER_IMAGE)
    light = Detector(fibres, noise, false=0.5 * FALSE_PER_IMAGE, plane=False)
    arms = [ArmTest(f) for f in loaded[1:]]
    objects, segmap, areas, info = parents(point, light, arms)
    if with_children:
        if len(arms) < 2:
            print("WARNING: one arm only: no arm test, so no children")
        else:
            n = len(areas)
            objects, segmap, areas = children(point, objects, segmap, areas, arms, stars)
            info.update(n_children=len(areas) - n, n_blend=sum(a["blend"] for a in areas))
    info.update(exposures=record["exposures"], bad_fibres=record["bad_fibres"], f=record["f"])
    return objects, segmap, areas, info


def source_table(detector, record):
    """the sources of a Detector as a table; the noise record and the thresholds in its header"""
    found = detector.detect()
    wcs = WCS(detector.fibres.header).celestial
    x = np.array([f[0] for f in found], float)
    y = np.array([f[1] for f in found], float)
    ra, dec = wcs.all_pix2world(x, y, 0) if len(found) else (x, y)
    table = Table()
    table["id"] = np.arange(1, len(found) + 1)
    table["x"], table["y"] = x, y
    table["RA_icrs"], table["DEC_icrs"] = np.asarray(ra, float), np.asarray(dec, float)
    table["SNR"] = np.array([f[2] for f in found], float)
    table["SNR_WITHOUT_BEST"] = np.array([f[3] for f in found], float)
    table["PEAK"] = np.array([f[4] for f in found], float)
    table.meta.update(THRESH=round(detector.threshold, 3), THRESH2=detector.second, FALSE=FALSE_PER_IMAGE,
                      NULLS=len(detector.nulls), NEXP=record["exposures"], NBAD=record["bad_fibres"],
                      FNOISE=record["f"], CLIGHT=record["c"], SNR50=detector.depth["snr50"],
                      SNR90=detector.depth["snr90"], FOUND=round(detector.completeness, 3))
    return table


def run(infiles, outpath, headname, beam=False, **apsob_flags):
    """step 1 of a field, and with `beam` steps 2 and 3: the noise record goes into <head>_seg2d_summary.json (key
    fibre_noise), the sources into <head>_beam_sources.fits beside the patch tables, which are not touched. An mIFU
    bundle is left alone (one patch per bundle): returns None."""
    if aps_cube_corrections.ifu_mode(fits.getheader(infiles[0])) == "MIFU":
        print("INFO: fibre noise and point sources are not measured on an mIFU bundle")
        return None
    fibres = load_fibres(infiles, **apsob_flags)
    noise, record = clean(fibres)
    if beam:
        detector = Detector(fibres, noise)
        table = source_table(detector, record)
        path = Path(outpath) / (headname + SUFFIX)
        fits.table_to_hdu(table).writeto(path, overwrite=True, checksum=True)
        record.update(threshold=table.meta["THRESH"], second_limit=detector.second, sources=len(table),
                      snr50=detector.depth["snr50"], snr90=detector.depth["snr90"])
        print("INFO: point sources over a local plane: %d above %.2f (without the best exposure %.1f), written to %s"
              % (len(table), detector.threshold, detector.second, path.name))
    summary_path = Path(outpath) / (headname + "_seg2d_summary.json")
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    summary["fibre_noise"] = record
    summary_path.write_text(json.dumps(summary, indent=1, sort_keys=True))
    print("INFO: fibre noise: %d bad fibres of %d left out, f = %s, %d exposures"
          % (record["bad_fibres"], record["fibres"], record["f"], record["exposures"]))
    return record
