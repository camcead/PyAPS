"""Sources of a LIFU field from the fibres of its single exposures (seg2d_region = contrast; doc/aps_ifu_contrast.md).

For DETECTION only: no spectrum and no measured flux is changed. SEP finds the pixels; what differs from one SEP pass
over the white image is what SEP is given:

* the image it searches is the local contrast at four scales (half, one, two and four beams; the beam is the fibre and
  the seeing), so that the light of a galaxy under a knot is not its background noise and not its threshold either;
* the unit of that image is its noise, measured from each fibre minus the fibres of the OTHER exposures at the same
  place, put on the grid with the weights of the cube and sent through the same filter;
* the height a source needs is the one that noise fields exceed FALSE times per field and scale.

A second pass (``cold``) finds extended light above the sky of the dedicated sky fibres. The emission lines
(aps_ifu_linesearch) go through the same two passes. ``assemble`` makes one list: a whole object is one patch, the
sources in its light are its children, linked by position only.

Lengths are pixels of the cube grid unless a name says arcsec. References: undecimated wavelets, Starck et al. 2007
(IEEE TIP 16, 297); two passes, Rix et al. 2004 (ApJS 152, 163) and Barden et al. 2012 (MNRAS 422, 449); significance
of a split by the depth of the saddle, Rosolowsky et al. 2008 (ApJ 679, 1338) and Sousbie 2011 (MNRAS 414, 350).
"""
import heapq
import traceback

import numpy as np
import sep
from astropy import wcs as astropy_wcs
from astropy.io import fits
from scipy import ndimage, optimize, signal, sparse
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree
from scipy.stats import norm
from scipy.stats import t as student

from PyAPS import aps_constants, aps_cube_corrections, aps_ifu_beam, aps_ifu_collapse, aps_ifu_expscale
from PyAPS import aps_ifu_noise, aps_ifu_positions, aps_ifu_segment, aps_ifu_slit, aps_ifu_spaxel_contrib, aps_ifu_starfit
from PyAPS import aps_ifu_threads

FALSE = 0.05            # false sources allowed per field and scale
LEVEL = 2.0             # sigma: outline of a region, and what the other exposures must show of a source
NSCALE = 4              # half, one, two and four beams
LIMIT = 4.0             # sigma: about what the noise fields give as threshold; only for the tail of the sky level's error
NNULL = 200             # noise fields: 10 of their peaks lie above the threshold (FALSE * NNULL)
NNULL_FIRST = 60        # the same while the noise shape is still being cleaned of sources
SIGMA = 2.3548          # FWHM / sigma of a Gaussian
SLIT_NEAR = 20          # slit places: fibres further apart than this do not share a slit residual
SLIT_WINDOW = 8         # half width of the window along the slit
PIXSTACK, SUBOBJECTS = 3000000, 8192
GALAXY_HEIGHT, GALAXY_DIP = 0.3, 3.0        # a second galaxy in the light of an object: this part of the height of the nucleus, and this many
                        # times the light between the two (knots of a galaxy stand on its light)
NEAR_BEAMS = 3.0        # a source that shows a line of an object belongs to it up to this many beams from its outline
SPIKE, SPIKE_TOP = 5.0, 30.0    # sigma: a channel of a cosmic ray, and what its highest one has at least


class Field:
    """fibres of all exposures: x, y (0-based pixels), e (exposure), fid (place on the slit), v (white light), use;
    W (pixel x fibre weights of the cube), shape, pixscale, diameter, seeing (arcsec), fwhm (beam, pixels), sky (dict
    x, y, fid, e, v of the dedicated sky fibres), arms [(wave, flux, good)], sky_arms, wave weights"""

    def copy(self, **changes):
        new = Field()
        new.__dict__.update(self.__dict__)
        new.__dict__.update(changes)
        return new


# ---------------------------------------------------------------- reading
def load_field(infiles, holes=(), spectra=True, **apsob_flags):
    """Field of the cube(s) `infiles`, read through APSOB; `holes`: (x, y, radius) pixels of excluded stars, whose
    fibres get the light round them"""
    infiles = [str(f) for f in infiles]
    shape, _header = aps_ifu_collapse.cube_grid(infiles)
    scaled = aps_ifu_expscale.exposure_scale(infiles, **apsob_flags)
    reference = aps_cube_corrections.reference_cube(infiles)
    grid = fits.getheader(reference, 1)
    wcs = astropy_wcs.WCS(grid).celestial
    pair = aps_ifu_positions.cube_pair(infiles)
    order = sorted(infiles, key=lambda f: float(fits.getheader(f, 1).get("CRVAL3", 0.0)))
    seeing = [float(np.nan_to_num(float(fits.getheader(f, 0).get(k) or 0))) for f in infiles
              for k in ("SEEINGB", "SEEINGE")]
    F = Field()
    F.shape, F.infiles, F.arms, F.sky_arms = shape, infiles, [], []
    F.ends = aps_ifu_collapse.arm_ends(order)
    F.pixscale = float(np.sqrt(aps_cube_corrections.spaxel_area_arcsec2(grid)))
    F.diameter = aps_constants.WEAVE_FIBRE_DIAMETER_ARCSEC["LIFU"]
    good_seeing = [s for s in seeing if 0 < s < 10]
    F.seeing = float(np.median(good_seeing)) if good_seeing else 1.0
    F.fwhm = float(np.hypot(F.diameter, F.seeing)) / F.pixscale
    per_arm = []
    for a, cube in enumerate(order):
        gains = scaled["gain"][a] if a < len(scaled["gain"]) else []
        parts = []
        for e, group in enumerate(aps_ifu_noise.exposure_groups([cube])):
            arms, _ids, (ra, dec, use) = aps_ifu_collapse.load_arms(
                group[:1], fibres=True, pair=pair, **aps_ifu_collapse.flags_for(group[:1], infiles, apsob_flags))
            wave, flux, ivar = arms[0]
            _ra, _dec, place = aps_ifu_spaxel_contrib.match_fibres([group[0]], ra, dec, pair=pair)
            good = (ivar > 0) & np.isfinite(flux)
            gain = gains[e] if len(gains) > e and scaled["applied"][a][e] else 1.0
            on = np.isfinite(ra) & np.isfinite(dec)
            x, y = wcs.all_world2pix(np.where(on, ra, 0.0), np.where(on, dec, 0.0), 0)
            array = aps_ifu_noise.on_array(ra, dec, use)
            inside = on & array & (x > -1) & (y > -1) & (x < shape[1]) & (y < shape[0])
            parts.append(dict(x=x, y=y, place=place, flux=np.where(good, flux, 0).astype("f4") / np.float32(gain),
                              good=good, inside=inside, sky=on & (use == "S") & ~array, ivar=ivar))
        if not parts:
            raise RuntimeError("no single exposures behind %s" % cube)
        weight, _w = aps_ifu_collapse.channel_weights(np.concatenate([p["flux"] for p in parts]),
                                                      np.concatenate([p["ivar"] for p in parts]), wave, "common")
        per_arm.append((wave, parts, weight))
    counts = {len(parts) for _w, parts, _c in per_arm}
    if len(counts) > 1:
        raise RuntimeError("the arms have different numbers of exposures")
    keep, dark = [], []
    for e in range(counts.pop()):       # the same fibres in both arms: matched by their place on the slit
        first = per_arm[0][1][e]
        rows, sky_rows = [np.arange(len(first["x"]))], [np.arange(len(first["x"]))]
        for _wave, parts, _c in per_arm[1:]:
            index = {int(p): i for i, p in enumerate(parts[e]["place"]) if p >= 0}
            rows.append(np.array([index.get(int(p), -1) for p in first["place"]]))
        rows = np.array(rows)
        there = (rows >= 0).all(0) & (first["place"] >= 0)
        keep.append(rows[:, there & first["inside"]])
        dark.append(rows[:, there & first["sky"]])
    top = [parts for _wave, parts, _c in per_arm]
    F.x, F.y, F.fid = (np.concatenate([top[0][e][k][keep[e][0]] for e in range(len(keep))])
                       for k in ("x", "y", "place"))
    F.e = np.concatenate([np.full(k.shape[1], e) for e, k in enumerate(keep)])
    sky = {name: np.concatenate([top[0][e][k][dark[e][0]] for e in range(len(dark))])
           for name, k in (("x", "x"), ("y", "y"), ("fid", "place"))}
    sky["e"] = np.concatenate([np.full(k.shape[1], e) for e, k in enumerate(dark)])
    F.use = np.ones(len(F.x), bool)
    total = share = sky_total = sky_share = 0.0
    F.spikes = 0
    for a, (wave, parts, weight) in enumerate(per_arm):
        flux, good, sky_flux, sky_good = (
            np.concatenate([parts[e][k][rows[e][a]] for e in range(len(rows))])
            for k, rows in (("flux", keep), ("good", keep), ("flux", dark), ("good", dark)))
        struck = spikes(F, flux, good)
        F.spikes += int(ndimage.label(struck, np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]]))[1])
        flux, good = np.where(struck, 0, flux), good & ~struck
        total, share = total + flux @ weight, share + good @ weight
        sky_total, sky_share = sky_total + sky_flux @ weight, sky_share + sky_good @ weight
        if spectra:
            F.arms.append((wave, flux, good))
            F.sky_arms.append((wave, sky_flux, sky_good))
    F.v = total / np.maximum(share, 1e-30)
    F.use = (share > 0.5 * share.max()) & np.isfinite(F.v)
    sky["v"] = np.where(sky_share > 0, sky_total / np.maximum(sky_share, 1e-30), np.nan)
    F.sky = {k: v[np.isfinite(sky["v"])] for k, v in sky.items()}
    F.sky_rows = np.isfinite(sky["v"])
    F.W = sparse.csr_matrix(aps_cube_corrections.cps_weight_matrix(
        F.x + 1, F.y + 1, shape[1], shape[0], 0.5 * F.diameter / F.pixscale, scaled["weights"] or None)).astype("f4")
    to_light_frame(F)
    fill_stars(F, holes)
    return F


def to_light_frame(F):
    """the pixel where the cube shows the light of a fibre is not where the header places it (CPS drops fractions of a
    pixel: aps_cube_corrections): x and y move to the weighted middle of the pixels a fibre feeds"""
    W = F.W.tocsc().astype("f8")
    total = np.asarray(W.sum(0)).ravel()
    lines, columns = np.indices(F.shape)
    whole = total > 0.95 * np.median(total)
    for name, at in (("x", columns), ("y", lines)):
        middle = np.asarray(W.T @ at.ravel()).ravel() / np.maximum(total, 1e-9)
        setattr(F, name, getattr(F, name) + float(np.median((middle - getattr(F, name))[whole])))


def overlaps(F):
    """sparse matrix: share of the area that two good fibres of different exposures have in common"""
    places = np.column_stack([F.x, F.y])
    reach = F.diameter / F.pixscale
    pairs = cKDTree(places).query_pairs(reach * 0.999, output_type="ndarray")
    i, j = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
    keep = (F.e[i] != F.e[j]) & F.use[i] & F.use[j]
    i, j = i[keep], j[keep]
    d = np.hypot(*(places[i] - places[j]).T) / reach
    return sparse.csr_matrix(((np.arccos(d) - d * np.sqrt(1 - d * d)) * 2 / np.pi, (i, j)), shape=(len(places),) * 2)


def spikes(F, flux, good):
    """channels (fibre x channel) that hold a cosmic ray: light far above the continuum of a fibre of which the fibres of the OTHER
    exposures at the same place see nothing. A source on the sky, also one that shines in a single emission line, gives them light wherever in
    the fibre it sits (`point_source`): only when half of the least they can get is missing by SPIKE sigma, the channels go. What is
    too faint for this test is too faint to matter in the sum over the channels"""
    A, out, block = overlaps(F), np.zeros(flux.shape, bool), 50
    n = flux.shape[1] // block * block
    level = np.median(np.where(good, flux, 0)[:, :n].reshape(len(flux), -1, block), 2)
    rest = np.where(good, flux - level[:, np.minimum(np.arange(flux.shape[1]) // block, level.shape[1] - 1)], 0)
    noise = np.maximum(1.4826 * np.median(np.abs(rest), 1), 1e-30)[:, None]
    noise = noise * np.maximum(1.4826 * np.median(np.abs(rest / noise)[F.use], 0), 1.0)         # a sky line is a noisy channel
    top = rest > SPIKE_TOP * noise
    profile, radius = point_source(F), 0.5 * F.diameter / F.pixscale
    ring = np.exp(1j * np.arange(8) * np.pi / 4)
    places = np.r_[0, 0.45 * radius * ring, 0.9 * radius * ring]        # in the fibre
    for i in np.flatnonzero(top.any(1) & F.use):
        others = A.indices[A.indptr[i]:A.indptr[i + 1]]
        if not len(others):
            continue                                # nothing looked there: not known
        x, y = F.x[i] + places.real, F.y[i] + places.imag
        share = fibre_response(F, profile, F.x[others][:, None] - x, F.y[others][:, None] - y).max(0)
        share = 0.5 * float((share / fibre_response(F, profile, -places.real, -places.imag)).min())
        run = ndimage.label(rest[i] > SPIKE * noise[i])[0]
        for k in np.unique(run[top[i]]):
            c = np.flatnonzero(run == k)
            peak = c[np.argmax(rest[i, c])]
            near = slice(max(peak - 2, 0), peak + 3)
            if (rest[others, near] + SPIKE * noise[others, near]).max() < share * rest[i, peak]:
                out[i, max(c[0] - 1, 0):c[-1] + 2] = True
    return out & good


def fill_stars(F, holes):
    """fibres inside the disc of an excluded star get the light round it, and hold no line"""
    F.star = np.zeros(len(F.x), bool)
    if not len(holes):
        return
    one = Field()
    one.value, one.x, one.y, one.exposure, one.radius = F.v.copy(), F.x, F.y, F.e, 0.5 * F.diameter / F.pixscale
    aps_ifu_beam.fill_holes(one, holes)
    F.v = one.value
    for x, y, radius in holes:
        F.star |= np.hypot(F.x - x, F.y - y) <= radius


# ---------------------------------------------------------------- images
def blur(image, s):
    return ndimage.gaussian_filter(np.asarray(image, "f8"), s, mode="constant", truncate=4)


def smooth(image, s, ok=None):
    """Gaussian mean over the pixels with data"""
    ok = np.isfinite(image) if ok is None else ok
    return np.where(ok, blur(np.where(ok, image, 0), s) / np.maximum(blur(ok, s), 1e-6), np.nan)


def mad(a):
    a = a[np.isfinite(a)]
    return 1.4826 * np.median(np.abs(a - np.median(a)))


def on_pixels(F, v, use=None):
    """fibre values on the grid, weighted as CPS weights them: the mean of the flux densities"""
    use = F.use if use is None else use
    top = np.asarray(F.W @ np.where(use, v, 0)).ravel()
    down = np.asarray(F.W @ use.astype("f8")).ravel()
    return np.where(down > 0, top / np.where(down > 0, down, 1), np.nan).reshape(F.shape)


def sky_image(F, v, use=None):
    """on_pixels without the steps of the fibres: a fibre value is the light at the fibre, so on a slope the plain image
    has a ripple with the pattern of the array. The light smoothed over two beams (wider than a compact source, which
    would get a dark ring) is taken off each fibre at its place and put back at every pixel"""
    plain = on_pixels(F, v, use)
    ok = np.isfinite(plain)
    model = np.where(ok, smooth(plain, 2 * F.fwhm / SIGMA), 0)
    share = ndimage.map_coordinates(ok.astype(float), [F.y, F.x], order=1)
    at_fibre = ndimage.map_coordinates(model, [F.y, F.x], order=1) / np.maximum(share, 0.1)
    return on_pixels(F, v - at_fibre, use) + np.where(ok, model, np.nan)


def scales(F):
    s = F.fwhm / SIGMA
    return [s * 2.0 ** (k - 1) for k in range(NSCALE + 1)]


def contrast(k, s, ok):
    """filter: the mean over scale k minus the mean over twice that"""
    def through(image):
        return np.nan_to_num(smooth(image, s[k], ok) - smooth(image, s[k + 1], ok))
    return through


# ---------------------------------------------------------------- noise
def other_exposures(F, v):
    """each fibre minus the overlap-weighted mean of the fibres of the other exposures, divided by
    sqrt(1 + sum of the squared weights); NaN where no other exposure looked. The weights stay in F.A"""
    A = overlaps(F)
    total = np.asarray(A.sum(1)).ravel()
    A = sparse.diags(1 / np.where(total > 0, total, 1)) @ A
    F.A = A.tocsr()
    square = np.asarray(A.multiply(A).sum(1)).ravel()
    out = (v - A @ np.where(F.use, v, 0)) / np.sqrt(1 + square)
    out[(total <= 0) | ~F.use] = np.nan
    return out


def light_maps(F):
    """per fibre: the median light within two beams (no compact source in it), its gradient, and the gradient of the
    image made from the other exposures (a fibre's own noise must not look like a gradient at its place)"""
    places, u = np.column_stack([F.x, F.y]), np.flatnonzero(F.use)
    near = cKDTree(places[u]).query_ball_point(places, 2 * F.fwhm)
    light = np.array([np.median(F.v[u[q]]) if len(q) else 0.0 for q in near])
    s = F.fwhm / SIGMA

    def gradient(image):
        ok = np.isfinite(image)
        gy, gx = np.gradient(blur(np.where(ok, image, 0), s) / np.maximum(blur(ok, s), 1e-3))
        return ndimage.map_coordinates(np.nan_to_num(np.hypot(gy, gx)), [F.y, F.x], order=1)

    steep, exposures = np.zeros(len(F.v)), np.unique(F.e)
    for e in exposures:
        m = F.e == e
        steep[m] = gradient(on_pixels(F, F.v, F.use & ~m if len(exposures) > 1 else None))[m]
    return light, gradient(on_pixels(F, light)), steep


def noise_law(F, d, light, steep):
    """(s0, c, h) of sigma^2 = s0^2 + (c light)^2 + (h gradient)^2 for the residuals d. s0: robust scatter of the 40 %
    with the least light round them; c (calibration) and h (sampling, pixels): maximum likelihood with exponential
    tails, so that outliers do not decide"""
    ok = np.isfinite(d) & F.use & np.isfinite(steep) & ~F.star
    s0 = mad(d[ok & (light <= np.percentile(light[ok], 40))])
    size, lit, slope = np.abs(d[ok]), np.maximum(light[ok], 0), steep[ok]

    def cost(p):
        s = np.sqrt(s0 ** 2 + (p[0] * lit) ** 2 + (p[1] * slope) ** 2)
        return np.sum(np.log(s) + 1.0277 * size / s)          # ln 2 / 0.6745: the scale is a robust sigma

    best = min((optimize.minimize(cost, p, method="Nelder-Mead") for p in ((.02, .1), (.1, 1.), (.0, .5))),
               key=lambda r: r.fun).x
    return s0, abs(best[0]), abs(best[1])


def fibre_factor(F, z, reach=3):
    """how much noisier than the law a fibre is: robust scatter of z over all exposures of the fibres within `reach`
    places on the slit. A median, so a source in a few of them does not matter; 1 unless the excess is significant"""
    order = [np.flatnonzero(F.fid == k) for k in range(int(F.fid.max()) + 1)]
    out = np.ones(len(order))
    for k in range(len(order)):
        q = z[np.concatenate(order[max(k - reach, 0):k + reach + 1])]
        q = q[np.isfinite(q)]
        if len(q) >= 10:
            out[k] = 1.4826 * np.median(np.abs(q))
    error = 1.17 / np.sqrt(len(np.unique(F.e)) * (2 * reach + 1))         # of a robust scatter of that many values
    return np.where(out > 1 + 2 * error, out, 1.0)[F.fid]


def take_off_slit(F):
    """(the field without the light that belongs to the slit, aps_ifu_slit; what was taken)"""
    light, _slope, steep = light_maps(F)
    noise = noise_law(F, other_exposures(F, F.v), light, steep)[0]
    v, dark, info = aps_ifu_slit.slit_light(F, sky_level(F)[0], noise, steep)
    return F.copy(v=F.v - v, sky=dict(F.sky, v=F.sky["v"] - dark), ripple=None), info


def lone_fibres(F, d, sigma, dark, light):
    """fibres that differ from the other exposures by more than one fibre of a good field would, and that no source
    explains: without that exposure (or that fibre) a point source fitted there does not stand at LEVEL. Cosmic rays,
    dead or badly calibrated fibres"""
    z = np.nan_to_num(d / sigma)
    limit = norm.isf(0.5 / max(F.use.sum(), 1))
    profile, tree = point_source(F), cKDTree(np.column_stack([F.x, F.y]))
    bad = np.zeros(len(z), bool)
    for i in np.flatnonzero((np.abs(z) > limit) & F.use):
        if z[i] < 0:                # beside a star the other exposures are bright: only a true dip counts
            bad[i] = F.v[i] - light[i] < -limit * sigma[i]
        else:
            bad[i] = lowest_snr(F, F.v - light, dark, F.x[i], F.y[i], profile, tree) <= LEVEL
    return bad


class Noise:
    """noise fields of one detection image: fibre noise with a random sign and the measured (heavy) tails, put on the
    grid with the weights of the cube; ``through`` sends them through the filter of the image. `not_noise`: fibres
    that see a source and do not tell the shape of the noise"""

    def __init__(self, F, n=NNULL, seed=1, not_noise=None):
        self.F, self.seed = F, seed
        extra = getattr(F, "extra", None)
        extra = 0.0 if extra is None else extra
        d = other_exposures(F, F.v)
        light, slope, steep = light_maps(F)
        s0, c, h = self.law = noise_law(F, d, light, steep)
        self.floor, self.c = s0, c
        lit = np.maximum(light, 0)
        # what is there without the source, and with the light of the sources (for neighbours and splits)
        self.sigma = np.sqrt(s0 ** 2 + (c * lit) ** 2 + (h * slope) ** 2 + extra ** 2)
        self.sigma_lit = np.sqrt(s0 ** 2 + (c * np.maximum(F.v, lit)) ** 2 + (h * steep) ** 2 + extra ** 2)
        factor = fibre_factor(F, d / self.sigma_lit)
        self.sigma, self.sigma_lit = self.sigma * factor, self.sigma_lit * factor
        keep = np.isfinite(d) & (self.sigma_lit < np.sqrt(2) * s0)
        if not_noise is not None:
            keep &= ~not_noise
        if keep.sum() < 100:
            keep = np.isfinite(d)
        z = (d / self.sigma_lit)[keep]
        z = z / np.sqrt(np.mean(z ** 2)) if not mad(z) > 0 else z / mad(z)
        z = z / np.sqrt(np.mean(z ** 2))
        rng = np.random.default_rng(seed)
        self.images, self.images_lit = [], []
        for b in range(n):
            e = rng.choice(z, len(d)) * rng.choice([-1, 1], len(d))
            self.images.append(on_pixels(F, self.sigma * e).astype("f4"))
            if b < NNULL_FIRST:
                self.images_lit.append(on_pixels(F, self.sigma_lit * e).astype("f4"))
        self.ok = np.isfinite(self.images[0])
        self.cache, self.thresholds = {}, {}

    def refined(self, objects, n=NNULL):
        """the same, its shape from the fibres that see no detected source"""
        F = self.F
        mask = np.any([q["mask"] for q in objects] + [np.zeros(F.shape, bool)], 0)
        mask = ndimage.binary_dilation(mask, iterations=int(round(0.5 * F.diameter / F.pixscale)))
        return Noise(F, n=n, seed=self.seed, not_noise=mask[pixel_of(F)])

    def through(self, op, key):
        """(sigma of the filtered image without and with the light of the sources; the noise fields / the first)"""
        if key not in self.cache:
            r = np.stack(aps_ifu_threads.run(op, self.images)).astype("f4")
            s = np.where(self.ok, np.sqrt(np.mean(r ** 2, 0)), 1)
            s = np.maximum(s, 1e-3 * np.median(s[self.ok]))
            lit = np.sqrt(np.mean(np.stack(aps_ifu_threads.run(op, self.images_lit)) ** 2, 0))
            self.cache[key] = (s, np.maximum(lit, s), r / s)
        return self.cache[key]

    def threshold(self, op, key, ok):
        """the height that peaks of the noise fields exceed FALSE times per field"""
        if key not in self.thresholds:
            def tops(r):
                a = np.where(ok, r, -9)
                return a[(a == ndimage.maximum_filter(a, 3)) & (a > 2.5)]

            peaks = np.sort(np.concatenate(aps_ifu_threads.run(tops, self.through(op, key)[2])))[::-1]
            k = max(int(round(FALSE * len(self.images))), 1)
            self.thresholds[key] = float(peaks[min(k, len(peaks) - 1)]) if len(peaks) else norm.isf(1e-5)
        return self.thresholds[key]


def pixel_of(F):
    return tuple(np.clip(np.round(q).astype(int), 0, n - 1) for q, n in ((F.y, F.shape[0]), (F.x, F.shape[1])))


# ---------------------------------------------------------------- SEP and the significance of a split
def run_sep(R, ok, level, minarea, split=True):
    """segmentation map of SEP on an image in units of its noise: no background (the filter took it) and no kernel (the
    image is filtered); every deblended piece is kept here, merge_insignificant then judges them"""
    sep.set_extract_pixstack(PIXSTACK)
    sep.set_sub_object_limit(SUBOBJECTS)
    image = np.ascontiguousarray(np.where(ok, R, 0.0).astype("f8"))
    options = dict(err=1.0, mask=~ok, minarea=int(minarea), filter_kernel=None, clean=False, segmentation_map=True)
    for levels in (64, 32, 16) if split else ():
        try:
            return sep.extract(image, level, deblend_nthresh=levels, deblend_cont=0.0, **options)[1]
        except Exception as err:                     # the deblending of SEP ran out of room: fewer levels
            print("seg2d contrast: SEP with %d levels: %s" % (levels, err))
    return sep.extract(image, level, deblend_cont=1.0, **options)[1]


def merge_insignificant(R, seg, tsplit, sigma, ripple):
    """undo every split whose dip is not itself significant: the lower peak stands less than `tsplit` noise units plus
    `ripple` times the higher peak (uneven sampling of one source) above the saddle. Highest saddle first, the order in
    which the pieces join as the level is lowered"""
    n = int(seg.max())
    if n < 2:
        return seg
    index = np.arange(1, n + 1)
    peak = np.r_[-np.inf, ndimage.maximum(R, seg, index)]
    unit = np.r_[1.0, [sigma[p] for p in ndimage.maximum_position(R, seg, index)]]
    height, width = seg.shape
    saddle = {}
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        one = np.s_[:height - dy, max(0, -dx):width - max(dx, 0)]
        two = np.s_[dy:, max(0, dx):width + min(dx, 0)]
        a, b = seg[one], seg[two]
        m = (a != b) & (a > 0) & (b > 0)
        for i, j, value in zip(a[m], b[m], np.minimum(R[one][m], R[two][m])):
            key = (min(i, j), max(i, j))
            saddle[key] = max(saddle.get(key, -np.inf), value)
    parent = list(range(n + 1))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for (i, j), value in sorted(saddle.items(), key=lambda q: -q[1]):
        i, j = find(i), find(j)
        if i == j:
            continue
        low, high = (i, j) if peak[i] < peak[j] else (j, i)
        if peak[low] - value < tsplit + ripple * peak[high] * unit[high] / unit[low]:
            parent[low] = high
    return np.array([find(i) for i in range(n + 1)])[seg]


# ---------------------------------------------------------------- a point source seen by fibres
def point_source(F, step=0.1, half=9.3):
    """(image, half size, step arcsec): light a fibre gets from a point source at a distance; Moffat (beta 3) of the
    seeing times the round fibre"""
    n = int(half / step)
    y, x = np.mgrid[-n:n + 1, -n:n + 1] * step
    alpha = F.seeing / (2 * np.sqrt(2 ** (1 / 3.0) - 1))
    psf = (1 + (x * x + y * y) / alpha ** 2) ** -3.0
    m = int(0.5 * F.diameter / step) + 1
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1] * step
    disc = (np.hypot(xx, yy) <= 0.5 * F.diameter).astype(float)
    return signal.fftconvolve(psf / psf.sum(), disc, mode="same") / step ** 2, n, step


def fibre_response(F, profile, dx, dy):
    """share of a unit source in fibres that sit (dx, dy) pixels from it"""
    image, n, step = profile
    at = [n + np.asarray(d) * F.pixscale / step for d in (dy, dx)]
    return ndimage.map_coordinates(image, at, order=1, cval=0.0)


def sampling_ripple(F, c, n=60, seed=5):
    """how high, in units of its peak, a second maximum of ONE point source gets because dithered fibres sample it
    unevenly: 99th percentile over n places in this field's own fibre pattern, exposures scattered by c. Two numbers:
    the half-beam and the one-beam image"""
    rng = np.random.default_rng(seed)
    profile, s = point_source(F), scales(F)
    ok = np.isfinite(on_pixels(F, F.v))
    inner = ndimage.binary_erosion(ok, iterations=int(2 * F.fwhm))
    ys, xs = np.nonzero(inner if inner.any() else ok)
    exposure = np.unique(F.e, return_inverse=True)[1]
    second, w = [[], []], int(3 * F.fwhm)
    for i in rng.integers(len(xs), size=n):
        x, y = xs[i] + rng.uniform(-.5, .5), ys[i] + rng.uniform(-.5, .5)
        v = fibre_response(F, profile, F.x - x, F.y - y) * (1 + c * rng.standard_normal(exposure.max() + 1))[exposure]
        image = np.where(ok, sky_image(F, v), 0)
        for k in (0, 1):
            d = contrast(k, s, ok)(image)[max(ys[i] - w, 0):ys[i] + w + 1, max(xs[i] - w, 0):xs[i] + w + 1]
            d = d / max(d.max(), 1e-30)
            top, best = np.unravel_index(np.argmax(d), d.shape), 0.0
            for p in np.argwhere((d == ndimage.maximum_filter(d, 3)) & (d > 0.003) & (d < 1)):
                p, low, high = tuple(p), 0.0, d[tuple(p)]
                for _ in range(8):          # the saddle between this maximum and the source
                    middle = 0.5 * (low + high)
                    label = ndimage.label(d >= middle)[0]
                    low, high = (middle, high) if label[p] == label[top] else (low, middle)
                best = max(best, d[p] - low)
            second[k].append(best)
    return [float(np.percentile(r, 99)) for r in second]


def lowest_snr(F, r, sigma, x, y, profile, tree, fibres=False):
    """A point source near (x, y) is fitted to the fibre values r (background removed), so that where the fibres of an
    exposure happen to sit does not matter; the lowest S/N left when any one exposure is taken away, and with `fibres`
    any one physical fibre (a detector defect at one wavelength follows its fibre through the dithers)"""
    near = np.array([i for i in tree.query_ball_point([x, y], F.fwhm + 3) if F.use[i]], int)
    if len(near) < 3:
        return -np.inf
    v, var, best = r[near], sigma[near] ** 2, (0.0, 0.0, None)
    for dy in (-2, 0, 2):
        for dx in (-2, 0, 2):
            p = fibre_response(F, profile, F.x[near] - x - dx, F.y[near] - y - dy)
            q = (p ** 2).sum()
            height = (p @ v) / np.sqrt(max(q, 1e-30))
            if height > best[0]:
                best = (height, q, p)
    if best[0] <= 0:
        return -np.inf
    p, low = best[2], np.inf
    for group in (F.e[near], F.fid[near]) if fibres else (F.e[near],):
        for k in np.unique(group):
            m = group != k
            q = np.sqrt((p[m] ** 2 * var[m]).sum())
            low = min(low, (p[m] @ v[m]) / q if q > 0 else -np.inf)      # -inf: nothing else looked there
    return low


def light_round(F, x, y, tree, light):
    """per fibre the light round a place: a plane through the fibres between three quarters of a beam and two beams from it, those
    that stand out cut. The median within two beams (`light`) is too low on the slope beside a nucleus: the slope itself then looks like
    a source in every exposure. It is what is used where the fibres do not go all the way round"""
    near = np.array([i for i in tree.query_ball_point([x, y], 2 * F.fwhm) if F.use[i]], int)
    dx, dy = F.x - x, F.y - y
    ring = near[np.hypot(dx[near], dy[near]) > 0.75 * F.fwhm]
    for _ in range(3):
        if len(np.unique(np.floor(np.arctan2(dy[ring], dx[ring]) / (np.pi / 3)))) < 6:
            return light
        plane = np.linalg.lstsq(np.column_stack([np.ones(len(ring)), dx[ring], dy[ring]]), F.v[ring], rcond=None)[0]
        left = F.v[ring] - plane @ [np.ones(len(ring)), dx[ring], dy[ring]]
        ring = ring[np.abs(left - np.median(left)) <= 3 * max(mad(left), 1e-30)]
    return plane[0] + plane[1] * dx + plane[2] * dy


# ---------------------------------------------------------------- the two passes
def hot(noise, image, info=None, floor=(0.0,) * NSCALE):
    """compact sources of all scales: list of dict(x, y, sn, scale, mask); `floor`: least height per scale"""
    F, info = noise.F, {} if info is None else info
    ok, s = np.isfinite(image) & noise.ok, scales(F)
    filled = np.where(ok, image, 0.0)
    wide = smooth(image, s[-1], ok)
    faint = ok & (wide <= np.nanpercentile(wide[ok], 35))
    if getattr(F, "ripple", None) is None:
        F.ripple = sampling_ripple(F, noise.c)
    fibre_pixels = int(round(np.pi * (0.5 * F.diameter / F.pixscale) ** 2))
    profile, tree = point_source(F), cKDTree(np.column_stack([F.x, F.y]))
    light = light_maps(F)[0]
    exposures = np.unique(F.e)
    several = len(exposures) > 1
    lines, columns = np.indices(ok.shape)
    out = []
    info.update(threshold=[], structure=[], ripple=F.ripple, one_exposure=0)
    for k in range(NSCALE):
        op, ripple = contrast(k, s, ok), F.ripple[min(k, 1)]
        sigma = noise.through(op, k)[0]
        limit = noise.threshold(op, k, ok)
        R = op(filled) / sigma
        # wider than two beams, what the faint part of the field shows beyond its noise is structure of the sky
        # residual or of a large object, not a compact source
        structure = max(1.0, mad(R[faint])) if k >= 2 else 1.0
        R = R / structure
        limit = max(limit, floor[k] / structure)
        info["threshold"].append(round(limit, 2))
        info["structure"].append(round(float(structure), 2))
        seg = merge_insignificant(R, run_sep(R, ok, LEVEL, fibre_pixels), limit, sigma, ripple)
        labels = np.unique(seg[seg > 0])
        if not len(labels):
            continue
        without = []                        # wide sources: the same image without each exposure in turn
        for e in exposures if several and k >= 2 else ():
            less = sky_image(F, F.v, F.use & (F.e != e))
            seen = ok & np.isfinite(less)
            less = np.where(ok, contrast(k, s, seen)(np.where(seen, less, 0)), 0)
            without.append(less / (sigma * structure * np.sqrt(len(exposures) / (len(exposures) - 1.0))))
        reach = 2 * max(F.fwhm, SIGMA * s[k])
        n = int(reach) + 1
        around = np.hypot(*np.mgrid[-n:n + 1, -n:n + 1]) <= reach
        brightest = ndimage.maximum_filter(np.where(ok, R * sigma, 0), footprint=around) / sigma
        peaks = ndimage.maximum(R, seg, labels)
        places = ndimage.maximum_position(np.where(ok, R, -9), seg, labels)
        for label, value, (y, x) in sorted(zip(labels, peaks, places), key=lambda q: -q[1]):
            x, y = int(x), int(y)
            if value < limit:
                continue
            if brightest[y, x] > value * 1.0001 and value < limit + ripple * brightest[y, x]:
                continue                    # beside a brighter source: not above what its uneven sampling makes
            # where it is: the top of the light, not of the S/N, which leans to pixels that many fibres see
            mask = seg == label
            close = mask & (np.hypot(columns - x, lines - y) <= F.fwhm)
            y, x = (int(q) for q in np.unravel_index(np.argmax(np.where(close, R * sigma, -np.inf)), R.shape))
            if several and not (min(lowest_snr(F, F.v - level, noise.sigma, x, y, profile, tree)
                                    for level in (light, light_round(F, x, y, tree, light))) if k < 2
                                else min(r[y, x] for r in without)) > LEVEL:
                info["one_exposure"] += 1   # a cosmic ray, a satellite, a bad fibre
                continue
            inside = [i for i, q in enumerate(out) if mask[q["y"], q["x"]]]
            new = dict(x=x, y=y, sn=float(value), scale=k, mask=mask)
            if not inside:
                out.append(new)
            elif len(inside) == 1:
                old = out[inside[0]]
                if np.hypot(old["x"] - x, old["y"] - y) <= max(F.fwhm, 0.5 * SIGMA * s[k]):     # the same, seen wider
                    others = np.any([q["mask"] for i, q in enumerate(out) if i != inside[0]] + [np.zeros_like(mask)], 0)
                    old["mask"] = old["mask"] | (mask & ~others)
                else:
                    out.append(new)
            # two or more finer sources inside: their common light is the business of the cold pass
    return out


def fill_masked(image, ok, mask, s):
    """`image` with the pixels of `mask` replaced by the light round them"""
    good = ok & ~mask
    out = np.where(good, image, np.nan)
    for q in (s, 2 * s, 4 * s, 8 * s, 32 * s):
        need = ok & ~np.isfinite(out)
        if not need.any():
            break
        weight = blur(good, q)
        value = blur(np.where(good, image, 0), q)
        use = need & (weight > 0.1)
        out[use] = (value / np.maximum(weight, 1e-9))[use]
    return out


def cold(noise, image, compact, zero, info=None):
    """extended light above the sky level `zero` (value, error): compact sources filled, smoothed over two beams"""
    F = noise.F
    ok, s = np.isfinite(image) & noise.ok, 2 * F.fwhm / SIGMA

    def op(a):
        return np.nan_to_num(smooth(a, s, ok))

    sigma, limit = noise.through(op, "cold")[0], noise.threshold(op, "cold", ok)
    sources = np.any([q["mask"] for q in compact] + [np.zeros(ok.shape, bool)], 0)
    light = smooth(fill_masked(image, ok, sources, F.fwhm / SIGMA) - zero[0], s, ok)
    # what is left of a star is no noise: fibres beside each other have the same of it, and no smoothing takes it away
    left = getattr(F, "left", None)
    left = 0.0 if left is None else op(np.nan_to_num(on_pixels(F, left)))
    R = np.where(ok, light / np.sqrt(sigma ** 2 + zero[1] ** 2 + left ** 2), 0)
    area = int(np.pi * F.fwhm ** 2)                # two beams across: smaller things belong to the hot pass
    if info is not None:
        info["threshold_cold"] = round(limit, 2)
    out, seg = [], run_sep(R, ok, limit, area, split=False)
    for label in np.unique(seg[seg > 0]):
        mask = seg == label
        if (mask & ~sources).sum() < area:         # nothing left beside the wings of the compact sources
            continue
        top = np.where(mask, R, -np.inf)
        y, x = np.unravel_index(np.argmax(top), top.shape)
        out.append(dict(x=int(x), y=int(y), sn=float(top.max()), scale=NSCALE, mask=mask))
    return out


def over_subtracted(noise, image, objects, zero):
    """islands below their surroundings that no noise field reaches, after the sources are filled (the dark ring the
    filter puts round a bright source does not count), and darker than the sky and the faintest tenth of the field"""
    F = noise.F
    ok, s = np.isfinite(image) & noise.ok, scales(F)
    sources = np.any([q["mask"] for q in objects] + [np.zeros(ok.shape, bool)], 0)
    filled = np.where(ok, fill_masked(image, ok, sources, F.fwhm / SIGMA), 0)
    level = smooth(image, s[1], ok)
    error = noise.through(lambda a: np.nan_to_num(smooth(a, s[1], ok)), "beam")[0]
    dark = min(np.percentile(level[ok], 10), zero[0])
    fibre_pixels = int(round(np.pi * (0.5 * F.diameter / F.pixscale) ** 2))
    out = np.zeros(ok.shape, bool)
    for k in (0, 1):
        op = contrast(k, s, ok)
        sigma, limit = noise.through(op, k)[0], noise.threshold(op, k, ok)
        R = np.where(ok & ~sources, -op(filled) / sigma, 0)
        seg = run_sep(R, ok, LEVEL, fibre_pixels, split=False)
        for label in np.unique(seg[seg > 0]):
            mask = seg == label
            if R[mask].max() > limit and (level[mask] + limit * (error[mask] + zero[1])).min() < dark:
                out |= mask & (level < dark)
    return out


def sky_dips(noise, image, objects, extended):
    """for scales wider than a beam, the deepest dip of the empty sky in units of the noise (0 for the others). Nothing
    is darker than the sky, so a dip is residual, and residual has bumps like its dips: a wide source must stand higher.
    Sources are filled first, or their dark rings would count, and the places filled do not count"""
    F = noise.F
    ok, s, n = np.isfinite(image) & noise.ok, scales(F), int(round(F.fwhm))
    taken = np.any([q["mask"] for q in list(objects) + list(extended)] + [np.zeros(ok.shape, bool)], 0)
    near = np.hypot(*np.mgrid[-n:n + 1, -n:n + 1]) <= n
    taken = signal.fftconvolve(taken.astype(float), near.astype(float), mode="same") > 0.5
    sky, filled = ok & ~taken, np.nan_to_num(fill_masked(image, ok, taken, n / SIGMA))
    dips = [0.0] * NSCALE
    for k in range(2, NSCALE) if sky.any() else ():
        dips[k] = float(np.max(-(contrast(k, s, ok)(filled) / noise.through(contrast(k, s, ok), k)[0])[sky]))
    return dips


def detect(F, zero=(0.0, 0.0), info=None):
    """(compact sources, extended light) of the fibre values F.v: lone fibres out, noise, compact sources, noise again
    from the fibres that see none of them, compact sources again, extended light"""
    info = {} if info is None else info
    F = F.copy(use=F.use.copy(), ripple=None)
    info["lone_fibres"] = 0
    for _ in range(2):
        d = other_exposures(F, F.v)
        light, slope, steep = light_maps(F)
        s0, c, h = noise_law(F, d, light, steep)
        # without the light of a source
        extra = getattr(F, "extra", None)
        extra = 0.0 if extra is None else extra
        dark = np.sqrt(s0 ** 2 + (c * np.maximum(light, 0)) ** 2 + (h * slope) ** 2 + extra ** 2)
        sigma = np.sqrt(s0 ** 2 + (c * np.maximum(np.maximum(F.v, light), 0)) ** 2 + (h * steep) ** 2 + extra ** 2)
        bad = lone_fibres(F, d, sigma, dark, light)
        F.use &= ~bad
        info["lone_fibres"] += int(bad.sum())
        if not bad.any():
            break
    noise, image = Noise(F, n=NNULL_FIRST), sky_image(F, F.v)
    objects = hot(noise, image)
    dark = over_subtracted(noise, image, objects, zero)
    info["over_subtracted"] = int(dark.sum())
    if dark.any():                                  # no data there for the detection
        dark = ndimage.binary_dilation(dark, iterations=int(round(F.fwhm / 2)))
        F.use = F.use & ~dark[pixel_of(F)]
        image = np.where(dark, np.nan, sky_image(F, F.v))
    for n in (NNULL_FIRST, NNULL):
        noise = noise.refined(objects, n)
        objects = hot(noise, image, info)
    extended = cold(noise, image, [q for q in objects if q["scale"] < 2], zero, info)
    info["sky_dips"] = [round(v, 2) for v in sky_dips(noise, image, objects, extended)]
    if any(dip > limit * wide for dip, limit, wide in zip(info["sky_dips"], info["threshold"], info["structure"])):
        objects = hot(noise, image, info, info["sky_dips"])
        extended = cold(noise, image, [q for q in objects if q["scale"] < 2], zero, info)
    info.update(noise=noise, image=image)
    return objects, extended


# ---------------------------------------------------------------- catalogued stars
def take_off_stars(F, stars, zero=0.0, core=0):
    """aps_ifu_starfit.Stars of the catalogued stars [(x, y)] and the field without their light (None, F without any).
    The last `core` of them may be the middle of a galaxy: only those that look like the stars of the field are taken.
    What the model misses of a bright star, a few per cent of its light, joins the noise of the fibres (F.extra) and,
    with what is not known of the halos, the error of extended light (F.left)"""
    if not len(stars):
        return None, F
    law = noise_law(F, other_exposures(F, F.v), *light_maps(F)[::2])
    fit = aps_ifu_starfit.Stars(F, stars, np.full(len(F.v), law[0]), aps_ifu_starfit.smooth_level(F, 4 * F.fwhm), zero, core)
    return fit, F.copy(v=F.v - fit.model, extra=fit.doubt, left=np.hypot(fit.doubt, fit.halo), ripple=None)


def star_sources(F, fit, noise, limit, others):
    """the stars that show, as sources: height over `limit` times its error. A star has the pixels where its light can
    be seen in one beam, is brighter than the light that is left, and no other source of `others` is."""
    if fit is None:
        return []
    ok, s = noise.ok, scales(F)
    error = noise.through(lambda a: np.nan_to_num(smooth(a, s[1], ok)), "beam")[0]
    rest = np.nan_to_num(smooth(np.where(ok, on_pixels(F, F.v), np.nan), s[1], ok)) - F.zero
    taken = np.any([q["mask"] for q in others] + [np.zeros(ok.shape, bool)], 0)
    light = {k: np.nan_to_num(on_pixels(F, fit.core(F, k))) for k in np.flatnonzero(
        fit.height > limit * fit.error)}
    brightest = np.max(list(light.values()) + [np.zeros(ok.shape)], 0)
    out = []
    for k, image in light.items():
        x, y = int(round(fit.x[k])), int(round(fit.y[k]))
        if not (0 <= y < ok.shape[0] and 0 <= x < ok.shape[1]):
            continue
        mask = ok & (image > LEVEL * error) & ((image >= rest) | (not fit.free[k])) & (image >= brightest) & ~taken
        label = ndimage.label(mask)[0]
        own = np.unique(label[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2])
        mask = np.isin(label, own[own > 0])
        out.append(dict(x=x, y=y, sn=float(fit.height[k] / fit.error[k]), scale=0, mask=mask, catalogued=True))
    return out


def sky_bundles(F):
    """bundle number of every dedicated sky fibre (a few fibres side by side, far from the array)"""
    places = np.column_stack([F.sky["x"], F.sky["y"]])
    if len(places) < 2:
        return np.zeros(len(places), int)
    return fcluster(linkage(places, "single"), 20.0 / F.pixscale, "distance")


def sky_level(F):
    """(level, error) of the sky in the white light: median over the sky bundles, and their scatter"""
    if len(F.sky["v"]) < 5:
        faint = np.percentile(F.v[F.use], 5)
        print("WARNING: seg2d contrast: no dedicated sky fibres: the sky is the faintest twentieth of the field")
        return float(faint), float(mad(F.v[F.use & (F.v <= np.percentile(F.v[F.use], 10))]))
    bundle = sky_bundles(F)
    level = np.array([np.median(F.sky["v"][bundle == b]) for b in np.unique(bundle)])
    if len(level) < 3:
        return float(np.median(level)), float(mad(F.sky["v"]))
    # the scatter of a few bundles is no exact error: as wide as Student's distribution is at the level of the thresholds
    wide = student.isf(norm.sf(LIMIT), len(level) - 1) / LIMIT
    return float(np.median(level)), float(mad(level) * wide)


# ---------------------------------------------------------------- one list of patches
def assemble(F, white, line, stars=(), candidates=None, lines_of=None, own_line=False, shared=None):
    """One list of dict(x, y, sn, mask, kind 'host' or 'source', light 'white', 'line' or 'both', parent (index or -1)).

    What overlaps of the extended light of the two images is one object. A line source and a white one are the same
    when each region holds the peak of the other or they peak within a beam (half a beam from a catalogued star). A source whose peak, or most of
    whose region, lies in extended light belongs to it, and its region is part of that object. Every object seen in white
    light has a source at its centre (`nucleus`). Position decides, never a redshift; only a catalogued moving
    star of `stars` [(x, y)] belongs to nothing. `candidates`: a list that takes what only the line image shows and only
    one line carries (`one_line`); it is no object then, and `inside` is the object it lies in. `lines_of(mask, x, y)`: the
    lines that object shows elsewhere; with `own_line` a candidate at one of those is a source of the object. What the line image
    shows also belongs to an object when it lies within half a beam of it, a knot of its edge, or when it shows a line of it (two, or all it has, when it is
    seen in white light too) in the ellipse round it or within NEAR_BEAMS of it; what is linked to a part is linked to the object. One of the line image alone that is clearly another source belongs
    to none: it shows two lines or more, and the object none of them. Galaxies that share their light are taken apart (`galaxies_of`).
    `shared(mask, source)`: (lines of the source, those of them that the object shows, None: not known)."""
    from PyAPS import aps_ifu_linesearch        # it imports this module

    (white_hot, white_cold), (line_hot, line_cold) = white, line
    nothing = np.zeros(F.shape, bool)
    hosts = [dict(q, light="white") for q in white_cold]
    for q in line_cold:
        same = [i for i, p in enumerate(hosts) if (p["mask"] & q["mask"]).any()]
        if not same:
            hosts.append(dict(q, light="line"))
            continue
        main = max((hosts[i] for i in same), key=lambda p: p["mask"].sum())
        mask = np.any([hosts[i]["mask"] for i in same] + [q["mask"]], 0)
        hosts = [p for i, p in enumerate(hosts) if i not in same] + [dict(main, mask=mask, light="both")]
    sources = [dict(q, light="white") for q in white_hot]
    for q in line_hot:
        def distance(p, q=q):
            return np.hypot(p["x"] - q["x"], p["y"] - q["y"])
        same = [p for p in sources if p["light"] != "line" and (distance(p) <= F.fwhm / (2 if p.get("catalogued") else 1) or (
            p["mask"][q["y"], q["x"]] and q["mask"][p["y"], p["x"]]))]
        if same:
            p = min(same, key=distance)
            others = np.any([o["mask"] for o in sources if o is not p] + [nothing], 0)
            p.update(light="both", mask=p["mask"] | (q["mask"] & ~others))
        else:
            sources.append(dict(q, light="line"))
    def alone(q):
        return candidates is not None and q["light"] == "line" and q.get("one_line") is not None
    apart = [q for q in hosts + sources if alone(q)]
    hosts, sources = [q for q in hosts if not alone(q)], [q for q in sources if not alone(q)]
    hosts = [part for p in hosts for part in galaxies_of(F, p, sources, stars)]
    # the largest object first, so that a parent comes before its children
    hosts.sort(key=lambda p: -p["mask"].sum())
    grown = [p["mask"] for p in hosts]      # an object with the parts found so far
    reach, round_ = [None] * len(hosts), [None] * len(hosts)

    def measure(i):
        away = ndimage.distance_transform_edt(~grown[i])
        reach[i] = away <= F.fwhm / 2
        round_[i] = (away <= NEAR_BEAMS * F.fwhm) | aps_ifu_segment.inside_ellipse(
            F.shape, *aps_ifu_segment.enclosing_ellipse(grown[i], 1.0, 1e-3), 1.0)

    def of_object(q, larger):
        """numbers of those of the first `larger` objects that a source beside them belongs to"""
        own = [i for i, p in enumerate(reach[:larger]) if i not in into and (
            p[q["y"], q["x"]] if q["light"] == "both" else (p & q["mask"]).any())]
        if shared is None:
            return own
        if own:
            n, seen = shared(grown[own[0]], q) if q["light"] == "line" else (0, None)
            return [] if n > 1 and seen == 0 else own

        def shows(i):
            n, seen = shared(grown[i], q)
            return bool(seen) and (q["light"] == "line" or seen >= min(n, 2))
        return [i for i, p in enumerate(round_[:larger]) if i not in into and p[q["y"], q["x"]] and shows(i)]

    def join(i, mask):
        grown[i] = grown[i] | mask
        measure(i)

    into = {}
    for i in range(len(hosts)):
        measure(i)
    for q in sources:
        own = [i for i, p in enumerate(hosts) if p["mask"][q["y"], q["x"]]
               or (p["mask"] & q["mask"]).sum() > 0.5 * q["mask"].sum()]
        q["star"] = any(np.hypot(q["x"] - x, q["y"] - y) <= F.fwhm / 2 for x, y in stars)
        q["beside"] = q["light"] != "white" and not own and not q["star"]
        if q["light"] == "line" and own and shared is not None:
            n, seen = shared(hosts[own[0]]["mask"], q)
            own = [] if n > 1 and seen == 0 else own
        q.update(kind="source", parent=min(own, key=lambda i: hosts[i]["mask"].sum()) if own and not q["star"] else -1)
        if q["parent"] >= 0 and (q["mask"] & ~grown[q["parent"]]).any():
            join(q["parent"], q["mask"])
    more = True
    while more:                             # what joined an object may be what links the next piece to it
        more = False
        for i, p in enumerate(hosts):       # light of the lines alone beside a larger object
            own = of_object(p, i) if p["light"] == "line" and i not in into else []
            if own:
                into[i], more = own[0], True
                main = hosts[own[0]]
                main.update(mask=main["mask"] | p["mask"], light="both" if main["light"] != "line" else "line")
                join(own[0], grown[i])
        for q in sources:
            own = of_object(q, len(hosts)) if q["beside"] and q["parent"] < 0 else []
            if own:
                q["parent"], more = min(own, key=lambda i: hosts[i]["mask"].sum()), True
                join(q["parent"], q["mask"])

    def last(i):
        while i in into:
            i = into[i]
        return i
    for q in sources:
        q["parent"] = last(q["parent"])
    for q in apart:
        own = [i for i, p in enumerate(hosts) if p["mask"][q["y"], q["x"]]]
        host = min((last(i) for i in own), key=lambda i: hosts[i]["mask"].sum()) if own else None
        shown = lines_of(hosts[host]["mask"], q["x"], q["y"]) if own and lines_of is not None else []
        match = aps_ifu_linesearch.on_own_line(shown, *q["one_line"][1:])
        if own_line and match is not None:
            sources.append(dict(q, kind="source", parent=host, star=False, own_line=match["wave"]))
        else:
            candidates.append(dict(q, inside=hosts[host] if own else None, shown=shown,
                                   match=None if match is None else match["wave"]))
    kept = [i for i in range(len(hosts)) if i not in into]
    hosts = [hosts[i] for i in kept]
    for q in sources:
        q["parent"] = kept.index(q["parent"]) if q["parent"] >= 0 else -1
    image = on_pixels(F, F.v) if hosts else None
    if hosts and any(q["star"] for q in sources):       # what is left of a star is not the light of an object
        image = np.where(np.any([q["mask"] for q in sources if q["star"]], 0), np.nan, image)
    for i, p in enumerate(hosts):
        p.update(kind="host", parent=-1)
        if p["light"] != "line":
            sources += nucleus(F, i, p, sources, image)
    for q in sources:
        if q["parent"] >= 0:
            hosts[q["parent"]]["mask"] = hosts[q["parent"]]["mask"] | q["mask"]
    return hosts + sorted(sources, key=lambda q: -q["sn"])


def galaxies_of(F, host, sources, stars=()):
    """[host], or its parts when it is the common light of galaxies that lie close together. A source in it is a galaxy of its own when its light
    over the sky, smoothed over a beam, has GALAXY_HEIGHT of that of the nucleus and GALAXY_DIP times that of the highest pass between them. Every
    pixel goes to the peak that its steepest way up leads to"""
    image = on_pixels(F, F.v) - getattr(F, "zero", 0.0)
    place = centre_of(F, image, host["mask"]) if host["light"] != "line" else None
    if place is None:
        return [host]
    # a compact galaxy beside a large one: its bright middle is not in the extended light, most of it is
    inside = [q for q in sources if q["light"] != "line" and (
        host["mask"][q["y"], q["x"]] or (host["mask"] & q["mask"]).sum() > 0.5 * q["mask"].sum())]
    whole = np.any([host["mask"], *(q["mask"] for q in inside)], 0)
    level = np.where(whole, np.nan_to_num(smooth(image, F.fwhm / SIGMA)), 0.0)

    def pass_between(a, b):
        low, high = 0.0, min(level[a], level[b])
        for _ in range(12):
            middle = 0.5 * (low + high)
            label = ndimage.label(level > middle)[0]
            low, high = (middle, high) if label[a] == label[b] else (low, middle)
        return low
    peaks = [place[::-1]]
    for q in sorted(inside, key=lambda q: -level[q["y"], q["x"]]):
        near = np.hypot(np.arange(F.shape[1]) - q["x"], np.arange(F.shape[0])[:, None] - q["y"]) <= F.fwhm / 2
        at = np.unravel_index(np.argmax(np.where(near, level, -1.0)), F.shape)
        if q.get("catalogued") or level[at] < GALAXY_HEIGHT * level[peaks[0]] \
                or any(np.hypot(q["x"] - x, q["y"] - y) <= F.fwhm / 2 for x, y in stars) \
                or any(np.hypot(at[0] - p[0], at[1] - p[1]) <= F.fwhm for p in peaks):
            continue
        dip = min(level[at] / max(pass_between(at, p), 1e-9) for p in peaks)
        if dip >= GALAXY_DIP:
            peaks.append(at)
            print("INFO: seg2d contrast: a second galaxy in the light of an object, at (%d, %d): %.2f of the height of the nucleus, %.0f times the "
                  "light between them" % (at[1], at[0], level[at] / level[peaks[0]], dip))
    if len(peaks) == 1:
        return [host]
    label = np.where(whole, 0, -1)
    heap = [(-level[at], *(int(v) for v in at)) for at in peaks]
    heapq.heapify(heap)
    seeds, queued = {tuple(int(v) for v in at): k + 1 for k, at in enumerate(peaks)}, {q[1:] for q in heap}
    round_ = [(v, u, np.hypot(v, u)) for v in (-1, 0, 1) for u in (-1, 0, 1) if v or u]
    while heap:                             # from the peaks down, the brightest pixel first: each follows its steepest way up
        _depth, y, x = heapq.heappop(heap)
        near = [(y + v, x + u, d) for v, u, d in round_ if 0 <= y + v < F.shape[0] and 0 <= x + u < F.shape[1]]
        label[y, x] = seeds.get((y, x)) or max(((level[v, u] - level[y, x]) / d, label[v, u]) for v, u, d in near if label[v, u] > 0)[1]
        for v, u, _ in near:
            if label[v, u] == 0 and (v, u) not in queued:
                queued.add((v, u))
                heapq.heappush(heap, (-level[v, u], v, u))
    label[label == 0] = 1                   # a piece apart stays with the nucleus
    return [dict(host, x=int(x), y=int(y), mask=label == k + 1) for k, (y, x) in enumerate(peaks)]


def centre_of(F, image, mask):
    """(x, y) of the nucleus of an object: the highest light through the widest filter, then the highest place within
    that filter's width through the next narrower one, down to half a beam. A knot or a small companion that outshines the
    nucleus in one beam does not win: it has little of the light through the wide filter. None without data."""
    yy, xx = np.indices(F.shape)
    near = mask & np.isfinite(image)
    if not near.any():
        return None
    for s in scales(F)[::-1]:
        level = np.where(near, np.nan_to_num(smooth(image, s), nan=-np.inf), -np.inf)
        y, x = (int(v) for v in np.unravel_index(np.argmax(level), F.shape))
        near = near & (np.hypot(xx - x, yy - y) <= s)
    return x, y


def nucleus(F, i, host, sources, image):
    """marks the source on the nucleus (`centre_of`) of object number `i` with nucleus=True, or gives a new one, one beam
    wide: [] or [source]"""
    place = centre_of(F, image, host["mask"])
    if place is None:
        return []
    x, y = place
    host.update(at=(x, y))
    on = [q for q in sources if q["parent"] == i and q["light"] != "line" and not q["star"]
          and (q["mask"][y, x] or np.hypot(q["x"] - x, q["y"] - y) <= F.fwhm / 2)]
    if on:
        min(on, key=lambda q: np.hypot(q["x"] - x, q["y"] - y))["nucleus"] = True
        return []
    yy, xx = np.indices(F.shape)
    taken = np.any([q["mask"] for q in sources] + [np.zeros(F.shape, bool)], 0)
    disc = np.hypot(xx - x, yy - y) <= F.fwhm / 2
    return [dict(x=x, y=y, sn=host["sn"], scale=0, light="white", kind="source", parent=i, star=False, nucleus=True,
                 mask=disc & host["mask"] & ~taken | (disc & (np.hypot(xx - x, yy - y) < 1)))]


def with_beam(F, found, observed, inside=None):
    """no region is smaller than the resolution: a disc of one beam at the peak joins it, where no other source has the
    pixels; then only observed pixels stay. An object without one is dropped, its children
    become patches of their own. `inside`: indices of objects, changed to those of the list returned"""
    yy, xx = np.indices(F.shape)
    sources = [q for q in found if q["kind"] == "source"]
    taken = np.sum([q["mask"] for q in sources], 0) if sources else np.zeros(F.shape, int)
    for q in found:
        disc = np.hypot(xx - q["x"], yy - q["y"]) <= F.fwhm / 2
        free = taken - (q["mask"] if q["kind"] == "source" else 0) <= 0
        q["mask"] = (q["mask"] | (disc & free)) & observed
        if q["kind"] == "source" and q["parent"] >= 0:
            found[q["parent"]]["mask"] |= q["mask"]
    keep = [i for i, q in enumerate(found) if q["mask"].any()]
    new = {old: k for k, old in enumerate(keep)}
    if len(keep) < len(found):
        print("WARNING: seg2d contrast: %d patch(es) without an observed spaxel dropped" % (len(found) - len(keep)))
    if inside is not None:
        inside[:] = [new.get(i, -1) for i in inside]
    return [dict(found[i], parent=new.get(found[i]["parent"], -1)) for i in keep]


def segment(infiles, holes=(), children=False, observed=None, stars=(), cut=(), core=(), wings=(), single_line=False,
            own_line=True, **apsob_flags):
    """the patches of a field: (objects, segmap, areas, info), as aps_ifu_beam.segment gives them. `children` False: an
    object is one patch with everything in it or linked to it; True: rows for the sources inside it as well. `observed`: spaxels with data (default: where a fibre looked). `holes`:
    (x, y, radius) of the stars that are cut out; `cut`: (x, y) of those on the field by the catalogue; `stars`: (x, y)
    of the moving stars that stay targets. All are fitted together: a blend is described only with all its members. A star
    that is cut out of its galaxy has a patch of its own, which belongs to nothing;
    `core`: (x, y) of stars on the brightest place of an extended object, which may be its middle (aps_ifu_starfit decides);
    `wings`: (x, y, radius) of bright stars outside the field. Extended light that peaks beside such a wing or at a
    moving star, with nothing two beams wide where no star shines, is a halo and no object. info['lines']['under_stars']: `holes` on a line source.
    `single_line` False: a source that only one emission line shows is no patch but an entry of info['candidates'];
    `own_line`: unless it lies in an object that shows the same line at other places.
    A failure
    of the line image is recorded in info['lines']['error'] and printed; the patches of the white light stay."""
    from PyAPS import aps_ifu_linesearch

    if aps_cube_corrections.ifu_mode(fits.getheader(infiles[0])) == "MIFU":
        shape, _header = aps_ifu_collapse.cube_grid(infiles)
        return aps_ifu_beam._objects([]), np.zeros(shape, np.int32), [], dict(psf_arcsec=None, mifu=True)
    F = load_field(infiles, **apsob_flags)
    if len(np.unique(F.e)) < 2:
        raise RuntimeError("one exposure: its noise cannot be measured from differences")
    F, slit = take_off_slit(F)
    zero = sky_level(F)
    white_info, line_info, lines = {}, {}, dict(error=None)
    fit, bare = take_off_stars(F, [*stars, *cut, *core], zero[0], len(core))
    for one in (F, bare) if len(holes) else ():
        fill_stars(one, holes)
    light = on_pixels(F, F.v) - zero[0]          # with the stars, for what is measured
    bare.zero = zero[0]
    if fit is not None:         # where their light is
        every = list(zip(fit.x.tolist(), fit.y.tolist()))
        kept = [k for k in range(len(every)) if fit.star[k]]
        stars = [every[k] for k in kept if not len(stars) <= k < len(stars) + len(cut)]
        every = [every[k] for k in kept]
    white, line = detect(bare, zero, white_info), ([], [])
    if fit is not None:         # a residual at the place of a star is not a second source
        white[0][:] = [q for q in white[0] if not np.any((np.hypot(fit.x - q["x"], fit.y - q["y"]) <= F.fwhm / 2)
                                                         & (fit.height > 0))]
        white[0][:] += star_sources(bare, fit, white_info["noise"], white_info["threshold"][0], white[0])
    try:
        line = aps_ifu_linesearch.detect_lines(F, line_info)
        lines["under_stars"] = aps_ifu_linesearch.knots_under_stars(F, line_info, holes)
    except Exception as err:
        lines["error"] = "%s: %s" % (type(err).__name__, err)
        print("WARNING: seg2d contrast: NO LINE IMAGE, patches from the white light only: %s" % lines["error"])
        traceback.print_exc()
    halos = []
    near = np.zeros(F.shape, bool)          # within a beam of a star
    for x, y in stars:
        near |= np.hypot(np.arange(F.shape[1]) - x, np.arange(F.shape[0])[:, None] - y) <= F.fwhm
    lit = np.zeros(F.shape, bool) if fit is None else np.nan_to_num(on_pixels(F, fit.model)) > LEVEL * white_info["noise"].floor
    disc = np.zeros(F.shape, bool)          # round a bright star outside the field, which is not in the fit
    for x, y, radius in wings:
        disc |= np.hypot(np.arange(F.shape[1]) - x, np.arange(F.shape[0])[:, None] - y) <= radius + 2 * F.fwhm
    for kind in (white, line):
        # a nebula or a galaxy may peak beside a star: a halo leaves nothing of the size of an object where no star shines.
        # Light that lies between stars everywhere is that of the fainter stars of the same crowd
        beside = [q for q in kind[1] if (disc[q["y"], q["x"]] or any(np.hypot(q["x"] - x, q["y"] - y) <= F.fwhm for x, y in stars))
                  and (q["mask"] & ~(lit | disc)).sum() < np.pi * F.fwhm ** 2
                  or (kind is white and near[q["mask"]].mean() > 0.5)]
        halos += beside
        kind[1][:] = [q for q in kind[1] if not any(q is p for p in beside)]
    image = light
    observed = np.isfinite(image) if observed is None else observed & np.isfinite(image)
    apart = []
    found = assemble(bare, white, line, stars if fit is None else every, None if single_line else apart,
                     lambda mask, x, y: aps_ifu_linesearch.object_lines(F, line_info, mask, x, y), own_line,
                     lambda mask, q: aps_ifu_linesearch.lines_shared(F, line_info, mask, q))
    objects = {id(q): i for i, q in enumerate(found)}
    inside = [objects.get(id(q["inside"]), -1) for q in apart]
    found = with_beam(F, found, observed, inside)
    n = {k: sum(q["kind"] == "source" and q["light"] == k for q in found) for k in ("white", "both", "line")}
    lines.update(waves=[round(l["wave"], 1) for l in line_info.get("lines", [])], threshold=line_info.get("threshold"),
                 alone=line_info.get("alone"),
                 zero=line_info.get("zero"))
    info = dict(psf_arcsec=F.fwhm * F.pixscale, seeing=F.seeing, exposures=int(len(np.unique(F.e))),
                star_halos=len(halos), sky=list(zero),
                star_fit=None if fit is None else dict(
                    n=int((fit.height > 0).sum()), wing=[round(v, 2) for v in fit.wing], width=[round(w, 2) for w in fit.width.values()], slope=fit.slope,
                    miss=round(fit.miss, 3), left=int((~fit.free).sum()), core=[int(fit.star[len(fit.x) - len(core):].sum()), len(core)], law=[round(v, 3) for v in fit.law],
                    gain=[round(v, 2) for v in fit.gain.values()]),
                noise=[float(v) for v in white_info["noise"].law], n_whole=sum(q["kind"] == "host" for q in found),
                n_sources=n, n_children=sum(q["parent"] >= 0 for q in found),
                slit=slit, lines=lines,
                **{k: white_info[k] for k in ("threshold", "structure", "ripple", "threshold_cold", "sky_dips",
                                              "lone_fibres", "over_subtracted", "one_exposure")})
    detection = line_info.get("detection", {}).get("image")
    info["images"] = dict(WHITE=np.where(observed, white_info["image"] - zero[0], np.nan))
    if detection is not None:
        info["images"]["LINES"] = np.where(observed, detection - line_info["zero"][0], np.nan)
    parts = {i: [q["mask"] for q in found if q["parent"] == i] for i in range(len(found))}
    if not children:                    # one patch for an object and all its parts; `parts` keeps where they are
        found = [q for q in found if q["parent"] < 0]           # the objects come first: their numbers stay
    edge = observed & ~ndimage.binary_erosion(aps_ifu_segment.field_outline(observed), iterations=2)
    rows, areas, segmap = [], [], np.zeros(F.shape, np.int32)
    for i, q in enumerate(found):
        rows.append(aps_ifu_beam._object(q["mask"], float(q["x"]), float(q["y"]), image, F.pixscale))
        host = q["kind"] == "host"
        rule = "nucleus" if q.get("nucleus") else "child" if q["parent"] >= 0 else "parent"
        areas.append(dict(region=q["mask"], rule=rule, parent=q["parent"], spectrum_at=q.get("at", (q["x"], q["y"])),
                          truncated=bool((q["mask"] & edge).any()), blend=False, smooth=host, margin=0.0,
                          light=q["light"], peaks=[(q["x"], q["y"])], parts=parts[i] if host else []))
        segmap[q["mask"] & ((segmap == 0) | (not host))] = i + 1
    info["patches"] = [dict(x=q["x"], y=q["y"], sn=round(q["sn"], 1), light=q["light"], kind=q["kind"],
                            parent=q["parent"], line=q.get("single"), star=q.get("star", False), nucleus=q.get("nucleus", False),
                            own_line=q.get("own_line")) for q in found]
    info["candidates"] = []
    for q, i in zip(apart, inside):
        if (q["mask"] & observed).any():
            shape = aps_ifu_segment.enclosing_ellipse(q["mask"] & observed, F.pixscale)
            info["candidates"].append(dict(
                x=int(q["x"]), y=int(q["y"]), a_arcsec=round(float(shape[2]), 2), b_arcsec=round(float(shape[3]), 2),
                angle=round(float(shape[4]), 1), n_spaxels=int((q["mask"] & observed).sum()), wave=q["one_line"][0],
                own_line=q["match"], parent_lines=[[l["wave"], l["n"]] for l in sorted(q["shown"], key=lambda l: -l["n"])],
                sn=round(float(q["sn"]), 1), extended=q["scale"] == NSCALE, inside=i))
    return aps_ifu_beam._objects(rows), segmap, areas, info
