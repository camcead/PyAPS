"""Layered 2D segmentation of IFU white-light images (seg2d_mode = layered).

One path for both kinds of field (one large galaxy, or many objects):

1. large objects first: found on a smoothed image at the 24 mag/arcsec2 level, sized on the elliptical
   isophote (aps_ifu_size). No sky is subtracted inside the field; if the data end first the size is a
   lower limit and is flagged.
2. their light is removed with the median of elliptical rings (fixed centre, axis ratio and angle).
3. compact objects are searched on what is left, with SEP and deblending. Inside a large object the noise
   is the structure left in its rings, so that a disc's own texture does not become many sources.
5. the threshold can be taken from noise-only images of the same field: the lowest one that gives no more
   than a stated number of false detections per field.

(Step 4, membership by velocity, is aps_ifu_membership.)

Images are in calibrated units (1e-18 erg/s/cm2/A per fibre beam); NaN marks pixels without data.
"""
from __future__ import annotations

import numpy as np
import sep
from scipy import ndimage

from PyAPS import aps_ifu_size as SZ

SMOOTH_ARCSEC = 2.0          # Gaussian sigma used to find large objects
LARGE_RADIUS = SZ.MIN_ISOPHOTE_RADIUS
STAR_MATCH_ARCSEC = 3.0      # a large candidate this close to a confirmed star is not a galaxy
MODEL_FLOOR = 0.25           # the model ends where the ring median falls below this times the noise
DEBLEND_NTHRESH = 32
DEBLEND_CONT = 0.005
THRESHOLD_GRID = tuple(np.arange(1.0, 10.01, 0.25))


def _filled(image):
    return np.where(np.isfinite(image), image, 0.0).astype(np.float64)


def smooth_image(image: np.ndarray, sigma_pix: float) -> np.ndarray:
    """Gaussian smoothing that ignores pixels without data (normalised convolution)."""
    ok = np.isfinite(image)
    weight = ndimage.gaussian_filter(ok.astype(np.float64), sigma_pix)
    total = ndimage.gaussian_filter(_filled(image), sigma_pix)
    out = np.divide(total, weight, out=np.zeros_like(total), where=weight > 0.05)
    return np.where(ok, out, 0.0)


def noise_rms(image: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Robust standard deviation (1.4826 x MAD, clipped once) of the pixels with data outside `mask`."""
    ok = np.isfinite(image) if mask is None else np.isfinite(image) & ~mask
    values = image[ok]
    if values.size == 0:
        return float("nan")
    for _ in range(2):
        med = np.median(values)
        std = 1.4826 * np.median(np.abs(values - med))
        if std <= 0:
            return float(np.std(values))
        values = values[np.abs(values - med) < 4 * std]
    return float(std)


def _extract(data, thresh, minarea, err=None, mask=None, **kw):
    sep.set_extract_pixstack(2000000)
    sep.set_sub_object_limit(4096)
    data = np.ascontiguousarray(data, dtype=np.float64)
    # plain convolution: SEP's matched filter (its default when the noise is an array) assumes white noise, and
    # fibre noise is correlated over several pixels; this also makes a noise map and one number behave alike
    kw.setdefault("filter_type", "conv")
    if err is not None:
        kw["err"] = np.ascontiguousarray(err, dtype=np.float64) if np.ndim(err) else float(err)
    return sep.extract(data, thresh, minarea=max(int(round(minarea)), 1), mask=mask, **kw)


def find_large(band: np.ndarray, pixscale: float, stars_xy=()) -> list[dict]:
    """Large objects of the 5500-7000 A image: x, y, q, theta, radius (arcsec, semi-major), lower_limit."""
    level = SZ.isophote_level()
    smooth = smooth_image(band, SMOOTH_ARCSEC / pixscale)
    minarea = np.pi * (0.5 * LARGE_RADIUS / pixscale) ** 2
    found = _extract(smooth, level, minarea, filter_kernel=None, deblend_nthresh=DEBLEND_NTHRESH,
                     deblend_cont=0.01)
    found = found[np.argsort(-found["flux"])]
    star = np.zeros(len(found), bool)
    for sx, sy in stars_xy:
        star |= np.hypot(found["x"] - sx, found["y"] - sy) * pixscale < STAR_MATCH_ARCSEC
    found = found[~star]
    sizes = SZ.isophotal_sizes(band, found["x"], found["y"], found["a"], found["b"], found["theta"], pixscale)
    out = []
    for obj, size in zip(found, sizes):
        if size["method"] != "isophote":
            continue
        q = float(np.clip(obj["b"] / obj["a"], 0.2, 1.0))
        out.append(dict(x=size["x"], y=size["y"], q=q, theta=float(obj["theta"]), radius=size["radius"],
                        lower_limit=size["lower_limit"]))
    return out


def ring_model(image: np.ndarray, gal: dict, pixscale: float, floor: float, other: np.ndarray | None = None):
    """(model, ring index map, ring scatter) of one large object from the clipped median of elliptical rings.
    Pixels in `other` (other large objects) are left out of the medians."""
    radius = SZ._elliptical_radius(image.shape, gal["x"], gal["y"], gal["q"], gal["theta"], pixscale)
    index = (radius / SZ.RING_WIDTH).astype(int)
    use = np.isfinite(image)
    if other is not None:
        use &= ~other
    model = np.zeros(image.shape)
    scatter = np.zeros(image.shape)
    order = np.argsort(index[use], kind="stable")
    ring_of, values = index[use][order], image[use][order]
    centres, medians, spreads = [], [], []
    for i in range(int(SZ.MAX_RADIUS / SZ.RING_WIDTH)):
        lo, hi = np.searchsorted(ring_of, [i, i + 1])
        if hi - lo < 5:
            if lo == len(ring_of):
                break
            continue
        v = values[lo:hi]
        med = np.median(v)
        std = 1.4826 * np.median(np.abs(v - med))
        if std > 0:
            v = v[np.abs(v - med) < 3 * std]
            med = np.median(v)
        r = (i + 0.5) * SZ.RING_WIDTH
        if med < floor and r > gal["radius"]:
            break
        centres.append(r); medians.append(max(med, 0.0)); spreads.append(std)
    if not centres:
        return model, index, scatter
    inside = radius <= centres[-1] + 0.5 * SZ.RING_WIDTH
    model[inside] = np.interp(radius[inside], centres, medians)
    scatter[inside] = np.interp(radius[inside], centres, spreads)
    return model, index, scatter


def detect(white: np.ndarray, band: np.ndarray, pixscale: float, psf_fwhm: float, thresh: float,
           rms: float | None = None, minarea: float | None = None, stars_xy=()) -> dict:
    """Run steps 1-3. `thresh` is in units of `rms`, the noise of the white image (from a noise-only image
    when the caller has one, else measured on the residual).

    Returns dict(objects, large, model, residual, segmap, rms, sky). Each object: x, y, a, b (semi-axes,
    arcsec for large and compact alike), theta, flux, kind ('large'|'compact'), lower_limit, parent (index in
    `objects` of the large object whose ellipse contains it, else -1)."""
    blank = ~np.isfinite(white)
    large = find_large(band, pixscale, stars_xy)
    if minarea is None:
        minarea = 0.5 * np.pi * (0.5 * psf_fwhm / pixscale) ** 2
    ellipses = [SZ._elliptical_radius(white.shape, g["x"], g["y"], g["q"], g["theta"], pixscale) <= g["radius"]
                for g in large]
    residual = np.where(blank, np.nan, white)
    model = np.zeros(white.shape)
    scatter = np.zeros(white.shape)
    floor = MODEL_FLOOR * (rms if rms else noise_rms(white, mask=np.any(ellipses, axis=0) if ellipses else None))
    for i, gal in enumerate(large):
        other = np.zeros(white.shape, bool)
        for j, ell in enumerate(ellipses):
            if j != i:
                other |= ell
        m, _index, s = ring_model(residual, gal, pixscale, floor, other)
        model += m
        residual = residual - m
        scatter = np.maximum(scatter, s)
    any_large = np.any(ellipses, axis=0) if ellipses else np.zeros(white.shape, bool)
    values = residual[np.isfinite(residual) & ~any_large]
    sky = float(np.median(values)) if values.size > 100 else 0.0
    if rms is None:
        rms = noise_rms(residual, mask=any_large)
    err = np.sqrt(rms ** 2 + scatter ** 2)
    data = np.where(blank, 0.0, residual - sky)
    found, segmap = _extract(data, thresh, minarea, err=err, mask=blank, deblend_nthresh=DEBLEND_NTHRESH,
                             deblend_cont=DEBLEND_CONT, segmentation_map=True)

    objects = []
    for gal, ell in zip(large, ellipses):
        objects.append(dict(x=gal["x"], y=gal["y"], a=gal["radius"], b=gal["radius"] * gal["q"], theta=gal["theta"],
                            flux=float(np.nansum(np.where(ell, white, 0.0))), kind="large",
                            lower_limit=gal["lower_limit"], parent=-1))
    n_large = len(objects)
    centre_radius = max(psf_fwhm, 3.0)  # the residual at a large object's own centre is that object
    keep = []
    for k, obj in enumerate(found):
        x, y = float(obj["x"]), float(obj["y"])
        if any(np.hypot(x - g["x"], y - g["y"]) * pixscale < centre_radius for g in large):
            continue
        parent = -1
        iy, ix = int(np.clip(round(y), 0, white.shape[0] - 1)), int(np.clip(round(x), 0, white.shape[1] - 1))
        for j, ell in enumerate(ellipses):
            if ell[iy, ix]:
                parent = j
                break
        objects.append(dict(x=x, y=y, a=float(obj["a"]) * pixscale, b=float(obj["b"]) * pixscale,
                            theta=float(obj["theta"]), flux=float(obj["flux"]), kind="compact", lower_limit=False,
                            parent=parent))
        keep.append(k + 1)
    # segmentation map in the order of `objects`: large ellipses first, compact ones on top
    out_map = np.zeros(white.shape, np.int32)
    for i, ell in enumerate(ellipses):
        out_map[ell & (out_map == 0) & ~blank] = i + 1
    for n, label in enumerate(keep):
        out_map[segmap == label] = n_large + n + 1
    return dict(objects=objects, large=large, model=model, residual=residual, segmap=out_map, rms=float(rms),
                sky=sky)


def false_counts(noise_images, minarea: float, rms: float, thresholds=THRESHOLD_GRID, mask=None) -> np.ndarray:
    """Mean number of detections per full field on noise-only images, both signs, for each threshold.

    Pixels in `mask` (sources) and without data are not searched, and the count is scaled up to the area of the
    field with data."""
    counts = np.zeros(len(thresholds))
    n = 0
    for image in noise_images:
        have = np.isfinite(image)
        use = have & ~mask if mask is not None else have
        if use.sum() == 0:
            continue
        scale = have.sum() / use.sum()
        level = float(np.median(image[use]))
        for sign in (1.0, -1.0):
            data = np.where(use, sign * (image - level), 0.0)
            for i, t in enumerate(thresholds):
                counts[i] += scale * len(_extract(data, float(t), minarea, err=rms, mask=~use,
                                                  deblend_nthresh=DEBLEND_NTHRESH, deblend_cont=DEBLEND_CONT))
            n += 1
    return counts / n if n else np.full(len(thresholds), np.nan)


def calibrate_threshold(noise_images, minarea: float, false_rate: float, rms: float | None = None, mask=None,
                        thresholds=THRESHOLD_GRID) -> dict:
    """The lowest threshold from which on no threshold gives more than `false_rate` false detections per field.

    Returns dict(thresh, rms, counts). thresh is None when there is no noise image or no threshold of the grid
    is low enough."""
    noise_images = list(noise_images)
    if not noise_images:
        return dict(thresh=None, rms=rms, counts=[])
    if rms is None:
        rms = float(np.median([noise_rms(im, mask) for im in noise_images]))
    counts = false_counts(noise_images, minarea, rms, thresholds, mask)
    chosen = None
    for t, c in zip(thresholds[::-1], counts[::-1]):
        if not c <= false_rate:
            break
        chosen = float(t)
    return dict(thresh=chosen, rms=rms, counts=[(float(t), float(c)) for t, c in zip(thresholds, counts)])
