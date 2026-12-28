"""Layered 2D segmentation of IFU white-light images (seg2d_mode = layered).

One path for both kinds of field (one large galaxy, or many objects):

1. large objects first: found on a smoothed image at the 24 mag/arcsec2 level, sized on the elliptical
   isophote (aps_ifu_size). No sky is subtracted inside the field; if the data end first the size is a
   lower limit and is flagged.
2. their light is removed with the median of elliptical rings (fixed centre, axis ratio and angle).
3. compact objects are searched on what is left, with SEP and deblending. Where a removed object is brighter
   than LIGHT_LIMIT noise units, the level and the small-scale scatter of what is left (medians over 9 arcsec)
   are used, so that the texture of a disc does not become many sources.
5. the threshold can be taken from noise-only images of the same field: the lowest one that gives no more
   than a stated number of false detections per field.

(Step 4, membership by velocity, is aps_ifu_membership.)

Images are in calibrated units (1e-18 erg/s/cm2/A per fibre beam); NaN marks pixels without data.
"""
from __future__ import annotations

import numpy as np
import sep
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy import ndimage

from PyAPS import aps_ifu_seg3d
from PyAPS import aps_ifu_size as SZ

SMOOTH_ARCSEC = 2.0          # Gaussian sigma used to find large objects
LARGE_RADIUS = SZ.MIN_ISOPHOTE_RADIUS
STAR_MATCH_ARCSEC = 3.0      # a large candidate this close to a confirmed star may be only its halo
STAR_CORE_ARCSEC = 4.0       # it is when this radius round the star holds
STAR_CORE_FRACTION = 0.7     # at least this part of the light inside the candidate's isophote
MODEL_FLOOR = 0.25           # the model ends where the ring median falls below this times the noise
LOCAL_ARCSEC = 9.0           # window of the level and texture of what is left after a large object
DEBLEND_NTHRESH = 32
DEBLEND_CONT = 0.005
THRESHOLD_GRID = tuple(np.arange(1.0, 10.01, 0.25))


def _filled(image):
    return np.where(np.isfinite(image), image, 0.0).astype(np.float64)


def smooth_image(image: np.ndarray, sigma_pix: float) -> np.ndarray:
    """Gaussian smoothing over the pixels with data (normalised convolution). Small gaps between fibres are
    filled from their neighbours; places far from any data are 0."""
    ok = np.isfinite(image)
    weight = ndimage.gaussian_filter(ok.astype(np.float64), sigma_pix)
    total = ndimage.gaussian_filter(_filled(image), sigma_pix)
    return np.divide(total, weight, out=np.zeros_like(total), where=weight > 0.25)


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


def _star_halo(band: np.ndarray, obj, star_xy, pixscale: float) -> bool:
    """True when the candidate `obj` is the star itself: its light is gathered round the star. A galaxy with a
    star on its nucleus keeps most of its light further out."""
    size = SZ.isophotal_sizes(band, [obj["x"]], [obj["y"]], [obj["a"]], [obj["b"]], [obj["theta"]], pixscale)[0]
    if size["method"] != "isophote":
        return True
    yy, xx = np.indices(band.shape)
    r = np.hypot(xx - star_xy[0], yy - star_xy[1]) * pixscale
    light = _filled(band)
    total = light[r <= size["radius"]].sum()
    return total <= 0 or light[r <= STAR_CORE_ARCSEC].sum() >= STAR_CORE_FRACTION * total


class NoNoise(ValueError):
    """The image has no scatter to measure (no data, or one value everywhere): nothing can be detected on it."""


def _noise_beside(image: np.ndarray, covered: np.ndarray | None, pixscale: float) -> float:
    """Noise of `image` outside `covered` (the large objects). Where they leave less than MIN_FREE of the field,
    what is left is their own light: then the small-scale scatter where the image has the least of it."""
    have = np.isfinite(image)
    if covered is None or (have & ~covered).sum() >= MIN_FREE * have.sum():
        noise = noise_rms(image, mask=covered)
    else:
        from PyAPS import aps_ifu_noise  # it imports this module
        noise = aps_ifu_noise.faint_rms(image, image, covered, pixscale)
    if not noise > 0:
        raise NoNoise("seg2d layered: no noise can be measured on this image")
    return noise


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
        for i in np.flatnonzero(np.hypot(found["x"] - sx, found["y"] - sy) * pixscale < STAR_MATCH_ARCSEC):
            star[i] |= _star_halo(band, found[i], (sx, sy), pixscale)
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
    """(model, ring index map) of one large object from the clipped median of elliptical rings.
    Pixels in `other` (other large objects) are left out of the medians."""
    radius = SZ._elliptical_radius(image.shape, gal["x"], gal["y"], gal["q"], gal["theta"], pixscale)
    index = (radius / SZ.RING_WIDTH).astype(int)
    use = np.isfinite(image)
    if other is not None:
        use &= ~other
    model = np.zeros(image.shape)
    order = np.argsort(index[use], kind="stable")
    ring_of, values = index[use][order], image[use][order]
    centres, medians = [], []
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
        centres.append(r); medians.append(max(med, 0.0))
    if not centres:
        return model, index
    inside = radius <= centres[-1] + 0.5 * SZ.RING_WIDTH
    model[inside] = np.interp(radius[inside], centres, medians)
    return model, index


def local_structure(residual: np.ndarray, pixscale: float, rms: float) -> tuple[np.ndarray, np.ndarray]:
    """(level, excess) of what is left after the large objects were removed: the median over LOCAL_ARCSEC, and
    the small-scale scatter around it beyond the noise `rms` (the texture a source there has to stand out from).
    Both are medians, so a compact source hardly sets them."""
    size = max(int(round(LOCAL_ARCSEC / pixscale)), 3)
    near = smooth_image(residual, 1.0 / pixscale)          # for the gaps between fibres only
    filled = np.where(np.isfinite(residual), residual, near)
    level = ndimage.median_filter(filled, size=size, mode="nearest")
    spread = 1.4826 * ndimage.median_filter(np.abs(filled - level), size=size, mode="nearest")
    return level, np.sqrt(np.clip(spread ** 2 - rms ** 2, 0.0, None))


def beam_area(psf_fwhm: float, pixscale: float) -> float:
    """Pixels in one resolution element: a detection must cover at least this (one noisy fibre must not do)."""
    return float(np.pi * (0.5 * psf_fwhm / pixscale) ** 2)


def detect(white: np.ndarray, band: np.ndarray, pixscale: float, psf_fwhm: float, thresh: float,
           rms: float | None = None, minarea: float | None = None, stars_xy=(), skip_radius: float = 0.0) -> dict:
    """Run steps 1-3. `thresh` is in units of `rms`, the noise of the white image (from a noise-only image
    when the caller has one, else measured on the residual). Compact detections within `skip_radius` arcsec of a
    star of `stars_xy` are left out (star masking).

    Returns dict(objects, large, model, residual, segmap, rms, sky). Each object: x, y, a, b (semi-axes,
    arcsec for large and compact alike), theta, flux, kind ('large'|'compact'), lower_limit, parent (index in
    `objects` of the large object whose ellipse contains it, else -1)."""
    blank = ~np.isfinite(white)
    large = find_large(band, pixscale, stars_xy)
    if minarea is None:
        minarea = beam_area(psf_fwhm, pixscale)
    ellipses = [SZ._elliptical_radius(white.shape, g["x"], g["y"], g["q"], g["theta"], pixscale) <= g["radius"]
                for g in large]
    residual = np.where(blank, np.nan, white)
    model = np.zeros(white.shape)
    any_large = np.any(ellipses, axis=0) if ellipses else np.zeros(white.shape, bool)
    covered = any_large if ellipses else None
    floor = MODEL_FLOOR * (rms if rms else _noise_beside(white, covered, pixscale))
    for i, gal in enumerate(large):
        other = np.zeros(white.shape, bool)
        for j, ell in enumerate(ellipses):
            if j != i:
                other |= ell
        m, _index = ring_model(residual, gal, pixscale, floor, other)
        model += m
        residual = residual - m
    values = residual[np.isfinite(residual) & ~any_large]
    sky = float(np.median(values)) if values.size > 100 else 0.0
    if rms is None:
        rms = _noise_beside(residual, covered, pixscale)
    data, err = residual - sky, np.full(white.shape, rms)
    if large:
        # where a large object is bright, or was: its own level and texture, not the sky's. Where the model is
        # no more than noise-bright there is no texture to allow for, and a source would only raise its own noise
        removed = (model > LIGHT_LIMIT * rms) | any_large
        level, excess = local_structure(residual, pixscale, rms)
        data = np.where(removed & np.isfinite(level), residual - level, data)
        err = np.sqrt(rms ** 2 + np.where(removed, excess, 0.0) ** 2)
    data = np.where(blank, 0.0, data)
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
        if skip_radius > 0 and any(np.hypot(x - sx, y - sy) * pixscale < skip_radius for sx, sy in stars_xy):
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


def false_counts(noise_images, minarea: float, rms: float, thresholds=THRESHOLD_GRID, mask=None,
                 signs=(1.0, -1.0)) -> np.ndarray:
    """Mean number of detections per full field on noise-only images, for each threshold. Both signs are counted;
    for an image that still holds the sources (the sign-inverted fallback) give signs=(-1.0,).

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
        for sign in signs:
            data = np.where(use, sign * (image - level), 0.0)
            for i, t in enumerate(thresholds):
                counts[i] += scale * len(_extract(data, float(t), minarea, err=rms, mask=~use,
                                                  deblend_nthresh=DEBLEND_NTHRESH, deblend_cont=DEBLEND_CONT))
            n += 1
    return counts / n if n else np.full(len(thresholds), np.nan)


def calibrate_threshold(noise_images, minarea: float, false_rate: float, rms: float | None = None, mask=None,
                        thresholds=THRESHOLD_GRID, signs=(1.0, -1.0)) -> dict:
    """The lowest threshold from which on no threshold gives more than `false_rate` false detections per field.

    Returns dict(thresh, rms, counts). thresh is None when there is no noise image or no threshold of the grid
    is low enough."""
    noise_images = list(noise_images)
    if not noise_images:
        return dict(thresh=None, rms=rms, counts=[])
    if rms is None:
        rms = float(np.median([noise_rms(im, mask) for im in noise_images]))
    counts = false_counts(noise_images, minarea, rms, thresholds, mask, signs)
    chosen = None
    for t, c in zip(thresholds[::-1], counts[::-1]):
        if not c <= false_rate:
            break
        chosen = float(t)
    return dict(thresh=chosen, rms=rms, counts=[(float(t), float(c)) for t, c in zip(thresholds, counts)])


# ----------------------------------------------------------------------
# One field, from the files the white image was built from
# ----------------------------------------------------------------------

DEFAULT_PSF_ARCSEC = 2.6     # fibre diameter: the sharpest image possible, and the value when none is measured
FIRST_PASS_THRESH = 3.0      # only to find what to leave out of the noise images
MIN_FREE = 0.25              # less of the field than this without sources: noise images cannot be judged
FALLBACK_THRESH = 4.0        # then this, in noise units (0.5 false per field on the blank tuning fields)
MASK_GROW_ARCSEC = 2.0
LIGHT_SMOOTH_ARCSEC = 2.0
LIGHT_LIMIT = 3.0            # light above this many noise units is a source, not noise
PEAK_ARCSEC = 4.0            # Gaussian sigma of the light taken off before sharp peaks are counted
PEAK_SIGMA = 10.0            # a sharp peak stands this many noise units above its surroundings
CROWDED_PEAKS = 40           # more of them than this is a crowded field (tuning fields: 0-31)


def read_white(white_path, maps_path):
    """(white, band, header, pixscale in arcsec) of an APS white image and its maps file."""
    with fits.open(white_path) as hdul:
        white, header = np.array(hdul[0].data, dtype=np.float64), hdul[0].header.copy()
    with fits.open(maps_path) as hdul:
        band = np.array(hdul["SIZEBAND"].data, dtype=np.float64) if "SIZEBAND" in hdul else white
    pixscale = float(np.sqrt(abs(np.linalg.det(WCS(header).celestial.pixel_scale_matrix)))) * 3600.0
    return white, band, header, pixscale


def field_threshold(white, band, header, pixscale, psf, minarea, infiles, false_rate, stars_xy=(),
                    apsob_flags=None) -> dict:
    """Threshold and noise of one field from its noise images (see calibrate_threshold). Left out of them: every
    detection of the image, large objects included, and all light above LIGHT_LIMIT noise units. Where too
    little of the field remains, or no threshold of the grid is low enough, thresh is FALLBACK_THRESH and the
    noise is that of the image where it has the least light."""
    from PyAPS import aps_ifu_noise  # it imports this module
    first = detect(white, band, pixscale, psf, FIRST_PASS_THRESH, stars_xy=stars_xy)
    grow = max(int(round(MASK_GROW_ARCSEC / pixscale)), 1)
    mask = ndimage.binary_dilation(first["segmap"] > 0, iterations=grow)
    reference = np.where(np.isfinite(white), first["residual"] - first["sky"], np.nan)
    yy, xx = np.indices(white.shape)
    for sx, sy in stars_xy:
        mask |= np.hypot(xx - sx, yy - sy) * pixscale < 3.0
    for gal in first["large"]:  # the whole ellipse: it need not cancel between exposures
        mask |= SZ._elliptical_radius(white.shape, gal["x"], gal["y"], gal["q"], gal["theta"], pixscale) \
            <= gal["radius"]
    have = np.isfinite(white)
    images = aps_ifu_noise.field_noise_images(infiles, white, header, **(apsob_flags or {})) if infiles else []
    # light of a source beyond its detection does not cancel between exposures either
    if images:
        free = mask if (have & ~mask).sum() >= aps_ifu_noise.MIN_PIXELS else None
        noise = float(np.median([noise_rms(im, free) for im in images]))
    else:
        noise = aps_ifu_noise.faint_rms(reference, reference, mask, pixscale)
    mask = mask | (have & (smooth_image(reference, LIGHT_SMOOTH_ARCSEC / pixscale) > LIGHT_LIMIT * noise))
    quiet = aps_ifu_noise.faint_rms(reference, reference, mask, pixscale)
    blank = dict(thresh=FALLBACK_THRESH, rms=quiet, counts=[], noise_source="blank-field threshold",
                 noise_images=[], mask=mask)
    if (have & ~mask).sum() < MIN_FREE * have.sum():
        return blank
    source, rms, signs = "exposure differences", None, (1.0, -1.0)
    images = aps_ifu_noise.scale_to(images, reference, mask, pixscale)
    if not images:
        # fewer than two usable exposures: the image itself (large objects removed), sources masked, inverted
        images, source, rms, signs = [reference], "inverted image", quiet, (-1.0,)
    result = calibrate_threshold(images, minarea, false_rate, rms=rms, mask=mask, signs=signs)
    if result["thresh"] is None:
        blank.update(counts=result["counts"], noise_images=images)
        return blank
    if source == "inverted image":      # one side of one image that still holds the sky: a weak measurement
        result["thresh"] = max(result["thresh"], FALLBACK_THRESH)
    result.update(noise_source=source, noise_images=images, mask=mask)
    return result


def sharp_peaks(white: np.ndarray, rms: float, pixscale: float) -> int:
    """Number of bright point-like peaks of the image: how crowded the field is."""
    ok = np.isfinite(white)
    sharp = np.where(ok, white - smooth_image(white, PEAK_ARCSEC / pixscale), 0.0)
    found = _extract(sharp, PEAK_SIGMA, 5, err=rms, mask=~ok, deblend_nthresh=DEBLEND_NTHRESH,
                     deblend_cont=0.001)
    return len(found)


def run_field(infiles, white_path, maps_path, *, thresh=None, false_rate=0.5, stars_xy=(), apsob_flags=None,
              skip_radius: float = 0.0) -> dict:
    """Detect on one field. `thresh` fixes the threshold (in units of the measured noise); with thresh None it is
    calibrated on the field's noise images for `false_rate` false detections per field."""
    white, band, header, pixscale = read_white(white_path, maps_path)
    psf_info = aps_ifu_seg3d.estimate_psf_fwhm_pix(np.nan_to_num(white))
    fwhm_pix = psf_info[0] if isinstance(psf_info, tuple) else psf_info
    psf = float(fwhm_pix) * pixscale if fwhm_pix and np.isfinite(fwhm_pix) else DEFAULT_PSF_ARCSEC
    psf = float(np.clip(psf, DEFAULT_PSF_ARCSEC, 5.0))    # not sharper than a fibre
    minarea = beam_area(psf, pixscale)
    cal, rms = None, None
    try:
        if not np.isfinite(white).any():
            raise NoNoise("seg2d layered: the image has no data")
        if thresh is None:
            cal = field_threshold(white, band, header, pixscale, psf, minarea, infiles, false_rate, stars_xy,
                                  apsob_flags)
            rms, thresh = cal["rms"], cal["thresh"]
        out = detect(white, band, pixscale, psf, thresh, rms=rms, minarea=minarea, stars_xy=stars_xy,
                     skip_radius=skip_radius)
    except NoNoise as err:      # as sep does on such an image: no objects, and the reason on record
        print("WARNING: %s: no objects" % err)
        thresh = FALLBACK_THRESH if thresh is None else thresh
        cal = dict(thresh=thresh, rms=0.0, counts=[], noise_source="no usable image", noise_images=[],
                   mask=~np.isfinite(white))
        out = dict(objects=[], large=[], model=np.zeros(white.shape), residual=white.copy(),
                   segmap=np.zeros(white.shape, np.int32), rms=0.0, sky=0.0)
    out["n_peaks"] = sharp_peaks(white, out["rms"], pixscale) if out["rms"] > 0 else 0
    out["crowded"] = out["n_peaks"] > CROWDED_PEAKS
    if out["crowded"]:
        print("WARNING: seg2d layered: crowded field (%d sharp peaks): star clumps may be taken for large objects "
              "and the noise estimate may be too high, so sources are missed; seg2d_mode = sep is safer here"
              % out["n_peaks"])
    out.update(white=white, header=header, pixscale=pixscale, psf=psf, minarea=minarea, thresh=float(thresh),
               calibration=cal)
    return out


def as_seg2d_objects(result: dict, radii_factor: float):
    """(objects, segmap, layers) in the form ifu_seg2d.create_aps_targets takes.

    objects is sorted by flux (so target id = row + 1). For a large object a and b are set so that the stage's
    own rule (axis = a * radii_factor) gives the isophotal diameter; compact ones keep today's rule. layers is
    one row per target: id, kind, radius, lower_limit, parent_id."""
    objs = result["objects"]
    pix = result["pixscale"]
    order = sorted(range(len(objs)), key=lambda i: -objs[i]["flux"])
    new_id = {old: n + 1 for n, old in enumerate(order)}
    table = np.zeros(len(order), dtype=[("x", "f8"), ("y", "f8"), ("a", "f8"), ("b", "f8"), ("theta", "f8"),
                                        ("flux", "f8"), ("flag", "i4")])
    layers = []
    for n, old in enumerate(order):
        o = objs[old]
        scale = 2.0 / (radii_factor * pix) if o["kind"] == "large" else 1.0 / pix
        table[n] = (o["x"], o["y"], o["a"] * scale, o["b"] * scale, o["theta"], o["flux"], 0)
        layers.append(dict(id=n + 1, kind=o["kind"], radius_arcsec=o["a"] if o["kind"] == "large" else np.nan,
                           lower_limit=o["lower_limit"], x=float(o["x"]), y=float(o["y"]),
                           parent_id=new_id[o["parent"]] if o["parent"] >= 0 else 0))
    lookup = np.zeros(len(objs) + 1, np.int32)
    for old, n in new_id.items():
        lookup[old + 1] = n
    return table, lookup[result["segmap"]], layers


def write_layers(path, layers, result) -> None:
    """Sidecar of the patch table (its format does not change): kind, radius, lower-limit flag, the large object
    whose ellipse holds the target (parent_id) and whether it moves with it (velocity_class 'same' = linked).
    ra and dec (ICRS, degrees) identify the patch-table row: its ids change when rows are split by class."""
    names = ("id", "kind", "radius_arcsec", "lower_limit", "parent_id", "velocity_class", "dv_kms", "ccf_peak",
             "ra", "dec")
    wcs = WCS(result["header"]).celestial
    rows = [{"velocity_class": "", "dv_kms": np.nan, "ccf_peak": np.nan, **row} for row in layers]
    for row in rows:
        at = wcs.pixel_to_world(row["x"], row["y"]).icrs
        row["ra"], row["dec"] = float(at.ra.deg), float(at.dec.deg)
    table = Table(rows=[[row[n] for n in names] for row in rows], names=names) if rows \
        else Table(names=names, dtype=(int, "U8", float, bool, int, "U9", float, float, float, float))
    table.meta.update(THRESH=result["thresh"], NOISERMS=result["rms"], PSFFWHM=round(result["psf"], 2))
    cal = result.get("calibration")
    table.meta["THRFROM"] = cal["noise_source"] if cal else "setting"
    table.write(path, overwrite=True)


def write_noise(path, result) -> None:
    """The scaled noise images and the source mask of the calibration, for the false-detection count."""
    cal = result.get("calibration")
    if not cal:
        return
    hdus = [fits.PrimaryHDU(), fits.ImageHDU(cal["mask"].astype(np.uint8), result["header"], name="MASK")]
    hdus += [fits.ImageHDU(im.astype(np.float32), result["header"], name="NOISE%d" % k)
             for k, im in enumerate(cal["noise_images"])]
    fits.HDUList(hdus).writeto(path, overwrite=True)
