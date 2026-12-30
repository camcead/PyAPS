"""
Patch areas of an IFU field as the segments of a detection made on a gap-aware image (``seg2d_region = segment``);
off by default.

Slit residual. The L1 sky subtraction can leave a continuum that depends on the place of the fibre on the slit, in
the blue arm most. Per exposure, the sky fibres give its share of the subtracted sky as a smooth function of the
slit place (SlitFit). Each of the sky bundles is predicted from the others; the correction is used only if that
prediction beats no correction by more than its own uncertainty (jackknife over the bundles), and bundles that hold
light are left out. It corrects the white image the areas are made on, never a spectrum.

Fibre positions are placed by the pair of columns the cube itself was built with (aps_ifu_positions), which also
reports an observation whose two pairs differ.
"""
import warnings
from pathlib import Path

import numba
import numpy as np
from astropy.io import fits
from scipy import ndimage, stats
from scipy.signal import fftconvolve
from scipy.spatial import ConvexHull

from PyAPS.aps_ifu_spaxel_contrib import match_fibres

# ---------------------------------------------------------------- the sky residual along the slit
SLIT_WIDTHS = (15.0, 30.0, 60.0, 120.0)     # slit places; the width is chosen per exposure by leave-one-bundle-out
BUNDLE_ARCSEC = 20.0    # sky fibres this close belong to one sky bundle
LIT_SIGMA = 5.0         # a bundle this far above the prediction of the others holds light
MIN_BUNDLES = 5         # fewer usable sky bundles: no correction


def sky_residual(data, noss, ivar):
    """per fibre: the sky-subtracted continuum as a share of the subtracted sky (rows: fibres)"""
    good = (ivar > 0) & np.isfinite(data) & np.isfinite(noss)
    step = slice(None, None, 5)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sky = np.nanmedian(np.where(good[:, step], noss[:, step] - data[:, step], np.nan), axis=0)
        use = sky > 0
        if not use.any():
            return np.full(data.shape[0], np.nan)
        return np.nanmedian(np.where(good[:, step][:, use], data[:, step][:, use], np.nan) / sky[use], axis=1)


def sky_bundles(ra, dec):
    """bundle number of each sky fibre, from the positions"""
    out = np.full(len(ra), -1)
    first = []
    for i in range(len(ra)):
        for k, j in enumerate(first):
            sep = np.hypot((ra[i] - ra[j]) * np.cos(np.radians(dec[j])), dec[i] - dec[j]) * 3600.0
            if sep <= BUNDLE_ARCSEC:
                out[i] = k
                break
        else:
            out[i] = len(first)
            first.append(i)
    return out


def _smooth(place, value, at, width):
    distance = (at[:, None] - place[None]) / width
    weight = np.exp(-0.5 * (distance ** 2 - np.min(distance ** 2, axis=1, keepdims=True)))  # never all zero
    return (weight * value).sum(1) / weight.sum(1)


def _spread(value):
    """robust rms about zero (a residual should be zero, so an offset counts)"""
    return float(1.4826 * np.median(np.abs(value)))


def _left_out(place, value, bundle, width):
    out = np.full(value.size, np.nan)
    for b in np.unique(bundle):
        here = bundle == b
        out[here] = _smooth(place[~here], value[~here], place[here], width)
    return out


def _bundle_means(value, bundle):
    return np.array([value[bundle == b].mean() for b in np.unique(bundle)])


def _best_width(place, value, bundle):
    """(width, gain) of the width whose left-out prediction lowers the squared residual most; the gain is the mean
    over bundles of value^2 - (value - prediction)^2, in which the noise of the single fibres cancels"""
    limit = 5.0 * max(_spread(value), 1e-12)        # a single broken fibre does not decide
    clipped = np.clip(value, -limit, limit)
    gains = [float(_bundle_means(clipped ** 2 - (clipped - _left_out(place, clipped, bundle, w)) ** 2,
                                 bundle).mean()) for w in SLIT_WIDTHS]
    best = int(np.argmax(gains))
    return SLIT_WIDTHS[best], gains[best]


class SlitFit:
    """The slit residual of one exposure and arm, from its sky fibres.

    place, value, bundle : slit place (Nspec), residual (share of the sky) and bundle of the sky fibres
    apply  : the gate: gain > gain_error, the gain of the left-out prediction over no correction (share^2) and its
             jackknife error over the bundles
    sigma  : rms of the mean residual of a bundle left out (share of the sky)
    lit    : bundles left out because they hold light
    """

    def __init__(self, place, value, bundle):
        place, value, bundle = (np.asarray(v, float) for v in (place, value, bundle))
        ok = np.isfinite(place) & np.isfinite(value)
        place, value, bundle = place[ok], value[ok], bundle[ok].astype(int)
        self.lit = []
        while len(np.unique(bundle)) > MIN_BUNDLES:
            width, _ = _best_width(place, value, bundle)
            rest = value - _left_out(place, value, bundle, width)
            names = np.unique(bundle)
            excess = np.array([np.median(rest[bundle == b]) for b in names])
            error = np.median([_spread(rest[bundle == b] - e) / np.sqrt(max((bundle == b).sum(), 1))
                               for b, e in zip(names, excess)])
            scale = max(1.4826 * np.median(np.abs(excess - np.median(excess))), error, 1e-12)
            worst = int(np.argmax(excess))
            if excess[worst] <= LIT_SIGMA * scale:
                break
            self.lit.append(int(names[worst]))
            keep = bundle != names[worst]
            place, value, bundle = place[keep], value[keep], bundle[keep]
        self.place, self.value, self.bundle = place, value, bundle
        names = np.unique(bundle)
        self.apply, self.width, self.sigma, self.gain, self.gain_error = False, None, None, None, None
        if len(names) < MIN_BUNDLES:
            return
        self.width, self.gain = _best_width(place, value, bundle)
        gains = []
        for b in names:
            keep = bundle != b
            gains.append(_best_width(place[keep], value[keep], bundle[keep])[1])
        gains = np.array(gains)
        n = gains.size
        self.gain_error = float(np.sqrt((n - 1.0) / n * np.sum((gains - gains.mean()) ** 2)))
        self.apply = bool(self.gain > self.gain_error)
        left = value - (_left_out(place, value, bundle, self.width) if self.apply else 0.0)
        self.sigma = float(np.sqrt(np.mean(_bundle_means(left, bundle) ** 2)))

    def predict(self, place):
        """the residual (share of the sky) at the slit places; zero when the gate refuses"""
        place = np.asarray(place, float)
        if not self.apply:
            return np.zeros(place.shape)
        return _smooth(self.place, self.value, place, self.width)


def slit_fit(path):
    """SlitFit of one single file (one arm of one exposure), its spectra read with APSOB: L1 counts (no sensitivity
    correction, no gap masks), with and without the sky subtraction of L1"""
    from PyAPS import aps_ifu_collapse

    raw = dict(sens_corr=False, mask_gaps=False, safe_mask_gaps=False)
    arms, _ids, (ra, dec, targuse) = aps_ifu_collapse.load_arms([path], fibres=True, **raw)
    noss = aps_ifu_collapse.load_arms([path], fibres=True, skysub=False, **raw)[0][0][1]
    _wave, data, ivar = arms[0]
    fibre_ra, fibre_dec, nspec = match_fibres([path], ra, dec)          # nspec: the place on the slit
    sky = (targuse == "S") & (nspec > 0)
    value = sky_residual(data, noss, ivar)[sky]
    return SlitFit(nspec[sky], value, sky_bundles(fibre_ra[sky], fibre_dec[sky]))


# error of the sky level (share of the sky) for an exposure whose correction the gate refuses: the median of the
# exposures that passed on development fields
POOLED_SIGMA = 0.011          # median of 13 applied blue exposures of 5 fields, 0.8 to 3.6 per cent


def exposure_correction(files, pair="TARG", views=None, **apsob_flags):
    """One exposure: (ra, dec, delta, info). delta is what the slit correction adds to the white value of each
    object fibre, at the positions of `pair`; info has the gate's numbers and sigma, the error of the sky level left in the
    units of the white image. With `views` (aps_ifu_collapse.collapse_view) delta and sigma are lists, one per view."""
    from PyAPS import aps_ifu_collapse

    arms, _ids, (ra, dec, targuse) = aps_ifu_collapse.load_arms(files, fibres=True, **apsob_flags)
    total = aps_ifu_collapse.load_arms(files, fibres=True, skysub=False, **apsob_flags)[0]
    fibre_ra, fibre_dec, nspec = match_fibres(files, ra, dec)        # nspec: the place on the slit
    pra, pdec = (fibre_ra, fibre_dec) if pair == "FIBRE" else (ra, dec)
    blue = int(np.argmin([arm[0][0] for arm in arms]))
    path = next(f for f in files if "BLUE" in str(fits.getheader(f).get("CAMERA", "")).upper())
    fit = slit_fit(path)
    wave, flux, ivar = arms[blue]
    sky = np.nan_to_num(total[blue][1] - flux)
    predicted = fit.predict(np.where(nspec > 0, nspec, 0))
    deltas, sigmas = [], []
    for view in views or [(None, None)]:
        def image(blue_flux):
            changed = list(arms)
            changed[blue] = (wave, blue_flux, ivar)
            return aps_ifu_collapse.collapse_view(changed, view).image

        plain = image(flux)
        use = (targuse == "T") & (nspec > 0) & np.isfinite(plain)
        delta = image((flux - predicted[:, None] * sky).astype(np.float32)) - plain
        per_unit = np.abs(image((flux - sky).astype(np.float32)) - plain)       # units of the view of the whole sky
        size = float(np.nanmedian(per_unit[use])) if use.any() else 0.0
        deltas.append(np.where(np.isfinite(delta), delta, 0.0))
        sigmas.append(float((fit.sigma if fit.apply else POOLED_SIGMA) * size))
        if view == (views or [(None, None)])[0]:
            keep = use & np.isfinite(delta)
    info = dict(file=Path(path).name, apply=fit.apply, width=fit.width, gain=fit.gain, gain_error=fit.gain_error,
                lit=len(fit.lit), pooled=not fit.apply, sigma=sigmas[0] if views is None else sigmas)
    deltas = [d[keep] for d in deltas]
    return pra[keep], pdec[keep], deltas[0] if views is None else deltas, info


def slit_correction(infiles, header, shape, views=None, **apsob_flags):
    """(correction, sigma_sky, infos) for the white image of a cube.

    correction : to add to the white image (zero where no fibre reaches), on the grid of `header`
    sigma_sky  : error of the sky level after it, in the units of the image; the pattern repeats between
                 exposures, so it is their mean and does not fall with their number
    infos      : per exposure, the gate's numbers; an exposure without a usable blue arm is not corrected
    With `views` (aps_ifu_collapse.collapse_view) correction and sigma_sky are lists, one per view.
    """
    from PyAPS import aps_ifu_collapse, aps_ifu_noise, aps_ifu_positions

    n = 1 if views is None else len(views)
    ra, dec, delta, infos = [], [], [], []
    pair = aps_ifu_positions.cube_pair(infiles)
    for files in aps_ifu_noise.exposure_groups(infiles):
        try:
            r, d, value, info = exposure_correction(
                files, pair=pair, views=views, **aps_ifu_collapse.flags_for(files, infiles, apsob_flags))
        except Exception as err:
            print("WARNING: slit correction: exposure %s not used: %s: %s" % (files, type(err).__name__, err))
            continue
        ra.append(r)
        dec.append(d)
        delta.append([value] if views is None else value)
        infos.append(info)
    if not infos:
        return (np.zeros(shape), 0.0, []) if views is None else ([np.zeros(shape)] * n, [0.0] * n, [])
    ra, dec = np.concatenate(ra), np.concatenate(dec)
    grids = [np.nan_to_num(aps_ifu_noise.grid_fibres(ra, dec, np.concatenate([d[k] for d in delta]), header, shape))
             for k in range(n)]
    sigmas = [float(np.mean([i["sigma"] if views is None else i["sigma"][k] for i in infos])) for k in range(n)]
    return (grids[0], sigmas[0], infos) if views is None else (grids, sigmas, infos)


# ---------------------------------------------------------------- the noise map and the gap-aware image
FWHM_SIGMA = 2.3548
GAP_PX = 4                  # half-width of the largest gap between fibres that is part of the field
MIN_COVER = 0.05            # share of a kernel that must lie on data
NOISE_WINDOW_PSF = 2.0      # radius of the window of the local rms of the difference images, in PSF widths
CLIP_SIGMA = 5.0            # a single cosmic ray does not set the local rms


def disc(radius):
    r = int(np.ceil(radius))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return xx ** 2 + yy ** 2 <= radius ** 2 + 1e-9


def field_outline(footprint):
    """the field: the pixels with data and the gaps between fibres"""
    pad = GAP_PX + 1
    closed = ndimage.binary_closing(np.pad(footprint, pad), structure=disc(GAP_PX))
    return ndimage.binary_fill_holes(closed)[pad:-pad, pad:-pad] | footprint


def psf_kernel(fwhm_pix):
    sigma = fwhm_pix / FWHM_SIGMA
    r = int(np.ceil(3.0 * sigma))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    kernel = np.exp(-0.5 * (xx ** 2 + yy ** 2) / sigma ** 2)
    return kernel / kernel.sum()


def filtered(image, kernel):
    """gap-aware filtering: the kernel average of the data under it (NaN where there is too little)"""
    data = np.isfinite(image)
    total = fftconvolve(np.where(data, image, 0.0), kernel, mode="same")
    cover = fftconvolve(data.astype(float), kernel, mode="same")
    return np.where(cover >= MIN_COVER * kernel.sum(), total / np.maximum(cover, 1e-12), np.nan)


def local_rms(images, outline, radius):
    """rms about zero of noise images in discs of `radius` pixels, pooled over the images; NaN outside `outline`"""
    window = disc(radius).astype(float)
    total, count = 0.0, 0.0
    for image in images:
        data = np.isfinite(image) & outline
        limit = CLIP_SIGMA * _spread(image[data])
        square = np.where(data, np.minimum(np.abs(np.nan_to_num(image)), limit) ** 2, 0.0)
        total = total + fftconvolve(square, window, mode="same")
        count = count + fftconvolve(data.astype(float), window, mode="same")
    rms = np.sqrt(np.maximum(total, 0.0) / np.maximum(count, 1.0))
    return np.where(outline, rms, np.nan)


class NoiseMap:
    """Noise of the filtered white image, pixel by pixel.

    images   : exposure-difference images on the grid, scaled to the white image (two exposures or more)
    variance : variance of the spaxels of the white image (one exposure), with eta the shared-fibre factor as a
               function of the number of spaxels summed
    window   : radius (pixels) of the local rms of the difference images
    Both hold the noise of the light of a source itself, so the noise rises on bright sources.
    """

    def __init__(self, outline, window, images=(), variance=None, eta=None):
        self.outline, self.window = outline, window
        self.images = [np.asarray(i, float) for i in images]
        self.variance = None if variance is None else np.asarray(variance, float)
        self.eta = eta
        if not self.images and self.variance is None:
            raise ValueError("NoiseMap needs difference images or the variance of the white image")

    def of_filtered(self, kernel):
        """noise of filtered(white, kernel)"""
        if self.images:
            return local_rms([filtered(i, kernel) for i in self.images], self.outline, self.window)
        data = np.isfinite(self.variance)
        cover = fftconvolve(data.astype(float), kernel, mode="same")
        total = fftconvolve(np.where(data, self.variance, 0.0), kernel ** 2, mode="same")
        squares = fftconvolve(data.astype(float), kernel ** 2, mode="same")
        summed = float(kernel.sum() ** 2 / np.sum(kernel ** 2))       # number of spaxels the kernel averages
        factor = 1.0 if self.eta is None else float(np.ravel(self.eta(summed))[0])
        # weights kernel / cover; where few data lie under the kernel the error is that of the data there
        out = factor * np.sqrt(np.maximum(total, 0.0)) / np.maximum(cover, 1e-12)
        return np.where(self.outline & (squares > 1e-12) & (cover >= MIN_COVER * kernel.sum()), out, np.nan)


def snr_map(image, noise, kernel):
    """S/N of the gap-aware filtered image; zero outside the field or without data"""
    value = filtered(image, kernel)
    error = noise.of_filtered(kernel)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = value / error
    return np.where(noise.outline & np.isfinite(out), out, 0.0)



def noise_images(infiles, white, header, mask, pixscale, views=None, **apsob_flags):
    """the exposure-difference images of aps_ifu_noise, scaled to the white image; [] with fewer than two usable
    exposures. With `views` (aps_ifu_collapse.collapse_view) `white` is one image per view and so is the result."""
    from PyAPS import aps_ifu_collapse, aps_ifu_noise, aps_ifu_positions

    whites = [white] if views is None else list(white)
    every = [(None, None)] if views is None else list(views)
    exposures = [[] for _ in every]
    pair = aps_ifu_positions.cube_pair(infiles)
    for files in aps_ifu_noise.exposure_groups(infiles):
        try:
            arms, _ids, (ra, dec, targuse) = aps_ifu_collapse.load_arms(
                files, fibres=True, pair=pair, **aps_ifu_collapse.flags_for(files, infiles, apsob_flags))
            values = [aps_ifu_collapse.collapse_view(arms, view).image for view in every]
        except Exception as err:
            print("WARNING: noise image: exposure %s not used: %s: %s" % (files, type(err).__name__, err))
            continue
        for value, kept in zip(values, exposures):
            use = np.isfinite(value) & np.isfinite(ra) & (targuse != "S")
            kept.append((ra[use], dec[use], value[use]))
    out = []
    for image, kept in zip(whites, exposures):
        raw = aps_ifu_noise.signed_images(kept, image, header, image.shape) if len(kept) >= 2 else []
        out.append(aps_ifu_noise.scale_to(raw, image, mask, pixscale))
    return out[0] if views is None else out


# ---------------------------------------------------------------- detection on an S/N map
FALSE_PER_FIELD = 0.5       # false detections per field: the one choice of the detection; thresholds follow from it
THRESHOLD_STEP = 0.1
THRESHOLD_MAX = 30.0


def extract(snr, threshold, outline, minarea, nthresh=32, cont=0.005):
    """(objects, segmentation map) of sep on an S/N map that is already filtered; only outside the field is masked"""
    import sep

    sep.set_extract_pixstack(max(sep.get_extract_pixstack(), 3000000))
    data = np.ascontiguousarray(snr, dtype=np.float32)
    return sep.extract(data, threshold, minarea=int(minarea), deblend_nthresh=nthresh, deblend_cont=cont,
                       filter_kernel=None, clean=False, mask=np.ascontiguousarray(~outline),
                       segmentation_map=True)


def gauss_threshold(outline, element, false=FALSE_PER_FIELD):
    """threshold at which Gaussian noise gives `false` peaks in a field of `outline`, one per `element` pixels"""
    return float(stats.norm.isf(false / max(outline.sum() / float(element), 1.0)))


def noise_on_sources(null_maps, real_snr, threshold, find):
    """detections per noise map and sign that lie wholly on the real image above `threshold`: the calibration does not
    count them, so the false rate says nothing about these places"""
    count = 0
    for null in null_maps:
        for signed in (null, -null):
            objects, segmap = find(signed, threshold)
            if len(objects):
                low = ndimage.minimum(real_snr, segmap, np.arange(1, len(objects) + 1))
                count += int(np.sum(np.asarray(low) > threshold))
    return count / (2.0 * len(null_maps)) if null_maps else 0.0


def calibrated_threshold(null_maps, real_snr, outline, element, find, false=FALSE_PER_FIELD):
    """The lowest threshold, not below that of Gaussian noise, at which `find(snr, threshold)` returns at most
    `false` detections per noise map (each map with both signs).

    A detection on a noise map counts only where the real image is below the threshold somewhere inside it: on top
    of a source it cannot make a false one (the differences of the exposures do not cancel exactly there).
    Without noise maps the Gaussian value is returned.
    """
    threshold = gauss_threshold(outline, element, false)
    if not null_maps:
        return threshold
    while threshold < THRESHOLD_MAX:
        count = 0
        for null in null_maps:
            for signed in (null, -null):
                objects, segmap = find(signed, threshold)
                if len(objects):
                    low = ndimage.minimum(real_snr, segmap, np.arange(1, len(objects) + 1))
                    count += int(np.sum(np.asarray(low) <= threshold))
        if count <= false * 2 * len(null_maps):
            break
        threshold += THRESHOLD_STEP
    return threshold


# ---------------------------------------------------------------- large objects
LARGE_RADIUS_PSF = 2.0      # radius of the median circle in PSF widths: a star vanishes from it
MEDIAN_STEP = 2             # the median is taken on every second pixel, from every second pixel of the circle
MEDIAN_ERROR = 1.2533       # error of a median against that of a mean, Gaussian noise


def median_filtered(image, radius, step=MEDIAN_STEP):
    """gap-aware running median in a circle of `radius` pixels: of the data under it, NaN where there is hardly any"""
    ys, xs = np.nonzero(disc(radius))
    half = int(np.ceil(radius))
    padded = np.pad(np.asarray(image, float), half, constant_values=np.nan)
    rows, columns = np.arange(0, image.shape[0], step), np.arange(0, image.shape[1], step)
    stack = np.array([padded[np.ix_(rows + y, columns + x)] for y, x in zip(ys[::step], xs[::step])])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        value = np.nanmedian(stack, axis=0)
    value[np.isfinite(stack).sum(axis=0) < MIN_COVER * len(stack)] = np.nan
    return np.repeat(np.repeat(value, step, axis=0), step, axis=1)[:image.shape[0], :image.shape[1]]


def large_pass(image, noise, radius, sigma_sky=0.0):
    """Objects in the median of the image, not deblended, at least as large as the median circle.

    noise : the NoiseMap of the field. The random noise of the median is its rms on the difference images; with one
            exposure that of the mean over the circle, times 1.2533. The error of the sky level `sigma_sky` is added
            in quadrature: it does not fall with the size of the circle.
    Returns dict(model, snr, threshold, objects, segmap); model is the median image (0 where it has no data).
    """
    outline = noise.outline
    value = median_filtered(image, radius)
    nulls = [median_filtered(i, radius) for i in noise.images]
    if nulls:
        data = np.concatenate([n[outline & np.isfinite(n)] for n in nulls])
        limit = CLIP_SIGMA * _spread(data)
        random = float(np.sqrt(np.mean(np.minimum(np.abs(data), limit) ** 2)))
    else:
        circle = disc(radius).astype(float)
        random = MEDIAN_ERROR * noise.of_filtered(circle / circle.sum())
    total = np.hypot(random, sigma_sky)

    def ratio(m):
        with np.errstate(invalid="ignore", divide="ignore"):
            out = m / total
        return np.where(outline & np.isfinite(out), out, 0.0)

    element = np.pi * radius ** 2

    def find(snr, threshold):
        return extract(snr, threshold, outline, element, cont=1.0)

    snr = ratio(value)
    maps = [ratio(n) for n in nulls]
    threshold = calibrated_threshold(maps, snr, outline, element, find)
    objects, segmap = find(snr, threshold)
    return dict(model=np.nan_to_num(value), snr=snr, threshold=threshold, objects=objects, segmap=segmap,
                on_sources=noise_on_sources(maps, snr, threshold, find))


# ---------------------------------------------------------------- compact objects, and the two passes together
COMPACT_MINAREA = 5         # pixels, SEP's default


def compact_pass(image, noise, psf_pix, large):
    """Objects on the image minus the median of the large pass, filtered with the PSF, with SEP's default deblending.

    Returns dict(snr, threshold, objects, segmap; parents, parent_map: the same without deblending; full: the S/N of
    the filtered image itself, without the median taken off). The difference images are treated as the image is (their own
    median taken off), so the threshold belongs to what is extracted.
    """
    outline = noise.outline
    radius = LARGE_RADIUS_PSF * psf_pix
    kernel = psf_kernel(psf_pix)
    error = noise.of_filtered(kernel)

    def ratio(values):
        with np.errstate(invalid="ignore", divide="ignore"):
            out = filtered(values, kernel) / error
        return np.where(outline & np.isfinite(out), out, 0.0)

    element = np.pi * (0.5 * psf_pix) ** 2

    def find(snr, threshold):
        return extract(snr, threshold, outline, COMPACT_MINAREA)

    snr = ratio(image - large["model"])
    nulls = [ratio(i - np.nan_to_num(median_filtered(i, radius))) for i in noise.images]
    threshold = calibrated_threshold(nulls, snr, outline, element, find)
    objects, segmap = find(snr, threshold)
    parents, parent_map = extract(snr, threshold, outline, COMPACT_MINAREA, cont=1.0)
    return dict(snr=snr, threshold=threshold, objects=objects, segmap=segmap, parents=parents, parent_map=parent_map,
                full=ratio(image), on_sources=noise_on_sources(nulls, snr, threshold, find))


# A component of a region becomes a patch of its own only when the split is secure; the region itself is always a
# patch and keeps all its pixels, and no spectrum is altered (see doc/aps_ifu_prepare.md).
PART_SIGMA = 2.0            # how far a component must stand above the saddle in each arm, in units of that arm's noise


def arm_snr(image, psf_pix, outline):
    """S/N of one arm's image filtered with the PSF; the noise is the spread of what is left without the large light"""
    kernel = psf_kernel(psf_pix)
    small = filtered(image - np.nan_to_num(median_filtered(image, LARGE_RADIUS_PSF * psf_pix)), kernel)
    noise = _spread(small[outline & np.isfinite(small)])
    return np.where(outline, np.nan_to_num(filtered(image, kernel)) / noise, 0.0)


def prominence(values, point, rivals, radius):
    """how far the peak of `values` at `point` (x, y) stands above the highest saddle towards any of `rivals`"""
    yy, xx = np.indices(values.shape)

    def top(x, y):
        near = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
        return np.unravel_index(np.argmax(np.where(near, values, -np.inf)), values.shape)

    own = top(*point)
    saddle = 0.0                                  # the sky
    for rival in rivals:
        other = top(*rival)
        low, high = saddle, float(min(values[own], values[other]))
        if high <= low:
            saddle = max(saddle, high)
            continue
        for _ in range(16):
            level = 0.5 * (low + high)
            labels, _n = ndimage.label(values >= level)
            if labels[own] and labels[own] == labels[other]:
                low = level
            else:
                high = level
        saddle = low
    return float(values[own] - saddle)


def secure_split(full, threshold, parts, psf_pix):
    """secure(point, rivals): the component at `point` is apart from every rival by more than the PSF, stands above
    the saddle by the detection threshold, and is a peak of its own in each of at least two parts (arms)."""
    values = np.nan_to_num(full)

    def secure(point, rivals):
        if len(parts) < 2 or any(np.hypot(point[0] - x, point[1] - y) <= psf_pix for x, y in rivals):
            return False
        radius = 0.5 * psf_pix
        return (prominence(values, point, rivals, radius) >= threshold
                and all(prominence(part, point, rivals, radius) >= PART_SIGMA for part in parts))

    return secure


def combine_passes(large, compact, psf_pix, secure):
    """The patches of both passes: dict(x, y, rule, region, parent (index of the patch it is part of, or -1),
    blend (it holds a component that was not secure enough to be a patch of its own)).

    A large object is a patch with all its pixels; the compact detection nearest its centre, within one PSF width, is
    part of it. A region of the compact pass, taken without deblending, is part of a large object when one of its
    components lies on it, else a patch of its own. In both cases its components are further patches only where
    `secure(point, rivals)` says so: parent and child share those pixels.
    """
    def patch(x, y, rule, region, parent=-1):
        return dict(x=float(x), y=float(y), rule=rule, region=np.array(region, bool), parent=parent, blend=False)

    patches = [patch(o["x"], o["y"], "large", large["segmap"] == k + 1) for k, o in enumerate(large["objects"])]
    n_large = len(patches)
    centres = [(float(o["x"]), float(o["y"])) for o in compact["objects"]]
    joined = {}
    for i in range(n_large):
        big = patches[i]
        near = [(np.hypot(x - big["x"], y - big["y"]), k) for k, (x, y) in enumerate(centres) if k not in joined]
        near = [pair for pair in near if pair[0] <= psf_pix]
        if near:
            joined[min(near)[1]] = i

    groups = {}
    for k in range(len(centres)):
        labels = compact["parent_map"][compact["segmap"] == k + 1]
        groups.setdefault(int(np.bincount(labels).argmax()), []).append(k)

    def lies_on(k):
        x, y = centres[k]
        label = int(large["segmap"][int(round(y)), int(round(x))])
        return label - 1 if label else None

    for label, members in sorted(groups.items()):
        region = compact["parent_map"] == label if label else np.isin(compact["segmap"], [k + 1 for k in members])
        rest = [k for k in members if k not in joined]
        hosts = [joined[k] for k in members if k in joined]
        hosts += [lies_on(k) for k in rest if lies_on(k) is not None]
        if hosts:                                   # part of a large object: it keeps all of this region
            for host in set(hosts):
                patches[host]["region"] |= region
            candidates = [(k, lies_on(k) if lies_on(k) is not None else hosts[0]) for k in rest]
        elif len(members) == 1:
            patches.append(patch(*centres[members[0]], "compact", region))
            continue
        else:                                       # a blend: the whole region, and its secure components
            whole = compact["parents"][label - 1] if label else compact["objects"][members[0]]
            patches.append(patch(whole["x"], whole["y"], "compact", region))
            candidates = [(k, len(patches) - 1) for k in rest]
        for k, host in candidates:
            rivals = [centres[m] for m in members if m != k]
            if host < n_large:
                rivals.append((patches[host]["x"], patches[host]["y"]))
            if secure(centres[k], rivals):
                patches.append(patch(*centres[k], "compact", compact["segmap"] == k + 1, parent=host))
            else:
                patches[host]["blend"] = True
    return patches


# ---------------------------------------------------------------- areas
PSF_MIN_ARCSEC = 2.6        # the fibre: nothing is sharper
PSF_MAX_ARCSEC = 5.0        # a larger measured width is not the PSF
OBJECT_COLUMNS = [("x", float), ("y", float), ("a", float), ("b", float), ("theta", float), ("flux", float),
                  ("peak", float), ("flag", int), ("npix", int)]


def areas(patches, footprint, outline, psf_pix, masked=None):
    """(kept patches, areas, segmentation map) from combine_passes.

    The area of a patch is its region joined with a circle of one PSF width at its centre (nothing is smaller than the
    resolution; the circle takes only pixels no other patch has), without pixels outside the field or masked. A patch
    whose centre is masked, or without data in its area, is dropped. Each area is dict(region: pixels with data, rule,
    truncated: the area touches the edge of the field, parent: index among the kept patches or -1, blend). Areas of a
    patch and of its parent share pixels; in the map a pixel carries the label of the smallest patch that has it.
    """
    masked = np.zeros(outline.shape, bool) if masked is None else masked
    edge = outline & ~ndimage.binary_erosion(outline)
    yy, xx = np.indices(outline.shape)
    taken = np.zeros(outline.shape, bool)
    for p in patches:
        taken |= p["region"]
    kept, found, index = [], [], {}
    for k, p in enumerate(patches):
        row, column = int(round(p["y"])), int(round(p["x"]))
        if not (0 <= row < outline.shape[0] and 0 <= column < outline.shape[1]) or masked[row, column]:
            continue
        circle = ((xx - p["x"]) ** 2 + (yy - p["y"]) ** 2 <= (0.5 * psf_pix) ** 2) & ~taken
        area = (p["region"] | circle) & outline & ~masked
        if not (area & footprint).any():
            continue
        taken |= circle
        index[k] = len(kept)
        kept.append(p)
        found.append(dict(region=area & footprint, rule=p["rule"], truncated=bool((area & edge).any()),
                          parent=p["parent"], blend=p["blend"], full=area))
    out_map = np.zeros(outline.shape, np.int32)
    for area in found:
        area["parent"] = index.get(area["parent"], -1)
    for label in sorted(range(len(found)), key=lambda i: (found[i]["parent"] >= 0, found[i]["rule"] != "large", i)):
        out_map[found[label].pop("full")] = label + 1
    return kept, found, out_map


def moments_ellipse(region, x0, y0, pixscale):
    """(A, B, angle): full axes (arcsec) and angle (degrees, +x towards +y) of the uniform ellipse with the second
    moments of `region` about (x0, y0), the position of the patch-table row"""
    ys, xs = np.nonzero(region)
    dx, dy = xs - x0, ys - y0
    xx, yy, xy = np.mean(dx ** 2) + 1 / 12, np.mean(dy ** 2) + 1 / 12, np.mean(dx * dy)
    half, diff = (xx + yy) / 2, np.hypot((xx - yy) / 2, xy)
    major, minor = half + diff, max(half - diff, 1 / 12)
    angle = 0.5 * np.degrees(np.arctan2(2 * xy, xx - yy))
    return float(4 * np.sqrt(major) * pixscale), float(4 * np.sqrt(minor) * pixscale), float(angle)


@numba.njit
def _ellipse_weights(points, tolerance):
    """the weights of Khachiyan's algorithm for the points (n, 2)"""
    n = len(points)
    weight, value = np.full(n, 1.0 / n), np.empty(n)
    for _ in range(100000):
        xx = xy = yy = x = y = one = 0.0
        for i in range(n):
            w, p, q = weight[i], points[i, 0], points[i, 1]
            xx, xy, yy, x, y, one = xx + w * p * p, xy + w * p * q, yy + w * q * q, x + w * p, y + w * q, one + w
        a, b, c = yy * one - y * y, x * y - xy * one, xy * y - yy * x            # inverse of [[xx xy x] [xy yy y] [x y one]]
        d, e, f = xx * one - x * x, x * xy - xx * y, xx * yy - xy * xy
        det = xx * a + xy * b + x * c
        k = 0
        for i in range(n):
            p, q = points[i, 0], points[i, 1]
            value[i] = (p * (a * p + 2 * b * q + 2 * c) + q * (d * q + 2 * e) + f) / det
            if value[i] > value[k]:
                k = i
        if value[k] <= 3.0 * (1.0 + tolerance):
            break
        step = (value[k] - 3.0) / (3.0 * (value[k] - 1.0))
        weight *= 1.0 - step
        weight[k] += step
    return weight


def enclosing_ellipse(region, pixscale, tolerance=1e-5):
    """(x, y, A, B, angle) of the smallest ellipse that holds every pixel of `region`, corners included: centre in
    pixels, full axes in arcsec, angle in degrees from +x towards +y. Khachiyan's algorithm on the convex hull of the
    pixel corners."""
    ys, xs = np.nonzero(region)
    corners = np.unique(np.concatenate([np.column_stack([xs + dx, ys + dy]) for dx in (-0.5, 0.5)
                                        for dy in (-0.5, 0.5)]), axis=0)
    points = corners[ConvexHull(corners).vertices]
    middle = points.mean(0)         # near zero the sums keep their digits
    weight = _ellipse_weights(points - middle, tolerance)
    centre = weight @ points
    delta = points - centre
    shape = np.linalg.inv((delta * weight[:, None]).T @ delta) / 2.0      # (p-c)^T shape (p-c) <= 1
    shape /= np.max(np.sum(delta @ shape * delta, axis=1))                # every corner inside
    values, vectors = np.linalg.eigh(shape)                              # ascending: the major axis first
    a, b = 2.0 / np.sqrt(values)
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    angle = (angle + 90.0) % 180.0 - 90.0
    return float(centre[0]), float(centre[1]), float(a * pixscale), float(b * pixscale), float(angle)


def inside_ellipse(shape, x, y, a, b, angle, pixscale):
    """pixels whose centre lies in the ellipse (x, y pixels; full axes a, b arcsec; angle degrees)"""
    yy, xx = np.indices(shape)
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    u = (xx - x) * c + (yy - y) * s
    v = -(xx - x) * s + (yy - y) * c
    return (u / (0.5 * a / pixscale)) ** 2 + (v / (0.5 * b / pixscale)) ** 2 <= 1.0 + 1e-9


def object_table(objects, found, image, pixscale):
    """the objects as the structured array of sep's that the preparation reads (a, b, theta: moments of the area)"""
    table = np.zeros(len(objects), dtype=OBJECT_COLUMNS)
    for k, (obj, area) in enumerate(zip(objects, found)):
        a, b, angle = moments_ellipse(area["region"], obj["x"], obj["y"], pixscale)
        values = image[area["region"]]
        table[k] = (obj["x"], obj["y"], 0.25 * a / pixscale, 0.25 * b / pixscale, np.radians(angle),
                    float(np.nansum(values)), float(np.nanmax(values)), 0, int(area["region"].sum()))
    return table


def segment_field(image, noise, psf_pix, pixscale, sigma_sky=0.0, masked=None, parts=()):
    """The whole detection on a sky-subtracted white image (NaN without data).

    parts: the images of the arms on the same grid; with fewer than two no component counts as secure.
    Returns (objects, segmap, areas, info): the two passes (large_pass, compact_pass), combined, and the areas; info
    holds the thresholds, and the detections on the noise images that fall on real ones.
    """
    large = large_pass(image, noise, LARGE_RADIUS_PSF * psf_pix, sigma_sky)
    compact = compact_pass(image, noise, psf_pix, large)
    secure = secure_split(compact["full"], compact["threshold"],
                          [arm_snr(part, psf_pix, noise.outline) for part in parts], psf_pix)
    patches = combine_passes(large, compact, psf_pix, secure)
    kept, found, segmap = areas(patches, np.isfinite(image), noise.outline, psf_pix, masked)
    info = dict(threshold_large=round(large["threshold"], 2), threshold_compact=round(compact["threshold"], 2),
                noise_on_sources_large=large["on_sources"], noise_on_sources_compact=compact["on_sources"],
                sigma_sky=float(sigma_sky), psf_arcsec=float(psf_pix * pixscale),
                n_large=sum(a["rule"] == "large" for a in found), n_compact=sum(a["rule"] == "compact" for a in found),
                n_truncated=sum(a["truncated"] for a in found),
                n_children=sum(a["parent"] >= 0 for a in found), n_blend=sum(a["blend"] for a in found))
    return object_table(kept, found, image, pixscale), segmap, found, info


def field_noise(infiles, image, header, outline, psf_pix, pixscale, maps_file, **apsob_flags):
    """NoiseMap of a field: the difference images of its exposures; with one exposure the error map of the white
    image (<head>_white_maps.fits) and the shared-fibre factor of the cube."""
    window = NOISE_WINDOW_PSF * psf_pix
    images = noise_images(infiles, image, header, None, pixscale, **apsob_flags)
    if images:
        return NoiseMap(outline, window, images=images)
    from PyAPS import aps_cube_corrections

    error = fits.getdata(maps_file, "ERROR").astype(float)
    ys, xs = np.nonzero(np.isfinite(image))
    eta = aps_cube_corrections.eta_by_size(str(aps_cube_corrections.reference_cube(infiles)),
                                           1 + ys * image.shape[1] + xs)
    return NoiseMap(outline, window, variance=np.where(np.isfinite(image), error ** 2, np.nan), eta=eta)


def arm_images(infiles, shape, corrections=(None, None), **apsob_flags):
    """the white images of the two arms on the grid of the cube, each with its sky residual removed (`corrections`,
    slit_correction of the views (None, 0) and (None, 1)); NaN without data. [] when the arms cannot be read."""
    from PyAPS import aps_ifu_collapse

    try:
        arms, ids = aps_ifu_collapse.load_arms(infiles, **apsob_flags)
    except Exception as err:
        print("WARNING: arm images not made: %s: %s" % (type(err).__name__, err))
        return []
    images = []
    for k, correction in enumerate(corrections[:len(arms)]):
        value = aps_ifu_collapse.to_grid(aps_ifu_collapse.collapse_view(arms, (None, k)).image, ids, shape)
        images.append(np.where(np.isfinite(value), value + (0.0 if correction is None else correction), np.nan))
    return images
