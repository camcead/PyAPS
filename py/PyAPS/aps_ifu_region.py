"""
Patch areas grown from the data (``seg2d_region = grown``), in place of an enlarged ellipse.

Each detection of seg2d gets a region of spaxels that follows the shape of its light, grows no further than the data
show light, and never takes a pixel of another detection, a star mask or a blank. There is no size factor.

compact   (size at most ``COMPACT_PSF`` x the field PSF, or a catalogue star): pixels are added in order of brightness
          from the peak, and the area is the smallest that reaches ``SNR_FRACTION`` of the best S/N of the summed light,
          but at least one resolution element (a fibre with the seeing).
resolved  (everything else): rings one fibre wide are grown from the detection's own pixels, following its shape. A
          ring is detected when its mean surface brightness is at least ``RING_SIGMA`` times its noise; growth stops
          after ``MISSES`` undetected rings in a row. A patch whose next ring lies half outside the field is marked
          ``field_end``: its area is then a lower limit.

An undithered cube has gaps between its fibres. They are part of the field (growth and the watershed pass through
them, and they do not make a patch reach its edge) but hold no data.

Where two sources meet, the watershed of the smoothed image divides them. The noise of any set of pixels is measured
on the exposure-difference images (aps_ifu_noise), by moving the same set of pixels over them, so that the
correlation between spaxels is counted; the uncertainty of the sky level, from the sky fibres, is added in
quadrature.
"""
import heapq

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

COMPACT_PSF = 1.3       # a detection no larger than this many PSF widths is compact
SNR_FRACTION = 0.98     # compact: smallest area with this fraction of the best S/N
RING_SIGMA = 3.0        # resolved: a ring is detected above this many times its noise
MISSES = 2              # resolved: undetected rings in a row that end the growth
RING_ARCSEC = 2.6       # ring width: one LIFU fibre
MIN_SHIFTS = 16         # positions of a pixel set on the noise images for a measured noise
GAP_PX = 4              # half-width of the largest gap between fibres that is part of the field (undithered cubes)
_FWHM = 2.3548          # Gaussian FWHM per second-moment width


class AreaNoise:
    """Noise of the mean of the white image over a set of pixels.

    noise_images : exposure-difference images, scaled to the white image (NaN where no fibre reaches)
    zero         : uncertainty of the sky level per pixel, in the units of the image
    sigma_pix, eta : used without noise images (one exposure): noise of one pixel, and the shared-fibre factor as a
                   function of the number of pixels (aps_cube_corrections.eta_by_size)
    """

    def __init__(self, noise_images=(), zero=0.0, sigma_pix=None, eta=None):
        self.images = [np.asarray(i, dtype=float) for i in noise_images]
        self.zero = float(zero)
        self.sigma_pix, self.eta = sigma_pix, eta
        self.gaps = None        # blank pixels inside the field
        if not self.images and sigma_pix is None:
            raise ValueError("AreaNoise needs noise images or the noise of one pixel")

    def _moved(self, kernel, count):
        """rms of the mean over the data pixels under `kernel` at every position on the noise images that holds about
        `count` of them, or None with too few positions"""
        total, squares = 0, 0.0
        flipped = kernel[::-1, ::-1].astype(float)
        for image in self.images:
            have = np.isfinite(image)
            if min(have.shape) < 1:
                continue
            sums = fftconvolve(np.where(have, image, 0.0), flipped, mode="full")
            covered = fftconvolve(have.astype(float), flipped, mode="full")
            full = covered >= 0.9 * count
            means = sums[full] / covered[full]
            total += means.size
            squares += float(np.sum(means ** 2))
        # positions closer than the set itself are not independent
        independent = total * 1.0 / count
        return None if total < MIN_SHIFTS or independent < 2 else float(np.sqrt(squares / total))

    def random(self, mask):
        """the random part of the noise of the mean over `mask`"""
        n = int(mask.sum())
        if n == 0:
            return np.inf
        if not self.images:
            eta = 1.0 if self.eta is None else float(np.ravel(self.eta(n))[0])
            return eta * self.sigma_pix / np.sqrt(n)
        if self.gaps is not None and self.gaps.any():
            mask = mask | (ndimage.binary_dilation(mask, structure=_disc(GAP_PX)) & self.gaps)
        ys, xs = np.nonzero(mask)
        kernel = np.zeros((ys.max() - ys.min() + 1, xs.max() - xs.min() + 1), bool)
        kernel[ys - ys.min(), xs - xs.min()] = True
        measured = self._moved(kernel, n)
        if measured is not None:
            return measured
        # the set is too large for the field: a disc that still fits, scaled with the number of pixels
        size = max(int(np.isfinite(self.images[0]).sum()) // 16, 1)
        radius = max(int(np.sqrt(min(size, n) / np.pi)), 1)
        yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
        disc = xx ** 2 + yy ** 2 <= radius ** 2
        small = self._moved(disc, int(disc.sum() * min(n / max(mask.sum(), 1), 1.0)))
        if small is None:
            small = float(np.sqrt(np.nanmean(np.square(self.images[0])) / disc.sum()))
        return small * np.sqrt(disc.sum() / n)

    def mean(self, mask):
        return float(np.hypot(self.random(mask), self.zero))


def basins(smoothed, segmap, footprint):
    """label image: every pixel of the footprint goes to the detection from which it is reached going downhill
    (priority flood from all segments, brightest first), so that two sources are divided along the watershed"""
    out = np.where(footprint, segmap, 0).astype(np.int32)
    ny, nx = out.shape
    heap, order = [], 0

    def push(y, x, label):
        nonlocal order
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            v, u = y + dy, x + dx
            if 0 <= v < ny and 0 <= u < nx and footprint[v, u] and not out[v, u]:
                heapq.heappush(heap, (-smoothed[v, u], order, v, u, label))
                order += 1

    for y, x in zip(*np.nonzero(out)):
        push(y, x, out[y, x])
    while heap:
        _, _, y, x, label = heapq.heappop(heap)
        if not out[y, x]:
            out[y, x] = label
            push(y, x, label)
    return out


def _disc(radius):
    r = int(np.ceil(radius))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return xx ** 2 + yy ** 2 <= radius ** 2 + 1e-9


def field_outline(footprint):
    """the field: the pixels with data and the gaps between fibres"""
    pad = GAP_PX + 1
    closed = ndimage.binary_closing(np.pad(footprint, pad), structure=_disc(GAP_PX))
    return ndimage.binary_fill_holes(closed)[pad:-pad, pad:-pad] | footprint


def grow_resolved(image, seed, allowed, footprint, noise, step_px, outline=None):
    """(region, info) of a resolved source: rings of width `step_px` grown from `seed` while they show light.
    `allowed` and `outline` include the gaps between fibres; only pixels of `footprint` (with data) are measured and
    returned"""
    pad = max(image.shape)
    grown = np.pad(seed, pad)
    inside, open_ = np.pad(footprint if outline is None else outline, pad), np.pad(allowed, pad)
    data = np.pad(footprint, pad)
    values = np.pad(np.where(footprint, image, 0.0), pad)
    ring_shape = _disc(step_px)
    crop = (slice(pad, -pad), slice(pad, -pad))
    region = grown.copy()
    misses, field_end, level, rings, detected = 0, False, np.nan, 0, 0
    while True:
        around = ndimage.binary_dilation(grown, structure=ring_shape) & ~grown
        if not around.any():
            break
        if np.mean(~inside[around]) > 0.5:
            field_end = True
        ring = around & open_
        if not ring.any():
            break
        grown |= ring
        ring &= data
        if not ring.any():
            continue
        rings += 1
        mean = float(np.mean(values[ring]))
        if mean >= RING_SIGMA * noise.mean(ring[crop]):
            region, misses, level, detected = grown.copy(), 0, mean, rings
        else:
            misses += 1
            if misses >= MISSES:
                break
    return region[crop] & footprint, dict(rule="resolved", field_end=field_end, level=level, rings=detected)


def grow_compact(image, smoothed, peak, allowed, noise, max_pixels, min_pixels=1, footprint=None):
    """(region, info) of a compact source: pixels added from the peak in order of brightness, and the smallest area,
    of at least `min_pixels`, with SNR_FRACTION of the best S/N of the sum"""
    ny, nx = image.shape
    taken, order, seen = [], 0, np.zeros(image.shape, bool)
    heap = [(-smoothed[peak], 0, peak[0], peak[1])]
    seen[peak] = True
    while heap and len(taken) < max_pixels:
        _, _, y, x = heapq.heappop(heap)
        if footprint is None or footprint[y, x]:
            taken.append((y, x))
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            v, u = y + dy, x + dx
            if 0 <= v < ny and 0 <= u < nx and allowed[v, u] and not seen[v, u]:
                seen[v, u] = True
                order += 1
                heapq.heappush(heap, (-smoothed[v, u], order, v, u))
    ys, xs = np.array(taken).T
    total = np.cumsum(image[ys, xs])
    step = max(len(taken) // 40, 1)
    sizes = sorted(set(range(min(max(min_pixels, 1), len(taken)), len(taken) + 1, step)) | {len(taken)})
    snr, mask = [], np.zeros(image.shape, bool)
    done = 0
    for n in sizes:
        mask[ys[done:n], xs[done:n]] = True
        done = n
        snr.append(total[n - 1] / n / noise.mean(mask))
    snr = np.array(snr)
    best = float(snr.max())
    n = sizes[int(np.argmax(snr >= SNR_FRACTION * best))] if best > 0 else sizes[0]
    region = np.zeros(image.shape, bool)
    region[ys[:n], xs[:n]] = True
    return region, dict(rule="compact", field_end=False, level=float(total[n - 1] / n), rings=0)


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


def psf_fraction(region, x0, y0, sigma_pix):
    """share of a Gaussian PSF centred on (x0, y0) that falls on the pixels of `region`"""
    ys, xs = np.nonzero(region)
    r2 = (xs - x0) ** 2 + (ys - y0) ** 2
    return float(np.sum(np.exp(-0.5 * r2 / sigma_pix ** 2)) / (2 * np.pi * sigma_pix ** 2))


def grow_regions(image, segmap, objects, noise, pixscale, psf_arcsec, masked=None, stars_xy=(), only=None):
    """One region per object of `segmap` (label = index in `objects` + 1).

    image    : the sky-subtracted white image, NaN where no fibre reaches
    objects  : the detections (x, y, a, b in pixels: centre and second-moment semi-widths)
    masked   : pixels no patch may take (star masks)
    stars_xy : positions of catalogue stars; a detection holding one is compact
    only     : indices of the objects to grow (all when None); the others still bound them
    Returns a list in the order of `objects`: dict(region, rule, field_end, level, rings, excluded_share,
    psf_fraction); psf_fraction is that of a compact area (NaN for a resolved one).
    """
    footprint = np.isfinite(image)
    outline = field_outline(footprint)
    noise.gaps = outline & ~footprint
    values = np.where(footprint, image, 0.0)
    sigma = max(psf_arcsec / pixscale / _FWHM, 1.0)
    weight = ndimage.gaussian_filter(footprint.astype(float), sigma)
    smoothed = ndimage.gaussian_filter(values, sigma) / np.maximum(weight, 1e-3)     # gaps do not count as zero
    owner = basins(smoothed, segmap, outline)
    step_px = RING_ARCSEC / pixscale
    free = outline if masked is None else outline & ~masked
    out = []
    for index, obj in enumerate(objects):
        label = index + 1
        seed = (segmap == label) & free & footprint
        if not seed.any() or (only is not None and index not in only):
            out.append(None)
            continue
        allowed = free & (owner == label) & ((segmap == 0) | (segmap == label))
        star = any(0 <= int(round(y)) < image.shape[0] and 0 <= int(round(x)) < image.shape[1]
                   and segmap[int(round(y)), int(round(x))] == label for x, y in stars_xy)
        width = _FWHM * np.sqrt(float(obj["a"]) * float(obj["b"])) * pixscale
        if star or width <= COMPACT_PSF * psf_arcsec:
            peak = np.unravel_index(np.argmax(np.where(seed, smoothed, -np.inf)), image.shape)
            limit = int(np.pi * (2.0 * psf_arcsec / pixscale) ** 2)
            element = int(round(np.pi * (0.5 * psf_arcsec / pixscale) ** 2))    # one fibre with the seeing
            region, info = grow_compact(values, smoothed, peak, allowed, noise, max(limit, element), element,
                                        footprint)
        else:
            region, info = grow_resolved(values, seed, allowed, footprint, noise, step_px, outline)
        # light of other detections enclosed by the region, which the patch does not get
        enclosed = ndimage.binary_fill_holes(region) & (segmap > 0) & (segmap != label)
        kept, lost = float(values[region].sum()), float(values[enclosed].sum())
        info["excluded_share"] = lost / (kept + lost) if kept + lost > 0 else 0.0
        info["psf_fraction"] = psf_fraction(region, float(obj["x"]), float(obj["y"]),
                                            psf_arcsec / pixscale / _FWHM) if info["rule"] == "compact" else np.nan
        info["region"] = region
        out.append(info)
    return out


def field_noise(infiles, white, header, mask, pixscale, sigma_pix, **apsob_flags):
    # header: of the white image (its WCS places the fibres of the single exposures)
    """AreaNoise of a field: exposure-difference images scaled to the white image and the uncertainty of the sky
    level from the sky fibres; with one exposure the pixel noise and the shared-fibre factor of the cube, and the
    same error of the sky level (a fibre value is in the units of the white image)."""
    from PyAPS import aps_cube_corrections, aps_ifu_collapse, aps_ifu_noise

    groups = aps_ifu_noise.exposure_groups(infiles)
    exposures, sky = [], []
    for files in groups:
        try:
            arms, _ids, (ra, dec, targuse) = aps_ifu_collapse.load_arms(files, fibres=True, **apsob_flags)
            values = aps_ifu_collapse.collapse_spectra(arms).image
        except Exception as err:
            print("WARNING: patch areas: exposure %s not used: %s: %s" % (files, type(err).__name__, err))
            continue
        good = np.isfinite(values) & np.isfinite(ra) & np.isfinite(dec)
        exposures.append((ra[good & (targuse != "S")], dec[good & (targuse != "S")], values[good & (targuse != "S")]))
        fibres = values[good & (targuse == "S")]
        if fibres.size > 2:
            spread = 1.4826 * np.median(np.abs(fibres - np.median(fibres)))
            sky.append(float(spread / np.sqrt(fibres.size)))
    images, factor = [], None
    if len(exposures) > 1:
        raw = aps_ifu_noise.signed_images(exposures, white, header, white.shape)
        factors = []
        for image in raw:
            scaled = aps_ifu_noise.scale_to([image], white, mask, pixscale)
            if scaled:
                images.append(scaled[0])
                factors.append(float(np.nanstd(scaled[0]) / np.nanstd(image)))
        factor = float(np.median(factors)) if factors else None
    # sky level of the stack: the exposures' uncertainties combined, in the units of the image (without noise
    # images, one exposure, the fibre values are already in them)
    zero = float(np.sqrt(np.sum(np.square(sky))) / len(sky) * (factor or 1.0)) if sky else 0.0
    if not sky:
        print("WARNING: patch areas: no sky fibres read; the error of the sky level is not included")
    if images:
        return AreaNoise(images, zero=zero)
    ys, xs = np.nonzero(np.isfinite(white))
    eta = aps_cube_corrections.eta_by_size(str(infiles[0]), 1 + ys * white.shape[1] + xs)
    return AreaNoise(zero=zero, sigma_pix=float(sigma_pix), eta=eta)
