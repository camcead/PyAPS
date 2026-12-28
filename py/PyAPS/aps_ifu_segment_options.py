"""
The seg2d options of the IFU benchmark: four images (I0 to I3) times three detections (D1 to D3), all under the rule
for blends of aps_ifu_segment. Used by tools/ifu_bench_seg2d.py; the pipeline does not import this module.

Images. I0: today's white image, not filtered beyond SEP's own 3 x 3 kernel, gaps as zero. I1: the gap-aware
filtered white image. I2: I1 with weights times a source spectrum, three spectra, the highest S/N counts. I3:
chi of six bands each made as I1, for the detection only; area and centre from I1.

Detections. D1: the two passes of aps_ifu_segment (median of a large circle, then what is left). D2: one SEP pass
without deblending gives the parents, a deblended pass proposes children. D3: D2 at 1, 2 and 4 PSF widths, a parent
is the union of what overlaps. Every threshold is the one of 0.5 false detections per field on the noise images.
"""
import numpy as np
from scipy import ndimage, stats
from scipy.signal import fftconvolve

from PyAPS import aps_ifu_segment as seg

SEP_KERNEL = np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]) / 16.0
D3_WIDTHS = (1.0, 2.0, 4.0)        # in PSF widths


def blackbody(wave, temperature):
    """Planck f_lambda, arbitrary units; wave in Angstrom"""
    x = 1.4388e8 / (wave * temperature)
    return 1.0 / (wave ** 5 * np.expm1(x)) * 5500.0 ** 5 * np.expm1(1.4388e8 / (5500.0 * temperature))


# three fixed observed-frame shapes: an old galaxy (4500 K with half the light below 4000 A), a star-forming one
# (f_lambda ~ lambda^-1.5) and a hot star (20000 K)
SPECTRA = (lambda w: blackbody(w, 4500.0) * np.where(w < 4000.0, 0.5, 1.0),
           lambda w: (w / 5500.0) ** -1.5,
           lambda w: blackbody(w, 20000.0))


def bands(ranges):
    """six top-hat shapes: each arm's (first, last) wavelength cut in three"""
    out = []
    for low, high in ranges:
        edges = np.linspace(low, high, 4)
        out += [lambda w, a=a, b=b: ((w >= a) & (w < b)).astype(float) for a, b in zip(edges[:-1], edges[1:])]
    return out


class Channels:
    """One or several images with their noise, combined into one S/N map.

    images : the white images (NaN without data), one per channel
    nulls  : per channel, its difference images (the same sign patterns in every channel); [] with one exposure
    variances : per channel, the variance of the image, used with one exposure
    how    : 'one', 'max' (highest S/N of the channels) or 'chi' (root of the sum of squares)
    plain  : no gap-aware filtering (I0)
    """

    def __init__(self, outline, window, images, nulls, variances, how="one", plain=False, eta=None, sigma_sky=0.0):
        self.outline, self.window, self.how, self.plain = outline, window, how, plain
        self.images, self.nulls, self.sigma_sky = list(images), [list(n) for n in nulls], float(sigma_sky)
        self.variances, self.eta = list(variances), eta

    def filtered(self, image, kernel):
        if self.plain:
            return fftconvolve(np.nan_to_num(image), kernel, mode="same")
        return seg.filtered(image, kernel)

    def error(self, channel, kernel):
        nulls = self.nulls[channel]
        if nulls and self.plain:
            random = seg.local_rms([self.filtered(n, kernel) for n in nulls], self.outline, self.window)
        elif self.plain:
            variance = np.nan_to_num(self.variances[channel])
            random = np.where(self.outline, np.sqrt(np.maximum(fftconvolve(variance, kernel ** 2, mode="same"), 0)),
                              np.nan)
        else:
            random = seg.NoiseMap(self.outline, self.window, images=nulls,
                                  variance=None if nulls else self.variances[channel], eta=self.eta).of_filtered(kernel)
        return np.hypot(random, self.sigma_sky)

    def ratio(self, values, error):
        with np.errstate(invalid="ignore", divide="ignore"):
            out = values / error
        return np.where(self.outline & np.isfinite(out), out, 0.0)

    def combine(self, maps):
        if self.how == "max":
            return np.max(maps, axis=0)
        if self.how == "chi":
            return np.sqrt(np.sum(np.square(maps), axis=0))
        return maps[0]

    def maps(self, transform, error):
        """(real, noise maps of both signs) after `transform(image)` of every channel, over `error(channel)`"""
        errors = [error(c) for c in range(len(self.images))]
        real = self.combine([self.ratio(transform(i), e) for i, e in zip(self.images, errors)])
        each = [[self.ratio(transform(n), e) for n in nulls] for nulls, e in zip(self.nulls, errors)]
        noise = []
        for k in range(min(len(n) for n in each) if each else 0):
            for sign in ((1,) if self.how == "chi" else (1, -1)):
                noise.append(self.combine([sign * channel[k] for channel in each]))
        return real, noise

    def floor(self, elements, false=seg.FALSE_PER_FIELD):
        """the threshold of pure Gaussian noise for this statistic, `elements` independent places in the field"""
        if self.how == "chi":
            return float(stats.chi.isf(false / elements, df=len(self.images)))
        trials = elements * (len(self.images) if self.how == "max" else 1)
        return float(stats.norm.isf(false / trials))


def calibrate(channels, real, noise, element, find):
    """the lowest threshold, not below that of Gaussian noise, with at most 0.5 detections per noise map that are not
    on top of a real one; `find(stack of maps, threshold)` returns a label image"""
    threshold = channels.floor(max(channels.outline.sum() / float(element), 1.0))
    while noise and threshold < seg.THRESHOLD_MAX:
        count = 0
        for null, base in noise:
            labels = find(null, threshold)
            if labels.max():
                count += int(np.sum(np.asarray(ndimage.minimum(base, labels, np.arange(1, labels.max() + 1)))
                                    <= threshold))
        if count <= seg.FALSE_PER_FIELD * len(noise):
            break
        threshold += seg.THRESHOLD_STEP
    return threshold


def _objects(values, threshold, outline, deblend):
    objects, segmap = seg.extract(values, threshold, outline, seg.COMPACT_MINAREA, cont=0.005 if deblend else 1.0)
    return objects, segmap


def _union(maps, threshold, outline):
    """label image of the connected union of the undeblended detections of every map"""
    union = np.zeros(outline.shape, bool)
    for values in maps:
        union |= _objects(values, threshold, outline, False)[1] > 0
    return ndimage.label(union, structure=np.ones((3, 3)))[0]


def _patch(x, y, rule, region, parent=-1):
    return dict(x=float(x), y=float(y), rule=rule, region=region, parent=parent, blend=False)


def parents_and_children(labels, finest, threshold, outline, secure, rule):
    """patches of D2 and D3: every label is a patch; the deblended objects of the S/N map `finest` inside it are
    patches of their own where there are two or more and the split is secure"""
    objects, segmap = _objects(finest, threshold, outline, True)
    groups = {}
    for k in range(len(objects)):
        inside = labels[segmap == k + 1]
        inside = inside[inside > 0]
        if inside.size:
            groups.setdefault(int(np.bincount(inside).argmax()), []).append(k)
    patches = []
    weight = np.clip(finest, 0.0, None)
    for label in range(1, int(labels.max()) + 1):
        region = labels == label
        members = groups.get(label, [])
        if len(members) == 1:
            x, y = float(objects["x"][members[0]]), float(objects["y"][members[0]])
        else:
            ys, xs = np.nonzero(region)
            w = weight[region] if weight[region].sum() > 0 else np.ones(xs.size)
            x, y = float(np.sum(xs * w) / w.sum()), float(np.sum(ys * w) / w.sum())
        patches.append(_patch(x, y, rule, region))
        parent = len(patches) - 1
        if len(members) < 2:
            continue
        centres = [(float(objects["x"][k]), float(objects["y"][k])) for k in members]
        for i, k in enumerate(members):
            if secure(centres[i], centres[:i] + centres[i + 1:]):
                patches.append(_patch(*centres[i], rule, segmap == k + 1, parent=parent))
            else:
                patches[parent]["blend"] = True
    return patches


def detect(detection, channels, psf_pix, parts):
    """(patches, S/N map of the detection, thresholds) of D1, D2 or D3 on `channels`; `parts`: arm S/N maps"""
    outline = channels.outline
    psf_kernel = SEP_KERNEL if channels.plain else seg.psf_kernel(psf_pix)

    def scale_maps(kernel):
        return channels.maps(lambda i: channels.filtered(i, kernel), lambda c: channels.error(c, kernel))

    if detection == "D2":
        real, noise = scale_maps(psf_kernel)

        def find(values, threshold):
            return _objects(values, threshold, outline, False)[1]

        element = np.pi * (0.5 * psf_pix) ** 2
        threshold = calibrate(channels, real, [(n, real) for n in noise], element, find)
        secure = seg.secure_split(real, threshold, parts, psf_pix)
        patches = parents_and_children(find(real, threshold), real, threshold, outline, secure, "sep")
        return patches, real, dict(threshold=threshold)

    if detection == "D3":
        scales = [scale_maps(seg.psf_kernel(width * psf_pix)) for width in D3_WIDTHS]
        real = np.array([s[0] for s in scales])
        noise = [np.array([s[1][k] for s in scales]) for k in range(len(scales[0][1]))]
        base = real.max(axis=0)

        def find(values, threshold):
            return _union(values, threshold, outline)

        element = np.pi * (0.5 * psf_pix) ** 2
        threshold = calibrate(channels, real, [(n, base) for n in noise], element, find)
        secure = seg.secure_split(real[0], threshold, parts, psf_pix)
        patches = parents_and_children(find(real, threshold), real[0], threshold, outline, secure, "union")
        return patches, base, dict(threshold=threshold)

    if detection != "D1":
        raise ValueError("detection must be D1, D2 or D3")
    radius = seg.LARGE_RADIUS_PSF * psf_pix
    step = seg.MEDIAN_STEP
    medians = {}

    def median(image):
        if id(image) not in medians:
            medians[id(image)] = seg.median_filtered(image, radius, step)
        return medians[id(image)]

    def median_error(c):
        nulls = channels.nulls[c]
        if nulls:
            data = np.concatenate([median(n)[outline & np.isfinite(median(n))] for n in nulls])
            limit = seg.CLIP_SIGMA * seg._spread(data)
            random = float(np.sqrt(np.mean(np.minimum(np.abs(data), limit) ** 2)))
        else:
            circle = seg.disc(radius).astype(float)
            random = seg.MEDIAN_ERROR * seg.NoiseMap(outline, channels.window, variance=channels.variances[c],
                                                     eta=channels.eta).of_filtered(circle / circle.sum())
        return np.hypot(random, channels.sigma_sky)

    large_real, large_noise = channels.maps(median, median_error)

    def find_large(values, threshold):
        return seg.extract(values, threshold, outline, np.pi * radius ** 2, cont=1.0)[1]

    large_threshold = calibrate(channels, large_real, [(n, large_real) for n in large_noise], np.pi * radius ** 2,
                                find_large)
    large_objects, large_map = seg.extract(large_real, large_threshold, outline, np.pi * radius ** 2, cont=1.0)

    models = {id(i): np.nan_to_num(median(i)) for i in channels.images}
    for nulls in channels.nulls:
        for n in nulls:
            models[id(n)] = np.nan_to_num(median(n))
    kernel = seg.psf_kernel(psf_pix)
    error = {}

    def kernel_error(c):
        if c not in error:
            saved, channels.sigma_sky = channels.sigma_sky, 0.0     # the median takes the sky level off
            error[c] = channels.error(c, kernel)
            channels.sigma_sky = saved
        return error[c]

    real, noise = channels.maps(lambda i: channels.filtered(i - models[id(i)], kernel), kernel_error)
    full, _ = channels.maps(lambda i: channels.filtered(i, kernel), kernel_error)

    def find_compact(values, threshold):
        return _objects(values, threshold, outline, True)[1]

    threshold = calibrate(channels, real, [(n, real) for n in noise], np.pi * (0.5 * psf_pix) ** 2, find_compact)
    objects, segmap = _objects(real, threshold, outline, True)
    parents, parent_map = _objects(real, threshold, outline, False)
    secure = seg.secure_split(full, threshold, parts, psf_pix)
    patches = seg.combine_passes(dict(objects=large_objects, segmap=large_map),
                                 dict(objects=objects, segmap=segmap, parents=parents, parent_map=parent_map),
                                 psf_pix, secure)
    return patches, np.maximum(full, large_real), dict(threshold=threshold, threshold_large=large_threshold)


def area_from_first(patches, reference, snr):
    """I3: the detection decides which patches exist, area and centre come from the I1 patch of the same kind that
    overlaps most (`reference`), if there is one; a patch with none and no positive I1 light is dropped. `snr`: I1."""
    out, index, taken = [], {}, {}
    for k, patch in enumerate(patches):
        kind = patch["parent"] >= 0
        best, overlap = None, 0
        for j, other in enumerate(reference):
            common = int((patch["region"] & other["region"]).sum())
            if (other["parent"] >= 0) == kind and common > overlap:
                best, overlap = j, common
        if best is not None:
            if (best, kind) in taken:                 # two detections on one I1 patch are one patch
                index[k] = taken[(best, kind)]
                continue
            other = reference[best]
            new = dict(patch, x=other["x"], y=other["y"], region=other["region"])
            taken[(best, kind)] = len(out)
        elif np.mean(snr[patch["region"]]) > 0:
            new = dict(patch)
        else:
            continue
        index[k] = len(out)
        out.append(new)
    for new in out:
        new["parent"] = index.get(new["parent"], -1)
    return out


# ---------------------------------------------------------------- a galaxy that fills the field
CROWDED_SHARE = 0.5
RING_ARCSEC = 8.0       # width of the ring along the edge of the field
SECTORS, LIT_SECTORS, LIT_SIGMA = 8, 6, 3.0


def field_filled(image, variance, outline, sigma_sky, eta, pixscale):
    """(filled, sectors) for an image with the sky level at zero (NaN without data). The ring along the edge of the
    field is cut into sectors around the field's centre; a sector is lit when the median of its pixels is above 3 times
    its error (that of the median from the variance map, with the shared-fibre factor, and the sky error). The field is
    filled when 6 of the 8 are lit. sectors: [(median, error), ...], NaN where a sector has no data."""
    footprint = np.isfinite(image) & np.isfinite(variance)
    depth = ndimage.distance_transform_edt(np.pad(outline, 1))[1:-1, 1:-1]
    ring = footprint & (depth <= RING_ARCSEC / pixscale)
    ys, xs = np.nonzero(outline)
    yy, xx = np.indices(outline.shape)
    sector = ((np.arctan2(yy - ys.mean(), xx - xs.mean()) + np.pi) / (2 * np.pi) * SECTORS).astype(int) % SECTORS
    out, lit = [], 0
    for k in range(SECTORS):
        here = ring & (sector == k)
        n = int(here.sum())
        if n < seg.COMPACT_MINAREA:
            out.append((float("nan"), float("nan")))
            continue
        factor = float(np.ravel(eta(n))[0]) if eta is not None else 1.0
        error = np.hypot(seg.MEDIAN_ERROR * factor * np.sqrt(np.mean(variance[here]) / n), sigma_sky)
        value = float(np.median(image[here]))
        out.append((value, float(error)))
        lit += value > LIT_SIGMA * error
    return lit >= LIT_SECTORS, out


def smooth_share(image, region, psf_pix):
    """the share of the light of `region` that stays after a median over a circle of 2 PSF widths: near 1 for an
    extended object, near 0 where the light is in small sources (a crowded star field)"""
    light = np.clip(np.where(region, np.nan_to_num(image), 0.0), 0.0, None)
    model = np.clip(np.nan_to_num(seg.median_filtered(image, seg.LARGE_RADIUS_PSF * psf_pix)), 0.0, None)
    return float(model[region].sum() / light.sum()) if light.sum() > 0 else 0.0


def zero_level(image, variance, outline, sigma_sky, eta):
    """(level, median, error) for the zero sky choice. The level taken off is 0, unless the median of the image (NaN
    without data) is below zero by more than 3 times its error: light cannot do that, so it is a sky error, and the
    level is that median. The error is that of field_filled."""
    use = outline & np.isfinite(image) & np.isfinite(variance)
    n = int(use.sum())
    if n == 0:
        return 0.0, float("nan"), float("nan")
    factor = float(np.ravel(eta(n))[0]) if eta is not None else 1.0
    error = float(np.hypot(seg.MEDIAN_ERROR * factor * np.sqrt(np.mean(variance[use]) / n), sigma_sky))
    median = float(np.median(image[use]))
    return (median if median < -LIT_SIGMA * error else 0.0), median, error


def whole_field(patches, image, noise, psf_pix, stars, parts):
    """The patches of a filled field.

    The first is the parent of all: the whole field outline but the secure foreground stars (boolean mask). Sources on
    the galaxy are judged against the local light, not against its centre: they are what stands above the median of a
    circle of 2 PSF widths (the two passes of aps_ifu_segment). One that touches no other is a patch inside the parent.
    Sources that touch are one patch, and each is a further one only where the split between them is secure (else the
    patch is flagged). Of the option's own detections (`patches`), those away from the centre of the light and from
    every such source are kept too. Nothing takes a pixel from the parent.

    Where less than CROWDED_SHARE of the light is smooth (smooth_share) the field is filled by many small sources, not
    by one object: the first patch then has the rule "crowd", for its spectrum to be read as that of a crowded field,
    and the option's own detections are all kept unchanged inside it.
    """
    outline = noise.outline
    region = outline & ~stars
    weight = np.where(region, np.clip(np.nan_to_num(image), 0.0, None), 0.0)
    ys, xs = np.nonzero(region)
    w = weight[ys, xs] if weight[ys, xs].sum() > 0 else np.ones(xs.size)
    x, y = float(np.sum(xs * w) / w.sum()), float(np.sum(ys * w) / w.sum())
    if not region[int(round(y)), int(round(x))]:
        near = int(np.argmin((xs - x) ** 2 + (ys - y) ** 2))
        x, y = float(xs[near]), float(ys[near])
    if smooth_share(image, region, psf_pix) < CROWDED_SHARE:
        return [_patch(x, y, "crowd", region)] + [dict(p, parent=p["parent"] + 1 if p["parent"] >= 0 else 0)
                                                  for p in patches]
    out = [_patch(x, y, "field", region)]

    model = np.nan_to_num(seg.median_filtered(image, seg.LARGE_RADIUS_PSF * psf_pix))
    compact = seg.compact_pass(image, noise, psf_pix, dict(model=model))
    local = seg.secure_split(compact["snr"], compact["threshold"], parts, psf_pix)
    centres = [(float(o["x"]), float(o["y"])) for o in compact["objects"]]
    groups = {}
    for k in range(len(centres)):
        labels = compact["parent_map"][compact["segmap"] == k + 1]
        groups.setdefault(int(np.bincount(labels).argmax()), []).append(k)
    taken = np.zeros(outline.shape, bool)
    for label, members in sorted(groups.items()):
        whole = compact["parent_map"] == label if label else np.isin(compact["segmap"], [k + 1 for k in members])
        if not (whole & ~stars).any():
            continue
        taken |= whole
        if len(members) == 1:
            out.append(_patch(*centres[members[0]], "compact", whole, parent=0))
            continue
        source = compact["parents"][label - 1] if label else compact["objects"][members[0]]
        out.append(_patch(source["x"], source["y"], "compact", whole, parent=0))
        parent = len(out) - 1
        for k in members:
            if local(centres[k], [centres[m] for m in members if m != k]):
                out.append(_patch(*centres[k], "compact", compact["segmap"] == k + 1, parent=parent))
            else:
                out[parent]["blend"] = True
    for patch in patches:
        inside = patch["region"]
        if patch["parent"] < 0 and not inside[int(round(y)), int(round(x))] and not (inside & taken).any():
            out.append(dict(patch, parent=0))
    return out
