"""Cold and hot detection of an IFU white image (seg2d_region = coldhot). See doc/aps_ifu_prepare.md.

The two passes of GEMS and GALAPAGOS (Rix et al. 2004, ApJS 152, 163; Barden et al. 2012, MNRAS 422, 449), which keep
a galaxy with bright structure in one piece:

* **cold**: the image smoothed over COLD_SMOOTH beams, a large minimum area, no deblending. It fixes the large
  objects. Two of them that touch are separated only where the smoothed light dips between them (DIP_FRACTION of the
  fainter peak and DIP_SIGMA in S/N).
* **hot**: the compact pass of aps_ifu_segment (the image less its median over 2 beam widths, the beam filter, SEP's
  deblending). A hot source inside a cold object with extended light is a **child**: a patch of its own that takes
  nothing from the cold one, which is not a second galaxy. The one at the cold object's own peak is the object itself.
  A cold object whose light is compact (a star, a close pair) is replaced by its hot sources.

A child must show in each arm. Nothing is added or taken from any spectrum here: the result is patch areas.
"""
import heapq

import numpy as np
from scipy import ndimage

from PyAPS import aps_ifu_beam as beam
from PyAPS import aps_ifu_exclusion
from PyAPS import aps_ifu_segment as seg

# the settings of the cold pass and of the dip rule; to be fixed on half of the development fields
PARAMS = dict(cold_smooth=3.0,          # FWHM of the cold filter, beam widths
              cold_minarea=6.0,         # smallest cold object, beam areas
              cold_factor=1.0,          # cold threshold, times that of 0.5 false per field
              dip_fraction=0.6,         # a second peak: the saddle this share of its light below it
              dip_sigma=3.0)            # and this many times the noise of the smoothed image


def peaks_of(values, region, apart):
    """[(x, y)] of the local maxima of `values` inside `region`, at least `apart` pixels from each other, brightest
    first"""
    size = 2 * int(round(apart)) + 1
    masked = np.where(region, values, -np.inf)
    ys, xs = np.nonzero(region & (masked >= ndimage.maximum_filter(masked, size=size)))
    order = np.argsort(-values[ys, xs], kind="stable")
    out = []
    for i in order:
        if all(np.hypot(xs[i] - x, ys[i] - y) > apart for x, y in out):
            out.append((int(xs[i]), int(ys[i])))
    return out


def flood(values, region, seeds):
    """labels 1..len(seeds) of `region`, each pixel to the seed that reaches it first as the level is lowered"""
    labels = np.zeros(values.shape, np.int32)
    queue = []
    for k, (x, y) in enumerate(seeds, 1):
        heapq.heappush(queue, (-values[y, x], y, x, k))
    height, width = values.shape
    while queue:
        _level, y, x, k = heapq.heappop(queue)
        if labels[y, x]:
            continue
        labels[y, x] = k
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < height and 0 <= nx < width and region[ny, nx] and not labels[ny, nx]:
                heapq.heappush(queue, (-values[ny, nx], ny, nx, k))
    return labels


def dip_split(values, error, region, apart, fraction, sigma):
    """[(region, (x, y))]: `region` split into the structures that the light `values` dips between (noise `error`);
    one item, with the brightest place, when it does not"""
    peaks = peaks_of(values, region, apart)
    kept = peaks[:1]
    for x, y in peaks[1:]:
        depth = seg.prominence(values, (x, y), kept, 0.5)
        if depth >= max(fraction * values[y, x], sigma * error[y, x]):
            kept.append((x, y))
    if len(kept) < 2:
        ys, xs = np.nonzero(region)
        i = int(np.argmax(values[ys, xs]))
        return [(region, kept[0] if kept else (int(xs[i]), int(ys[i])))]
    labels = flood(values, region, kept)
    return [(labels == k, seed) for k, seed in enumerate(kept, 1) if (labels == k).any()]


def segment_field(image, noise, psf_pix, pixscale, parts=(), seeing=None, params=None):
    """(objects, segmap, areas, info) of a sky-subtracted white image (NaN without data), as aps_ifu_beam.parents
    gives them. `parts`: the images of the arms on the same grid (a child must show in each of two)."""
    p = dict(PARAMS, **(params or {}))
    outline = noise.outline
    beam_area = np.pi * (0.5 * psf_pix) ** 2
    margin = aps_ifu_exclusion.margin_arcsec(seeing)
    shining = np.clip(np.nan_to_num(image), 0.0, None)
    model = np.clip(np.nan_to_num(seg.median_filtered(image, seg.LARGE_RADIUS_PSF * psf_pix)), 0.0, None)

    # cold
    kernel = seg.psf_kernel(p["cold_smooth"] * psf_pix)
    cold = seg.snr_map(image, noise, kernel)
    error = noise.of_filtered(kernel)
    nulls = []
    for i in noise.images:
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = seg.filtered(i, kernel) / error
        nulls.append(np.where(outline & np.isfinite(ratio), ratio, 0.0))
    minarea = p["cold_minarea"] * beam_area

    def find(snr, threshold):
        return seg.extract(snr, threshold, outline, minarea, cont=1.0)

    element = np.pi * (0.5 * p["cold_smooth"] * psf_pix) ** 2
    threshold_cold = p["cold_factor"] * seg.calibrated_threshold(nulls, cold, outline, element, find)
    found_cold, map_cold = find(cold, threshold_cold)
    light = np.nan_to_num(seg.filtered(image, kernel))      # peaks and dips: of the light, not of its S/N
    large = []          # (region, (x, y) of its peak): the cold objects with extended light
    for k in range(1, len(found_cold) + 1):
        for region, (x, y) in dip_split(light, np.nan_to_num(error, nan=np.inf), map_cold == k,
                                        p["cold_smooth"] * psf_pix, p["dip_fraction"], p["dip_sigma"]):
            smooth = model[region].sum() >= beam.SMOOTH_SHARE * shining[region].sum()
            if smooth and region.sum() >= p["cold_minarea"] * beam_area:
                large.append((region, (x, y)))

    # hot
    compact = seg.compact_pass(image, noise, psf_pix, seg.large_pass(image, noise, seg.LARGE_RADIUS_PSF * psf_pix))
    objects_hot, map_hot = compact["objects"], compact["segmap"]
    arms = [seg.arm_snr(part - np.nan_to_num(seg.median_filtered(part, seg.LARGE_RADIUS_PSF * psf_pix)), psf_pix,
                        outline) for part in parts]      # without the light round a source: a galaxy's is no source
    yy, xx = np.indices(image.shape)

    def disc(x, y):
        return (np.hypot(xx - x, yy - y) <= 0.5 * psf_pix) & outline

    cold_map = np.zeros(image.shape, np.int32)
    for k, (region, _peak) in enumerate(large, 1):
        cold_map[region] = k
    alone, children = [], []        # hot sources outside every large object; (large index, x, y) inside one
    for k, found in enumerate(objects_hot, 1):
        x = int(np.clip(round(float(found["x"])), 0, image.shape[1] - 1))
        y = int(np.clip(round(float(found["y"])), 0, image.shape[0] - 1))
        host = cold_map[y, x]
        if not host:
            region = (map_hot == k) & (cold_map == 0)
            if region.sum() < 0.5 * beam_area:
                region |= disc(x, y) & (cold_map == 0)
            alone.append((region, (x, y)))
            continue
        px, py = large[host - 1][1]
        seen = len(arms) < 2 or all(a[disc(x, y)].max(initial=0.0) >= seg.PART_SIGMA for a in arms)
        if np.hypot(x - px, y - py) > psf_pix and seen:
            children.append((host - 1, x, y))

    rows, areas = [], []
    edge = outline & ~ndimage.binary_erosion(outline)
    footprint = np.isfinite(image)

    def add(region, x, y, rule, parent, smooth, blend=False):
        region = region & footprint
        if not region.any():
            return False
        if not region[y, x]:
            ys, xs = np.nonzero(region)
            i = int(np.argmin((xs - x) ** 2 + (ys - y) ** 2))
            x, y = int(xs[i]), int(ys[i])
        rows.append(beam._object(region, x, y, image, pixscale))
        areas.append(dict(region=region, rule=rule, truncated=bool((region & edge).any()), parent=parent, blend=blend,
                          smooth=smooth, centre=(x, y), margin=margin, peaks=[]))
        return True

    for region, (x, y) in large:
        add(region, x, y, "parent", -1, True)
    n_large = len(areas)
    for region, (x, y) in alone:
        add(region, x, y, "parent", -1, False)
    n_parents = len(areas)
    for host, x, y in children:
        add(disc(x, y) & large[host][0], x, y, "child", host, False)
    segmap = np.zeros(image.shape, np.int32)
    for k in range(len(areas) - 1, -1, -1):         # parents over children: a child takes nothing
        segmap[areas[k]["region"]] = k + 1
    info = dict(psf_arcsec=round(float(psf_pix * pixscale), 3), margin_arcsec=round(float(margin), 3),
                threshold_cold=round(float(threshold_cold), 3), threshold_hot=round(float(compact["threshold"]), 3),
                n_large=n_large, n_parents=n_parents, n_children=len(areas) - n_parents,
                **{k: float(v) for k, v in p.items()})
    return beam._objects(rows), segmap, areas, info
