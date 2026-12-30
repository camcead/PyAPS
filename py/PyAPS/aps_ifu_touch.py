"""Detections of the IFU white image that touch each other (seg2d_touching = dip). See doc/aps_ifu_prepare.md.

The deblending of SEP can cut one object in two (a planetary nebula, a galaxy with bright arms) and can give a small
companion a crescent of its neighbour's halo, whose moments make a huge ellipse. Here, for pieces that touch:

* they are **one** object when the light between them dips by less than DIP_FRACTION of the fainter peak, or by less
  than DIP_SIGMA times the noise; two objects with a dip between them stay two, whatever touches both;
* a fainter piece that stays apart is measured by **its own light above the dip**; what lies below it belongs to the
  brighter one's halo and does not size the fainter one.

Both use the filtered image. No light is changed and nothing is added to or taken from a spectrum.
"""
import numpy as np
from scipy import ndimage

from PyAPS import aps_ifu_segment as seg

DIP_FRACTION = 0.2
DIP_SIGMA = 3.0


def measure(data, region):
    """x, y, a, b, theta, flux, peak, npix of the light in `region`, as SEP defines them (a, b: rms semi-axes)"""
    ys, xs = np.nonzero(region)
    light = np.clip(np.nan_to_num(data[ys, xs]), 0.0, None)
    weight = light if light.sum() > 0 else np.ones(len(xs))
    x, y = np.sum(weight * xs) / weight.sum(), np.sum(weight * ys) / weight.sum()
    xx = np.sum(weight * (xs - x) ** 2) / weight.sum() + 1.0 / 12
    yy = np.sum(weight * (ys - y) ** 2) / weight.sum() + 1.0 / 12
    xy = np.sum(weight * (xs - x) * (ys - y)) / weight.sum()
    half, diff = 0.5 * (xx + yy), np.hypot(0.5 * (xx - yy), xy)
    return dict(x=x, y=y, a=np.sqrt(half + diff), b=np.sqrt(max(half - diff, 1.0 / 12)),
                theta=0.5 * np.arctan2(2 * xy, xx - yy), flux=float(light.sum()), peak=float(light.max()),
                npix=len(xs))


def touching_pairs(segmap):
    """{(i, j), i < j} of the labels that have pixels side by side"""
    out = set()
    for a, b in ((segmap[1:], segmap[:-1]), (segmap[:, 1:], segmap[:, :-1]), (segmap[1:, 1:], segmap[:-1, :-1]),
                 (segmap[1:, :-1], segmap[:-1, 1:])):
        both = (a > 0) & (b > 0) & (a != b)
        out |= {(int(min(i, j)), int(max(i, j))) for i, j in zip(a[both], b[both])}
    return out


def resolve(data, segmap, objects, light, rms, fraction=DIP_FRACTION, sigma=DIP_SIGMA):
    """(objects, segmap, own) after the two rules. `data`: the sky-subtracted image (0 without data), `light`: the
    filtered one, `rms`: its pixel noise. `objects` keeps its columns; `own` is {row index: the region of a fainter
    touching object above its dip}, the pixels its ellipse is to be made from."""
    n = len(objects)
    if n < 2:
        return objects, segmap, {}
    light = np.nan_to_num(np.asarray(light, float))
    peak = {}
    for k in range(1, n + 1):
        here = np.where(segmap == k, light, -np.inf)
        y, x = np.unravel_index(int(np.argmax(here)), here.shape)
        peak[k] = (int(x), int(y), float(light[y, x]))
    group = {k: k for k in peak}

    def root(k):
        while group[k] != k:
            k = group[k]
        return k

    def dip(i, j):
        """(fainter, brighter, how far the light falls between their peaks, whether that is a real dip)"""
        faint, bright = (i, j) if peak[i][2] <= peak[j][2] else (j, i)
        depth = seg.prominence(light, peak[faint][:2], [peak[bright][:2]], 0.5)
        return faint, bright, depth, depth >= max(fraction * peak[faint][2], sigma * float(np.median(rms)))

    saddles, joins = [], []
    for i, j in touching_pairs(segmap):
        faint, bright, depth, real = dip(i, j)
        if real:
            saddles.append((faint, bright, peak[faint][2] - depth))
        else:
            joins.append((depth / max(peak[faint][2], 1e-30), faint, bright))
    # the shallowest dip first; a piece between two objects goes to one of them and never makes them one
    for _depth, faint, bright in sorted(joins):
        a, b = root(faint), root(bright)            # the brightest piece of each
        if a != b and not dip(a, b)[3]:
            low, high = (a, b) if peak[a][2] <= peak[b][2] else (b, a)
            group[low] = high
    heads = sorted({root(k) for k in peak})
    new = {head: index for index, head in enumerate(heads)}
    out = np.zeros_like(segmap)
    for k in peak:
        out[segmap == k] = new[root(k)] + 1
    merged = objects[[head - 1 for head in heads]].copy()
    for head, index in new.items():
        members = [k for k in peak if root(k) == head]
        if len(members) > 1:
            for name, value in measure(data, out == index + 1).items():
                if name in merged.dtype.names:
                    merged[name][index] = value
    level = {}
    for faint, bright, saddle in saddles:
        if root(faint) != root(bright):
            level[root(faint)] = max(level.get(root(faint), -np.inf), saddle)
    own = {}
    for head, saddle in level.items():
        index = new[head]
        labels, _n = ndimage.label((out == index + 1) & (light > saddle), structure=np.ones((3, 3)))
        x, y, _value = peak[head]
        if labels[y, x]:
            own[index] = labels == labels[y, x]
    return merged, out, own

