"""
Emission-line image of an IFU cube for seg2d: no line list, no redshift, no target type.

Every channel is asked one question: do more spaxels stick out above their local continuum than below it? Where
they do, the channels of that feature are summed into a map, the continuum beside the feature is taken off again,
and the feature is kept only if it forms patches on the sky that its mirror image does not. The sum of the kept
features, in units of its noise, is the line image. Noise, absorption and continuum structure are symmetric or
negative; the same rules applied to the sign-flipped residuals say how much passes by chance (``n_flipped``).

Sky: channels where the subtracted sky has a line, and the few night-sky and telluric bands of the instrument, are
never searched. A field in which the sign-flipped search finds as many features as the real one gives no image.
No median over spaxels is taken off a channel: in a galaxy that fills the field that median is the line itself.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import ndimage

# night sky emission and telluric absorption, observed wavelength (A); instrument knowledge, not a target line list
SKY_BANDS = ((5572.0, 5583.0), (5884.0, 5902.0), (6294.0, 6308.0), (6358.0, 6370.0), (6864.0, 6935.0),
             (7590.0, 7705.0))
END_A = 50.0              # dropped at both ends of an arm
BLOCK_A = 120.0           # block of the running-median continuum
SKY_LINE = 0.15           # a sky line: the subtracted sky stands this fraction of its continuum above it
CLIP = 3.0                # noise units beyond which a spaxel counts as sticking out
MIN_EXCESS = 0.005        # smallest excess (share of the spaxels) that can start a feature
MAD_FACTOR = 6.0
MAX_WIDTH_A = 40.0
SIDE_A = (6.0, 30.0)      # beside a feature: the local level taken off again
SPAXEL_SNR = 4.0
MIN_EW_A = 3.0            # a spaxel counts when the feature is this wide in units of its own continuum
MIN_PATCH = 12            # connected spaxels (0.5 arcsec): about half a fibre
MIN_SPAXELS = 20          # spaxels in such patches: one fibre
MIRROR = 3.0              # the feature needs this many times more spaxels than its negative mirror


def _continuum(flux, step):
    """running block median of (spaxel, channel), interpolated; NaN where not observed"""
    n, m = flux.shape
    block = max(int(round(BLOCK_A / step)), 30)
    count = max(m // block, 2)
    block = m // count
    centres = (np.arange(count) + 0.5) * block
    with np.errstate(all="ignore"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            medians = np.stack([np.nanmedian(flux[:, i * block:(i + 1) * block if i < count - 1 else m], axis=1)
                                for i in range(count)], axis=1)
    medians = np.nan_to_num(medians)
    x = np.arange(m)
    low = np.clip(np.searchsorted(centres, x) - 1, 0, count - 2)
    weight = np.clip((x - centres[low]) / (centres[low + 1] - centres[low]), 0, 1).astype("f4")
    return (medians[:, low] * (1 - weight) + medians[:, low + 1] * weight).astype("f4")


def _channels(wave, good, sky=None, ends=None):
    """True for the channels that may be searched; `sky` = the sky spectrum that was subtracted (1-D), which says
    where its residuals are"""
    first, last = ends or (wave[0], wave[-1])           # of the arm, not of the range that was read
    use = (wave > first + END_A) & (wave < last - END_A)
    for lo, hi in SKY_BANDS:
        use &= ~((wave >= lo) & (wave <= hi))
    use &= good.mean(axis=0) >= 0.5
    if sky is not None:
        sky = np.nan_to_num(np.asarray(sky, float))
        under = ndimage.percentile_filter(sky, 10, size=201, mode="nearest")
        level = float(np.median(under[under > 0])) if np.any(under > 0) else 0.0
        line = sky - under > SKY_LINE * np.maximum(under, level)
        use &= ~ndimage.binary_dilation(line, iterations=2)
    return use


def _patches(mask, ids, shape):
    """spaxels of `mask` (per spaxel) that lie in connected patches of at least MIN_PATCH on the sky"""
    image = np.zeros(shape[0] * shape[1], bool)
    image[ids - 1] = mask
    label, n = ndimage.label(image.reshape(shape))
    if not n:
        return 0
    size = ndimage.sum_labels(np.ones_like(label), label, np.arange(1, n + 1))
    return int(size[size >= MIN_PATCH].sum())


def _features(excess, use, floor):
    """(first, last) channel of every run above the threshold"""
    hot = use & (excess > floor)
    label, _ = ndimage.label(hot)
    return [(s[0].start, s[0].stop - 1) for s in ndimage.find_objects(label)]


def find_lines(arms, ids, shape, sign=1, sky=None, ends=None):
    """(lines, flux sum, variance sum) of the features of `arms` = [(wave, flux, ivar)], flux and ivar per spaxel.

    ``sign=-1`` searches the mirror image (the control)."""
    n_spaxels = len(ids)
    flux_sum, var_sum = np.zeros(n_spaxels), np.zeros(n_spaxels)
    lines = []
    for arm, (wave, flux, ivar) in enumerate(arms):
        step = float(np.median(np.diff(wave)))
        good = (ivar > 0) & np.isfinite(flux)
        values = np.where(good, flux, np.nan).astype("f4")
        continuum = _continuum(values, step)
        residual = values - continuum
        residual = np.where(good, residual, 0).astype("f4")
        weight = np.sqrt(np.where(good, ivar, 0)).astype("f4")
        z = residual * weight
        sample = z[:, ::7][good[:, ::7]]
        scale = 1.4826 * float(np.median(np.abs(sample))) if sample.size else 1.0
        z /= scale or 1.0
        use = _channels(wave, good, None if sky is None else sky[arm], ends[arm] if ends else None)
        if use.sum() < 50:
            continue
        excess = sign * ((z > CLIP).sum(axis=0) - (z < -CLIP).sum(axis=0)) / np.maximum(good.sum(axis=0), 1)
        base = float(np.median(excess[use]))
        spread = 1.4826 * float(np.median(np.abs(excess[use] - base)))
        floor = base + max(MIN_EXCESS, MAD_FACTOR * spread)
        for first, last in _features(excess, use, floor):
            width = (last - first + 1) * step
            if last == first or width > MAX_WIDTH_A:
                continue
            lo, hi = max(first - 1, 0), min(last + 1, len(wave) - 1)
            core = slice(lo, hi + 1)
            gap, far = int(round(SIDE_A[0] / step)), int(round(SIDE_A[1] / step))
            side = np.r_[np.arange(max(lo - far, 0), max(lo - gap, 0)),
                         np.arange(min(hi + gap, len(wave)), min(hi + far, len(wave)))]
            side = side[use[side]]
            here = good[:, core]
            used = here.sum(axis=1)
            with np.errstate(all="ignore"):
                level = residual[:, side].sum(axis=1) / np.maximum(good[:, side].sum(axis=1), 1) if side.size else 0.0
                line = sign * (residual[:, core].sum(axis=1) - level * used) * step
                variance = np.where(here, 1.0 / np.where(here, ivar[:, core], 1), 0).sum(axis=1) * step ** 2
                variance = variance * scale ** 2
                snr = np.where(variance > 0, line / np.sqrt(variance), 0)
                under = np.median(continuum[:, core], axis=1)
                wide = (under <= 0) | (np.abs(line) > MIN_EW_A * under)
            up = _patches((snr > SPAXEL_SNR) & wide, ids, shape)
            down = _patches((snr < -SPAXEL_SNR) & wide, ids, shape)
            if up < MIN_SPAXELS or up < MIRROR * down:
                continue
            peak = first + int(np.argmax(excess[first:last + 1]))
            lines.append(dict(wave=float(wave[peak]), width_A=float(width), n_spaxels=int(up),
                              excess=float(excess[peak])))
            flux_sum += line
            var_sum += variance
    lines.sort(key=lambda r: -r["n_spaxels"])
    return lines, flux_sum, var_sum


def image_of(arms, ids, shape, mask=None, sky=None, ends=None):
    """the result of :func:`line_image` from spectra already loaded"""
    if mask is not None:
        mask = np.asarray(mask, bool)
        if mask.shape != tuple(shape):
            raise ValueError("mask is %s, the white-image grid is %s" % (mask.shape, tuple(shape)))
        gone = mask.ravel()[ids - 1]
        arms = [(wave, flux, np.where(gone[:, None], 0, ivar)) for wave, flux, ivar in arms]
    lines, flux, variance = find_lines(arms, ids, shape, sky=sky, ends=ends)
    flipped = find_lines(arms, ids, shape, sign=-1, sky=sky, ends=ends)[0]
    if len(lines) <= len(flipped):                  # no better than chance: nothing
        lines = []
    out = dict(snr=None, flux=None, lines=lines, n_flipped=len(flipped))
    if not lines:
        return out
    observed = np.any([(ivar > 0).any(axis=1) for _wave, _flux, ivar in arms], axis=0) & (variance > 0)
    snr = np.where(observed, flux / np.sqrt(np.where(variance > 0, variance, 1)), np.nan)
    # in noise units of the image itself, so that one threshold means the same in every field: fibres are shared
    # between spaxels, which the summed variances do not know
    values = snr[observed]
    noise = 1.4826 * float(np.median(np.abs(values - np.median(values)))) if values.size else 0.0
    if noise > 0:
        snr = snr / noise
    for name, per_spaxel in (("flux", np.where(observed, flux, np.nan)), ("snr", snr)):
        image = np.full(shape[0] * shape[1], np.nan)
        image[ids - 1] = per_spaxel
        out[name] = image.reshape(shape)
    return out


def scaled(arms, ids, factors):
    """the spectra times the exposure factors (one (ny, nx) array per arm, arms in order of wavelength); detection
    only, the inverse variance goes with it"""
    order = sorted(range(len(arms)), key=lambda i: arms[i][0][0])
    out = list(arms)
    for k, i in enumerate(order):
        wave, flux, ivar = arms[i]
        f = np.asarray(factors[k], "f4").ravel()[ids - 1][:, None]
        good = np.isfinite(f) & (f > 0)
        f = np.where(good, f, 1)
        out[i] = (wave, flux * f, ivar / f ** 2)
    return out


def line_image(infiles, mask=None, **apsob_flags):
    """Line image of the cubes of one observation, on the grid of the white image (aps_ifu_collapse.cube_grid).

    ``mask``: 2-D bool on that grid, True = leave out (masked stars). Returns dict(snr, flux, lines, n_flipped);
    snr (in noise units of the image itself, NaN outside the observed or inside the mask) and flux are None when no
    feature passes, or no more features pass than in the sign-flipped control."""
    from PyAPS import aps_ifu_collapse

    shape, _header = aps_ifu_collapse.cube_grid(infiles)
    arms, ids = aps_ifu_collapse.load_arms(infiles, **apsob_flags)
    ids = np.asarray(ids, int)
    with warnings.catch_warnings():                 # the sky that L1 subtracted: cube before minus after
        warnings.simplefilter("ignore", RuntimeWarning)
        before = aps_ifu_collapse.load_arms(infiles, skysub=False, **apsob_flags)[0]
        sky = [np.nanmedian(np.where(b[2] > 0, b[1], np.nan) - np.where(a[2] > 0, a[1], np.nan), axis=0)
               for a, b in zip(arms, before)]
    del before
    try:
        from PyAPS import aps_ifu_expscale
    except ImportError:                             # a tree without the exposure scales
        aps_ifu_expscale = None
    if aps_ifu_expscale is not None:
        factors = aps_ifu_expscale.exposure_scale(infiles, **apsob_flags)["factor"]
        arms = scaled(arms, ids, factors)
    return image_of(arms, ids, shape, mask=mask, sky=sky, ends=aps_ifu_collapse.arm_ends(infiles))
