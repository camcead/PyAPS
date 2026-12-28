"""Cleaning flags on the single exposures of an IFU arm (step C2 of the seg3d benchmark).

A feature narrower than the instrument's line width cannot come from the sky or an object: it is what a cosmic ray
or a detector fault leaves in an extracted spectrum (the principle of van Dokkum 2001, PASP 113, 1420, applied to
spectra). Both signs are treated alike, so that a search run on sign-flipped data loses the same kind of pixel."""
import warnings

import numpy as np
from scipy import ndimage

#: a peak must stand this many sigma out of the noise
NARROW_SNR = 8.0
#: and its neighbours half a line width away must lie this many sigma below what a line of the instrument's width
#: would leave there
NARROW_MARGIN = 3.0


def pixel_noise(d: np.ndarray, iv: np.ndarray, floor_channels: int = 101) -> np.ndarray:
    """Error of every pixel of fibre x channel data: from the inverse variance, scaled up by the scatter measured
    over all fibres at that channel, so badly subtracted sky does not look like an event. inf without data."""
    ok = iv > 0
    z = np.where(ok, d * np.sqrt(np.where(ok, iv, 0)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # channels without any data
        q = 1.4826 * np.nanmedian(np.abs(z), axis=0)
    q = np.where(np.isfinite(q) & (q > 0), q, 1.0)
    q = np.maximum(np.maximum(q, ndimage.median_filter(q, size=floor_channels)), 1.0)
    return np.where(ok, q / np.sqrt(np.where(ok, iv, 1)), np.inf)


def narrow_features(d: np.ndarray, iv: np.ndarray, fwhm_channels: float, snr: float = NARROW_SNR,
                    margin: float = NARROW_MARGIN) -> np.ndarray:
    """Events narrower than the line width, either sign, in continuum-removed fibre x channel data.

    A peak of |d| above ``snr`` sigma is narrow when on both sides, ``k`` = half a line width away, the data lie
    below g |peak| - margin sigma, g being what a Gaussian line of the instrument's width leaves there. A peak
    next to a channel without data is not judged.

    Returns an int8 array: +1 or -1 at the peak of a positive or negative event, 0 elsewhere."""
    k = max(1, int(round(fwhm_channels / 2)))
    g = float(np.exp(-4 * np.log(2) * (k / fwhm_channels) ** 2))
    sigma = pixel_noise(d, iv)
    out = np.zeros(d.shape, np.int8)
    for sign in (1, -1):
        v = sign * d
        peak = (iv > 0) & (v > snr * sigma)
        peak[:, 1:] &= v[:, 1:] >= v[:, :-1]
        peak[:, :-1] &= v[:, :-1] > v[:, 1:]          # a flat top gives one peak
        for n in (-k, k):
            side = np.roll(v, -n, axis=1)
            known = np.roll(iv, -n, axis=1) > 0
            with np.errstate(invalid="ignore"):
                peak &= known & (side < g * v - margin * np.where(np.isfinite(sigma), sigma, 0))
        peak[:, :k] = peak[:, -k:] = False
        out[peak] = sign
    return out


def flag_width(flags: np.ndarray, d: np.ndarray, iv: np.ndarray, reach: int = 2, snr: float = 3.0) -> np.ndarray:
    """Pixels to leave out for the events of ``narrow_features``: the peak and the neighbours within ``reach``
    channels of the same sign above ``snr`` sigma. Boolean array."""
    sigma = pixel_noise(d, iv)
    bad = flags != 0
    for sign in (1, -1):
        seed = flags == sign
        grow = ndimage.maximum_filter1d(seed.astype(np.uint8), 2 * reach + 1, axis=1).astype(bool)
        bad |= grow & (sign * d > snr * sigma)
    return bad
