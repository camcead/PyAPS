"""Noise of the collapsed image and of an IFU cube, measured on spaxels without sources.

The error map of a collapsed image treats spaxels and wavelengths as independent. On blank sky the noise is
several times that at one spaxel and tens of times in an aperture of a few arcsec: neighbouring spaxels share
fibres, and part of each fibre's residual is the same at all wavelengths. The error of one spaxel in one channel
is much closer to the truth, but the error of an aperture still is not. Everything here is measured from the
data, so it holds however the variance of the cube is defined. See doc/aps_ifu_noisemodel.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal

DEFAULT_RADII = (0.25, 1.0, 2.0, 2.6, 3.0, 5.0)   # arcsec; 0.25 = one 0.5" spaxel
BACKGROUND_ARCSEC = 6.0     # Gaussian sigma of the slowly varying background taken off before measuring
MIN_VALUES = 200            # fewer pixels or apertures than this give no number
MIN_FRACTION = 0.5          # of an aperture that must be free (a cube without dithers has holes between fibres)


def robust_rms(values) -> float:
    """1.4826 x the median absolute deviation of the finite values; NaN with fewer than MIN_VALUES."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < MIN_VALUES:
        return float("nan")
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def free_pixels(image: np.ndarray, source_mask: np.ndarray | None = None, coverage: np.ndarray | None = None,
                min_coverage: float = 0.5, grow_pix: int = 2) -> np.ndarray:
    """Pixels with data and without a source: `source_mask` (True on sources) grown by `grow_pix` pixels."""
    free = np.isfinite(image)
    if coverage is not None:
        free &= np.asarray(coverage) >= min_coverage
    if source_mask is not None:
        sources = np.asarray(source_mask) > 0
        if grow_pix > 0:
            sources = ndimage.binary_dilation(sources, iterations=grow_pix)
        free &= ~sources
    return free


def background(image: np.ndarray, use: np.ndarray, sigma_pix: float) -> np.ndarray:
    """Gaussian-weighted mean of the pixels of `use` around each pixel; NaN where too few are near."""
    weight = ndimage.gaussian_filter(use.astype(float), sigma_pix)
    mean = ndimage.gaussian_filter(np.where(use, image, 0.0), sigma_pix)
    return np.divide(mean, weight, out=np.full(image.shape, np.nan), where=weight > 0.05)


def disk(radius_arcsec: float, pixscale: float) -> np.ndarray:
    """Pixels within `radius_arcsec` of a pixel centre (at least the pixel itself)."""
    n = int(np.ceil(radius_arcsec / pixscale))
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    return (np.hypot(x, y) * pixscale <= radius_arcsec + 1e-9).astype(float)


@dataclass
class NoiseCurve:
    """Noise of the mean flux in an aperture, against the aperture radius."""
    radius: np.ndarray          # arcsec
    rms: np.ndarray             # measured, in the units of the image; NaN where it cannot be measured
    expected: np.ndarray        # from the error map with independent pixels; NaN without an error map
    n: np.ndarray               # apertures used
    background_rms: float       # scatter of the slowly varying background that was taken off
    pixscale: float             # arcsec

    def _at(self, values: np.ndarray, radius: float) -> float:
        good = np.isfinite(values) & (values > 0)
        if not good.any():
            return float("nan")
        at, known = np.log(self.radius[good]), np.log(values[good])
        x = np.log(radius)
        if x < at[0] - 1e-9 or x > at[-1] + 1e-9:
            return float("nan")                              # no extrapolation
        return float(np.exp(np.interp(x, at, known)))        # log-log between the measured radii

    def rms_at(self, radius: float) -> float:
        """Noise of the MEAN in an aperture of this radius (arcsec)."""
        return self._at(self.rms, radius)

    def sum_rms_at(self, radius: float) -> float:
        """Noise of the SUM of the pixels in an aperture of this radius."""
        return self.rms_at(radius) * float(disk(radius, self.pixscale).sum())

    def factor_at(self, radius: float) -> float:
        """Measured noise over the noise expected from the error map, at this radius."""
        return self.rms_at(radius) / self._at(self.expected, radius)


def image_noise(image: np.ndarray, free: np.ndarray, pixscale: float, error: np.ndarray | None = None,
                radii=DEFAULT_RADII, background_arcsec: float | None = BACKGROUND_ARCSEC) -> NoiseCurve:
    """NoiseCurve of an image from its source-free pixels `free` (see free_pixels).

    The background (Gaussian `background_arcsec`, from the free pixels) is taken off first; None keeps it.
    Apertures are placed at every pixel where at least MIN_FRACTION of the disk is free."""
    image = np.asarray(image, dtype=np.float64)
    use = np.asarray(free, dtype=bool) & np.isfinite(image)
    radii = np.sort(np.asarray(radii, dtype=np.float64))
    rms = np.full(radii.size, np.nan)
    expected = np.full(radii.size, np.nan)
    number = np.zeros(radii.size, dtype=int)
    background_rms = float("nan")
    if use.any() and background_arcsec:
        level = background(image, use, background_arcsec / pixscale)
        use = use & np.isfinite(level)
        background_rms = robust_rms(level[use])
        image = image - np.where(use, level, 0.0)
    if use.sum() >= MIN_VALUES:
        values = np.where(use, image - np.median(image[use]), 0.0)
        variance = None
        if error is not None:
            variance = np.where(use & np.isfinite(error), np.asarray(error, dtype=np.float64) ** 2, 0.0)
        for i, radius in enumerate(radii):
            kernel = disk(radius, pixscale)
            count = np.rint(signal.fftconvolve(use.astype(float), kernel, mode="same"))
            whole = count >= MIN_FRACTION * kernel.sum()
            number[i] = int(whole.sum())
            if number[i] < MIN_VALUES:
                continue
            rms[i] = robust_rms(signal.fftconvolve(values, kernel, mode="same")[whole] / count[whole])
            if variance is not None:
                total = np.clip(signal.fftconvolve(variance, kernel, mode="same")[whole], 0.0, None)
                expected[i] = float(np.median(np.sqrt(total) / count[whole]))
    return NoiseCurve(radii, rms, expected, number, background_rms, float(pixscale))


# ----------------------------------------------------------------------
# Cubes
# ----------------------------------------------------------------------

def _blocks(wave: np.ndarray, block: float):
    edges = np.arange(wave[0], wave[-1] + block, block)
    for lo, hi in zip(edges[:-1], edges[1:]):
        channels = np.flatnonzero((wave >= lo) & (wave < hi))
        if channels.size >= 20:
            yield channels


def cube_noise(wave: np.ndarray, flux: np.ndarray, ivar: np.ndarray, free: np.ndarray, block: float = 100.0,
               remove_continuum: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """True over pipeline noise of one spaxel in one channel, per wavelength block.

    flux and ivar are (nspaxel, nwave); `free` marks the spaxels without sources. With remove_continuum each
    spaxel's own median of the block is taken off first (what a line search sees). Returns (mean wavelength of
    each block, factor); blocks with too little data are left out. Multiply the pipeline error by the factor."""
    wave = np.asarray(wave, dtype=np.float64)
    rows = np.flatnonzero(np.asarray(free, dtype=bool))
    centres, factors = [], []
    for channels in _blocks(wave, block):
        f = np.array(flux[np.ix_(rows, channels)], dtype=np.float64)
        iv = np.array(ivar[np.ix_(rows, channels)], dtype=np.float64)
        ok = np.isfinite(f) & np.isfinite(iv) & (iv > 0)
        have = ok.sum(axis=1) >= channels.size // 2
        if have.sum() < 10 or ok.sum() < MIN_VALUES:
            continue
        f = np.where(ok, f, np.nan)[have]
        ok, iv = ok[have], iv[have]
        if remove_continuum:
            f -= np.nanmedian(f, axis=1, keepdims=True)
        used = ok.any(axis=0)
        f, ok, iv = f[:, used], ok[:, used], iv[:, used]
        f -= np.nanmedian(f, axis=0)                  # what all free spaxels share (sky residual)
        factor = robust_rms(f[ok] * np.sqrt(iv[ok]))
        if np.isfinite(factor):
            centres.append(float(wave[channels].mean()))
            factors.append(factor)
    return np.asarray(centres), np.asarray(factors)


def channel_factor(wave: np.ndarray, centres: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """cube_noise's factors on every channel (linear between blocks); ones when there are none."""
    if len(centres) == 0:
        return np.ones(len(wave))
    return np.interp(wave, centres, factors)


def cube_aperture_factor(wave: np.ndarray, flux: np.ndarray, ivar: np.ndarray, aps_ids: np.ndarray,
                         free: np.ndarray, pixscale: float, radii=DEFAULT_RADII, width: int = 5,
                         nslices: int = 24, continuum: float = 300.0) -> tuple[np.ndarray, np.ndarray]:
    """How much the noise of an aperture exceeds the sum of independent spaxels, in narrow slices of the cube.

    `free` is the (ny, nx) image of spaxels without sources and `aps_ids` numbers the rows of flux as APSOB
    does (1 + iy*nx + ix). Each of `nslices` slices is the mean of `width` channels after each spaxel's median
    within +-continuum/2 A is taken off. Returns (radii, factor): the median over slices of the measured noise
    over the noise expected from ivar."""
    wave = np.asarray(wave, dtype=np.float64)
    ny, nx = free.shape
    index = np.asarray(aps_ids, dtype=int) - 1
    radii = np.sort(np.asarray(radii, dtype=np.float64))
    rows = []
    for centre in np.linspace(wave[0] + continuum / 2, wave[-1] - continuum / 2, nslices):
        near = np.flatnonzero(np.abs(wave - centre) <= continuum / 2)
        first = int(np.searchsorted(wave, centre)) - width // 2
        inner = np.arange(max(first, 0), min(first + width, wave.size))
        if near.size < 2 * width or inner.size < width:
            continue
        f = np.array(flux[:, near], dtype=np.float64)
        ok = np.isfinite(f) & np.isfinite(ivar[:, near]) & (np.asarray(ivar[:, near]) > 0)
        have = ok.sum(axis=1) >= near.size // 2
        if have.sum() < MIN_VALUES:
            continue
        level = np.full(len(f), np.nan)
        level[have] = np.nanmedian(np.where(ok[have], f[have], np.nan), axis=1)
        cut = np.array(flux[:, inner], dtype=np.float64)
        iv = np.array(ivar[:, inner], dtype=np.float64)
        good = np.isfinite(cut) & np.isfinite(iv) & (iv > 0)
        whole = good.all(axis=1) & have
        value = np.full(ny * nx, np.nan)
        error = np.full(ny * nx, np.nan)
        value[index[whole]] = cut[whole].mean(axis=1) - level[whole]
        error[index[whole]] = np.sqrt((1.0 / iv[whole]).sum(axis=1)) / width
        curve = image_noise(value.reshape(ny, nx), free, pixscale, error.reshape(ny, nx), radii)
        rows.append(curve.rms / curve.expected)
    if not rows:
        return radii, np.full(radii.size, np.nan)
    table = np.asarray(rows)
    factor = np.full(radii.size, np.nan)
    measured = np.isfinite(table).any(axis=0)
    factor[measured] = np.nanmedian(table[:, measured], axis=0)
    return radii, factor
