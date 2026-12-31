"""Signal and noise of the spaxels of an IFU patch, for the S/N the bins are made with.

One number for the light and one for the noise of a spaxel are taken from its spectrum over the wavelength ranges of the run
(aps_utils.configured_wlranges). A plain mean of flux and variance gives every pixel the same say, so the few pixels with
large errors (blue end, sky lines, arm ends) set the noise. Here the spectrum is cut into blocks of BLOCK pixels and

    signal  = sum_b W_b median_b(flux) / sum_b W_b          noise^2 = sum_b W_b median_b(variance) / sum_b W_b

- W_b is the sum of the channel weights of the block: channel width over the median variance of the patch in that channel, the
  weights of the APS white image (aps_ifu_collapse). A wavelength counts as much as it tells about the light.
- The weights are the SAME for all spaxels of a patch. The signal of a bin is then the sum of the signals of its spaxels and its
  variance the sum of their variances, which is what the binning uses. With weights of its own each spaxel would have its own
  bandpass, and a faint spaxel would follow its noise.
- The median in a block leaves out sky-line residuals, cosmic rays and narrow emission lines: this is the S/N of the continuum.
- Blocks with less than half of their channels (gaps, masks) are left out.

signal/noise is close to the rms over the spectrum of the S/N per pixel, the quantity the precision of a fit follows. Compared
with the scatter round the fits of binned spectra in doc/aps_ifu_ExGal.md.
"""
from __future__ import annotations

import numpy as np

from PyAPS import aps_ifu_collapse

#: pixels per block: 25 A in low resolution, 5 A in high resolution
BLOCK = 50


def spaxel_signal_noise(flux, error, wave, no_data=None):
    """(signal, noise, signal/noise) of every spaxel.

    flux, error : (n_wave, n_spaxel), error = standard deviation; a pixel with an error of `no_data` or more has no data
    (default: ExGalPrepare.NO_DATA_ERROR). signal and noise are NaN, and their ratio 0, for a spaxel without data."""
    if no_data is None:
        from PyAPS.ExGalPrepare import NO_DATA_ERROR as no_data
    flux, error = np.asarray(flux, dtype=float), np.asarray(error, dtype=float)
    good = np.isfinite(flux) & np.isfinite(error) & (error > 0) & (error < no_data)
    ivar = np.divide(1.0, error ** 2, out=np.zeros(error.shape), where=good)
    weight = aps_ifu_collapse.channel_weights(np.where(good, flux, 0.0).T, ivar.T, np.asarray(wave, dtype=float), "common")[0]
    del ivar
    used = np.flatnonzero(weight > 0)
    n_spaxel = flux.shape[1]
    total, light, variance = np.zeros(n_spaxel), np.zeros(n_spaxel), np.zeros(n_spaxel)
    for channels in np.array_split(used, max(used.size // BLOCK, 1)) if used.size else []:
        ok = good[channels]                             # the few channels first: large patches have 20 000 spaxels
        have = ok.mean(axis=0) >= 0.5
        if not have.any():
            continue
        w, ok = weight[channels].sum(), ok[:, have]
        f = np.nanmedian(np.where(ok, flux[channels][:, have], np.nan), axis=0)
        v = np.nanmedian(np.where(ok, error[channels][:, have] ** 2, np.nan), axis=0)
        total[have] += w
        light[have] += w * f
        variance[have] += w * v
    seen = total > 0
    signal, noise, snr = np.full(n_spaxel, np.nan), np.full(n_spaxel, np.nan), np.zeros(n_spaxel)
    signal[seen] = light[seen] / total[seen]
    noise[seen] = np.sqrt(variance[seen] / total[seen])
    snr[seen] = signal[seen] / noise[seen]
    return signal, noise, snr
