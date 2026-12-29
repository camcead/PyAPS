"""
Line-spread function of the binned spectra in the IFU star fits (aps_ifu_rvs, aps_ifu_ferre).

The templates of both codes have a Gaussian profile of fixed FWHM; the data have the FWHM curve of their bin. The model
is broadened by sqrt(data^2 - template^2). Where the data are sharper than the templates nothing can be done: the model
stays as it is, and `report` says for how much of the spectrum.
"""
import os
import re

import numpy as np

FWHM_TO_SIGMA = 1.0 / 2.354820045
FERRE_MIN_PIXELS = 0.01      # ferre.x divides by the width
_reported = set()            # setups whose mIFU -> MOS templates were logged


def extra_fwhm(data_fwhm, template_fwhm):
    """FWHM (Angstrom) that takes a template to the resolution of the data; 0 where the data are sharper"""
    data = np.asarray(data_fwhm, float)
    return np.sqrt(np.maximum(np.where(np.isfinite(data), data, 0.0) ** 2 - template_fwhm ** 2, 0.0))


def report(data_fwhm, template_fwhm, name):
    """one line for the log when part of the spectrum is sharper than the templates; returns that fraction"""
    sharper = float(np.mean(np.asarray(data_fwhm) < template_fwhm))
    if sharper > 0.01:
        print(f"    {name}: LSF {np.nanmedian(data_fwhm):.2f} A, templates {template_fwhm:.2f} A: "
              f"{100 * sharper:.0f}% of the pixels are sharper than the templates, model not broadened there")
    return sharper


def rvs_template_mode(template_lib, mode, setup):
    """
    The mode whose RVSpecFit templates are used: `mode` itself (LIFU, MIFU, MOS) if the library has them for this setup.
    mIFU fibres have the resolution of the MOS ones, so without templates of its own mIFU takes those of MOS (logged once
    per setup). Any other missing library is left to fail as before, under its own name.
    """
    mode = str(mode).upper()
    exists = lambda m: os.path.exists(os.path.join(str(template_lib), f"interp_{m}_{setup}.h5"))
    if mode != "MIFU" or exists(mode) or not exists("MOS"):
        return mode
    if setup not in _reported:
        _reported.add(setup)
        print(f"[RVS] no mIFU templates for {setup} in {template_lib}: the MOS templates are used")
    return "MOS"


def rvs_template_fwhm(mode, setup):
    """FWHM (Angstrom) of the RVSpecFit templates of a mode (LIFU, MIFU, MOS) and setup (REDL11 ...)"""
    from PyAPS.aps_rvs import estimate_sigma0_for_deconvolution
    resolution = 'HR' if re.match(r'(BLUE|GREEN|RED)H', str(setup)) else 'LR'
    return estimate_sigma0_for_deconvolution(mode, resolution) / FWHM_TO_SIGMA


def rvs_resolution(wave, data_fwhm, template_fwhm):
    """rvspecfit ResolMatrix that takes the templates to the resolution of the data"""
    from rvspecfit import spec_fit
    wave = np.asarray(wave, float)
    width = extra_fwhm(data_fwhm, template_fwhm) * FWHM_TO_SIGMA
    # a kernel much narrower than a pixel is the identity; zero is not allowed
    return spec_fit.construct_resol_mat(wave, width=np.maximum(width, 1e-3 * np.median(np.diff(wave))))


def grid_fwhm(header):
    """FWHM (Angstrom) written in the header of a FERRE grid (COMMENTSn = 'FWHM:1.8'), or None"""
    for key, value in header.items():
        found = re.search(r'FWHM\s*:\s*([0-9.]+)', str(value)) if str(key).startswith('COMMENTS') else None
        if found:
            return float(found.group(1))
    return None


def grid_wavelengths(header):
    """All wavelengths of a FERRE grid, as ferre.x convolves it: for a PCA grid those after decompression, sum(NPCA)"""
    first, step = (float(x) for x in header['WAVE'].split()[:2])
    pca = [int(x) for x in re.findall(r'\d+', str(header.get('NPCA', '')))]
    npix = sum(pca) if sum(pca) else int(header['NPIX'])
    wave = first + step * np.arange(npix)
    logw = int(header.get('LOGW') or 0)
    return 10.0 ** wave if logw == 1 else np.exp(wave) if logw == 2 else wave


def ferre_lsf(grids, wave, data_fwhm):
    """
    The LSF line of one spectrum for ferre.x (LSF = 14): FWHM in pixels of the grid, for every wavelength of every grid
    file in the order of SYNTHFILE. `grids` = [(wavelengths, FWHM)], `wave` and `data_fwhm` = the curve of the bin.
    With a PCA grid ferre.x convolves after decompression, so the wavelengths must be the full ones there too.
    """
    out = []
    for grid_wave, fwhm in grids:
        step = np.gradient(grid_wave)
        out.append(np.maximum(extra_fwhm(np.interp(grid_wave, wave, data_fwhm), fwhm) / step, FERRE_MIN_PIXELS))
    return np.concatenate(out)
