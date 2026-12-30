"""
Flux and peak of emission lines from the template weights of a pPXF fit (IFUExGalEMIPPXF, MOSExGalEMIPPXF).

pPXF fits the spectrum with sum_j w_j L_j, where L_j is a line template on the (finer) template grid, broadened by the
fitted dispersion. The flux of line j is therefore w_j times the integral of L_j over wavelength, whatever factor the
template was scaled by. Before 2026-12-29 the columns held w_j / scale, without the width of a pixel: FLUX was wrong by
scale^2 / pixel, AMPL and AON by scale (and by the broadening).
"""
import numpy as np

C_KMS = 299792.458
# strong emission lines of galaxies (air, Angstrom; not 3967.5, which is on stellar Ca H), kept out of the stellar fit that gives the continuum under the lines
STRONG_LINES = (3727.4, 3868.8, 4101.7, 4340.5, 4363.2, 4685.7, 4861.3, 4958.9, 5006.8, 5875.6, 6300.3, 6363.8,
                6548.0, 6562.8, 6583.5, 6716.4, 6730.8)
# He I 5876 is 730 km/s from Na D: its mask is narrower, and it is left in the fit that gives the stellar kinematics. Hiding
# part of Na D moved V by 23 km/s and SIGMA by 11 km/s in a massive galaxy without emission; a very strong He I line moves V by less
MAX_HALF_WIDTH = {5875.6: 400.0}
KINEMATIC_LINES = tuple(line for line in STRONG_LINES if line not in MAX_HALF_WIDTH)


def line_scales(lines, lam_temp, sigma, z=0.0):
    """
    Factors that turn the weights of line templates into fluxes and peaks.

    lines : array (npix, nline), the templates as given to pPXF (scaling included), one Gaussian per column
    lam_temp : array (npix), their rest wavelengths (Angstrom), equally spaced in ln(lambda)
    sigma : array (nline), fitted dispersion (km/s) of each line
    z : redshift the spectrum was shifted by. Its flux density is the observed one, not multiplied by 1 + z, so the
        observed line flux is the integral over rest wavelength times 1 + z.

    Returns (to_flux, to_peak): flux in units of the spectrum x Angstrom, and flux density at the top of the line as it
    is seen in the spectrum (instrument and gas broadening), in units of the spectrum.
    """
    lines = np.asarray(lines, float)
    lam_temp = np.asarray(lam_temp, float)
    step = np.log(lam_temp[-1] / lam_temp[0]) / (len(lam_temp) - 1)
    to_flux = (lines * (lam_temp * step)[:, None]).sum(axis=0) * (1.0 + z)
    total, top = lines.sum(axis=0), lines.max(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        own = total / (np.sqrt(2.0 * np.pi) * top)                   # width of the template, pixels
        seen = np.hypot(own, np.asarray(sigma, float) / (C_KMS * step))
        to_peak = np.where(top > 0, total / (np.sqrt(2.0 * np.pi) * seen), 0.0)
    return to_flux, to_peak


def weight_errors(matrix, error, goodpixels, nlines):
    """standard errors of the last `nlines` weights of a linear fit with columns `matrix`, kinematics held fixed"""
    design = np.asarray(matrix, float)[goodpixels] / np.asarray(error, float)[goodpixels, None]
    out = np.full(nlines, np.nan)
    used = np.flatnonzero((design != 0).any(axis=0))                 # a line outside the good pixels has no error
    inverse = np.sqrt(np.abs(np.diag(np.linalg.pinv(design[:, used].T @ design[:, used], hermitian=True))))
    all_columns = np.full(design.shape[1], np.nan)
    all_columns[used] = inverse
    out[:] = all_columns[-nlines:]
    return out


def continuum_pixels(goodpixels, lam, velocity=0.0, configs=None, half_width=800.0, key='EMI_MASK_STELLAR_FIT', default=1, lines=STRONG_LINES):
    """
    `goodpixels` without those within `half_width` (km/s; MAX_HALF_WIDTH for some) of the strong emission lines, for a fit with stars only.
    Used for the fit whose model is the continuum under the lines (key EMI_MASK_STELLAR_FIT, default 1): without it a
    strong Balmer line lifts the model and loses flux and width. And for the fit that gives the stellar kinematics (key
    PPXF_MASK_EMISSION, default 1, lines=KINEMATIC_LINES): very strong lines can move its velocity by hundreds of km/s.
    lam : rest wavelengths; velocity : of the stars (km/s).
    The mask is not used where it would leave less than a third of the pixels.
    """
    goodpixels = np.asarray(goodpixels, int)
    if not int((configs or {}).get(key, default)) or not len(goodpixels):
        return goodpixels
    speed = C_KMS * np.log(np.asarray(lam, float)[goodpixels, None] / np.array(lines)) - (velocity if np.isfinite(velocity) else 0.0)
    width = np.array([min(half_width, MAX_HALF_WIDTH.get(line, half_width)) for line in lines])
    keep = (np.abs(speed) > width).all(axis=1)
    return goodpixels[keep] if keep.sum() >= max(50, len(goodpixels) / 3) else goodpixels


def noise_at(lam, error, wave):
    """error spectrum at one wavelength; NaN outside the spectrum or where the error is not usable"""
    if not lam[0] <= wave <= lam[-1]:
        return np.nan
    value = error[np.argmin(np.abs(lam - wave))]
    return value if np.isfinite(value) and value > 0 else np.nan


def line_unit(density_unit):
    """unit of a line flux from the unit of the spectrum"""
    return density_unit.replace(' Angstrom)', ')') if ' Angstrom)' in density_unit else density_unit + ' Angstrom'


def switches(configs):
    """the parts of `emission_setup` that say how line fluxes, their errors and widths are derived; each has a config key"""
    out = {'flux_absolute': bool(int(configs.get('EMI_FLUX_ABSOLUTE', 1))),
           'mc_lines': bool(int(configs.get('EMI_MC_LINES', 1)))}
    if bool(int(configs.get('EMI_LSF_FULL', 1))):
        out['sigma_min'] = 1.0
    return out
