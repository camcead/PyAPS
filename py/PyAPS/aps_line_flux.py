"""
Flux and peak of emission lines from the template weights of a pPXF fit (IFUExGalEMIPPXF, MOSExGalEMIPPXF).

pPXF fits the spectrum with sum_j w_j L_j, where L_j is a line template on the (finer) template grid, broadened by the
fitted dispersion. The flux of line j is therefore w_j times the integral of L_j over wavelength, whatever factor the
template was scaled by. Before 2026-12-29 the columns held w_j / scale, without the width of a pixel: FLUX was wrong by
scale^2 / pixel, AMPL and AON by scale (and by the broadening).
"""
import re

import numpy as np

C_KMS = 299792.458
# strong emission lines of galaxies (air, Angstrom; not 3967.5, which is on stellar Ca H), kept out of the stellar fit that gives the continuum under the lines
STRONG_LINES = (3727.4, 3868.8, 4101.7, 4340.5, 4363.2, 4685.7, 4861.3, 4958.9, 5006.8, 5875.6, 6300.3, 6363.8,
                6548.0, 6562.8, 6583.5, 6716.4, 6730.8)
# He I 5876 is 730 km/s from Na D: its mask is narrower, and it is left in the fit that gives the stellar kinematics. Hiding
# part of Na D moved V by 23 km/s and SIGMA by 11 km/s in a massive galaxy without emission. A very strong He I line can move SIGMA by more: the
# stellar fit of IFU bins leaves it out where the bin shows it (IFUExGalPPXF.without_helium)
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
    if not switch_on(configs, key, default) or not len(goodpixels):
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


def observed_lines(lines, lam_temp, velocity, sigma, lam, goodpixels, waves):
    """
    True for each line that the good pixels really cover. A line whose centre lies in a gap is fitted to a few pixels of its
    wing, or to none, and its flux can then be anything.

    lines, lam_temp : the line templates, as in `line_scales`; velocity, sigma : fitted, km/s, one per line; waves : rest
    wavelengths of the lines; lam, goodpixels : of the fitted spectrum.
    A line counts as observed if (1) a good pixel lies within one width of its centre and (2) the good pixels hold at least
    15 per cent of the weight of its profile (the squared profile, which is what a fit uses). The width is that of the line
    in the spectrum, but with at most 150 km/s for the gas: the fitted width of a line in a gap can be anything too.
    """
    lines, lam, velocity = np.asarray(lines, float), np.asarray(lam, float), np.asarray(velocity, float)
    good = np.zeros(len(lam), bool)
    good[np.asarray(goodpixels, int)] = True
    speed = C_KMS * np.log(lam)
    step_temp = C_KMS * np.log(lam_temp[-1] / lam_temp[0]) / (len(lam_temp) - 1)
    step = (speed[-1] - speed[0]) / (len(lam) - 1)
    own = np.zeros(lines.shape[1])
    top = lines.max(axis=0)
    np.divide(lines.sum(axis=0) * step_temp, np.sqrt(2.0 * np.pi) * top, out=own, where=top > 0)      # km/s
    out = np.zeros(lines.shape[1], bool)
    for j, wave in enumerate(waves):
        if not (np.isfinite(wave) and wave > 0 and np.isfinite(velocity[j]) and np.isfinite(sigma[j]) and good.any()):
            continue
        away = np.abs(speed - C_KMS * np.log(wave) - velocity[j])
        width = max(np.hypot(own[j], sigma[j]), step)
        reach = max(np.hypot(own[j], min(sigma[j], 150.0)), step)
        weight = np.exp(-(away / width)**2)
        whole = np.sqrt(np.pi) * width / step                              # the same sum without gaps and ends
        out[j] = away[good].min() <= reach and weight[good].sum() >= 0.15 * whole
    return out


# Lines that are not reported without their partner. The stronger line itself stands alone: [O III] 5007 is a measurement also
# where 4959 is masked, H-alpha also where an [N II] line is
H_ALPHA, N2_WEAK, N2_STRONG = 'Halpha_6562.80', '[NII]_6547.96', '[NII]_6583.34'
STRONGER = {N2_WEAK: N2_STRONG, '[OIII]_4958.83': '[OIII]_5006.77', '[OI]_6363.67': '[OI]_6300.20'}      # doublets with a fixed ratio
CLOSE_PAIRS = {}                                                                                         # each needs the other
for _pair in (('[SII]_6716.31', '[SII]_6730.68'), ('[OII]_3726.03', '[OII]_3728.73'), ('[OII]_7319.46', '[OII]_7329.98'),
              ('NIV_1483.00', 'NIV_1487.00'), ('SiIII_1883.00', 'SiIII_1892.00')):
    CLOSE_PAIRS.update((_pair, _pair[::-1]))


def lines_with_partners(seen, names, fluxes, sigma, waves):
    """
    `seen` without the lines whose partner is missing: the weaker line of a fixed doublet (STRONGER), a line of a close pair
    (CLOSE_PAIRS), and the [N II] lines without H-alpha between them.
    A partner is missing if it is not `seen`, or not among the fitted `names` although the line list `waves` (name:
    wavelength) has it. The stronger line of a doublet is also missing if its flux is zero: the fit has failed. H-alpha with
    zero flux is missing if the [N II] line is so wide (`sigma`, km/s) that the two profiles meet within 2 sigma of each
    centre: then the [N II] lines have taken its flux. Otherwise zero flux is a measurement.
    """
    seen = np.array(seen, bool)
    where = {name: j for j, name in enumerate(names)}
    waves = waves or {}

    def missing(partner, zero_counts=False):
        if partner not in where:
            return partner in waves
        j = where[partner]
        return not seen[j] or (zero_counts and not fluxes[j] > 1e-10)      # the tables hold NaN below this flux

    def wide(name):
        return H_ALPHA in waves and name in waves and 4.0 * sigma[where[name]] > C_KMS * abs(np.log(waves[name] / waves[H_ALPHA]))

    lost = [name for name in (N2_STRONG, N2_WEAK) if name in where and missing(H_ALPHA, wide(name))]
    lost += [name for name, other in CLOSE_PAIRS.items() if name in where and missing(other)]
    seen[[where[name] for name in lost]] = False
    lost = [name for name, stronger in STRONGER.items() if name in where and missing(stronger, True)]      # after the [N II] above
    seen[[where[name] for name in lost]] = False
    return seen


def blank_lines(seen, fluxes, *results):
    """`fluxes` with NaN for the lines not `seen`; the same, in place, in every array per line of the dictionaries `results`"""
    seen = np.asarray(seen, bool)
    for result in results:
        for key in ('fluxes', 'amplitudes', 'amplitude_errors', 'aon', 'line_velocities', 'line_sigmas', 'line_velocity_errors',
                    'line_sigma_errors'):
            if key in result:
                result[key] = np.where(seen, result[key], np.nan)
    return np.where(seen, fluxes, np.nan)


def aon_threshold(emission_config):
    """`aon_threshold` of the emission line list (measurement_settings): lines below this amplitude/noise count as not detected"""
    return float(((emission_config or {}).get('measurement_settings') or {}).get('aon_threshold', 4.0))


_BALMER = re.compile(r"H(alpha|beta|gamma|delta|epsilon|a|b|g|d|e|[1-9][0-9]*)(_|$)")   # not He I (HeI_...) or He II
_HBETA = re.compile(r"H(beta|b)(_|$)")


def lines_to_subtract(aon, line_names, threshold):
    """
    Which fitted lines are taken out of the spectrum before the line strengths are measured (True/False per line): those with
    amplitude/noise `aon` of at least `threshold`, and, if H-beta is one of them, every other Balmer line that has a value.
    The weaker lines of the series are then there too; left in, they fill in HdA, HgA and the like. NaN: not observed, never.
    """
    aon = np.asarray(aon, float)
    found = aon >= threshold                                          # False for NaN
    names = [str(name) for name in line_names]
    if any(ok and _HBETA.match(name) for ok, name in zip(found, names)):
        found = found | (np.isfinite(aon) & np.array([bool(_BALMER.match(name)) for name in names]))
    return found


def detected_emission(matrix, weights, aon, goodpixels, threshold, line_names):
    """
    Model spectrum of the lines that `lines_to_subtract` chooses.
    matrix, weights : of the pPXF fit, with the lines as the last columns; aon, line_names : one per line. Zero outside
    `goodpixels`, as the model of all lines.
    """
    n = len(aon)
    found = lines_to_subtract(aon, line_names, threshold)
    model = np.zeros(len(matrix))
    if n and found.any():
        good = np.asarray(goodpixels, int)
        model[good] = np.asarray(matrix, float)[good, -n:] @ np.where(found, np.asarray(weights, float)[-n:], 0.0)
    return model


def subtract_detected(spectra, emission, results):
    """
    `spectra` (one per row) less the emission lines of `lines_to_subtract`, for the line strengths. Any other fitted line is
    noise or template mismatch; subtracting it moves the indices.
    results : per row the dictionary of the fit with 'emission_detected'. A row without it (no fit) takes `emission`, which
    is NaN there or empty.
    """
    out = np.array(spectra, float)
    for i in range(len(out)):
        model = (results[i] or {}).get('emission_detected') if i < len(results) else None
        out[i] -= emission[i] if model is None else model
    return out


def switch_on(configs, key, default=1):
    """a switch of the parameter file: 1/0, true/false, or the same as text ("0", "False", "no", "off")"""
    value = (configs or {}).get(key, default)
    if isinstance(value, str):
        return value.strip().lower() not in ('0', 'false', 'no', 'off', 'none', '')
    return bool(value)


# parameter -> header keyword, comment
SWITCHES = {'LSF_REST_FRAME': ('SWLSFRST', 'LSF read at the observed wavelength'),
            'PPXF_MASK_EMISSION': ('SWPPXMSK', 'emission lines masked in first stellar fit'),
            'EMI_MASK_STELLAR_FIT': ('SWCNTMSK', 'emission lines masked in continuum fit'),
            'EMI_FLUX_ABSOLUTE': ('SWFLXABS', 'line fluxes, peaks, AON on absolute scale'),
            'EMI_LSF_FULL': ('SWLSFFUL', 'line templates have the full LSF width'),
            'EMI_MC_LINES': ('SWMCLINE', 'Monte Carlo spectra hold lines only'),
            'EMI_SCALE_ALL_GROUPS': ('SWSCLGRP', 'IFU: one flux scale for all LSF groups'),
            'EMI_UNOBSERVED_NAN': ('SWUNOBSN', 'lines on no good pixels are NaN')}
STAR_SWITCHES = {'RVS_LSF': ('SWRVSLSF', 'RVSpecFit templates broadened to the data'),
                 'FERRE_LSF': ('SWFERLSF', 'FERRE models broadened to the data')}
LINE_REVISION = 2


def write_switches(header, configs, stars=False):
    """
    Write to a FITS header (or the meta of a table) which corrections were on. LINEREV 2: written by the code with these
    corrections, and MOS line values stand under their own names. Products without LINEREV are older.
    """
    header['LINEREV'] = (LINE_REVISION, 'LSF/line corrections of Dec 2026; absent: older')
    for key, (keyword, comment) in (STAR_SWITCHES if stars else SWITCHES).items():
        header[keyword] = (int(switch_on(configs, key)), comment)


def switches(configs):
    """the parts of `emission_setup` that say how line fluxes, their errors and widths are derived; each has a config key"""
    out = {'flux_absolute': switch_on(configs, 'EMI_FLUX_ABSOLUTE'),
           'mc_lines': switch_on(configs, 'EMI_MC_LINES'),
           'unobserved_nan': switch_on(configs, 'EMI_UNOBSERVED_NAN')}
    if switch_on(configs, 'EMI_LSF_FULL'):
        out['sigma_min'] = 1.0
    return out
