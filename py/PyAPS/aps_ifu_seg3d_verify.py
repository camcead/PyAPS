"""
aps_ifu_seg3d_verify.py
=======================

Verification of seg3d line candidates on the fibre spectra of the single exposures of one observation
(``aps_ifu_seg3d.run_seg3d(..., verify=VerifyConfig())``, ``--seg3d_verify``; off by default).

Question asked of every candidate, of both signs: is it a source on the sky, or is one exposure enough to
explain it? The line flux and its error are measured in every fibre of every exposure within REACH_ARCSEC.

- Source model: a Gaussian on the sky, integrated over the fibre, at the true fibre positions, one flux for all
  exposures (with a flux error between exposures, measured on the continuum sources of the field).
- Alternative: one exposure explains everything, whatever its fibres do.
- Exposure score E2 = chi-square gained by the source model - chi-square gained by the best single exposure.

No redshift and no catalogue enters. Documentation: doc/aps_ifu_prepare.md.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy import ndimage, stats

from PyAPS import aps_cube_corrections
from PyAPS.aps_ifu_spaxel_contrib import resolve_single_exposure_files

FWHM_SIGMA = 2.3548200450309493
LIGHT_KMS = 299792.458

# ----------------------------------------------------------------------
# Fixed numbers. Arcsec values are written for the LIFU fibre (2.6") and are halved for the mIFU (not tested).
# "prototype" = the value of the feasibility study on development data that the method was accepted with.
# ----------------------------------------------------------------------
FIBRE_RADIUS_ARCSEC = 1.3                       # the LIFU fibre (instrument)
SOURCE_SIGMA_ARCSEC = (0.45, 0.8, 1.5, 3.0)     # trial Gaussian widths of the source, design A2
POSITION_RADIUS_ARCSEC = 1.6                    # the fitted position stays this close to the candidate, design A2
POSITION_STEP_ARCSEC = 0.5                      # prototype
REACH_ARCSEC = 6.0                              # fibres used, design A2
FLUX_ERROR_DEFAULT = 0.15                       # between exposures, design A2; used when it cannot be measured
FLUX_ERROR_MIN_SNR = 20.0                       # a continuum source counts when every exposure reaches this S/N
FLUX_ERROR_MIN_VALUES = 6                       # fewer flux ratios than this: the default is used
CONTINUUM_BLOCK_A = 20.0                        # continuum of a fibre: median of blocks of this width, prototype
CONTINUUM_MEDIAN_BLOCKS = 7                     # then a running median over this many blocks, prototype
NOISE_FLOOR_CHANNELS = 101                      # the noise is never below its running median, prototype
MIN_KERNEL_SIGMA_CH = 0.6                       # prototype
MIN_KERNEL_COVERAGE = 0.7                       # part of the line template that must have data, prototype
SEEN_ONCE_COVER = 0.1                           # second exposures see less than this part of the weight, prototype
SEARCH_CHANNELS_LR = (-1, 0, 1)                 # line centre tried around the cube wavelength, prototype
SEARCH_CHANNELS_HR = (-2, 0, 2)                 # prototype
CONTINUUM_DETECTED_SIGMA = 3.0                  # "on detected continuum": fibre level above the field's, design A3.2
CONTINUUM_MATCH_ARCSEC = 1.6                    # the nearest fibre within this gives the continuum, prototype

#: observed wavelengths (air) where artefacts pile up, made by tools/make_seg3d_fixed_waves.py
FIXED_WAVES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ifu_seg3d_fixed_waves.ecsv")

SEEN_ONCE = "seen by one exposure only"
NOT_VERIFIABLE = "one exposure, not verifiable"
NO_FIBRES = "no fibre data"
SCORED = "scored"


@dataclass
class VerifyConfig:
    """Settings of the verification. ``flux_error`` None: measured on the continuum sources of the field.
    ``fixed_waves``: table of fixed instrument wavelengths (None: the one of the package; "none": no table)."""
    flux_error: float | None = None
    fixed_waves: str | None = None


def load_fixed_waves(path: str | None = None, mode: str = "LOWRES"):
    """(lo, hi) windows in Angstrom (air) of one resolution mode."""
    if path is not None and path.lower() == "none":
        return []
    table = Table.read(path or FIXED_WAVES_FILE, format="ascii.ecsv")
    high = "HIGH" in mode.upper()
    return [(float(r["lo_A"]), float(r["hi_A"])) for r in table if ("HIGH" in str(r["mode"]).upper()) == high]


def in_windows(wave: float, windows) -> bool:
    return any(lo <= wave <= hi for lo, hi in windows)


def continuum_under(exposures, lines, ra, dec, wave, width_A, sign, match_arcsec):
    """Continuum and line height in the nearest fibre of every exposure: (continuum in units of the scatter of the
    field's fibres above their median, line height / continuum). Medians over the exposures."""
    level, sigma, peak = [], [], []
    for k, e in enumerate(exposures):
        x = np.hypot((e["ra"] - ra) * np.cos(np.radians(dec)), e["dec"] - dec) * 3600
        x = np.where(e["use"], x, np.inf)
        j = int(np.argmin(x))
        c = int(round((wave - e["wave"][0]) / e["step"]))
        if x[j] > match_arcsec or c < 0 or c >= len(e["wave"]):
            continue
        n = min(c // e["block"], e["cont"].shape[1] - 1)
        field_ = e["cont"][e["use"], n]
        scatter = 1.4826 * np.median(np.abs(field_ - np.median(field_)))
        level.append(float(e["cont"][j, n]))
        sigma.append(float((e["cont"][j, n] - np.median(field_)) / scatter) if scatter > 0 else 0.0)
        width = max(width_A / FWHM_SIGMA / e["step"], MIN_KERNEL_SIGMA_CH)
        peak.append(float(lines[k][0][j, c]) * sign / (width * np.sqrt(2 * np.pi)))
    if not level:
        return 0.0, float("inf")
    level = float(np.median(level))
    return float(np.median(sigma)), float(np.median(peak)) / level if level > 0 else float("inf")


def is_absorption(sign, cont_sigma, line_to_cont) -> bool:
    """A sign-flipped detection on detected continuum, not deeper than that continuum: a real absorption line."""
    return bool(sign < 0 and cont_sigma > CONTINUUM_DETECTED_SIGMA and line_to_cont <= 1.0)


# ----------------------------------------------------------------------
# The single exposures
# ----------------------------------------------------------------------

def read_fibres(path: str) -> dict:
    """One single L1 file: wavelengths (air), fibre positions, target fibres, spectra with the continuum of every
    fibre removed (``d``), inverse variance, the block continuum (``cont``) and the broad-band level per fibre."""
    with fits.open(path) as hdul:
        arm = hdul[1].name.split("_")[0]
        header = hdul[arm + "_DATA"].header
        step = float(header.get("CD1_1", header.get("CDELT1")))
        wave = header["CRVAL1"] + (np.arange(header["NAXIS1"]) + 1 - header.get("CRPIX1", 1)) * step
        data = np.nan_to_num(np.asarray(hdul[arm + "_DATA"].data, np.float32))
        ivar = np.nan_to_num(np.asarray(hdul[arm + "_IVAR"].data, np.float32))
        table = hdul["FIBTABLE"].data
        ra, dec = np.asarray(table["FIBRERA"], float), np.asarray(table["FIBREDEC"], float)
        use = np.array([str(x).strip() for x in table["TARGUSE"]]) == "T"
    ivar = np.where((ivar > 0) & np.isfinite(ivar), ivar, 0)
    masked = np.where(ivar > 0, data, np.nan)
    block = max(1, int(round(CONTINUUM_BLOCK_A / step)))
    n = len(wave) // block
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # fibres or blocks without data
        cont = np.nanmedian(masked[:, :n * block].reshape(len(data), n, block), axis=2)
        broad = np.nanmedian(masked, axis=1)
        variance = np.nanmedian(np.where(ivar > 0, 1.0 / np.where(ivar > 0, ivar, 1), np.nan), axis=1)
    cont = ndimage.median_filter(np.where(np.isfinite(cont), cont, 0), size=(1, CONTINUUM_MEDIAN_BLOCKS),
                                 mode="nearest")
    centres = (np.arange(n) + 0.5) * block
    smooth = np.array([np.interp(np.arange(len(wave)), centres, row) for row in cont], np.float32)
    count = (ivar > 0).sum(axis=1)
    broad_error = np.where(count > 0, 1.2533 * np.sqrt(np.nan_to_num(variance) / np.maximum(count, 1)), np.inf)
    return dict(wave=wave, step=step, ra=ra, dec=dec, use=use, d=(data - smooth) * (ivar > 0), iv=ivar,
                cont=cont, block=block, broad=np.nan_to_num(broad), broad_error=broad_error)


def read_arm(cube_file: str) -> list[dict]:
    """The single exposures behind one cube (empty when they cannot be found)."""
    return [read_fibres(path) for path in resolve_single_exposure_files(cube_file) or []]


def filtered(exposure: dict, fwhm_A: float):
    """Line flux and its error in every fibre and channel, for a Gaussian line of this width. The error is the
    measured scatter over all fibres of the exposure at that wavelength, so a badly subtracted sky line lowers
    its own weight. The flux is the integral over channels."""
    sigma = max(fwhm_A / FWHM_SIGMA / exposure["step"], MIN_KERNEL_SIGMA_CH)
    half = int(np.ceil(3.5 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    num = ndimage.convolve1d(exposure["d"] * exposure["iv"], kernel, axis=1, mode="constant")
    den = ndimage.convolve1d(exposure["iv"], kernel * kernel, axis=1, mode="constant")
    cover = ndimage.convolve1d((exposure["iv"] > 0).astype(np.float32), kernel, axis=1, mode="constant")
    ok = (den > 1e-30) & (cover > MIN_KERNEL_COVERAGE)
    safe = np.where(ok, den, 1)
    z = np.where(ok, num / np.sqrt(safe), 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # channels without any data
        q = 1.4826 * np.nanmedian(np.abs(np.where(ok, z, np.nan)), axis=0)
    q = np.where(np.isfinite(q) & (q > 0), q, np.inf)
    q = np.maximum(q, ndimage.median_filter(np.where(np.isfinite(q), q, 1.0), size=NOISE_FLOOR_CHANNELS))
    flux = np.where(ok, num / safe, 0)
    error = np.where(ok, q / np.sqrt(safe), np.inf)
    return flux.astype(np.float32), error.astype(np.float32)


# ----------------------------------------------------------------------
# The source model against one exposure
# ----------------------------------------------------------------------

class SourceModel:
    """Fraction of a Gaussian source inside a fibre, and the trial positions; ``scale`` 0.5 for the mIFU."""

    def __init__(self, scale: float = 1.0):
        self.scale = scale
        self.radius = FIBRE_RADIUS_ARCSEC * scale
        self.reach = REACH_ARCSEC * scale
        self.sigmas = np.array(SOURCE_SIGMA_ARCSEC) * scale
        step, limit = POSITION_STEP_ARCSEC * scale, POSITION_RADIUS_ARCSEC * scale
        grid = np.arange(-int(limit / step), int(limit / step) + 1) * step
        self.offsets = np.array([(a, b) for a in grid for b in grid if np.hypot(a, b) <= limit])
        self.distance = np.arange(0, 2 * self.reach + 0.01, 0.1 * scale)
        cell = 0.1 * scale
        g = np.arange(-13, 14) * cell
        x, y = np.meshgrid(g, g)
        inside = np.hypot(x, y) <= self.radius * 1.0000001
        self._x, self._y, self._cell = x[inside], y[inside], cell ** 2
        self.table = np.array([self.fraction(s, self.distance) for s in self.sigmas])

    def fraction(self, sigma: float, distance) -> np.ndarray:
        """Part of the light of a Gaussian source that falls in a fibre at these distances."""
        return np.array([np.exp(-0.5 * ((self._x - d) ** 2 + self._y ** 2) / sigma ** 2).sum()
                         * self._cell / (2 * np.pi * sigma * sigma) for d in np.ravel(distance)])

    def fit(self, x, y, exposure, f, e, flux_error: float) -> dict:
        """x, y: fibre offsets (arcsec) from the candidate; exposure: index of each fibre's exposure; f, e: line
        flux and error. Returns the best source and the best single exposure (chi-square gains)."""
        r = np.hypot(x[None] - self.offsets[:, :1], y[None] - self.offsets[:, 1:])        # npos x nfibre
        profile = np.array([np.interp(r, self.distance, g, right=0) for g in self.table])  # nsig x npos x nfibre
        w1 = 1 / e ** 2
        amp = (profile * f * w1).sum(-1) / np.maximum((profile * profile * w1).sum(-1), 1e-30)
        amp = np.maximum(amp, 0)
        w2 = 1 / (e ** 2 + (flux_error * amp[..., None] * profile) ** 2)
        amp = np.maximum((profile * f * w2).sum(-1) / np.maximum((profile * profile * w2).sum(-1), 1e-30), 0)
        chi = ((f - amp[..., None] * profile) ** 2 * w2).sum(-1)
        gain = (f * f * w1).sum() - chi
        best = np.unravel_index(np.argmax(gain), gain.shape)
        z2 = np.where(f > 0, f * f * w1, 0)
        single = max(float(z2[exposure == k].sum()) for k in np.unique(exposure))
        p = profile[best]
        share = np.array([(p[exposure == k] ** 2 * w1[exposure == k]).sum() for k in np.unique(exposure)])
        total = max(float(share.sum()), 1e-30)
        # position error: spread of the trial positions weighted by their likelihood
        like = np.exp(-0.5 * (chi - chi.min())).sum(axis=0)
        like /= like.sum()
        dx, dy = self.offsets[best[1]]
        spread = float(np.sqrt(np.sum(like * ((self.offsets[:, 0] - dx) ** 2 + (self.offsets[:, 1] - dy) ** 2))))
        return dict(ts=float(gain[best]), single=single, score=float(gain[best]) - single,
                    sigma=float(self.sigmas[best[0]]), dx=float(dx), dy=float(dy), amp=float(amp[best]),
                    pos_error=spread, n_exp=int(len(share)), cover2=float(1 - share.max() / total))


def gather(exposures, lines, ra, dec, wave, reach, *, shifts=None, sign=1.0):
    """The fibres of all exposures around (ra, dec) at one wavelength: (x, y, exposure, flux, error), or None
    with fewer than two. ``lines``: (flux, error) of every exposure; ``shifts``: wavelength offset per exposure."""
    out = [[], [], [], [], []]
    cosd = np.cos(np.radians(dec))
    for k, e in enumerate(exposures):
        x = (e["ra"] - ra) * cosd * 3600
        y = (e["dec"] - dec) * 3600
        j = np.flatnonzero((np.hypot(x, y) < reach) & e["use"])
        c = int(round((wave + (0.0 if shifts is None else shifts[k]) - e["wave"][0]) / e["step"]))
        if not len(j) or c < 0 or c >= len(e["wave"]):
            continue
        j = j[np.isfinite(lines[k][1][j, c])]
        for store, value in zip(out, (x[j], y[j], np.full(len(j), k), sign * lines[k][0][j, c], lines[k][1][j, c])):
            store.append(value)
    if not out[0]:
        return None
    out = [np.concatenate(a).astype(float) for a in out]
    return out if len(out[0]) >= 2 else None


def measure_flux_error(arms, positions, model: SourceModel):
    """Flux error between exposures, from the continuum sources of the field: the broad-band flux of each source
    is fitted with the source model on all exposures together, then per exposure at that place and width; the
    scatter of the ratios, less the noise, is the error. ``arms``: lists of exposures; ``positions``: (ra, dec).
    Returns (flux error, number of ratios used); the default when there are fewer than FLUX_ERROR_MIN_VALUES."""
    variances, noise, count = [], [], 0
    for exposures in arms:
        if len(exposures) < 2:
            continue
        for ra, dec in positions:
            xs, ys, ks, fs, es = [], [], [], [], []
            cosd = np.cos(np.radians(dec))
            for k, e in enumerate(exposures):
                x, y = (e["ra"] - ra) * cosd * 3600, (e["dec"] - dec) * 3600
                j = np.flatnonzero((np.hypot(x, y) < model.reach) & e["use"] & np.isfinite(e["broad_error"])
                                   & (e["broad_error"] > 0))
                for store, value in zip((xs, ys, ks, fs, es),
                                        (x[j], y[j], np.full(len(j), k), e["broad"][j], e["broad_error"][j])):
                    store.append(value)
            x, y, k, f, e = (np.concatenate(a).astype(float) for a in (xs, ys, ks, fs, es))
            if len(f) < 4:
                continue
            best = model.fit(x, y, k, f, e, FLUX_ERROR_DEFAULT)
            r = np.hypot(x - best["dx"], y - best["dy"])
            p = np.interp(r, model.distance, model.table[list(model.sigmas).index(best["sigma"])], right=0)
            flux, error = [], []
            for one in np.unique(k):
                m = k == one
                norm = float((p[m] ** 2 / e[m] ** 2).sum())
                if norm > 0:
                    flux.append(float((p[m] * f[m] / e[m] ** 2).sum()) / norm)
                    error.append(1 / np.sqrt(norm))
            flux, error = np.array(flux), np.array(error)
            if len(flux) < 2 or not np.all(flux > FLUX_ERROR_MIN_SNR * error):
                continue
            mean = float((flux / error ** 2).sum() / (1 / error ** 2).sum())
            free = len(flux) - 1
            # sample variance of the ratios, scaled so that its median over sources is the variance
            variances.append(float(((flux / mean - 1) ** 2).sum()) / free / (stats.chi2.median(free) / free))
            noise.append(float(np.mean((error / mean) ** 2)))
            count += len(flux)
    if count < FLUX_ERROR_MIN_VALUES:
        return FLUX_ERROR_DEFAULT, count
    return float(np.sqrt(max(float(np.median(variances)) - float(np.median(noise)), 0.0))), count


# ----------------------------------------------------------------------
# Candidates of one field
# ----------------------------------------------------------------------

def fit_candidate(model, exposures, lines, ra, dec, wave, sign, flux_error, high_resolution):
    """Best fit over the few line centres tried around the candidate's wavelength, or None without fibre data."""
    best = None
    for n in (SEARCH_CHANNELS_HR if high_resolution else SEARCH_CHANNELS_LR):
        shift = n * exposures[0]["step"]
        data = gather(exposures, lines, ra, dec, wave + shift, model.reach, sign=sign)
        if data is None:
            continue
        fit = model.fit(*data, flux_error)
        if best is None or fit["ts"] > best["ts"]:
            best = dict(fit, dwave=float(shift))
    return best


def verify_candidates(candidates, places, air_waves, widths_A, signs, cube_files, continuum_positions,
                      config: VerifyConfig | None = None, arms=None) -> dict:
    """The exposure score of every candidate.

    candidates: objects with an ``arm`` index; places: (ra, dec) of each; air_waves: its wavelength in air;
    widths_A: the FWHM of the line template that found it; signs: +1 or -1; cube_files: per arm;
    continuum_positions: (ra, dec) of the continuum sources of the field.
    Returns dict(results = one dict per candidate (the fit, plus ``reason``), flux_error, n_flux_ratios).
    """
    config = config or VerifyConfig()
    header = fits.getheader(cube_files[0], 0)
    model = SourceModel(0.5 if aps_cube_corrections.ifu_mode(header) == "MIFU" else 1.0)
    mode = str(header.get("MODE", "")).upper()
    high = "HIGH" in mode
    windows = load_fixed_waves(config.fixed_waves, mode)
    arms = [read_arm(f) for f in cube_files] if arms is None else arms
    if config.flux_error is None:
        flux_error, n_ratios = measure_flux_error(arms, continuum_positions, model)
    else:
        flux_error, n_ratios = float(config.flux_error), 0
    results = [None] * len(candidates)
    for arm, exposures in enumerate(arms):
        mine = [i for i, c in enumerate(candidates) if c.arm == arm]
        if len(exposures) < 2:
            for i in mine:
                results[i] = dict(reason=NOT_VERIFIABLE, n_exp=len(exposures),
                                  fixed=in_windows(air_waves[i], windows))
            continue
        for width in sorted({round(float(widths_A[i]), 3) for i in mine}):
            lines = [filtered(e, width) for e in exposures]
            for i in (i for i in mine if round(float(widths_A[i]), 3) == width):
                ra, dec = places[i]
                fit = fit_candidate(model, exposures, lines, ra, dec, air_waves[i], signs[i], flux_error, high)
                if fit is None:
                    results[i] = dict(reason=NO_FIBRES, n_exp=0, fixed=in_windows(air_waves[i], windows))
                    continue
                fit["fixed"] = in_windows(air_waves[i], windows)
                fit["ra"] = ra + fit["dx"] / 3600 / np.cos(np.radians(dec))
                fit["dec"] = dec + fit["dy"] / 3600
                fit["reason"] = SEEN_ONCE if fit["cover2"] < SEEN_ONCE_COVER else SCORED
                fit["arm"], fit["width"] = arm, width
                fit["cont_sigma"], fit["line_to_cont"] = continuum_under(
                    exposures, lines, fit["ra"], fit["dec"], air_waves[i] + fit["dwave"], width, signs[i],
                    CONTINUUM_MATCH_ARCSEC * model.scale)
                fit["absorption"] = is_absorption(signs[i], fit["cont_sigma"], fit["line_to_cont"])
                results[i] = fit
    return dict(results=results, flux_error=flux_error, n_flux_ratios=n_ratios, mode=mode)


#: columns of the candidate table: (name, key of the result, empty value)
COLUMNS = (("exp_arm", "arm", -1), ("exp_width_A", "width", np.nan), ("exp_score", "score", np.nan), ("exp_chi2_source", "ts", np.nan), ("exp_chi2_single", "single", np.nan),
           ("exp_sigma_arcsec", "sigma", np.nan), ("exp_RA", "ra", np.nan), ("exp_DEC", "dec", np.nan),
           ("exp_pos_error_arcsec", "pos_error", np.nan), ("exp_dwave_A", "dwave", np.nan),
           ("exp_flux", "amp", np.nan), ("exp_n", "n_exp", 0), ("exp_cover2", "cover2", np.nan),
           ("exp_cont_sigma", "cont_sigma", np.nan), ("exp_line_to_cont", "line_to_cont", np.nan),
           ("verify_fixed_wave", "fixed", False), ("verify_absorption", "absorption", False),
           ("verify_reason", "reason", ""))


def write_candidates(path, out) -> None:
    """The candidate file of a verified run: the candidates in the first table, the sign-flipped detections with
    the same columns in the extension SEG3DFLIP, the settings of the run in the header of the first table."""
    main = fits.table_to_hdu(out["table"])
    info = out["verification"]
    main.header["SEG3DVER"] = (True, "candidates verified on the single exposures")
    main.header["S3MODE"] = (info["mode"], "resolution mode")
    main.header["S3RA"] = (round(float(info["ra"]), 5), "centre of the search grid, deg")
    main.header["S3DEC"] = (round(float(info["dec"]), 5), "centre of the search grid, deg")
    main.header["S3RANGE"] = (" ".join(f"{lo:.0f}-{hi:.0f}" for lo, hi in out["ranges"]), "Angstrom searched")
    main.header["S3FLXERR"] = (round(float(info["flux_error"]), 4), "flux error between exposures")
    main.header["S3NFLXR"] = (int(info["n_flux_ratios"]), "flux ratios it was measured from")
    flipped = fits.table_to_hdu(out["flipped_table"])
    flipped.name = "SEG3DFLIP"
    fits.HDUList([fits.PrimaryHDU(), main, flipped]).writeto(str(path), overwrite=True)


def add_columns(table, results) -> None:
    """The verification columns, in the order of the table's rows."""
    for name, key, empty in COLUMNS:
        values = [empty if r is None else r.get(key, empty) for r in results]
        if isinstance(empty, str):
            table[name] = np.array(values, dtype="U40")
        else:
            table[name] = np.array(values, dtype=type(empty) if isinstance(empty, (bool, int)) else float)
