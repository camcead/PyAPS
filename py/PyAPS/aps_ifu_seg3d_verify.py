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

The score needed for "confirmed" is set in each field: the exposures are read against each other shifted in
wavelength, so no real line can match, and what still passes is counted. Outcomes: confirmed, uncertain, rejected.

No redshift and no catalogue enters. Documentation: doc/aps_ifu_prepare.md.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack
from scipy import ndimage, stats

from PyAPS import aps_cube_corrections, aps_ifu_positions
from PyAPS.aps_ifu_spaxel_contrib import fibre_columns, resolve_single_exposure_files
from PyAPS.aps_utils import APSOB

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

# shifted exposures (design A3.4) and the threshold of a field (A3.5)
ALPHA = 0.05                        # largest expected false fraction among the confirmed lines (a setting)
N_SHIFTS = 20                       # random shifts of every seed, design: 10 to 20
SHIFT_SEED = 20261228               # any fixed number: the same input gives the same output
SHIFT_MIN_A, SHIFT_MAX_A = 30.0, 150.0      # size of a shift, design A3.4
SHIFT_EDGE_CHANNELS = 50            # a shifted wavelength stays this far inside the exposure, prototype
SEED_SNR = 4.0                      # seeds: peaks above this in one fibre of one exposure, prototype
MAX_SEEDS = 6000                    # per exposure and line width, the strongest, prototype
MAX_SEEDS_ALL_SHIFTS = 1500         # with more seeds only the first SHIFTS_OF_MANY shifts are run, prototype
SHIFTS_OF_MANY = 6                  # prototype; the events are weighted up accordingly
LIT_SCORE = 25.0                    # wavelengths with a true detection above this are left out, prototype
LIT_HALF_WIDTHS = 1.5               # with a zone of this many line widths, prototype
LIT_MIN_CHANNELS = 6                # and at least this many channels, prototype
LOCAL_ZONE_REACH = 1.5              # local zones: a real detection within this many fit reaches of a seed
EVENT_MIN_SCORE = 4.0               # shifted events below this are not kept (no threshold goes below 9), prototype
CONTINUUM_EXCLUDE_ARCSEC = 10.0     # no seeds this close to a continuum source, prototype
CONTINUUM_EXCLUDE_SIZES = 3.0       # or this many times its size sqrt(a b), prototype
# an event counts only if its total chi-square could have made it a cube candidate: the given percentile of the
# candidates just above the detection threshold, never below the floor (prototype)
EVENT_TS_PERCENTILE = 25.0
EVENT_TS_SNR_MARGIN = 1.0
EVENT_TS_FLOOR = 25.0
EVENT_TS_WITHOUT_WEAK = 36.0
EVENT_SAME_A = 5.0                  # events of one shift closer than this (or two widths) and than the reach are one
UNCERTAIN_MIN_SCORE = 9.0           # below: rejected; no threshold goes below it (design A5, measured)
# one line alone (setting single_line): both chosen on old development fields
SINGLE_LINE_SECOND_SNR = 2.0        # the second best exposure shows the line at this S/N on its own
SINGLE_LINE_SKY_RATIO = 2.0         # sky model at the wavelength over its running median: from this, a sky line
SKY_WINDOW_A = 100.0                # width of that running median
ONE_LINE = "one line, redshift unknown"
POISSON_UPPER_LEVEL = 0.8413        # one-sided upper limit of the count of shifted events (1 sigma), design A3.5

# sources (A4)
SAME_SOURCE_MIN_ARCSEC = 1.0        # design A4: places agreeing within their errors, at least this
SEEING_DEFAULT_ARCSEC = 1.0         # for the upper bound (the PSF) when the header has no guider seeing
LINE_SEPARATION_A = 5.0             # two detections further apart than this (or one width) are two lines

CONFIRMED, UNCERTAIN, REJECTED = "confirmed", "uncertain", "rejected"

SEEN_ONCE = "seen by one exposure only"
NOT_VERIFIABLE = "one exposure, not verifiable"
NO_FIBRES = "no fibre data"
SCORED = "scored"


@dataclass
class VerifyConfig:
    """Settings of the verification. ``flux_error`` None: measured on the continuum sources of the field.
    ``fixed_waves``: table of fixed instrument wavelengths (None: the one of the package; "none": no table).
    ``local_zones``: the shifted exposures are never read near a real detection at that place, instead of leaving
    out lit wavelengths over the whole field. ``pool``: file of shifted events of like fields (``write_pool``);
    the expected false number then comes from all of them, scaled to this field's share of the shifted fits.
    ``single_line``: a place with one line, at either resolution, is confirmed only if it also repeats in a second
    exposure and is not on a sky line (nor, where rows say so, on a bright source)."""
    flux_error: float | None = None
    fixed_waves: str | None = None
    alpha: float = ALPHA
    n_shifts: int = N_SHIFTS
    seed: int = SHIFT_SEED
    local_zones: bool = False
    pool: str | None = None
    single_line: bool = False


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

def load_single(path: str, pair: str = "FIBRE", noss: bool = True) -> dict:
    """The fibres of one single L1 file as PyAPS reads them (APSOB: CCD gaps and bad regions carry no weight; counts,
    air wavelengths), in the order of the FIBTABLE and placed by the column pair ``pair`` ("FIBRE" or "TARG", the one
    the cube was built with). noss: also the spectra before sky subtraction."""
    flags = dict(sens_corr=False, mask_gaps=True, safe_mask_gaps=True, tellurics=False, vacuum=False, arms_ratio=None,
                 join_arms=False, collapse=False, normalize_ivar=False)
    table = fibre_columns(path)
    row = {int(n): i for i, n in enumerate(fits.getdata(path, "FIBTABLE")["FIBREID"])}   # APSOB numbers fibres by it
    out = {}
    for name, skysub in (("data", True), ("noss", False))[:2 if noss else 1]:
        ob = APSOB([path], skysub=skysub, **flags)
        wave = np.asarray(ob.wavelist()[0], float)
        flux = np.zeros((len(row), len(wave)), np.float32)
        ivar = np.zeros_like(flux)
        for target in ob.data():
            i = row[int(target.aps_id)]
            flux[i], ivar[i] = np.nan_to_num(target.spectra[0].flux), np.nan_to_num(target.spectra[0].ivar)
        out[name] = flux
        if skysub:
            out.update(wave=wave, ivar=ivar)
    ra, dec = (table[pair + "RA"], table[pair + "DEC"])
    fibre = np.array(sorted(row, key=row.get), int)                              # FIBREID of each row
    exptime = float(fits.getheader(path, 0).get("EXPTIME", 0.0) or 0.0) or 1.0
    return dict(out, ra=ra, dec=dec, use=table["TARGUSE"] == "T", fibre=fibre, exptime=exptime)


def read_fibres(path: str, pair: str = "FIBRE") -> dict:
    """One single L1 file: wavelengths (air), fibre positions, target fibres, spectra with the continuum of every
    fibre removed (``d``), inverse variance, the block continuum (``cont``) and the broad-band level per fibre."""
    one = load_single(path, pair)
    wave, data, ivar, ra, dec, use, noss = (one[k] for k in ("wave", "data", "ivar", "ra", "dec", "use", "noss"))
    step = float(wave[1] - wave[0])
    sky = None
    if noss is not None:                                   # before sky subtraction, minus after it
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sky = np.nan_to_num(np.nanmedian(np.where((data != 0) & (noss != 0), noss - data, np.nan), axis=0))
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
    ratio = np.ones(len(wave))
    if sky is not None:
        level = ndimage.median_filter(sky, size=max(3, int(round(SKY_WINDOW_A / step))), mode="nearest")
        ratio = np.where(level > 0, sky / np.where(level > 0, level, 1), 1.0)
    return dict(wave=wave, step=step, ra=ra, dec=dec, use=use, d=(data - smooth) * (ivar > 0), iv=ivar,
                cont=cont, block=block, broad=np.nan_to_num(broad), broad_error=broad_error, sky_ratio=ratio,
                fibre=one.get("fibre", np.arange(len(data))), exptime=one.get("exptime", 1.0))


def read_arm(cube_file: str) -> list[dict]:
    """The single exposures behind one cube (empty when they cannot be found)."""
    paths = resolve_single_exposure_files(cube_file) or []
    pair = aps_ifu_positions.placement_column([cube_file]) if paths else "FIBRE"
    return [read_fibres(path, pair) for path in paths]


def leave_out(exposure: dict, ranges, left_out=None) -> dict:
    """A copy of one exposure without the wavelengths of ``ranges`` and the fibres at positions ``left_out``."""
    bad = np.zeros(len(exposure["wave"]), bool)
    for r in ranges:
        bad |= (exposure["wave"] >= r[0]) & (exposure["wave"] <= r[1])
    out = dict(exposure, iv=np.where(bad[None], 0, exposure["iv"]), d=np.where(bad[None], 0, exposure["d"]), bad=bad)
    if left_out is not None:
        out["use"] = exposure["use"] & ~left_out(exposure["ra"], exposure["dec"])
    return out


def _blocked(exposure: dict, wave: float) -> bool:
    """is this wavelength one that the exposure is not read at"""
    if "bad" not in exposure:
        return False
    c = int(round((wave - exposure["wave"][0]) / exposure["step"]))
    return 0 <= c < len(exposure["bad"]) and bool(exposure["bad"][c])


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
        each = [(p[exposure == k] * f[exposure == k] * w1[exposure == k]).sum()
                / np.sqrt(max((p[exposure == k] ** 2 * w1[exposure == k]).sum(), 1e-30)) for k in np.unique(exposure)]
        second = float(sorted(each)[-2]) if len(each) > 1 else 0.0
        # position error: spread of the trial positions weighted by their likelihood
        like = np.exp(-0.5 * (chi - chi.min())).sum(axis=0)
        like /= like.sum()
        dx, dy = self.offsets[best[1]]
        spread = float(np.sqrt(np.sum(like * ((self.offsets[:, 0] - dx) ** 2 + (self.offsets[:, 1] - dy) ** 2))))
        return dict(ts=float(gain[best]), single=single, score=float(gain[best]) - single,
                    sigma=float(self.sigmas[best[0]]), dx=float(dx), dy=float(dy), amp=float(amp[best]),
                    pos_error=spread, n_exp=int(len(share)), cover2=float(1 - share.max() / total), second=second)


def gather(exposures, lines, ra, dec, wave, reach, *, shifts=None, sign=1.0):
    """The fibres of all exposures around (ra, dec) at one wavelength: (x, y, exposure, flux, error), or None
    with fewer than two. ``lines``: (flux, error) of every exposure; ``shifts``: wavelength offset per exposure."""
    out = [[], [], [], [], []]
    cosd = np.cos(np.radians(dec))
    for k, e in enumerate(exposures):
        if shifts is not None and shifts[k] is None:
            continue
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
# Shifted exposures: the second control
# ----------------------------------------------------------------------

def _peaks(z, width_A, step):
    size = 2 * int(np.ceil(width_A / step)) + 1
    return (z > SEED_SNR) & (z == ndimage.maximum_filter1d(z, size=size, axis=1))


def shifted_events(model, exposures, lines, width_A, continuum, flux_error, config, rng, real=()):
    """What passes when the exposures cannot match. Seeds are the peaks of single fibres away from continuum
    sources; for every seed and every shift its own exposure stays and the others are read 30 to 150 A away,
    outside the wavelengths where the field has a true detection.

    continuum: (ra, dec, size in arcsec) of the continuum sources. real: (ra, dec, air wavelength) of real
    detections, used with ``config.local_zones``. Returns (events, kept, trials): events as dicts
    (shift, score, ts, wave, ra, dec, width, weight), the part of the wavelength range the seeds cover and the
    number of shifted fits that were made (0: there is no control)."""
    masks = []
    for e in exposures:
        mask = e["use"].copy()
        for ra, dec, size in continuum:
            radius = max(CONTINUUM_EXCLUDE_ARCSEC * model.scale, CONTINUUM_EXCLUDE_SIZES * size)
            mask &= np.hypot((e["ra"] - ra) * np.cos(np.radians(dec)), e["dec"] - dec) * 3600 > radius
        masks.append(mask)
    seeds = []
    for k, e in enumerate(exposures):
        z = lines[k][0] / lines[k][1]
        z[~masks[k]] = 0
        rows, channels = np.nonzero(_peaks(z, width_A, e["step"]))
        if len(rows) > MAX_SEEDS:
            order = np.argsort(-z[rows, channels], kind="stable")[:MAX_SEEDS]
            rows, channels = rows[order], channels[order]
        seeds.append((rows, channels))
    lit = []                                            # (ra, dec, wavelength) of the true detections
    for k, e in enumerate(exposures):
        for j, c in zip(*seeds[k]):
            data = gather(exposures, lines, e["ra"][j], e["dec"][j], e["wave"][c], model.reach)
            if data is not None and model.fit(*data, flux_error)["score"] > LIT_SCORE:
                lit.append((e["ra"][j], e["dec"][j], e["wave"][c]))
    zone = max(LIT_HALF_WIDTHS * width_A, LIT_MIN_CHANNELS * exposures[0]["step"])
    if config.local_zones:
        # near a real detection means: at this place (within what the fibres of a fit can reach) and wavelength
        places = np.array(list(lit) + list(real), float).reshape(-1, 3)
        places = places[np.argsort(places[:, 2], kind="stable")]

        def near_real(ra, dec, x):
            lo, hi = np.searchsorted(places[:, 2], [x - zone, x + zone])
            if hi <= lo:
                return False
            p = places[lo:hi]
            d = np.hypot((p[:, 0] - ra) * np.cos(np.radians(dec)), p[:, 1] - dec) * 3600
            return bool((d < LOCAL_ZONE_REACH * model.reach).any())

        used = sum(not near_real(e["ra"][j], e["dec"][j], e["wave"][c])
                   for k, e in enumerate(exposures) for j, c in zip(*seeds[k]))
        kept = used / max(sum(len(rows) for rows, _ in seeds), 1)
    else:
        waves = np.sort(np.array([w for _, _, w in lit], float))

        def near_real(ra, dec, x):
            n = np.searchsorted(waves, x)
            return (n < len(waves) and waves[n] - x < zone) or (n > 0 and x - waves[n - 1] < zone)

        kept = 1.0 - float(np.mean([near_real(0, 0, x) for x in exposures[0]["wave"][::10]]))
    events, trials = [], 0
    for k, e in enumerate(exposures):
        rows, channels = seeds[k]
        n_used = config.n_shifts if len(rows) <= MAX_SEEDS_ALL_SHIFTS else min(SHIFTS_OF_MANY, config.n_shifts)
        weight = config.n_shifts / n_used / max(kept, 0.05)
        for j, c in zip(rows, channels):
            ra, dec, wave = e["ra"][j], e["dec"][j], e["wave"][c]
            if near_real(ra, dec, wave):
                continue
            for shift_index in range(n_used):
                shifts = []
                for m, other in enumerate(exposures):
                    if m == k:
                        shifts.append(0.0)
                        continue
                    lo, hi = other["wave"][SHIFT_EDGE_CHANNELS], other["wave"][-SHIFT_EDGE_CHANNELS]
                    offset = 0.0
                    for _ in range(30):
                        offset = rng.uniform(SHIFT_MIN_A, SHIFT_MAX_A) * rng.choice([-1, 1])
                        if (lo < wave + offset < hi and not near_real(ra, dec, wave + offset)
                                and not _blocked(other, wave + offset)):
                            break
                    if not lo < wave + offset < hi:
                        offset = -offset
                    if (config.local_zones and near_real(ra, dec, wave + offset)) or _blocked(other, wave + (offset or 0.0)):
                        offset = None                        # no clean place to read: this exposure is left out
                    shifts.append(offset)
                data = gather(exposures, lines, ra, dec, wave, model.reach, shifts=shifts)
                if data is None:
                    continue
                trials += 1
                fit = model.fit(*data, flux_error)
                if fit["score"] > EVENT_MIN_SCORE:
                    events.append(dict(shift=shift_index, score=fit["score"], ts=fit["ts"], wave=float(wave),
                                       ra=float(ra + fit["dx"] / 3600 / np.cos(np.radians(dec))),
                                       dec=float(dec + fit["dy"] / 3600), width=float(width_A), weight=float(weight)))
    return events, kept, trials


def _separation(ra1, dec1, ra2, dec2):
    return float(np.hypot((ra1 - ra2) * np.cos(np.radians(dec2)), dec1 - dec2) * 3600)


def count_events(events, min_ts, windows, reach):
    """One event per place and wavelength of each shift, the strongest first; events at fixed instrument
    wavelengths and below min_ts do not count (nothing there could be confirmed). Returns them sorted by score."""
    usable = [e for e in events if e["ts"] > min_ts and not in_windows(e["wave"], windows)]
    usable.sort(key=lambda e: (-e["score"], e["shift"], e["wave"], e["ra"], e["dec"]))
    kept, by_shift = [], {}
    for e in usable:
        near = by_shift.setdefault(e["shift"], [])
        if any(abs(e["wave"] - o["wave"]) <= max(EVENT_SAME_A, 2 * e["width"])
               and _separation(e["ra"], e["dec"], o["ra"], o["dec"]) < reach for o in near):
            continue
        near.append(e)
        kept.append(e)
    return kept


class ExpectedFalse:
    """Expected number of false confirmations above a score: the upper limit of the Poisson count of shifted
    events, with their mean weight, divided by the number of shifts."""

    def __init__(self, events, n_shifts):
        order = sorted(events, key=lambda e: e["score"])
        self.scores = np.array([e["score"] for e in order], float)
        weights = np.array([e["weight"] for e in order], float)
        self.tail = np.concatenate([np.cumsum(weights[::-1])[::-1], [0.0]])
        self.default = float(np.median(weights)) if len(weights) else 1.0
        self.n_shifts = n_shifts

    def __call__(self, threshold: float) -> float:
        first = int(np.searchsorted(self.scores, threshold, side="right"))
        count = len(self.scores) - first
        weight = self.tail[first] / count if count else self.default
        return float(stats.chi2.ppf(POISSON_UPPER_LEVEL, 2 * count + 2) / 2 * weight / self.n_shifts)


class PooledExpected(ExpectedFalse):
    """The same from the shifted events of this field and of like fields together: the rate per shifted fit of all
    of them, times this field's number of fits."""

    def __init__(self, events, n_shifts, n_trials, pool):
        super().__init__(list(events) + list(pool["events"]), n_shifts)
        self.share = n_trials / float(n_trials + pool["trials"])

    def __call__(self, threshold: float) -> float:
        return super().__call__(threshold) * self.share


def write_pool(path, candidate_files) -> int:
    """The shifted events of verified candidate files (of one resolution mode) as one file for ``VerifyConfig.pool``.
    Returns the number of fields."""
    events, trials, modes = [], 0, set()
    for name in candidate_files:
        with fits.open(name) as hdul:
            header = hdul[1].header
            if not header.get("S3NTRIAL", 0):
                continue
            modes.add(header.get("S3MODE", ""))
            trials += int(header["S3NTRIAL"])
            events.append(Table(hdul["SEG3DSHIFT"].data))
    if len(modes) > 1:
        raise ValueError(f"fields of more than one mode: {sorted(modes)}")
    table = vstack(events) if events else Table(names=("score", "weight"))
    table.meta.update(NTRIAL=trials, NFIELD=len(events), MODE=modes.pop() if modes else "")
    table.write(str(path), overwrite=True)
    return len(events)


def load_pool(path, mode: str):
    """dict(events, trials) of a pool file, or None without one. A pool of another mode is refused."""
    if path is None:
        return None
    table = Table.read(path)
    if str(table.meta.get("MODE", "")).upper() != mode.upper():
        raise ValueError(f"{path}: pool of mode {table.meta.get('MODE')!r}, field of mode {mode!r}")
    return dict(events=[dict(score=float(r["score"]), weight=float(r["weight"])) for r in table],
                trials=int(table.meta["NTRIAL"]))


def field_threshold(scores, expected: ExpectedFalse, alpha: float, at_least: int = 0):
    """The lowest score T (not below UNCERTAIN_MIN_SCORE) with expected(T) / (number above T) <= alpha, or None.
    ``at_least``: the number taken when fewer are above T (1 with a pooled control: a field with no real line still
    gets the score above which less than alpha false events are expected)."""
    scores = np.asarray(scores, float)
    scores = scores[np.isfinite(scores)]
    trials = expected.scores[expected.scores > UNCERTAIN_MIN_SCORE]      # the ratio can only improve at these
    for threshold in np.concatenate([[UNCERTAIN_MIN_SCORE], trials]):
        n = max(int((scores > threshold).sum()), at_least)
        if not n:
            return None
        if expected(threshold) / n <= alpha:
            return float(threshold)
    return None


def _group(rows, order, psf, scale):
    """sources: rows whose places agree within their errors; returns a list of lists of indices"""
    groups = []
    for i in order:
        r = rows[i]
        for g in groups:
            first = rows[g[0]]
            limit = np.clip(np.hypot(r["pos_error"], first["pos_error"]), SAME_SOURCE_MIN_ARCSEC * scale, psf)
            if _separation(r["ra"], r["dec"], first["ra"], first["dec"]) <= limit:
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def _n_lines(rows, members) -> int:
    waves = sorted((rows[i]["wave"], rows[i]["width"]) for i in members)
    return 1 + sum(waves[n][0] - waves[n - 1][0] > max(LINE_SEPARATION_A, waves[n][1]) for n in range(1, len(waves)))


def judge(rows, events, *, alpha, n_shifts, n_trials, windows, high_resolution, psf, reach, scale=1.0,
          detection_threshold=6.0, pool=None, single_line=False):
    """The outcome of every candidate.

    rows: one dict per candidate and sign-flipped detection: sign, wave (air), width, snr, ra, dec, pos_error,
    score (nan without the exposure test), ts, fixed, absorption; with ``single_line`` also second and sky.
    events: of shifted_events.
    n_trials: shifted fits made; with none there is no control and nothing is confirmed (no event because nothing
    was tried is not the same as no event in many tries).
    Returns (verdicts, summary): a verdict (outcome, reason, source, n_lines, warning) per row (flipped rows:
    empty). n_lines: the lines of its source, 0 without one."""
    weak = [r["ts"] for r in rows if r["sign"] > 0 and r["snr"] < detection_threshold + EVENT_TS_SNR_MARGIN
            and np.isfinite(r["ts"])]
    min_ts = max(float(np.percentile(weak, EVENT_TS_PERCENTILE)) if weak else EVENT_TS_WITHOUT_WEAK,
                 EVENT_TS_FLOOR)
    counted = count_events(events, min_ts, windows, reach)
    pooled = pool is not None and n_trials > 0
    expected = PooledExpected(counted, n_shifts, n_trials, pool) if pooled else ExpectedFalse(counted, n_shifts)
    testable = lambda r: bool(np.isfinite(r["score"]))
    positive = [i for i, r in enumerate(rows) if r["sign"] > 0]
    threshold = None
    if n_trials > 0 and (pooled or any(testable(rows[i]) for i in positive)):
        threshold = field_threshold([rows[i]["score"] for i in positive if not rows[i]["fixed"]], expected, alpha,
                                    at_least=1 if pooled else 0)
    verdicts = [dict(outcome="", reason="", source=-1, n_lines=0, warning=False) for _ in rows]

    def say(i, outcome, reason):
        verdicts[i].update(outcome=outcome, reason=reason)

    above = [i for i in positive if threshold is not None and testable(rows[i]) and not rows[i]["fixed"]
             and rows[i]["score"] > threshold]
    for i in positive:
        r = rows[i]
        if not testable(r):
            say(i, REJECTED, NOT_VERIFIABLE)
        elif r["fixed"]:
            say(i, UNCERTAIN if r["score"] >= UNCERTAIN_MIN_SCORE else REJECTED, "fixed instrument wavelength")
        elif r["score"] < UNCERTAIN_MIN_SCORE:
            say(i, REJECTED, f"score below {UNCERTAIN_MIN_SCORE:g}")
        else:
            say(i, UNCERTAIN, "no control in this field" if n_trials <= 0 else "no threshold in this field"
                if threshold is None else "score below the field threshold")
    n_sources = 0
    for group in _group(rows, sorted(above, key=lambda i: (-rows[i]["score"], rows[i]["wave"])), psf, scale):
        lines = _n_lines(rows, group)
        for i in group:
            verdicts[i]["n_lines"] = lines
            if lines < 2 and single_line:
                fault = one_line_fault(rows[i])
                say(i, UNCERTAIN if fault else CONFIRMED, "one line: " + fault if fault else ONE_LINE)
            elif lines < 2 and not high_resolution:
                say(i, UNCERTAIN, "single line at low resolution")
            else:
                say(i, CONFIRMED, "score above the field threshold")
            verdicts[i]["source"] = n_sources
        n_sources += 1
    # places the exposure test cannot judge: several lines there are not nothing
    untested = [i for i in positive if not testable(rows[i]) and not rows[i]["fixed"]]
    for group in _group(rows, sorted(untested, key=lambda i: (-rows[i]["snr"], rows[i]["wave"])), psf, scale):
        if _n_lines(rows, group) > 1:
            for i in group:
                say(i, UNCERTAIN, "several lines, no exposure test")
                verdicts[i]["source"] = n_sources
                verdicts[i]["n_lines"] = _n_lines(rows, group)
            n_sources += 1
    n_false = None if threshold is None else expected(threshold)
    n_flipped = None if threshold is None else sum(
        1 for r in rows if r["sign"] < 0 and testable(r) and not r["fixed"] and not r["absorption"]
        and r["score"] > threshold)
    warning = threshold is not None and n_flipped > n_false
    n_confirmed = sum(v["outcome"] == CONFIRMED for v in verdicts)
    for v in verdicts:
        v["warning"] = bool(warning and v["outcome"] == CONFIRMED)
    summary = dict(threshold=threshold, expected_false=n_false, n_above=len(above), n_confirmed=n_confirmed,
                   n_uncertain=sum(v["outcome"] == UNCERTAIN for v in verdicts), n_flipped=n_flipped,
                   warning=warning, min_ts=min_ts, n_events=len(counted), alpha=alpha, n_shifts=n_shifts,
                   n_trials=int(n_trials),
                   psf=float(psf), events=counted)
    return verdicts, summary


def seeing_arcsec(header) -> float:
    """guider seeing of the observation, or the default"""
    values = [float(header[k]) for k in ("AGXSEE", "AGYSEE") if k in header]
    values = [v for v in values if 0 < v < 10]
    return float(np.mean(values)) if values else SEEING_DEFAULT_ARCSEC


# ----------------------------------------------------------------------
# Candidates of one field
# ----------------------------------------------------------------------

def sky_under(exposures, wave, width_A) -> float:
    """The strongest sky model, relative to its running median, within one line width (median over the exposures)."""
    values = []
    for e in exposures:
        if "sky_ratio" not in e:
            continue
        c, half = (wave - e["wave"][0]) / e["step"], max(1.0, width_A / e["step"])
        part = e["sky_ratio"][max(int(np.floor(c - half)), 0):max(int(np.ceil(c + half)) + 1, 0)]
        if len(part):
            values.append(float(part.max()))
    return float(np.median(values)) if values else 1.0


def one_line_fault(row) -> str:
    """Why a place with one line above the threshold may not be confirmed ("" if it may)."""
    if row.get("bright"):
        return "on a bright source"
    if not row.get("second", 0.0) >= SINGLE_LINE_SECOND_SNR:
        return "not in a second exposure"
    if row.get("sky", 1.0) >= SINGLE_LINE_SKY_RATIO:
        return "on a sky line"
    return ""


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


def verify_candidates(candidates, places, air_waves, widths_A, signs, cube_files, continuum,
                      config: VerifyConfig | None = None, arms=None, arm_widths_A=None, exclusions=None,
                      left_out=None) -> dict:
    """The exposure score of every candidate, and the events of the shifted exposures.

    candidates: objects with an ``arm`` index; places: (ra, dec) of each; air_waves: its wavelength in air;
    widths_A: the FWHM of the line template that found it; signs: +1 or -1; cube_files: per arm;
    continuum: (ra, dec, size in arcsec) of the continuum sources of the field; arm_widths_A: per arm, the
    line widths of the search (the shifted exposures are run for these; None: no shifted exposures).
    exclusions: per arm, (from, to, ...) wavelengths that are not read; left_out: function (ra, dec) -> True for
    positions that are not read. Both hold for the fits and for the shifted exposures (the flux error between
    exposures is still measured on the continuum sources, wherever they are).
    Returns dict(results = one dict per candidate (the fit, plus ``reason``), events, flux_error, n_flux_ratios,
    mode, windows, high_resolution, scale, reach, psf).
    """
    config = config or VerifyConfig()
    header = fits.getheader(cube_files[0], 0)
    model = SourceModel(0.5 if aps_cube_corrections.ifu_mode(header) == "MIFU" else 1.0)
    mode = str(header.get("MODE", "")).upper()
    high = "HIGH" in mode
    windows = load_fixed_waves(config.fixed_waves, mode)
    arms = [read_arm(f) for f in cube_files] if arms is None else arms
    if config.flux_error is None:
        flux_error, n_ratios = measure_flux_error(arms, [c[:2] for c in continuum], model)
    else:
        flux_error, n_ratios = float(config.flux_error), 0
    if exclusions is not None or left_out is not None:
        arms = [[leave_out(e, () if exclusions is None else exclusions[a], left_out) for e in exposures]
                for a, exposures in enumerate(arms)]
    results = [None] * len(candidates)
    events, trials, shifted = [], 0, []
    for arm, exposures in enumerate(arms):
        mine = [i for i, c in enumerate(candidates) if c.arm == arm]
        if len(exposures) < 2:
            for i in mine:
                results[i] = dict(reason=NOT_VERIFIABLE, n_exp=len(exposures),
                                  fixed=in_windows(air_waves[i], windows))
            continue
        searched = set() if arm_widths_A is None else {round(float(w), 3) for w in arm_widths_A[arm]}
        for width in sorted({round(float(widths_A[i]), 3) for i in mine} | searched):
            lines = [filtered(e, width) for e in exposures]
            if width in searched:
                shifted.append((arm, width, lines))
            for i in (i for i in mine if round(float(widths_A[i]), 3) == width):
                ra, dec = places[i]
                fit = fit_candidate(model, exposures, lines, ra, dec, air_waves[i], signs[i], flux_error, high)
                if fit is None:
                    results[i] = dict(reason=NO_FIBRES, n_exp=0, fixed=in_windows(air_waves[i], windows))
                    continue
                fit["fixed"] = in_windows(air_waves[i], windows)
                fit["sky"] = sky_under(exposures, air_waves[i] + fit["dwave"], width)
                fit["ra"] = ra + fit["dx"] / 3600 / np.cos(np.radians(dec))
                fit["dec"] = dec + fit["dy"] / 3600
                fit["reason"] = SEEN_ONCE if fit["cover2"] < SEEN_ONCE_COVER else SCORED
                fit["arm"], fit["width"] = arm, width
                fit["cont_sigma"], fit["line_to_cont"] = continuum_under(
                    exposures, lines, fit["ra"], fit["dec"], air_waves[i] + fit["dwave"], width, signs[i],
                    CONTINUUM_MATCH_ARCSEC * model.scale)
                fit["absorption"] = is_absorption(signs[i], fit["cont_sigma"], fit["line_to_cont"])
                results[i] = fit
    real = [(r["ra"], r["dec"], air_waves[i] + r["dwave"]) for i, r in enumerate(results)
            if signs[i] > 0 and r is not None and r.get("score", 0) > LIT_SCORE]
    for arm, width, lines in shifted:
        rng = np.random.default_rng([config.seed, arm, int(round(width * 1000))])
        found, _, made = shifted_events(model, arms[arm], lines, width, continuum, flux_error, config, rng, real)
        events += found
        trials += made
    psf = float(np.hypot(2 * model.radius, seeing_arcsec(header)))
    return dict(results=results, events=events, n_trials=trials, flux_error=flux_error, n_flux_ratios=n_ratios, mode=mode,
                windows=windows, high_resolution=high, scale=model.scale, reach=model.reach, psf=psf, arms=arms)


#: columns of the candidate table: (name, key of the result, empty value)
COLUMNS = (("exp_arm", "arm", -1), ("exp_width_A", "width", np.nan), ("exp_score", "score", np.nan), ("exp_chi2_source", "ts", np.nan), ("exp_chi2_single", "single", np.nan),
           ("exp_sigma_arcsec", "sigma", np.nan), ("exp_RA", "ra", np.nan), ("exp_DEC", "dec", np.nan),
           ("exp_pos_error_arcsec", "pos_error", np.nan), ("exp_dwave_A", "dwave", np.nan),
           ("exp_flux", "amp", np.nan), ("exp_n", "n_exp", 0), ("exp_cover2", "cover2", np.nan),
           ("exp_cont_sigma", "cont_sigma", np.nan), ("exp_line_to_cont", "line_to_cont", np.nan),
           ("verify_fixed_wave", "fixed", False), ("verify_absorption", "absorption", False),
           ("verify_outcome", "outcome", ""), ("verify_source", "source", -1), ("verify_warning", "warning", False),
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
    for key, value, comment in (
            ("S3ALPHA", info["alpha"], "largest expected false fraction asked for"),
            ("S3THRESH", info["threshold"], "exposure score to confirm (-1: none)"),
            ("S3EXPF", info["expected_false"], "expected false confirmations (-1: none)"),
            ("S3NCONF", info["n_confirmed"], "confirmed lines"),
            ("S3NUNC", info["n_uncertain"], "uncertain lines"),
            ("S3NFLIP", info["n_flipped"], "sign-flipped detections above the threshold"),
            ("S3WARN", info["warning"], "more flipped than expected"),
            ("S3NSHIFT", info["n_shifts"], "shifts of the shifted exposures"),
            ("S3NTRIAL", info["n_trials"], "shifted fits made (0: no control)"),
            ("S3SEED", info["seed"], "seed of the shifts"),
            ("S3MINTS", info["min_ts"], "chi-square a shifted event must reach"),
            ("S3PSF", info["psf"], "arcsec, upper limit of one source"),
            *((("S3STRICT", True, "places with a single line are not listed"),) if info.get("strict") else ())):
        value = -1 if value is None else (round(value, 4) if isinstance(value, float) else value)
        main.header[key] = (value, comment)
    flipped = fits.table_to_hdu(out["flipped_table"])
    flipped.name = "SEG3DFLIP"
    events = info["events"]
    shifted = fits.table_to_hdu(Table({name: np.array([e[name] for e in events], float)
                                       for name in ("shift", "score", "ts", "wave", "ra", "dec", "width", "weight")}))
    shifted.name = "SEG3DSHIFT"
    fits.HDUList([fits.PrimaryHDU(), main, flipped, shifted]).writeto(str(path), overwrite=True)


def write_uncertain(path, table, stamps, meta) -> None:
    """The side list: the uncertain candidates with score and reason, and a small image of each
    (continuum-removed line image at the cube's spaxels, extension STAMPS, one plane per row)."""
    names = [n for n in ("id", "RA_icrs", "DEC_icrs", "wave_A", "snr", "exp_score", "exp_cover2", "verify_source",
                         "verify_reason") if n in table.colnames]
    listed = fits.table_to_hdu(table[names])
    listed.header.update(meta)
    image = fits.ImageHDU(np.asarray(stamps, np.float32), name="STAMPS")
    fits.HDUList([fits.PrimaryHDU(), listed, image]).writeto(str(path), overwrite=True)


def add_columns(table, results) -> None:
    """The verification columns, in the order of the table's rows."""
    for name, key, empty in COLUMNS:
        values = [empty if r is None else r.get(key, empty) for r in results]
        if isinstance(empty, str):
            table[name] = np.array(values, dtype="U40")
        else:
            table[name] = np.array(values, dtype=type(empty) if isinstance(empty, (bool, int)) else float)
