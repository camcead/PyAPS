"""
aps_ifu_seg3d.py
=================

Optional 3D matched-filter emission-line source detection for WEAVE IFU
L1 stackcube files -- a companion to the 2D white-light-collapse +
SExtractor detection (``ifu_seg2d`` in aps_ifu_prepare.py), NOT a
replacement. seg2d collapses the cube to a single white-light image and
runs sep on it, which is the right tool for continuum sources but
structurally cannot find a source whose significance is concentrated in a
handful of spectral channels (an emission line, or a feature visible in
only part of the bandpass): summing over thousands of channels dilutes
such a signal by roughly sqrt(n_channels) while adding n_channels worth of
noise, so an 8-sigma detection in 5 channels can be a ~1-sigma bump in a
4000-channel collapse.

This module runs the LSDCat/CubEx/ORIGIN family of methods instead:
continuum removal -> ivar noise recalibration -> a bank of 3D matched
filters (Gaussian spatial PSF x Gaussian spectral line profile) ->
3D connected-component candidate extraction -> a veto chain -> an
empirical purity self-check via the sign-flipped cube.

Everything here was iteratively validated against a real WEAVE LIFU cube
(stackcube_<runid>.fit, BLUE arm) before being wired in. Two findings from
that validation are baked into the defaults and are worth knowing before
changing them:

  - ivar noise recalibration is the single most important step. The L1
    ivar cube underestimated the true per-pixel noise by a factor of
    ~3.2x in sigma (~10x in variance) on the test cube -- confirmed via
    the tail-inclusive (16th/84th percentile) spread of the pull
    distribution (residual/sigma_ivar), NOT a sigma-clipped std (iterative
    3-sigma clipping discards the very tail this needs to measure, and
    gave a falsely reassuring ~1.08x). Skipping this step reproduces the
    original failure mode: purity goes *negative* and gets *worse* at
    higher SNR threshold, because real (if unremarkable) noise
    fluctuations cross nominal thresholds far too easily.
  - the continuum is a running median of 300 A over the valid channels of
    each spaxel, repeated with the first-pass lines left out. It has no
    random start, so the same cube gives the same table (the eigenspectrum
    subtraction, still selectable as "pca", does not).

The filtered cube is divided by its own scatter, measured per wavelength
layer and arm on spaxels without sources, so the threshold refers to the
noise the data show (spaxels share fibres, so errors do not add in
quadrature). A position is searched when at least half of the template has
data; a partly covered spatial bin is scaled to its full area.

Purity plateaus around 0.6-0.8 rather than reaching
1 (see post_veto_purity_scan / the returned 'purity_scan' entry) -- that
residual contamination needs a different class of tool (injection-recovery
testing, or a trained classifier on the candidate list, as ORIGIN/MUSE-Wide
do) rather than more threshold tuning, and is not attempted here.

This module is opt-in end to end: ``ifu_worker_prepare(seg3d=True, ...)``
runs it *alongside* whatever seg2d/classification already do, and it never
touches the patch_file / patch_table / classification pipeline. The
default (``seg3d=False``) leaves current behaviour completely unchanged.

Scope note: the comparison figure's "2D" panel is this module's own
internal sep pass on its own white-light collapse, not a re-use of
whatever the sibling seg2d run may have computed on a possibly different
(reprojected/PS1) grid -- deliberately, to avoid silently mixing two
different pixel grids. It is still a fair, like-for-like comparison of
"2D continuum detection" vs "3D matched-filter detection" on the same data.

Cube loading (load_wavelength_range) is built directly on aps_utils.APSOB
-- PyAPS's own established, tested L1-reading pipeline (sensitivity
correction, gap masking, safe_mask_gaps, tellurics, and join_arms with its
mask_bad_overlap arm-overlap handling), the same mechanism every other
aps_ifu_*.py script uses, rather than a parallel hand-rolled reader. The
raster (nwave, ny, nx) cube shape a spatial matched filter needs is
reconstructed from APSOB's per-spaxel output via the same APS_ID-raster
pattern aps_make_joint_cube.py already established for exactly this
purpose (build an APS_ID grid matching the cube's pixel shape, then place
each spaxel's processed spectrum at its (y, x) position).
"""
from __future__ import annotations

import os
import warnings
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import sep
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy.table import Table, hstack, vstack
from scipy import ndimage

from PyAPS.aps_utils import APSOB, a2v, aperture_sky_region, ifu_cube
from PyAPS.aps_ifu_spaxel_contrib import resolve_single_exposure_files
from PyAPS import aps_constants, aps_cube_corrections, aps_ifu_collapse, aps_ifu_positions
from PyAPS import aps_ifu_seg3d_strict, aps_ifu_seg3d_verify

FWHM_SIGMA = 2.3548200450309493  # 2*sqrt(2*ln2)


# ----------------------------------------------------------------------
# Cube I/O
# ----------------------------------------------------------------------

@dataclass
class Cube:
    data: np.ndarray      # (nwave, ny, nx)
    ivar: np.ndarray      # (nwave, ny, nx)
    header: fits.Header
    wave: np.ndarray      # (nwave,)
    collapse: np.ndarray  # (ny, nx) white-light image, from the L1 COLLAPSE3 ext
    collapse_ivar: np.ndarray
    ra: np.ndarray | None = None      # (ny, nx) position of each spaxel as APSOB gives it
    dec: np.ndarray | None = None
    fwhm: np.ndarray | None = None    # (nwave,) instrumental FWHM in A, the general curve
    source: object = None             # the aps_utils.IFUCube; source.fwhm_at(iy, ix, wave) is a spaxel's own width


def _native_wave_range(fname: str) -> tuple[float, float]:
    """A file's own (unclipped) wavelength coverage, from its AWAV WCS
    (CRVAL3/CD3_3/NAXIS3 on the same HDU 1 that load_wavelength_range
    already reads for pixel_shape) -- no APSOB/L1-reader round trip needed
    just to answer "does this arm even reach into [lmin, lmax]"."""
    h = fits.getheader(fname, 1)
    lo = h["CRVAL3"]
    hi = h["CRVAL3"] + h["NAXIS3"] * h["CD3_3"]
    return (lo, hi) if lo <= hi else (hi, lo)


def load_wavelength_range(infiles: list[str], lmin: float, lmax: float, *,
                           sens_corr: bool = True, mask_gaps: bool = True,
                           safe_mask_gaps: bool = True, tellurics: bool = False,
                           vacuum: bool = False, arms_ratio: list[float] | None = None,
                           crr: bool = False, catdir: str | None = None, caldir: str | None = None,
                           spaxel_weighted_lsf: bool = True) -> Cube:
    """Load exactly the data covering [lmin, lmax] Angstrom, built directly
    on aps_utils.APSOB -- PyAPS's own established, tested L1-reading
    pipeline (the same one every other aps_ifu_*.py script uses for real
    science-grade extraction), not a parallel hand-rolled FITS reader.

    infiles can be one file or several (whatever was already passed to the
    surrounding aps_ifu_prepare.py run -- this does not go hunting for
    companion files on disk). Before touching APSOB at all, each file's own
    native wavelength range (from its header, see _native_wave_range) is
    clipped to [lmin, lmax] and only kept if it contributes a meaningful
    amount of EXCLUSIVE coverage beyond the other file(s) already kept (see
    the note above _native_wave_range's call site for why this can't be
    left to APSOB itself), and join_arms is enabled only when more than one
    file survives that filter -- generic over 1, 2, or more arms, nothing
    here is hardcoded to a blue/red pair. When join_arms does run, that's
    also where APSOB's own mask_bad_overlap handles the physical overlap
    between arms (WEAVE blue/red overlap by ~145A) by comparing median
    flux in the shared region, rather than this module guessing
    which arm should "win" a boundary.

    sens_corr/mask_gaps/safe_mask_gaps/tellurics/vacuum/arms_ratio/crr are
    passed straight through to APSOB -- see its docstring for each; these
    are the SAME flags (--sens_corr, --mask_gaps, --safe_mask_gaps,
    --tellurics, --vacuum) aps_ifu_prepare.py already accepts on its CLI
    for the rest of the pipeline, reused here rather than inventing
    parallel seg3d-specific settings. Skipping safe_mask_gaps/mask_gaps
    risks reporting fake line-only "detections" that are really just
    unflagged CCD-gap residuals -- keep both on unless you have a specific
    reason not to.

    The raster (nwave, ny, nx) shape a spatial matched filter needs is not
    APSOB's native output (a flat list of per-spaxel spectra) -- it's
    reconstructed via the same APS_ID-grid pattern aps_make_joint_cube.py
    already established for exactly this purpose: build an APS_ID array
    matching the reference file's pixel_shape, then place each spaxel's
    processed spectrum at its (y, x) position, using idfx() for O(1)
    aps_id -> spaxel lookup (the make_joint_cube.py reference implementation
    uses a slow `id in targs.id()` list-membership check per spaxel;
    idfx() avoids that here).

    White-light image: built from the cube loaded here (aps_ifu_collapse), so it has the same calibration and
    masks as the spectra; CPS's collapsed extension is not used.
    """
    # APSOB does NOT reliably drop a file whose native coverage doesn't
    # reach [lmin, lmax] before join_arms runs. Worse, a file can carry a
    # genuine (if thin) *nominal* overlap with [lmin, lmax] and still be
    # entirely redundant once clipped -- e.g. WEAVE's blue/red arms overlap
    # by ~145A around the arm boundary, but if [lmin, lmax] itself already
    # ends inside (or before) that boundary, the blue arm alone already
    # covers the FULL requested window and the red arm's clipped slice
    # contributes zero NEW wavelengths beyond it. join_arms' overlap-region
    # search then looks for red-arm wavelengths above blue's clipped max,
    # finds none, and crashes on an empty array. So: decide which files are
    # actually worth joining ourselves, by how much EXCLUSIVE clipped
    # coverage each contributes beyond what's already kept -- not just
    # whether its native range nominally touches [lmin, lmax] -- before
    # APSOB/join_arms ever sees them.
    MIN_EXCLUSIVE_COVERAGE_A = 20.0  # a real second arm contributes far more than this within any sane seg3d window; a redundant sliver (the failure mode above) contributes ~0

    clipped = []
    for i, f in enumerate(infiles):
        lo, hi = _native_wave_range(f)
        clo, chi = max(lo, lmin), min(hi, lmax)
        if chi > clo:
            clipped.append((i, f, clo, chi))
    if not clipped:
        raise ValueError(
            f"None of {list(infiles)} overlap the requested wavelength range "
            f"[{lmin:.1f}, {lmax:.1f}]A"
        )
    # widest clipped range first, so the "primary" arm is whichever one
    # actually carries the bulk of the requested window -- this ordering is
    # only used to decide what to keep; the original infiles order (and
    # arms_ratio's alignment to it) is preserved below.
    by_width = sorted(clipped, key=lambda c: c[3] - c[2], reverse=True)

    kept_idx = {by_width[0][0]}
    covered_lo, covered_hi = by_width[0][2], by_width[0][3]
    for i, f, clo, chi in by_width[1:]:
        exclusive = max(0.0, chi - covered_hi) + max(0.0, covered_lo - clo)
        if exclusive >= MIN_EXCLUSIVE_COVERAGE_A:
            kept_idx.add(i)
            covered_lo, covered_hi = min(covered_lo, clo), max(covered_hi, chi)
        else:
            print(f"aps_ifu_seg3d: dropping {f} -- its clipped range [{clo:.1f}, {chi:.1f}]A "
                  f"contributes only {exclusive:.1f}A beyond what [{covered_lo:.1f}, "
                  f"{covered_hi:.1f}]A already covers within the requested "
                  f"[{lmin:.1f}, {lmax:.1f}]A window -- too little to safely join_arms")

    overlapping = [f for i, f in enumerate(infiles) if i in kept_idx]
    overlapping_arms_ratio = (
        [r for i, r in enumerate(arms_ratio) if i in kept_idx] if arms_ratio is not None else None
    )

    join_arms = len(overlapping) > 1
    wlranges = [[lmin, lmax]] * len(overlapping)

    targs = APSOB(
        overlapping, wlranges=wlranges, sens_corr=sens_corr, mask_gaps=mask_gaps,
        safe_mask_gaps=safe_mask_gaps, tellurics=tellurics, vacuum=vacuum,
        arms_ratio=overlapping_arms_ratio, join_arms=join_arms, crr=crr, skysub=True, collapse=False,
        normalize_ivar=False,   # the measured ivars: no rescaling that gives both arms the same chi-square
        catdir=catdir, caldir=caldir,       # caldir: the calibration LSF of the night
        spaxel_weighted_lsf=spaxel_weighted_lsf,            # a curve per spaxel, as ExGal and Gal have
    )

    used_infiles = list(targs.infiles())
    print(f"aps_ifu_seg3d: APSOB loaded [{lmin:.1f}, {lmax:.1f}]A from {used_infiles} "
          f"(join_arms={join_arms}, sens_corr={sens_corr}, mask_gaps={mask_gaps}, "
          f"safe_mask_gaps={safe_mask_gaps})")

    cube = ifu_cube(targs)                  # candidates get their RA/Dec from its header
    del targs                               # its spectra are in the cube now
    wave, data, ivar, ref_header = cube.wave, cube.flux, cube.ivar, cube.header
    # the white-light image of this cube as APS builds it (aps_ifu_collapse): calibrated, masked spectra
    spaxels = (data.reshape(len(wave), -1).T, ivar.reshape(len(wave), -1).T)
    white = aps_ifu_collapse.collapse_spectra([(wave, *spaxels)])
    collapse = np.nan_to_num(white.image).reshape(data.shape[1:])
    good = np.isfinite(white.error) & (white.error > 0)
    collapse_ivar = np.where(good, np.divide(1.0, white.error ** 2, out=np.zeros_like(white.error), where=good),
                             0.0).reshape(data.shape[1:])

    return Cube(data, ivar, ref_header, wave, collapse, collapse_ivar, cube.ra, cube.dec, cube.fwhm, cube)


def arm_ranges(infiles: list[str], lmin: float | None = None, lmax: float | None = None) -> list[tuple[str, float, float]]:
    """(file, lo, hi) of every arm that is searched, blue first. The ranges come from the files' own headers;
    lmin / lmax only clip them (None = the whole arm). An arm that adds less than 20 A to the others is left out."""
    arms = []
    for f in infiles:
        lo, hi = _native_wave_range(f)
        lo = lo if lmin is None else max(lo, lmin)
        hi = hi if lmax is None else min(hi, lmax)
        if hi > lo:
            arms.append((f, lo, hi))
    kept: list[tuple[str, float, float]] = []
    for f, lo, hi in sorted(arms, key=lambda a: a[1] - a[2]):          # widest first
        covered = sum(max(0.0, min(hi, h) - max(lo, l)) for _, l, h in kept)
        if (hi - lo) - covered >= 20.0:
            kept.append((f, lo, hi))
        else:
            print(f"aps_ifu_seg3d: {f} adds nothing to the other arms in [{lo:.1f}, {hi:.1f}]A, not searched")
    if not kept:
        raise ValueError(f"None of {list(infiles)} overlap the requested wavelength range [{lmin}, {lmax}]A")
    return sorted(kept, key=lambda a: a[1])


def merge_arm_candidates(cands: list[Candidate], dxy: int = 3, dwave: float = 5.0) -> list[Candidate]:
    """One line seen by two arms where they overlap is one candidate: keep the higher S/N. Candidates of the
    same arm are left as they are (dedupe_candidates has seen them)."""
    kept: list[Candidate] = []
    for c in sorted(cands, key=lambda c: -c.snr):
        if any(k.arm != c.arm and abs(c.ix - k.ix) <= dxy and abs(c.iy - k.iy) <= dxy and abs(c.wave - k.wave) <= dwave
               for k in kept):
            continue
        kept.append(c)
    return kept


def rebin_wcs(wcs: WCS, bin_factor: int) -> WCS:
    """WCS for a block-binned image (bin_factor x bin_factor, starting at
    pixel 0) -- standard CRPIX/CD rescaling, exact for the no-rotation case
    (true for WEAVE's white-light images) and used here only for
    diagnostic-figure tick labels/hover, not astrometry."""
    if bin_factor <= 1:
        return wcs
    out = deepcopy(wcs)
    out.wcs.crpix = (np.array(out.wcs.crpix) - 0.5) / bin_factor + 0.5
    if out.wcs.has_cd():
        out.wcs.cd = np.array(out.wcs.cd) * bin_factor
    else:
        out.wcs.cdelt = np.array(out.wcs.cdelt) * bin_factor
    return out


# ----------------------------------------------------------------------
# Preprocessing: wavelength masking + spatial binning
# ----------------------------------------------------------------------

#: night-sky emission lines (air, A): the sky_ regions of configs/ExGal_configs/ppxf-emission-lines.yaml
SKY_LINES_A = (
    5577.40, 5889.90, 6157.50, 6300.30, 6363.80, 7275.05, 7282.99, 7314.78, 7339.48, 7400.41, 7522.58, 7711.57,
    7715.83, 7749.48, 7759.06, 7793.17, 7807.86, 7839.90, 7852.27, 7859.77, 7869.39, 7912.33, 7920.30, 7930.87,
    7948.00, 7963.93, 7992.44, 8024.99, 8061.98, 8280.99, 8288.57, 8344.57, 8352.76, 8382.35, 8399.12, 8415.21,
    8430.08, 8451.99, 8465.21, 8493.34, 8504.63, 8538.57, 8761.28, 8767.88, 8776.20, 8778.31, 8791.17, 8827.07,
    8836.54, 8867.54, 8885.80, 8903.08, 8919.73, 8943.39, 8957.92, 8988.32, 9001.58, 9049.85, 9313.32, 9323.71,
    9375.93, 9439.70, 9476.96, 9519.53)
SKY_HALF_WIDTH_FWHM = 1.0                      # a window reaches this many LSF FWHM to each side of its line
ARM_TRIM_A = {"LOWRES": 100.0, "HIGHRES": 100.0}   # left out at both ends of every arm; chosen on old fields
RESOLVING_POWER = {"LOWRES": 2500.0, "HIGHRES": 20000.0}


def static_exclusions(mode: str, ranges: list) -> list:
    """The wavelengths that are not searched, per arm: a list of (from, to, why) in Angstrom for every (lo, hi) of
    ``ranges`` (the whole arms). Ends of the arm, windows round the sky lines (from the LSF FWHM) and, at low
    resolution, everything two arms both cover."""
    mode = "HIGHRES" if "HIGH" in mode.upper() else "LOWRES"
    trim, power = ARM_TRIM_A[mode], RESOLVING_POWER[mode]
    both = []
    if mode == "LOWRES":
        for i, (lo, hi) in enumerate(ranges):
            for lo2, hi2 in ranges[i + 1:]:
                if min(hi, hi2) > max(lo, lo2):
                    both.append((max(lo, lo2), min(hi, hi2), "overlap of the arms"))
    out = []
    for lo, hi in ranges:
        arm = [(lo, lo + trim, "arm end"), (hi - trim, hi, "arm end")]
        for line in SKY_LINES_A:
            half = SKY_HALF_WIDTH_FWHM * line / power
            if line + half > lo and line - half < hi:
                arm.append((line - half, line + half, "sky line"))
        out.append(arm + [b for b in both if b[1] > lo and b[0] < hi])
    return out


def in_ranges(wave: np.ndarray, ranges) -> np.ndarray:
    """True where the wavelength lies in one of the (from, to, ...) ranges."""
    inside = np.zeros(len(wave), bool)
    for r in ranges:
        inside |= (wave >= r[0]) & (wave <= r[1])
    return inside


def write_excluded_waves(path: str, mode: str, exclusions: list) -> None:
    """One line "LOWRES|HIGHRES from to" per stretch of wavelength that no arm searches or that an arm leaves out."""
    mode = "HIGHRES" if "HIGH" in mode.upper() else "LOWRES"
    with open(path, "w") as out:
        for arm in exclusions:
            for r in sorted(arm):
                out.write(f"{mode} {r[0]:.2f} {r[1]:.2f}\n")


def wavelength_mask(wave: np.ndarray, sky_dominated_min_A: float | None = None, excluded=()) -> np.ndarray:
    """Static, physics-informed bad-wavelength mask (True = usable):
    optionally excludes everything redward of sky_dominated_min_A (OH
    airglow forest dominates there -- relevant if lmax reaches into the
    RED arm, e.g. pass 8000; None=off). Complementary to coincidence_veto,
    which is data-driven and only sees problems visible in this cube's own
    statistics -- this is the static list of known-bad regions applied up
    front, standard practice in MUSE/WEAVE-style pipelines. ``excluded``: the (from, to, why) ranges of this
    arm from ``static_exclusions``.

    No longer trims a fixed margin off the loaded data's own edges (an
    earlier edge_trim_A parameter did this) -- load_wavelength_range's
    lmin/lmax ARE that margin now: the caller picks bounds with enough
    clearance from an arm's true edge themselves, rather than the pipeline
    auto-trimming a fixed amount off of whatever was loaded.
    """
    good = ~in_ranges(wave, excluded) if len(excluded) else np.ones_like(wave, dtype=bool)
    return good if sky_dominated_min_A is None else good & (wave < sky_dominated_min_A)


def apply_wavelength_mask(ivar: np.ndarray, good_wave: np.ndarray) -> np.ndarray:
    """Zero ivar at all spaxels for every masked wavelength channel."""
    out = ivar.copy()
    out[~good_wave, :, :] = 0.0
    return out


def bin_cube_spatial(data: np.ndarray, ivar: np.ndarray, bin_factor: int,
                      min_valid_frac: float = 0.25):
    """Flux-conserving spatial rebinning by bin_factor x bin_factor blocks.

    Flux is summed (correct for an additive quantity spread over more
    pixels). ivar is combined as if the input spaxels were independent
    (variance-add then invert) -- the same convention PyAPS already uses in
    ExGalPrepare.spatial_bin_with_provenance (bin_noise = sqrt(sum(noise**2))),
    just for a rectangular-grid cube instead of that function's flattened
    spaxel-list representation (which this module can't reuse directly: the
    3D matched filter needs a proper raster grid for spatial convolution and
    connected-component labeling, not a possibly-gapped flat bin list).
    Known to be only approximately correct on a drizzled/oversampled cube
    (adjacent native spaxels are correlated), but this is the standard
    first-order treatment, and the pipeline's own purity self-check
    (post_veto_purity_scan) is re-run post-binning to verify empirically
    rather than assume it's exact. A bin with at least min_valid_frac of its
    sub-pixels valid is scaled to the full area of the bin (flux by
    n_full / n_valid, variance by its square); below that it has no weight.
    One undithered pointing covers about a third of the spaxels, so a high
    floor would leave such a cube with nothing to search.
    """
    nwave, ny, nx = data.shape
    ny2, nx2 = ny - (ny % bin_factor), nx - (nx % bin_factor)
    if ny2 != ny or nx2 != nx:
        data = data[:, :ny2, :nx2]
        ivar = ivar[:, :ny2, :nx2]
    mask = ivar > 0
    var = np.where(mask, np.divide(1.0, ivar, out=np.zeros_like(ivar), where=mask), 0.0)

    shape5 = (nwave, ny2 // bin_factor, bin_factor, nx2 // bin_factor, bin_factor)
    d5 = np.where(mask, data, 0.0).reshape(shape5)
    v5 = var.reshape(shape5)
    m5 = mask.reshape(shape5)

    flux_binned = d5.sum(axis=(2, 4))
    var_binned = v5.sum(axis=(2, 4))
    npix_binned = m5.sum(axis=(2, 4))

    good = npix_binned >= min_valid_frac * bin_factor * bin_factor
    ivar_binned = np.where(good & (var_binned > 0),
                            np.divide(1.0, var_binned, out=np.zeros_like(var_binned), where=var_binned > 0),
                            0.0)
    scale = bin_factor * bin_factor / np.maximum(npix_binned, 1)
    flux_binned = np.where(good, flux_binned * scale, 0.0)
    ivar_binned = ivar_binned / scale ** 2
    return flux_binned, ivar_binned


def bin_image_spatial(image: np.ndarray, bin_factor: int) -> np.ndarray:
    """Same block-sum rebinning as bin_cube_spatial, for the 2D white-light
    collapse image used by the sep continuum catalog."""
    if bin_factor <= 1:
        return image
    ny, nx = image.shape
    ny2, nx2 = ny - (ny % bin_factor), nx - (nx % bin_factor)
    img = np.nan_to_num(image[:ny2, :nx2])
    return img.reshape(ny2 // bin_factor, bin_factor, nx2 // bin_factor, bin_factor).sum(axis=(1, 3))


# ----------------------------------------------------------------------
# ivar noise recalibration (the dominant real-data fix, see module docstring)
# ----------------------------------------------------------------------

def calibrate_ivar_scale(residual: np.ndarray, ivar: np.ndarray,
                          low_pct: float = 16.0, high_pct: float = 84.0) -> float:
    """Global multiplicative noise-underestimation factor k, such that
    ivar/k**2 makes the pull distribution (residual/sigma_ivar) have unit
    width. Uses the robust (16th, 84th) percentile spread of the pull
    distribution rather than a sigma-clipped std -- see module docstring
    for why that distinction matters (it made a ~3x difference in the
    measured factor on real WEAVE data). (16, 84) percentiles bracket
    exactly +-1sigma for a true Gaussian, so the ratio needs no further
    scaling beyond the standard-normal quantile difference.
    """
    from scipy.stats import norm
    good = ivar > 0
    sigma_ivar = np.zeros_like(ivar)
    sigma_ivar[good] = 1.0 / np.sqrt(ivar[good])
    pull = residual[good] / sigma_ivar[good]
    p_lo, p_hi = np.percentile(pull, [low_pct, high_pct])
    z_lo, z_hi = norm.ppf(low_pct / 100.0), norm.ppf(high_pct / 100.0)
    return (p_hi - p_lo) / (z_hi - z_lo)


def calibrate_ivar_scale_per_wave(residual: np.ndarray, ivar: np.ndarray,
                                   low_pct: float = 16.0, high_pct: float = 84.0,
                                   smooth_window: int = 51, min_good: int = 50) -> np.ndarray:
    """Same idea as calibrate_ivar_scale, but k(wavelength) instead of one
    global number: real noise miscalibration in a spectrograph is typically
    wavelength-dependent (sky brightness, detector response, sensitivity-
    function errors all vary with lambda). On the validated test cube this
    gave essentially the same purity as the global factor (k ranged only
    1.0-3.5, median 3.2, close to flat) -- kept as the default anyway since
    it can only help on a cube where the miscalibration genuinely varies
    with wavelength, and costs little extra. Vectorized across all spaxels
    at once per wavelength channel via nanpercentile (bad pixels -> NaN)
    rather than a Python loop over thousands of channels; smoothed
    afterward since a single-channel percentile estimate is noisier than
    the whole-cube one. Never returns k < 1 (only correct underestimated
    noise, don't let ivar be shrunk below what it already claims).
    """
    from scipy.stats import norm
    nwave = residual.shape[0]
    good = ivar > 0
    sigma_ivar = np.full(ivar.shape, np.nan)
    sigma_ivar[good] = 1.0 / np.sqrt(ivar[good])
    pull = residual / sigma_ivar  # NaN where masked
    pull_flat = pull.reshape(nwave, -1)

    n_good = np.sum(~np.isnan(pull_flat), axis=1)
    with np.errstate(invalid="ignore"):
        p_lo, p_hi = np.nanpercentile(pull_flat, [low_pct, high_pct], axis=1)
    z_lo, z_hi = norm.ppf(low_pct / 100.0), norm.ppf(high_pct / 100.0)
    k = (p_hi - p_lo) / (z_hi - z_lo)
    k = np.where(n_good >= min_good, k, 1.0)
    k = np.clip(np.nan_to_num(k, nan=1.0), 1.0, None)

    if smooth_window > 1:
        k = ndimage.uniform_filter1d(k, size=smooth_window, mode="nearest")
    return k


def normalize_ivar(ivar: np.ndarray, window: int = 5, cap_factor: float = 3.0) -> np.ndarray:
    """Despike the ivar cube along the spectral axis: caps a pixel's ivar
    at cap_factor times the local (small-window) running-mean ivar around
    it in wavelength, so one miscalibrated/over-confident pixel can't
    dominate the matched-filter weighting for that voxel. On the validated
    test cube this was a measured no-op (0.000% of voxels capped, identical
    purity with/without) -- kept as a cheap defense-in-depth safeguard for
    cubes/fibers where it would matter, not a fix for anything specific.
    """
    local_mean = ndimage.uniform_filter1d(ivar, size=window, axis=0, mode="nearest")
    return np.minimum(ivar, cap_factor * local_mean)


# ----------------------------------------------------------------------
# Continuum removal
# ----------------------------------------------------------------------

def continuum_subtract(data: np.ndarray, window: int = 151) -> np.ndarray:
    """Running-mean high-pass filter along the spectral axis. Fast, but
    cannot remove a real absorption/emission line (a narrow feature, not
    continuum curvature) -- see continuum_subtract_pca, the recommended
    default. Kept for comparison/fallback only."""
    continuum = ndimage.uniform_filter1d(data, size=window, axis=0, mode="nearest")
    return data - continuum


def continuum_subtract_robust(data: np.ndarray, window: int = 151, niter: int = 2,
                               clip_sigma: float = 4.0) -> np.ndarray:
    """Sigma-clipped iterative running-mean high-pass filter: fit a running
    mean, mask pixels deviating from it by more than clip_sigma (a
    symmetric clip -- an earlier asymmetric lo/hi version was found to
    systematically bias the continuum estimate, see aps_ifu_seg3d dev
    history), refit over the unmasked pixels, repeat. Still cannot remove
    a real line SHAPE the way continuum_subtract_pca can (validated: gave
    essentially the same purity as the plain running mean on real WEAVE
    data) -- kept as a middle-ground option, not the default.
    """
    mask = np.ones_like(data, dtype=bool)
    cont = np.zeros_like(data)
    for _ in range(niter):
        num = ndimage.uniform_filter1d(np.where(mask, data, 0.0), size=window, axis=0, mode="nearest")
        den = ndimage.uniform_filter1d(mask.astype(np.float64), size=window, axis=0, mode="nearest")
        cont = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        resid = data - cont
        med = np.median(resid, axis=0, keepdims=True)
        mad = np.median(np.abs(resid - med), axis=0, keepdims=True)
        sigma = 1.4826 * mad + 1e-6
        mask = np.abs(resid - med) < clip_sigma * sigma
    return data - cont


def continuum_subtract_median(data: np.ndarray, ivar: np.ndarray, dwave_A: float, width_A: float = 300.0,
                              clip_sigma: float = 4.0) -> np.ndarray:
    """Data minus a running median of width_A along the spectrum, per spaxel, over the channels with weight.

    Second pass: the channels further than clip_sigma from the first median (lines, in emission or absorption)
    are left out of the median. Channels without weight come out as 0. No random start: the same input gives the
    same output.
    """
    size = max(3, int(round(width_A / dwave_A))) | 1
    out = np.zeros_like(data)
    _, ny, nx = data.shape
    for y in range(ny):
        for x in range(nx):
            idx = np.flatnonzero(ivar[:, y, x] > 0)
            if idx.size < 3:
                continue
            values = data[idx, y, x]
            continuum = ndimage.median_filter(values, size=min(size, idx.size), mode="reflect")
            resid = values - continuum
            keep = np.abs(resid) <= clip_sigma * 1.4826 * np.median(np.abs(resid))
            if 3 <= keep.sum() < idx.size:
                continuum = np.interp(idx, idx[keep], ndimage.median_filter(
                    values[keep], size=min(size, int(keep.sum())), mode="reflect"))
            out[idx, y, x] = values - continuum
    return out


def continuum_subtract_pca(data: np.ndarray, ivar: np.ndarray, good_wave: np.ndarray,
                            n_components: int = 15, niter: int = 2,
                            clip_sigma: float = 4.0) -> np.ndarray:
    """ORIGIN-style eigenspectrum continuum subtraction -- the validated
    default (see module docstring for why continuum_subtract/_robust are
    not enough). Build a low-rank eigenspectrum basis (SVD) from the
    field's own spaxels: a real absorption-line spectral shape recurs
    across many continuum-bearing spaxels (even ones too faint for the sep
    broadband catalog), so it's captured by the leading few principal
    components; a genuine narrow emission line is essentially unique to a
    handful of spaxels, so it is NOT captured by a small number of
    components and survives into the residual.

    Implementation: flatten to a (n_spaxel, n_wave_good) matrix (wavelength
    channels already excluded by wavelength_mask are dropped, not fit),
    subtract the mean spectrum, take the top n_components singular vectors
    (scipy.sparse.linalg.svds, so only the requested rank is computed
    rather than a full SVD), reconstruct the continuum from that low-rank
    basis, and iterate with sigma-clipping so line cores don't bias the
    basis they're about to be measured against.
    """
    from scipy.sparse.linalg import svds

    nwave, ny, nx = data.shape
    nspax = ny * nx
    M_full = data.reshape(nwave, nspax).T  # (nspax, nwave)
    wave_idx = np.where(good_wave)[0]
    M = M_full[:, wave_idx].copy()  # (nspax, nwave_good)

    clip_mask = ivar.reshape(nwave, nspax).T[:, wave_idx] > 0
    recon = np.zeros_like(M)
    for _ in range(niter):
        counts = clip_mask.sum(axis=0)
        mean_spec = np.divide(np.where(clip_mask, M, 0.0).sum(axis=0), counts,
                               out=np.zeros(M.shape[1]), where=counts > 0)
        centered = np.where(clip_mask, M - mean_spec[None, :], 0.0)

        k = max(1, min(n_components, min(centered.shape) - 1))
        U, S, Vt = svds(centered, k=k)
        recon = mean_spec[None, :] + (U * S) @ Vt

        resid = M - recon
        med = np.median(resid, axis=1, keepdims=True)
        mad = np.median(np.abs(resid - med), axis=1, keepdims=True)
        sigma = 1.4826 * mad + 1e-6
        clip_mask = (resid > med - clip_sigma * sigma) & (resid < med + clip_sigma * sigma)

    continuum_full = np.zeros_like(M_full)
    continuum_full[:, wave_idx] = recon
    return (M_full - continuum_full).T.reshape(nwave, ny, nx)


# ----------------------------------------------------------------------
# Separable 3D matched filter
# ----------------------------------------------------------------------

def _gauss_kernel_1d(sigma_pix: float, truncate: float = 4.0) -> np.ndarray:
    radius = max(1, int(truncate * sigma_pix + 0.5))
    x = np.arange(-radius, radius + 1)
    return np.exp(-0.5 * (x / sigma_pix) ** 2)


SEEING_RANGE_ARCSEC = (0.3, 4.0)       # header seeing outside this is not used
SEEING_FALLBACK_ARCSEC = 1.0
MOFFAT_BETA = 3.0
KERNEL_FLOOR = 0.01                    # the source template is cut where it falls below this share of its peak


def exposure_seeing(cube_files: list[str]) -> list[float]:
    """SEEINGE of every single exposure behind the cubes; SEEING_FALLBACK_ARCSEC where it is missing or implausible."""
    values = []
    for cube_file in cube_files:
        for path in resolve_single_exposure_files(cube_file) or []:
            value = float(fits.getheader(path, 0).get("SEEINGE", np.nan))
            ok = SEEING_RANGE_ARCSEC[0] <= value <= SEEING_RANGE_ARCSEC[1]
            values.append(value if ok else SEEING_FALLBACK_ARCSEC)
    return values or [SEEING_FALLBACK_ARCSEC]


def point_source_kernel(seeing: list[float], fibre_radius_arcsec: float, pixscale_arcsec: float,
                        bin_factor: int) -> np.ndarray:
    """What a point source looks like on the binned grid of the search (odd square, peak 1, centred on a bin): the
    seeing of each exposure (Moffat) over the face of a fibre, averaged over the exposures, sampled at the cube's
    spaxels and averaged over each bin."""
    cell = fibre_radius_arcsec / 26
    g = np.arange(-26, 27) * cell
    gx, gy = np.meshgrid(g, g)
    face = np.hypot(gx, gy) <= fibre_radius_arcsec * 1.0000001
    radii = np.arange(0.0, 4 * max(seeing) + 3 * fibre_radius_arcsec + 0.05, 0.1)
    profile = np.zeros_like(radii)
    for fwhm in seeing:
        alpha = fwhm / (2 * np.sqrt(2 ** (1 / MOFFAT_BETA) - 1))
        one = np.array([((1 + ((gx[face] - r) ** 2 + gy[face] ** 2) / alpha ** 2) ** -MOFFAT_BETA).sum() for r in radii])
        profile += one / one[0]
    profile /= len(seeing)
    bins = max(bin_factor, 1)
    half = int(np.ceil(radii[-1] / (bins * pixscale_arcsec)))
    sub = (np.arange(bins) - (bins - 1) / 2) * pixscale_arcsec
    centres = np.arange(-half, half + 1) * bins * pixscale_arcsec
    axis = (centres[:, None] + sub[None, :]).ravel()
    values = np.interp(np.hypot(*np.meshgrid(axis, axis)), radii, profile, right=0.0)
    kernel = values.reshape(len(centres), bins, len(centres), bins).mean(axis=(1, 3))
    kernel[kernel < KERNEL_FLOOR * kernel.max()] = 0.0
    used = np.flatnonzero(kernel[half])
    cut = half - used[0] if used.size else 0
    return kernel[half - cut:half + cut + 1, half - cut:half + cut + 1] / kernel.max()


def matched_filter_snr(residual: np.ndarray, ivar: np.ndarray, spatial_sigma_pix: float,
                        spectral_sigma_pix: float, min_coverage_frac: float = 0.5,
                        spatial_kernel: np.ndarray | None = None) -> np.ndarray:
    """Exact matched-filter SNR cube for a separable Gaussian(spatial) x
    Gaussian(spectral) template, ivar-weighted:

        a_hat = sum(w*d*k) / sum(w*k^2)   (amplitude estimate)
        SNR   = sum(w*d*k) / sqrt(sum(w*k^2))

    Both sums are separable 3D convolutions, implemented as three
    sequential 1D convolutions per term instead of one heavy 3D one.

    A position is searched when at least min_coverage_frac of the template (weighted as in the sum above) has
    data; elsewhere the value is 0. This covers the edge of the field, fibre gaps and masked wavelengths.
    ``spatial_kernel`` (2D, symmetric): the spatial template in place of the Gaussian of spatial_sigma_pix.
    """
    k_spec = _gauss_kernel_1d(spectral_sigma_pix)
    k_spat = _gauss_kernel_1d(spatial_sigma_pix)
    k_spec2, k_spat2 = k_spec ** 2, k_spat ** 2

    wd, w = ivar * residual, ivar

    def conv1(arr, k, axis):
        return ndimage.convolve1d(arr, k, axis=axis, mode="constant", cval=0.0)

    if spatial_kernel is None:
        def spatial(arr, power):
            k = k_spat if power == 1 else k_spat2
            return conv1(conv1(arr, k, 1), k, 2)
        area = k_spat2.sum() ** 2
    else:
        def spatial(arr, power):
            return ndimage.convolve(arr, (spatial_kernel ** power)[None].astype(arr.dtype), mode="constant", cval=0.0)
        area = (spatial_kernel ** 2).sum()

    N = spatial(conv1(wd, k_spec, 0), 1)
    D = spatial(conv1(w, k_spec2, 0), 2)
    D = np.clip(D, 0, None)

    valid = (ivar > 0).astype(N.dtype)
    coverage = spatial(conv1(valid, k_spec2, 0), 2)
    coverage /= k_spec2.sum() * area
    well_covered = (D > 0) & (coverage >= min_coverage_frac - 1e-6)

    snr = np.zeros_like(N)
    snr[well_covered] = N[well_covered] / np.sqrt(D[well_covered])
    return snr


MIN_FREE_SPAXELS = 50


def measured_noise(snr_cube: np.ndarray, free: np.ndarray) -> np.ndarray:
    """The scatter of the filtered values in each wavelength layer, on the spaxels without sources (free, 2D):
    1.4826 * median(|value|). The filtered cube divided by it has the noise the data show, whatever the variance
    of the cube says (spaxels share fibres, so their errors do not add in quadrature). Layers with fewer than
    MIN_FREE_SPAXELS searched spaxels take the value interpolated from the others.
    """
    nwave = snr_cube.shape[0]
    scatter = np.full(nwave, np.nan)
    for i in range(nwave):
        values = snr_cube[i][free]
        values = values[values != 0]
        if values.size >= MIN_FREE_SPAXELS:
            scatter[i] = 1.4826 * np.median(np.abs(values))
    known = np.isfinite(scatter) & (scatter > 0)
    if not known.any():
        values = snr_cube[:, free]
        values = values[values != 0]
        return np.full(nwave, 1.4826 * np.median(np.abs(values)) if values.size else 1.0)
    return np.interp(np.arange(nwave), np.flatnonzero(known), scatter[known])


# ----------------------------------------------------------------------
# 3D connected-component candidate extraction
# ----------------------------------------------------------------------

@dataclass
class Candidate:
    iwave: int
    iy: int
    ix: int
    wave: float
    snr: float
    npix: int
    template_fwhm_pix: float = 0.0
    arm: int = 0
    exposure_snr: float = float("nan")     # line S/N without the strongest exposure; nan: not checked
    verify: dict | None = field(default=None, compare=False, repr=False)   # aps_ifu_seg3d_verify result


def extract_candidates(snr_cube: np.ndarray, wave: np.ndarray, threshold: float,
                        template_fwhm_pix: float = 0.0) -> list[Candidate]:
    mask = snr_cube > threshold
    structure = np.ones((3, 3, 3), dtype=bool)  # full 26-connectivity
    labels, nlab = ndimage.label(mask, structure=structure)
    if nlab == 0:
        return []
    peak_pos = ndimage.maximum_position(snr_cube, labels=labels, index=np.arange(1, nlab + 1))
    sizes = ndimage.sum(mask, labels=labels, index=np.arange(1, nlab + 1))
    cands = []
    for (iw, iy, ix), npix in zip(peak_pos, sizes):
        cands.append(Candidate(iwave=int(iw), iy=int(iy), ix=int(ix), wave=float(wave[int(iw)]),
                                snr=float(snr_cube[iw, iy, ix]), npix=int(npix),
                                template_fwhm_pix=template_fwhm_pix))
    return cands


def dedupe_candidates(cands: list[Candidate], dxy: int = 3, dw: int = 4) -> list[Candidate]:
    """Merge candidates from different bank widths / neighbouring voxels
    that plausibly refer to the same physical blob; keep the highest-SNR
    one."""
    cands = sorted(cands, key=lambda c: -c.snr)
    kept: list[Candidate] = []
    for c in cands:
        if any(abs(c.ix - k.ix) <= dxy and abs(c.iy - k.iy) <= dxy
               and abs(c.iwave - k.iwave) <= max(dw, 0.5 * max(c.template_fwhm_pix, k.template_fwhm_pix))
               for k in kept):
            continue
        kept.append(c)
    return kept


# line widths of the search: the instrumental width combined with these velocity widths (FWHM, km/s)
LINE_VELOCITIES_KMS = (0.0, 50.0, 200.0, 500.0)
RESOLVEDNESS_MAX_FWHM_PIX = 8.0      # a broader template cannot be triggered by a single channel


def line_template_widths(cube_file: str, wave: np.ndarray, fwhm_A: np.ndarray | None = None) -> tuple[float, ...]:
    """FWHM in channels of the line templates of one arm: instrumental and broadened. The instrumental width is the
    median of the calibration LSF over these wavelengths (fwhm_A); without it, the nominal R 2500 or 20000."""
    try:
        mode = str(fits.getheader(cube_file, 0).get("MODE", "")).upper()
    except OSError:
        mode = ""
    centre, step = float(np.median(wave)), abs(float(wave[1] - wave[0]))
    known = np.asarray(fwhm_A, float) if fwhm_A is not None else np.array([])
    known = known[np.isfinite(known) & (known > 0)]
    instrumental = float(np.median(known)) if known.size else centre / (20000.0 if "HIGH" in mode else 2500.0)
    widths: list[float] = []
    for v in LINE_VELOCITIES_KMS:
        width = max(2.0, float(np.hypot(instrumental, centre * v / 299792.458)) / step)
        if not widths or width > 1.25 * widths[-1]:              # low resolution cannot tell 50 km/s from 0
            widths.append(width)
    return tuple(widths)


def bank_candidates_from_cubes(snr_cubes, fwhms_pix, wave, threshold) -> list[Candidate]:
    """Extract + dedupe candidates from pre-computed per-width SNR cubes."""
    all_cands: list[Candidate] = []
    for snr_cube, fwhm in zip(snr_cubes, fwhms_pix):
        all_cands.extend(extract_candidates(snr_cube, wave, threshold, template_fwhm_pix=fwhm))
    return dedupe_candidates(all_cands)


def run_width_bank(residual, ivar, wave, spatial_sigma_pix, spectral_sigmas_pix, threshold) -> list[Candidate]:
    """LSDCat-style bank of spectral widths; keep the best (max SNR)
    detection per spatial/spectral neighbourhood across the bank."""
    snr_cubes = [matched_filter_snr(residual, ivar, spatial_sigma_pix, s) for s in spectral_sigmas_pix]
    fwhms = [s * FWHM_SIGMA for s in spectral_sigmas_pix]
    return bank_candidates_from_cubes(snr_cubes, fwhms, wave, threshold)


# ----------------------------------------------------------------------
# Vetoes: reject artifacts before they reach the final catalog
# ----------------------------------------------------------------------

def resolvedness_filter(cands: list[Candidate], residual: np.ndarray,
                         min_frac: float = 0.3) -> list[Candidate]:
    """Line-width veto: a real line, convolved with the template width that
    triggered it, cannot be narrower than that template -- the raw
    (unfiltered) residual at the +-1 spectral pixel neighbours of the peak
    must retain at least min_frac of the amplitude a Gaussian of the
    claimed template sigma would predict. A candidate that is essentially a
    single-pixel spike fails this regardless of bank width, and is
    rejected as unresolved (single miscalibrated pixel / unflagged cosmic
    ray)."""
    nwave = residual.shape[0]
    kept = []
    for c in cands:
        if c.template_fwhm_pix > RESOLVEDNESS_MAX_FWHM_PIX:
            kept.append(c)
            continue
        sigma = c.template_fwhm_pix / FWHM_SIGMA if c.template_fwhm_pix > 0 else 1.0
        expected_ratio = np.exp(-0.5 * (1.0 / sigma) ** 2)
        peak = residual[c.iwave, c.iy, c.ix]
        if peak == 0:
            continue
        neighbours = []
        if c.iwave - 1 >= 0:
            neighbours.append(residual[c.iwave - 1, c.iy, c.ix])
        if c.iwave + 1 < nwave:
            neighbours.append(residual[c.iwave + 1, c.iy, c.ix])
        if not neighbours:
            continue
        if np.mean(neighbours) / peak >= min_frac * expected_ratio:
            kept.append(c)
    return kept


def spatial_extent_veto(cands: list[Candidate], max_npix: int = 5000,
                         min_npix: int = 3) -> list[Candidate]:
    """Compactness veto, both directions:

    max_npix -- a real point-like emission-line source's thresholded
    matched-filter blob occupies a volume set by the template (spatial PSF
    footprint x spectral line width) -- at most a few thousand voxels for
    the widths used here. npix is heavily right-skewed on real data
    (validated: median 28, p99=2035, p99.9=11363, max=826193) -- the small
    population of enormous blobs is extended sky-residual/bad-CCD-region
    artifacts. Because those are spatially contiguous, 3D connected-
    component labeling already merges each into a *single* blob, which is
    exactly why coincidence_veto (counting independent candidates per
    wavelength bin) cannot see them -- this half of the veto is the direct
    complement to that one.

    min_npix -- the opposite failure mode: a blob of just 1-2 voxels above
    threshold is, by construction, narrower than the matched-filter
    template's own kernel support (which spans several voxels in both the
    spatial and spectral directions) -- a genuine, resolved detection of
    that template cannot produce a footprint that small. A 1-voxel blob
    surviving to this point is far more likely a single anomalously-
    weighted pixel than a real spatially/spectrally resolved feature.
    Default min_npix=3 is a low, conservative floor (well below the
    median-28 typical size) that only excludes the most degenerate single-
    or two-voxel cases, not real compact sources.
    """
    return [c for c in cands if min_npix <= c.npix <= max_npix]


def coincidence_veto(cands: list[Candidate], wave: np.ndarray, wave_tol_pix: int = 2,
                      mad_k: float = 6.0, min_count: int = 8):
    """Data-driven bad-wavelength mask: a real, independent source
    population scattered across the field should not pile up at one
    wavelength. Bin candidates by wavelength (coarse bins of
    +-wave_tol_pix), flag any bin whose count is a robust outlier
    (median + mad_k*MAD, floor min_count) as instrumental (sky-subtraction
    residual, bad CCD column/region, ghost, ...) -- the same logic
    LSDCat/CubEx apply via a static skyline mask, but built empirically
    from the candidate list itself. min_count None: no veto."""
    if not cands or min_count is None:
        return cands, np.array([], dtype=bool)
    iwaves = np.array([c.iwave for c in cands])
    nwave = len(wave)
    binw = 2 * wave_tol_pix + 1
    bins = iwaves // binw
    nbins = nwave // binw + 1
    counts = np.bincount(bins, minlength=nbins)
    nonzero = counts[counts > 0]
    med = np.median(nonzero)
    mad = np.median(np.abs(nonzero - med)) or 1.0
    thresh = max(min_count, med + mad_k * 1.4826 * mad)
    bad_bins = np.where(counts > thresh)[0]
    bad_bin_set = set(bad_bins.tolist())
    kept = [c for c in cands if (c.iwave // binw) not in bad_bin_set]
    bad_waves = wave[np.clip(bad_bins * binw, 0, nwave - 1)]
    return kept, bad_waves


#: radius in native spaxels of the closing that bridges the gaps between fibres of one pointing


# ----------------------------------------------------------------------
# Every exposure has to show the line
# ----------------------------------------------------------------------
# A cube stacks a few single exposures. A cosmic ray left in one of them becomes a narrow, positive, compact
# feature of the cube, which looks like an emission line and which the sign-flipped search cannot count (it is
# never negative). A real line is in every exposure that covers the position, so its S/N from all exposures
# but the strongest stays high.

MIN_EXPOSURE_SNR = 3.0


def read_exposures(cube_file: str) -> list[dict]:
    """The single exposures behind a cube as PyAPS reads them (aps_ifu_seg3d_verify.load_single): wavelengths (air),
    fibre positions (the column pair the cube was built with), data and inverse variance."""
    pair = aps_ifu_positions.placement_column([cube_file])
    return [aps_ifu_seg3d_verify.load_single(path, pair, noss=False)
            for path in resolve_single_exposure_files(cube_file) or []]


# the single exposures are asked about a few positions and line widths around the candidate: the cube position is
# known to a detection bin and the search has only a few widths
TRIAL_OFFSETS_ARCSEC = (-1.0, 0.0, 1.0)
TRIAL_HALF_WIDTHS = (1.5, 4.0, 8.0, 16.0)          # cube channels on each side of the line centre


def _exposure_terms(exposure, ra, dec, wave, half_widths_A, radius, sigma, offsets, continuum_A=20.0):
    """signal and norm (each npositions x nwidths) of a matched filter on the fibres of one exposure, or None
    without data. signal / sqrt(norm) is the S/N; the terms of several exposures add."""
    reach = radius + max(offsets) * np.sqrt(2)
    dist = np.hypot((exposure["ra"] - ra) * np.cos(np.radians(dec)), exposure["dec"] - dec) * 3600.0
    rows = np.flatnonzero(dist < reach)
    chan = np.flatnonzero(np.abs(exposure["wave"] - wave) <= continuum_A)
    if not rows.size or not chan.size:
        return None
    offset_A = np.abs(exposure["wave"][chan] - wave)
    spec = exposure["data"][np.ix_(rows, chan)].astype(float)
    ivar = exposure["ivar"][np.ix_(rows, chan)].astype(float)
    around = np.ma.array(spec, mask=(ivar <= 0) | (offset_A <= max(half_widths_A))[None, :])
    spec = spec - np.ma.median(around, axis=1).filled(0.0)[:, None]
    inside = np.array([offset_A <= half for half in half_widths_A])                 # nwidth x nchan
    used = ivar > 0
    flux = np.where(used, spec, 0.0) @ inside.T.astype(float)                       # nrow x nwidth
    var = np.where(used, 1.0 / np.where(used, ivar, 1.0), 0.0) @ inside.T.astype(float)
    inverse = np.where(var > 0, 1.0 / np.where(var > 0, var, 1.0), 0.0)
    east = (exposure["ra"][rows] - ra) * np.cos(np.radians(dec)) * 3600.0
    north = (exposure["dec"][rows] - dec) * 3600.0
    weights = []
    for dy in offsets:
        for dx in offsets:
            away = np.hypot(east - dx, north - dy)
            weights.append(np.where(away < radius, np.exp(-0.5 * (away / sigma) ** 2), 0.0))
    weights = np.array(weights)                                                     # npos x nrow
    norm = weights ** 2 @ inverse
    if not norm.any():
        return None
    return weights @ (flux * inverse), norm


def snr_without_strongest(terms) -> float:
    """From the (signal, norm) terms of the exposures: take the position and width where all exposures together
    give the highest S/N, and return the S/N there without the exposure that contributes most. nan below two."""
    if len(terms) < 2:
        return float("nan")
    signal = np.array([t[0] for t in terms], float)
    norm = np.array([t[1] for t in terms], float)
    total_norm = norm.sum(axis=0)
    # only places two exposures cover can be chosen: a cosmic ray in the one fibre of one exposure must not
    # move the trial to where it cannot be checked
    shared = (norm > 0).sum(axis=0) >= 2
    if not shared.any():
        return float("nan")
    together = np.where(shared, signal.sum(axis=0) / np.sqrt(np.where(shared, total_norm, 1.0)), -np.inf)
    best = np.unravel_index(np.argmax(together), together.shape)
    signal, norm = signal[(slice(None),) + best], norm[(slice(None),) + best]
    seen = norm > 0
    signal, norm = signal[seen], norm[seen]
    strongest = int(np.argmax(signal / np.sqrt(norm)))
    return float((signal.sum() - signal[strongest]) / np.sqrt(norm.sum() - norm[strongest]))


def check_exposures(cands: list[Candidate], wcs: WCS, cube_files: list[str], dwave_A: list[float], *,
                    vacuum: bool, pixscale_arcsec: float, sign: float = 1.0, loaded: dict | None = None) -> int:
    """Set exposure_snr of every candidate from the single exposures behind the cube of its arm.
    cube_files and dwave_A are per arm. Returns the number that could not be checked (fewer than two exposures
    at the position, or the single exposures cannot be read).
    sign=-1 asks the same of sign-flipped candidates (the strongest exposure is then the most negative one).
    ``loaded`` keeps the exposures of each cube between calls."""
    unchecked = 0
    loaded = {} if loaded is None else loaded
    for arm, cube_file in enumerate(cube_files):
        mine = [c for c in cands if c.arm == arm]
        if not mine:
            continue
        if cube_file not in loaded:
            loaded[cube_file] = read_exposures(cube_file)
            if len(loaded[cube_file]) < 2:
                print(f"  WARNING: {cube_file}: {len(loaded[cube_file])} single exposure(s) readable; its candidates "
                      "are not checked exposure by exposure and are not promoted")
        exposures = loaded[cube_file]
        if len(exposures) < 2:
            unchecked += len(mine)
            continue
        half = 0.5 if aps_cube_corrections.ifu_mode(fits.getheader(cube_file, 0)) == "MIFU" else 1.0
        radius, sigma = max(2.5 * half, 1.25 * pixscale_arcsec), max(1.1 * half, 0.55 * pixscale_arcsec)
        sky = wcs.pixel_to_world(np.array([c.ix for c in mine], float), np.array([c.iy for c in mine], float))
        for c, ra, dec in zip(mine, np.atleast_1d(sky.ra.deg), np.atleast_1d(sky.dec.deg)):
            wave = c.wave
            if vacuum:                                        # the single exposures are in air wavelengths
                wave = wave - float(a2v(np.array([wave]))[0] - wave)
            # a line wider than the fixed windows needs the window of the template that found it
            half_A = [n * dwave_A[arm] for n in (*TRIAL_HALF_WIDTHS, max(0.5 * c.template_fwhm_pix, 1.5))]
            terms = [_exposure_terms(e, ra, dec, wave, half_A, radius, sigma, TRIAL_OFFSETS_ARCSEC)
                     for e in exposures]
            c.exposure_snr = snr_without_strongest([(sign * t[0], t[1]) for t in terms if t is not None])
            unchecked += not np.isfinite(c.exposure_snr)
    return unchecked


def check_copies(cands: list[Candidate], *args, **kwargs) -> None:
    """check_exposures once per (arm, place, wavelength, template), the result copied to every candidate there:
    the scan lists of the purity thresholds hold the same detections many times."""
    places: dict[tuple, list[Candidate]] = {}
    for c in cands:
        places.setdefault((c.arm, c.iy, c.ix, c.iwave, c.template_fwhm_pix), []).append(c)
    check_exposures([same[0] for same in places.values()], *args, **kwargs)
    for same in places.values():
        for c in same[1:]:
            c.exposure_snr = same[0].exposure_snr


def loudest_passing(cands: list[Candidate], min_exposure_snr: float, floor: float, *args, **kwargs) -> float:
    """S/N of the loudest sign-flipped detection that passes the exposure test; ``floor`` (the detection
    threshold) if none does."""
    ordered = sorted(cands, key=lambda c: -c.snr)
    for start in range(0, len(ordered), 50):
        batch = ordered[start:start + 50]
        check_exposures(batch, *args, sign=-1.0, **kwargs)
        for c in batch:
            if c.exposure_snr >= min_exposure_snr:
                return float(c.snr)
    return float(floor)


# ----------------------------------------------------------------------
# Empirical purity via negative-side (sign-flipped) detections
# ----------------------------------------------------------------------

#: trial thresholds of the purity scans (the run's detection threshold is added). The grid has to reach well
#: above the floors of the merge (15 in the shipped configs), or the scan cannot show that a higher one is needed.
SCAN_THRESHOLDS = (7.0, 8.0, 9.0, 10.0, 12.0, 15.0, 18.0, 21.0, 25.0, 30.0, 40.0, 50.0)


def catalog_at_threshold(snr_cubes, fwhms_pix, residual, wave, threshold,
                          resolvedness_min_frac, max_npix, coincidence_min_count,
                          min_npix=3) -> list[Candidate]:
    """The full veto chain (bank -> dedupe -> resolvedness -> compactness ->
    coincidence), re-thresholding pre-computed SNR cubes
    instead of recomputing the matched filter -- lets many thresholds be
    scanned for the price of one matched-filter pass per bank width."""
    cands = bank_candidates_from_cubes(snr_cubes, fwhms_pix, wave, threshold)
    cands = resolvedness_filter(cands, residual, min_frac=resolvedness_min_frac)
    cands = spatial_extent_veto(cands, max_npix=max_npix, min_npix=min_npix)
    cands, _ = coincidence_veto(cands, wave, min_count=coincidence_min_count)
    return cands


def lsf_or_spike(cand: Candidate, residual: np.ndarray, ivar: np.ndarray, lsf_A: float, dwave_A: float,
                 sigma_pix: float, sign: float = 1.0) -> tuple[float, float]:
    """Matched-filter S/N at a candidate of the line spread function (a Gaussian of FWHM ``lsf_A``) and of one channel
    alone, with the same spatial weights, on the continuum-removed cube; the best of each within two channels of the
    candidate. A line of the sky or of a source cannot be narrower than the line spread function."""
    half = int(np.ceil(3 * max(sigma_pix, 0.5)))
    nw, ny, nx = residual.shape
    sig = max(lsf_A / FWHM_SIGMA / dwave_A, 1e-3)
    reach = int(np.ceil(4 * sig))
    z0, z1 = max(cand.iwave - 2 - reach, 0), min(cand.iwave + 3 + reach, nw)
    ys, xs = slice(max(cand.iy - half, 0), min(cand.iy + half + 1, ny)), slice(max(cand.ix - half, 0),
                                                                              min(cand.ix + half + 1, nx))
    dy, dx = np.arange(ys.start, ys.stop) - cand.iy, np.arange(xs.start, xs.stop) - cand.ix
    weight = np.exp(-0.5 * (dy[:, None] ** 2 + dx[None, :] ** 2) / max(sigma_pix, 0.5) ** 2)
    iv = ivar[z0:z1, ys, xs].astype(float)
    num = (sign * residual[z0:z1, ys, xs] * iv * weight).sum(axis=(1, 2))
    den = (iv * weight ** 2).sum(axis=(1, 2))
    channels = np.arange(z0, z1)
    best_lsf = best_spike = -np.inf
    for centre in range(max(cand.iwave - 2, 0), min(cand.iwave + 3, nw)):
        line = np.exp(-0.5 * ((channels - centre) / sig) ** 2)
        norm = float((line ** 2 * den).sum())
        if norm > 0:
            best_lsf = max(best_lsf, float((line * num).sum() / np.sqrt(norm)))
        if den[centre - z0] > 0:
            best_spike = max(best_spike, float(num[centre - z0] / np.sqrt(den[centre - z0])))
    return best_lsf, best_spike


def spike_veto(cands: list[Candidate], residual, ivar, lsf_at, dwave_A: float, sigma_pix: float, sign: float = 1.0):
    """The candidates whose line spread function fits at least as well as one channel alone. lsf_at(candidate) is the
    FWHM in A there, or None: then the candidate is kept."""
    kept = []
    for c in cands:
        lsf = lsf_at(c)
        if lsf is None:
            kept.append(c)
            continue
        line, spike = lsf_or_spike(c, residual, ivar, lsf, dwave_A, sigma_pix, sign)
        if not spike > line:
            kept.append(c)
    return kept


def lsf_of(cube: "Cube", bin_factor: int):
    """function (candidate) -> calibration FWHM in A at its wavelength, of the spaxel at the centre of its bin (its own
    curve), else the general one; None when the cube has no calibration"""
    def at(c):
        if cube.source is not None:
            ny, nx = cube.source.curves.shape
            iy, ix = (min(n * bin_factor + bin_factor // 2, size - 1) for n, size in ((c.iy, ny), (c.ix, nx)))
            value = cube.source.fwhm_at(iy, ix, cube.wave[c.iwave])
        else:
            value = None if cube.fwhm is None else cube.fwhm[c.iwave]
        value = np.nan if value is None else float(value)
        return value if np.isfinite(value) and value > 0 else None
    return at


def veto_scan_lists(snr_pos, snr_neg, fwhms, residual, wave, thresholds, arm: int = 0, **vetoes):
    """{threshold: (candidates, sign-flipped candidates)} of one arm after the full veto chain, from pre-computed
    SNR cubes (the matched filter runs once per bank width however many thresholds are scanned)."""
    flipped = -residual
    lists = {}
    for t in thresholds:
        pos = catalog_at_threshold(snr_pos, fwhms, residual, wave, t, **vetoes)
        neg = catalog_at_threshold(snr_neg, fwhms, flipped, wave, t, **vetoes)
        for c in pos + neg:
            c.arm = arm
        lists[t] = (pos, neg)
    return lists


def post_veto_purity_scan(arm_lists, thresholds, dwave: float = 5.0):
    """Purity of the FINAL (post-veto) catalog vs SNR threshold -- the object actually shipped as the catalog,
    both signs, all arms together (veto_scan_lists of each). Returns a list of
    (threshold, n_pos, n_neg, purity) tuples."""
    results = []
    for t in thresholds:
        n_pos = len(merge_arm_candidates([c for lists in arm_lists for c in lists[t][0]], dwave=dwave))
        n_neg = len(merge_arm_candidates([c for lists in arm_lists for c in lists[t][1]], dwave=dwave))
        results.append((float(t), n_pos, n_neg, 1 - n_neg / max(n_pos, 1)))
    return results


# ----------------------------------------------------------------------
# Data-driven seg2d (2D SExtractor) parameter estimation.
#
# Standalone -- operates purely on a white-light image, independent of the
# rest of this module's 3D machinery. Replaces guessed ext_thresh/minarea
# values with two measurements from the data itself:
#   minarea    <- the image's own PSF size (measured from its own compact,
#                 round, well-detected sources), not an arbitrary pixel count.
#   ext_thresh <- the same empirical purity calibration (sign-flipped image,
#                 count spurious detections) this module already uses for
#                 the 3D matched-filter search, applied here to sep instead.
# Motivated by a very concrete real-data failure: on the WEAVE LIFU cube
# this module was validated against, the pre-existing "recommended"
# default minarea=300 found only 3 objects on a field where minarea=20
# found 51 and minarea=10 found 57 on the identical image -- 300 pixels is
# ~75 sq.arcsec at 0.5"/pix, far larger than any compact source's real
# footprint, and was simply too large a guess, not a principled choice.
# ----------------------------------------------------------------------

# ---- robust sky for the white-light image (2026-11-06, OB 26133) ------------------------------
# `sep.Background` estimates the sky of each mesh tile with a mode estimator (2.5*median - 1.5*mean
# after clipping). A white-light image with a few extremely bright sources (OB 26133: two sources of
# 4500 and 2500 sigma in a 179x174 px image, mesh 64 px) has a heavy positive tail, so sep returned
# back=3111, rms=7428 for pixels whose clipped median is 8527 and std 9530: the detection threshold
# `ext_thresh * globalrms` lay only 0.37 sigma above the true sky, every fibre footprint above it
# became a "source", and the sign-flip purity test (which assumes noise symmetric about the
# subtracted background) reported 0.93 and chose the lowest threshold: 226 noise patches, 8.4 h.
# The fix: take the outliers out FIRST (iterative 3-sigma clipping, dilated by one pixel), give the
# remaining pixels to sep.Background (so the spatially varying sky is kept) and use the clipped
# standard deviation as the noise. The same helper serves the PSF estimate, the purity calibration,
# the final extraction (aps_ifu_prepare.object_extract) and sep_catalog, so calibration and
# extraction always see the same sky.

#: grid of trial thresholds of the purity calibration (the upper end was 4.0; 5-8 are needed when a
#: field has very few real sources, otherwise the calibration "falls off the grid")
SEG2D_THRESH_GRID = (1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
#: a threshold is only accepted when it leaves at least this many more positive than negative detections
SEG2D_MIN_EXCESS = 3
#: a detection must span at least this fraction of one fibre footprint (a white-light image made of
#: single-fibre footprints: noise peaks are 3-9 px, a real fibre-sized source is ~22 px)
SEG2D_FIBRE_MIN_FRAC = 0.5


def prepare_white(image: np.ndarray):
    """(data, mask) of a white-light image as every seg2d step reads it: zeros are blanks, `mask` is
    True on blanks and NaN, `data` is float64 with the blanks set to 0."""
    data = np.array(image, dtype=float, copy=True)
    data[data == 0] = np.nan
    mask = np.isnan(data)
    return np.ascontiguousarray(np.nan_to_num(data), dtype="<f8"), mask


def robust_background(data: np.ndarray, mask: np.ndarray, bw: int = 64, bh: int = 64,
                      sigma: float = 3.0, maxiters: int = 10):
    """Sky of a white-light image that a few very bright sources cannot bias.

    Returns (bkg, rms, info): `bkg` is a sep.Background object (so `data - bkg` still works; its
    spatial mesh is built from the pixels that survive the outlier rejection), `rms` the clipped
    standard deviation of those pixels (use it as `err=` of sep.extract), `info` a dict with
    level / rms (the clipped sky), sep_back / sep_rms (what plain sep.Background would have given
    on the same image, for the log) and the fraction of rejected pixels.
    Falls back to a constant sky (level, rms) when sep.Background cannot be built."""
    from astropy.stats import sigma_clip
    finite = ~mask
    vals = data[finite]
    info = {"n_pixels": int(vals.size)}
    plain = None
    try:
        plain = sep.Background(data, mask=mask, bw=bw, bh=bh)
        info["sep_back"] = float(plain.globalback)
        info["sep_rms"] = float(plain.globalrms)
    except Exception:
        info["sep_back"] = info["sep_rms"] = None
    if vals.size < 16:
        info.update(level=0.0, rms=1.0, rejected_fraction=0.0, constant=True)
        return plain, 1.0, info
    clipped = sigma_clip(vals, sigma=sigma, maxiters=maxiters, masked=True)
    keep = ~np.asarray(clipped.mask)
    level = float(np.median(vals[keep]))
    rms = float(np.std(vals[keep]))
    if not np.isfinite(rms) or rms <= 0:
        rms = float(info["sep_rms"] or 1.0)
    outlier = np.zeros(data.shape, dtype=bool)
    outlier[finite] = ~keep
    outlier = ndimage.binary_dilation(outlier, iterations=1)
    info.update(level=level, rms=rms, rejected_fraction=float(outlier[finite].mean()), constant=True,
                finite_fraction=float(finite.mean()))
    # A WEAVE white-light image is a mosaic of fibre footprints with gaps (finite fraction 0.4-0.75).
    # sep.Background cannot build a mesh from such sparse tiles: even the plain call returns ONE constant for
    # the whole image (OB 26133: min = max = 3111 over all pixels), and on the masked data it returned 0 or
    # values that change wildly with the mesh size. So for those images the sky IS the clipped level
    # (what the shipped code effectively used, but unbiased). Only a well populated image (>= 90% finite,
    # e.g. a PS1 white-light image) gets a spatially varying mesh, built from the pixels that survive the
    # outlier rejection, and it is used only if it agrees with the clipped level.
    bkg = None
    if finite.mean() >= 0.9:
        try:
            cand = sep.Background(data, mask=(mask | outlier), bw=bw, bh=bh)
            mesh = cand.back()[finite]
            if np.isfinite(cand.globalback) and abs(cand.globalback - level) <= 3.0 * rms \
                    and np.isfinite(mesh).all() and abs(float(np.median(mesh)) - level) <= 3.0 * rms:
                bkg = cand
                info["constant"] = False
        except Exception:
            bkg = None
    if bkg is None:
        bkg = _ConstantSky(level, data.shape)
    info["back"] = float(level if info["constant"] else bkg.globalback)
    return bkg, rms, info


class _ConstantSky(object):
    """Stand-in for sep.Background with a constant sky: supports `data - bkg`, back(), rms(), globalback."""
    def __init__(self, level, shape):
        self.globalback = float(level)
        self.globalrms = 0.0
        self._shape = shape

    def back(self):
        return np.full(self._shape, self.globalback)

    def rms(self):
        return np.full(self._shape, self.globalrms)

    def __array__(self, dtype=None, copy=None):
        arr = self.back()
        return arr.astype(dtype) if dtype is not None else arr

    def __rsub__(self, other):
        return np.asarray(other) - self.back()


def fibre_footprint_px(mask: np.ndarray):
    """Area (px) of one fibre footprint of a white-light image made of single-fibre footprints with gaps
    between them (WEAVE LIFU collapse: ~544 blobs of ~22 px at 0.5"/px), or None when the image is not
    such a mosaic (footprints merged into a few large blobs, or a smooth image from another source)."""
    lab, n = ndimage.label(~mask)
    if n < 100:
        return None
    areas = np.bincount(lab.ravel())[1:]
    med = float(np.median(areas))
    if med > 200:
        return None
    return med


def estimate_psf_fwhm_pix(image: np.ndarray, ext_thresh: float = 1.5, minarea: int = 5,
                           bw: int = 64, bh: int = 64, roundness_min: float = 0.6,
                           n_use: int = 20):
    """Measure the image's own PSF FWHM (pixels) from its most compact,
    round, well-detected sources -- instead of trusting a header seeing
    keyword (found unreliable/ambiguous-units on real WEAVE L1 files) or
    guessing.

    Runs a permissive sep pass (low ext_thresh, small minarea) to get a
    raw candidate list including real compact sources, keeps the
    roundest ones (b/a >= roundness_min, excludes elongated/blended
    objects), takes the n_use most compact of those by isophotal area
    (npix) -- extended sources bias a PSF estimate upward -- and reports
    the median of 2.3548*sqrt(a*b) (the standard SExtractor second-moment
    FWHM convention) over that subset.

    Uses robust_background (see above). NOTE: on a white-light image made of single-fibre
    footprints the most compact round detections are fibre footprints, so this is the size of a
    footprint rather than a seeing PSF; estimate_seg2d_params applies a fibre-footprint floor.

    Returns (fwhm_pix, n_sources_used, raw_objects). fwhm_pix is None if
    fewer than 3 suitable sources were found (falls back to a caller-
    supplied default in that case).
    """
    d, mask = prepare_white(image)
    bw_eff, bh_eff = max(4, min(bw, d.shape[1] // 2)), max(4, min(bh, d.shape[0] // 2))
    bkg, rms, _info = robust_background(d, mask, bw=bw_eff, bh=bh_eff)
    d_sub = d - bkg
    objects = sep.extract(d_sub, ext_thresh, minarea=minarea, err=rms, mask=mask)

    if len(objects) == 0:
        return None, 0, objects

    roundness = np.divide(objects["b"], objects["a"], out=np.zeros(len(objects)),
                           where=objects["a"] > 0)
    round_enough = roundness >= roundness_min
    candidates = objects[round_enough]
    if len(candidates) < 3:
        return None, len(candidates), objects

    order = np.argsort(candidates["npix"])[:n_use]  # most compact first
    compact = candidates[order]
    fwhm_per_source = FWHM_SIGMA * np.sqrt(compact["a"] * compact["b"])
    return float(np.median(fwhm_per_source)), len(compact), objects


def calibrate_sep_purity_ex(image: np.ndarray, minarea: int, ext_thresh_grid=None,
                             bw: int = 64, bh: int = 64, purity_target: float = 0.9,
                             min_excess: int = SEG2D_MIN_EXCESS):
    """Empirical ext_thresh calibration via the sign-flipped image, at a
    grid of trial thresholds, holding minarea fixed at a given (already
    PSF-derived) value: exactly the same sign-flip purity philosophy
    post_veto_purity_scan uses for the 3D matched filter, applied here to
    plain 2D sep extraction.

    A threshold is accepted when its purity (1 - n_neg/n_pos) reaches `purity_target` AND it leaves
    at least `min_excess` more positive than negative detections (a handful of detections with no
    negative ones is not evidence). The recommended threshold is the SMALLEST accepted one. When none
    is accepted the calibration FAILED: the largest grid value is recommended and `ok` is False
    (before 2026-11-06 this fell back silently).

    Returns a dict: ext_thresh, curve [(thresh, n_pos, n_neg, purity)], ok, sky (the robust_background
    info of the image)."""
    if ext_thresh_grid is None:
        ext_thresh_grid = list(SEG2D_THRESH_GRID)
    d, mask = prepare_white(image)
    bw_eff, bh_eff = max(4, min(bw, d.shape[1] // 2)), max(4, min(bh, d.shape[0] // 2))
    bkg, rms, info = robust_background(d, mask, bw=bw_eff, bh=bh_eff)
    d_sub = d - bkg

    curve = []
    for t in ext_thresh_grid:
        pos = sep.extract(d_sub, t, minarea=minarea, err=rms, mask=mask)
        neg = sep.extract(-d_sub, t, minarea=minarea, err=rms, mask=mask)
        n_pos, n_neg = len(pos), len(neg)
        purity = 1 - n_neg / max(n_pos, 1)
        curve.append((float(t), n_pos, n_neg, purity))

    passing = [t for t, n_pos, n_neg, p in curve if p >= purity_target and (n_pos - n_neg) >= min_excess]
    ok = bool(passing)
    recommended = min(passing) if passing else max(ext_thresh_grid)
    return dict(ext_thresh=recommended, curve=curve, ok=ok, sky=info)


def calibrate_sep_purity(image: np.ndarray, minarea: int, ext_thresh_grid=None,
                          bw: int = 64, bh: int = 64, purity_target: float = 0.9):
    """Compatibility wrapper of calibrate_sep_purity_ex: (recommended_ext_thresh, curve)."""
    r = calibrate_sep_purity_ex(image, minarea, ext_thresh_grid=ext_thresh_grid, bw=bw, bh=bh,
                                purity_target=purity_target)
    return r["ext_thresh"], r["curve"]


def estimate_seg2d_params(image: np.ndarray, minarea_factor: float = 1.0,
                           purity_target: float = 0.9, ext_thresh_grid=None,
                           default_fwhm_pix: float = 4.0, verbose: bool = True, min_area_px: float | None = None):
    """Top-level data-driven seg2d parameter estimate: measure the PSF from
    the image, derive minarea from it, then calibrate ext_thresh by
    empirical purity at that minarea. See estimate_psf_fwhm_pix and
    calibrate_sep_purity_ex for the two measurements this combines.

    minarea = minarea_factor * pi * (fwhm_pix/2)^2 -- the pixel area of a
    circle the width of one measured PSF FWHM -- but never below SEG2D_FIBRE_MIN_FRAC of one fibre
    footprint when the image is a mosaic of fibre footprints (see fibre_footprint_px): the "PSF"
    measured on such an image is a single footprint, and 3 px noise peaks are not sources.

    min_area_px is a floor that holds on every image: the pipeline gives the area of one fibre, because on a
    smooth image the "most compact sources" behind the measured PSF are noise peaks of a few pixels.

    Falls back to default_fwhm_pix if too few compact sources were found
    to measure the PSF (e.g. a very sparse or very crowded field).

    Returns a dict: fwhm_pix, fwhm_source, minarea, minarea_psf, fibre_px, ext_thresh,
    purity_curve, n_psf_sources_used, calibration_ok, sky (robust sky / plain sep sky).
    """
    fwhm_pix, n_used, _ = estimate_psf_fwhm_pix(image)
    fwhm_source = "measured"
    if fwhm_pix is None:
        fwhm_pix = default_fwhm_pix
        fwhm_source = "default (too few compact sources to measure)"

    minarea_psf = max(3, int(round(minarea_factor * np.pi * (fwhm_pix / 2.0) ** 2)))
    _d, _mask = prepare_white(image)
    fibre_px = fibre_footprint_px(_mask)
    minarea = minarea_psf
    if fibre_px:
        minarea = max(minarea_psf, int(round(SEG2D_FIBRE_MIN_FRAC * fibre_px)))
    if min_area_px:     # never below what the caller knows to be the smallest real source (one fibre)
        minarea = max(minarea, int(round(min_area_px)))
    cal = calibrate_sep_purity_ex(image, minarea, ext_thresh_grid=ext_thresh_grid,
                                  purity_target=purity_target)
    ext_thresh, curve = cal["ext_thresh"], cal["curve"]

    if verbose:
        sky = cal["sky"]
        print(f"estimate_seg2d_params: PSF FWHM={fwhm_pix:.2f}px ({fwhm_source}, "
              f"from {n_used} compact sources) -> minarea={minarea_psf}")
        if fibre_px:
            print(f"  fibre-footprint image (footprint {fibre_px:.0f} px): minarea floor "
                  f"{SEG2D_FIBRE_MIN_FRAC:g} x footprint -> minarea={minarea}")
        print(f"  robust sky: level={sky.get('level', float('nan')):.6g} rms={sky.get('rms', float('nan')):.6g} "
              f"(plain sep.Background would give back={sky.get('sep_back')} rms={sky.get('sep_rms')}; "
              f"{100 * sky.get('rejected_fraction', 0):.1f}% of the pixels rejected as outliers)")
        print(f"  ext_thresh purity calibration (target purity>={purity_target}, "
              f"min excess {SEG2D_MIN_EXCESS}):")
        for t, n_pos, n_neg, p in curve:
            flag = " <- recommended" if (t == ext_thresh and cal["ok"]) else ""
            print(f"    ext_thresh={t:4.1f}: n_pos={n_pos:4d} n_neg={n_neg:4d} "
                  f"purity={p:.3f}{flag}")
        if not cal["ok"]:
            print(f"  WARNING: no threshold of the grid reached purity {purity_target} with an excess of "
                  f"{SEG2D_MIN_EXCESS} detections over the sign-flipped image: the field has no reliable faint "
                  f"detections; using the largest threshold ({ext_thresh}), so only sources brighter than that "
                  f"(and the central target) are kept")

    return dict(fwhm_pix=fwhm_pix, fwhm_source=fwhm_source, minarea=minarea, minarea_psf=minarea_psf,
                fibre_px=fibre_px, ext_thresh=ext_thresh, purity_curve=curve,
                n_psf_sources_used=n_used, calibration_ok=cal["ok"], sky=cal["sky"])


# ----------------------------------------------------------------------
# Continuum (sep) catalog + cross-match
# ----------------------------------------------------------------------

def sep_catalog(collapse: np.ndarray, ext_thresh: float = 2.5, minarea: int = 20,
                 bw: int = 32, bh: int = 32):
    """bw/bh/minarea default values are tuned for the native (unbinned)
    white-light image; on a spatially-binned image the caller should scale
    them down (run_seg3d does this automatically) or the background mesh
    barely resolves any structure and minarea can demand more connected
    pixels than a real, now much smaller, point source spans -- silently
    under-detecting continuum sources, which matters because
    bright_source_mask depends on this catalog being complete."""
    data, mask = prepare_white(collapse)
    bw = max(4, min(bw, data.shape[1] // 2))
    bh = max(4, min(bh, data.shape[0] // 2))
    bkg, rms, _info = robust_background(data, mask, bw=bw, bh=bh)     # robust sky, see robust_background
    data_sub = data - bkg
    return sep.extract(data_sub, ext_thresh, minarea=minarea, err=rms, mask=mask)


def bright_source_mask(shape_yx: tuple[int, int], objects, radius_factor: float = 3.0,
                        min_radius: float = 5.0) -> np.ndarray:
    """Spatial mask (True = excluded) around every cataloged continuum
    source. A continuum filter -- smoothed, sigma-clipped, or even
    eigenspectrum-based -- can track a star's slowly-varying continuum,
    but can never remove that star's OWN absorption/emission lines from
    the residual (those are real narrow spectral features, not continuum
    curvature); on real WEAVE data these dominated the false-candidate
    list by orders of magnitude in SNR until masked out. This is the
    standard fix used by ORIGIN/LSDCat: exclude continuum-bright spaxels
    from the emission-line search entirely rather than try to model their
    spectra away."""
    ny, nx = shape_yx
    mask = np.zeros((ny, nx), dtype=bool)
    if len(objects) == 0:
        return mask
    yy, xx = np.mgrid[0:ny, 0:nx]
    for obj in objects:
        r = max(min_radius, radius_factor * np.sqrt(max(obj["a"] * obj["b"], 0.0)))
        mask |= (np.hypot(xx - obj["x"], yy - obj["y"]) <= r)
    return mask


def flag_line_only(cands: list[Candidate], objects, radius_pix: float = 4.0):
    """Mark matched-filter candidates with no nearby continuum (sep)
    source. Returns a list of (Candidate, is_new) pairs."""
    if len(objects) == 0:
        return [(c, True) for c in cands]
    obj_x, obj_y = objects["x"], objects["y"]
    out = []
    for c in cands:
        d = np.hypot(obj_x - c.ix, obj_y - c.iy)
        out.append((c, bool(np.min(d) > radius_pix)))
    return out


def group_multiline_candidates(cands: list[Candidate], radius_px: float = 2.0) -> np.ndarray:
    """Group post-veto candidates by spatial proximity alone (single-linkage
    / friends-of-friends within radius_px in the detection-grid pixel
    scale), independent of wavelength.

    Why wavelength is deliberately ignored here: extract_candidates
    connected-component-labels each matched-filter blob as its own
    Candidate, and two real emission lines from the SAME physical source
    (e.g. Hbeta and [OIII]5007, or [OIII] and Halpha) are typically many
    resolution elements apart in wavelength -- they can never be joined by
    the 3D connected-component step that produces individual Candidates in
    the first place. Confirmed on real data: of 127 post-veto candidates in
    the field this module was validated against, 7 spatial positions carry
    2+ independently-detected lines each (one position carries 4), which
    extract_candidates necessarily reports as 4 separate, spatially
    coincident Candidates -- this function is what recognises that as one
    source rather than 4 unrelated ones.

    radius_px default (0.0, i.e. the exact same detection-grid pixel --
    already "one aperture/spatial-bin unit" since ix/iy live on the binned
    grid) is deliberately exact, not a tolerance. Checked empirically
    against the sign-flipped (noise) cube on the validated test field: even
    a 1-pixel tolerance let a materially higher fraction of pure-noise
    candidates fall into spurious "multi-line" groups (55% of negative
    candidates at radius=1, vs 19% at radius=0) without a compensating gain
    in real multi-line groups recovered -- there was no accuracy benefit
    to the wider net, only more false groups. Widening this from the exact-
    pixel default is not recommended without re-running that same check.

    Returns a 0-indexed group_id array, same length/order as cands. A
    candidate with no spatial neighbours within radius_px gets its own
    singleton group (no special-casing needed downstream: "group size" is
    just the group's member count either way).
    """
    n = len(cands)
    if n == 0:
        return np.array([], dtype=int)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    xs = np.array([c.ix for c in cands], dtype=float)
    ys = np.array([c.iy for c in cands], dtype=float)
    r2 = radius_px ** 2
    for i in range(n):
        for j in range(i + 1, n):
            if (xs[i] - xs[j]) ** 2 + (ys[i] - ys[j]) ** 2 <= r2:
                union(i, j)

    roots = np.array([find(i) for i in range(n)])
    _, group_id = np.unique(roots, return_inverse=True)
    return group_id


def combined_group_snr(snrs) -> float:
    """Combined detection significance of several independent lines at the
    same source (quadrature sum, i.e. sqrt of the sum of squares).

    Under the null hypothesis (pure noise, properly calibrated so each
    line's matched-filter SNR is ~unit-variance), N independent such
    statistics sum-of-squares to ~chi^2 with N degrees of freedom; its
    square root is the natural combined test statistic -- the same spirit
    as the GLR-style combined significance MUSE's ORIGIN uses to merge a
    source's individual line evidence, and mathematically the same
    construction as combining independent chi-by-eye detections in any
    matched-filter search. Deliberately uses EVERY group member, not just
    the strongest one: a group of several weak-but-real lines should be
    able to out-rank a single marginal line, which max()-based scoring
    cannot express (two lines at SNR=7 combine to a combined SNR of ~9.9,
    for instance -- meaningfully more significant than either alone)."""
    arr = np.asarray(snrs, dtype=float)
    return float(np.sqrt(np.sum(arr ** 2)))


def group_candidates(cands: list[Candidate], radius_px: float = 0.0,
                      min_lines: int = 2) -> list[tuple[int, list[Candidate]]]:
    """Group cands via group_multiline_candidates and return only the
    groups with >= min_lines members, as (group_id, members) pairs."""
    if not cands:
        return []
    group_id = group_multiline_candidates(cands, radius_px=radius_px)
    groups: dict[int, list[Candidate]] = {}
    for gid, c in zip(group_id, cands):
        groups.setdefault(int(gid), []).append(c)
    return [(gid, members) for gid, members in groups.items() if len(members) >= min_lines]


def post_veto_group_purity_scan(cands_pos: list[Candidate], cands_neg: list[Candidate],
                                 thresholds: list[float], radius_px: float = 0.0,
                                 min_lines: int = 2):
    """Purity of MULTI-LINE GROUPS vs a combined-SNR (see combined_group_snr)
    threshold, using the same real-cube-vs-sign-flipped-cube comparison
    post_veto_purity_scan already uses for single candidates -- groups need
    their OWN calibration rather than reusing the single-candidate one
    (checked empirically: a criterion validated for single detections is
    not automatically valid for a spatial-coincidence criterion, which has
    a completely different false-positive mechanism -- see
    merge_into_patch_table's docstring).

    cands_pos/cands_neg must already be the FULL post-veto candidate lists
    at the pipeline's one primary detection threshold (what run_seg3d calls
    `cands`, and its sign-flipped-cube equivalent) -- NOT re-extracted per
    threshold the way post_veto_purity_scan re-runs catalog_at_threshold
    for single candidates. That re-extraction matters there because
    raising the SNR-cube threshold changes which voxels connected-component
    label into a blob at all; it does not apply here, since `threshold`
    only ever filters each group's already-fixed combined SNR, computed
    from lines that were already independently extracted and vetted once,
    at one fixed primary threshold.

    Returns a list of (threshold, n_pos_groups, n_neg_groups, purity)
    tuples, the same shape as post_veto_purity_scan's return value, so
    resolve_group_min_snr can reuse resolve_merge_min_snr's exact logic.
    """
    groups_pos = group_candidates(cands_pos, radius_px=radius_px, min_lines=min_lines)
    groups_neg = group_candidates(cands_neg, radius_px=radius_px, min_lines=min_lines)
    combined_pos = np.array([combined_group_snr([c.snr for c in members]) for _, members in groups_pos])
    combined_neg = np.array([combined_group_snr([c.snr for c in members]) for _, members in groups_neg])
    results = []
    for t in thresholds:
        n_pos = int(np.sum(combined_pos >= t))
        n_neg = int(np.sum(combined_neg >= t))
        purity = 1 - n_neg / max(n_pos, 1)
        results.append((float(t), n_pos, n_neg, purity))
    return results


def _check_at_threshold(trustworthy, threshold, purity_target):
    """The lowest trusted scan entry at or above `threshold` must reach the target. If it does, or nothing there
    can be measured, `threshold` stands; if it fails, the lowest higher passing threshold is used, or None."""
    above = sorted((t, p) for t, p in trustworthy if t >= threshold)
    if not above or above[0][1] >= purity_target:
        return threshold
    later = [t for t, p in above if p >= purity_target]
    return min(later) if later else None


def resolve_group_min_snr(group_purity_scan, min_snr_floor: float = 10.0,
                           purity_target: float = 0.8, min_n_trust: int = 3):
    """resolve_merge_min_snr's exact logic, applied to a group_purity_scan
    instead of a single-candidate purity_scan. min_n_trust defaults much
    lower here (3, vs 15 for single candidates) because multi-line GROUPS
    are intrinsically rarer than individual candidates by construction --
    demanding 15 trustworthy groups on a field that may only ever produce
    a handful would make this path unusable in practice. This is a real,
    explicit trade-off (a purity ratio computed from 3-4 groups carries
    more sampling noise than one from 15 candidates) rather than a
    like-for-like match to the single-candidate default -- documented here
    rather than silently reusing 15 and disabling the path on most fields.
    """
    if not group_purity_scan:
        return min_snr_floor, "no group_purity_scan given, using min_snr_floor as-is"
    trustworthy = [(t, p) for t, n_pos, n_neg, p in group_purity_scan if n_pos >= min_n_trust]
    passing = [t for t, p in trustworthy if p >= purity_target]
    if not passing:
        return None, (f"no combined-SNR threshold in the group purity scan both clears "
                       f"purity>={purity_target} and has n_pos>={min_n_trust} groups to trust "
                       f"that measurement -- disabling the multi-line path for this field")
    calibrated = min(passing)
    effective = calibrated if min_snr_floor is None else max(min_snr_floor, calibrated)
    checked = _check_at_threshold(trustworthy, effective, purity_target)
    if checked is None:
        return None, (f"group purity measured at combined S/N>={effective} is below {purity_target} and no higher "
                       f"threshold of the scan reaches it -- disabling the multi-line path for this field")
    effective = checked
    return effective, (f"group purity-calibrated threshold={calibrated} (purity>={purity_target} "
                        f"with n_pos>={min_n_trust} groups), floor={min_snr_floor} -> using {effective}")


def candidates_to_table(flagged: list[tuple[Candidate, bool]], wcs: WCS,
                         group_radius_px: float = 0.0, exposure_test: bool = False,
                         verify: bool = False) -> Table:
    """Build the on-disk candidate catalog (Astropy Table) from a
    flag_line_only() result. Positions are in the (possibly spatially
    binned) pixel grid used for detection; RA/Dec come from that same
    grid's WCS (see rebin_wcs).

    Also runs group_multiline_candidates() over ALL candidates (regardless
    of continuum-counterpart status) and adds two columns from it:
    group_id (0-indexed, shared by spatially coincident candidates) and
    n_group_lines (that group's total member count) -- so a source with
    several detected lines is visible as such directly in the saved
    catalog, not just inferred later. merge_into_patch_table uses these to
    decide multi-line promotion; see its docstring.
    """
    if not flagged:
        empty = Table(names=["id", "ix", "iy", "RA_icrs", "DEC_icrs", "wave_A", "snr", "npix",
                             "fwhm_template_pix", "no_continuum_counterpart",
                             "group_id", "n_group_lines"],
                      dtype=[int, int, int, float, float, float, float, int, float, bool, int, int])
        if exposure_test:
            empty["exposure_snr"] = np.zeros(0)
        if verify:
            aps_ifu_seg3d_verify.add_columns(empty, [])
        return empty
    xs = np.array([c.ix for c, _ in flagged], dtype=float)
    ys = np.array([c.iy for c, _ in flagged], dtype=float)
    sky = wcs.pixel_to_world(xs, ys)
    group_id = group_multiline_candidates([c for c, _ in flagged], radius_px=group_radius_px)
    n_group_lines = np.bincount(group_id)[group_id]
    tbl = Table()
    tbl["id"] = np.arange(1, len(flagged) + 1)
    tbl["ix"] = [c.ix for c, _ in flagged]
    tbl["iy"] = [c.iy for c, _ in flagged]
    tbl["RA_icrs"] = sky.ra.deg
    tbl["DEC_icrs"] = sky.dec.deg
    tbl["wave_A"] = [c.wave for c, _ in flagged]
    tbl["snr"] = [c.snr for c, _ in flagged]
    tbl["npix"] = [c.npix for c, _ in flagged]
    tbl["fwhm_template_pix"] = [c.template_fwhm_pix for c, _ in flagged]
    tbl["no_continuum_counterpart"] = [is_new for _, is_new in flagged]
    tbl["group_id"] = group_id.astype(int)
    tbl["n_group_lines"] = n_group_lines.astype(int)
    if exposure_test:
        tbl["exposure_snr"] = [c.exposure_snr for c, _ in flagged]
    if verify:
        aps_ifu_seg3d_verify.add_columns(tbl, [c.verify for c, _ in flagged])
    tbl.sort("snr", reverse=True)
    return tbl


# ----------------------------------------------------------------------
# Merging "obvious" seg3d candidates into the real (seg2d) patch table
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# The outline of a line source, measured on its own narrow-band image
# ----------------------------------------------------------------------
# The settings were fixed before the first run and are not tuned per field (doc/aps_ifu_prepare.md).
OUTLINE_HALF_WIDTH_FWHM = 1.0          # half width of the line window, in template FWHM
OUTLINE_MIN_HALF_WIDTH_A = 3.0
OUTLINE_SIDE_BAND_A = (10.0, 30.0)     # continuum bands, from the edges of the window
OUTLINE_SMOOTH_ARCSEC = 1.0            # sigma of the Gaussian smoothing
OUTLINE_NOISE_ARCSEC = (6.0, 40.0)     # ring the noise is measured in
OUTLINE_SIGMA = 2.0                    # edge of the outline: the higher of this many sigma
OUTLINE_PEAK_FRACTION = 0.5            # and this fraction of the peak, so the size does not grow with brightness
OUTLINE_PEAK_ARCSEC = 2.0              # the region must peak this close to the candidate
OUTLINE_FLOOR_ARCSEC = 2.6             # one fibre
OUTLINE_CAP_ARCSEC = 30.0


def line_image(cube: Cube, lines: list[tuple[float, float]]):
    """Continuum-removed mean flux of the lines of one source, and its inverse variance, on the cube's spaxels.
    ``lines`` = (wavelength, half width) in Angstrom. Returns (flux x weight, weight)."""
    wave = cube.wave
    top = np.zeros(cube.data.shape[1:])
    weight = np.zeros_like(top)
    for centre, half in lines:
        off = np.abs(wave - centre)
        window = np.flatnonzero(off <= half)
        side = np.flatnonzero((off > half + OUTLINE_SIDE_BAND_A[0]) & (off <= half + OUTLINE_SIDE_BAND_A[1]))
        if not window.size or not side.size:
            continue
        used = np.concatenate([window, side])
        lo, hi = used.min(), used.max() + 1
        data, ivar = np.array(cube.data[lo:hi], float), np.array(cube.ivar[lo:hi], float)
        good = np.isfinite(data) & np.isfinite(ivar) & (ivar > 0)
        data = np.where(good, data, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # spaxels without any continuum channel
            level = np.nanmedian(data[side - lo], axis=0)
        use = good[window - lo] & np.isfinite(level)
        iv = np.where(use, ivar[window - lo], 0.0)
        top += np.sum(iv * np.where(use, data[window - lo] - level, 0.0), axis=0)
        weight += iv.sum(axis=0)
    return top, weight


STAMP_HALF_ARCSEC = 6.0          # half size of the small image of an uncertain candidate


def line_stamps(table: Table, cube: Cube, arms: list[tuple[str, float, float]]) -> np.ndarray:
    """Continuum-removed narrow-band image round each candidate of a table, at the cube's own spaxels:
    (rows, ny, nx), nan outside the cube."""
    if not len(table):
        return np.zeros((0, 1, 1), np.float32)
    wcs = WCS(cube.header).celestial
    pixscale = float(np.abs(wcs.proj_plane_pixel_scales()[0].to_value("arcsec")))
    half = int(round(STAMP_HALF_ARCSEC / pixscale))
    stamps = np.full((len(table), 2 * half + 1, 2 * half + 1), np.nan, np.float32)
    for n, row in enumerate(table):
        arm = int(row["exp_arm"]) if int(row["exp_arm"]) >= 0 else next(
            (k for k, (_, lo, hi) in enumerate(arms) if lo <= row["wave_A"] <= hi), 0)
        width = float(np.nan_to_num(row["exp_width_A"]))
        top, weight = line_image(cube, [(float(row["wave_A"]),
                                                      max(width, OUTLINE_MIN_HALF_WIDTH_A))])
        x, y = (int(round(float(v))) for v in wcs.world_to_pixel_values(row["RA_icrs"], row["DEC_icrs"]))
        image = np.where(weight > 0, top / np.where(weight > 0, weight, 1), np.nan)
        y0, x0 = y - half, x - half
        ys, xs = slice(max(y0, 0), min(y0 + 2 * half + 1, image.shape[0])), slice(max(x0, 0),
                                                                              min(x0 + 2 * half + 1, image.shape[1]))
        if ys.stop > ys.start and xs.stop > xs.start:
            stamps[n, ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = image[ys, xs]
    return stamps


def measure_outline(top: np.ndarray, weight: np.ndarray, x: float, y: float, pixscale_arcsec: float):
    """Outline of the source at pixel (x, y) of a line image: the connected region of the smoothed signal above the
    higher of OUTLINE_SIGMA (noise measured around it) and OUTLINE_PEAK_FRACTION of its peak. Returns (x, y, major, minor, pixel angle in radians) with full axis
    lengths in pixels, or None where no region peaks near the candidate."""
    sigma = OUTLINE_SMOOTH_ARCSEC / pixscale_arcsec
    num = ndimage.gaussian_filter(top, sigma)
    den = ndimage.gaussian_filter(weight, sigma)
    covered = (weight > 0) & (den > 0)
    value = np.where(covered, num / np.sqrt(np.where(covered, den, 1.0)), 0.0)
    yy, xx = np.indices(top.shape)
    radius = np.hypot(xx - x, yy - y) * pixscale_arcsec
    ring = covered & (radius >= OUTLINE_NOISE_ARCSEC[0]) & (radius <= OUTLINE_NOISE_ARCSEC[1])
    if ring.sum() < 100:
        return None
    sample = value[ring]
    centre = np.median(sample)
    scatter = 1.4826 * np.median(np.abs(sample - centre))
    if not scatter > 0:
        return None
    snr = np.where(covered, (value - centre) / scatter, 0.0)
    labels, _ = ndimage.label(snr > OUTLINE_SIGMA)
    near = (radius <= OUTLINE_PEAK_ARCSEC) & (labels > 0)
    if not near.any():
        return None
    best = np.argmax(np.where(near, snr, -np.inf))
    edge = max(OUTLINE_SIGMA, OUTLINE_PEAK_FRACTION * float(snr.ravel()[best]))
    labels, _ = ndimage.label(snr >= edge)
    region = (labels == labels.ravel()[best]) & (radius <= OUTLINE_CAP_ARCSEC / 2.0)
    py, px = np.nonzero(region)
    cov = np.cov(np.vstack([px, py]), bias=True) if px.size > 1 else np.zeros((2, 2))
    cov = cov + np.eye(2) / 12.0                                   # a pixel is not a point
    values, vectors = np.linalg.eigh(cov)
    minor, major = 4.0 * np.sqrt(values)                           # a uniform ellipse keeps its own size
    angle = float(np.arctan2(vectors[1, 1], vectors[0, 1]))
    return float(px.mean()), float(py.mean()), float(major), float(minor), angle


def _sky_angle(ra: float, dec: float, wcs: WCS, pixel_angle: float) -> float:
    """The patch-table angle (aperture_sky_region) whose ellipse has this angle in the pixel plane."""
    at = [aperture_sky_region(ra, dec, 10.0, 5.0, a).to_pixel(wcs).angle.to_value("deg") for a in (0.0, 30.0)]
    sense = 1.0 if (at[1] - at[0]) % 180.0 < 90.0 else -1.0
    return float((sense * (np.degrees(pixel_angle) - at[0])) % 180.0)


def add_outlines(table: Table, cube: Cube) -> Table:
    """Columns outline_RA / outline_DEC / outline_A / outline_B / outline_angle (as a patch table writes them,
    axes in arcsec) and outline_measured, for the candidates without continuum counterpart. The lines of one group
    share one outline. Where nothing can be measured: a circle of one fibre at the candidate."""
    n = len(table)
    ra = np.array(table["RA_icrs"], float)
    dec = np.array(table["DEC_icrs"], float)
    out = dict(outline_RA=ra.copy(), outline_DEC=dec.copy(), outline_A=np.full(n, OUTLINE_FLOOR_ARCSEC),
               outline_B=np.full(n, OUTLINE_FLOOR_ARCSEC), outline_angle=np.zeros(n),
               outline_measured=np.zeros(n, bool))
    line_only = np.asarray(table["no_continuum_counterpart"], bool)
    wcs = WCS(cube.header).celestial
    step = np.abs(np.gradient(cube.wave))
    for group in np.unique(np.asarray(table["group_id"])[line_only]) if n else []:
        rows = np.flatnonzero(line_only & (np.asarray(table["group_id"]) == group))
        lines = []
        for i in rows:
            wave = float(table["wave_A"][i])
            if not cube.wave[0] - 1 <= wave <= cube.wave[-1] + 1:
                continue
            half = max(OUTLINE_HALF_WIDTH_FWHM * float(table["fwhm_template_pix"][i])
                       * float(step[np.argmin(np.abs(cube.wave - wave))]), OUTLINE_MIN_HALF_WIDTH_A)
            lines.append((wave, half))
        if not lines:
            continue
        top, weight = line_image(cube, lines)
        lead = rows[np.argmax(np.asarray(table["snr"], float)[rows])]
        x, y = wcs.world_to_pixel(SkyCoord(ra[lead] * u.deg, dec[lead] * u.deg))
        pixscale = float(np.sqrt(np.abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600.0)
        found = measure_outline(top, weight, float(x), float(y), pixscale)
        if found is None:
            continue
        cx, cy, major, minor, angle = found
        sky = wcs.pixel_to_world(cx, cy)
        a, b = np.clip([major * pixscale, minor * pixscale], OUTLINE_FLOOR_ARCSEC, OUTLINE_CAP_ARCSEC)
        for i in rows:
            out["outline_RA"][i], out["outline_DEC"][i] = sky.ra.deg, sky.dec.deg
            out["outline_A"][i], out["outline_B"][i] = a, b
            out["outline_angle"][i] = _sky_angle(float(sky.ra.deg), float(sky.dec.deg), wcs, angle)
            out["outline_measured"][i] = True
    for name, column in out.items():
        table[name] = column
    return table


# patch_table['flag'] is 0.0 for every target row written by
# ifu_seg2d.create_aps_targets() (sep's own flag bits are cleared there; star
# mask rows of aps_ifu_gaia carry 4.0) and, as of this writing, is never read
# back from the physical patch_table anywhere in the live pipeline --
# checked every production consumer (aps_ifu_ExGal.py, aps_ifu_Gal.py,
# IFUExGalPrepare.py, MOSExGalPrepare.py, aps_cubepreview.py); the only
# `['flag'] == 0` gate that looks related (update_patch_table(), line
# ~347) reads `targX['flag']` from index_in_class_patch()'s return value,
# a *different* per-classgroup match indicator with the same field name,
# not this column. It is therefore safe to repurpose as a provenance
# marker without affecting any current pipeline logic -- confirmed by
# direct code inspection, not assumption, given the stakes of getting this
# wrong (this table drives real classification/analysis downstream).
SEG3D_PROVENANCE_FLAG = 3.0


def resolve_merge_min_snr(purity_scan, min_snr_floor: float = 10.0,
                           purity_target: float = 0.8, min_n_trust: int = 15):
    """Pick the SNR threshold actually used by merge_into_patch_table from
    the cube's OWN purity_scan (see run_seg3d), instead of trusting one
    fixed number for every field -- the same "most permissive threshold
    that still clears the purity bar" principle
    aps_ifu_seg3d.calibrate_sep_purity already uses for seg2d's ext_thresh,
    applied here to the merge decision.

    Only scan entries with n_pos >= min_n_trust are considered: a purity
    ratio from a handful of candidates (e.g. n_pos=4, n_neg=1 -> "0.75") is
    not a trustworthy measurement, however good it looks -- on the
    validated test cube, purity swung noisily between 0.25 and 0.91 at
    thresholds above SNR~10 purely because n_pos had dropped into the
    single-to-low-double digits there; a naive fixed SNR>=10 rule would
    have been trusting exactly that noise.

    Returns (effective_min_snr, reason_str). effective_min_snr is
    max(min_snr_floor, the smallest sufficiently-well-sampled threshold
    whose purity >= purity_target) -- the floor can only be raised, never
    lowered, by this calibration. A purity measured below the target at or
    just above that value raises it further (see _check_at_threshold). If no scanned threshold both clears
    purity_target AND has enough candidates to trust, returns
    (None, reason) -- signalling the caller to skip merging for this field
    entirely rather than fall back to an uncalibrated guess.
    """
    if not purity_scan:
        return min_snr_floor, "no purity_scan given, using min_snr_floor as-is"

    trustworthy = [(t, p) for t, n_pos, n_neg, p in purity_scan if n_pos >= min_n_trust]
    passing = [t for t, p in trustworthy if p >= purity_target]
    if not passing:
        return None, (f"no SNR threshold in the purity scan both clears purity>={purity_target} "
                       f"and has n_pos>={min_n_trust} candidates to trust that measurement -- "
                       f"disabling merge for this field rather than guessing")
    calibrated = min(passing)
    effective = max(min_snr_floor, calibrated)
    checked = _check_at_threshold(trustworthy, effective, purity_target)
    if checked is None:
        return None, (f"purity measured at S/N>={effective} is below {purity_target} and no higher threshold of "
                       f"the scan reaches it -- disabling merge for this field rather than guessing")
    effective = checked
    return effective, (f"purity-calibrated threshold={calibrated} (purity>={purity_target} with "
                        f"n_pos>={min_n_trust}), floor={min_snr_floor} -> using {effective}")


def loudest_event_snr(snr_cubes) -> float:
    """The single loudest (highest) matched-filter S/N ANY voxel of ANY
    template width in `snr_cubes` ever reached -- no threshold, veto, or
    candidate extraction applied first, just the raw maximum over the
    entire cube stack. Intended to be called on the SIGN-FLIPPED cubes
    (run_seg3d's snr_neg), giving the loudest fluctuation the full noise
    search ever produced across every independent (spaxel, wavelength,
    template-width) trial -- millions of them for a typical field.

    This is the standard fallback once a ratio-based background estimate
    (post_veto_purity_scan / post_veto_group_purity_scan) runs out of
    samples at high threshold: the same "loudest event" statistic used to
    validate extreme-significance gravitational-wave detections once no
    background trial set is large enough to measure a p-value directly at
    the candidate's own significance. See resolve_extreme_snr_min, which
    uses this value to gate a genuinely extreme single-line (ungrouped)
    candidate that the ratio-based single-line path cannot calibrate high
    enough to reach -- not a replacement for that path, a fallback for
    when it structurally cannot answer at all (every scanned threshold has
    n_pos too small to trust, all the way up to the candidate's own S/N).
    """
    return float(max(np.nanmax(c) for c in snr_cubes))


def resolve_extreme_snr_min(loudest_neg_event, safety_margin: float = 1.1):
    """Effective S/N threshold for the "extreme single-line" merge path:
    loudest_neg_event (see loudest_event_snr, called on the sign-flipped
    cubes) times safety_margin.

    Deliberately NOT a ratio/purity calibration like resolve_merge_min_snr
    / resolve_group_min_snr -- there is only one number here (the loudest
    noise fluctuation the ENTIRE sign-flipped search ever produced), not a
    scan, because this path exists precisely for the regime where a
    ratio-based estimate has no statistical power left (n_pos too small at
    every threshold that high). safety_margin>1.0 requires clearing that
    single loudest event by a margin, not just matching it -- 1.1 (10%) is
    a pragmatic, round default consistent with the margin used in earlier,
    ad hoc applications of this same idea (a floor of 65.0 against a
    loudest event of 60.71, ~1.07x), not a calibrated false-alarm rate.
    Tighten it (larger margin) for a more conservative gate.

    Returns (effective_min_snr, reason_str). Returns (None, reason) if
    loudest_neg_event is falsy (None or 0) -- disabling this path rather
    than guessing, the same convention resolve_merge_min_snr /
    resolve_group_min_snr use when their own calibration is unusable.
    """
    if not loudest_neg_event:
        return None, "no loudest_neg_event given, disabling the extreme-S/N path"
    effective = float(loudest_neg_event) * safety_margin
    return effective, (f"loudest sign-flipped event (full search)={loudest_neg_event:.2f}, "
                        f"safety_margin={safety_margin} -> effective threshold={effective:.2f}")


def _on_a_patch(coords, rows, radius_arcsec: float) -> np.ndarray:
    """Which positions belong to an existing patch: inside its ellipse (A_world, B_world are full axis lengths,
    read as the extraction reads them) or within radius_arcsec of its centre."""
    from PyAPS.aps_utils import aperture_sky_region

    on = np.zeros(len(coords), dtype=bool)
    for row in rows:
        ra, dec = float(row["RA_icrs"]), float(row["DEC_icrs"])
        on |= coords.separation(SkyCoord(ra * u.degree, dec * u.degree)).arcsec <= radius_arcsec
        a, b = float(row["A_world"]) * 3600.0, float(row["B_world"]) * 3600.0
        if not (np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0):
            continue
        local = WCS(naxis=2)
        local.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        local.wcs.crval = [ra, dec]
        local.wcs.crpix = [1.0, 1.0]
        local.wcs.cdelt = [-0.5 / 3600.0, 0.5 / 3600.0]
        region = aperture_sky_region(ra, dec, a, b, float(row["angle"]))
        on |= np.atleast_1d(region.contains(coords, local))
    return on


def merge_into_patch_table(patch_table: Table, seg3d_table: Table, min_snr: float = 10.0,
                            purity_scan=None, purity_target: float = 0.8, min_n_trust: int = 15,
                            dedup_radius_arcsec: float = 3.0, aperture_radius_arcsec: float = 2.0,
                            class_ntop: int = 3, group_min_lines: int | None = None,
                            group_min_snr: float | None = 10.0, group_purity_scan=None,
                            group_min_n_trust: int = 3, extreme_snr_loudest_event=None,
                            extreme_snr_safety_margin: float = 1.1, outline: bool = False):
    """Merge RELIABLE seg3d line-only candidates into an existing seg2d
    patch table as auxiliary type='T' targets, so they are processed by
    the same downstream classification/extraction as any 2D-detected
    source. seg2d remains the default, primary detection method -- this
    is only invoked when the caller explicitly opts in (aps_ifu_prepare's
    seg3d_merge=True), never automatically. Deliberately conservative:
    the goal is a short, trustworthy list of genuine line-only sources
    (weak/no continuum), not maximum recall.

    A candidate is merged if it has no_continuum_counterpart AND is not
    already on an existing patch (inside its ellipse, or within
    dedup_radius_arcsec of its centre; mask rows and the whole-field "C" row
    do not count) or within dedup_radius_arcsec of a brighter (higher S/N)
    candidate being merged, AND EITHER of
    two independent paths qualifies it:

      (a) single-line path: snr >= the EFFECTIVE minimum SNR, which is
          min_snr UNLESS a purity_scan is supplied, in which case
          resolve_merge_min_snr derives a (possibly higher) data-driven
          value from the cube's own purity self-check and min_snr becomes
          a floor -- see that function's docstring. This path is what the
          field-level sign-flip purity self-check can actually support.

      (b) multi-line path (group_min_lines, default 2): the candidate
          belongs to a spatial group (see group_multiline_candidates /
          candidates_to_table's group_id -- exact same detection-grid
          pixel by default, group_radius_px=0) with >= group_min_lines
          no_continuum_counterpart candidates at that position, AND the
          group's COMBINED significance (combined_group_snr -- quadrature
          sum over EVERY member's SNR, not just the strongest one, so
          several weak-but-real lines can outrank one marginal line the
          way a single max()-based score cannot) clears the EFFECTIVE
          group threshold. That threshold is group_min_snr UNLESS
          group_purity_scan is supplied, in which case resolve_group_min_
          snr derives a (possibly higher) data-driven value from THIS
          field's own group-level purity self-check (post_veto_group_
          purity_scan, using group_min_n_trust -- default 3, deliberately
          much lower than min_n_trust's 15, because groups are rarer than
          individual candidates by construction) and group_min_snr becomes
          a floor -- exactly the same purity_scan/floor relationship path
          (a) has, just calibrated on groups instead of single candidates
          (see that function's docstring for why groups need their OWN
          calibration rather than reusing path (a)'s).
          This path is NOT a substitute for verifying the group's lines
          are physically consistent (same redshift) -- that is not checked
          here; every merged target, single- or multi-line, still goes
          through the same Redrock classification pass as any seg2d target
          immediately after this function runs, which is where that
          consistency actually gets tested.
          The radius=0 (exact-pixel) default was checked against the
          sign-flipped (noise) cube on the validated test field before
          being set, not chosen by inspection of the real candidates alone
          -- a 1-pixel tolerance let noise-group contamination rise
          sharply with no compensating gain in real groups recovered (see
          group_multiline_candidates's docstring). Re-run that check
          before loosening it on a new field/config. Set
          group_min_lines=None to disable this path entirely and fall back
          to single-line-only behaviour.

      (c) extreme-S/N path (extreme_snr_loudest_event): for a candidate
          that clears NEITHER path above -- typically a singleton (no
          corroborating line, so (b) cannot help) whose own S/N is so high
          that a ratio-based purity self-check simply never gets measured
          with enough samples (n_pos>=min_n_trust) that far out on the
          curve to certify it via path (a) either. Rather than leave such
          a candidate unmerged purely on a statistical-power technicality,
          this path compares its S/N directly against the single loudest
          fluctuation the FULL sign-flipped search ever produced
          (run_seg3d's returned loudest_neg_event -- every detection of
          every template width, no veto, that passes the same single-
          exposure test as a candidate; without single exposures, the
          loudest voxel), the same "loudest event" fallback used to
          validate extreme-significance detections once a ratio-based
          background estimate runs out of trials (see resolve_extreme_
          snr_min). effective_extreme_snr = loudest_neg_event *
          extreme_snr_safety_margin (default 1.1, i.e. 10% above the
          loudest observed noise fluctuation) -- a pragmatic margin, not a
          calibrated false-alarm rate; tighten it for a stricter gate.
          extreme_snr_loudest_event=None (default) disables this path
          entirely -- it is opt-in, since loudest_event_snr must be
          computed from the full SNR cubes (run_seg3d does this
          automatically when it runs; a caller building seg3d_table by
          other means must supply it explicitly). Like path (b), this is
          independent of paths (a)/(b): failure of either does not disable
          this one, and vice versa.

    Preserves patch_table's exact column schema (the analysis-mode loader
    asserts on it exactly, so no new column can be added) -- provenance is
    carried instead via patch_table['flag'] = SEG3D_PROVENANCE_FLAG, so a
    merged target can always be identified/filtered later with
    `patch_table['flag'] == SEG3D_PROVENANCE_FLAG`. Merged targets get a
    circular aperture of aperture_radius_arcsec (default 2.0", matching
    this module's default spatial_fwhm_arcsec). NOTE on the convention:
    the value is stored unchanged in A_world/B_world, which are FULL axis
    lengths (see aps_utils.aperture_sky_region), so the setting is the
    aperture DIAMETER and the extraction radius is half of it (default
    2.0" -> 1.0" radius). The parameter keeps its historical name and
    numerical meaning so existing runs are reproducible. Centred on the group's
    highest-SNR member when merged via the multi-line path (recovers the
    other line(s) too -- they land inside the same aperture by
    construction, since that's exactly what made them a group); Z/ZERR/
    ZWARN/CLASS are initialized to the same not-yet-classified placeholder
    shape as any other row -- Redrock fills them in during the
    classification step that already follows seg2d.

    Returns (merged_table, n_merged, n_rejected_as_duplicate, merged_ids).
    merged_ids is the seg3d_table['id'] value of each candidate actually
    merged (empty array if none; for a multi-line group, only the
    representative highest-SNR member's id, not every line in the group)
    -- lets a caller (e.g. the comparison figure) mark exactly which of the
    full candidate list made it in, without re-deriving the same filtering
    itself. If purity_scan rules out every single-line threshold as
    untrustworthy AND no multi-line group qualifies either, returns
    (patch_table, 0, 0, empty) unchanged -- the field found no candidates
    reliable enough to add, not an error.
    """
    empty_ids = np.array([], dtype=int)
    if len(seg3d_table) == 0:
        return patch_table, 0, 0, empty_ids

    effective_min_snr = min_snr
    if purity_scan is not None:
        effective_min_snr, reason = resolve_merge_min_snr(
            purity_scan, min_snr_floor=min_snr, purity_target=purity_target, min_n_trust=min_n_trust)
        print(f"merge_into_patch_table: {reason}")
        if effective_min_snr is None:
            # The single-line path is unusable for this field, but the
            # multi-line path below is independent of this calibration and
            # may still qualify candidates -- do not bail out yet.
            effective_min_snr = np.inf

    line_only = seg3d_table[seg3d_table["no_continuum_counterpart"]]
    snr_mask = seg3d_table["snr"] >= effective_min_snr

    group_mask = np.zeros(len(seg3d_table), dtype=bool)
    if group_min_lines is not None and "group_id" in seg3d_table.colnames and len(line_only) > 0:
        counts = Counter(line_only["group_id"].tolist())

        effective_group_min_snr = group_min_snr
        if group_purity_scan is not None:
            effective_group_min_snr, group_reason = resolve_group_min_snr(
                group_purity_scan, min_snr_floor=group_min_snr,
                purity_target=purity_target, min_n_trust=group_min_n_trust)
            print(f"merge_into_patch_table: {group_reason}")
            if effective_group_min_snr is None:
                # The multi-line path is unusable for this field, but the
                # single-line path above is independent of this calibration
                # and may still have qualified candidates -- do not let a
                # failed group calibration undo that.
                effective_group_min_snr = np.inf

        # Combined-significance requirement: the group's COMBINED S/N
        # (combined_group_snr, quadrature sum over EVERY member, not just
        # the strongest one -- see that function's docstring) must clear
        # effective_group_min_snr. Empirically validated against the
        # sign-flipped cube (see aps_ifu_prepare.md): at this module's
        # default grouping (exact same detection-grid pixel, radius_px=0),
        # a fixed combined floor of 10.0 gives 0/8 false multi-line groups
        # in pure noise while retaining real ones on the validated test
        # field; group_purity_scan (when supplied) refines that per-field
        # via the same self-calibration machinery as the single-line path.
        snrs_per_group: dict[int, list[float]] = {}
        for gid, snr in zip(line_only["group_id"], line_only["snr"]):
            snrs_per_group.setdefault(int(gid), []).append(float(snr))
        combined_snr_per_group = {gid: combined_group_snr(snrs) for gid, snrs in snrs_per_group.items()}
        qualifying_groups = {
            gid for gid, n in counts.items()
            if n >= group_min_lines and (
                effective_group_min_snr is None
                or combined_snr_per_group.get(gid, -np.inf) >= effective_group_min_snr)
        }
        group_mask = (np.isin(seg3d_table["group_id"], list(qualifying_groups))
                      & seg3d_table["no_continuum_counterpart"])
        if qualifying_groups:
            print(f"merge_into_patch_table: {len(qualifying_groups)} multi-line group(s) "
                  f"(>={group_min_lines} lines, combined S/N>={effective_group_min_snr}) qualify "
                  f"independently of the single-line SNR/purity path")

    extreme_mask = np.zeros(len(seg3d_table), dtype=bool)
    if extreme_snr_loudest_event is not None:
        effective_extreme_snr, extreme_reason = resolve_extreme_snr_min(
            extreme_snr_loudest_event, safety_margin=extreme_snr_safety_margin)
        print(f"merge_into_patch_table: {extreme_reason}")
        if effective_extreme_snr is not None:
            extreme_mask = seg3d_table["snr"] >= effective_extreme_snr
            n_extreme = int(np.sum(extreme_mask & seg3d_table["no_continuum_counterpart"]))
            if n_extreme:
                print(f"merge_into_patch_table: {n_extreme} candidate(s) qualify via the "
                      f"extreme-S/N path (S/N>={effective_extreme_snr:.2f}) independently of "
                      f"the single-line and multi-line paths")

    promote_mask = (snr_mask | group_mask | extreme_mask) & seg3d_table["no_continuum_counterpart"]
    if "exposure_snr" in seg3d_table.colnames:               # a candidate that could not be checked stays listed
        promote_mask &= np.isfinite(np.asarray(seg3d_table["exposure_snr"], float))
    if "promote" in seg3d_table.colnames:                    # a candidate on a star stays listed, not made a patch
        promote_mask &= np.asarray(seg3d_table["promote"], bool)
    if "group_id" in seg3d_table.colnames and promote_mask.any():
        # One representative per group among the promoted rows (its
        # highest-SNR member, since seg3d_table is already SNR-sorted)
        # rather than one merged row per line -- a source is one target,
        # however many of its lines individually qualified it. Applies
        # regardless of which path (single-line or multi-line) promoted
        # each row, since group_id reflects physical position, not the
        # promotion reason.
        seen = set()
        drop_ids = []
        for gid, row in zip(seg3d_table["group_id"][promote_mask], seg3d_table[promote_mask]):
            if gid in seen:
                drop_ids.append(int(row["id"]))
            else:
                seen.add(gid)
        if drop_ids:
            promote_mask &= ~np.isin(seg3d_table["id"], drop_ids)

    candidates = seg3d_table[promote_mask]
    if len(candidates) == 0:
        return patch_table, 0, 0, empty_ids

    # "M" rows are masks; the "C" row is the whole-field target, which every source lies inside
    # .astype(str): a table read back from FITS holds bytes, which np.isin does not match against text
    real_rows = patch_table[~np.isin(np.asarray(patch_table["type"]).astype(str), ["M", "C"])]
    n_rejected = 0
    if len(real_rows) > 0:
        cand_coord = SkyCoord(ra=np.asarray(candidates["RA_icrs"]) * u.degree,
                             dec=np.asarray(candidates["DEC_icrs"]) * u.degree)
        keep_mask = ~_on_a_patch(cand_coord, real_rows, dedup_radius_arcsec)
        n_rejected = int((~keep_mask).sum())
        candidates = candidates[keep_mask]

    if len(candidates) > 1:
        coords = SkyCoord(ra=np.asarray(candidates["RA_icrs"]) * u.degree,
                          dec=np.asarray(candidates["DEC_icrs"]) * u.degree)
        first, second, _, _ = coords.search_around_sky(coords, dedup_radius_arcsec * u.arcsec)
        neighbours = {}
        for i, j in zip(first, second):
            neighbours.setdefault(int(i), []).append(int(j))
        kept = np.zeros(len(candidates), dtype=bool)
        for i in np.argsort(-np.asarray(candidates["snr"], dtype=float), kind="stable"):
            kept[i] = not any(kept[j] for j in neighbours.get(int(i), []))
        n_rejected += int((~kept).sum())
        candidates = candidates[kept]

    if len(candidates) == 0:
        return patch_table, 0, n_rejected, empty_ids

    n_new = len(candidates)
    merged_ids = np.asarray(candidates["id"], dtype=int)
    new_id0 = int(np.max(patch_table["id"])) + 1
    aperture_deg = aperture_radius_arcsec / 3600.0

    fixed = Table()
    fixed["id"] = np.arange(new_id0, new_id0 + n_new, dtype=int)
    fixed["RA_icrs"] = np.asarray(candidates["RA_icrs"], dtype=float) * u.degree
    fixed["DEC_icrs"] = np.asarray(candidates["DEC_icrs"], dtype=float) * u.degree
    fixed["A_world"] = np.full(n_new, aperture_deg) * u.degree
    fixed["B_world"] = np.full(n_new, aperture_deg) * u.degree
    fixed["angle"] = np.zeros(n_new) * u.degree
    fixed["flag"] = np.full(n_new, SEG3D_PROVENANCE_FLAG)
    fixed["type"] = ["T"] * n_new
    if outline:                                   # the measured outline of the same candidates (add_outlines)
        for name, column in (("RA_icrs", "outline_RA"), ("DEC_icrs", "outline_DEC")):
            fixed[name] = np.asarray(candidates[column], dtype=float) * u.degree
        fixed["A_world"] = np.asarray(candidates["outline_A"], dtype=float) / 3600.0 * u.degree
        fixed["B_world"] = np.asarray(candidates["outline_B"], dtype=float) / 3600.0 * u.degree
        fixed["angle"] = np.asarray(candidates["outline_angle"], dtype=float) * u.degree

    # Same construction pattern as ifu_seg2d.create_aps_targets's own STEP5
    # (method 2): a separate Table with explicit dtype for the
    # not-yet-classified redshift/class array columns, then hstack -- this
    # is what makes the result vstack-compatible with the real patch_table.
    class_block = Table(
        [[[np.nan] * class_ntop for _ in range(n_new)],
         [[np.nan] * class_ntop for _ in range(n_new)],
         [[np.nan] * class_ntop for _ in range(n_new)],
         [[""] * class_ntop for _ in range(n_new)]],
        names=("Z", "ZERR", "ZWARN", "CLASS"),
        dtype=("float", "float", "float", "U18"),
    )
    new_rows = hstack([fixed, class_block])[list(patch_table.colnames)]
    merged = vstack([patch_table, new_rows], join_type="exact")
    return merged, n_new, n_rejected, merged_ids


# ----------------------------------------------------------------------
# Top-level orchestration
# ----------------------------------------------------------------------

def run_seg3d(
    infiles: list[str],
    headname: str,
    outpath: str,
    *,
    lmin: float | None = None,
    lmax: float | None = None,
    sens_corr: bool = True,
    mask_gaps: bool = True,
    safe_mask_gaps: bool = True,
    tellurics: bool = False,
    vacuum: bool = False,
    arms_ratio: list[float] | None = None,
    crr: bool = False,
    catdir: str | None = None,
    caldir: str | None = None,
    spaxel_weighted_lsf: bool = True,
    threshold: float = 6.0,
    spatial_bin: int = 4,
    sky_mask_min_A: float | None = None,
    continuum_method: str = "median",
    pca_n_components: int = 15,
    pca_niter: int = 2,
    ivar_calibration: str = "per-wave",
    ivar_calib_smooth_A: float = 100.0,
    ivar_cap_factor: float = 3.0,
    spatial_fwhm_arcsec: float = 2.0,
    spectral_fwhm_pix: tuple[float, ...] | None = None,
    pixscale_arcsec: float = 0.5,
    resolvedness_min_frac: float = 0.3,
    max_npix: int = 5000,
    min_npix: int = 3,
    coincidence_min_count: int = 8,
    bright_mask_radius_factor: float = 3.0,
    bright_mask_min_radius: float = 5.0,
    no_bright_mask: bool = False,
    purity_scan_thresholds: list[float] | None = None,
    group_radius_px: float = 0.0,
    group_min_lines: int | None = 2,
    min_exposure_snr: float = MIN_EXPOSURE_SNR,
    star_field=None,
    outline: bool = False,
    verify: aps_ifu_seg3d_verify.VerifyConfig | None = None,
    static_mask: bool = False,
    exclude: np.ndarray | None = None,
    lsf_test: bool = False,
    psf_template: bool = False,
    strict_outside: np.ndarray | None = None,
) -> dict:
    """Run the 3D matched-filter detection on every arm of the field.

    The arms are read once as the joined cube of aps_utils; the search then runs over each arm's wavelength stretch of
    it; lmin / lmax only clip the arms' own ranges (None = the whole arm, arm_ranges).
    The candidates of all arms form one list; a line seen by both arms in their overlap is kept once
    (merge_arm_candidates). Returns a dict (never raises for a "no candidates" result; raises if no arm covers the
    requested range):

      candidates   : list of (Candidate, is_new) pairs, post-veto
      table        : the same, as an Astropy Table (see candidates_to_table: includes group_id / n_group_lines,
                     spatially coincident detections at different wavelengths)
      objects      : sep continuum catalog (on the binned white-light image of all arms)
      wcs          : celestial WCS of the (binned) detection grid
      collapse     : binned white-light image used for the sep pass
      ranges       : (lo, hi) in Angstrom of every arm searched
      bad_waves    : wavelengths flagged instrumental by coincidence_veto
      purity_scan  : list of (threshold, n_pos, n_neg, purity) tuples, all arms together
      group_purity_scan : the same shape for multi-line groups against a combined-S/N threshold
      loudest_neg_event : loudest sign-flipped detection of any arm that passes the exposure test (the loudest
                          voxel, loudest_event_snr, when min_exposure_snr is 0)
      k_global     : measured ivar noise-underestimation factor (median of the arms)
      n_masked_wave, n_bright_masked, spatial_bin, pixscale_arcsec : bookkeeping
      searched     : boolean image on the cube grid, True where a line could be found

    ``static_mask``: the wavelengths of static_exclusions are left out of the search and of every control.
    ``psf_template``: the spatial template is a point source at the header seeing of the exposures seen through a
    fibre (point_source_kernel) in place of the Gaussian of spatial_fwhm_arcsec.
    ``lsf_test``: candidates, sign-flipped detections and purity lists whose peak is narrower than the calibration
    line spread function (one channel fits better, spike_veto) are dropped; needs ``caldir``.
    ``exclude``: boolean image on the cube grid (the seg2d sources), True = not searched; whole spatial bins that
    touch it are left out, fibres there are left out of the verification, and the mask of bright sources of the
    search is then not used. Both write searched.fits (and excluded_waves.txt) into ``outpath``. The spectra
    are not changed.
    ``strict_outside``: boolean image on the cube grid (the seg2d sources) turns the strict accepted list on
    (aps_ifu_seg3d_strict; needs ``verify``): the result has ``accepted`` and places with a single line are left out
    of the candidate and uncertain lists. The search and the sign-flipped table are unchanged.
    """
    if strict_outside is not None and verify is None:
        raise ValueError("seg3d_strict needs the verification on the single exposures (verify)")
    if verify is not None:
        min_exposure_snr = 0        # the exposure score replaces the test without the strongest exposure
        coincidence_min_count = None   # the table of fixed wavelengths replaces the veto on many at one wavelength
    arms = arm_ranges(infiles, lmin, lmax)
    ratios = None if arms_ratio is None else {f: r for f, r in zip(infiles, arms_ratio)}
    print("  arms searched: " + ", ".join(f"{lo:.0f}-{hi:.0f}A" for _, lo, hi in arms))

    scan_thresholds = sorted(set(purity_scan_thresholds or (threshold,) + SCAN_THRESHOLDS))

    cands: list[Candidate] = []
    cands_neg: list[Candidate] = []
    raw_neg: list[Candidate] = []            # sign-flipped detections before any veto, for the loudest event
    arm_lists = []
    bad_waves, k_values, loudest, dwl, arm_widths = [], [], [], [], []
    n_masked_wave = n_rej_npix = 0
    effective_pixscale = pixscale_arcsec
    mode, exclusions = "", [() for _ in arms]
    if static_mask:
        mode = str(fits.getheader(arms[0][0], 0).get("MODE", ""))
        exclusions = static_exclusions(mode, [_native_wave_range(f) for f, _, _ in arms])
    left_out, covered, native_wcs = None, None, None

    # The arms are joined by APSOB (aps_utils), which pairs their spaxels by sky position, combines the overlap and
    # leaves the gap of the high-resolution settings without weight. Each arm's wavelength stretch of that one cube is
    # then searched with the line widths and noise of the arm.
    files = [f for f, _, _ in arms]
    joined = load_wavelength_range(files, min(lo for _, lo, _ in arms), max(hi for _, _, hi in arms),
                                   sens_corr=sens_corr, mask_gaps=mask_gaps, safe_mask_gaps=safe_mask_gaps,
                                   tellurics=tellurics, vacuum=vacuum, crr=crr, catdir=catdir, caldir=caldir,
                                   arms_ratio=None if ratios is None else [ratios[f] for f in files],
                                   spaxel_weighted_lsf=spaxel_weighted_lsf)
    shape, wcs_use = joined.data.shape[1:], WCS(joined.header).celestial
    collapse = joined.collapse
    if spatial_bin > 1:
        effective_pixscale = pixscale_arcsec * spatial_bin
        wcs_use = rebin_wcs(wcs_use, spatial_bin)
        collapse = bin_image_spatial(collapse, spatial_bin)
        print(f"  spatial binning {spatial_bin}x{spatial_bin} ({effective_pixscale}\"/bin)")
    loaded = []                        # the arms' stretches, binned
    for arm, (fname, lo, hi) in enumerate(arms):
        inside = np.flatnonzero((joined.wave >= lo - 1e-3) & (joined.wave <= hi + 1e-3))     # the arm's own range
        part = slice(inside[0], inside[-1] + 1)
        cube = Cube(joined.data[part], joined.ivar[part], joined.header, joined.wave[part], joined.collapse,
                    joined.collapse_ivar, joined.ra, joined.dec,
                    None if joined.fwhm is None else joined.fwhm[part], joined.source)
        print(f"  arm {arm + 1}: shape={cube.data.shape}  wave={cube.wave[0]:.1f}-{cube.wave[-1]:.1f}A")
        good_wave = wavelength_mask(cube.wave, sky_dominated_min_A=sky_mask_min_A, excluded=exclusions[arm])
        n_masked_wave += int((~good_wave).sum())
        cube.ivar = apply_wavelength_mask(cube.ivar, good_wave)
        if covered is None:
            native_wcs, covered = WCS(cube.header).celestial, np.zeros(cube.data.shape[1:], bool)
            if exclude is not None:
                left_out = grow_to_bins(np.asarray(exclude, bool), spatial_bin, covered.shape)
        covered |= (cube.ivar > 0).any(axis=0)
        if left_out is not None:
            cube.ivar = np.where(left_out[None], 0, cube.ivar)
        if spatial_bin > 1:
            cube.data, cube.ivar = bin_cube_spatial(cube.data, cube.ivar, spatial_bin)
        loaded.append((cube, good_wave))

    outline_cube = joined if outline or verify is not None else None    # outlines and stamps: unbinned cube
    del joined, cube

    # continuum sources of the white-light image of all arms, and the mask around them
    sep_bin = max(1, spatial_bin)
    objects = sep_catalog(collapse, bw=max(4, 32 // sep_bin), bh=max(4, 32 // sep_bin),
                           minarea=max(3, 20 // sep_bin ** 2))
    print(f"  {len(objects)} continuum sources from sep (binned grid)")
    bmask, source_mask = None, np.zeros(collapse.shape, dtype=bool)
    n_bright_masked = 0
    if len(objects) > 0:
        source_mask = bright_source_mask(collapse.shape, objects, radius_factor=bright_mask_radius_factor,
                                          min_radius=bright_mask_min_radius)
    if left_out is not None:                    # the exclusion of the seg2d sources replaces this mask
        source_mask = np.zeros(collapse.shape, dtype=bool)
    elif not no_bright_mask and len(objects) > 0:
        bmask = source_mask
        n_bright_masked = int(bmask.sum())
        print(f"  bright-source mask: excluding {n_bright_masked}/{bmask.size} spaxels "
              f"({100 * n_bright_masked / bmask.size:.1f}%) around {len(objects)} continuum sources")

    def nothing_left(arm, cube):                # the exclusion took the whole arm: an answer, not a failure
        print(f"  arm {arm + 1}: nothing left to search outside the excluded area")
        dwl.append(abs(float(cube.wave[1] - cube.wave[0])))
        arm_widths.append([])
        loudest.append(0.0)

    kernel = None
    if psf_template:
        mifu = aps_cube_corrections.ifu_mode(fits.getheader(arms[0][0], 0)) == "MIFU"
        seeing = exposure_seeing([f for f, _, _ in arms])
        fibre = aps_constants.WEAVE_FIBRE_DIAMETER_ARCSEC["MIFU" if mifu else "LIFU"]
        kernel = point_source_kernel(seeing, fibre / 2, pixscale_arcsec, spatial_bin)
        print(f"  point source template: seeing {np.median(seeing):.2f}\" through a {fibre}\" fibre, "
              f"{kernel.shape[0]}x{kernel.shape[0]} bins, {int((kernel > 0.5).sum())} above half of the peak")

    for arm in range(len(loaded)):
        cube, good_wave = loaded[arm]
        loaded[arm] = None
        if left_out is not None and not (cube.ivar > 0).any():
            nothing_left(arm, cube)
            continue
        print(f"  continuum removal: {continuum_method}")
        if continuum_method == "median":
            residual = continuum_subtract_median(cube.data, cube.ivar, abs(float(cube.wave[1] - cube.wave[0])))
        elif continuum_method == "pca":
            residual = continuum_subtract_pca(cube.data, cube.ivar, good_wave,
                                               n_components=pca_n_components, niter=pca_niter)
        elif continuum_method == "robust":
            residual = continuum_subtract_robust(cube.data)
        else:
            residual = continuum_subtract(cube.data)

        spatial_sigma_pix = (spatial_fwhm_arcsec / effective_pixscale) / FWHM_SIGMA
        k_arm = calibrate_ivar_scale(residual, cube.ivar)
        k_values.append(k_arm)
        print(f"  ivar noise-underestimation factor: k={k_arm:.3f} "
              f"(ivar too optimistic by ~{k_arm**2:.1f}x in variance)")
        if ivar_calibration == "per-wave":
            smooth_ch = max(1, int(round(ivar_calib_smooth_A / abs(cube.wave[1] - cube.wave[0]))))
            k_wave = calibrate_ivar_scale_per_wave(residual, cube.ivar, smooth_window=smooth_ch)
            print(f"  per-wavelength k range: {k_wave.min():.2f}-{k_wave.max():.2f}, median {np.median(k_wave):.2f}")
            ivar_calibrated = cube.ivar / k_wave[:, None, None] ** 2
        else:
            ivar_calibrated = cube.ivar / max(k_arm, 1.0) ** 2
        ivar_use = normalize_ivar(ivar_calibrated, cap_factor=ivar_cap_factor)
        if bmask is not None:
            ivar_use = ivar_use * (~bmask)[None, :, :]

        widths = spectral_fwhm_pix or line_template_widths(arms[arm][0], cube.wave, cube.fwhm)
        spectral_sigmas_pix = [f / FWHM_SIGMA for f in widths]
        fwhms = [s * FWHM_SIGMA for s in spectral_sigmas_pix]
        print("  running matched-filter width bank: FWHM " + ", ".join(f"{w:.1f}" for w in widths) + " channels")
        vetoes = dict(resolvedness_min_frac=resolvedness_min_frac, max_npix=max_npix,
                      coincidence_min_count=coincidence_min_count, min_npix=min_npix)
        snr_pos = [matched_filter_snr(residual, ivar_use, spatial_sigma_pix, s, spatial_kernel=kernel)
                   for s in spectral_sigmas_pix]
        searched = np.any([np.any(snr != 0, axis=0) for snr in snr_pos], axis=0)
        if not searched.any() and left_out is not None:
            nothing_left(arm, cube)
            continue
        if not searched.any():
            raise RuntimeError(f"seg3d: arm {arm + 1} ({cube.wave[0]:.0f}-{cube.wave[-1]:.0f} A) has no position "
                               "with half of the search template covered; nothing was searched")
        print(f"  positions searched: {100 * searched.sum() / searched.size:.0f}% of the binned grid")
        # the noise of each template and wavelength layer as measured away from sources
        free = searched & ~source_mask
        if free.sum() < MIN_FREE_SPAXELS:
            free = searched
        noise = [measured_noise(snr, free) for snr in snr_pos]
        print("  measured noise / propagated (median over wavelength, per template): "
              + ", ".join(f"{np.median(n):.2f}" for n in noise))
        for snr, n in zip(snr_pos, noise):
            snr /= np.where(n > 0, n, 1.0)[:, None, None]
        found = bank_candidates_from_cubes(snr_pos, fwhms, cube.wave, threshold)
        found = resolvedness_filter(found, residual, min_frac=resolvedness_min_frac)
        n_pre_npix = len(found)
        found = spatial_extent_veto(found, max_npix=max_npix, min_npix=min_npix)
        n_rej_npix += n_pre_npix - len(found)
        found, bad = coincidence_veto(found, cube.wave, min_count=coincidence_min_count)
        bad_waves.extend(np.asarray(bad, float).tolist())

        snr_neg = [-snr for snr in snr_pos]     # the filter is linear: the filtered sign-flipped cube
        flipped = catalog_at_threshold(snr_neg, fwhms, -residual, cube.wave, threshold, **vetoes)
        arm_lists.append(veto_scan_lists(snr_pos, snr_neg, fwhms, residual, cube.wave, scan_thresholds,
                                          arm=arm, **vetoes))
        if lsf_test:
            if cube.fwhm is None and cube.source is None:
                print("  WARNING: no calibration line spread function (caldir): the narrow-peak test is not made")
            real = lambda cs, sign: spike_veto(cs, residual, ivar_use, lsf_of(cube, max(spatial_bin, 1)),
                                               abs(float(cube.wave[1] - cube.wave[0])), spatial_sigma_pix, sign)
            n_found, n_flipped = len(found), len(flipped)
            found, flipped = real(found, 1.0), real(flipped, -1.0)
            arm_lists[-1] = {t: (real(pos, 1.0), real(neg, -1.0)) for t, (pos, neg) in arm_lists[-1].items()}
            print(f"  narrower than the line spread function: {n_found - len(found)} of {n_found} candidates, "
                  f"{n_flipped - len(flipped)} of {n_flipped} sign-flipped removed")
        for candidate in found + flipped:
            candidate.arm = arm
        cands.extend(found)
        cands_neg.extend(flipped)
        if min_exposure_snr > 0:            # every flipped detection, no veto: the loudest one that passes the test
            raw = bank_candidates_from_cubes(snr_neg, fwhms, cube.wave, threshold)
            if lsf_test:
                raw = real(raw, -1.0)
            for candidate in raw:
                candidate.arm = arm
            raw_neg.extend(raw)
        loudest.append(loudest_event_snr(snr_neg))
        dwl.append(abs(float(cube.wave[1] - cube.wave[0])))
        arm_widths.append([w * dwl[-1] for w in widths])
        del cube, residual, ivar_use, ivar_calibrated, snr_pos, snr_neg

    dwave = max(5.0, 4 * max(dwl))          # one line measured by two arms can peak a few Angstrom apart
    cands = merge_arm_candidates(cands, dwave=dwave)
    cands_neg = merge_arm_candidates(cands_neg, dwave=dwave)
    bad_waves = np.asarray(sorted(bad_waves), float)
    k_global = float(np.median(k_values)) if k_values else 1.0
    n_cosmic = n_unchecked = 0
    loudest_tested = None
    if min_exposure_snr > 0:
        exposure_args = (wcs_use, [fname for fname, _, _ in arms], dwl)
        exposure_kwargs = dict(vacuum=vacuum, pixscale_arcsec=effective_pixscale, loaded={})
        n_unchecked = check_exposures(cands, *exposure_args, **exposure_kwargs)
        n_before = len(cands)
        cands = [c for c in cands if not c.exposure_snr < min_exposure_snr]        # nan (not checked) stays
        n_cosmic = n_before - len(cands)
        print(f"  single exposures: {n_cosmic} candidate(s) removed (below {min_exposure_snr:g} sigma without the "
              f"strongest exposure), {n_unchecked} not checked")
        # every purity compares like with like: both signs take the test the candidates take, and only what could
        # be promoted (checked and passed) is counted
        passed = lambda cs: [c for c in cs if c.exposure_snr >= min_exposure_snr]
        check_copies([c for lists in arm_lists for t in lists for c in lists[t][0]], *exposure_args,
                     **exposure_kwargs)
        check_copies(cands_neg + [c for lists in arm_lists for t in lists for c in lists[t][1]], *exposure_args,
                     sign=-1.0, **exposure_kwargs)
        arm_lists = [{t: (passed(pos), passed(neg)) for t, (pos, neg) in lists.items()} for lists in arm_lists]
        loudest_tested = loudest_passing(raw_neg, min_exposure_snr, threshold, *exposure_args, **exposure_kwargs)
    print(f"  {len(cands)} candidates survive the full veto chain "
          f"({len(bad_waves)} wavelength bins flagged instrumental, "
          f"{n_rej_npix} rejected by the npix floor/ceiling (min={min_npix}, max={max_npix}))")

    flagged = flag_line_only(cands, objects)
    n_new = sum(1 for _, is_new in flagged if is_new)
    print(f"  {n_new}/{len(cands)} have no continuum counterpart")

    purity_scan = post_veto_purity_scan(arm_lists, scan_thresholds, dwave=dwave)
    print("  purity vs threshold: " +
          ", ".join(f"SNR>{t:.0f}:{p:.2f}" for t, _, _, p in purity_scan))

    # the same minimum number of lines the merge asks of a group (2 when the group path is off)
    counted, counted_neg = cands, cands_neg
    if min_exposure_snr > 0:
        counted, counted_neg = passed(cands), passed(cands_neg)
    group_purity_scan = post_veto_group_purity_scan(counted, counted_neg, scan_thresholds,
                                                      radius_px=group_radius_px,
                                                      min_lines=group_min_lines or 2)
    print("  group purity vs combined-S/N threshold: " +
          ", ".join(f"S/N>{t:.0f}:{p:.2f}({n_pos}v{n_neg})"
                     for t, n_pos, n_neg, p in group_purity_scan))

    # Loudest event of the full sign-flipped search (loudest_event_snr: no threshold, no veto), the fallback of
    # merge_into_patch_table's extreme-S/N path
    loudest_neg_event = max(loudest) if loudest_tested is None else loudest_tested
    print(f"  loudest sign-flipped event (full search, no veto, same exposure test): S/N={loudest_neg_event:.2f}")

    checked, flipped_table = None, None
    if verify is not None:
        checked = _verify(cands, cands_neg, [fname for fname, _, _ in arms], dwl, arm_widths, wcs_use, objects,
                          vacuum=vacuum, pixscale_arcsec=effective_pixscale, detection_threshold=threshold,
                          config=verify, exclusions=exclusions if static_mask else None,
                          keep_arms=strict_outside is not None,
                          outside=None if left_out is None else _at_sky(left_out, native_wcs))
        flipped_table = candidates_to_table(flag_line_only(cands_neg, objects), wcs_use,
                                            group_radius_px=group_radius_px, verify=True)
        centre = wcs_use.pixel_to_world((collapse.shape[1] - 1) / 2, (collapse.shape[0] - 1) / 2)
        checked = dict(checked, ra=float(centre.ra.deg), dec=float(centre.dec.deg))
    accepted = None
    if strict_outside is not None:
        accepted = _strict(flagged, cands_neg, [f for f, _, _ in arms], dwl, checked, outline_cube, strict_outside,
                           vacuum=vacuum, wcs=wcs_use)
        flagged, checked = accepted.pop("flagged"), accepted.pop("checked")
    table = candidates_to_table(flagged, wcs_use, group_radius_px=group_radius_px,
                                exposure_test=min_exposure_snr > 0, verify=verify is not None)
    if star_field is not None:                                  # columns added only, no candidate removed
        table = star_field.label_candidates(table)
    if outline:                                                 # columns added only, no candidate removed
        table = add_outlines(table, outline_cube)
    uncertain = stamps = None
    if verify is not None:
        uncertain = table[table["verify_outcome"] == aps_ifu_seg3d_verify.UNCERTAIN]
        stamps = line_stamps(uncertain, outline_cube, arms)

    if len(table) > 0:
        line_only = table[table["no_continuum_counterpart"]]
        multi = np.unique(line_only["group_id"][line_only["n_group_lines"] > 1])
        if len(multi):
            sizes = [int(line_only["n_group_lines"][line_only["group_id"] == g][0]) for g in multi]
            print(f"  {len(multi)} multi-line group(s) among the no-continuum-counterpart "
                  f"candidates (radius={group_radius_px}px), sizes={sizes} -- see group_id/"
                  f"n_group_lines in the candidate table")

    searched = covered.copy()
    if spatial_bin > 1:          # the binning drops the rows and columns past the last whole bin
        searched[covered.shape[0] // spatial_bin * spatial_bin:] = False
        searched[:, covered.shape[1] // spatial_bin * spatial_bin:] = False
    if left_out is not None:
        searched &= ~left_out
    elif bmask is not None:
        full = np.zeros(covered.shape, bool)
        up = np.repeat(np.repeat(bmask, max(spatial_bin, 1), 0), max(spatial_bin, 1), 1)[:covered.shape[0], :covered.shape[1]]
        full[:up.shape[0], :up.shape[1]] = up
        searched &= ~full
    if static_mask or left_out is not None:
        write_searched(outpath, searched, covered, native_wcs, mode, exclusions if static_mask else None,
                       [t for t in (table, flipped_table) if t is not None])

    return dict(
        searched=searched,
        candidates=flagged, table=table, objects=objects, wcs=wcs_use, collapse=collapse,
        ranges=[(lo, hi) for _, lo, hi in arms],
        bad_waves=bad_waves, purity_scan=purity_scan, group_purity_scan=group_purity_scan,
        loudest_neg_event=loudest_neg_event, k_global=k_global,
        n_masked_wave=n_masked_wave, n_bright_masked=n_bright_masked,
        spatial_bin=spatial_bin, pixscale_arcsec=effective_pixscale, group_radius_px=group_radius_px,
        lmin=min(a[1] for a in arms), lmax=max(a[2] for a in arms), headname=headname,
        verification=checked, flipped_table=flipped_table, uncertain_table=uncertain, uncertain_stamps=stamps,
        accepted=accepted,
    )


def _strict(flagged, cands_neg, cube_files, dwl, checked, cube, outside, *, vacuum, wcs) -> dict:
    """The accepted list of aps_ifu_seg3d_strict from a verified run, and the candidate list without the places that
    hold a single line. ``flagged``: (candidate, is_new) of the run; ``cube``: the joined cube."""
    mode = checked["mode"]
    excluded = [r for arm in static_exclusions(mode, [_native_wave_range(f) for f in cube_files]) for r in arm]
    arms = checked["arms"]
    checked = {key: value for key, value in checked.items() if key != "arms"}
    ctx = aps_ifu_seg3d_strict.context(arms, cube_files, mode, outside=outside, excluded_waves=excluded,
                                       flux_error=checked["flux_error"])
    cands = [c for c, _ in flagged]
    records = aps_ifu_seg3d_strict.evaluate(cands + list(cands_neg), [1] * len(cands) + [-1] * len(cands_neg), cube,
                                            ctx, vacuum=vacuum)
    limit = aps_ifu_seg3d_strict.flipped_limit(records, ctx)
    sources = aps_ifu_seg3d_strict.classify(records, ctx, limit)

    def place(c):
        if c.verify and np.isfinite(c.verify.get("ra", np.nan)):
            return c.verify["ra"], c.verify["dec"], c.verify.get("pos_error", 0.0)
        sky = wcs.pixel_to_world(float(c.ix), float(c.iy))
        return float(sky.ra.deg), float(sky.dec.deg), 0.0

    psf = float(np.hypot(ctx["fibre"], ctx["seeing"]))
    keep = aps_ifu_seg3d_strict.with_two_lines([place(c) for c in cands], [c.wave for c in cands],
                                               [c.template_fwhm_pix * dwl[c.arm] for c in cands], psf,
                                               ctx["model"].scale)
    kept = [f for f, k in zip(flagged, keep) if k]
    outcomes = [(c.verify or {}).get("outcome") for c, _ in kept]
    checked = dict(checked, strict=True, n_confirmed=outcomes.count(aps_ifu_seg3d_verify.CONFIRMED),
                   n_uncertain=outcomes.count(aps_ifu_seg3d_verify.UNCERTAIN))
    print(f"  strict list: {len(sources)} accepted source(s), combined S/N above {max(limit, aps_ifu_seg3d_strict.PAIR_SNR_FLOOR):.1f}; "
          f"{len(cands) - len(kept)} candidate(s) with a single line at their place left out of the lists")
    return dict(table=aps_ifu_seg3d_strict.accepted_table(sources), sources=sources, records=records, limit=limit,
                flagged=kept, checked=checked)


def grow_to_bins(mask: np.ndarray, bin_factor: int, shape: tuple) -> np.ndarray:
    """``mask`` (on the cube grid) with every spatial bin of the search that it touches set whole."""
    if mask.shape != shape:
        raise ValueError(f"the exclusion map is {mask.shape}, the cube {shape}")
    if bin_factor <= 1:
        return mask.copy()
    ny, nx = (shape[0] + bin_factor - 1) // bin_factor, (shape[1] + bin_factor - 1) // bin_factor
    pad = np.zeros((ny * bin_factor, nx * bin_factor), bool)
    pad[:shape[0], :shape[1]] = mask
    blocks = pad.reshape(ny, bin_factor, nx, bin_factor).any(axis=(1, 3))
    return np.repeat(np.repeat(blocks, bin_factor, 0), bin_factor, 1)[:shape[0], :shape[1]]


def _at_sky(mask: np.ndarray, wcs: WCS):
    """function (ra, dec) -> is the position set in the image (False outside it)"""
    def at(ra, dec):
        x, y = (np.round(v).astype(int) for v in wcs.world_to_pixel_values(ra, dec))
        inside = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
        return inside & mask[np.clip(y, 0, mask.shape[0] - 1), np.clip(x, 0, mask.shape[1] - 1)]
    return at


def write_searched(outpath, searched, covered, wcs, mode, exclusions, tables) -> None:
    """searched.fits (1 = searched), excluded_waves.txt, and the same facts in the header of the candidate tables."""
    pixel = float(np.abs(wcs.proj_plane_pixel_scales()[0].to_value("arcsec")))
    area, whole = float(searched.sum()) * pixel ** 2, float(covered.sum()) * pixel ** 2
    header = wcs.to_header()
    header["SRCHAREA"] = (round(area, 1), "arcsec2 searched for lines")
    header["DATAAREA"] = (round(whole, 1), "arcsec2 with data")
    os.makedirs(outpath, exist_ok=True)
    fits.PrimaryHDU(searched.astype(np.uint8), header).writeto(os.path.join(outpath, "searched.fits"), overwrite=True)
    if exclusions is not None:
        write_excluded_waves(os.path.join(outpath, "excluded_waves.txt"), mode, exclusions)
    print(f"  searched {area:.0f} of {whole:.0f} arcsec2 with data"
          + ("" if area else ": nothing in this field is searched for lines"))
    for table in tables:
        table.meta["SRCHAREA"], table.meta["DATAAREA"] = round(area, 1), round(whole, 1)
        if exclusions is not None:
            ranges = sorted({(round(r[0], 2), round(r[1], 2)) for arm in exclusions for r in arm})
            for n, (lo, hi) in enumerate(ranges):
                table.meta[f"XW{n:04d}"] = f"{lo:.2f} {hi:.2f}"


def _verify(cands, cands_neg, cube_files, dwl, arm_widths, wcs, objects, *, vacuum, pixscale_arcsec,
            detection_threshold, config, exclusions=None, outside=None, keep_arms=False):
    """Exposure score of the candidates and the sign-flipped detections, the shifted exposures and the outcomes;
    the result of each candidate is set on it. Returns the summary of the field."""
    everything = list(cands) + list(cands_neg)
    def sky(x, y):
        if not len(x):
            return []
        s = wcs.pixel_to_world(np.asarray(x, float), np.asarray(y, float))
        return list(zip(np.atleast_1d(s.ra.deg).tolist(), np.atleast_1d(s.dec.deg).tolist()))
    places = sky([c.ix for c in everything], [c.iy for c in everything])
    waves = [c.wave - float(a2v(np.array([c.wave]))[0] - c.wave) if vacuum else c.wave for c in everything]
    continuum = [(ra, dec, float(np.sqrt(max(a * b, 0.0))) * pixscale_arcsec)
                 for (ra, dec), a, b in zip(sky(objects["x"], objects["y"]), objects["a"], objects["b"])
                 ] if len(objects) else []
    signs = [1] * len(cands) + [-1] * len(cands_neg)
    widths = [c.template_fwhm_pix * dwl[c.arm] for c in everything]
    checked = aps_ifu_seg3d_verify.verify_candidates(everything, places, waves, widths, signs, cube_files,
                                                     continuum, config, arm_widths_A=arm_widths,
                                                     exclusions=exclusions, left_out=outside)
    rows = []
    for c, place, wave, width, sign, result in zip(everything, places, waves, widths, signs, checked["results"]):
        rows.append(dict(sign=sign, wave=wave, width=width, snr=c.snr, ra=result.get("ra", place[0]),
                         dec=result.get("dec", place[1]), pos_error=result.get("pos_error", 0.0),
                         score=result.get("score", np.nan), ts=result.get("ts", np.nan),
                         fixed=result["fixed"], absorption=result.get("absorption", False),
                         second=result.get("second", 0.0), sky=result.get("sky", 1.0)))
    verdicts, summary = aps_ifu_seg3d_verify.judge(
        rows, checked["events"], alpha=config.alpha, n_shifts=config.n_shifts, n_trials=checked["n_trials"],
        windows=checked["windows"],
        high_resolution=checked["high_resolution"], psf=checked["psf"], reach=checked["reach"],
        scale=checked["scale"], detection_threshold=detection_threshold,
        pool=aps_ifu_seg3d_verify.load_pool(config.pool, checked["mode"]), single_line=config.single_line)
    for candidate, result, verdict in zip(everything, checked["results"], verdicts):
        candidate.verify = dict(result, outcome=verdict["outcome"], source=verdict["source"],
                                warning=verdict["warning"], reason=verdict["reason"] or result["reason"])
    summary.update({key: checked[key] for key in ("flux_error", "n_flux_ratios", "mode")}, seed=config.seed)
    if keep_arms:                                       # the exposures as read, for the strict list
        summary["arms"] = checked["arms"]
    at = "none" if summary["threshold"] is None else f"{summary['threshold']:.1f}"
    print(f"  verification: flux error between exposures {summary['flux_error']:.3f} "
          f"({summary['n_flux_ratios']} flux ratios of continuum sources); threshold {at} at "
          f"alpha={config.alpha:g}; {summary['n_confirmed']} confirmed, {summary['n_uncertain']} uncertain"
          + (f"; {summary['n_flipped']} flipped above the threshold, {summary['expected_false']:.2f} expected"
             if summary["threshold"] is not None else ""))
    if summary["warning"]:
        print("  WARNING: more sign-flipped detections pass than expected: the confirmed lines are flagged")
    return summary
