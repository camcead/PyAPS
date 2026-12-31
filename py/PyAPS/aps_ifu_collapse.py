"""White-light image of an IFU cube built by APS, for 2D segmentation.

The CPS collapse (COLLAPSE3) is a plain sum of counts over wavelength: no sensitivity
function, no masks, every channel with the same weight. Here the image is built from the
spectra APSOB delivers (sensitivity function, sky subtraction, gap masks), with both arms:

    image(x) = sum_l w_l v(x,l) f(x,l) / sum_l w_l v(x,l)

f is the flux density, v is 1 where the voxel is valid (ivar > 0), and w_l depends on
wavelength only: channel width over the median variance of the field in that channel
('common', the default). A weight that depended on the voxel's own variance would follow
the source's photon noise and give every spaxel its own bandpass; it is kept as 'voxel'
for comparison, as is 'uniform' (equal weight per Angstrom).

The image is in the units of the input spectra (per fibre beam, as CPS cubes are), with
an error map (diagonal only: neighbouring spaxels are correlated) and a coverage map
(the fraction of the total channel weight that is valid in each spaxel).
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import json
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy import ndimage

from PyAPS import aps_constants, aps_cube_corrections, aps_ifu_spaxel_contrib, aps_ifu_threads

WEIGHTINGS = ("common", "voxel", "uniform")
DEFAULT_MIN_COVERAGE = 0.5
DETECTION_SMOOTH = 0.5      # arcsec, Gaussian sigma of the detection image of scaled exposures
_CPS_COLLAPSE_EXT = 6   # collapsed image of the CPS cube
_SAMPLE_SPAXELS = 2000  # spaxels used for the median variance of each channel
_CHUNK = 2048
FULL_COVERAGE_FILL = 0.9   # footprint / filled footprint; below it the cube is a fibre lattice
MAX_HOLE_FRACTION = 0.1   # more of the field unobserved than this: no seg3d, seg2d on the interpolated image
EDGE_ARCSEC = 3.0         # gaps this close to the outline are its ragged edge, not holes inside the field
SIZE_BAND = (5500.0, 7000.0)  # A; image for isophotal sizes (mean flux per Angstrom)


class WhiteImage(NamedTuple):
    image: np.ndarray     # NaN where coverage < min_coverage
    error: np.ndarray
    coverage: np.ndarray  # 0..1


def _valid(flux, ivar):
    return np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)


def channel_weights(flux: np.ndarray, ivar: np.ndarray, wave: np.ndarray,
                    weighting: str) -> tuple[np.ndarray, np.ndarray]:
    """(w, present) for one arm; flux and ivar are (nspaxel, nwave). `present` is the common
    weight (used for coverage whatever the weighting); w is the common or the uniform weight."""
    dlam = np.abs(np.gradient(np.asarray(wave, dtype=np.float64)))
    has_data = np.flatnonzero(_valid(flux, ivar).any(axis=1))
    if has_data.size == 0:
        zero = np.zeros(len(wave))
        return zero, zero
    step = max(1, has_data.size // _SAMPLE_SPAXELS)
    pick = has_data[::step]
    f, iv = flux[pick], ivar[pick]
    var = np.full(f.shape, np.nan)
    ok = _valid(f, iv)
    var[ok] = 1.0 / iv[ok]
    used = ok.any(axis=0)
    med = np.full(len(wave), np.nan)
    med[used] = np.nanmedian(var[:, used], axis=0)
    good = np.isfinite(med) & (med > 0)
    common = np.zeros(len(wave))
    common[good] = dlam[good] / med[good]
    if weighting == "uniform":
        return np.where(good, dlam, 0.0), common
    return common, common


def collapse_spectra(arms, weighting: str = "common",
                     min_coverage: float = DEFAULT_MIN_COVERAGE, shape=None) -> WhiteImage:
    """Collapse spectra to one value per spaxel.

    arms: list of (wave, flux, ivar), flux and ivar (nspaxel, nwave), the same spaxels in every
    arm. Returns 1-D arrays of length nspaxel. `shape(wave)` multiplies the weights (a source spectrum or a band),
    the coverage stays that of the whole range."""
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}, not {weighting!r}")
    nspax = arms[0][1].shape[0]
    num = np.zeros(nspax)
    den = np.zeros(nspax)
    var = np.zeros(nspax)
    cov = np.zeros(nspax)
    total = 0.0
    for wave, flux, ivar in arms:
        if flux.shape != ivar.shape or flux.shape != (nspax, len(wave)):
            raise ValueError("every arm needs (nspaxel, nwave) flux and ivar for the same spaxels")
        w, present = channel_weights(flux, ivar, wave, weighting)
        total += present.sum()
        if shape is not None:
            w = w * np.asarray(shape(np.asarray(wave, dtype=np.float64)), dtype=np.float64)
        dlam = np.abs(np.gradient(np.asarray(wave, dtype=np.float64)))

        def add(i):
            f = np.asarray(flux[i:i + _CHUNK], dtype=np.float64)
            iv = np.asarray(ivar[i:i + _CHUNK], dtype=np.float64)
            ok = _valid(f, iv)
            f = np.where(ok, f, 0.0)
            s2 = np.divide(1.0, iv, out=np.zeros_like(iv), where=ok)
            if weighting == "voxel":
                wv = np.where(ok & (present > 0), dlam * iv, 0.0)
            else:
                wv = np.where(ok, w, 0.0)
            num[i:i + _CHUNK] += (wv * f).sum(axis=1)
            den[i:i + _CHUNK] += wv.sum(axis=1)
            var[i:i + _CHUNK] += (wv * wv * s2).sum(axis=1)
            cov[i:i + _CHUNK] += (ok * present).sum(axis=1)

        aps_ifu_threads.run(add, range(0, nspax, _CHUNK))
    coverage = cov / total if total > 0 else cov
    good = (den > 0) & (coverage >= min_coverage)
    image = np.full(nspax, np.nan)
    error = np.full(nspax, np.nan)
    image[good] = num[good] / den[good]
    error[good] = np.sqrt(var[good]) / den[good]
    return WhiteImage(image, error, coverage)


def collapse_view(arms, view=(None, None)):
    """WhiteImage of `view` = (shape, arm): `shape` as in collapse_spectra (None: none), arm None (all arms), 0 (the
    bluest one) or 1 (the next). The image of an arm that is not there is all NaN."""
    shape, arm = view
    if arm is not None:
        ordered = sorted(arms, key=lambda a: a[0][0])
        if arm >= len(ordered):
            nothing = np.full(arms[0][1].shape[0], np.nan)
            return WhiteImage(nothing, nothing, np.zeros(nothing.size))
        arms = [ordered[arm]]
    return collapse_spectra(arms, shape=shape)


def band_image(arms, band=SIZE_BAND, min_coverage: float = DEFAULT_MIN_COVERAGE):
    """WhiteImage of one wavelength band (equal weight per Angstrom), or None when no arm covers it."""
    cut = []
    for wave, flux, ivar in arms:
        inside = (np.asarray(wave) >= band[0]) & (np.asarray(wave) <= band[1])
        if inside.sum() > 1:
            cut.append((np.asarray(wave)[inside], flux[:, inside], ivar[:, inside]))
    return collapse_spectra(cut, weighting="uniform", min_coverage=min_coverage) if cut else None


def to_grid(values: np.ndarray, aps_ids: np.ndarray, shape: tuple[int, int], fill=np.nan) -> np.ndarray:
    """Per-spaxel values to an (ny, nx) image; IFU cubes number spaxels APS_ID = 1 + iy*nx + ix."""
    ny, nx = shape
    out = np.full(ny * nx, fill, dtype=np.float64)
    out[np.asarray(aps_ids, dtype=int) - 1] = values
    return out.reshape(ny, nx)


def load_arms(infiles, *, sens_corr=True, mask_gaps=True, safe_mask_gaps=True, tellurics=False,
              vacuum=False, arms_ratio=None, crr=False, fibres=False, skysub=True, pair="TARG", wlranges=None):
    """(arms, aps_ids) through aps_utils.APSOB: the range `wlranges` of every file (None: all of it), sky
    subtracted, arms kept apart and their inverse variances not rescaled against each other.

    The flux is per fibre beam, as CPS cubes store it: APSOB hands cube spaxels over as flux per spaxel
    (aps_cube_corrections), and the factor it applied (or the APSFSCAL card of a file written by APS) is
    divided out again. The surface-brightness level, the depth and the single exposures are in that unit.

    skysub=False gives the calibrated spectra before the sky subtraction of L1.

    With fibres=True (single-exposure files) also (ra, dec, targuse) of each spectrum, as APSOB read them
    (TARGRA/TARGDEC), or with pair="FIBRE" at FIBRERA/FIBREDEC: what places fibres on a cube passes
    aps_ifu_positions.cube_pair of the cube. The APS id is not the fibre number there, so positions must not
    be looked up by id."""
    from PyAPS.aps_utils import APSOB

    targs = APSOB(list(infiles), sens_corr=sens_corr, mask_gaps=mask_gaps, safe_mask_gaps=safe_mask_gaps,
                  tellurics=tellurics, vacuum=vacuum, arms_ratio=arms_ratio, crr=crr, skysub=skysub, wlranges=wlranges,
                  join_arms=False, normalize_ivar=False, collapse=False)
    targets = targs.data()
    if not targets:
        raise ValueError(f"APSOB returned no spectra for {list(infiles)}")
    aps_ids = np.array([t.id for t in targets], dtype=int)
    arms = []
    for k in range(len(targets[0].spectra)):
        wave = np.asarray(targets[0].spectra[k].wave, dtype=np.float64)
        flux = np.empty((len(targets), len(wave)), dtype=np.float32)
        ivar = np.empty_like(flux)

        def copy(rows):
            for i in range(rows.start, rows.stop):
                flux[i] = targets[i].spectra[k].flux
                ivar[i] = targets[i].spectra[k].ivar

        aps_ifu_threads.run(copy, aps_ifu_threads.parts(len(targets)))
        scale = _flux_scale(targs, infiles, k)
        if scale != 1.0:
            flux /= scale
            ivar *= scale * scale
        arms.append((wave, flux, ivar))
    if fibres:
        ra = np.array([t.targra for t in targets], dtype=float)
        dec = np.array([t.targdec for t in targets], dtype=float)
        if pair == "FIBRE":
            moved_ra, moved_dec, _nspec = aps_ifu_spaxel_contrib.match_fibres(list(infiles), ra, dec)
            ra = np.where(np.isfinite(moved_ra), moved_ra, ra)
            dec = np.where(np.isfinite(moved_dec), moved_dec, dec)
        return arms, aps_ids, (ra, dec, np.array([str(t.targuse).strip().upper() for t in targets]))
    return arms, aps_ids


def _arm_name(path) -> str:
    """the arm of a file: its CAMERA card without the CCD number (WEAVEBLUE, WEAVERED), else the file name"""
    try:
        return str(fits.getheader(path, 0)["CAMERA"]).strip().upper()
    except (OSError, KeyError):
        return str(path)


def flags_for(files, infiles, apsob_flags) -> dict:
    """`apsob_flags` of the cubes `infiles`, for reading other `files` of the same arms (the single exposures behind
    them): what is given per file (arms_ratio and wlranges, one value per cube) becomes one per file, that of its arm."""
    out = dict(apsob_flags)
    for name in ("arms_ratio", "wlranges"):
        values = apsob_flags.get(name)
        if values is None:
            continue
        if len(values) != len(infiles):
            raise ValueError(f"{name} has {len(values)} values for {len(infiles)} files")
        known = {_arm_name(path): value for path, value in zip(infiles, values)}
        missing = [str(path) for path in files if _arm_name(path) not in known]
        if missing:
            raise ValueError(f"no {name} for the arm of {missing}")
        out[name] = [float(v) if name == "arms_ratio" else v for v in (known[_arm_name(path)] for path in files)]
    return out


def arm_ends(infiles) -> list:
    """(first, last) wavelength of every file, whatever range of it is read. The line searches leave out a margin at the
    ends of an arm; it is counted from here, so that a configured range which is narrower is not cut a second time."""
    out = []
    for path in infiles:
        header = fits.getheader(path, 1)
        k = "3" if int(header["NAXIS"]) == 3 else "1"
        first, step = float(header["CRVAL" + k]), float(header.get(f"CD{k}_{k}", header.get("CDELT" + k)))
        out.append((first, first + (int(header["NAXIS" + k]) - 1) * step))
    return out


def _flux_scale(targs, infiles, k: int) -> float:
    """Factor on the flux of the k-th file's spaxels: the one APSOB applied, else the APSFSCAL card of a file
    whose flux APS had already scaled, else 1 (single exposures, mIFU without a cube, switched off)."""
    applied = targs.cube_flux_factor()
    if k in applied:
        return float(applied[k])
    path = Path(str(infiles[k]))
    if path.is_file():
        for ext in (1, 0):
            card = fits.getheader(path, ext).get("APSFSCAL")
            if card:
                return float(card)
    return 1.0


def _observed_and_outline(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(spaxels with data, filled outline of the footprint). A gap between fibres is inside the outline, without data."""
    data = np.isfinite(image) & (image != 0)
    if not data.any():
        return data, data
    closed = ndimage.binary_closing(np.pad(data, 6), iterations=3)
    solid = ndimage.binary_fill_holes(closed)[6:-6, 6:-6]
    return data, solid | data


def footprint_fill(image: np.ndarray) -> float:
    """Fraction of the filled outline of the footprint that has data. About 1 for dithered cubes,
    about 0.55 for undithered ones, where the gaps between fibres stay empty."""
    data, outline = _observed_and_outline(image)
    return float(data.sum() / max(outline.sum(), 1))


def _is_lifu(f) -> bool:
    try:
        return aps_cube_corrections.ifu_mode(fits.getheader(f, 0)) == "LIFU"
    except OSError:
        return False


def hole_fraction(infiles) -> float:
    """Largest share of the field never observed, over the LIFU cubes of `infiles` (0 for other modes). A file that
    cannot be opened is left to the step that reads it, which reports it. A LIFU cube whose collapsed image cannot be
    measured counts as all holes."""
    worst = 0.0
    for f in infiles:
        if not _is_lifu(f):
            continue
        try:
            image = np.asarray(fits.getdata(f, _CPS_COLLAPSE_EXT), dtype=float)
            worst = max(worst, 1.0 - footprint_fill(image))
        except Exception as err:
            print(f"WARNING: cannot measure the holes of {Path(f).name}: {type(err).__name__}: {err}")
            return 1.0
    return worst


def interpolate_gaps(image: np.ndarray, sigma_px: float) -> np.ndarray:
    """Smooth image without gaps: every spaxel inside the outline is the Gaussian-weighted mean of the observed
    spaxels round it. NaN outside the outline."""
    data, outline = _observed_and_outline(image)
    weight = ndimage.gaussian_filter(data.astype(float), sigma_px, mode="constant")
    total = ndimage.gaussian_filter(np.where(data, image, 0.0).astype(float), sigma_px, mode="constant")
    good = outline & (weight > 1e-3)
    return np.where(good, total / np.where(good, weight, 1.0), np.nan)


def interpolate_white(whitefile, maps_file) -> None:
    """Replace the white image of a cube with holes (and its error and size-band images) by the interpolated ones.
    The error is the weighted mean of the errors: neighbouring values are correlated, so it is not reduced."""
    header = fits.getheader(whitefile)
    pix = float(np.mean(proj_plane_pixel_scales(WCS(header)))) * 3600.0
    sigma = aps_constants.WEAVE_FIBRE_DIAMETER_ARCSEC["LIFU"] / 2.355 / pix
    with fits.open(whitefile, mode="update") as hdul:
        hdul[0].data = interpolate_gaps(np.asarray(hdul[0].data, float), sigma).astype(np.float32)
        hdul[0].header["APSINTRP"] = (True, "gaps interpolated: smooth image, not for flux")
    with fits.open(maps_file, mode="update") as hdul:
        for name in ("ERROR", "SIZEBAND"):
            if name in hdul:
                hdul[name].data = interpolate_gaps(np.asarray(hdul[name].data, float), sigma).astype(np.float32)


def near_hole(infiles, ra, dec) -> np.ndarray:
    """True for the positions within one beam (fibre and seeing) of a spot inside the field that was never observed."""
    ra, dec = np.atleast_1d(np.asarray(ra, float)), np.atleast_1d(np.asarray(dec, float))
    out = np.zeros(ra.shape, bool)
    for f in infiles:
        if not _is_lifu(f):
            continue
        head = fits.getheader(f, 0)
        wcs = WCS(aps_cube_corrections.file_header(f, _CPS_COLLAPSE_EXT)).celestial
        pix = float(np.mean(proj_plane_pixel_scales(wcs))) * 3600.0
        data, outline = _observed_and_outline(np.asarray(fits.getdata(f, _CPS_COLLAPSE_EXT), float))
        inner = ndimage.binary_erosion(outline, iterations=max(int(round(EDGE_ARCSEC / pix)), 1))
        holes = inner & ~data
        if not holes.any():
            continue
        distance = ndimage.distance_transform_edt(~holes) * pix
        seeing = [float(head[k]) for k in ("AGXSEE", "AGYSEE") if 0 < float(head.get(k) or 0) < 10]
        beam = np.hypot(aps_constants.WEAVE_FIBRE_DIAMETER_ARCSEC["LIFU"], np.mean(seeing) if seeing else 1.0)
        x, y = wcs.all_world2pix(ra, dec, 0)
        ix, iy = np.round(x).astype(int), np.round(y).astype(int)
        inside = (ix >= 0) & (iy >= 0) & (ix < distance.shape[1]) & (iy < distance.shape[0])
        out[inside] |= distance[iy[inside], ix[inside]] <= beam
    return out


def cube_grid(infiles) -> tuple[tuple[int, int], fits.Header]:
    """((ny, nx), celestial header) of the cube whose grid numbers the spaxels (aps_cube_corrections.reference_cube);
    the other arms must lie on the same pixel lattice and may differ in extent. The position is the one APSOB gives
    the spaxels (aps_cube_corrections.file_header); APSWCSFX is kept in the header returned."""
    reference = aps_cube_corrections.reference_cube(infiles)
    for f in infiles:
        if f != reference:
            aps_cube_corrections.grid_shift(reference, f)
    header = aps_cube_corrections.file_header(reference, _CPS_COLLAPSE_EXT)
    out = WCS(header).celestial.to_header()
    if header.get("APSWCSFX"):          # to_header drops it; without it the grid would be moved again
        out["APSWCSFX"] = (True, "CRPIX moved by APS for the CPS light offset")
    for key in ("APSPMFIX", "APSPMDE", "APSPMDN"):     # likewise: the grid would be shifted again
        if key in header:
            out[key] = (header[key], header.comments[key])
    return (header["NAXIS2"], header["NAXIS1"]), out


def write_white(white: WhiteImage, aps_ids, shape, header: fits.Header, outfile, maps_file,
                weighting: str, min_coverage: float, band: WhiteImage | None = None) -> None:
    hdr = header.copy()
    hdr["APSWHITE"] = ("APS", "white image built by APS from calibrated spectra")
    hdr["APSCOLW"] = (weighting, "wavelength weighting of the collapse")
    hdr["APSCOLMC"] = (float(min_coverage), "blank below this coverage")
    hdr["BUNIT"] = ("1e-18 erg/(s cm2 A)", "mean flux density per fibre beam")
    fits.writeto(outfile, to_grid(white.image, aps_ids, shape).astype(np.float32), hdr, overwrite=True)
    hdus = [fits.PrimaryHDU(),
            fits.ImageHDU(to_grid(white.error, aps_ids, shape).astype(np.float32), hdr, name="ERROR"),
            fits.ImageHDU(to_grid(white.coverage, aps_ids, shape, fill=0.0).astype(np.float32),
                          header, name="COVERAGE")]
    if band is not None:
        hdus.append(fits.ImageHDU(to_grid(band.image, aps_ids, shape).astype(np.float32), hdr, name="SIZEBAND"))
    fits.HDUList(hdus).writeto(maps_file, overwrite=True)


def write_detection(infiles, headname, outpath, arms, aps_ids, shape, header, weighting, min_coverage,
                    apsob_flags, smooth=DETECTION_SMOOTH):
    """<headname>_white_det.fits, for DETECTION ONLY: the white image from the exposures brought to one level
    (aps_ifu_expscale), then smoothed with a Gaussian of `smooth` arcsec. Written only where a factor applies; the
    white image and the spectra are not changed. <headname>_expscale.json records the gains either way.
    Returns the path or None."""
    from PyAPS import aps_ifu_expscale

    outfile = Path(outpath) / f"{headname}_white_det.fits"
    outfile.unlink(missing_ok=True)
    result = aps_ifu_expscale.exposure_scale(infiles, **apsob_flags)
    record = {key: result[key] for key in ("gain", "error", "applied", "note", "weights")}
    (Path(outpath) / f"{headname}_expscale.json").write_text(json.dumps(record))
    if not any(any(a) for a in result["applied"]):
        return None
    ordered = sorted(range(len(arms)), key=lambda k: arms[k][0][0])
    if len(ordered) != len(result["factor"]):
        print("WARNING: exposure scale: %d arms read, %d factors; not used" % (len(ordered), len(result["factor"])))
        return None
    scaled = list(arms)
    for factor, k in zip(result["factor"], ordered):
        wave, flux, ivar = arms[k]
        f = factor.ravel()[np.asarray(aps_ids, dtype=int) - 1].astype(np.float32)[:, None]
        scaled[k] = (wave, flux * f, ivar / f ** 2)
    image = to_grid(collapse_spectra(scaled, weighting=weighting, min_coverage=min_coverage).image, aps_ids, shape)
    pixel = float(np.sqrt(abs(np.linalg.det(WCS(header).celestial.pixel_scale_matrix)))) * 3600.0
    good = np.isfinite(image) & (image != 0)
    total = ndimage.gaussian_filter(np.where(good, image, 0.0), smooth / pixel)
    weight = ndimage.gaussian_filter(good.astype(float), smooth / pixel)
    image = np.where(good, total / np.maximum(weight, 1e-6), image)
    hdr = header.copy()
    hdr["APSDET"] = (True, "detection only: exposures scaled and smoothed")
    hdr["APSDETW"] = (result["weights"], "CPS overlap weights used: old or fixed")
    hdr["APSDETSM"] = (float(smooth), "arcsec, Gaussian sigma of the smoothing")
    for k, (gain, applied) in enumerate(zip(result["gain"], result["applied"])):
        for e, (g, used) in enumerate(zip(gain, applied)):
            hdr[f"APSG{k}E{e}"] = (round(g if used else 1.0, 4), f"gain used, arm {k} exposure {e}")
    fits.writeto(outfile, image.astype(np.float32), hdr, overwrite=True)
    print(f"APS detection image: exposures scaled and smoothed -> {outfile}")
    return str(outfile)


def build_white(infiles, headname, outpath, *, weighting: str = "common",
                min_coverage: float = DEFAULT_MIN_COVERAGE,
                interpolate: bool = False, exposure_scale: bool = False, **apsob_flags) -> str:
    """Build <headname>_white.fits (and <headname>_white_maps.fits) from the cube files.
    Returns the path of the image."""
    shape, header = cube_grid(infiles)
    arms, aps_ids = load_arms(infiles, **apsob_flags)
    white = collapse_spectra(arms, weighting=weighting, min_coverage=min_coverage)
    outfile = Path(outpath) / f"{headname}_white.fits"
    maps_file = Path(outpath) / f"{headname}_white_maps.fits"
    write_white(white, aps_ids, shape, header, outfile, maps_file, weighting, min_coverage,
                band=band_image(arms, min_coverage=min_coverage))
    if interpolate:
        interpolate_white(outfile, maps_file)
    elif exposure_scale:        # a field with holes keeps its interpolated image
        try:
            write_detection(infiles, headname, outpath, arms, aps_ids, shape, header, weighting, min_coverage,
                            apsob_flags)
        except Exception as err:        # the detection then runs on the white image, as without the setting
            print("WARNING: exposure scale failed, not used: %s: %s" % (type(err).__name__, err))
    ranges = ", ".join(f"{w[0]:.0f}-{w[-1]:.0f}" for w, _f, _i in arms)
    print(f"APS white image: {len(arms)} arm(s) [{ranges}] A, weighting={weighting}, "
          f"{int(np.isfinite(white.image).sum())} of {shape[0] * shape[1]} pixels filled -> {outfile}")
    return str(outfile)
