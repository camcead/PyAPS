"""Corrections APS applies to WEAVE L1 IFU stackcubes when it reads them.

The L1 files are never changed. Two properties of the cubes made by CPS (``weave_cube``), and one of some
observations, are handled here:

1. **Flux scale.** A cube spaxel holds the weighted mean of the fibres that overlap it, i.e. flux per *fibre*
   area, not the flux falling on the spaxel. Adding spaxels as they are counts the light once per spaxel inside
   each fibre footprint (21.24 times for LIFU, 0.5" spaxels and 2.6" fibres). :func:`cube_flux_scale` gives the
   factor spaxel area / fibre area that turns a spaxel into flux per spaxel.
2. **Position.** The overlap weights of ``weave_cube`` place the light of a fibre about (+0.87, +0.71) pixel
   from the position its own WCS gives (LIFU geometry). :func:`cube_wcs` and :func:`corrected_header` move the
   WCS reference pixel by that amount.

3. **Proper motion of the target.** On some observations the telescope did not apply the target's proper motion
   correctly, so FIBRERA / FIBREDEC of the single exposures, and the cube coordinates made from them, are off by
   one common shift. For a fibre without a proper motion in FIBTABLE, TARGRA / TARGDEC is where it should have
   been; :func:`position_shift` takes the median difference per exposure and moves the cube WCS by it, when all
   exposures agree within :data:`PM_SPREAD_ARCSEC` and the shift is larger than :data:`PM_MIN_ARCSEC`. It needs
   the single exposures beside the cube; without them nothing is changed and the log says so. LIFU only.

The first two can be switched off, for data from a CPS that has changed: by the environment variables
``APS_CUBE_FLUX_SCALE=0`` and ``APS_CUBE_WCS_FIX=0``, or by adding the CPS version (header ``CASUVERS``) from
which it is fixed to :data:`CPS_FIXED_VERSIONS`. The third is switched off by ``APS_CUBE_PM_FIX=0``. A cube whose
header carries ``APSWCSFX`` (offset) or ``APSPMFIX`` (shift) already has that correction.
"""
import functools
import os

import numpy as np
from astropy import wcs as astropy_wcs
from astropy.io import fits
from scipy import sparse

from PyAPS import aps_constants

#: modes of APS whose spaxels come from a CPS cube
CUBE_MODES = ("IFU", "LIFU", "MIFU")

#: pixels added to (CRPIX1, CRPIX2). LIFU only: mIFU uses another fibre radius and has no cube to check against.
WCS_OFFSET = {"LIFU": (0.87, 0.71)}

#: CPS versions (header CASUVERS) that already carry a fix, per correction. Empty today: list a version
#: here when CASU releases it.
#:   flux      spaxels already hold flux per spaxel
#:   wcs       light placed where the WCS says
#:   variance  cube variance formed with squared overlap weights, sum(f^2 v)/sum(f)^2
CPS_FIXED_VERSIONS = {"flux": [], "wcs": [], "variance": []}


def _switched_off(name):
    return os.environ.get(name, "").strip().lower() in ("0", "false", "off", "no")


def _fixed_by_cps(what, primary_header):
    if primary_header is None:
        return False
    have = str(primary_header.get("CASUVERS", "")).strip()
    return bool(have) and have in [str(v).strip() for v in CPS_FIXED_VERSIONS.get(what, [])]


def ifu_mode(primary_header, mode=None):
    """'LIFU' or 'MIFU' from the primary header of a cube (falls back to ``mode``)."""
    for key in ("OBSMODE", "FPMODE"):
        value = str((primary_header or {}).get(key, "")).upper().replace(" ", "")
        if value in ("LIFU", "MIFU"):
            return value
    value = str(mode or "").upper()
    return value if value in ("LIFU", "MIFU") else None


def spaxel_area_arcsec2(header):
    """sky area of one spaxel from the cube header"""
    scales = astropy_wcs.utils.proj_plane_pixel_scales(astropy_wcs.WCS(header).celestial)
    return float(abs(scales[0] * scales[1])) * 3600.0 ** 2


def cube_flux_scale(header, primary_header, mode=None):
    """Factor that turns a CPS spaxel value (flux per fibre area) into flux per spaxel.

    1.0 when the mode is not known to be a CPS cube, or the correction is switched off.
    """
    if header.get("APSFSCAL") or (primary_header or {}).get("APSFSCAL"):
        return 1.0      # the file was written by APS from spaxels that are already scaled
    instrument = ifu_mode(primary_header, mode)
    diameter = aps_constants.WEAVE_FIBRE_DIAMETER_ARCSEC.get(instrument)
    if diameter is None or _switched_off("APS_CUBE_FLUX_SCALE") or _fixed_by_cps("flux", primary_header):
        return 1.0
    return spaxel_area_arcsec2(header) / (np.pi * (diameter / 2.0) ** 2)


def wcs_offset(header, primary_header, mode=None, cube_path=None):
    """(dx, dy) pixels to add to CRPIX; (0, 0) when nothing is to be done."""
    none = (0.0, 0.0)
    if _switched_off("APS_CUBE_WCS_FIX") or _fixed_by_cps("wcs", primary_header):
        return none
    if header.get("APSWCSFX") or (primary_header or {}).get("APSWCSFX"):
        return none
    offset = WCS_OFFSET.get(ifu_mode(primary_header, mode), none)
    if offset != none and cube_path and cps_weights_choice(cube_path=cube_path) == "fixed":
        return none             # a cube of the fixed CPS places the light where its WCS says
    return offset


#: the proper-motion shift is applied when it is larger than this and the exposures agree to this (arcsec)
PM_MIN_ARCSEC = 0.5
PM_SPREAD_ARCSEC = 0.5
PM_MIN_FIBRES = 20      # without a proper motion, in one exposure


def _exposure_shift(path):
    """(dRA, dDec) in degrees of coordinate: median TARG - FIBRE over the fibres without a proper motion."""
    table = fits.getdata(path, "FIBTABLE")
    target_ra, target_dec, ra, dec = (np.asarray(table[n], float)
                                      for n in ("TARGRA", "TARGDEC", "FIBRERA", "FIBREDEC"))
    moving = np.zeros(len(ra), bool)
    for name in ("TARGPMRA", "TARGPMDEC"):
        moving |= np.nan_to_num(np.asarray(table[name], float)) != 0
    use = ~moving
    for value in (target_ra, target_dec, ra, dec):
        use &= np.isfinite(value)
    use &= ((target_ra != 0) | (target_dec != 0)) & ((ra != 0) | (dec != 0))
    if use.sum() < PM_MIN_FIBRES:
        raise ValueError(f"{os.path.basename(path)} has only {use.sum()} fibres to measure it with")
    d_ra = (target_ra[use] - ra[use] + 180.0) % 360.0 - 180.0
    return float(np.median(d_ra)), float(np.median(target_dec[use] - dec[use]))


@functools.lru_cache(maxsize=256)
def _measured_shift(cube_path):
    """(dRA, dDec) in degrees to add to the cube's celestial WCS; (0, 0) when nothing is to be done. Cached, so
    that the log says it once per cube."""
    from PyAPS.aps_ifu_spaxel_contrib import resolve_single_exposure_files

    none = (0.0, 0.0)
    name = os.path.basename(cube_path)
    try:
        primary = fits.getheader(cube_path, 0)
        expected = sum(1 for key in primary
                       if key.startswith("PROV") and key != "PROV0000" and str(primary[key]).strip())
        if not expected:
            return none         # not a file CPS built from exposures
        singles = resolve_single_exposure_files(cube_path)
        if len(singles) < expected:
            print(f"WARNING: proper-motion position check of {name}: single exposures missing "
                  f"({len(singles)} of {expected}); position not changed")
            return none
        shifts = np.array([_exposure_shift(path) for path in singles])
        d_dec = float(shifts[:, 1].mean())
        d_ra = float(shifts[:, 0].mean())
        cos_dec = np.cos(np.radians(float(fits.getheader(cube_path, 1)["CRVAL2"])))
    except (OSError, KeyError, ValueError) as err:
        print(f"WARNING: proper-motion position check of {name} not possible ({err}); position not changed")
        return none
    sky = shifts * [3600.0 * cos_dec, 3600.0]
    spread = max(float(np.hypot(*(a - b))) for a in sky for b in sky)
    size = float(np.hypot(d_ra * cos_dec, d_dec)) * 3600.0
    if spread > PM_SPREAD_ARCSEC:
        print(f"WARNING: {name}: the exposures differ by {spread:.1f} arcsec in target minus fibre position "
              "(more than a proper-motion error explains); position not changed")
        return none
    if size <= PM_MIN_ARCSEC:
        return none
    print(f"APS: {name}: cube position moved by {d_ra * cos_dec * 3600:+.2f}, {d_dec * 3600:+.2f} arcsec (E, N): "
          "the telescope did not apply the target's proper motion")
    return d_ra, d_dec


def position_shift(cube_path, primary_header=None, mode=None):
    """(dRA, dDec) in degrees to add to CRVAL1, CRVAL2 of a LIFU cube (see the module text, point 3)."""
    if cube_path is None or _switched_off("APS_CUBE_PM_FIX"):
        return 0.0, 0.0
    primary = primary_header if primary_header is not None else fits.getheader(cube_path, 0)
    if primary.get("APSPMFIX") or ifu_mode(primary, mode) != "LIFU":
        return 0.0, 0.0
    return _measured_shift(os.path.realpath(cube_path))


def corrected_header(header, primary_header, mode=None, cube_path=None):
    """A copy of a cube (or collapsed image) header with the CPS position offset applied to CRPIX and, when
    `cube_path` (the cube the header is from) is given, the proper-motion shift applied to CRVAL."""
    out = header.copy()
    dx, dy = wcs_offset(header, primary_header, mode, cube_path)
    if (dx or dy) and "CRPIX1" in out:
        out["CRPIX1"] = out["CRPIX1"] + dx
        out["CRPIX2"] = out["CRPIX2"] + dy
        out["APSWCSFX"] = (True, "CRPIX moved by APS for the CPS light offset")
    if cube_path is not None and "CRVAL1" in out and not out.get("APSPMFIX"):
        d_ra, d_dec = position_shift(cube_path, primary_header, mode)
        if d_ra or d_dec:
            cos_dec = np.cos(np.radians(float(out["CRVAL2"])))
            out["CRVAL1"] = (out["CRVAL1"] + d_ra) % 360.0
            out["CRVAL2"] = out["CRVAL2"] + d_dec
            out["APSPMFIX"] = (True, "CRVAL moved by APS: target proper motion")
            out["APSPMDE"] = (round(float(d_ra * cos_dec * 3600.0), 3), "arcsec moved east")
            out["APSPMDN"] = (round(float(d_dec * 3600.0), 3), "arcsec moved north")
    return out


def file_header(path, ext, mode=None):
    """The header of one extension of a cube or image file, with the position offset applied if it is a cube
    that needs it. Use this (or ``cube_wcs``) wherever a sky position is taken from such a file."""
    return corrected_header(fits.getheader(path, ext), fits.getheader(path, 0), mode, cube_path=path)


def cube_wcs(header, primary_header, mode=None, cube_path=None):
    """WCS of a cube header with the position corrections applied (give `cube_path` for the proper-motion one)."""
    return astropy_wcs.WCS(corrected_header(header, primary_header, mode, cube_path=cube_path))


# --------------------------------------------------------------------------- #
# The arm cubes of one observation
# --------------------------------------------------------------------------- #
# They have one pixel scale and orientation, but a cube can be some rows or columns larger than the other.
# APS_ID = 1 + iy * nx + ix then means another place in each file, so the ids of one cube, the reference, number the
# spaxels of them all.

GRID_TOLERANCE = 0.2    # pixel (0.1 arcsec)


def reference_cube(infiles):
    """the cube whose grid numbers the spaxels of an observation: the bluest camera, the file APSOB takes first"""
    infiles = [infiles] if isinstance(infiles, (str, os.PathLike)) else list(infiles)
    if len(infiles) < 2:
        return infiles[0]
    return min(infiles, key=lambda f: str(fits.getheader(f, 0).get("CAMERA", "")))


def grid_shift(reference, path, mode=None):
    """(dx, dy): pixel (ix, iy) of the cube `reference` is pixel (ix + dx, iy + dy) of the cube `path`, to the
    nearest pixel.

    ValueError when the two differ in pixel scale or orientation. A part of a pixel by which they are apart stays (a
    warning is printed above GRID_TOLERANCE).
    """
    # the grids as CPS built them: the proper-motion shift says where the field is, not how the arms' pixels match,
    # and must not move spectra between pixels
    a, b = (corrected_header(fits.getheader(f, 1), fits.getheader(f, 0), mode) for f in (reference, path))
    nx, ny = a["NAXIS1"], a["NAXIS2"]
    x = np.array([0.0, nx - 1.0, 0.0, nx - 1.0])
    y = np.array([0.0, 0.0, ny - 1.0, ny - 1.0])
    ra, dec = astropy_wcs.WCS(a).celestial.all_pix2world(x, y, 0)
    x2, y2 = astropy_wcs.WCS(b).celestial.all_world2pix(ra, dec, 0)
    dx, dy = x2 - x, y2 - y
    if max(np.ptp(dx), np.ptp(dy)) > GRID_TOLERANCE:      # the offset is not the same over the field
        raise ValueError(f"{path} and {reference} are not on the same spatial grid")
    shift = int(np.rint(dx.mean())), int(np.rint(dy.mean()))
    apart = float(np.hypot(dx.mean() - shift[0], dy.mean() - shift[1]))
    if apart > GRID_TOLERANCE:
        print(f"WARNING: the pixels of {path} are {apart:.2f} pixel from those of {reference}")
    return shift


def grid_ids(reference, path, aps_ids, mode=None):
    """The ids in the cube `path` of the spaxels `aps_ids` of the cube `reference` (APS_ID = 1 + iy * nx + ix);
    0 where `path` has no such pixel."""
    dx, dy = grid_shift(reference, path, mode)
    a, b = (fits.getheader(f, 1) for f in (reference, path))
    iy, ix = np.divmod(np.asarray(aps_ids, np.int64) - 1, a["NAXIS1"])
    x, y = ix + dx, iy + dy
    inside = (x >= 0) & (x < b["NAXIS1"]) & (y >= 0) & (y < b["NAXIS2"])
    return np.where(inside, 1 + y * b["NAXIS1"] + x, 0)


def on_reference_grid(reference, path, planes, mode=None):
    """`planes` (..., ny, nx) of the cube `path` on the pixel grid of the cube `reference`; 0 where `path` has no
    such pixel. Pixels are moved by whole pixels (grid_shift), never interpolated."""
    dx, dy = grid_shift(reference, path, mode)
    header = fits.getheader(reference, 1)
    nx, ny = header["NAXIS1"], header["NAXIS2"]
    planes = np.asarray(planes)
    if (dx, dy) == (0, 0) and planes.shape[-2:] == (ny, nx):
        return planes
    out = np.zeros(planes.shape[:-2] + (ny, nx), planes.dtype)
    x0, x1 = max(0, -dx), min(nx, planes.shape[-1] - dx)
    y0, y1 = max(0, -dy), min(ny, planes.shape[-2] - dy)
    if x1 > x0 and y1 > y0:
        out[..., y0:y1, x0:x1] = planes[..., y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    return out


def common_footprint(reference, paths, mode=None):
    """(ny, nx) on the grid of `reference`: True where every one of `paths` has a pixel."""
    header = fits.getheader(reference, 1)
    common = np.ones((header["NAXIS2"], header["NAXIS1"]), bool)
    for path in paths:
        other = fits.getheader(path, 1)
        common &= on_reference_grid(reference, path, np.ones((other["NAXIS2"], other["NAXIS1"]), bool), mode)
    return common


# --------------------------------------------------------------------------- #
# Errors of sums of spaxels
# --------------------------------------------------------------------------- #
# Spaxels of a cube share fibres, so their noise is correlated and the errors of a sum of spaxels are larger
# than the quadrature sum of the spaxel errors. eta = true sigma / quadrature-sum sigma depends only on where
# the fibres were and which spaxels are summed. It is computed exactly from the fibre positions of the single
# exposures (equal fibre variance assumed); a table in the number of spaxels is the fallback.

FIBRE_RADIUS = 1.3      # arcsec, as weave_cube.c (LIFU; mIFU uses half)
MIN_OVERLAP = 0.25      # weave_cube.c ignores smaller overlaps

#: fallback when the single exposures cannot be read: (spaxels in the sum, eta), one LR LIFU cube of three
#: dithered exposures with the variance CPS writes today. Interpolated in log(spaxels).
ETA_TABLE = ((1, 1.0), (2, 1.31), (8, 2.33), (48, 3.48), (196, 3.88), (996, 4.06))


#: share of the voxels of the slice a rebuild has to reproduce, and channels in the slice
GENERATION_MATCH, GENERATION_CHANNELS = 0.95, 20     # the other version reproduces about a quarter
#: a voxel is reproduced within this (relative): weave_cube's single precision and its own WCS give about 1e-3
GENERATION_TOLERANCE = 3e-3


def _singles_of(cube_path):
    """the single exposures of a cube, or None when some are missing"""
    from PyAPS.aps_ifu_spaxel_contrib import resolve_single_exposure_files

    primary = fits.getheader(cube_path, 0)
    expected = sum(1 for key in primary
                   if key.startswith("PROV") and key != "PROV0000" and str(primary[key]).strip())
    singles = resolve_single_exposure_files(cube_path)
    return singles if singles and len(singles) >= expected else None


def _rebuilt_share(cube_path):
    """{'old': share, 'fixed': share} of the voxels of a short slice that the rebuild from the single exposures
    reproduces. The raw counts CPS summed are needed, so DATA and IVAR are read as they are in the files."""
    singles = _singles_of(cube_path)
    if singles is None:
        raise ValueError("single exposures missing")
    with fits.open(cube_path, memmap=True) as hdul:
        arm = hdul[1].name.split("_")[0]
        header = hdul[1].header
        nwave = header["NAXIS3"]
        first = nwave // 4          # not the middle: the red arm has its CCD gap there
        stored = np.array(hdul[1].section[first:first + GENERATION_CHANNELS], dtype="f8")
        wave0 = header["CRVAL3"] + (first + 1 - header.get("CRPIX3", 1)) * header["CD3_3"]
        primary = hdul[0].header.copy()
    wcs = astropy_wcs.WCS(header).celestial
    radius = FIBRE_RADIUS * (0.5 if ifu_mode(primary) == "MIFU" else 1.0) / np.sqrt(spaxel_area_arcsec2(header))
    xs, ys, data, used = [], [], [], []
    for path in singles:
        with fits.open(path, memmap=True) as hdul:
            head = hdul[arm + "_DATA"].header
            start = int(round((wave0 - head["CRVAL1"]) / head["CD1_1"] + head.get("CRPIX1", 1) - 1))
            if start < 0 or start + GENERATION_CHANNELS > head["NAXIS1"]:
                raise ValueError(f"{os.path.basename(path)} does not cover the slice")
            cut = slice(start, start + GENERATION_CHANNELS)
            data.append(np.array(hdul[arm + "_DATA"].section[:, cut], dtype="f8"))
            used.append(np.array(hdul[arm + "_IVAR"].section[:, cut]) != 0)
            table = hdul["FIBTABLE"].data
            x, y = wcs.all_world2pix(np.asarray(table["FIBRERA"], float), np.asarray(table["FIBREDEC"], float), 1)
            xs.append(x), ys.append(y)
    x, y, data, used = np.concatenate(xs), np.concatenate(ys), np.vstack(data), np.vstack(used).astype("f8")
    ny, nx = stored.shape[1:]
    stored = stored.reshape(GENERATION_CHANNELS, -1).T
    share = {}
    for choice in ("old", "fixed"):
        weights = cps_weight_matrix(x, y, nx, ny, radius, choice)
        total = weights @ used
        rebuilt = np.divide(weights @ data, total, out=weights @ data, where=total != 0)
        look = (stored != 0) | (rebuilt != 0)
        same = np.abs(rebuilt - stored) <= GENERATION_TOLERANCE * np.maximum(np.abs(stored), 1.0)
        share[choice] = float(same[look].mean()) if look.any() else 0.0
    return share


@functools.lru_cache(maxsize=256)
def cps_generation(cube_path):
    """'old' or 'fixed': the weave_cube.c that built the cube, told from the cube itself (no header does): the one
    whose overlap weights reproduce the stored values from the single exposures. None, with a WARNING, when the
    single exposures are missing or neither reproduces them. Cached per cube."""
    name = os.path.basename(str(cube_path))
    try:
        share = _rebuilt_share(str(cube_path))
    except Exception as err:
        print(f"WARNING: CPS version of {name} not determined ({type(err).__name__}: {err}); handled as an OLD cube")
        return None
    best = max(share, key=share.get)
    if share[best] < GENERATION_MATCH:
        print(f"WARNING: CPS version of {name} not determined: the old weights reproduce {100 * share['old']:.1f}% "
              f"and the fixed ones {100 * share['fixed']:.1f}% of the voxels; handled as an OLD cube")
        return None
    print(f"CPS overlap of {name}: {best} ({100 * share[best]:.1f}% of the voxels reproduced)")
    return best


def cps_weights_choice(choice=None, cube_path=None):
    """'old' or 'fixed' weights for a cube: ``choice``, else the environment variable APS_CPS_WEIGHTS, else what the
    cube itself shows (cps_generation), else 'old'. 'fixed' is weavedr 5504517."""
    value = str(choice or os.environ.get("APS_CPS_WEIGHTS") or "").strip().lower()
    if not value:
        value = (cps_generation(str(cube_path)) if cube_path else None) or "old"
    if value not in ("old", "fixed"):
        raise ValueError(f"CPS weights must be 'old' or 'fixed', not {value!r}")
    return value


def cps_overlap(xpix, ypix, xc, yc, radius, fixed=False):
    """The overlap of a pixel with a fibre as ``fraction()`` of weave_cube.c computes it (vectorised).

    The old C code takes abs(dx) twice and never abs(dy); this is kept unless ``fixed``, the aim being CPS's own
    weights.
    """
    dx = np.asarray(xpix - xc, dtype="f4")
    dy = np.asarray(ypix - yc, dtype="f4")
    rad = np.sqrt(dx * dx + dy * dy)
    out = np.zeros(dx.shape, "f4")
    inside = rad < radius - 0.5 * np.sqrt(2)
    out[inside] = 1.0
    part = (rad <= radius + 0.5 * np.sqrt(2)) & ~inside
    a = np.abs(dx[part]).astype("f8")
    b = dy[part].astype("f8")
    if fixed:
        b = np.abs(b)
    rd = rad[part].astype("f8")
    swap = b > a
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    with np.errstate(divide="ignore", invalid="ignore"):
        tan = np.where(a != 0, b / a, 1.0e6)
        cot = np.where(b != 0, a / b, 1.0e6)
    sec = np.sqrt(1.0 + tan * tan)
    zero = (a == 0) & (b == 0)
    tan[zero], sec[zero], cot[zero] = 0.0, 1.0, 1.0e6
    x_a = a - 0.5 * tan + (radius - rd) * sec
    x_b = a + 0.5 * tan + (radius - rd) * sec
    frac = np.ones(a.shape)
    hit = x_a < a + 0.5
    left = hit & (x_a < a - 0.5)
    dd = np.maximum(0.0, x_b - (a - 0.5))
    frac[left] = (0.5 * dd * dd * cot)[left]
    right = hit & ~left & (x_b > a + 0.5)
    dd2 = a + 0.5 - x_a
    frac[right] = (1.0 - 0.5 * dd2 * dd2 * cot)[right]
    mid = hit & ~left & ~right
    frac[mid] = (0.5 - (a - x_a) + 0.5 * (x_b - x_a))[mid]
    out[part] = frac
    return out


def cps_weight_matrix(xfib, yfib, nx, ny, radius_pix, choice=None):
    """(npixel, nfibre) overlap weights as weave_cube.c forms them; xfib, yfib are 1-based pixel positions.
    ``choice``: 'old' (default) or 'fixed', see cps_weights_choice."""
    fixed = cps_weights_choice(choice) == "fixed"
    xfib = np.asarray(xfib, "f4")
    yfib = np.asarray(yfib, "f4")
    reach = int(np.ceil(radius_pix)) + 3
    offsets = np.arange(-reach, reach + 1)
    ox, oy = np.meshgrid(offsets, offsets)
    finite = np.isfinite(xfib) & np.isfinite(yfib)
    fib = np.flatnonzero(finite)
    ix = np.floor(xfib[fib]).astype(int)[:, None] + ox.ravel()[None, :]
    iy = np.floor(yfib[fib]).astype(int)[:, None] + oy.ravel()[None, :]
    x = np.broadcast_to(xfib[fib][:, None], ix.shape)
    y = np.broadcast_to(yfib[fib][:, None], iy.shape)
    # the box test of the C code uses the 1-based pixel (ix + 1), the overlap the 0-based one
    keep = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & ~(
        (ix + 1.5 < x - radius_pix) | (ix + 0.5 > x + radius_pix)
        | (iy + 1.5 < y - radius_pix) | (iy + 0.5 > y + radius_pix))
    # the old C code handed fraction() the 0-based pixel, the fixed one the 1-based pixel
    f = cps_overlap(ix[keep] + fixed, iy[keep] + fixed, x[keep], y[keep], radius_pix, fixed)
    good = f > MIN_OVERLAP
    cols = np.broadcast_to(fib[:, None], ix.shape)[keep][good]
    rows = iy[keep][good] * nx + ix[keep][good]
    return sparse.csr_matrix((f[good], (rows, cols)), shape=(nx * ny, len(xfib)), dtype="f8")


def eta_from_weights(weights, bins, squared_variance=False):
    """eta per bin. ``bins`` = list of arrays of 0-based pixel indices (iy * nx + ix).

    ``squared_variance``: the cube's own variance was formed with squared weights (a fixed CPS).
    """
    total = np.asarray(weights.sum(axis=1)).ravel()
    inverse = np.where(total > 0, 1.0 / np.where(total > 0, total, 1.0), 0.0)
    normalised = sparse.diags(inverse) @ weights
    if squared_variance:
        reported = np.asarray(normalised.multiply(normalised).sum(axis=1)).ravel()
    else:
        reported = inverse                        # CPS: var = sum(f v) / sum(f)^2 = v / sum(f)
    lengths = np.array([len(b) for b in bins], int)
    if not lengths.sum():
        return np.ones(len(bins))
    pixels = np.concatenate([np.asarray(b, int) for b in bins])
    rows = np.repeat(np.arange(len(bins)), lengths)
    member = sparse.csr_matrix((np.ones(len(pixels)), (rows, pixels)), shape=(len(bins), weights.shape[0]))
    true_var = np.asarray((member @ normalised).power(2).sum(axis=1)).ravel()
    naive_var = member @ reported
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = np.sqrt(true_var / naive_var)
    return np.where(np.isfinite(eta) & (eta > 0), eta, 1.0)


def eta_from_table(sizes):
    """fallback eta from the number of spaxels in each bin"""
    n, e = np.array(ETA_TABLE, float).T
    return np.interp(np.log(np.maximum(np.asarray(sizes, float), 1.0)), np.log(n), e)


def fibre_pixel_positions(cube_path):
    """1-based pixel positions of every fibre of every single exposure behind a cube, on the cube's own grid,
    and (nx, ny, header, primary header). None when the single exposures cannot be read."""
    from PyAPS.aps_ifu_spaxel_contrib import resolve_single_exposure_files

    with fits.open(cube_path, memmap=True) as hdul:
        primary = hdul[0].header.copy()
        header = hdul[1].header.copy()
    singles = resolve_single_exposure_files(cube_path)
    expected = sum(1 for key in primary
                   if key.startswith("PROV") and key != "PROV0000" and str(primary[key]).strip())
    if not singles or len(singles) < expected:
        return None
    wcs = astropy_wcs.WCS(header).celestial          # the grid CPS built, not the corrected one
    xs, ys = [], []
    for path in singles:
        table = fits.getdata(path, "FIBTABLE")
        x, y = wcs.all_world2pix(np.asarray(table["FIBRERA"], float), np.asarray(table["FIBREDEC"], float), 1)
        used = np.char.strip(np.asarray(table["TARGUSE"], str)) != "S"
        xs.append(np.where(used, x, np.nan))
        ys.append(np.where(used, y, np.nan))
    return (np.concatenate(xs), np.concatenate(ys), header["NAXIS1"], header["NAXIS2"], header, primary)


def bin_error_factors(cube_path, bins):
    """eta for each bin of spaxels of one cube.

    Parameters
    ----------
    cube_path : str
        The L1 stackcube.
    bins : list of int arrays
        0-based pixel indices (iy * nx + ix, i.e. APS_ID - 1) of each bin.

    Returns
    -------
    eta : array, one factor per bin, to multiply the quadrature-sum errors with
    method : "geometry" (exact, from the fibre positions) or "table"
    """
    try:
        found = fibre_pixel_positions(cube_path)
        if found is not None:
            xfib, yfib, nx, ny, header, primary = found
            instrument = ifu_mode(primary)
            radius = FIBRE_RADIUS * (0.5 if instrument == "MIFU" else 1.0)
            pixel = np.sqrt(spaxel_area_arcsec2(header))
            weights = cps_weight_matrix(xfib, yfib, nx, ny, radius / pixel, cps_weights_choice(cube_path=cube_path))
            return eta_from_weights(weights, bins, _fixed_by_cps("variance", primary)), "geometry"
    except Exception as err:
        print("WARNING: bin errors: fibre geometry of %s not usable (%s); using the table" % (cube_path, err))
    return eta_from_table([len(b) for b in bins]), "table"


def collapse_error_factors(cube_paths, aps_ids, nsetups, ids_of=None):
    """eta for the sum or weighted mean of one set of spaxels (a collapsed patch spectrum), one per setup.

    cube_paths : the L1 stackcubes, one per arm and in the order of the setups; with another number of setups
    (joined arms) the mean of the arms is used. aps_ids : APS_ID of the spaxels of the set; ids_of : {path: ids} for a
    cube that numbers the same spaxels differently (grid_ids).
    ``APS_BIN_COVARIANCE=0`` gives 1. Returns (factors, method).
    """
    if _switched_off("APS_BIN_COVARIANCE"):
        return [1.0] * nsetups, "off"
    found = [bin_error_factors(path, [np.asarray((ids_of or {}).get(path, aps_ids), int) - 1]) for path in cube_paths]
    factors = [float(eta[0]) for eta, _ in found]
    if len(factors) != nsetups:
        factors = [float(np.mean(factors))] * nsetups
    return factors, found[0][1]


def eta_by_size(cube_path, aps_ids, sizes=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024), ncentres=9):
    """eta against the number of spaxels of a compact bin in this field, for use while bins are being built.

    aps_ids : the spaxels that will be binned (APS_ID = 1 + iy * nx + ix). Returns a function of the number of
    spaxels (scalar or array): the median eta of compact bins of that size around ``ncentres`` spaxels of the
    field (see bin_error_factors), interpolated in log(size). The exact factor of each final bin is computed
    afterwards by bin_error_factors.
    """
    pixels = np.unique(np.asarray(aps_ids, int)) - 1
    nx = fits.getheader(cube_path, 1)["NAXIS1"]
    y, x = np.divmod(pixels, nx)
    centres = np.lexsort((x, y))[np.linspace(0, len(pixels) - 1, ncentres + 2).astype(int)[1:-1]]
    used = [n for n in sizes if n <= len(pixels)] or [1]
    near = [pixels[np.argsort(np.hypot(x - x[c], y - y[c]), kind="stable")[:used[-1]]] for c in centres]
    eta, _method = bin_error_factors(cube_path, [order[:n] for n in used for order in near])
    values = np.median(np.asarray(eta).reshape(len(used), len(near)), axis=1)

    def factor(n):
        return np.interp(np.log(np.maximum(np.asarray(n, float), 1.0)), np.log(used), values)

    return factor
