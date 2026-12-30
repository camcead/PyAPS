"""
Which fibre positions an IFU cube follows.

A single exposure has two pairs of position columns, TARGRA/TARGDEC and FIBRERA/FIBREDEC. In LIFU both should be the
place of the fibre on the sky. APS reports and places fibre spectra by TARGRA/TARGDEC, the cube is built by CPS from
one of the pairs (FIBRERA/FIBREDEC in weave_cube.c), and on some observations the two differ by several arcsec. The
difference is in the raw files, and neither pair is always the right one.

Nothing here assumes which pair is right, or what CPS does, or when a fault was fixed:

* columns agree (within AGREE_ARCSEC): nothing is done;
* columns differ: fibres are placed by the pair the cube itself was built with, found from the cube; the observation is
  reported, and the tables get header cards with the offset, the pair the cube follows, the pair the plate geometry
  supports, the pair Gaia stars support (if any), and CASUVERS, CASUDATE, DATE-OBS.

The world coordinates of a cube are never changed here. The pair of the cube is found on the grid as CPS built it, so
the proper-motion shift of aps_cube_corrections does not change the answer.

Per-spaxel resolution and the L1 preview place fibres by FIBRERA/FIBREDEC. The setting ``fibre_placement = auto``
(environment APS_FIBRE_PLACEMENT) takes the pair of the cube instead, ``TARG`` (environment APS_LSF_FIBRE_POSITION)
always TARGRA/TARGDEC: placement_column. The noise images of seg2d_mode = layered use TARGRA/TARGDEC without auto. The
seg2d region modes that work on fibres always need the pair of the cube: cube_pair.
"""
import json
import os
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy import ndimage
from scipy.spatial import cKDTree

from PyAPS import aps_constants, aps_cube_corrections, aps_ifu_spaxel_contrib as contrib

AGREE_ARCSEC = 0.26         # a tenth of a fibre: up to this the two pairs agree
MIN_OVERLAP_GAIN = 0.01     # the pair of the cube must overlap its data this much better than the other
PLATE_TOLERANCE_ARCSEC = 0.5    # a pair this close to the plate geometry at the bundle agrees with it
STAR_SEARCH_ARCSEC = 8.0    # the image peak of a star is looked for this far from its catalogue place
STAR_CLIP_ARCSEC = 3.0      # and its centre measured in this radius
STAR_SIGMA = 5.0            # a peak this far above the spread of the image is a star
GAIA_MARGIN_ARCSEC = 1.0    # one pair must fit the stars this much better than the other
_CACHE = {}


def _singles(cube_files):
    out = []
    for cube in cube_files:
        out += [s for s in contrib.resolve_single_exposure_files(str(cube)) if s not in out]
    return out


def offset_of(singles):
    """(offset in arcsec, east, north) of TARG from FIBRE: the largest over the single files"""
    best = (0.0, 0.0, 0.0)
    for path in singles:
        east, north = contrib.position_offset([path])
        if np.hypot(east, north) > best[0]:
            best = (float(np.hypot(east, north)), east, north)
    return best


# ---------------------------------------------------------------- what the cube was built with
def _cube_data(cube_path):
    """(where the cube has data, celestial WCS): CPS's collapsed image of the cube, read as PyAPS reads it
    (aps_utils.read_l1_collapse, with the position APS uses)"""
    from PyAPS.aps_utils import read_l1_collapse          # aps_utils imports the modules that import this one
    _image, ivar, header = read_l1_collapse(str(cube_path))
    header = aps_cube_corrections.as_built(header)
    return np.isfinite(ivar) & (ivar > 0), WCS(header).celestial


def _footprint(wcs, shape, ra, dec, radius_arcsec):
    x, y = wcs.all_world2pix(ra, dec, 0)
    pixel = float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix)))) * 3600.0
    good = np.isfinite(x) & np.isfinite(y)
    yy, xx = np.indices(shape)
    distance, _ = cKDTree(np.column_stack([x[good], y[good]])).query(np.column_stack([xx.ravel(), yy.ravel()]))
    return (distance <= radius_arcsec / pixel).reshape(shape)


def cube_column(cube_path, singles):
    """("FIBRE", "TARG" or None, {pair: overlap}): the pair whose fibre footprints overlap the data of the cube best
    (intersection over union); None when neither is better by MIN_OVERLAP_GAIN."""
    data, wcs = _cube_data(cube_path)
    tables = [contrib.fibre_columns(s) for s in singles]
    mode = tables[0]["OBSMODE"]
    sizes = aps_constants.WEAVE_FIBRE_DIAMETER_ARCSEC
    radius = 0.5 * sizes.get(mode, sizes["LIFU"])
    overlap = {}
    for pair, (ra_col, dec_col) in (("FIBRE", ("FIBRERA", "FIBREDEC")), ("TARG", ("TARGRA", "TARGDEC"))):
        ra = np.concatenate([t[ra_col][t["STATUS"] == "A"] for t in tables])
        dec = np.concatenate([t[dec_col][t["STATUS"] == "A"] for t in tables])
        fibres = _footprint(wcs, data.shape, ra, dec, radius)
        overlap[pair] = float((fibres & data).sum() / max((fibres | data).sum(), 1))
    best = max(overlap, key=overlap.get)
    other = "TARG" if best == "FIBRE" else "FIBRE"
    return (best if overlap[best] - overlap[other] >= MIN_OVERLAP_GAIN else None), overlap


# ---------------------------------------------------------------- the plate geometry (LIFU)
def plate_miss(path):
    """{pair: arcsec between the bundle as the pair puts it on the sky and as the plate geometry does}; None for a file
    that is not LIFU or has no geometry.

    The sky offset of an object fibre from FLDRA/FLDDEC (less RAOFF/DECOFF) is a linear function of its plate place
    XPOSITION/YPOSITION, with the field centre at (PLATEX0, PLATEY0). Scale and rotation are those of the TARG pair,
    which follows that function; the pairs are compared at the bundle, so a small rotation between them does not
    count."""
    head = fits.getheader(path, 0)
    with fits.open(path, memmap=True, lazy_load_hdus=True) as hdul:
        table = hdul["FIBTABLE"].data
        names = table.columns.names
        if (str(head.get("OBSMODE", "")).strip().upper() != "LIFU" or "XPOSITION" not in names or "FIBRERA" not in names
                or any(card not in head for card in ("FLDRA", "FLDDEC", "PLATEX0", "PLATEY0"))):
            return None
        use = np.char.strip(np.char.upper(np.asarray(table["TARGUSE"]).astype(str))) == "T"
        plate = np.column_stack([np.asarray(table["XPOSITION"], float)[use], np.asarray(table["YPOSITION"], float)[use]])
        columns = {pair: (np.asarray(table[ra], float)[use], np.asarray(table[dec], float)[use])
                   for pair, (ra, dec) in (("TARG", ("TARGRA", "TARGDEC")), ("FIBRE", ("FIBRERA", "FIBREDEC")))}
    centre = SkyCoord(float(head["FLDRA"]) * u.deg, float(head["FLDDEC"]) * u.deg)
    shift = np.array([float(head.get("RAOFF", 0.0)), float(head.get("DECOFF", 0.0))])
    zero = np.array([float(head["PLATEX0"]), float(head["PLATEY0"])])
    bundle = np.nanmedian(plate, axis=0)
    at_bundle, scale = {}, None
    for pair, (ra, dec) in columns.items():
        east, north = centre.spherical_offsets_to(SkyCoord(ra * u.deg, dec * u.deg))
        sky = np.column_stack([east.arcsec, north.arcsec]) - shift
        design = np.column_stack([np.ones(len(plate)), plate])
        keep = np.isfinite(sky).all(axis=1) & np.isfinite(plate).all(axis=1)
        for _ in range(3):
            if keep.sum() < 10:
                return None
            fit = np.linalg.lstsq(design[keep], sky[keep], rcond=None)[0]
            residual = np.hypot(*(sky - design @ fit).T)
            keep = residual < max(0.3, 4 * np.median(residual[keep]))
        at_bundle[pair] = fit[0] + bundle @ fit[1:]
        if pair == "TARG":
            scale = fit[1:]
    geometry = (bundle - zero) @ scale
    return {pair: float(np.hypot(*(value - geometry))) for pair, value in at_bundle.items()}


def plate_test(singles):
    """("FIBRE", "TARG" or None, {pair: miss}). The pair the plate geometry supports: the one that keeps the bundle
    within PLATE_TOLERANCE_ARCSEC of it while the other does not."""
    found = [f for f in (plate_miss(s) for s in singles) if f]
    if not found:
        return None, {}
    miss = {pair: float(np.median([f[pair] for f in found])) for pair in found[0]}
    good = [pair for pair in miss if miss[pair] <= PLATE_TOLERANCE_ARCSEC]
    return (good[0] if len(good) == 1 else None), miss


# ---------------------------------------------------------------- Gaia stars
def gaia_column(image, wcs, ra, dec, delta_east, delta_north, cube):
    """("FIBRE", "TARG" or None, stars used). `ra`, `dec`: Gaia stars at the observing date (ICRS). The stars are
    measured on the white image of the cube, which gives the error of the pair `cube`; the other pair's error
    follows from the difference (delta_east, delta_north) of TARG from FIBRE."""
    if cube not in ("FIBRE", "TARG"):
        return None, 0
    wcs = wcs.celestial
    pixel = float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix)))) * 3600.0
    have = np.isfinite(image)
    values = np.where(have, image - np.median(image[have]), 0.0)
    spread = 1.4826 * float(np.median(np.abs(values[have])))
    smooth = ndimage.gaussian_filter(values, 1.1 / pixel)
    yy, xx = np.indices(image.shape)
    errors = []
    for x, y, r, d in zip(*wcs.all_world2pix(np.asarray(ra, float), np.asarray(dec, float), 0), ra, dec):
        if not (-0.5 <= x < image.shape[1] - 0.5 and -0.5 <= y < image.shape[0] - 0.5):
            continue
        near = np.hypot(xx - x, yy - y) <= STAR_SEARCH_ARCSEC / pixel
        peak = np.unravel_index(np.argmax(np.where(near, smooth, -np.inf)), image.shape)
        if not smooth[peak] > STAR_SIGMA * spread:
            continue
        core = (np.hypot(xx - peak[1], yy - peak[0]) <= STAR_CLIP_ARCSEC / pixel) & have
        weight = np.clip(values[core], 0.0, None)
        if weight.sum() <= 0:
            continue
        cra, cdec = wcs.all_pix2world(float(np.sum(xx[core] * weight) / weight.sum()),
                                      float(np.sum(yy[core] * weight) / weight.sum()), 0)
        errors.append(((float(cra) - r) * np.cos(np.radians(d)) * 3600.0, (float(cdec) - d) * 3600.0))
    if not errors:
        return None, 0
    east, north = np.median(np.asarray(errors), axis=0)
    sign = 1.0 if cube == "FIBRE" else -1.0          # other pair = cube pair plus sign x (TARG - FIBRE)
    other = "TARG" if cube == "FIBRE" else "FIBRE"
    miss = {cube: float(np.hypot(east, north)),
            other: float(np.hypot(east + sign * delta_east, north + sign * delta_north))}
    if abs(miss["FIBRE"] - miss["TARG"]) < GAIA_MARGIN_ARCSEC:
        return None, len(errors)
    return min(miss, key=miss.get), len(errors)


# ---------------------------------------------------------------- one observation
def record(cube_files):
    """None when the two pairs agree (or cannot be read); else dict(offset, east, north, cube, place, distance, gaia,
    casuvers, casudate, dateobs). Worked out once per observation; one that differs is reported."""
    key = tuple(sorted(str(f) for f in cube_files))
    if key in _CACHE:
        return _CACHE[key]
    result = None
    try:
        singles = _singles(cube_files)
        offset, east, north = offset_of(singles) if singles else (0.0, 0.0, 0.0)
        if offset > AGREE_ARCSEC:
            cube = None
            try:
                cube, _overlap = cube_column(str(cube_files[0]), singles)
            except Exception as err:
                print("WARNING: the position columns the cube was built with were not found: %s: %s"
                      % (type(err).__name__, err))
            support = None
            try:
                support, _details = plate_test(singles)
            except Exception as err:
                print("WARNING: plate-geometry test not run: %s: %s" % (type(err).__name__, err))
            head = fits.getheader(singles[0], 0)
            result = dict(offset=offset, east=east, north=north, cube=cube, place=cube or "TARG", plate=support,
                          gaia=None, casuvers=str(head.get("CASUVERS", "")), casudate=str(head.get("CASUDATE", "")),
                          dateobs=str(head.get("DATE-OBS", "")))
            print("WARNING: TARGRA/TARGDEC and FIBRERA/FIBREDEC differ by %.1f arcsec. The cube follows %s; the plate "
                  "geometry supports %s. Fibres are placed by %s. The world coordinates of the cube are not changed and "
                  "may be wrong by the difference; report it." % (offset, cube or "neither clearly",
                                                                  support or "neither", result["place"]))
    except (OSError, KeyError) as err:
        print("WARNING: fibre position columns not compared: %s: %s" % (type(err).__name__, err))
    _CACHE[key] = result
    return result


def cube_pair(cube_files):
    """"TARG" (what APS reads, unchanged) or "FIBRE": the pair that puts the fibres on the pixels of this cube (use the
    grid aps_cube_corrections.as_built)"""
    found = record(cube_files)
    return "TARG" if found is None else found["place"]


def follows_cube():
    """whether the setting fibre_placement = auto is on"""
    return os.environ.get("APS_FIBRE_PLACEMENT", "").strip().lower() == "auto"


def placement_column(cube_files):
    """cube_pair with fibre_placement = auto, else one pair for every cube: contrib.default_pair"""
    return cube_pair(cube_files) if follows_cube() else contrib.default_pair()


# ---------------------------------------------------------------- what goes with the tables
def _json_path(outpath, headname):
    return os.path.join(str(outpath), headname + "_positions.json")


def report(infiles, outpath, headname):
    """Write <headname>_positions.json when the pairs differ; remove the one of an earlier run when they do not."""
    try:
        os.remove(_json_path(outpath, headname))
    except OSError:
        pass
    found = record(infiles)
    if found is None:
        return
    try:
        with open(_json_path(outpath, headname), "w") as fh:
            json.dump(found, fh, indent=1)
    except OSError as err:
        print("WARNING: position record not written: %s" % err)


def add_gaia(outpath, headname, image, wcs, stars):
    """Gaia verdict for a flagged observation: `stars` is a table with ra, dec, pmra, pmdec, ref_epoch (Gaia archive
    columns). Never raises."""
    try:
        with open(_json_path(outpath, headname)) as fh:
            found = json.load(fh)
    except (OSError, ValueError):
        return
    try:
        year = Time(found["dateobs"]).jyear
        ra, dec = np.asarray(stars["ra"], float), np.asarray(stars["dec"], float)
        dt = year - np.asarray(stars["ref_epoch"], float)
        pmra = np.nan_to_num(np.asarray(np.ma.filled(stars["pmra"], 0.0), float))
        pmdec = np.nan_to_num(np.asarray(np.ma.filled(stars["pmdec"], 0.0), float))
        ra = ra + pmra * dt / 3.6e6 / np.cos(np.radians(dec))
        dec = dec + pmdec * dt / 3.6e6
        support, used = gaia_column(image, wcs, ra, dec, found["east"], found["north"], found["cube"])
        found["gaia"], found["gaia_stars"] = support, used
        with open(_json_path(outpath, headname), "w") as fh:
            json.dump(found, fh, indent=1)
    except Exception as err:
        print("WARNING: Gaia check of the positions not done: %s: %s" % (type(err).__name__, err))


def cards(found):
    """the header cards of a record"""
    return [("APSPOSOF", round(float(found["offset"]), 2), "[arcsec] TARGRA/DEC - FIBRERA/DEC"),
            ("APSPOSCU", found["cube"] or "unclear", "pair the cube follows: TARG or FIBRE"),
            ("APSPOSPL", found["place"], "pair APS placed fibres by"),
            ("APSPOSGE", found["plate"] or "undecided", "pair the plate geometry supports"),
            ("APSPOSGA", found.get("gaia") or "undecided", "pair Gaia stars support"),
            ("CASUVERS", found["casuvers"], "of the first single exposure"),
            ("CASUDATE", found["casudate"], "of the first single exposure"),
            ("DATE-OBS", found["dateobs"], "of the first single exposure")]


def mark_tables(outpath, headname, paths):
    """Put the cards of a flagged observation in the table header of each FITS file of `paths` that exists. Columns
    and rows are not touched. Never raises."""
    try:
        with open(_json_path(outpath, headname)) as fh:
            found = json.load(fh)
    except (OSError, ValueError):
        return
    for path in map(str, paths):
        if not (path.endswith((".fit", ".fits")) and os.path.isfile(path)):
            continue
        partial = path + ".positions.tmp"
        try:
            with fits.open(path) as hdul:
                for name, value, comment in cards(found):
                    hdul[1].header[name] = (value, comment)
                hdul.writeto(partial, overwrite=True, checksum=True)
            os.replace(partial, path)
        except Exception as err:
            print("WARNING: position cards not written to %s: %s: %s" % (os.path.basename(path), type(err).__name__, err))
