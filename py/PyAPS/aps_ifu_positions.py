"""
Which fibre positions an IFU cube follows.

A single exposure has two pairs of position columns, TARGRA/TARGDEC and FIBRERA/FIBREDEC. In LIFU both should be the
place of the fibre on the sky. APS reports and places fibre spectra by TARGRA/TARGDEC, the cube is built by CPS from
one of the pairs (FIBRERA/FIBREDEC in weave_cube.c), and on some observations the two differ by several arcsec. The
difference is in the raw files, and neither pair is always the right one.

Nothing here assumes which pair is right, or what CPS does, or when a fault was fixed:

* columns agree (within AGREE_ARCSEC): nothing is done;
* columns differ: fibres are placed by the pair the cube itself was built with, found from the cube; the observation is
  reported, and the tables get header cards with the offset, the pair the cube follows, the pair the bundle-distance
  test supports, the pair Gaia stars support (if any), and CASUVERS, CASUDATE, DATE-OBS.

The world coordinates of a cube are never changed.
"""
import glob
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

from PyAPS import aps_constants, aps_ifu_spaxel_contrib as contrib

AGREE_ARCSEC = 0.26         # a tenth of a fibre: up to this the two pairs agree
PLANE_STEP = 100            # wavelength planes of the cube read to find where it has data
MIN_OVERLAP_GAIN = 0.01     # the pair of the cube must overlap its data this much better than the other
MIN_REFERENCES = 3          # agreeing exposures needed to learn the bundle distance
MAX_REFERENCES = 60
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
    """(where the cube has data, celestial WCS) from a few wavelength planes of its inverse variance"""
    with fits.open(cube_path, memmap=True, lazy_load_hdus=True) as hdul:
        hdu = next(h for h in hdul[1:] if h.name.endswith("_IVAR") and h.header.get("NAXIS") == 3)
        planes = np.asarray(hdu.data[::PLANE_STEP])
        return np.any(np.isfinite(planes) & (planes > 0), axis=0), WCS(hdu.header).celestial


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


# ---------------------------------------------------------------- the bundle-distance test (LIFU)
def bundle_distance(path):
    """{pair: arcsec between the middle of the object bundle and the telescope position of the header}, None for a
    file that is not LIFU or has no position"""
    table = contrib.fibre_columns(path)
    head = fits.getheader(path, 0)
    if table["OBSMODE"] != "LIFU" or "FIBRERA" not in table or "RA" not in head or "DEC" not in head:
        return None
    try:
        centre = SkyCoord(float(head["RA"]), float(head["DEC"]), unit="deg")
    except (ValueError, TypeError):
        centre = SkyCoord(head["RA"], head["DEC"], unit=(u.hourangle, u.deg))
    use = table["TARGUSE"] == "T"
    out = {}
    for pair, (ra_col, dec_col) in (("FIBRE", ("FIBRERA", "FIBREDEC")), ("TARG", ("TARGRA", "TARGDEC"))):
        ra, dec = table[ra_col][use], table[dec_col][use]
        middle = SkyCoord((np.nanmin(ra) + np.nanmax(ra)) / 2, (np.nanmin(dec) + np.nanmax(dec)) / 2, unit="deg")
        out[pair] = float(middle.separation(centre).arcsec)
    return out


def distance_test(singles, references=None):
    """("FIBRE", "TARG" or None, details). The bundle of a LIFU sits at a fixed distance from the telescope position;
    the distance is learnt from `references` whose pairs agree (default: the other single files of the same night).
    A pair is supported when it keeps that distance and the other does not."""
    if references is None:
        folder = Path(singles[0]).parent
        references = [p for p in sorted(glob.glob(str(folder / "single_*.fit"))) if p not in singles]
    known = []
    for path in references:
        if len(known) >= MAX_REFERENCES:
            break
        try:
            if np.hypot(*contrib.position_offset([path])) > AGREE_ARCSEC:
                continue
            found = bundle_distance(path)
        except (OSError, KeyError, ValueError):
            continue
        if found:
            known.append(found["FIBRE"])
    own = [d for d in (bundle_distance(s) for s in singles) if d]
    if len(known) < MIN_REFERENCES or not own:
        return None, dict(references=len(known))
    reference = float(np.median(known))
    tolerance = max(3 * 1.4826 * float(np.median(np.abs(np.asarray(known) - reference))), AGREE_ARCSEC)
    miss = {pair: abs(float(np.median([d[pair] for d in own])) - reference) for pair in ("FIBRE", "TARG")}
    support = None
    if miss["FIBRE"] <= tolerance < miss["TARG"]:
        support = "FIBRE"
    elif miss["TARG"] <= tolerance < miss["FIBRE"]:
        support = "TARG"
    return support, dict(references=len(known), reference=reference, tolerance=tolerance, miss=miss)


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
                support, _details = distance_test(singles)
            except Exception as err:
                print("WARNING: bundle-distance test not run: %s: %s" % (type(err).__name__, err))
            head = fits.getheader(singles[0], 0)
            result = dict(offset=offset, east=east, north=north, cube=cube, place=cube or "TARG", distance=support,
                          gaia=None, casuvers=str(head.get("CASUVERS", "")), casudate=str(head.get("CASUDATE", "")),
                          dateobs=str(head.get("DATE-OBS", "")))
            print("WARNING: TARGRA/TARGDEC and FIBRERA/FIBREDEC differ by %.1f arcsec. The cube follows %s; the bundle "
                  "distance supports %s. Fibres are placed by %s. The world coordinates of the cube are not changed and "
                  "may be wrong by the difference; report it." % (offset, cube or "neither clearly",
                                                                  support or "neither", result["place"]))
    except (OSError, KeyError) as err:
        print("WARNING: fibre position columns not compared: %s: %s" % (type(err).__name__, err))
    _CACHE[key] = result
    return result


def placement_column(cube_files):
    """"TARG" (what APS reads, unchanged) or "FIBRE": the pair to place the fibres of this observation's cube by"""
    found = record(cube_files)
    return "TARG" if found is None else found["place"]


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
            ("APSPOSDT", found["distance"] or "undecided", "pair the bundle distance supports"),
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
