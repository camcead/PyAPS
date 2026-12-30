"""Gaia stars and the whole-field target of one IFU field, used by the preparation stage.

``seg2d_gaia_mode = catalog`` takes the saved catalogue of ``aps_ifu_catalog``; ``seg2d_field_target = galaxy``
keeps the whole-field target of a field a galaxy fills. Detection is never masked: a star stays a target, and
it is cut only from the apertures of other targets, by mask rows of the patch table. See doc/aps_ifu_gaia.md.
"""
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
import astropy.units as u
from scipy import ndimage

from PyAPS import aps_ifu_catalog as catalog
from PyAPS import aps_ifu_positions
from PyAPS.aps_ifu_size import STAR_MASK_FLAG, STAR_PATCH_FLAG, aperture_factor

MASK_FLAG = STAR_MASK_FLAG  # "flag" of a mask row made here (3 = a target added by seg3d)
CONE_MARGIN = 30.0         # arcsec added round the field corners
COVERED = 0.5              # fraction of the valid pixels that makes a galaxy fill the field
AREA_CAP = 0.25            # at most this fraction of an aperture is cut by mask discs
CENTRE_MERGE = catalog.CENTRE_VETO
PEAK_SEARCH = 6.0          # arcsec: how far the light of a star is looked for from its catalogue place
PEAK_CORE = 1.5            # arcsec: the centroid of a star's light is taken within this of its highest point
PEAK_AGREE = 1.0           # arcsec: offsets of the stars from their light must agree this well with their median;
#                            measured scatter of point-like stars about their field's median on development fields:
#                            median 0.3 arcsec, largest 0.8 (star_peaks, four fields, 25 stars); a wrong peak
#                            seen once, 4 arcsec off
FIELD_ZMAX = 0.1           # a galaxy that fills half a field is nearby: a larger redshift is a wrong fit
GALAXY_CLASSES = ("GALAXY", "QSO")
STAR_CLASSES = ("STAR", "WD")


# ---------------------------------------------------------------------- inputs
def observation_mjd(infile):
    """MJD of the observation from the primary header; None without one"""
    header = fits.getheader(infile, 0)
    for key in ("MJD-OBS", "MJD"):
        try:
            return float(header[key])
        except (KeyError, TypeError, ValueError):
            continue
    return None


def load_galaxies(path):
    """galaxies of a user table (columns ra, dec, d26 [arcmin], ba, pa [deg E of N], optional z) as
    (ra, dec, semi-major arcsec, axis ratio, position angle, z). A missing ba is 1, a missing pa 0."""
    table = Table.read(path)
    names = {name.lower(): name for name in table.colnames}
    missing = [n for n in ("ra", "dec", "d26", "ba", "pa") if n not in names]
    if missing:
        raise ValueError("galaxy table %s lacks the columns %s" % (path, ", ".join(missing)))

    def column(name):
        if name not in names:
            return np.full(len(table), np.nan)
        return np.ma.filled(np.ma.asarray(table[names[name]], dtype=float), np.nan)

    out = []
    for ra, dec, d26, ba, pa, z in zip(*(column(n) for n in ("ra", "dec", "d26", "ba", "pa", "z"))):
        if not (np.isfinite(ra) and np.isfinite(dec) and d26 > 0):
            continue
        out.append((float(ra), float(dec), 30.0 * float(d26), float(ba) if ba > 0 else 1.0,
                    float(pa) if np.isfinite(pa) else 0.0, float(z)))
    return out


def class_names(classes):
    """the ranked classes of one spectrum as upper-case strings; redrock gives them as one row of bytes"""
    return [(c.decode() if isinstance(c, bytes) else str(c)).strip().upper()
            for c in np.ravel(np.asarray(classes))]


def pixel_scale(wcs):
    """arcsec per pixel"""
    return float(wcs.proj_plane_pixel_scales()[0].value) * 3600.0


def field_cone(wcs, shape):
    """(ra, dec, radius in degrees) of a cone that covers the image and CONE_MARGIN round it"""
    ny, nx = shape
    centre = wcs.pixel_to_world((nx - 1) / 2.0, (ny - 1) / 2.0).icrs
    corners = wcs.pixel_to_world([-0.5, nx - 0.5, -0.5, nx - 0.5], [-0.5, -0.5, ny - 0.5, ny - 0.5]).icrs
    radius = float(centre.separation(corners).deg.max()) + CONE_MARGIN / 3600.0
    return float(centre.ra.deg), float(centre.dec.deg), radius


def stars_of_field(wcs, shape, mjd, path, galaxies=(), query=catalog.query_gaia):
    """the stars of the field at the date of observation, and where the catalogue came from.

    Returns a dict: ra, dec, g, source_id (arrays), provenance. With no catalogue the arrays are empty and
    provenance holds 'error': the field is then flagged, never taken as free of stars.
    """
    ra, dec, radius = field_cone(wcs, shape)
    table, provenance = catalog.get_catalogue(ra, dec, radius, str(path), query=query)
    nothing = dict(ra=np.array([]), dec=np.array([]), g=np.array([]), source_id=np.array([], np.int64))
    empty = dict(nothing, point_like=np.array([], bool), provenance=provenance, others=nothing)
    if table is None or not len(table):
        return empty
    if mjd is None:
        provenance = dict(provenance, warning="no observation date: positions at the catalogue epoch")
        mjd = 51544.5 + 365.25 * (float(table["ref_epoch"][0]) - 2000.0)
    star = catalog.classify(table, [g[:5] for g in galaxies]) == catalog.STAR
    rest = table[~star]
    rest_ra, rest_dec = catalog.positions_at(rest, mjd) if len(rest) else (np.array([]), np.array([]))
    others = dict(ra=np.asarray(rest_ra), dec=np.asarray(rest_dec),
                  g=np.ma.filled(np.ma.asarray(rest["phot_g_mean_mag"], dtype=float), np.nan),
                  source_id=np.asarray(rest["source_id"], np.int64))
    table = table[star]
    if not len(table):
        return dict(empty, provenance=provenance, others=others)
    star_ra, star_dec = catalog.positions_at(table, mjd)
    return dict(ra=np.asarray(star_ra), dec=np.asarray(star_dec),
                g=np.ma.filled(np.ma.asarray(table["phot_g_mean_mag"], dtype=float), np.nan),
                source_id=np.asarray(table["source_id"], np.int64), point_like=point_like(table),
                provenance=provenance, others=others)


def point_like(table):
    """True where Gaia's single-source fit is good (RUWE) and the source is in neither extragalactic candidate list"""
    ruwe = np.ma.filled(np.ma.asarray(table["ruwe"], dtype=float), np.nan)
    with np.errstate(invalid="ignore"):
        good = ruwe < catalog.RUWE_LIMIT
    return good & ~np.asarray(table["in_galaxy_candidates"], bool) & ~np.asarray(table["in_qso_candidates"], bool)


def shift_to_cube(stars, found, image, wcs):
    """Move the stars (true sky) into the frame of a cube built from the other pair of fibre positions.

    ``found``: aps_ifu_positions.record of the observation, None when the pairs agree. The pair that is right is the
    one the Gaia stars support on the image, else the one the plate geometry supports; with neither nothing is
    moved. Returns (east, north) in arcsec applied, or None."""
    if not found or found.get("cube") not in ("FIBRE", "TARG") or not len(stars["ra"]):
        return None
    cube = found["cube"]
    right, _used = aps_ifu_positions.gaia_column(image, wcs, stars["ra"], stars["dec"], found["east"],
                                                 found["north"], cube)
    right = right or found.get("plate")
    if right not in ("FIBRE", "TARG") or right == cube:
        return None
    sign = -1.0 if cube == "FIBRE" else 1.0          # cube = right + (cube pair - right pair); east, north = TARG - FIBRE
    move = sign * found["east"], sign * found["north"]
    move_stars(stars, *move)
    return move


def galaxies_near(galaxies, ra, dec, radius_deg):
    """the galaxies of a table whose ellipse can reach a cone: a whole-sky table is cut to one field first"""
    if not galaxies:
        return []
    table = np.asarray([g[:3] for g in galaxies], float)
    centres = SkyCoord(table[:, 0] * u.deg, table[:, 1] * u.deg)
    apart = SkyCoord(ra * u.deg, dec * u.deg).separation(centres).deg
    return [galaxies[i] for i in np.flatnonzero(apart <= radius_deg + table[:, 2] / 3600.0)]


# ---------------------------------------------------------------------- matching
def match_stars(ra, dec, stars):
    """(index of the star of every detection or -1, field offset (east, north) in arcsec or None).

    With three matches or more the median offset is applied to the star positions, in place, and the
    detections are matched again with the smaller radius.
    """
    index = catalog.match(ra, dec, stars["ra"], stars["dec"])
    offset = catalog.field_offset(ra, dec, stars["ra"], stars["dec"])
    if offset is None:
        return index, None
    moved = SkyCoord(stars["ra"] * u.deg, stars["dec"] * u.deg).spherical_offsets_by(offset[0] * u.arcsec,
                                                                                   offset[1] * u.arcsec)
    stars["ra"], stars["dec"] = np.asarray(moved.ra.deg), np.asarray(moved.dec.deg)
    return catalog.match(ra, dec, stars["ra"], stars["dec"], catalog.MATCH_RADIUS_OFFSET), offset


def star_peaks(stars, image, wcs):
    """[(index, east, north)]: for every star inside the data that has a clear light peak within PEAK_SEARCH, the
    offset in arcsec of that light from its position.

    The light is the image less its median over 8 arcsec; a peak counts when it stands STAR_SIGMA times the spread of
    that image above zero. Its place is the centroid of the light within PEAK_CORE of the highest point."""
    scale = pixel_scale(wcs)
    have = np.isfinite(image)
    if not len(stars["ra"]) or not have.any():
        return []
    values = np.where(have, image, np.median(image[have]))
    excess = ndimage.gaussian_filter(values, 0.8 / scale) - ndimage.median_filter(values, max(3, int(8.0 / scale)))
    spread = 1.4826 * float(np.median(np.abs(excess[have] - np.median(excess[have]))))
    yy, xx = np.indices(image.shape)
    out = []
    for index, (ra, dec) in enumerate(zip(stars["ra"], stars["dec"])):
        x, y = [float(v) for v in wcs.world_to_pixel_values(ra, dec)]
        if not (0 <= x <= image.shape[1] - 1 and 0 <= y <= image.shape[0] - 1) or not have[int(round(y)), int(round(x))]:
            continue
        near = (np.hypot(xx - x, yy - y) <= PEAK_SEARCH / scale) & have
        py, px = np.unravel_index(np.argmax(np.where(near, excess, -np.inf)), image.shape)
        if not excess[py, px] > aps_ifu_positions.STAR_SIGMA * spread or np.hypot(px - x, py - y) * scale > PEAK_SEARCH - 0.5:
            continue            # no clear light, or only the flank of light further out
        core = (np.hypot(xx - px, yy - py) <= PEAK_CORE / scale) & have
        weight = np.clip(excess[core], 0.0, None)
        pra, pdec = [float(v) for v in wcs.pixel_to_world_values(float(np.sum(xx[core] * weight) / weight.sum()),
                                                                  float(np.sum(yy[core] * weight) / weight.sum()))]
        out.append((index, (pra - ra) * np.cos(np.radians(dec)) * 3600.0, (pdec - dec) * 3600.0))
    return out


def peak_offset(stars, image, wcs):
    """(east, north) in arcsec of the light of the stars from their positions, for fields with too few detected stars
    for a field offset; None unless two stars or more show a clear peak (star_peaks) and agree within PEAK_AGREE."""
    found = np.array([(east, north) for _index, east, north in star_peaks(stars, image, wcs)])
    if len(found) < 2:
        return None
    median = np.median(found, axis=0)
    agree = np.hypot(*(found - median).T) <= PEAK_AGREE
    if agree.sum() < 2:
        return None
    east, north = np.median(found[agree], axis=0)
    return float(east), float(north)


def move_stars(stars, east, north):
    """move the star positions, in place, by (east, north) arcsec"""
    moved = SkyCoord(stars["ra"] * u.deg, stars["dec"] * u.deg).spherical_offsets_by(east * u.arcsec,
                                                                                   north * u.arcsec)
    stars["ra"], stars["dec"] = np.asarray(moved.ra.deg), np.asarray(moved.dec.deg)


# ---------------------------------------------------------------------- apertures
def patch_angle(wcs, ra, dec, pa):
    """the patch-table angle (degrees from +x towards +y of the image) of a position angle E of N"""
    centre = SkyCoord(ra * u.deg, dec * u.deg)
    along = centre.directional_offset_by(pa * u.deg, 10.0 * u.arcsec)
    x0, y0 = wcs.world_to_pixel(centre)
    x1, y1 = wcs.world_to_pixel(along)
    return float(np.degrees(np.arctan2(y1 - y0, x1 - x0)) % 180.0)


def ellipse_pixels(wcs, shape, ra, dec, a_arcsec, b_arcsec, angle):
    """pixels inside an ellipse of full axes a, b (arcsec) at the patch-table angle"""
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    x0, y0 = wcs.world_to_pixel(SkyCoord(ra * u.deg, dec * u.deg))
    scale = pixel_scale(wcs)
    theta = np.radians(angle)
    along = (xx - x0) * np.cos(theta) + (yy - y0) * np.sin(theta)
    across = -(xx - x0) * np.sin(theta) + (yy - y0) * np.cos(theta)
    a, b = max(a_arcsec / 2.0 / scale, 1e-6), max(b_arcsec / 2.0 / scale, 1e-6)
    return (along / a) ** 2 + (across / b) ** 2 <= 1.0


# ---------------------------------------------------------------------- whole-field target
def covering_galaxy(galaxies, wcs, valid):
    """(galaxy, fraction) of the catalogued galaxy that covers the largest part of the valid pixels, when
    that part is COVERED or more; else (None, largest part)"""
    best, part = None, 0.0
    total = int(valid.sum())
    for galaxy in galaxies if total else ():
        ra, dec, semi, ba, pa = galaxy[:5]
        inside = ellipse_pixels(wcs, valid.shape, ra, dec, 2 * semi, 2 * semi * ba, patch_angle(wcs, ra, dec, pa))
        fraction = float((inside & valid).sum()) / total
        if fraction > part:
            best, part = galaxy, fraction
    return (best if part >= COVERED else None), part


def source_fraction(segmap, valid, star_labels=()):
    """fraction of the valid pixels in detections that are not stars"""
    total = int(valid.sum())
    if segmap is None or not total:
        return 0.0
    used = (segmap > 0) & ~np.isin(segmap, list(star_labels)) & valid
    return float(used.sum()) / total


def class_position(image, valid, wcs, galaxy, stars, fwhm):
    """(ra, dec) of the brightest region, clear of stars, of a galaxy ellipse that has data; None if none"""
    from scipy.ndimage import uniform_filter
    ra, dec, semi, ba, pa = galaxy[:5]
    inside = ellipse_pixels(wcs, valid.shape, ra, dec, 2 * semi, 2 * semi * ba, patch_angle(wcs, ra, dec, pa))
    use = inside & valid
    for i in range(len(stars["ra"])):
        d = 2 * float(catalog.mask_radius(stars["g"][i], fwhm))
        use &= ~ellipse_pixels(wcs, valid.shape, stars["ra"][i], stars["dec"][i], d, d, 0.0)
    if not use.any():
        return None
    size = max(1, int(round(5.0 / pixel_scale(wcs))))
    total = uniform_filter(np.where(use, np.nan_to_num(image), 0.0), size)
    count = uniform_filter(use.astype(float), size)
    mean = np.where(use & (count > 0.5), total / np.maximum(count, 1e-9), -np.inf)
    if not np.isfinite(mean).any():
        mean = np.where(use, np.nan_to_num(image), -np.inf)
    y, x = np.unravel_index(int(np.argmax(mean)), mean.shape)
    sky = wcs.pixel_to_world(float(x), float(y)).icrs
    return float(sky.ra.deg), float(sky.dec.deg)


# ---------------------------------------------------------------------- mask discs
def choose_masks(apertures, stars, image, valid, wcs, fwhm, eligible=None):
    """which stars get a mask row, and what was left out.

    ``apertures``: list of (pixel mask, index of the aperture's own star or -1). A star gets a disc of radius
    mask_radius(G) when the disc touches an aperture that is not its own. Where the discs would take more than
    AREA_CAP of an aperture, those of highest contrast (star flux over the light around the star) are kept.
    ``eligible(n, i)``: whether star i may be cut from aperture n; default: from every aperture that is not its own.
    Returns (chosen {star index: radius}, crowded aperture indices, removed fraction per aperture).
    """
    if eligible is None:
        def eligible(n, i):
            return apertures[n][1] != i
    discs = {}
    contrast = {}
    for i in range(len(stars["ra"])):
        radius = float(catalog.mask_radius(stars["g"][i], fwhm))
        disc = ellipse_pixels(wcs, valid.shape, stars["ra"][i], stars["dec"][i], 2 * radius, 2 * radius, 0.0)
        ring = ellipse_pixels(wcs, valid.shape, stars["ra"][i], stars["dec"][i], 2 * radius + 6, 2 * radius + 6,
                              0.0) & ~disc & valid
        if not any(np.any(disc & mask & valid) for n, (mask, _star) in enumerate(apertures) if eligible(n, i)):
            continue
        discs[i] = (disc, radius)
        light = float(np.median(image[ring])) if ring.any() else 0.0
        g = stars["g"][i] if np.isfinite(stars["g"][i]) else 21.0
        floor = float(np.nanstd(image[valid])) * 1e-3 + 1e-30
        contrast[i] = 10 ** (-0.4 * g) / max(light, floor)

    chosen = {}
    cut = [np.zeros(valid.shape, bool) for _ in apertures]
    crowded = set()
    for i in sorted(discs, key=lambda k: (-contrast[k], k)):
        disc, radius = discs[i]
        trial = []
        for n, (mask, star) in enumerate(apertures):
            new = cut[n] | (disc & mask & valid) if eligible(n, i) else cut[n]
            area = int((mask & valid).sum())
            if area and new.sum() > AREA_CAP * area and new.sum() > cut[n].sum():
                crowded.add(n)
                break
            trial.append(new)
        else:
            chosen[i] = radius
            cut = trial
    removed = [float(c.sum()) / max(int((mask & valid).sum()), 1) for c, (mask, _) in zip(cut, apertures)]
    return chosen, sorted(crowded), removed


# ---------------------------------------------------------------------- the field
class FieldRules:
    """what one field's preparation knows about its stars and its whole-field target.

    ``apply`` edits the patch table made by the segmentation; ``class_area`` and ``star_classes`` are used by
    the classification that follows.
    """

    final_apertures = False     # True: the ellipses of the rows are what the stages extract (no size factor)
    excluded = None             # {star: radius arcsec}: the stars masked before sizing (seg2d_star_mask), else None
    seen = None                 # which stars show their own light peak (seg2d_star_mask)
    where = None                # 'field' or 'wing' of every star kept, once the footprint is known (restrict)
    known_extended = ()         # [(aperture, bool)]: rows whose detection already tells whether they are extended

    def __init__(self, infile, wcs, shape, outpath, headname, use_gaia=False, field_target="current",
                 galaxy_table=None, chi2_margin=9.0, query=catalog.query_gaia, star_patches=False):
        if field_target not in ("current", "galaxy"):
            raise ValueError("seg2d_field_target must be 'current' or 'galaxy', not %r" % field_target)
        self.wcs, self.shape = wcs, shape
        self.infile = infile
        self.outpath, self.headname = Path(outpath), headname
        self.use_gaia, self.field_target, self.chi2_margin = use_gaia, field_target, float(chi2_margin)
        self.galaxies = galaxies_near(load_galaxies(galaxy_table), *field_cone(wcs, shape)) if galaxy_table else []
        self.stars = dict(ra=np.array([]), dec=np.array([]), g=np.array([]),
                          source_id=np.array([], np.int64), provenance={})
        if use_gaia:
            saved = self.outpath / (headname + "_gaia.json")        # made once per field; a rerun takes the same stars
            had = saved.is_file()
            self.stars = stars_of_field(wcs, shape, observation_mjd(infile), saved, self.galaxies, query=query)
            origin = self.stars["provenance"]
            print("Gaia catalogue: %s" % ("NONE for this field: a later run may find stars and give other patches"
                                          if "error" in origin else "%s of %s (%s)" % (
                                              "the one saved with the products" if had else "queried and saved",
                                              origin.get("date"), origin.get("service"))))
        self.star_patches = bool(star_patches)
        self.position = aps_ifu_positions.record([str(infile)]) if self.star_patches and use_gaia else None
        self.moved = None          # (east, north) arcsec applied to the stars for the cube's position pair
        self.added = []            # stars that got a patch of their own
        self.peak = None           # (east, north) arcsec from the light of the stars, with no field offset
        self.keep_field = False
        self.rule = "none"
        self.class_radec = None
        self.offset = None
        self.matched = []          # (ra, dec, star index) of the detections that are stars
        self.fwhm = None           # of the white image, arcsec, once known
        self.masks = {}
        self.removed = []
        self.crowded = []
        self.plain = None          # the patch table as the segmentation made it
        self.image = None

    def sidecar(self):
        return self.outpath / (self.headname + "_gaia_sources.fits")

    def star_pixels(self):
        """(x, y) of the stars on the image"""
        if not len(self.stars["ra"]):
            return []
        x, y = self.wcs.world_to_pixel(SkyCoord(self.stars["ra"] * u.deg, self.stars["dec"] * u.deg))
        return list(zip(np.atleast_1d(x).tolist(), np.atleast_1d(y).tolist()))

    def place_stars(self, image):
        """the star positions in the frame of the cube, from the light of the stars where that says (before a
        detection: aps_ifu_starmask)"""
        self.moved = shift_to_cube(self.stars, aps_ifu_positions.record([str(self.infile)]), image, self.wcs)
        self.peak = peak_offset(self.stars, image, self.wcs)
        if self.peak is not None:
            move_stars(self.stars, *self.peak)

    def restrict(self, footprint, radii_pix):
        """drop every Gaia entry outside the observed footprint: it is no source, gets no row and is not counted. A
        bright star just outside whose disc reaches in is kept as 'wing' (aps_ifu_starmask.on_footprint)"""
        from PyAPS.aps_ifu_starmask import on_footprint        # aps_ifu_starmask imports this module
        place = on_footprint(self.stars, self.wcs, footprint, radii_pix)
        keep = place != ""
        for name in ("ra", "dec", "g", "source_id", "point_like"):
            if name in self.stars:
                self.stars[name] = self.stars[name][keep]
        self.where = place[keep]
        others = self.stars.get("others")
        if others is not None and len(others["ra"]):
            inside = on_footprint(others, self.wcs, footprint, np.zeros(len(others["ra"]))) == "field"
            self.stars["others"] = {name: value[inside] for name, value in others.items()}

    def exclude(self, radii, seen):
        """the stars that get a mask row whatever the apertures are; `radii` {star: radius arcsec}"""
        self.excluded, self.seen = dict(radii), np.asarray(seen, bool)

    def apply(self, patch_table, image, segmap=None, labels=None, fwhm=None):
        """the patch table with the whole-field target settled and the mask rows added.

        ``image``: the white image; ``segmap``/``labels``: the segmentation map and, for every T row in table
        order, its label in that map.
        """
        fwhm = float(fwhm) if fwhm and np.isfinite(fwhm) else catalog.REFERENCE_FWHM
        self.fwhm = fwhm
        valid = np.isfinite(image) & (image != 0)
        rows = np.flatnonzero(patch_table["type"] == "T")
        ra = np.asarray(patch_table["RA_icrs"], float)[rows]
        dec = np.asarray(patch_table["DEC_icrs"], float)[rows]
        fixed = self.excluded is not None       # positions settled before the detection
        if self.use_gaia and self.where is None and len(self.stars["ra"]):
            from PyAPS.aps_ifu_starmask import radii_arcsec
            from PyAPS.aps_ifu_segment import field_outline
            self.restrict(field_outline(valid), radii_arcsec(self.stars, fwhm) / pixel_scale(self.wcs))
        if self.star_patches and self.moved is None:
            self.moved = shift_to_cube(self.stars, self.position, np.where(valid, image, np.nan), self.wcs)
        if fixed:
            index, self.offset = catalog.match(ra, dec, self.stars["ra"], self.stars["dec"]), None
        else:
            index, self.offset = match_stars(ra, dec, self.stars)
        if self.star_patches and self.offset is None:
            self.peak = peak_offset(self.stars, np.where(valid, image, np.nan), self.wcs)
            if self.peak is not None:
                move_stars(self.stars, *self.peak)
                index, _unused = match_stars(ra, dec, self.stars)
        self.matched = [(float(ra[k]), float(dec[k]), int(index[k])) for k in range(len(rows)) if index[k] >= 0]
        drop = []
        self.plain, self.image = patch_table.copy(), image
        if self.field_target == "galaxy":
            galaxy, _ = covering_galaxy(self.galaxies, self.wcs, valid)
            if galaxy is not None:
                gra, gdec, semi, ba, pa = galaxy[:5]
                patch_table["RA_icrs"][0], patch_table["DEC_icrs"][0] = gra, gdec
                patch_table["A_world"][0] = 2 * semi / 3600.0
                patch_table["B_world"][0] = 2 * semi * ba / 3600.0
                patch_table["angle"][0] = patch_angle(self.wcs, gra, gdec, pa)
                self.keep_field, self.rule = True, "catalogue"
                self.class_radec = class_position(image, valid, self.wcs, galaxy, self.stars, fwhm)
                if len(rows):
                    centre = SkyCoord(gra * u.deg, gdec * u.deg)
                    near = centre.separation(SkyCoord(ra * u.deg, dec * u.deg)).arcsec <= CENTRE_MERGE
                    drop = [int(rows[k]) for k in np.flatnonzero(near & (index < 0))]
            else:
                stars = [] if labels is None else [labels[k] for k in range(len(rows)) if index[k] >= 0]
                if source_fraction(segmap, valid, stars) >= COVERED:
                    self.keep_field, self.rule = True, "segmentation"
        if drop:
            patch_table.remove_rows(drop)
        if self.use_gaia and len(self.stars["ra"]):
            patch_table = self._add_masks(patch_table, image, valid, fwhm)
        self.write()
        return patch_table

    def _star_of(self, ra, dec):
        for mra, mdec, star in self.matched:
            if abs(mra - ra) * np.cos(np.radians(dec)) * 3600 < 0.01 and abs(mdec - dec) * 3600 < 0.01:
                return star
        return -1

    def _add_masks(self, patch_table, image, valid, fwhm):
        types = np.asarray(patch_table["type"])
        n_targets = int((types == "T").sum())
        field_used = self.keep_field or n_targets == 0
        apertures, extended, centres = [], [], []
        if self.excluded is not None:
            self.masks, self.crowded, self.removed = dict(self.excluded), [], []
            return self._mask_rows(patch_table, int(np.max(patch_table["id"])) + 1)
        for row in patch_table:
            if row["type"] == "C" and not field_used:
                continue
            star = self._star_of(float(row["RA_icrs"]), float(row["DEC_icrs"])) if row["type"] == "T" else -1
            if star >= 0:
                continue          # a star's own target is analysed as a star: nothing is cut from it
            factor = 1.0 if row["type"] == "C" or self.final_apertures else \
                aperture_factor(row, n_targets, not field_used)
            mask = ellipse_pixels(self.wcs, valid.shape, float(row["RA_icrs"]), float(row["DEC_icrs"]),
                                  float(row["A_world"]) * 3600 * factor, float(row["B_world"]) * 3600 * factor,
                                  float(row["angle"]))
            apertures.append((mask, -1))
            if self.star_patches:
                x, y = self.wcs.world_to_pixel(SkyCoord(float(row["RA_icrs"]) * u.deg, float(row["DEC_icrs"]) * u.deg))
                known = self._known_extended(row)
                extended.append(row["type"] == "C" or
                                (self._extended(image, float(x), float(y), mask, fwhm) if known is None else known))
                centres.append((float(x), float(y)))
        eligible = self._eligible(apertures, extended, centres, fwhm) if self.star_patches else None
        self.masks, self.crowded, self.removed = choose_masks(apertures, self.stars, image, valid,
                                                              self.wcs, fwhm, eligible)
        next_id = int(np.max(patch_table["id"])) + 1
        if self.star_patches:
            found = {star for _ra, _dec, star in self.matched}
            self.added = sorted(set(self.masks) - found, key=lambda k: int(self.stars["source_id"][k]))
            for star in self.added:
                diameter = 2 * self.masks[star] / 3600.0
                patch_table.add_row([next_id, self.stars["ra"][star], self.stars["dec"][star], diameter, diameter,
                                     0.0, STAR_PATCH_FLAG, "T"])
                next_id += 1
        return self._mask_rows(patch_table, next_id)

    def _mask_rows(self, patch_table, next_id):
        for star in sorted(self.masks, key=lambda k: int(self.stars["source_id"][k])):
            diameter = 2 * self.masks[star] / 3600.0
            patch_table.add_row([next_id, self.stars["ra"][star], self.stars["dec"][star], diameter, diameter,
                                 0.0, MASK_FLAG, "M"])
            next_id += 1
        return patch_table

    def _known_extended(self, row):
        own = [float(row["RA_icrs"]), float(row["DEC_icrs"]), float(row["A_world"]) * 3600.0,
               float(row["B_world"]) * 3600.0, float(row["angle"])]
        for aperture, extended in self.known_extended:
            if np.allclose(aperture, own, rtol=0.0, atol=1e-7):
                return extended
        return None

    def _extended(self, image, x, y, region, fwhm):
        """whether the light of a patch is wider than a point source's (aps_ifu_exclusion, the same measure)"""
        from PyAPS.aps_ifu_exclusion import COMPACT_WIDTH, light_width     # aps_ifu_exclusion imports this module
        psf_pix = fwhm / pixel_scale(self.wcs)
        data = np.where(np.isfinite(image) & (image != 0), image, np.nan)
        return light_width(data, x, y, region, psf_pix) > COMPACT_WIDTH * psf_pix

    def _eligible(self, apertures, extended, centres, fwhm):
        """eligible(n, i) of choose_masks: a point-like star is cut only from an extended patch that contains it and
        is not centred on it"""
        x, y = [np.array(v) for v in zip(*self.star_pixels())] if len(self.stars["ra"]) else (np.array([]),) * 2
        apart = max(catalog.MATCH_RADIUS, fwhm) / pixel_scale(self.wcs)
        point = self.stars.get("point_like", np.ones(len(x), bool))

        def eligible(n, i):
            mask, (cx, cy) = apertures[n][0], centres[n]
            col, row = int(round(float(x[i]))), int(round(float(y[i])))
            inside = 0 <= row < mask.shape[0] and 0 <= col < mask.shape[1] and bool(mask[row, col])
            return bool(point[i] and extended[n] and inside and np.hypot(x[i] - cx, y[i] - cy) > apart)

        return eligible

    def label_candidates(self, table):
        """add to a table of line candidates (RA_icrs, DEC_icrs) the columns ``label``, ``promote``,
        ``star_source_id`` and ``star_sep_arcsec`` (aps_ifu_catalog.label_candidates, with the positions this
        field uses). Nothing is removed. Without a catalogue no column is added, so that "not on a star" is never
        claimed when it is unknown."""
        if not self.use_gaia or "error" in self.stars["provenance"]:
            return table
        n = len(self.stars["ra"])
        stars = Table(dict(ra=self.stars["ra"], dec=self.stars["dec"], ref_epoch=np.full(n, 2016.0),
                           pmra=np.zeros(n), pmdec=np.zeros(n), phot_g_mean_mag=self.stars["g"],
                           source_id=self.stars["source_id"]))
        found = catalog.label_candidates(np.asarray(table["RA_icrs"], float), np.asarray(table["DEC_icrs"], float),
                                         stars, [catalog.STAR] * n, 51544.5, self.fwhm or catalog.REFERENCE_FWHM)
        table["label"] = np.array([f["label"] for f in found], dtype="U4")
        table["promote"] = np.array([f["promote"] for f in found], bool)
        table["star_source_id"] = np.array([f["source_id"] or 0 for f in found], np.int64)
        table["star_sep_arcsec"] = np.array([f["separation"] for f in found], float)
        return table

    def field_usable(self, row):
        """True unless the whole-field target was kept by a field rule and its redshift cannot be right: no
        galaxy or quasar rank (the fit failed, for one), or the best of them beyond FIELD_ZMAX. The catalogue
        redshift of the galaxy is not used."""
        if not self.keep_field:
            return True
        for name, z in zip(class_names(row["CLASS"]), np.ravel(np.asarray(row["Z"], float))):
            if name in GALAXY_CLASSES:
                return bool(np.isfinite(z) and z <= FIELD_ZMAX)
        return False

    def fall_back(self, patch_table):
        """the classified patch table with the whole-field target as it is without a field rule.

        The rows of the segmentation come back (the field target in its own place, targets at the galaxy centre
        too) and the mask rows are made for them. A target keeps its class and redshift; the field target and
        the rows that come back have none yet, for the caller to classify.
        """
        print("WARNING: the whole-field redshift is not usable: no whole-field target from the %s rule" % self.rule)
        self.keep_field, self.class_radec, self.rule = False, None, "fallback"
        new = self.plain.copy()
        if self.use_gaia and len(self.stars["ra"]):
            new = self._add_masks(new, self.image, np.isfinite(self.image) & (self.image != 0), self.fwhm)
        for name in ("Z", "ZERR", "ZWARN", "CLASS"):
            old = patch_table[name]
            blank = "" if old.dtype.kind in "SU" else np.nan
            new[name] = np.full((len(new),) + old.shape[1:], blank, dtype=old.dtype)
        done = {(str(r["type"]).strip(), int(r["id"])): i for i, r in enumerate(patch_table)}
        for i, row in enumerate(new):
            key = (str(row["type"]).strip(), int(row["id"]))
            if key[0] == "T" and key in done:
                for name in ("Z", "ZERR", "ZWARN", "CLASS"):
                    new[name][i] = patch_table[name][done[key]]
        self.write()
        return new

    def class_area(self, row):
        """(ra, dec) at which to take the spectrum for class and redshift of a patch-table row"""
        if row["type"] == "C" and self.class_radec is not None:
            return self.class_radec
        return float(row["RA_icrs"]), float(row["DEC_icrs"])

    def is_star(self, row):
        return row["type"] == "T" and self._star_of(float(row["RA_icrs"]), float(row["DEC_icrs"])) >= 0

    def keep_classes(self, row, classes, chi2=None):
        """for a detection on a star: which of redrock's ranked classes stay.

        Galaxy and quasar ranks are dropped only when STAR is the best class, or its chi2 is within
        ``chi2_margin`` of the best (9, redrock's min_deltachi2; it needs the patch noise to include the
        shared-fibre factor). Otherwise everything stays and the star's mask row is withdrawn.
        """
        names = class_names(classes)
        chi2 = None if chi2 is None else np.ravel(np.asarray(chi2, float))
        keep = np.ones(len(names), bool)
        if not self.is_star(row):
            return keep
        stars = [k for k, c in enumerate(names) if c in STAR_CLASSES]
        wins = bool(stars) and stars[0] == 0
        if not wins and stars and self.chi2_margin > 0 and chi2 is not None and len(chi2) == len(names):
            wins = float(chi2[stars[0]]) - float(chi2[0]) <= self.chi2_margin
        if wins:
            keep = np.array([c not in GALAXY_CLASSES for c in names])
        return keep

    def write(self):
        """the stars of the field, what was done with each and where they came from"""
        n = len(self.stars["ra"])
        matched = {star for _, _, star in self.matched}
        table = Table()
        table["source_id"] = np.asarray(self.stars["source_id"], np.int64)
        table["ra"] = np.asarray(self.stars["ra"], float)
        table["dec"] = np.asarray(self.stars["dec"], float)
        table["g"] = np.asarray(self.stars["g"], float)
        table["detected"] = np.array([i in matched for i in range(n)], bool)
        table["mask_radius"] = np.array([self.masks.get(i, 0.0) for i in range(n)], float)
        if self.star_patches:
            table["own_patch_added"] = np.array([i in self.added for i in range(n)], bool)
        if self.excluded is not None:
            table["excluded"] = np.array([i in self.excluded for i in range(n)], bool)
            table["light_seen"] = self.seen if len(self.seen) == n else np.zeros(n, bool)
        table["place"] = np.asarray(self.where if self.where is not None else ["field"] * n, dtype="U5")
        table["moving"] = np.ones(n, bool)          # only moving sources are stars here (the others: HDU NOTMOVING)
        hdu = fits.table_to_hdu(table)
        provenance = self.stars["provenance"]
        header = hdu.header
        state = "off" if not self.use_gaia else ("failed" if "error" in provenance else "ok")
        header["GAIACAT"] = (state, "Gaia catalogue: off, ok or failed")
        for key, name in (("GAIAREL", "release"), ("GAIADATE", "date"), ("GAIASRV", "service"),
                          ("GAIASUM", "sha256"), ("GAIAQRY", "query"), ("GAIAERR", "error")):
            if name in provenance:
                header[key] = " ".join(str(provenance[name]).split()).encode("ascii", "replace").decode()[:1000]
        if self.offset is not None:
            header["GAIADE"], header["GAIADN"] = self.offset
        if self.peak is not None:
            header["GAIAPKE"], header["GAIAPKN"] = self.peak        # from the light of the stars on the image
        if self.moved is not None:
            header["GAIAMVE"], header["GAIAMVN"] = self.moved      # for the cube's pair of fibre positions
        header["STARMASK"] = ("on" if self.excluded is not None else "off", "stars masked before sizing")
        header["FIELDTGT"] = (self.rule, "why the whole-field target is kept")
        header["CHI2MARG"] = (self.chi2_margin, "chi2 margin of the star over a galaxy")
        header["AREACUT"] = (max(self.removed, default=0.0), "largest fraction of an aperture cut")
        header["CROWDED"] = (len(self.crowded), "apertures with mask discs left out")
        others = self.stars.get("others") or dict(ra=[], dec=[], g=[], source_id=[])
        rest = fits.table_to_hdu(Table(dict(source_id=np.asarray(others["source_id"], np.int64),
                                            ra=np.asarray(others["ra"], float), dec=np.asarray(others["dec"], float),
                                            g=np.asarray(others["g"], float))))
        rest.name = "NOTMOVING"
        fits.HDUList([fits.PrimaryHDU(), hdu, rest]).writeto(self.sidecar(), overwrite=True, checksum=True)
        if state == "failed":
            print("WARNING: no Gaia catalogue: stars are NOT known in this field (%s)" % self.sidecar().name)
