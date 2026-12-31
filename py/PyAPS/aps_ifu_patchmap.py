"""
Patch map of an IFU field: the spaxels of every patch, kept next to the patch table.

The preparation step writes ``<head>_patchmap.fits`` (``--patch_map True``; off by default) and names it in the
``PATCHMAP`` card of the patch tables. The columns of the tables do not change. The ExGal and Gal stages take the
spaxels of a patch from the map when the table has the card and the map holds the aperture the stage is about to
use; otherwise (no card, no file, an edited row, another aperture factor) they use the ellipse, as without a map.

Layout of the map file:

    extension OWNER    image on the cube grid: the id of the one target that owns a spaxel, 0 for none. Where
                       apertures overlap it is the target with the smallest elliptical radius (the rule of
                       ``--exclusive_spaxels``).
    extension REGIONS  one row per aperture: id, type, the aperture [ra, dec, a arcsec, b arcsec, angle] and its
                       spaxels (0-based flat indices ``y * nx + x``). Apertures may overlap, which the single
                       OWNER layer cannot hold.

With ``seg2d_region = segment`` (aps_ifu_segment) the rows of the detections have AREA set: their spaxels are the
detected area (RULE: 'large' or 'compact'; TRUNCATED: it touches the edge of the field) and the aperture is the
smallest ellipse around it. The stages extract that ellipse, with no size factor; the area is the record of what was
detected (and what "inside a patch" means, area_mask). A patch inside another one (PARENT: the id of
that row, else 0) shares its spaxels with it: both spectra are made from them, so their fluxes must not be added.
PARENTZ (only when parts were classified): 'same' the redshift is the parent's, 'parent' it was taken from a fit at the
parent's redshift that is as good as the best, 'differs' the best fit is elsewhere and was kept, 'none' nothing to
compare; DCHI2PZ: how much worse the fit at the parent's redshift is than the best (chi2 per its value per pixel).
BLEND: the patch holds a component that was not secure enough to be a patch of its own.
LIGHTRA, LIGHTDEC: where the spectrum for the class was taken; BESTCLS: its best class. A large galaxy often has STAR as
a further class; the Gal stage then takes a smaller ellipse round that place (star_core), not the whole galaxy.
"""
import json
import os
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

CARD = "PATCHMAP"
SUFFIX = "_patchmap.fits"
STAR_CORE_FACTOR, STAR_CORE_MIN = 0.5, 10.0     # star_core: share of both axes, and what no axis is cut below (arcsec)
_SAME = 1e-7     # two apertures are one when all five numbers agree to this (deg, arcsec, deg)


def aperture_of(row, factor=1.0):
    """[ra, dec, a arcsec, b arcsec, angle] of a patch-table row, both axes times `factor`"""
    return [float(row["RA_icrs"]), float(row["DEC_icrs"]), float(row["A_world"]) * 3600.0 * factor,
            float(row["B_world"]) * 3600.0 * factor, float(row["angle"])]


def same(one, two):
    """whether two apertures are one"""
    return bool(np.allclose(one, two, rtol=0.0, atol=_SAME))


def _find(apertures, aperture):
    for index, known in enumerate(apertures):
        if same(known, aperture):
            return index
    return None


def _parent(area, rows):
    """id of the parent of an area among `rows` = [(id, type, aperture), ...]"""
    if "parent_aperture" not in area:
        return int(area.get("parent_id", 0))
    if area["parent_aperture"] is None:
        return 0
    found = _find([aperture for _id, _type, aperture in rows], area["parent_aperture"])
    return 0 if found is None else int(rows[found][0])


def id_of(aperture, rows):
    """the id of the first of the table `rows` with this aperture, 0 without one. The classification renumbers the rows
    and splits them by class, so a parent is known by its aperture, never by an earlier id."""
    if aperture is None:
        return 0
    found = _find([aperture_of(row) for row in rows], aperture)
    return 0 if found is None else int(rows[found]["id"])


def name_parents(areas, table):
    """put the aperture of its parent (parent_id: an id of `table`) on every area that has one"""
    for area in areas:
        parent = int(area.get("parent_id", 0) or 0)
        area["parent_aperture"] = next((aperture_of(row) for row in table if parent and int(row["id"]) == parent), None)


def add_classes(areas, table, class_at=()):
    """Give every area the place of its class spectrum (``class_at``: aperture, ra, dec) and the best class of its row in
    the classified `table`, where a row still holds all its classes"""
    from PyAPS.aps_ifu_utils import first_valid_class
    for area in areas:
        for aperture, ra, dec in class_at:
            if same(aperture, area["aperture"]):
                area["light"] = (float(ra), float(dec))
                break
        for row in table:
            if str(row["type"]).strip().upper() != "M" and same(aperture_of(row), area["aperture"]):
                area["best_class"] = first_valid_class(row)
                break


def renumber(outpath, headname, table, areas, header):
    """After the classification: the ids of the final `table` in what was written before it. Returns `header` with the
    id of the whole-field patch (WFID); <head>_seg2d_candidates.fits gets PARENT and <head>_seg2d_summary.json the same
    two."""
    whole = next((id_of(a["aperture"], table) for a in areas if a.get("analysis")), 0)
    header = dict(header, WFID=whole) if "WFID" in header else header
    summary = Path(outpath) / (headname + "_seg2d_summary.json")
    if not summary.is_file():
        return header
    record = json.loads(summary.read_text())
    if record.get("whole_field", {}).get("patch_id"):
        record["whole_field"]["patch_id"] = whole
    listed = record.get(record.get("region") or "", {})
    listed = listed.get("candidates") if isinstance(listed, dict) else None
    for candidate in listed or []:
        candidate["parent_id"] = id_of(candidate.get("parent_aperture"), table)
    path = Path(outpath) / (headname + "_seg2d_candidates.fits")
    if listed and path.is_file():
        with fits.open(path) as hdus:
            hdus[1].data["PARENT"] = [candidate["parent_id"] for candidate in listed]
            hdus.writeto(str(path) + ".tmp", overwrite=True, checksum=True)
        os.replace(str(path) + ".tmp", path)
    summary.write_text(json.dumps(record, indent=1, sort_keys=True))
    return header


def build_regions(infile, rows, areas=()):
    """(regions, owner image, WCS of the cube) for `rows` = [(id, type, aperture), ...].

    The spaxels are selected by `gen_targlist`, the function the stages use, so a region is exactly what the
    ellipse selects. A row whose aperture is that of an entry of `areas` (dict(aperture, spaxels, rule, truncated))
    takes the spaxels of the detected area instead (dict keys parent_id and blend are optional).
    """
    from astropy.coordinates import SkyCoord
    from PyAPS.aps_utils import gen_targlist, normalised_radius

    regions, apertures, sky, wcs2d, shape = [], [], None, None, None
    for patch_id, kind, aperture in rows:
        if _find(apertures, aperture) is not None:
            continue
        ids, _, info, _, wcs = gen_targlist(infile, "IFU", area=list(aperture))
        if wcs2d is None:
            wcs2d = wcs.dropaxis(2)
            shape = (wcs.pixel_shape[1], wcs.pixel_shape[0])
            sky = SkyCoord(info["TARGRA"], info["TARGDEC"], unit="deg")
        apertures.append(list(aperture))
        region = dict(id=int(patch_id), type=str(kind).strip(), aperture=list(aperture),
                      spaxels=np.asarray(ids, dtype=np.int32) - 1)
        found = _find([a["aperture"] for a in areas], aperture)
        if found is not None:
            area = areas[found]
            region.update(spaxels=np.asarray(area["spaxels"], dtype=np.int32), area=True, rule=area["rule"],
                          truncated=bool(area["truncated"]), parent=_parent(area, rows),
                          blend=bool(area.get("blend", False)), parent_z=area.get("parent_z"), analysis=bool(area.get("analysis", False)),
                          light=area.get("light"), best_class=area.get("best_class", ""))
        regions.append(region)

    owner = np.zeros(shape if shape is not None else (0, 0), dtype=np.int32)
    if shape is not None:
        best = np.full(owner.size, np.inf)
        flat = owner.ravel()
        for region in regions:
            if region["type"].upper() != "T" or not region["spaxels"].size:
                continue
            spaxels = region["spaxels"]
            radius = normalised_radius(sky[spaxels], wcs2d, region["aperture"])
            nearer = radius < best[spaxels]
            best[spaxels[nearer]] = radius[nearer]
            flat[spaxels[nearer]] = region["id"]
    return regions, owner, wcs2d


def write_map(path, regions, owner, wcs2d=None, header=None, leftout=None):
    """Write the map file. A source's first region is the one of its own ellipse, so OWNER follows the table."""
    primary = fits.PrimaryHDU()
    primary.header["NX"] = (owner.shape[1], "spaxels along x of the cube")
    primary.header["NY"] = (owner.shape[0], "spaxels along y of the cube")
    for name, value in (header or {}).items():
        primary.header[name] = value
    image = fits.ImageHDU(owner, header=wcs2d.to_header() if wcs2d is not None else None, name="OWNER")
    spaxels = np.empty(len(regions), dtype=object)
    for index, region in enumerate(regions):
        spaxels[index] = np.asarray(region["spaxels"], dtype=np.int32)
    aperture = np.array([r["aperture"] for r in regions], dtype=float).reshape(len(regions), 5)
    columns = [fits.Column(name="ID", format="K", array=np.array([r["id"] for r in regions], dtype=np.int64)),
               fits.Column(name="TYPE", format="1A", array=np.array([r["type"] for r in regions], dtype="U1")),
               fits.Column(name="RA", format="D", unit="deg", array=aperture[:, 0]),
               fits.Column(name="DEC", format="D", unit="deg", array=aperture[:, 1]),
               fits.Column(name="A", format="D", unit="arcsec", array=aperture[:, 2]),
               fits.Column(name="B", format="D", unit="arcsec", array=aperture[:, 3]),
               fits.Column(name="ANGLE", format="D", unit="deg", array=aperture[:, 4]),
               fits.Column(name="NSPAX", format="J", array=np.array([len(s) for s in spaxels], dtype=np.int32)),
               fits.Column(name="AREA", format="L", array=np.array([r.get("area", False) for r in regions], bool)),
               fits.Column(name="RULE", format="8A", array=np.array([r.get("rule", "ellipse") for r in regions], "U8")),
               fits.Column(name="TRUNCATED", format="L",
                           array=np.array([r.get("truncated", False) for r in regions], bool)),
               fits.Column(name="PARENT", format="K",
                           array=np.array([r.get("parent", 0) for r in regions], dtype=np.int64)),
               fits.Column(name="BLEND", format="L", array=np.array([r.get("blend", False) for r in regions], bool)),
               fits.Column(name="ANALYSIS", format="L",
                           array=np.array([r.get("analysis", False) for r in regions], bool)),
               fits.Column(name="LIGHTRA", format="D", unit="deg",
                           array=np.array([(r.get("light") or (np.nan, np.nan))[0] for r in regions], dtype=float)),
               fits.Column(name="LIGHTDEC", format="D", unit="deg",
                           array=np.array([(r.get("light") or (np.nan, np.nan))[1] for r in regions], dtype=float)),
               fits.Column(name="BESTCLS", format="8A", array=np.array([r.get("best_class", "") for r in regions], "U8")),
               fits.Column(name="SPAXELS", format="PJ()", array=spaxels)]
    checks = [r.get("parent_z") or {} for r in regions]
    if any(checks):             # the redshift of a part against its parent (aps_ifu_parentz)
        columns[-1:-1] = [
            fits.Column(name="PARENTZ", format="7A", array=np.array([c.get("status", "") for c in checks], "U7")),
            fits.Column(name="DCHI2PZ", format="E", array=np.array(
                [np.nan if c.get("worse") is None else c["worse"] for c in checks], dtype=np.float32))]
    table = fits.BinTableHDU.from_columns(columns, name="REGIONS")
    hdus = [primary, image, table]
    if leftout is not None:
        hdus.append(fits.ImageHDU(np.asarray(leftout, np.int16),
                                  header=wcs2d.to_header() if wcs2d is not None else None, name="LEFTOUT"))
    fits.HDUList(hdus).writeto(str(path), overwrite=True, checksum=True)


def _mark(table_path, name):
    """set (or remove, name None) the card in the table header; columns and rows are not touched"""
    with fits.open(str(table_path)) as hdul:
        if name is None and CARD not in hdul[1].header:
            return
        if name is None:
            del hdul[1].header[CARD]
        else:
            hdul[1].header[CARD] = (name, "spaxels of the patches (aps_ifu_patchmap)")
        hdul.writeto(str(table_path) + ".patchmap.tmp", overwrite=True, checksum=True)
    Path(str(table_path) + ".patchmap.tmp").replace(table_path)


def stage_rows(patch_file, areas=()):
    """[(id, type, aperture), ...]: every aperture the ExGal and Gal stages take from the rows of `patch_file`
    with their default settings. Mask rows are cut with their ellipses and have no region; the rows of a detected area
    get no factor."""
    from PyAPS.aps_ifu_Gal import resolve_gal_aperture_factor
    from PyAPS.aps_ifu_size import aperture_factor, count_target_sources, isophotal_apertures
    from PyAPS.aps_ifu_utils import load_and_split_patch_file

    table, ctarg_excluded = load_and_split_patch_file(str(patch_file))
    isophotal = isophotal_apertures(str(patch_file))
    gal = resolve_gal_aperture_factor(None, False)
    n_targets = count_target_sources(table)
    rows = [row for row in table if str(row["type"]).strip().upper() != "M"]
    out = [(row["id"], row["type"], aperture_of(row)) for row in rows]          # the ellipses of the table first
    for row in rows:
        if _find([a["aperture"] for a in areas], aperture_of(row)) is not None:
            continue
        exgal = aperture_factor(row, n_targets, ctarg_excluded, isophotal)
        out += [(row["id"], row["type"], aperture_of(row, factor)) for factor in (exgal, gal) if factor != 1.0]
    return out


def write_for_tables(infile, outpath, headname, patch_file, other_tables=(), areas=(), header=None, leftout=None):
    """Write ``<headname>_patchmap.fits`` for the rows of `patch_file` and name it in the card of `patch_file` and
    of `other_tables`. FITS tables only. Returns the path of the map, or None."""
    tables = [Path(p) for p in (patch_file, *other_tables)]
    tables = [p for p in tables if p.suffix in (".fit", ".fits") and p.is_file()]
    if not tables:
        print("WARNING: no patch map: the patch table is not a FITS file")
        return None
    path = Path(outpath) / (headname + SUFFIX)
    regions, owner, wcs2d = build_regions(infile, stage_rows(patch_file, areas), areas)
    write_map(path, regions, owner, wcs2d, header, leftout)
    for table in tables:
        _mark(table, path.name)
    print("INFO: patch map written: %s (%d regions)" % (path, len(regions)))
    return path


def clear(outpath, headname, tables):
    """Remove the map of an earlier run and the card that names it (preparation without a map)."""
    Path(outpath, headname + SUFFIX).unlink(missing_ok=True)
    for table in map(Path, tables):
        if table.suffix in (".fit", ".fits") and table.is_file():
            _mark(table, None)


class PatchRegions:
    """The regions of the map a patch table names; empty when there is none."""

    def __init__(self, patch_file=None):
        self.apertures, self.spaxels, self.area, self.path = [], [], [], None
        self.light, self.best_class = [], []
        self.analysis, self.keep_stars = [], False       # analysis: the row's spaxels are its analysis area
        path = Path(str(patch_file)) if patch_file is not None else None
        if path is None or path.suffix not in (".fit", ".fits") or not path.is_file():
            return
        name = fits.getheader(str(path), 1).get(CARD)
        if not name:
            return
        self.path = path.parent / str(name).strip()
        if not self.path.is_file():
            print("WARNING: patch map %s named by %s is missing; the ellipses of the table are used"
                  % (self.path.name, path.name))
            return
        table = Table.read(str(self.path), hdu="REGIONS")
        self.keep_stars = bool(fits.getheader(str(self.path), 0).get("KEEPSTAR", False))
        for row in table:
            self.apertures.append([float(row[c]) for c in ("RA", "DEC", "A", "B", "ANGLE")])
            self.spaxels.append(np.asarray(row["SPAXELS"], dtype=np.int64))
            self.area.append(bool(row["AREA"]) if "AREA" in table.colnames else False)
            self.analysis.append(bool(row["ANALYSIS"]) if "ANALYSIS" in table.colnames else False)
            known = "BESTCLS" in table.colnames
            self.light.append((float(row["LIGHTRA"]), float(row["LIGHTDEC"])) if known else (np.nan, np.nan))
            self.best_class.append(str(row["BESTCLS"]).strip().upper() if known else "")

    def aps_ids(self, aperture):
        """APS_IDs of the spaxels of `aperture`, or None when the map does not hold this aperture"""
        index = _find(self.apertures, aperture)
        return None if index is None else (self.spaxels[index] + 1).astype(np.int32)


    def for_row(self, row, aperture):
        """(APS_IDs or None, aperture, is_area) for a table row whose stage would take the ellipse `aperture`: a row
        of a detected area takes its own ellipse without the stage's size factor; else the region of `aperture`"""
        own = aperture_of(row)
        index = _find(self.apertures, own)
        if index is not None and self.analysis[index]:      # an analysis area of its own, not the ellipse
            return (self.spaxels[index] + 1).astype(np.int32), own, True
        if index is not None and self.area[index]:
            return None, own, True
        return self.aps_ids(aperture), aperture, False

    def star_core(self, row):
        """The ellipse the Gal stage takes for a row of a detected area whose best class is GALAXY or QSO, or None where
        it takes the whole area: also when the map does not say the best class, and when both axes are short.

        STAR is then a further class of the spectrum at the light of the patch. Half of both axes, as for every row
        before the areas, but not below 10 arcsec, holds a star there; the rest of the galaxy would only be cut into
        bins (1400 for one of 90 arcsec, hours of work)."""
        index = _find(self.apertures, aperture_of(row))
        if index is None or not self.area[index] or self.best_class[index] not in ("GALAXY", "QSO"):
            return None
        ra, dec, a, b, angle = aperture_of(row)
        core = [max(STAR_CORE_FACTOR * axis, min(axis, STAR_CORE_MIN)) for axis in (a, b)]
        if core == [a, b]:
            return None
        if np.all(np.isfinite(self.light[index])):
            ra, dec = self.light[index]
        return [ra, dec, *core, angle]

    def area_mask(self, shape):
        """the pixels of all detected areas (not of their ellipses) on the cube grid `shape`; None without areas"""
        if not any(self.area):
            return None
        mask = np.zeros(shape, bool)
        for spaxels, area in zip(self.spaxels, self.area):
            if area:
                mask.ravel()[spaxels] = True
        return mask


def select(region, aps_ids, area):
    """(aps_ids, area) for the loader: with a region, its spaxels (within the user's aps_ids) and no ellipse"""
    if region is None:
        return aps_ids, area
    return (region if aps_ids is None else np.intersect1d(region, aps_ids)), None
