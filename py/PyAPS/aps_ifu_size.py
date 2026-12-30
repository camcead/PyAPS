"""Isophotal sizes of extended sources in IFU 2D segmentation (seg2d_size_mode = isophote).

The size from SEP's second moments times a factor has no fixed meaning, and the single sky value
subtracted before it takes the outer light of a galaxy that fills the field for sky. Here the radius of
an extended source is where the median surface brightness in elliptical rings, with SEP's axis ratio and
angle, falls below a fixed level (24 mag/arcsec2). Nothing is subtracted in the field beyond the sky
already removed by the L1 sky fibres. If the field ends first, the radius is a lower limit and is flagged.

The image must be in calibrated units (1e-18 erg/s/cm2/A per fibre beam), as the APS band image is.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u
from scipy import ndimage

SB_LEVEL_MAG = 24.0      # AB mag/arcsec2
BAND_WAVELENGTH = 6200.0  # A, of the 5500-7000 A image
FIBRE_RADIUS = 1.3       # arcsec; image values are flux per fibre beam
RING_WIDTH = 1.5         # arcsec
MIN_RING_FRACTION = 0.25  # a ring with less of it inside the data ends the profile
MIN_ISOPHOTE_RADIUS = 8.0  # arcsec; smaller sources keep the moment size
RECENTRE_RADIUS = 4.0    # arcsec
MAX_RADIUS = 150.0       # arcsec


def isophote_level(mu: float = SB_LEVEL_MAG, wavelength: float = BAND_WAVELENGTH,
                   fibre_radius: float = FIBRE_RADIUS) -> float:
    """Image value (1e-18 erg/s/cm2/A per fibre beam) of a surface brightness in AB mag/arcsec2."""
    fnu = 10.0 ** (-0.4 * (mu + 48.6))
    return float(fnu * 2.99792458e18 / wavelength ** 2 * np.pi * fibre_radius ** 2 / 1e-18)


def _elliptical_radius(shape, x0, y0, q, theta, pixscale):
    y, x = np.indices(shape)
    dx, dy = x - x0, y - y0
    major = dx * np.cos(theta) + dy * np.sin(theta)
    minor = -dx * np.sin(theta) + dy * np.cos(theta)
    return np.hypot(major, minor / q) * pixscale


def ring_profile(image: np.ndarray, x0: float, y0: float, q: float, theta: float, pixscale: float):
    """[(semi-major radius, median, fraction of the ring that has data)] out to where the data end.
    The fraction is against the full ring, including the part outside the image."""
    radius = _elliptical_radius(image.shape, x0, y0, q, theta, pixscale)
    ok = np.isfinite(image)
    index = (radius[ok] / RING_WIDTH).astype(int)
    values = image[ok]
    order = np.argsort(index, kind="stable")
    index, values = index[order], values[order]
    rows = []
    for i in range(int(MAX_RADIUS / RING_WIDTH)):
        lo, hi = np.searchsorted(index, [i, i + 1])
        expected = np.pi * q * ((i + 1) ** 2 - i ** 2) * (RING_WIDTH / pixscale) ** 2
        fraction = min((hi - lo) / expected, 1.0)
        median = float(np.median(values[lo:hi])) if hi > lo else np.nan
        rows.append(((i + 0.5) * RING_WIDTH, median, float(fraction)))
        if fraction == 0.0 and lo == len(index):
            break
    return rows


def isophote_radius(profile, level: float):
    """(radius, reached). The first ring below `level` whose successor, also usable, is below it too; if the
    data end first, the radius of the last usable ring and reached = False (a lower limit)."""
    last = 0.0
    for i, (r, median, fraction) in enumerate(profile):
        if fraction < MIN_RING_FRACTION:
            break
        nxt = profile[i + 1] if i + 1 < len(profile) else None
        if median < level and nxt is not None and nxt[2] >= MIN_RING_FRACTION and nxt[1] < level:
            return r, True
        last = r
    return last, False


def recentre(image: np.ndarray, x: float, y: float, pixscale: float) -> tuple[float, float]:
    """The light peak within RECENTRE_RADIUS of a detection (gappy cubes move moment centres)."""
    smooth = ndimage.gaussian_filter(np.where(np.isfinite(image), image, 0.0), 1.25 / pixscale)
    yy, xx = np.indices(image.shape)
    near = (np.hypot(xx - x, yy - y) * pixscale < RECENTRE_RADIUS) & np.isfinite(image)
    if not near.any():
        return x, y
    iy, ix = np.unravel_index(np.argmax(np.where(near, smooth, -np.inf)), image.shape)
    return float(ix), float(iy)


def isophotal_sizes(image: np.ndarray, x, y, a, b, theta, pixscale: float,
                    mu: float = SB_LEVEL_MAG) -> list[dict]:
    """One dict per detection, in the order given (give the brightest first).

    method 'isophote': radius (semi-major, arcsec) and lower_limit are set.
    method 'moments': the detection keeps its moment size; `parent` is the index of the extended source
    whose isophote it lies in, or -1."""
    level = isophote_level(mu)
    out, hosts = [], []  # hosts: (index, elliptical radius map, radius)
    for i in range(len(x)):
        entry = dict(method="moments", radius=np.nan, lower_limit=False, parent=-1, x=float(x[i]), y=float(y[i]))
        out.append(entry)
        iy = int(np.clip(round(float(y[i])), 0, image.shape[0] - 1))
        ix = int(np.clip(round(float(x[i])), 0, image.shape[1] - 1))
        for j, radius_map, radius in hosts:
            if radius_map[iy, ix] <= radius:
                entry["parent"] = j
                break
        if entry["parent"] >= 0:
            continue
        q = float(np.clip(b[i] / a[i], 0.2, 1.0)) if a[i] > 0 else 1.0
        x0, y0 = recentre(image, float(x[i]), float(y[i]), pixscale)
        masked = image
        if hosts:  # an earlier galaxy's light must not count as this source's
            inside = np.zeros(image.shape, bool)
            for _j, radius_map, radius in hosts:
                inside |= radius_map <= radius
            masked = np.where(inside, np.nan, image)
        profile = ring_profile(masked, x0, y0, q, float(theta[i]), pixscale)
        radius, reached = isophote_radius(profile, level)
        if radius >= MIN_ISOPHOTE_RADIUS and profile and profile[0][1] >= level:
            entry.update(method="isophote", radius=float(radius), lower_limit=not reached, x=x0, y=y0)
            hosts.append((i, _elliptical_radius(image.shape, x0, y0, q, float(theta[i]), pixscale), radius))
    return out


def isophotal_apertures(patch_file) -> list[tuple[float, float, float]]:
    """(ra, dec, diameter in arcsec) of the large objects of a patch table made by seg2d_mode = layered, from the
    sidecar next to it (<head>_seg2d_layers.fits); [] without one. Their size is the isophotal diameter."""
    path = Path(str(patch_file))
    sidecar = path.with_name(re.sub(r"_targets(_mod)?$", "", path.stem) + "_seg2d_layers.fits")
    if sidecar == path or not sidecar.is_file():
        return []
    table = Table.read(sidecar)
    if "ra" not in table.colnames:
        return []
    return [(float(r["ra"]), float(r["dec"]), 2.0 * float(r["radius_arcsec"]))
            for r in table if str(r["kind"]).strip() == "large"]


def is_isophotal(row, apertures, tolerance: float = 1.0) -> bool:
    """True when a patch-table row is one of `apertures`: same place and same major axis, within `tolerance`
    arcsec. (Ids are renumbered when rows are split by class, so they do not identify a row.)"""
    ra, dec, axis = float(row["RA_icrs"]), float(row["DEC_icrs"]), float(row["A_world"]) * 3600.0
    for a_ra, a_dec, diameter in apertures:
        sep = np.hypot((ra - a_ra) * np.cos(np.radians(dec)), dec - a_dec) * 3600.0
        if sep <= tolerance and abs(axis - diameter) <= tolerance:
            return True
    return False


#: "flag" of a star mask row and of the patch made for a star that the segmentation did not find (aps_ifu_gaia)
STAR_MASK_FLAG, STAR_PATCH_FLAG = 4.0, 5.0
STAR_OWN_ARCSEC = 1.5      # a patch this close to a star is the star's own (aps_ifu_catalog.MATCH_RADIUS)


def is_star_patch(row) -> bool:
    """True for a patch made only because a star is cut there (seg2d_star_patches)"""
    return "flag" in getattr(row, "colnames", ()) and float(row["flag"]) == STAR_PATCH_FLAG


def mask_rows_of(row, patch_table) -> list:
    """The mask rows that apply to a row. A star's mask never applies to the patch centred on that star (within
    STAR_OWN_ARCSEC): it would empty the star's own spectrum."""
    out = []
    ra, dec = float(row["RA_icrs"]), float(row["DEC_icrs"])
    for mask in patch_table:
        if str(mask["type"]).strip().upper() != "M":
            continue
        apart = np.hypot((float(mask["RA_icrs"]) - ra) * np.cos(np.radians(dec)), float(mask["DEC_icrs"]) - dec)
        if "flag" in getattr(mask, "colnames", ()) and float(mask["flag"]) == STAR_MASK_FLAG and \
                apart * 3600.0 <= STAR_OWN_ARCSEC:
            continue
        out.append(mask)
    return out


def count_target_sources(patch_table) -> int:
    """Number of target sources of a patch table. The rows of one source, split by redrock's classes, count once; a
    patch made only for a star that is cut out is not counted (it would change the factor of the others)."""
    return len({(float(r["RA_icrs"]), float(r["DEC_icrs"]), float(r["A_world"]), float(r["B_world"]))
                for r in patch_table if str(r["type"]).strip().upper() == "T" and not is_star_patch(r)})


def aperture_factor(row, n_targets: int, ctarg_excluded: bool, apertures=()) -> float:
    """The factor the extragalactic route puts on a target's aperture: 3 for a single or large target when the
    central target was excluded (moment sizes fall short of a galaxy), 1 for an isophotal size."""
    if not ctarg_excluded or is_isophotal(row, apertures) or is_star_patch(row):
        return 1.0
    large = float(row["A_world"]) * float(row["B_world"]) > 0.4 * 0.00054
    return 3.0 if n_targets == 1 or large else 1.0


def _column(table: Table, names):
    for name in names:
        if name in table.colnames:
            return np.ma.filled(np.ma.asarray(table[name], dtype=float), np.nan)
    raise KeyError(f"none of the columns {names} in the galaxy size table")


def match_galaxy_sizes(table_path, ra, dec, max_sep_arcsec: float = 8.0) -> list[dict]:
    """For each (ra, dec) the nearest entry of a local SGA-2020 table (FITS or ECSV), or an empty dict.
    Radii are the catalogue's semi-major axes at 24 and 25 mag/arcsec2 (r band), in arcsec."""
    table = Table.read(table_path)
    cat = SkyCoord(_column(table, ("RA", "RAJ2000", "_RAJ2000")) * u.deg,
                   _column(table, ("DEC", "DEJ2000", "_DEJ2000")) * u.deg)
    r24 = _column(table, ("SMA_SB24", "SMASB24"))
    r25 = _column(table, ("SMA_SB25", "SMASB25"))
    name_col = next((n for n in ("GALAXY", "Name") if n in table.colnames), None)
    index, sep, _ = SkyCoord(np.asarray(ra) * u.deg, np.asarray(dec) * u.deg).match_to_catalog_sky(cat)
    out = []
    for i, s in zip(np.atleast_1d(index), np.atleast_1d(sep.arcsec)):
        if s > max_sep_arcsec:
            out.append({})
            continue
        out.append(dict(name=str(table[name_col][i]).strip() if name_col else "", r24=float(r24[i]),
                        r25=float(r25[i]), sep=float(s)))
    return out
