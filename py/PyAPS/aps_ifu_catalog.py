"""Gaia DR3 sources of an IFU field: a saved, repeatable catalogue and the rules applied to it.

One cone per field, asked from the Gaia TAP services in turn and from VizieR when none answers, saved next to the
products so that a rerun uses the same rows and needs no network. A source is called a star from its astrometry,
with a veto for galaxies. See doc/aps_ifu_catalog.md.
"""
import csv
import datetime
import hashlib
import io
import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u

RELEASE = "gaiadr3"
TAP_SERVICES = (
    "https://gea.esac.esa.int/tap-server/tap/sync",
    "https://gaia.ari.uni-heidelberg.de/tap/sync",
    "https://gaia.aip.de/tap/sync",
)
VIZIER_SERVICES = (
    "https://vizier.cds.unistra.fr/viz-bin/asu-tsv",
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
)
MAX_ROWS = 50000
TIMEOUT = 30.0

COLUMNS = ("source_id", "ra", "dec", "ref_epoch", "parallax", "parallax_over_error", "pmra", "pmra_error",
           "pmdec", "pmdec_error", "ruwe", "phot_g_mean_mag", "in_galaxy_candidates", "in_qso_candidates",
           "p_star", "p_galaxy", "p_quasar")
_FLAGS = ("in_galaxy_candidates", "in_qso_candidates")
_TAP_NAMES = {"p_star": "classprob_dsc_combmod_star", "p_galaxy": "classprob_dsc_combmod_galaxy",
              "p_quasar": "classprob_dsc_combmod_quasar"}
# VizieR I/355/gaiadr3 (positions at epoch 2016.0)
_VIZIER_NAMES = {"source_id": "Source", "ra": "RA_ICRS", "dec": "DE_ICRS", "parallax": "Plx", "pmra": "pmRA",
                 "pmra_error": "e_pmRA", "pmdec": "pmDE", "pmdec_error": "e_pmDE", "ruwe": "RUWE",
                 "phot_g_mean_mag": "Gmag", "in_galaxy_candidates": "Gal", "in_qso_candidates": "QSO",
                 "p_star": "PSS", "p_galaxy": "PGal", "p_quasar": "PQSO"}

ASTROMETRY_SNR = 5.0      # "moving": parallax or proper motion at this significance
RUWE_LIMIT = 1.4
PROBABILITY = 0.5
CENTRE_VETO = 2.0         # arcsec around a catalogued galaxy centre
MATCH_RADIUS = 1.5        # arcsec, without a measured field offset
MATCH_RADIUS_OFFSET = 0.8  # arcsec, after removing the field offset
REFERENCE_FWHM = 2.4      # arcsec, of the mask radius law

STAR, GALAXY_CENTRE, GALAXY_LIKE, UNDECIDED = "STAR", "GALAXY_CENTRE", "GALAXY_LIKE", "UNDECIDED"


class CatalogueError(RuntimeError):
    """No complete catalogue could be obtained."""


# ---------------------------------------------------------------------- query
def _read(url, data=None, timeout=TIMEOUT):
    request = urllib.request.Request(url, data=data, headers={"User-Agent": "PyAPS"})
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        return answer.read().decode("utf-8", "replace")


def adql(ra, dec, radius_deg):
    names = ", ".join("%s AS %s" % (_TAP_NAMES[c], c) if c in _TAP_NAMES else c for c in COLUMNS)
    return ("SELECT TOP %d %s FROM %s.gaia_source WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
            "CIRCLE('ICRS', %.7f, %.7f, %.7f))" % (MAX_ROWS, names, RELEASE, ra, dec, radius_deg))


def _number(text):
    text = (text or "").strip()
    if not text:
        return np.nan
    if text.lower() in ("true", "t"):
        return 1.0
    if text.lower() in ("false", "f"):
        return 0.0
    return float(text)


def _row(record):
    row = []
    for name in COLUMNS:
        if name == "source_id":
            row.append(int(record[name]))
        elif name in _FLAGS:
            row.append(_number(record[name]) == 1.0)
        else:
            row.append(_number(record[name]))
    return row


def parse_tap(text):
    """rows of a TAP csv answer"""
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or "source_id" not in reader.fieldnames:
        raise CatalogueError("not a catalogue answer: %r" % text[:80])
    return [_row(record) for record in reader]


def parse_vizier(text):
    """rows of a VizieR tab-separated answer (names, units, dashes, data)"""
    # an error answer is made of comment lines too, so it has to be told from an empty cone
    failed = [line for line in text.splitlines()
              if line.startswith("#INFO") and ("Error=" in line or "QUERY_STATUS=ERROR" in line)]
    if failed:
        raise CatalogueError("VizieR: %s" % failed[0][:120])
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    if not lines:
        if "#Column\tSource\t" in text:        # the table's header without rows: nothing in the cone
            return []
        raise CatalogueError("not a catalogue answer: %r" % text[:80])
    names = lines[0].split("\t")
    if "Source" not in names:
        raise CatalogueError("not a catalogue answer: %r" % lines[0][:80])
    rows = []
    for line in lines[3:]:
        values = dict(zip(names, line.split("\t")))
        record = {ours: values.get(theirs, "") for ours, theirs in _VIZIER_NAMES.items()}
        record["ref_epoch"] = "2016.0"
        parallax, error = _number(values.get("Plx")), _number(values.get("e_Plx"))
        record["parallax_over_error"] = "%r" % (parallax / error) if error > 0 and np.isfinite(parallax) else ""
        rows.append(_row(record))
    return rows


def vizier_parameters(ra, dec, radius_deg):
    return urllib.parse.urlencode({
        "-source": "I/355/gaiadr3", "-c": "%.7f %+.7f" % (ra, dec), "-c.rd": "%.7f" % radius_deg,
        "-out.max": str(MAX_ROWS), "-oc.form": "d",
        "-out": ",".join(sorted(set(_VIZIER_NAMES.values()) | {"e_Plx"}))})


def _current(have):
    """True when a saved catalogue was asked for with today's release and selection, and says when"""
    return have["release"] == RELEASE and bool(have["date"]) \
        and have["request"] == adql(have["ra"], have["dec"], have["radius_deg"])


def query_gaia(ra, dec, radius_deg, read=_read):
    """(rows, service, query) from the first service that answers; CatalogueError when none does"""
    failures = []
    text = adql(ra, dec, radius_deg)
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": text}).encode()
    attempts = [(url, url, data, parse_tap, text) for url in TAP_SERVICES]
    parameters = vizier_parameters(ra, dec, radius_deg)
    attempts += [(url, url + "?" + parameters, None, parse_vizier, parameters) for url in VIZIER_SERVICES]
    for service, url, body, parse, query in attempts:
        try:
            rows = parse(read(url, body))
        except Exception as error:                      # network, HTTP or format: try the next service
            failures.append("%s: %s" % (service, error))
            continue
        if len(rows) >= MAX_ROWS:
            raise CatalogueError("%s returned %d rows: the cone is truncated" % (service, len(rows)))
        return rows, service, query
    raise CatalogueError("no Gaia service answered: " + "; ".join(failures))


# ---------------------------------------------------------------------- saved catalogue
RETRY_SECONDS = (20.0, 120.0, 300.0)      # waits before the services are asked again: without stars a field gets other patches


def _table(rows):
    if rows:
        return Table(rows=rows, names=COLUMNS)
    kinds = ["i8" if c == "source_id" else (bool if c in _FLAGS else "f8") for c in COLUMNS]
    return Table(names=COLUMNS, dtype=kinds)


def _plain(rows):
    return [[None if isinstance(v, float) and not np.isfinite(v) else v for v in row] for row in rows]


def _checksum(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def _saved(ra, dec, radius_deg, path):
    """(table, provenance) from the file ``path``; None when there is none, or it is damaged or for another cone"""
    try:
        with open(path) as handle:
            saved = json.load(handle)
        have = saved["provenance"]
        apart = SkyCoord(ra * u.deg, dec * u.deg).separation(SkyCoord(have["ra"] * u.deg, have["dec"] * u.deg)).deg
        if saved["columns"] == list(COLUMNS) and _checksum(saved["rows"]) == have["sha256"] \
                and _current(have) and apart + radius_deg <= have["radius_deg"] + 1e-6:
            rows = [[np.nan if v is None else v for v in row] for row in saved["rows"]]
            return _table(rows), have
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as error:
        print("WARNING: the saved Gaia catalogue %s cannot be read: %s" % (path, error))
        return None
    print("WARNING: the saved Gaia catalogue %s does not fit this field or query, or is damaged: asking again" % path)
    return None


def get_catalogue(ra, dec, radius_deg, path, query=query_gaia):
    """(table, provenance) for a cone, from the file ``path`` if it covers the cone, else queried and saved.

    Returns (None, provenance with 'error') when no catalogue can be had: the caller flags the field and goes on.
    """
    found = _saved(ra, dec, radius_deg, path)
    if found is not None:
        return found
    provenance = {"release": RELEASE, "ra": float(ra), "dec": float(dec), "radius_deg": float(radius_deg),
                  "request": adql(float(ra), float(dec), float(radius_deg)),
                  "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    try:
        for wait in (*RETRY_SECONDS, None):
            try:
                rows, service, text = query(ra, dec, radius_deg)
                break
            except CatalogueError as error:      # an archive that is busy often answers a little later
                if wait is None or "truncated" in str(error):
                    raise
                print("Gaia catalogue: %s; asked again in %.0f s" % (error, wait), flush=True)
                time.sleep(wait)
    except CatalogueError as error:
        print("WARNING: no Gaia catalogue for this field: %s" % error)
        provenance["error"] = str(error)
        return None, provenance
    plain = _plain(rows)
    provenance.update(service=service, query=text, n_rows=len(rows), sha256=_checksum(plain))
    partial = "%s.%d.tmp" % (path, os.getpid())
    try:
        with open(partial, "w") as handle:
            json.dump({"provenance": provenance, "columns": list(COLUMNS), "rows": plain}, handle)
        os.replace(partial, path)               # never a half-written catalogue at ``path``
    except OSError as error:
        print("WARNING: the Gaia catalogue could not be saved to %s: %s" % (path, error))
    return _table(rows), provenance


# ---------------------------------------------------------------------- rules
def _column(table, name):
    return np.asarray(np.ma.filled(np.ma.asarray(table[name], dtype=float), np.nan), dtype=float)


def positions_at(table, mjd):
    """(ra, dec) in degrees at the date ``mjd``; a source without proper motion keeps its catalogue position"""
    years = (float(mjd) - 51544.5) / 365.25 + 2000.0 - _column(table, "ref_epoch")
    dec = _column(table, "dec")
    pmra, pmdec = np.nan_to_num(_column(table, "pmra")), np.nan_to_num(_column(table, "pmdec"))
    ra = _column(table, "ra") + pmra * years / 3.6e6 / np.cos(np.radians(dec))
    return ra, dec + pmdec * years / 3.6e6


def inside_galaxy(ra, dec, galaxy):
    """sources inside one galaxy ellipse (ra, dec, semi-major arcsec, axis ratio b/a, position angle deg E of N)"""
    centre = SkyCoord(galaxy[0] * u.deg, galaxy[1] * u.deg)
    east, north = centre.spherical_offsets_to(SkyCoord(np.atleast_1d(ra) * u.deg, np.atleast_1d(dec) * u.deg))
    angle = np.radians(galaxy[4])
    along = east.arcsec * np.sin(angle) + north.arcsec * np.cos(angle)
    across = east.arcsec * np.cos(angle) - north.arcsec * np.sin(angle)
    return (along / galaxy[2]) ** 2 + (across / (galaxy[2] * galaxy[3])) ** 2 <= 1.0


def classify(table, galaxies=()):
    """class of every source, first rule that applies:

    GALAXY_CENTRE  within 2 arcsec of the centre of a galaxy of ``galaxies``
    GALAXY_LIKE    in Gaia's galaxy or quasar candidates (or that probability) without a significant parallax
    STAR           significant parallax or proper motion, and RUWE < 1.4 or a high star probability
                   (inside a catalogued galaxy only RUWE < 1.4 counts)
    UNDECIDED      the rest: nothing is masked for them
    """
    n = len(table)
    out = np.full(n, UNDECIDED, dtype="U13")
    if not n:
        return out
    ra, dec = _column(table, "ra"), _column(table, "dec")
    with np.errstate(invalid="ignore", divide="ignore"):
        parallax = _column(table, "parallax_over_error")
        motion = np.hypot(_column(table, "pmra") / _column(table, "pmra_error"),
                          _column(table, "pmdec") / _column(table, "pmdec_error"))
        moving = (parallax > ASTROMETRY_SNR) | (motion > ASTROMETRY_SNR)
        galaxy_like = np.asarray(table["in_galaxy_candidates"], bool) | np.asarray(table["in_qso_candidates"], bool) \
            | (np.nan_to_num(_column(table, "p_galaxy")) + np.nan_to_num(_column(table, "p_quasar")) > PROBABILITY)
        inside = np.zeros(n, bool)
        centre = np.zeros(n, bool)
        for galaxy in galaxies:
            inside |= inside_galaxy(ra, dec, galaxy)
            distance = SkyCoord(galaxy[0] * u.deg, galaxy[1] * u.deg).separation(SkyCoord(ra * u.deg, dec * u.deg))
            centre |= distance.arcsec <= CENTRE_VETO
        good_fit = _column(table, "ruwe") < RUWE_LIMIT
        star_probability = _column(table, "p_star") > PROBABILITY
        star = moving & (good_fit | (star_probability & ~inside))
    out[star] = STAR
    out[galaxy_like & ~(parallax > ASTROMETRY_SNR)] = GALAXY_LIKE
    out[centre] = GALAXY_CENTRE
    return out


def mask_radius(gmag, fwhm=REFERENCE_FWHM):
    """upper limit of the radius (arcsec) to mask around a star of magnitude G, for the image FWHM (arcsec)"""
    gmag = np.asarray(gmag, dtype=float)
    radius = np.maximum(3.25, 3.70 + 0.85 * (16.0 - np.where(np.isfinite(gmag), gmag, 99.0)))
    return radius * float(fwhm) / REFERENCE_FWHM


def match(ra, dec, star_ra, star_dec, radius=MATCH_RADIUS):
    """for every detection (ra, dec) the index of the nearest star within ``radius`` arcsec, else -1"""
    out = np.full(len(np.atleast_1d(ra)), -1, dtype=int)
    if not len(out) or not len(np.atleast_1d(star_ra)):
        return out
    found = SkyCoord(np.atleast_1d(ra) * u.deg, np.atleast_1d(dec) * u.deg)
    stars = SkyCoord(np.atleast_1d(star_ra) * u.deg, np.atleast_1d(star_dec) * u.deg)
    index, distance, _ = found.match_to_catalog_sky(stars)
    near = distance.arcsec <= radius
    out[near] = index[near]
    return out


def field_offset(ra, dec, star_ra, star_dec, radius=MATCH_RADIUS, minimum=3):
    """median (east, north) offset in arcsec of the detections from their stars, None with fewer than ``minimum``"""
    index = match(ra, dec, star_ra, star_dec, radius)
    used = index >= 0
    if used.sum() < minimum:
        return None
    stars = SkyCoord(np.atleast_1d(star_ra)[index[used]] * u.deg, np.atleast_1d(star_dec)[index[used]] * u.deg)
    found = SkyCoord(np.atleast_1d(ra)[used] * u.deg, np.atleast_1d(dec)[used] * u.deg)
    east, north = stars.spherical_offsets_to(found)
    return float(np.median(east.arcsec)), float(np.median(north.arcsec))


def label_candidates(ra, dec, table, classes, mjd, fwhm=REFERENCE_FWHM):
    """label the line candidates that sit on a star: for every candidate a dict (label, promote, source_id, separation).

    A candidate on the position of a star gets ``label="star"`` and ``promote=False``. It stays in the candidate list
    with its label and is not made into a patch. Nothing is ever removed from the list. Only the position counts:
    no redshift, velocity or line match affects ``promote``.
    """
    ra, dec = np.atleast_1d(ra), np.atleast_1d(dec)
    result = [dict(label="", promote=True, source_id=None, separation=np.nan) for _ in ra]
    stars = np.flatnonzero(np.asarray(classes) == STAR) if table is not None else np.array([], int)
    if not len(stars) or not len(ra):
        return result
    star_ra, star_dec = positions_at(table[stars], mjd)
    radius = mask_radius(_column(table, "phot_g_mean_mag")[stars], fwhm)
    sky = SkyCoord(star_ra * u.deg, star_dec * u.deg)
    for i, position in enumerate(SkyCoord(ra * u.deg, dec * u.deg)):
        distance = position.separation(sky).arcsec
        inside = np.flatnonzero(distance <= radius)
        if len(inside):
            j = inside[np.argmin(distance[inside])]
            result[i] = dict(label="star", promote=False, source_id=int(table["source_id"][stars[j]]),
                             separation=float(distance[j]))
    return result
