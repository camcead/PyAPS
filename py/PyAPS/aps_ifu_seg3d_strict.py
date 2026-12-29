"""
aps_ifu_seg3d_strict.py
=======================

A short list of seg3d detections that can be believed by itself (``--seg3d_strict``, off by default; seg3d is then
verified on the single exposures and needs seg2d). It filters the candidates of the run; the sign-flipped detections
of the same run go through the same filter.

A line passes when it is seen on the fibres of at least two single exposures, its fluxes in the exposures agree and
every exposure that covers the place sees it, its narrow-band image covers at least one beam (fibre and seeing), its
width is that of the line spread function or broader, and it lies outside the seg2d sources, sky lines, the overlap of
the arms and the noisy arm ends. A source is accepted with two such lines at one place whose images peak together and
a combined S/N above that of the flipped copy. No redshift, line list or catalogue enters.

With the setting on, places with a single line are also left out of the candidate and uncertain lists (with_two_lines).

Documentation: doc/aps_ifu_prepare.md.
"""
from __future__ import annotations

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy import ndimage, stats

from PyAPS import aps_constants, aps_cube_corrections, aps_ifu_seg3d_verify as V
from PyAPS.aps_utils import a2v

# fixed before the first run on development fields; do not tune on results
SEEN_SNR = 3.0                  # S/N on one exposure's own fibres for that exposure to have seen the line
SEEN_EXPOSURES = 2
LINE_SNR = 5.0                  # S/N of the source fit on all exposures
EXTENT_SIGMA = 2.0              # spaxels of the narrow-band image counted from this many times its noise
EXTENT_BEAMS = 1.0              # area of at least this many beams
PAIR_SNR_FLOOR = 8.5            # combined S/N of the two lines of a source, at least
AGREE_P = 0.01                  # the fluxes of the exposures agree: chi-square not rarer than this
COVER_WEIGHT = 0.5              # an exposure covers the place: its flux weight at least this part of the mean
COVER_SNR = 2.0                 # and every one that does sees the line at this S/N
PEAK_SMOOTH_ARCSEC = 1.0        # the image is smoothed by this before its peak is taken
FLIPPED_PER_FIELD = 0.1         # the loosest limit allowed: this many flipped sources per field
WIDTH_FACTORS = (0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.25, 1.6, 2.0, 2.8, 4.0)   # of the line spread function
WIDTH_DCHI2 = 4.0               # the line spread function or broader may be this much worse than the best width
CENTRE_TOLERANCE_KMS = {"LOWRES": 150.0, "HIGHRES": 75.0}     # a line centre is looked for this far from the detection
PEAK_REACH_ARCSEC = 2.0         # the region of the image must peak this close to the fitted place
NOISE_RING_ARCSEC = (4.0, 20.0)
NOISE_WINDOW_A = 150.0          # half width of the spectrum the noise of an extraction is measured in

_C = 299792.458


def beam_area(seeing_arcsec: float, fibre_arcsec: float) -> float:
    """arcsec2 within the FWHM of a point source seen through one fibre."""
    return float(np.pi / 4 * (fibre_arcsec ** 2 + seeing_arcsec ** 2))


# ----------------------------------------------------------------------
# What one line looks like in the single exposures and in the image
# ----------------------------------------------------------------------

def _weights(model, e, ra, dec, sigma):
    """(indices of the usable fibres within reach, the part of the source each takes, their distance in arcsec)"""
    d = np.hypot((e["ra"] - ra) * np.cos(np.radians(dec)), e["dec"] - dec) * 3600
    j = np.flatnonzero((d < model.reach) & e["use"])
    row = model.table[int(np.argmin(np.abs(model.sigmas - sigma)))]
    return j, np.interp(d[j], model.distance, row, right=0), d[j]


def per_exposure(model, exposures, lines, ra, dec, sigma, wave, sign):
    """Per exposure: (S/N, weight 1/variance of the source flux, FIBREID of the nearest fibre, flux) of the source
    fitted at this place and width; (nan, 0, -1, nan) where the exposure has no data there."""
    out = []
    for e, (flux, error) in zip(exposures, lines):
        c = int(round((wave - e["wave"][0]) / e["step"]))
        j, p, d = _weights(model, e, ra, dec, sigma)
        if 0 <= c < len(e["wave"]):
            ok = np.isfinite(error[j, c])
            j, p, d = j[ok], p[ok], d[ok]
        if not len(j) or not 0 <= c < len(e["wave"]):
            out.append((np.nan, 0.0, -1, np.nan))
            continue
        w = 1.0 / error[j, c].astype(float) ** 2
        norm = float((p * p * w).sum())
        if not norm > 0:
            out.append((np.nan, 0.0, -1, np.nan))
            continue
        amp = float(sign * (p * flux[j, c] * w).sum() / norm)
        out.append((amp * np.sqrt(norm), norm, int(e["fibre"][j][np.argmin(d)]), amp))
    return out


def agreement(each, exptimes, flux_error: float):
    """(p of the chi-square of the exposures' fluxes per second about their weighted mean, True if every exposure that
    covers the place sees the line). ``each``: per_exposure; ``flux_error``: that between exposures (fraction)."""
    t = np.array([max(float(v), 1e-9) for v in exptimes])
    weight = np.array([w for _, w, _, _ in each]) * t ** 2                        # 1/variance of the flux per second
    flux = np.array([a for _, _, _, a in each]) / t
    have = weight > 0
    if have.sum() < 2:
        return 0.0, False
    w, f = weight[have], flux[have]
    mean = float((w * f).sum() / w.sum())
    for _ in range(2):                                        # the flux error between exposures adds to the noise
        v = 1 / w + (flux_error * mean) ** 2
        mean = float((f / v).sum() / (1 / v).sum())
    p = float(stats.chi2.sf(((f - mean) ** 2 / (1 / w + (flux_error * mean) ** 2)).sum(), len(f) - 1))
    covering = np.flatnonzero(have & (weight >= COVER_WEIGHT * weight[have].mean()))
    return p, all(each[k][0] >= COVER_SNR for k in covering)


def source_spectrum(model, exposures, ra, dec, sigma, wave, half_A):
    """Optimally extracted spectrum of the source around one wavelength: (wavelength, flux, variance) of all
    exposures together, and the same per exposure. Continuum already removed."""
    step = exposures[0]["step"]
    c0 = int(round((wave - exposures[0]["wave"][0]) / step))
    lo, hi = max(c0 - int(half_A / step), 0), min(c0 + int(half_A / step) + 1, len(exposures[0]["wave"]))
    grid = exposures[0]["wave"][lo:hi]
    each, num, den = [], np.zeros(len(grid)), np.zeros(len(grid))
    for e in exposures:
        j, p, _ = _weights(model, e, ra, dec, sigma)
        take = np.clip(np.round((grid - e["wave"][0]) / e["step"]).astype(int), 0, len(e["wave"]) - 1)
        iv = e["iv"][np.ix_(j, take)].astype(float)
        a = (p[:, None] * e["d"][np.ix_(j, take)] * iv).sum(axis=0)
        b = (p[:, None] ** 2 * iv).sum(axis=0)
        each.append((np.where(b > 0, a / np.where(b > 0, b, 1), 0), np.where(b > 0, 1 / np.where(b > 0, b, 1), np.inf)))
        num, den = num + a, den + b
    flux = np.where(den > 0, num / np.where(den > 0, den, 1), 0)
    variance = np.where(den > 0, 1 / np.where(den > 0, den, 1), np.inf)
    return grid, flux, variance, each


def width_fit(wave, flux, variance, centre, lsf_A, tolerance_A, sign=1.0):
    """Gaussians of the widths of WIDTH_FACTORS times the line spread function, centred within the tolerance.
    Returns (chi-square of the best, its width factor, its centre, chi-square of the best of factor >= 1)."""
    ok = np.isfinite(variance) & (variance > 0)
    z = np.where(ok, flux / np.sqrt(np.where(ok, variance, 1)), 0)
    away = ok & (np.abs(wave - centre) > 3 * lsf_A)
    scale = 1.4826 * float(np.median(np.abs(z[away]))) if away.sum() > 20 else 1.0
    iv = np.where(ok, 1 / np.where(ok, variance, 1), 0) / max(scale, 1.0) ** 2
    step = float(wave[1] - wave[0])
    best, broad = (0.0, WIDTH_FACTORS[0], centre), 0.0
    for factor in WIDTH_FACTORS:
        sigma = factor * lsf_A / V.FWHM_SIGMA
        for c in np.arange(centre - tolerance_A, centre + tolerance_A + 1e-9, step / 2):
            g = np.exp(-0.5 * ((wave - c) / max(sigma, 1e-6)) ** 2)
            den = float((g * g * iv).sum())
            num = float((g * sign * flux * iv).sum())
            if den <= 0 or num <= 0:
                continue
            chi2 = num * num / den
            if chi2 > best[0]:
                best = (chi2, factor, float(c))
            if factor >= 1.0:
                broad = max(broad, chi2)
    return best[0], best[1], best[2], broad


def extent_area(top, weight, searched, x, y, pixscale):
    """arcsec2 of the connected spaxels of a narrow-band image (flux x weight, weight) at >= EXTENT_SIGMA that peak
    next to (x, y), inside the searched spaxels; also the region. The noise is the scatter of all spaxels with data in
    a ring round the place, searched or not."""
    covered = weight > 0
    value = np.where(covered, top / np.sqrt(np.where(covered, weight, 1)), 0.0)
    yy, xx = np.indices(top.shape)
    radius = np.hypot(xx - x, yy - y) * pixscale
    ring = covered & (radius >= NOISE_RING_ARCSEC[0]) & (radius <= NOISE_RING_ARCSEC[1])
    empty = np.zeros(top.shape, bool)
    if ring.sum() < 100:
        return 0.0, empty
    centre = np.median(value[ring])
    scatter = 1.4826 * np.median(np.abs(value[ring] - centre))
    if not scatter > 0:
        return 0.0, empty
    snr = np.where(covered & searched, (value - centre) / scatter, 0.0)
    labels, _ = ndimage.label(snr >= EXTENT_SIGMA, structure=np.ones((3, 3)))
    near = (radius <= PEAK_REACH_ARCSEC) & (labels > 0)
    if not near.any():
        return 0.0, empty
    peak = np.argmax(np.where(near, snr, -np.inf))
    region = labels == labels.ravel()[peak]
    return float(region.sum()) * pixscale ** 2, region


def image_peak(top, weight, region, pixscale):
    """(x, y) in arcsec on the cube grid of the peak of the smoothed narrow-band image inside ``region``; None
    without a region."""
    if not region.any():
        return None
    sigma = PEAK_SMOOTH_ARCSEC / pixscale
    num, den = ndimage.gaussian_filter(top, sigma), ndimage.gaussian_filter(weight, sigma)
    value = np.where(den > 0, num / np.sqrt(np.where(den > 0, den, 1)), 0.0)
    iy, ix = np.unravel_index(np.argmax(np.where(region, value, -np.inf)), top.shape)
    return float(ix) * pixscale, float(iy) * pixscale


def _lsf_at(cube, x, y, wave, high):
    ix = int(np.clip(round(x), 0, cube.data.shape[2] - 1))
    iy = int(np.clip(round(y), 0, cube.data.shape[1] - 1))
    value = None
    if cube.source is not None:
        value = cube.source.fwhm_at(iy, ix, wave)
    elif cube.fwhm is not None:
        value = np.interp(wave, cube.wave, cube.fwhm)
    value = np.nan if value is None else float(value)
    return value if np.isfinite(value) and value > 0 else wave / (20000.0 if high else 2500.0)


def context(arms, cube_files, mode: str, outside=None, excluded_waves=(), flux_error: float = V.FLUX_ERROR_DEFAULT):
    """What every line of a field is judged with. ``arms``: the exposures of each arm (V.read_arm); ``outside``: bool
    (ny, nx) on the cube grid, True = seg2d source, not accepted there; ``excluded_waves``: (from, to, ...) in A;
    ``flux_error``: that between exposures, as the verification measured it."""
    header = fits.getheader(cube_files[0], 0)
    mifu = aps_cube_corrections.ifu_mode(header) == "MIFU"
    fibre = aps_constants.WEAVE_FIBRE_DIAMETER_ARCSEC["MIFU" if mifu else "LIFU"]
    mode = "HIGHRES" if "HIGH" in mode.upper() else "LOWRES"
    seeing = V.seeing_arcsec(header)
    return dict(arms=arms, mode=mode, high=mode == "HIGHRES", outside=outside, excluded_waves=list(excluded_waves),
                model=V.SourceModel(0.5 if mifu else 1.0), fibre=fibre, seeing=seeing,
                beam=beam_area(seeing, fibre), flux_error=float(flux_error), cache={})


def _lines(ctx, arm, width):
    key = (arm, round(float(width), 3))
    if key not in ctx["cache"]:
        ctx["cache"][key] = [V.filtered(e, key[1]) for e in ctx["arms"][arm]]
    return ctx["cache"][key]


def line_record(ctx, cube, fit, sign, air_wave, cube_wave, cube_snr):
    """Every condition of one detection. ``fit``: its verification result; ``air_wave`` / ``cube_wave``: the fitted
    wavelength in air and on the cube's axis; ``cube``: the joined cube (aps_ifu_seg3d.Cube)."""
    from PyAPS.aps_ifu_seg3d import OUTLINE_MIN_HALF_WIDTH_A, line_image
    arm, width, ra, dec, sigma = fit["arm"], fit["width"], fit["ra"], fit["dec"], fit["sigma"]
    exposures, model = ctx["arms"][arm], ctx["model"]
    each = per_exposure(model, exposures, _lines(ctx, arm, width), ra, dec, sigma, air_wave, sign)
    seen = [fibre for snr, _, fibre, _ in each if snr >= SEEN_SNR]
    exptimes = [e["exptime"] for e in exposures]
    p_agree, all_see = agreement(each, exptimes, ctx["flux_error"])
    wcs = WCS(cube.header).celestial
    pixscale = float(np.abs(wcs.proj_plane_pixel_scales()[0].to_value("arcsec")))
    x, y = (float(v) for v in wcs.world_to_pixel_values(ra, dec))
    lsf = _lsf_at(cube, x, y, air_wave, ctx["high"])
    tolerance = air_wave * CENTRE_TOLERANCE_KMS[ctx["mode"]] / _C
    grid, flux, variance, _ = source_spectrum(model, exposures, ra, dec, sigma, air_wave, NOISE_WINDOW_A)
    best, factor, centre, broad = width_fit(grid, flux, variance, air_wave, lsf, tolerance, sign)
    top, weight = line_image(cube, [(float(cube_wave), max(float(width), OUTLINE_MIN_HALF_WIDTH_A))])
    searched = np.ones(top.shape, bool) if ctx["outside"] is None else ~ctx["outside"]
    area, region = extent_area(sign * top, weight, searched, x, y, pixscale)
    peak = image_peak(sign * top, weight, region, pixscale)
    area_all, region_all = extent_area(sign * top, weight, np.ones(top.shape, bool), x, y, pixscale)    # kept for
    peak_all = image_peak(sign * top, weight, region_all, pixscale)                        # reports, no condition
    iy, ix = int(round(y)), int(round(x))
    in_source = (not (0 <= iy < top.shape[0] and 0 <= ix < top.shape[1])
                 or (ctx["outside"] is not None and bool(ctx["outside"][iy, ix])))
    failed = []
    if len(seen) < SEEN_EXPOSURES or len(set(seen)) < 2:
        failed.append("exposures")
    if p_agree < AGREE_P:
        failed.append("fluxes differ")
    if not all_see:
        failed.append("missed by an exposure")
    if not np.sqrt(max(fit["ts"], 0)) >= LINE_SNR:
        failed.append("snr")
    if best <= 0 or best - broad > WIDTH_DCHI2:
        failed.append("width")
    if in_source:
        failed.append("seg2d source")
    if any(lo <= centre <= hi for lo, hi, *_ in ctx["excluded_waves"]):
        failed.append("excluded wavelength")
    if fit.get("fixed") or fit.get("sky", 1.0) >= V.SINGLE_LINE_SKY_RATIO:
        failed.append("sky")
    if area < EXTENT_BEAMS * ctx["beam"]:
        failed.append("extent")
    return dict(sign=int(sign), arm=int(arm), width=float(width), sigma=float(sigma), ra=float(ra), dec=float(dec),
                pos_error=float(fit.get("pos_error", 0.0)), wave=float(centre),
                snr=float(np.sqrt(max(fit["ts"], 0))),
                cube_snr=float(cube_snr), flux=float(fit["amp"]) / max(float(np.mean(exptimes)), 1e-9),
                exp_snr=[float(s) for s, _, _, _ in each], fibres=[f for _, _, f, _ in each], n_seen=len(seen),
                p_agree=float(p_agree), lsf=float(lsf), width_factor=float(factor), beams=float(area / ctx["beam"]),
                peak=peak, beams_all=float(area_all / ctx["beam"]), peak_all=peak_all, failed=", ".join(failed))


# ----------------------------------------------------------------------
# Lines to sources
# ----------------------------------------------------------------------

def places(records, ctx):
    """Records of one sign grouped by place (as the sources of the verification), one record per line."""
    psf = float(np.hypot(ctx["fibre"], ctx["seeing"]))
    order = sorted(range(len(records)), key=lambda i: -records[i]["snr"])
    groups = []
    for members in V._group(records, order, psf, ctx["model"].scale):
        lines = []
        for i in members:                                          # strongest first
            r = records[i]
            if all(abs(r["wave"] - o["wave"]) > max(V.LINE_SEPARATION_A, r["width"], o["width"]) for o in lines):
                lines.append(r)
        groups.append(lines)
    return groups


def pair_sources(records, ctx, sign: int = 1) -> list[dict]:
    """Per place, the strongest two lines of one sign that pass the line conditions and whose images peak within one
    fibre radius of each other; no limit on the combined S/N yet."""
    passed = [r for r in records if r["sign"] == sign and not r["failed"]]
    out = []
    for lines in places(passed, ctx):
        best = None
        for n, a in enumerate(lines):
            for b in lines[n + 1:]:
                if a["peak"] is None or b["peak"] is None \
                        or np.hypot(a["peak"][0] - b["peak"][0], a["peak"][1] - b["peak"][1]) > ctx["model"].radius:
                    continue
                total = float(np.hypot(a["snr"], b["snr"]))
                if best is None or total > best[0]:
                    best = (total, [a, b])
        if best:
            total, two = best
            first = max(two, key=lambda r: r["snr"])
            out.append(dict(lines=sorted(two, key=lambda r: r["wave"]), snr=total, ra=first["ra"], dec=first["dec"]))
    return out


def flipped_limit(records, ctx) -> float:
    """highest combined S/N of a sign-flipped pair that passes everything; 0 if there is none"""
    return max((s["snr"] for s in pair_sources(records, ctx, sign=-1)), default=0.0)


def loosest_limit(flipped_snr, n_fields: int, per_field: float = FLIPPED_PER_FIELD) -> float:
    """the lowest limit that leaves at most ``per_field`` flipped sources per field above it; ``flipped_snr``: the
    combined S/N of the flipped pairs of all ``n_fields`` fields"""
    allowed = int(per_field * n_fields + 1e-9)
    above = sorted(flipped_snr, reverse=True)
    return float(above[allowed]) if len(above) > allowed else 0.0


def classify(records, ctx, limit: float, sign: int = 1) -> list[dict]:
    """The accepted sources among the records of one sign. ``limit``: that of the flipped copy (flipped_limit);
    the floor PAIR_SNR_FLOOR applies on top."""
    floor = float(max(limit, PAIR_SNR_FLOOR))
    return [dict(s, limit=floor) for s in pair_sources(records, ctx, sign) if s["snr"] > floor]


def accepted_table(sources) -> Table:
    """One row per line of every accepted source."""
    rows = [(n, s["snr"], s["limit"], r["ra"], r["dec"], r["wave"], r["snr"], r["beams"], r["width_factor"],
             r["p_agree"], r["n_seen"], " ".join(f"{v:.1f}" for v in r["exp_snr"]))
            for n, s in enumerate(sources) for r in s["lines"]]
    names = ("source", "source_snr", "snr_limit", "RA_icrs", "DEC_icrs", "wave_A", "line_snr", "beams",
             "width_over_lsf", "p_agree", "n_exposures_seen", "exposure_snr")
    dtypes = (int, float, float, float, float, float, float, float, float, float, int, "U80")
    return Table(rows=rows, names=names, dtype=dtypes) if rows else Table(names=names, dtype=dtypes)


def with_two_lines(places_radec, waves, widths, psf: float, scale: float = 1.0) -> np.ndarray:
    """bool per detection (of one sign): its place holds at least two lines, more than max(5 A, width) apart.
    ``places_radec``: (ra, dec) of each, ``waves`` / ``widths`` in A."""
    rows = [dict(ra=p[0], dec=p[1], wave=float(w), width=float(d), pos_error=p[2] if len(p) > 2 else 0.0)
            for p, w, d in zip(places_radec, waves, widths)]
    keep = np.zeros(len(rows), bool)
    for members in V._group(rows, range(len(rows)), psf, scale):
        if V._n_lines(rows, members) > 1:
            keep[members] = True
    return keep


def evaluate(candidates, signs, cube, ctx, vacuum: bool = False) -> list[dict]:
    """line_record of every detection (of both signs) that has a source fit of at least LINE_SNR."""
    records = []
    for c, sign in zip(candidates, signs):
        fit = c.verify or {}
        if not np.isfinite(fit.get("ts", np.nan)) or np.sqrt(max(fit["ts"], 0)) < LINE_SNR:
            continue
        air = c.wave - float(a2v(np.array([c.wave]))[0] - c.wave) if vacuum else c.wave
        records.append(line_record(ctx, cube, fit, sign, air + fit["dwave"], c.wave + fit["dwave"], c.snr))
    return records


# ----------------------------------------------------------------------
# The other visit of the same field
# ----------------------------------------------------------------------

def forced(ctx, line, offsets_A=(0.0,)):
    """The line of an accepted source looked for at its place and wavelength in the exposures of ``ctx`` (another
    visit). Returns: per offset in A the chi-square of the source fit, best within the centre tolerance; 1 / error^2
    of the source flux per second at the place; the number of exposures with data there."""
    model = ctx["model"]
    exposures = next((a for a in ctx["arms"] if a and a[0]["wave"][0] <= line["wave"] <= a[0]["wave"][-1]), None)
    if exposures is None:
        return [0.0] * len(offsets_A), 0.0, 0
    arm = next(k for k, a in enumerate(ctx["arms"]) if a is exposures)
    lines = _lines(ctx, arm, line["width"])
    step = exposures[0]["step"]
    reach = int(np.ceil(line["wave"] * CENTRE_TOLERANCE_KMS[ctx["mode"]] / _C / step))
    out = []
    for off in offsets_A:
        best = 0.0
        for n in range(-reach, reach + 1):
            data = V.gather(exposures, lines, line["ra"], line["dec"], line["wave"] + off + n * step, model.reach,
                            sign=line["sign"])
            if data is not None:
                best = max(best, model.fit(*data, V.FLUX_ERROR_DEFAULT)["ts"])
        out.append(float(best))
    each = per_exposure(model, exposures, lines, line["ra"], line["dec"], line["sigma"], line["wave"], line["sign"])
    weight = sum(w * e["exptime"] ** 2 for (_, w, _, _), e in zip(each, exposures))          # flux per second
    return out, float(weight), int(sum(w > 0 for _, w, _, _ in each))
