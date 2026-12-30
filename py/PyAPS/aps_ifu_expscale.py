"""Bring the exposures of a LIFU cube to one level, for DETECTION ONLY.

CPS builds a cube spaxel as the overlap-weighted mean of the fibres of all exposures. When one exposure is fainter
than another (clouds, a bright Moon removed differently, a pointing that lost light), each spaxel gets its own mix
and a smooth object turns into a lattice of dots. With the gain g_e of each exposure and the share s_e of each
exposure in a spaxel (the CPS overlap weights), the cube value of a smooth source is (sum s_e g_e) times its true
value, so it is put back by the per-spaxel factor ``scale / sum_e s_e g_e``. Spectra and measured fluxes of the
pipeline are not changed by anything here: the caller builds a detection image (or cube) from a copy.

Gains are measured per arm from pairs of fibres of different exposures that see the same place, never from field
totals. A gain is applied only when it differs from 1 by more than NSIGMA times its own uncertainty (jackknife over
blocks of sky); otherwise it is 1. ``scale`` keeps the summed light of the exposures what it was.
"""
import numpy as np
from astropy import wcs as astropy_wcs
from astropy.io import fits
from scipy.spatial import cKDTree

from PyAPS import aps_constants, aps_cube_corrections, aps_ifu_collapse, aps_ifu_noise

NSIGMA = 1.0            # a gain is applied when |ln g| exceeds this many of its uncertainties
PAIR_REACH = 1.0        # fibre diameters: two fibres closer than this overlap
PAIR_SNR = 5.0          # least S/N of a pair (both fibres, gain taken out) for it to carry information
MIN_PAIRS = 30          # per pair of exposures
BLOCKS = 4              # BLOCKS x BLOCKS blocks of sky for the jackknife
LOG_RANGE = 3.5         # widest |ln ratio| searched (a factor of 33)


def _ratio(va, ea, vb, eb, weight):
    """ln(g_a / g_b) from matched pairs: the R at which the weighted median of va/sqrt(R) - vb*sqrt(R) over the
    pairs with signal is zero. A median of differences: no division, negative values allowed, and the two sides of a
    source (where a small offset between the fibres raises one or the other) balance."""
    def median(log_r):
        half = np.exp(0.5 * log_r)
        a, b = va / half, vb * half
        use = (a + b) / np.sqrt((ea / half) ** 2 + (eb * half) ** 2) > PAIR_SNR
        if use.sum() < MIN_PAIRS:
            return None, 0
        d, w = (a - b)[use], weight[use]
        order = np.argsort(d)
        total = np.cumsum(w[order])
        return d[order][np.searchsorted(total, 0.5 * total[-1])], int(use.sum())

    low, high = -LOG_RANGE, LOG_RANGE
    for _ in range(30):
        mid = 0.5 * (low + high)
        value, _n = median(mid)
        if value is None:
            return None
        low, high = (mid, high) if value > 0 else (low, mid)
    return 0.5 * (low + high)


def fit_gains(x, y, value, error, exposure, diameter):
    """(ln gain, uncertainty) per exposure, geometric mean of the gains 1. x, y, diameter in the same unit.
    (zeros, inf) for an exposure that shares too little light with the others."""
    n = int(exposure.max()) + 1
    gain, sigma = np.zeros(n), np.full(n, np.inf)
    if n < 2:
        return gain, sigma
    places = np.column_stack([x, y])
    pairs = cKDTree(places).query_pairs(PAIR_REACH * diameter, output_type="ndarray")
    if not len(pairs):
        return gain, sigma
    a, b = pairs[:, 0], pairs[:, 1]
    swap = exposure[a] > exposure[b]
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    keep = exposure[a] != exposure[b]
    a, b = a[keep], b[keep]
    weight = 1.0 - np.hypot(*(places[a] - places[b]).T) / diameter
    middle = 0.5 * (places[a] + places[b])
    lo, hi = places.min(0), places.max(0)
    cell = np.clip(((middle - lo) / np.maximum(hi - lo, 1e-9) * BLOCKS).astype(int), 0, BLOCKS - 1)
    block = cell[:, 0] * BLOCKS + cell[:, 1]

    rows, ratios, errors = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            here = (exposure[a] == i) & (exposure[b] == j)

            def fit(sel):
                return _ratio(value[a[sel]], error[a[sel]], value[b[sel]], error[b[sel]], weight[sel])

            whole = fit(here) if here.any() else None
            if whole is None:
                continue
            left = [fit(here & (block != k)) for k in np.unique(block[here])]
            left = np.array([v for v in left if v is not None])
            if left.size < 4:
                continue
            spread = np.sqrt((left.size - 1) / left.size * np.sum((left - left.mean()) ** 2))
            row = np.zeros(n)
            row[i], row[j] = 1.0, -1.0
            rows.append(row)
            ratios.append(whole)
            errors.append(max(spread, 0.005))
    if not rows:
        return gain, sigma
    design, errors = np.array(rows), np.array(errors)
    tied = np.zeros(n, bool)
    tied[np.nonzero(design)[1]] = True
    a_w = np.vstack([design[:, tied] / errors[:, None], np.full(int(tied.sum()), 1e3)])
    b_w = np.append(np.array(ratios) / errors, 0.0)
    cov = np.linalg.pinv(a_w.T @ a_w)
    gain[tied] = cov @ (a_w.T @ b_w)
    sigma[tied] = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return gain, sigma


def spaxel_factor(x1, y1, exposure, gains, shape, radius_pix, scale, weights_choice=None):
    """(ny, nx) factor scale / sum_e share_e g_e from the CPS overlap weights; 1 where no fibre reaches.
    x1, y1: 1-based positions on the grid CPS built."""
    ny, nx = shape
    weights = aps_cube_corrections.cps_weight_matrix(x1, y1, nx, ny, radius_pix, weights_choice)
    total = np.asarray(weights @ np.ones(len(exposure))).ravel()
    mixed = np.asarray(weights @ np.asarray(gains, float)[exposure]).ravel()
    out = np.ones(nx * ny)
    np.divide(scale * total, mixed, out=out, where=(total > 0) & (mixed > 0))
    return out.reshape(ny, nx)


def _arm_fibres(single, header, apsob_flags):
    """(x, y, value, error) of the object fibres of one single-exposure file, sky level of its sky fibres taken out;
    read through APSOB; x, y are 1-based pixels of the raw cube grid (where CPS put the fibre)"""
    arms, _ids, (ra, dec, use) = aps_ifu_collapse.load_arms([single], fibres=True, pair="FIBRE", **apsob_flags)
    light = aps_ifu_collapse.collapse_spectra(arms)
    ok = np.isfinite(light.image) & (light.error > 0) & np.isfinite(ra) & np.isfinite(dec)
    array = aps_ifu_noise.on_array(ra, dec, use)       # S also marks fibres inside the array
    sky = light.image[ok & (use == "S") & ~array]
    ok &= array
    x, y = astropy_wcs.WCS(header).celestial.all_world2pix(ra[ok], dec[ok], 1)
    return x, y, light.image[ok] - (np.median(sky) if sky.size >= 5 else 0.0), light.error[ok]


def exposure_scale(infiles, nsigma=NSIGMA, weights=None, **apsob_flags):
    """Per-arm, per-spaxel factor that brings the exposures behind the cube(s) `infiles` to one level.

    Returns a dict: "factor" list of (ny, nx) arrays on the grid of the cube (aps_ifu_collapse.cube_grid), one per
    arm in wavelength order; "gain", "error" per arm and exposure (relative); "applied" per arm (bool per exposure);
    "note" (str). All factors are 1 when the exposures agree or cannot be compared, and when the single exposures
    are missing, which the note says. `weights`: "old" (default) or "fixed", the CPS that built the cubes
    (aps_cube_corrections.cps_weights_choice), returned as "weights". `apsob_flags` are those of
    aps_ifu_collapse.load_arms."""
    weights = aps_cube_corrections.cps_weights_choice(weights)
    infiles = [str(f) for f in infiles]
    shape, _header = aps_ifu_collapse.cube_grid(infiles)
    order = sorted(infiles, key=lambda f: float(fits.getheader(f, 1).get("CRVAL3", 0.0)))
    out = dict(factor=[np.ones(shape) for _ in order], gain=[], error=[], applied=[], note="", weights=weights)
    reference = aps_cube_corrections.reference_cube(infiles)
    grid = fits.getheader(reference, 1)                         # the grid CPS built, not the corrected one
    primary = fits.getheader(reference, 0)
    instrument = aps_cube_corrections.ifu_mode(primary)
    diameter = aps_constants.WEAVE_FIBRE_DIAMETER_ARCSEC.get(instrument or "LIFU")
    pixel = np.sqrt(aps_cube_corrections.spaxel_area_arcsec2(grid))
    notes = []
    for k, cube in enumerate(order):
        groups = aps_ifu_noise.exposure_groups([cube])
        head = fits.getheader(cube, 0)
        expected = sum(1 for key in head if key.startswith("PROV") and key != "PROV0000" and str(head[key]).strip())
        found = sum(len(g) for g in groups)
        if not groups or found < expected:
            notes.append(f"arm {k}: single exposures missing ({found} of {expected}); cube kept")
            out["gain"].append([]), out["error"].append([]), out["applied"].append([])
            continue
        data = [_arm_fibres(group[0], grid, aps_ifu_collapse.flags_for(group[:1], infiles, apsob_flags))
                for group in groups]
        x, y, value, error = (np.concatenate([d[i] for d in data]) for i in range(4))
        exposure = np.concatenate([np.full(len(d[0]), e) for e, d in enumerate(data)])
        log_gain, sigma = fit_gains(x * pixel, y * pixel, value, error, exposure, diameter)
        applied = np.isfinite(sigma) & (np.abs(log_gain) > nsigma * sigma)
        gains = np.where(applied, np.exp(log_gain), 1.0)
        light = np.array([value[exposure == e].sum() for e in range(len(data))])
        scale = 1.0
        if applied.any() and light.sum() > 0 and (light / gains).sum() > 0:
            scale = float(light.sum() / (light / gains).sum())
        if applied.any():
            out["factor"][k] = spaxel_factor(x, y, exposure, gains, shape, 0.5 * diameter / pixel, scale, weights)
        if not np.isfinite(sigma).all():
            notes.append(f"arm {k}: too little common light to compare every exposure; those kept")
        out["gain"].append([float(v) for v in np.exp(log_gain)])
        out["error"].append([float(v) for v in np.exp(log_gain) * sigma])
        out["applied"].append([bool(v) for v in applied])
    out["note"] = "; ".join(notes)
    print("exposure scale: CPS overlap weights '%s' (no header says which CPS built a cube; APS_CPS_WEIGHTS=fixed "
          "for cubes of the fixed one)" % weights)
    for k in range(len(order)):
        print("exposure scale arm %d: gain %s +- %s applied %s" % (
            k, np.round(out["gain"][k], 3).tolist(), np.round(out["error"][k], 3).tolist(), out["applied"][k]))
    if out["note"]:
        print("WARNING: exposure scale: " + out["note"])
    return out
