"""Is a catalogued star visible on a LIFU white image, and how far does its light reach?

No radius is typed in. The star is fitted as a point source of the field's image size on a local plane; it is
visible when its fitted height stands out from the same fit at blank positions round it; its radius is where its
wing falls below the scatter of the light round it. The wing shape is the median radial profile of isolated bright
stars measured on LIFU white images of development fields (:data:`PROFILE`, in units of the image FWHM).
"""
import numpy as np
from scipy.optimize import minimize

from PyAPS import aps_constants

#: light over fitted central height at r / FWHM = 0.1, 0.3, ... 2.9 (median of the measured stars)
PROFILE_R = tuple(0.1 + 0.2 * i for i in range(15))
PROFILE = (0.953, 0.741, 0.490, 0.239, 0.076, 0.027, 0.010, 0.005, 0.003, 0.002, 0.001, 0.001, 0.0005, 0.0003, 0.0002)
#: the wing beyond the last well measured point: WING[0] * (r / FWHM) ** WING[1]
WING = (0.0435, -5.3)
WING_FROM = 2.3

VISIBLE_SIGMA = 5.0     # the fitted height against its scatter at blank positions
SEARCH_ARCSEC = 1.5     # the light is looked for this far from the catalogue position
POINT_LIKE = 1.31       # a fitted width up to this many times the image size is a point source
MIN_COVERAGE = 0.6      # of the fit window
WIDTHS = (1.0, 0.8, 1.3, 1.7, 2.3)


def image_fwhm(primary_header):
    """FWHM of the image of a star, arcsec: the fibre and the guide-camera seeing of the header (1" if none)"""
    seeing = [float(primary_header[k]) for k in ("AGXSEE", "AGYSEE") if 0 < float(primary_header.get(k) or 0) < 10]
    return float(np.hypot(aps_constants.WEAVE_FIBRE_DIAMETER_ARCSEC["LIFU"], np.mean(seeing) if seeing else 1.0))


def _moffat(r, fwhm, beta=3.0):
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    return (1.0 + (r / alpha) ** 2) ** -beta


def _fit(image, yy, xx, cx, cy, fwhm_pix, window):
    """(height, residual sum of squares) of a point source plus a plane round (cx, cy); (nan, inf) without data"""
    ny, nx = image.shape
    i0, i1 = max(int(cx - window - 1), 0), min(int(cx + window + 2), nx)
    j0, j1 = max(int(cy - window - 1), 0), min(int(cy + window + 2), ny)
    if i1 - i0 < 5 or j1 - j0 < 5:
        return np.nan, np.inf
    u, v, z = xx[j0:j1, i0:i1] - cx, yy[j0:j1, i0:i1] - cy, image[j0:j1, i0:i1]
    r = np.hypot(u, v)
    use = (r <= window) & np.isfinite(z)
    if use.sum() < MIN_COVERAGE * np.pi * window * window:
        return np.nan, np.inf
    design = np.column_stack([_moffat(r[use], fwhm_pix), np.ones(use.sum()), u[use], v[use]])
    solution = np.linalg.lstsq(design, z[use], rcond=None)[0]
    return float(solution[0]), float(np.sum((z[use] - design @ solution) ** 2))


def _search(image, yy, xx, x, y, fwhm_pix, window, reach):
    """(height, x, y) of the best positive point source within `reach` pixels of (x, y); height nan when none"""
    def cost(position):
        if np.hypot(position[0] - x, position[1] - y) > reach:
            return 1e300
        height, rss = _fit(image, yy, xx, position[0], position[1], fwhm_pix, window)
        return rss if height > 0 else 1e300

    steps = np.linspace(-reach, reach, 7)
    grid = [(x + a, y + b) for a in steps for b in steps if np.hypot(a, b) <= reach * 1.0001]
    costs = [cost(p) for p in grid]
    best = grid[int(np.argmin(costs))]
    if min(costs) >= 1e300:
        return np.nan, x, y
    step = reach / 5.0
    found = minimize(cost, best, method="Nelder-Mead",
                     options={"xatol": 0.1, "maxiter": 60,
                              "initial_simplex": [best, (best[0] + step, best[1]), (best[0], best[1] + step)]})
    if found.fun <= min(costs):
        best = tuple(found.x)
    return _fit(image, yy, xx, best[0], best[1], fwhm_pix, window)[0], float(best[0]), float(best[1])


def radius_of(height, scatter, fwhm):
    """arcsec from the centre where a star of this central height falls below `scatter` per pixel"""
    if not (height > 0 and scatter > 0):
        return 0.0
    q = np.arange(0.0, 8.0, 0.02)                  # r / FWHM
    shape = np.where(q <= WING_FROM, np.interp(q, (0.0,) + PROFILE_R, (1.0,) + PROFILE),
                     WING[0] * np.maximum(q, 1e-3) ** WING[1])
    below = np.flatnonzero(shape < scatter / height)
    return float((q[below[0]] if len(below) else q[-1]) * fwhm)


def measure(image, x, y, pixel_arcsec, fwhm, others=(), seed=0):
    """What the white image shows at pixel (x, y), the catalogue position of a star at the date of observation.

    image : 2D, nan (or 0) where there is no data
    pixel_arcsec, fwhm : pixel size and image FWHM, arcsec (image_fwhm)
    others : (x, y) pixels of every other catalogue entry; blank positions keep clear of them

    Returns dict(visible, point_like, x, y, height, threshold, scatter, width, radius): (x, y) is where the light
    is (the catalogue position when not visible), radius in arcsec (0 when not visible), width in image FWHM.
    None when there is not enough data round the position to tell.
    """
    image = np.where(np.isfinite(image) & (image != 0), image, np.nan).astype(float)
    ny, nx = image.shape
    yy, xx = np.indices(image.shape)
    fwhm_pix = fwhm / pixel_arcsec
    window, reach = 2.0 * fwhm_pix, SEARCH_ARCSEC / pixel_arcsec
    if not np.isfinite(_fit(image, yy, xx, x, y, fwhm_pix, window)[0]):
        return None
    others = np.asarray(others, float).reshape(-1, 2)
    rng = np.random.default_rng(seed)
    blank, tries = [], 0
    while len(blank) < 60 and tries < 600:
        tries += 1
        d, angle = rng.uniform(6.0, 22.0) / pixel_arcsec, rng.uniform(0, 2 * np.pi)
        bx, by = x + d * np.cos(angle), y + d * np.sin(angle)
        if not (window <= bx < nx - window and window <= by < ny - window) or np.isnan(image[int(by), int(bx)]):
            continue
        if len(others) and np.hypot(*(others - (bx, by)).T).min() < fwhm_pix:
            continue
        height = _fit(image, yy, xx, bx, by, fwhm_pix, window)[0]
        if np.isfinite(height):
            blank.append(height)
    if len(blank) < 30:
        return None
    blank = np.array(blank)
    spread = 1.4826 * float(np.median(np.abs(blank - np.median(blank))))
    threshold = float(np.median(blank)) + VISIBLE_SIGMA * spread

    height, px, py = _search(image, yy, xx, x, y, fwhm_pix, window, reach)
    visible = bool(np.isfinite(height) and height > threshold)
    width, radius, scatter = 1.0, 0.0, np.nan
    # the light round the star, far enough out to be free of its own wing
    r = np.hypot(xx - x, yy - y) / fwhm_pix
    ring = (r > 4.0) & (r <= 7.0) & np.isfinite(image)
    if ring.sum() > 30:
        design = np.column_stack([np.ones(ring.sum()), xx[ring], yy[ring]])
        use = np.ones(ring.sum(), bool)
        for _ in range(3):
            residual = image[ring] - design @ np.linalg.lstsq(design[use], image[ring][use], rcond=None)[0]
            scatter = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
            use = np.abs(residual) < 3 * scatter
    if visible:
        width = min(WIDTHS, key=lambda s: _fit(image, yy, xx, px, py, s * fwhm_pix, window)[1])
        radius = radius_of(height, scatter, fwhm)
    else:
        px, py = x, y
    return dict(visible=visible, point_like=bool(visible and width <= POINT_LIKE), x=float(px), y=float(py),
                height=float(height) if np.isfinite(height) else 0.0, threshold=threshold, scatter=scatter,
                width=float(width), radius=radius)
