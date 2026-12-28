"""Brightness-weighted, grown region for the spectrum of a patch (setting ``class_region = light``).

One weight per spaxel, the same at every wavelength: the smoothed white-light image minus sky, positive only.
Spaxels are added from the brightest down while the S/N with shared-fibre noise still rises. See
doc/aps_ifu_region.md.
"""
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import astropy.units as u
from scipy import ndimage

from PyAPS import aps_constants, aps_cube_corrections

SMOOTH_PIX = 1.5      # Gaussian sigma of the white image, pixels
POOL_ARCSEC = 10.0    # radius round the patch position added to its outline
OTHER_GROW = 2        # pixels kept clear round other patches
FIRST_STEP = 8        # spaxels of the first step; then int(1.6 n) + 1
GAIN = 1.02           # a larger region replaces the best one only when the S/N rises by this factor


def light_pool(white, white_wcs, segmap, spaxel_ra, spaxel_dec, ra, dec, pool_arcsec=POOL_ARCSEC):
    """candidate spaxels of the patch at (ra, dec), brightest first.

    white, segmap: the segmentation's image and label map, on the grid of white_wcs. spaxel_ra, spaxel_dec: sky
    position of every cube spaxel (2D, degrees). Returns (APS_IDs, weights), or None when the position is in no
    segment or the region is empty; the caller then keeps the circle.
    """
    white, segmap = np.asarray(white, float), np.asarray(segmap).astype(int)
    cover = np.isfinite(white) & (white != 0)
    x, y = white_wcs.world_to_pixel(SkyCoord(ra * u.deg, dec * u.deg))
    ix, iy = int(np.round(float(x))), int(np.round(float(y)))
    ny, nx = white.shape
    if not (0 <= ix < nx and 0 <= iy < ny) or segmap[iy, ix] <= 0:
        return None
    own = segmap[iy, ix]
    outside = cover & (segmap == 0)
    sky = np.median(white[outside]) if outside.any() else 0.0
    light = ndimage.gaussian_filter(np.where(cover, white - sky, 0.0), SMOOTH_PIX)
    other = ndimage.binary_dilation((segmap > 0) & (segmap != own), iterations=OTHER_GROW) & (segmap != own)

    px, py = white_wcs.world_to_pixel(SkyCoord(spaxel_ra * u.deg, spaxel_dec * u.deg))
    px, py = np.round(px).astype(int), np.round(py).astype(int)
    inside = (px >= 0) & (px < nx) & (py >= 0) & (py < ny)
    cx, cy = np.clip(px, 0, nx - 1), np.clip(py, 0, ny - 1)
    r = np.hypot((spaxel_ra - ra) * np.cos(np.radians(dec)), spaxel_dec - dec) * 3600.0
    pool = inside & cover[cy, cx] & ~(other[cy, cx] & inside) & ((segmap[cy, cx] == own) | (r <= pool_arcsec))
    value = np.where(pool, light[cy, cx], 0.0).ravel()
    order = np.flatnonzero(value > 0)
    if not order.size:
        return None
    order = order[np.argsort(-value[order], kind="stable")]      # ties by pixel number: repeatable
    return order + 1, value[order]


class LightRegion:
    """the segmentation of one field, asked for the candidate spaxels of each of its patches"""

    def __init__(self, cube, white_image, segmap):
        """cube: one L1 cube of the field (for the spaxel positions); white_image: the segmentation's image
        (FITS); segmap: its label map."""
        with fits.open(white_image) as hdul:
            hdu = next(h for h in hdul if h.data is not None)
            self.white, self.wcs = np.array(hdu.data, float), WCS(hdu.header).celestial
        self.segmap = np.asarray(segmap)
        assert self.segmap.shape == self.white.shape, "segmentation map and white image differ in shape"
        with fits.open(cube, memmap=True) as hdul:
            spaxels = aps_cube_corrections.cube_wcs(hdul[1].header, hdul[0].header).celestial
            nx, ny = hdul[1].header["NAXIS1"], hdul[1].header["NAXIS2"]
        x, y = np.meshgrid(np.arange(nx), np.arange(ny))
        self.ra, self.dec = spaxels.all_pix2world(x, y, 0)

    def pool(self, row):
        """(APS_IDs, weights) of a patch-table row, or None: rows that are not segmentation patches (the
        whole-field row, mask rows, line-only rows of the 3D detection) keep the circle"""
        if str(row["type"]).strip() != "T" or float(row["flag"]) == 3.0:
            return None
        return light_pool(self.white, self.wcs, self.segmap, self.ra, self.dec,
                          float(row["RA_icrs"]), float(row["DEC_icrs"]))


def steps(n):
    """sizes tried for a pool of n spaxels"""
    out, size = [], FIRST_STEP
    while n > 0:
        out.append(min(size, n))
        if out[-1] == n:
            break
        size = int(size * 1.6) + 1
    return out


def combine(flux, ivar, weight):
    """(flux, variance) of the weighted mean of spaxels (nspaxel, nwave) with one weight per spaxel.

    A channel without data in a spaxel is left out and the weights renormalised; variance inf where none has.
    The variance is the quadrature one, without the shared-fibre factor.
    """
    good = ivar > 10.0 / aps_constants.large_error ** 2
    a = np.where(good, np.asarray(weight, float)[:, None], 0.0)
    norm = a.sum(axis=0)
    ok = norm > 0
    out = np.zeros(flux.shape[1])
    var = np.full(flux.shape[1], np.inf)
    out[ok] = (a * np.nan_to_num(flux)).sum(axis=0)[ok] / norm[ok]
    var[ok] = (a ** 2 / np.where(good, ivar, 1.0)).sum(axis=0)[ok] / norm[ok] ** 2
    return out, var


def arm_snr(flux, var, eta):
    """median S/N per channel of a combined spectrum, with the shared-fibre factor"""
    good = np.isfinite(var) & (var > 0)
    if not good.any():
        return 0.0
    return float(np.median(flux[good] / np.sqrt(var[good])) / eta)


def grow(fluxes, ivars, weight, etas):
    """number of spaxels (brightest first) to use.

    fluxes, ivars: one (nspaxel, nwave) array per arm, spaxels in pool order. etas[k][arm]: shared-fibre factor
    of the first steps(n)[k] spaxels. The S/N is the quadrature sum over the arms.
    """
    best = None
    for k, size in enumerate(steps(len(weight))):
        values = [arm_snr(*combine(f[:size], v[:size], weight[:size]), etas[k][arm])
                  for arm, (f, v) in enumerate(zip(fluxes, ivars))]
        snr = float(np.sqrt(np.sum(np.square(values))))
        if best is None or snr > best[0] * GAIN:
            best = (snr, size)
    return best[1]
