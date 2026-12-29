"""Where the line search (seg3d) does not look: what seg2d has taken, by geometry only.

Every detection patch of the patch table is excluded with a margin round it (never less than one fibre, or the PSF of
the image when that is wider), and every star mask row as it stands. The whole-field row is not excluded by its
ellipse: only the pixels whose light is above the noise are, with the same margin, so that a galaxy that fills the field
leaves nothing and a star cluster leaves the space between its stars. A compact patch (its light no wider than
COMPACT_WIDTH PSF widths) is not excluded further than `cap` PSF widths from its centre, so that the wings of a bright
source do not block the search round it. No rule asks what a source is.
"""
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy import ndimage

from PyAPS import aps_constants, aps_ifu_gaia
from PyAPS import aps_ifu_segment as seg

MARGIN_CARD = "APSMARG"     # arcsec; in the header of a patch table whose ellipses already hold the margin
COMPACT_WIDTH = 1.5         # half-peak diameter of the light, in PSF widths, up to which a patch is compact
LIT_SIGMA = 3.0


def margin_arcsec(psf_arcsec, mode="LIFU"):
    """the margin round a detection: one fibre diameter, or the PSF of the data when it is wider"""
    fibre = aps_constants.WEAVE_FIBRE_DIAMETER_ARCSEC.get(mode, aps_constants.WEAVE_FIBRE_DIAMETER_ARCSEC["LIFU"])
    return float(max(fibre, psf_arcsec if psf_arcsec and np.isfinite(psf_arcsec) else 0.0))


def grow(mask, radius_pix):
    """every pixel within `radius_pix` of a pixel of `mask`"""
    if radius_pix <= 0 or not mask.any():
        return mask.copy()
    return ndimage.distance_transform_edt(~mask) <= radius_pix


def ellipse_with_margin(region, ellipse, outline, pixscale, margin, refit):
    """(ellipse, grown region) for a patch: the ellipse (x, y pixels; full axes a, b arcsec; angle degrees) must hold
    every pixel within `margin` arcsec of `region`. One that does already stays as it is. Else `refit`: the smallest
    ellipse round the grown region; else: both axes of the given one scaled until it holds it (never a smaller one)."""
    grown = grow(region, margin / pixscale) & outline
    x, y, a, b, angle = ellipse
    ys, xs = np.nonzero(grown)
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    along = ((xs - x) * c + (ys - y) * s) / (0.5 * a / pixscale)
    across = (-(xs - x) * s + (ys - y) * c) / (0.5 * b / pixscale)
    factor = float(np.sqrt(np.max(along ** 2 + across ** 2))) if xs.size else 0.0
    if factor <= 1.0:
        return ellipse, grown
    if refit:
        return seg.enclosing_ellipse(grown, pixscale), grown
    return (x, y, a * factor * (1 + 1e-9), b * factor * (1 + 1e-9), angle), grown


def lit_pixels(image, error, outline, psf_pix, sigma=LIT_SIGMA, noise_images=()):
    """pixels whose light, filtered with the PSF, is above `sigma` times its noise. `image`: white image with no sky
    level taken off (NaN without data); only a negative median of it, a sky subtracted too strongly, is taken off. The noise is measured from `noise_images`, the exposure-difference images on
    the same grid (aps_ifu_segment.noise_images), when there are any; else it is `error`, the error of each pixel from
    the variance, which can be several times too small."""
    have = outline & np.isfinite(image)
    if have.any():          # a sky subtracted too strongly would leave nothing lit: a negative median is the zero
        image = image - min(0.0, float(np.median(np.asarray(image)[have])))
    kernel = seg.psf_kernel(psf_pix)
    window = seg.NOISE_WINDOW_PSF * psf_pix
    if noise_images is not None and len(noise_images):
        noise = seg.NoiseMap(outline, window, images=noise_images)
    else:
        noise = seg.NoiseMap(outline, window, variance=np.asarray(error, float) ** 2)
    return (seg.snr_map(image, noise, kernel) > sigma) & outline


def light_width(image, x, y, region, psf_pix):
    """diameter (pixels) of the circle with the area of the connected light above half the peak at (x, y), over the
    level of a ring round `region`; inf when there is no peak there"""
    yy, xx = np.indices(image.shape)
    near = np.hypot(xx - x, yy - y) <= max(psf_pix, 1.0)
    ring = grow(region, 2 * psf_pix) & ~grow(region, 1.0) & np.isfinite(image)
    values = image[near & np.isfinite(image)]
    if not values.size:
        return np.inf
    level = float(np.median(image[ring])) if ring.any() else 0.0
    half = level + 0.5 * (float(values.max()) - level)
    if not values.max() > level:
        return np.inf
    labels, _ = ndimage.label(np.nan_to_num(image, nan=-np.inf) > half)
    here = labels[near & (labels > 0)]
    if not here.size:
        return np.inf
    return float(2 * np.sqrt((labels == np.bincount(here).argmax()).sum() / np.pi))


def exclude_map(patch_file, header, shape, image=None, error=None, psf_arcsec=None, cap=None, noise_images=None):
    """bool (ny, nx) on the cube grid, True = not searched.

    patch_file : the seg2d patch table (FITS)
    header, shape : celestial header and (ny, nx) of the cube
    image, error : the white image with no sky level taken off and its error, on the same grid; needed for the
                   whole-field row (type C) and to tell compact patches
    noise_images : exposure-difference images on the same grid; used for the noise of the whole-field row in place of
                   `error` when given
    psf_arcsec : PSF width of the image; None: one fibre diameter
    cap : radius, in PSF widths, beyond which a compact patch excludes nothing; None: no limit
    """
    wcs = WCS(header).celestial
    pixscale = aps_ifu_gaia.pixel_scale(wcs)
    psf = psf_arcsec if psf_arcsec and np.isfinite(psf_arcsec) else margin_arcsec(None)
    psf_pix = psf / pixscale
    table = Table.read(str(patch_file), hdu=1)
    held = fits.getheader(str(patch_file), 1).get(MARGIN_CARD)      # the table's ellipses already hold a margin
    margin = margin_arcsec(psf) / pixscale
    footprint = None if image is None else np.isfinite(image)
    outline = None if image is None else seg.field_outline(footprint)
    out = np.zeros(shape, bool)
    for row in table:
        kind = str(row["type"]).strip().upper()
        ra, dec = float(row["RA_icrs"]), float(row["DEC_icrs"])
        ellipse = aps_ifu_gaia.ellipse_pixels(wcs, shape, ra, dec, float(row["A_world"]) * 3600.0,
                                              float(row["B_world"]) * 3600.0, float(row["angle"]))
        if kind == "M":
            out |= ellipse
        elif kind == "C":
            if image is None or (error is None and not noise_images):
                print("WARNING: exclusion map: no image and error given; the whole-field row excludes nothing")
                continue
            out |= grow(lit_pixels(image, error, outline, psf_pix, noise_images=noise_images) & ellipse, margin)
        elif kind == "T":
            taken = ellipse if held is not None else grow(ellipse, margin)
            if cap is not None and image is not None:
                x, y = wcs.world_to_pixel_values(ra, dec)
                if light_width(image, float(x), float(y), ellipse, psf_pix) <= COMPACT_WIDTH * psf_pix:
                    yy, xx = np.indices(shape)
                    taken = taken & (np.hypot(xx - x, yy - y) <= max(margin, cap * psf_pix))
            out |= taken
    return out
