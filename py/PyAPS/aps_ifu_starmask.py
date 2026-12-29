"""Foreground stars of an IFU field, masked before anything is sized (seg2d_star_mask). See doc/aps_ifu_gaia.md.

A star is a Gaia source that moves (aps_ifu_catalog: parallax or proper motion above 5 sigma), at its position of the
date of observation, checked against its light on the image. Its disc (mask_radius of its magnitude and the seeing) is
filled from the light round it before the detection, so that no star is sized or splits a source. A star whose disc
overlaps an extended source is **excluded**: it gets a mask row, and no spectrum takes its spaxels. Any other star is
given back to the image and is a target like any other. Filled values are used to detect, to size and to draw; never
in a spectrum, which is read from the cubes.
"""
import numpy as np
from astropy.io import fits
from scipy import ndimage

from PyAPS import aps_constants
from PyAPS import aps_ifu_catalog as catalog
from PyAPS import aps_ifu_gaia

CENTROID_AGREE = aps_ifu_gaia.PEAK_AGREE    # arcsec: a star's own light peak is taken this close to its position
GROWN = 1.5                                 # a source overlaps a star when it has more light outside GROWN radii
FILL_RING = 4.0                             # pixels (at least) of the ring a disc is filled from
WING_GMAG = 16.5                            # brighter than this, a star outside the field still has its wing masked
# bits of the LEFTOUT image of the patch map
EXCLUDED_STAR, OTHER_STAR, OTHER_SOURCE, WING, NO_DATA = 1, 2, 4, 8, 16


def beam_arcsec(infile):
    """FWHM of the image of a star, arcsec: the fibre and the seeing of the header"""
    header = fits.getheader(infile, 0)
    seeing = [float(header[k]) for k in ("AGXSEE", "AGYSEE") if 0 < float(header.get(k) or 0) < 10]
    return float(np.hypot(aps_constants.WEAVE_FIBRE_DIAMETER_ARCSEC["LIFU"], np.mean(seeing) if seeing else 1.0))


def radii_arcsec(stars, fwhm):
    """mask radius of every star, arcsec"""
    return np.atleast_1d(catalog.mask_radius(stars["g"], fwhm)).astype(float) if len(stars["ra"]) else np.array([])


def on_footprint(stars, wcs, footprint, radii_pix):
    """'field' for a star on the observed footprint, 'wing' for a bright one outside it whose disc reaches into it,
    '' for the rest, which do not enter at all"""
    n = len(stars["ra"])
    place = np.full(n, "", dtype="U5")
    if not n:
        return place
    x, y = [np.atleast_1d(v).astype(float) for v in wcs.world_to_pixel_values(stars["ra"], stars["dec"])]
    height, width = footprint.shape
    yy, xx = np.nonzero(footprint)
    for i in range(n):
        col, row = int(round(x[i])), int(round(y[i]))
        if 0 <= row < height and 0 <= col < width and footprint[row, col]:
            place[i] = "field"
        elif np.nan_to_num(stars["g"][i], nan=99.0) < WING_GMAG and len(xx) \
                and np.hypot(xx - x[i], yy - y[i]).min() <= radii_pix[i]:
            place[i] = "wing"
    return place


def place(stars, image, wcs):
    """(x, y, seen) on the image of every star. The positions are those of the date of observation; where the light
    of two or more stars agrees on an offset the whole field is moved by it (aps_ifu_gaia.peak_offset, already applied
    by the caller), and a star with a light peak of its own within CENTROID_AGREE is put on that peak (seen True)."""
    n = len(stars["ra"])
    x, y = np.zeros(n), np.zeros(n)
    seen = np.zeros(n, bool)
    if not n:
        return x, y, seen
    ra, dec = np.array(stars["ra"], float), np.array(stars["dec"], float)
    for index, east, north in aps_ifu_gaia.star_peaks(stars, image, wcs):
        if np.hypot(east, north) <= CENTROID_AGREE:
            seen[index] = True
            ra[index] += east / 3600.0 / np.cos(np.radians(dec[index]))
            dec[index] += north / 3600.0
    x, y = [np.atleast_1d(v).astype(float) for v in wcs.world_to_pixel_values(ra, dec)]
    return x, y, seen


def discs(x, y, radii_pix, shape):
    """one boolean mask per star"""
    yy, xx = np.indices(shape)
    return [np.hypot(xx - cx, yy - cy) <= r for cx, cy, r in zip(x, y, radii_pix)]


def union(masks, which, shape):
    out = np.zeros(shape, bool)
    for i in which:
        out |= masks[i]
    return out


def fill(image, hole):
    """`image` with the observed pixels of `hole` replaced by the light round each hole: a plane fitted, without its
    brightest and faintest tenth, to the ring round it. Pixels that hold no data stay without."""
    out = np.array(image, float)
    have = np.isfinite(out) & (out != 0)
    labels, n = ndimage.label(hole)
    for k in range(1, n + 1):
        here = labels == k
        width = max(FILL_RING, 0.5 * np.sqrt(here.sum() / np.pi))
        box = ndimage.find_objects(here.astype(int))[0]
        pad = int(np.ceil(width)) + 1
        box = tuple(slice(max(s.start - pad, 0), s.stop + pad) for s in box)
        local, data = here[box], have[box]
        ring = (ndimage.distance_transform_edt(~local) <= width) & ~hole[box] & data
        if ring.sum() < 3 or not (local & data).any():
            continue
        yy, xx = np.nonzero(ring)
        values = out[box][ring]
        low, high = np.percentile(values, [10, 90])
        use = (values >= low) & (values <= high)
        if use.sum() < 3:
            use = np.ones(len(values), bool)
        design = np.column_stack([np.ones(use.sum()), xx[use], yy[use]])
        coefficients = np.linalg.lstsq(design, values[use], rcond=None)[0]
        ty, tx = np.nonzero(local & data)
        patch = out[box]
        patch[ty, tx] = coefficients[0] + coefficients[1] * tx + coefficients[2] * ty
    return out


def blank(images, holes, more):
    """`images` without data in the discs of `holes` [(x, y, radius)] widened by `more` pixels"""
    out = []
    for image in images:
        yy, xx = np.indices(image.shape)
        covered = np.zeros(image.shape, bool)
        for x, y, radius in holes:
            covered |= np.hypot(xx - x, yy - y) <= radius + more
        out.append(np.where(covered, np.nan, image))
    return out


def overlapping(segmap, extended, masks, x, y, radii_pix):
    """indices of the stars whose disc overlaps an extended source: `segmap` and the labels `extended` of the
    detection made with every disc filled. A source that is only the rest of the star's own light (no more of it
    outside GROWN radii than the disc holds) does not count."""
    yy, xx = np.indices(segmap.shape)
    out = []
    for i, disc in enumerate(masks):
        if not disc.any():
            continue
        touched = set(np.unique(segmap[ndimage.binary_dilation(disc)])) & set(extended)
        grown = np.hypot(xx - x[i], yy - y[i]) <= GROWN * radii_pix[i]
        if any(((segmap == k) & ~grown).sum() > disc.sum() for k in touched):
            out.append(i)
    return out
