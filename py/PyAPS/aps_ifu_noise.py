"""Noise-only images of an IFU field, from its single exposures.

No per-exposure cubes exist, so the object fibres of the single exposures are placed on the cube grid with the
fibre-to-spaxel overlap weights of aps_ifu_spaxel_contrib, all together as in the cube, half of the exposures
with a minus sign. Before that the white image at its own position is taken off every fibre, so that what is on
the sky does not come through where the signs do not balance. The result covers the same area as the cube. The
gridding is not the one CPS uses, so each noise image is scaled to the scatter of the white image where that has
no source: the small-scale scatter of both where the white image has the least large-scale light. (A plain
scatter would count galaxy and nebula light as noise: few fields have a part without any.)
"""
from __future__ import annotations

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage

from PyAPS import aps_cube_corrections, aps_ifu_collapse, aps_ifu_layered, aps_ifu_positions, aps_ifu_spaxel_contrib

FIBRE_RADIUS = 1.3          # arcsec
LARGE_SCALE_ARCSEC = 4.0    # Gaussian sigma of the light taken off before scatters are compared
FAINT_PERCENT = 30.0        # "no source": the pixels with the least large-scale light
MIN_PIXELS = 500
SAME_EXPOSURE_DAYS = 0.001  # the arms of one exposure start within this; the next exposure much later


def exposure_groups(stack_files) -> list[list[str]]:
    """The single-exposure files behind the cube(s), one list per exposure (its arms), in time order."""
    timed, alone = {}, []
    for stack in stack_files:
        for single in aps_ifu_spaxel_contrib.resolve_single_exposure_files(str(stack)):
            start = fits.getheader(single).get("MJD-OBS")
            if start is None:
                alone.append(single)
            else:
                timed[str(single)] = (float(start), single)
    groups, first = [], None
    for start, single in sorted(timed.values(), key=lambda item: (item[0], str(item[1]))):
        if first is None or start - first > SAME_EXPOSURE_DAYS:
            groups.append([])
            first = start
        groups[-1].append(single)
    return groups + [[single] for single in alone]


def on_array(ra, dec, targuse, reach=5.2):
    """fibres of the LIFU array, by position: the group of fibres linked by less than `reach` arcsec (two fibre
    diameters) that holds more than half of all. TARGUSE = S also marks fibres INSIDE the array that L1 took for its
    sky; they are in the cube like any other. Without such a group (mIFU): the fibres not marked S."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    targuse = np.char.strip(np.char.upper(np.asarray(targuse).astype(str)))
    ok = np.flatnonzero(np.isfinite(ra) & np.isfinite(dec))
    plain = targuse != "S"
    if len(ok) < 2:
        return plain
    d_ra = (ra[ok] - ra[ok][0] + 180.0) % 360.0 - 180.0
    places = np.column_stack([d_ra * np.cos(np.radians(np.median(dec[ok]))), dec[ok]]) * 3600.0
    pairs = cKDTree(places).query_pairs(reach, output_type="ndarray")
    link = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(ok),) * 2)
    _n, group = connected_components(link, directed=False)
    size = np.bincount(group)
    if size.max() <= 0.5 * len(ok):
        return plain
    out = np.zeros(len(ra), bool)
    out[ok[group == size.argmax()]] = True
    return out


def exposure_fibres(files, pair="TARG", **apsob_flags) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ra, dec, value) of the object fibres of one exposure; value is the fibre's white-light flux."""
    arms, _ids, (ra, dec, targuse) = aps_ifu_collapse.load_arms(files, fibres=True, pair=pair, **apsob_flags)
    white = aps_ifu_collapse.collapse_spectra(arms)
    use = np.isfinite(white.image) & np.isfinite(ra) & np.isfinite(dec)
    # S also marks fibres inside the array (told by position with fibre_placement = auto)
    use &= on_array(ra, dec, targuse) if aps_ifu_positions.follows_cube() else targuse != "S"
    return ra[use], dec[use], white.image[use]


def grid_fibres(ra, dec, value, header: fits.Header, shape) -> np.ndarray:
    """Fibre values on the cube grid (overlap-area weights); NaN where no fibre reaches."""
    wcs = WCS(aps_cube_corrections.as_built(header)).celestial
    ny, nx = shape
    yy, xx = np.indices(shape)
    sky = wcs.pixel_to_world(xx.ravel(), yy.ravel()).icrs
    pixel = float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))))  # degrees
    weights = aps_ifu_spaxel_contrib.contributing_fibre_weights(
        sky.ra.deg, sky.dec.deg, np.asarray(ra), np.asarray(dec), FIBRE_RADIUS / 3600.0, pixel / np.sqrt(np.pi))
    out = np.asarray(weights @ np.asarray(value, dtype=np.float64))
    covered = np.asarray(weights.sum(axis=1)).ravel() > 0
    return np.where(covered, out, np.nan).reshape(ny, nx)


def sign_patterns(n: int) -> list[np.ndarray]:
    """Signs of n exposures with half of them (rounded down) negative: each pattern a different choice.
    Two exposures give one pattern, one exposure none."""
    if n < 2:
        return []
    half = n // 2
    out = []
    for k in range(1 if n == 2 else n):
        signs = np.ones(n)
        signs[[(k + i) % n for i in range(half)]] = -1.0
        out.append(signs)
    return out


def signed_images(exposures, reference: np.ndarray, header: fits.Header, shape) -> list[np.ndarray]:
    """Noise images from [(ra, dec, value)] per exposure; `reference` is the white image on the grid (its value at
    a fibre's position is taken off that fibre; NaN there counts as 0)."""
    patterns = sign_patterns(len(exposures))
    if not patterns:
        return []
    wcs = WCS(aps_cube_corrections.as_built(header)).celestial
    pixel = float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))))  # degrees
    smooth = aps_ifu_layered.smooth_image(reference, 0.5 / 3600.0 / pixel)
    ra, dec, rest, which = [], [], [], []
    for k, (r, d, value) in enumerate(exposures):
        x, y = wcs.world_to_pixel_values(r, d)
        at = ndimage.map_coordinates(smooth, [y, x], order=1, mode="constant", cval=0.0)
        ra.append(r); dec.append(d); rest.append(value - at); which.append(np.full(len(value), k))
    ra, dec, rest, which = (np.concatenate(v) for v in (ra, dec, rest, which))
    return [grid_fibres(ra, dec, signs[which] * rest, header, shape) for signs in patterns]


def _large_scale(image: np.ndarray, pixscale: float) -> np.ndarray:
    return aps_ifu_layered.smooth_image(image, LARGE_SCALE_ARCSEC / pixscale)


def faint_pixels(white: np.ndarray, use: np.ndarray, pixscale: float) -> np.ndarray:
    """The pixels of `use` where the large-scale light of `white` is lowest."""
    use = use & np.isfinite(white)
    if not use.any():
        return use
    level = _large_scale(white, pixscale)
    return use & (level <= np.percentile(level[use], FAINT_PERCENT))


def faint_rms(image: np.ndarray, white: np.ndarray, mask: np.ndarray | None, pixscale: float) -> float:
    """Small-scale scatter of `image` where `white` has the least light, outside `mask` (anywhere, when the mask
    leaves too little)."""
    have = np.isfinite(image) & np.isfinite(white)
    use = have & ~mask if mask is not None else have
    if use.sum() < MIN_PIXELS:
        use = have
    use = faint_pixels(white, use, pixscale)
    return aps_ifu_layered.noise_rms(np.where(use, image - _large_scale(image, pixscale), np.nan))


def scale_to(noise_images, white: np.ndarray, mask: np.ndarray | None, pixscale: float) -> list[np.ndarray]:
    """Each noise image scaled so that its scatter equals that of `white` where `white` has no source (`white`:
    the white image with the light of large objects removed; see faint_rms). Images with too little overlap with
    `white` outside `mask` are dropped."""
    out = []
    for image in noise_images:
        common = np.isfinite(image) & np.isfinite(white)
        if mask is not None:
            common &= ~mask
        if common.sum() < MIN_PIXELS:
            continue
        centred = image - np.median(image[common])
        target = faint_rms(white, white, ~common, pixscale)
        own = faint_rms(centred, white, ~common, pixscale)
        if own > 0 and target > 0:
            out.append(centred * (target / own))
    return out


def field_noise_images(stack_files, reference: np.ndarray, header: fits.Header, **apsob_flags) -> list[np.ndarray]:
    """Unscaled noise images of one field; [] when it has fewer than two usable exposures."""
    exposures = []
    pair = aps_ifu_positions.cube_pair(stack_files) if aps_ifu_positions.follows_cube() else "TARG"
    for files in exposure_groups(stack_files):
        try:
            exposures.append(exposure_fibres(
                files, pair=pair, **aps_ifu_collapse.flags_for(files, stack_files, apsob_flags)))
        except Exception as err:
            print("WARNING: noise image: exposure %s not used: %s: %s" % (files, type(err).__name__, err))
    return signed_images(exposures, reference, header, reference.shape)
