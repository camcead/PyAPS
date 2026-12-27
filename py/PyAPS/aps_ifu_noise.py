"""Noise-only images of an IFU field, from the differences of its single exposures.

No per-exposure cubes exist, so each exposure's fibres are collapsed like the white image and placed on the
cube grid with the fibre-to-spaxel overlap weights of aps_ifu_spaxel_contrib. One exposure minus the mean of
the others cancels what is on the sky and keeps the noise. This gridding is not the one CPS uses, so each
noise image is scaled to the scatter of the white image where that has no source.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from PyAPS import aps_ifu_collapse, aps_ifu_layered, aps_ifu_spaxel_contrib

FIBRE_RADIUS = 1.3  # arcsec


def exposure_groups(stack_files) -> list[list[str]]:
    """The single-exposure files behind the cube(s), one list per exposure (its arms), in time order."""
    groups: dict[float, list[str]] = {}
    for stack in stack_files:
        for single in aps_ifu_spaxel_contrib.resolve_single_exposure_files(str(stack)):
            header = fits.getheader(single)
            key = round(float(header.get("MJD-OBS", len(groups))), 4)
            groups.setdefault(key, []).append(single)
    return list(OrderedDict(sorted(groups.items())).values())


def exposure_fibres(files, **apsob_flags) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ra, dec, value) of the object fibres of one exposure; value is the fibre's white-light flux."""
    arms, ids = aps_ifu_collapse.load_arms(files, **apsob_flags)
    white = aps_ifu_collapse.collapse_spectra(arms)
    nspec, ra, dec, _status, targuse = aps_ifu_spaxel_contrib.read_fibtable_positions(files[0])
    row = {int(n): i for i, n in enumerate(nspec)}
    index = np.array([row.get(int(i), -1) for i in ids])
    use = (index >= 0) & np.isfinite(white.image)
    use &= np.array([i >= 0 and targuse[i] != "S" for i in index])
    return ra[index[use]], dec[index[use]], white.image[use]


def grid_fibres(ra, dec, value, header: fits.Header, shape) -> np.ndarray:
    """Fibre values on the cube grid (overlap-area weights); NaN where no fibre reaches."""
    wcs = WCS(header).celestial
    ny, nx = shape
    yy, xx = np.indices(shape)
    sky = wcs.pixel_to_world(xx.ravel(), yy.ravel()).icrs
    pixel = float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))))  # degrees
    weights = aps_ifu_spaxel_contrib.contributing_fibre_weights(
        sky.ra.deg, sky.dec.deg, np.asarray(ra), np.asarray(dec), FIBRE_RADIUS / 3600.0, pixel / np.sqrt(np.pi))
    out = np.asarray(weights @ np.asarray(value, dtype=np.float64))
    covered = np.asarray(weights.sum(axis=1)).ravel() > 0
    return np.where(covered, out, np.nan).reshape(ny, nx)


def difference_images(exposures) -> list[np.ndarray]:
    """For gridded exposure images (same shape): each exposure minus the mean of the others, where both exist.
    Two exposures give one image."""
    stack = np.array(exposures, dtype=np.float64)
    n = len(stack)
    if n < 2:
        return []
    out = []
    for k in range(n if n > 2 else 1):
        rest = np.delete(stack, k, axis=0)
        have = np.isfinite(rest)
        count = have.sum(axis=0)
        mean = np.divide(np.where(have, rest, 0.0).sum(axis=0), count, out=np.full(count.shape, np.nan),
                         where=count > 0)
        out.append(stack[k] - mean)
    return out


def scale_to(noise_images, white: np.ndarray, mask: np.ndarray | None = None) -> list[np.ndarray]:
    """Each noise image scaled so that its scatter outside `mask` equals that of `white` there (the white image
    with the light of large objects removed).
    Images with too little overlap are dropped."""
    out = []
    for image in noise_images:
        common = np.isfinite(image) & np.isfinite(white)
        if mask is not None:
            common &= ~mask
        if common.sum() < 500:
            continue
        centred = image - np.median(image[common])
        target = aps_ifu_layered.noise_rms(np.where(common, white, np.nan))
        own = aps_ifu_layered.noise_rms(np.where(common, centred, np.nan))
        if own > 0 and target > 0:
            out.append(centred * (target / own))
    return out


def field_noise_images(stack_files, header: fits.Header, shape, **apsob_flags) -> list[np.ndarray]:
    """Unscaled difference images of one field; [] when it has fewer than two usable exposures."""
    gridded = []
    for files in exposure_groups(stack_files):
        try:
            gridded.append(grid_fibres(*exposure_fibres(files, **apsob_flags), header, shape))
        except Exception as err:
            print("WARNING: noise image: exposure %s not used: %s: %s" % (files, type(err).__name__, err))
    return difference_images(gridded)
