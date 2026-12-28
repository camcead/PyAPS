"""A detection whose centre is a star but whose light is mostly elsewhere (issue 56).

A patch is classed from a small disc at its centre. With a star on a galaxy that disc holds the
star, the patch gets only STAR classes and the galaxy stage never looks at it. For such a
detection the rest of its ellipse is classed too, and a galaxy found there takes the last rank, so
that `update_patch_table` makes a STAR row and a GALAXY row with the same aperture. No position,
size or number of detections changes.
"""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from regions import PixCoord

from PyAPS import aps_ifu_seg3d
from PyAPS.aps_utils import aperture_sky_region

R_FACTOR = 1.0              # on the radius where the point source reaches the noise
MIN_OUTER_TO_INNER = 1.0    # white light outside R over the light inside it
STAR_CLASSES = ('STAR', 'WD')
ZWARN_REDROCK = (1 << 16) - 1       # bits 0-15; higher bits are APS flags


def central_radius(fwhm, peak, sigma):
    """Radius (unit of `fwhm`) where a Gaussian point source of central value `peak` falls to `sigma`,
    never less than the half-width."""
    if not (peak > sigma > 0):
        return fwhm / 2.0
    return fwhm / 2.0 * max(1.0, np.sqrt(np.log2(peak / sigma)))


def _names(classes):
    out = [c.decode() if isinstance(c, bytes) else str(c) for c in np.atleast_1d(classes)]
    return [c.strip() for c in out]


def _ellipse(row):
    return [float(row['RA_icrs']), float(row['DEC_icrs']), float(row['A_world']) * 3600.0,
            float(row['B_world']) * 3600.0, float(row['angle'])]


class StarCentre:
    """The white-light image and field PSF FWHM (arcsec) the rule is measured on."""

    def __init__(self, image, wcs, fwhm_arcsec):
        data, mask = aps_ifu_seg3d.prepare_white(image)
        bkg, rms, _ = aps_ifu_seg3d.robust_background(
            data, mask, bw=max(4, min(64, data.shape[1] // 2)), bh=max(4, min(64, data.shape[0] // 2)))
        self.data = np.where(mask, 0.0, data - bkg)
        self.rms = np.broadcast_to(np.asarray(rms, dtype=float), data.shape)
        self.wcs = wcs
        self.fwhm = float(fwhm_arcsec)
        y, x = np.indices(data.shape)
        self.pixels = PixCoord(x, y)

    @classmethod
    def from_file(cls, white_file, fwhm_arcsec):
        with fits.open(white_file) as hdul:
            return cls(np.array(hdul[0].data, dtype=float), WCS(hdul[0].header).celestial, fwhm_arcsec)

    def inside(self, aperture):
        return aperture_sky_region(*aperture).to_pixel(self.wcs).contains(self.pixels)

    def applies(self, row):
        """A detection row with more than one rank, all of its retained classes stellar."""
        if str(row['type']).strip() != 'T' or np.ndim(row['CLASS']) == 0 or len(row['CLASS']) < 2:
            return False
        kept = [c for c in _names(row['CLASS']) if c not in ('', 'nan')]
        return bool(kept) and all(c in STAR_CLASSES for c in kept)

    def outer_area(self, row, table, centre, disc_diam):
        """(R arcsec, outer/inner light, mask_areas) to class the rest of `row`, or None."""
        patch = self.inside(_ellipse(row))
        disc = self.inside([centre[0], centre[1], disc_diam, disc_diam, 0.0])
        if not disc.any():
            return None
        peak = self.data[disc].max()
        sigma = np.median(self.rms[disc])
        radius = R_FACTOR * central_radius(self.fwhm, peak, sigma)
        centre_area = [centre[0], centre[1], 2 * radius, 2 * radius, 0.0]
        core = self.inside(centre_area)
        inner = self.data[patch & core].sum()
        outer = self.data[patch & ~core].sum()
        if not (inner > 0 and outer / inner > MIN_OUTER_TO_INNER):
            return None
        others = [_ellipse(r) for r in table if str(r['type']).strip() == 'T' and r['id'] != row['id']]
        return radius, outer / inner, [centre_area] + others

    @staticmethod
    def take_galaxy(row, zbest):
        """Put the best outer class on the last rank of `row` if it is a galaxy without Redrock warnings."""
        # one row holding the ranks: the first value is the best rank's
        best = {name: np.ravel(np.asarray(zbest[name]))[0] for name in ('Z', 'ZERR', 'ZWARN', 'CLASS')}
        if _names(best['CLASS'])[0] != 'GALAXY' or int(best['ZWARN']) & ZWARN_REDROCK:
            return False
        for name in ('Z', 'ZERR', 'ZWARN'):
            row[name][-1] = best[name]
        row['CLASS'][-1] = 'GALAXY'
        return True
