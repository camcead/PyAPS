"""The per-field patch picture reads what the preparation recorded and draws nothing outside the footprint."""
import json

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from PyAPS.apsPlot import ifu_patches

N = 80


def _wcs():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150.0, 30.0]
    wcs.wcs.crpix = [N / 2 + 0.5, N / 2 + 0.5]
    wcs.wcs.cd = [[-0.5 / 3600, 0], [0, 0.5 / 3600]]
    return wcs


def _field(tmp_path, with_map=True):
    """a square footprint in the middle of the image with one unobserved spot, one patch, two stars"""
    wcs = _wcs()
    image = np.full((N, N), np.nan)
    image[10:70, 10:70] = np.random.default_rng(1).normal(1.0, 0.1, (60, 60))
    image[30:36, 50:56] = np.nan
    fits.PrimaryHDU(image, header=wcs.to_header()).writeto(tmp_path / "f_white.fits")
    ra, dec = wcs.all_pix2world(40.0, 40.0, 0)
    Table(dict(id=[0, 1], RA_icrs=[float(ra)] * 2, DEC_icrs=[float(dec)] * 2, A_world=[40 / 3600, 8 / 3600],
               B_world=[40 / 3600, 6 / 3600], angle=[0.0, 30.0], flag=[0.0, 0.0], type=["C", "T"])
          ).write(tmp_path / "f_targets.fits")
    star_ra, star_dec = wcs.all_pix2world([20.0, 3.0], [20.0, 3.0], 0)       # the second one is outside
    stars = fits.table_to_hdu(Table(dict(source_id=[1, 2], ra=star_ra, dec=star_dec, g=[15.0, 14.0],
                                         excluded=[True, False])))
    fits.HDUList([fits.PrimaryHDU(), stars]).writeto(tmp_path / "f_gaia_sources.fits")
    if with_map:
        leftout = np.zeros((N, N), np.int16)
        leftout[18:23, 18:23] = 1
        leftout[30:36, 50:56] = 16
        regions = fits.BinTableHDU.from_columns(
            [fits.Column(name="ID", format="K", array=[1]), fits.Column(name="ANALYSIS", format="L", array=[True]),
             fits.Column(name="SPAXELS", format="PJ()", array=np.array([np.arange(2000, 2400)], dtype=object))],
            name="REGIONS")
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(leftout, name="LEFTOUT"), regions]
                     ).writeto(tmp_path / "f_patchmap.fits")
        (tmp_path / "f_seg2d_summary.json").write_text(json.dumps(dict(
            holes_share=0.04, star_mask=dict(on=True, catalogue_ok=True),
            whole_field=dict(on=True, share_setting=0.5, keep_star_pixels=False, patch_id=1, patch_share=0.62))))


def _trace(figure, name):
    return [t for t in figure.data if t.name == name]


def test_what_is_recorded_is_drawn_and_nothing_outside_the_footprint(tmp_path):
    _field(tmp_path)
    figure = ifu_patches.build_figure(ifu_patches.read_products(tmp_path, "f"))
    names = [t.name for t in figure.data]
    assert "analysis area of patch 1 (ExGal and Gal)" in names
    assert "left out: excluded star" in names and "never observed" in names
    assert "left out: wing of a star outside" not in names
    (stars,) = _trace(figure, "Gaia: moving star (G)")
    assert list(stars.text) == ["15.0"]                  # the star outside the footprint is not drawn
    title = figure.layout.title.text
    assert "holes 4%" in title and "62% of the field" in title and "star mask on" in title


def test_without_a_patch_map_the_picture_is_still_drawn_and_says_so(tmp_path):
    _field(tmp_path, with_map=False)
    figure = ifu_patches.build_figure(ifu_patches.read_products(tmp_path, "f"))
    names = [t.name for t in figure.data]
    assert "never observed" in names and "patch (id)" in names
    assert "no patch map written" in figure.layout.title.text
    assert "holes not recorded" in figure.layout.title.text
