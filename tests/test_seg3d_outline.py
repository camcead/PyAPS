"""seg3d: the outline of a line source measured on its narrow-band image (synthetic cubes only)."""
from __future__ import annotations

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
import astropy.units as u

from PyAPS import aps_ifu_seg3d as sg
from PyAPS.aps_utils import aperture_sky_region

SCALE = 0.5          # arcsec per spaxel
N = 160


def _header():
    hdr = fits.Header()
    for key, value in (("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", 150.0), ("CRVAL2", 30.0),
                       ("CRPIX1", N / 2), ("CRPIX2", N / 2), ("CDELT1", -SCALE / 3600), ("CDELT2", SCALE / 3600),
                       ("CUNIT1", "deg"), ("CUNIT2", "deg"), ("CTYPE3", "AWAV"), ("CRVAL3", 4950.0),
                       ("CRPIX3", 1), ("CDELT3", 1.0), ("CUNIT3", "Angstrom")):
        hdr[key] = value
    return hdr


def _cube(path, fwhm=(6.0, 6.0), peak=3.0, angle=0.0, line=True, continuum=0.0, seed=2):
    """a source at pixel (80, 80): Gaussian with the given FWHM along and across ``angle`` (arcsec, radians)"""
    rng = np.random.default_rng(seed)
    wave = 4950.0 + np.arange(101)
    y, x = np.mgrid[0:N, 0:N]
    along = (x - 80) * np.cos(angle) + (y - 80) * np.sin(angle)
    across = -(x - 80) * np.sin(angle) + (y - 80) * np.cos(angle)
    sig = [f / SCALE / 2.355 for f in fwhm]
    shape = np.exp(-0.5 * ((along / sig[0]) ** 2 + (across / sig[1]) ** 2))
    data = rng.normal(0.0, 1.0, (wave.size, N, N)) + continuum * shape[None]
    if line:
        data += peak * np.exp(-0.5 * ((wave - 5000.0) / 1.5) ** 2)[:, None, None] * shape[None]
    hdr = _header()
    hdus = [fits.PrimaryHDU(), fits.ImageHDU(data.astype(np.float32), hdr, name="BLUE_DATA"),
            fits.ImageHDU(np.ones_like(data, np.float32), hdr, name="BLUE_IVAR")]
    fits.HDUList(hdus).writeto(path)
    return str(path)


def _table(x=80, y=80, waves=(5000.0,)):
    wcs = WCS(_header()).celestial
    sky = wcs.pixel_to_world(x, y)
    n = len(waves)
    return Table(dict(id=np.arange(1, n + 1), RA_icrs=np.full(n, sky.ra.deg), DEC_icrs=np.full(n, sky.dec.deg),
                      wave_A=list(waves), snr=np.linspace(30, 20, n), fwhm_template_pix=np.full(n, 3.0),
                      no_continuum_counterpart=np.ones(n, bool), group_id=np.zeros(n, int)))


def _loaded(path):
    """the cube of a file written by _cube, as the search holds it"""
    with fits.open(path) as hdus:
        data, ivar = (np.array(hdus[k].data, float) for k in (1, 2))
        header = hdus[1].header
    return sg.Cube(data, ivar, header, 4950.0 + np.arange(len(data)), None, None)


def _outline(path, **kw):
    return sg.add_outlines(_table(**kw), _loaded(path))[0]


def test_the_outline_follows_the_size_and_centre_of_the_source(tmp_path):
    small = _outline(_cube(tmp_path / "s.fits", fwhm=(3.0, 3.0)), x=81, y=79)
    large = _outline(_cube(tmp_path / "l.fits", fwhm=(10.0, 10.0)), x=81, y=79)
    wcs = WCS(_header()).celestial
    true = wcs.pixel_to_world(80, 80)
    for row in (small, large):
        assert row["outline_measured"]
        assert SkyCoord(row["outline_RA"] * u.deg, row["outline_DEC"] * u.deg).separation(true).arcsec < 1.0
    d_small, d_large = (np.sqrt(r["outline_A"] * r["outline_B"]) for r in (small, large))
    assert 2.6 <= d_small < 7.0 < d_large < 20.0


def test_the_angle_is_the_one_the_patch_table_reads(tmp_path):
    for angle in (0.0, 0.6, 2.2):
        row = _outline(_cube(tmp_path / ("%d.fits" % int(10 * angle)), fwhm=(14.0, 4.0), angle=angle))
        wcs = WCS(_header()).celestial
        region = aperture_sky_region(row["outline_RA"], row["outline_DEC"], row["outline_A"], row["outline_B"],
                                     row["outline_angle"]).to_pixel(wcs)
        theta = region.angle.to_value("rad")
        assert abs((theta - angle + np.pi / 2) % np.pi - np.pi / 2) < 0.15
        assert row["outline_A"] > 2 * row["outline_B"]


def test_noise_or_continuum_only_gives_the_floor_circle(tmp_path):
    for name, kw in (("noise", dict(line=False)), ("continuum", dict(line=False, continuum=5.0))):
        row = _outline(_cube(tmp_path / (name + ".fits"), **kw))
        assert not row["outline_measured"]
        assert row["outline_A"] == row["outline_B"] == sg.OUTLINE_FLOOR_ARCSEC


def test_the_same_input_twice_gives_the_same_outline(tmp_path):
    path = _cube(tmp_path / "c.fits")
    a, b = _outline(path), _outline(path)
    assert all(a[k] == b[k] for k in a.colnames)


def test_the_merge_writes_the_outline_only_when_asked(tmp_path):
    nan3 = [[np.nan] * 3]
    patches = Table([[1], [150.2], [30.2], [1e-3], [1e-3], [0.0], [0.0], ["T"], nan3, nan3, nan3, [["", "", ""]]],
                    names=("id", "RA_icrs", "DEC_icrs", "A_world", "B_world", "angle", "flag", "type", "Z", "ZERR",
                           "ZWARN", "CLASS"),
                    dtype=[int, float, float, float, float, float, float, "U1", float, float, float, "U18"])
    found = sg.add_outlines(_table(), _loaded(_cube(tmp_path / "m.fits", fwhm=(8.0, 8.0))))
    plain = sg.merge_into_patch_table(patches, found, min_snr=10.0)[0]
    shaped = sg.merge_into_patch_table(patches, found, min_snr=10.0, outline=True)[0]
    assert plain.colnames == shaped.colnames == patches.colnames
    np.testing.assert_allclose(float(plain["A_world"][1]) * 3600, 2.0)
    assert float(shaped["A_world"][1]) * 3600 > 4.0
    np.testing.assert_allclose(float(shaped["B_world"][1]) * 3600, found["outline_B"][0])
