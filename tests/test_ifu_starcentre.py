import numpy as np
from astropy.table import Table
from astropy.wcs import WCS

from PyAPS import aps_ifu_starcentre as sc

PIX = 0.5 / 3600


def _wcs():
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [150.0, 20.0]
    w.wcs.crpix = [101, 101]
    w.wcs.cdelt = [-PIX, PIX]
    return w


def _field(galaxy):
    y, x = np.indices((200, 200)).astype(float)
    r2 = ((x - 100) ** 2 + (y - 100) ** 2) * 0.25              # arcsec^2
    image = np.random.default_rng(1).normal(100.0, 1.0, x.shape)
    image += 200 * np.exp(-r2 * 4 * np.log(2) / 2.7 ** 2) + galaxy * np.exp(-np.sqrt(r2) / 8)
    return sc.StarCentre(image, _wcs(), 2.7)


def _table(classes=('STAR', 'STAR', 'STAR')):
    return Table(rows=[(1, 150.0, 20.0, 60 / 3600, 40 / 3600, 0.0, 'T', list(classes),
                        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0, 0, 0])],
                 names=['id', 'RA_icrs', 'DEC_icrs', 'A_world', 'B_world', 'angle', 'type', 'CLASS', 'Z', 'ZERR', 'ZWARN'],
                 dtype=[int, float, float, float, float, float, 'U1', 'U6', float, float, int])


def test_radius_follows_peak_over_noise():
    assert sc.central_radius(2.0, 16.0, 1.0) == 2.0
    assert sc.central_radius(2.0, 1.5, 1.0) == 1.0
    assert sc.central_radius(2.0, 0.5, 1.0) == 1.0


def test_applies_only_to_stellar_detections():
    field = _field(20)
    assert field.applies(_table()[0])
    assert field.applies(_table(('STAR', 'WD', ''))[0])
    assert not field.applies(_table(('STAR', 'GALAXY', 'STAR'))[0])
    assert not field.applies(_table(('', '', ''))[0])


def test_star_on_galaxy_is_looked_at_and_a_lone_star_is_not():
    table = _table()
    radius, ratio, masked = _field(20).outer_area(table[0], table, (150.0, 20.0), 5.0)
    assert 2.7 / 2 < radius < 10 and ratio > 1 and len(masked) == 1
    assert _field(0).outer_area(table[0], table, (150.0, 20.0), 5.0) is None


def test_only_a_galaxy_without_redrock_warnings_is_taken():
    table = _table()
    # as rrweave_worker returns it for one spectrum: one row of ranks
    out = Table(dict(CLASS=[['GALAXY', 'STAR', 'QSO']], Z=[[0.016, 0.0, 1.0]], ZERR=[[1e-4, 0.0, 0.0]], ZWARN=[[4, 0, 0]]))
    assert not sc.StarCentre.take_galaxy(table[0], out)
    out['ZWARN'][0, 0] = 1 << 16
    assert sc.StarCentre.take_galaxy(table[0], out)
    assert list(table['CLASS'][0]) == ['STAR', 'STAR', 'GALAXY'] and table['Z'][0][2] == 0.016
