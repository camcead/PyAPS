"""Patch map of an IFU field (aps_ifu_patchmap): the same spaxels as the ellipses of the patch table."""
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from test_cube_corrections import write_cube

from PyAPS import aps_ifu_patchmap as pm
from PyAPS.aps_utils import gen_targlist

_AS = 1.0 / 3600.0


def patch_table(rows):
    """rows of (type, dx arcsec, dy arcsec, A arcsec, B arcsec, angle, class) around the centre of the test cube"""
    n = len(rows)
    ra = [150.0 + r[1] * _AS / np.cos(np.radians(30.0)) for r in rows]
    return Table(dict(id=np.arange(n), RA_icrs=ra, DEC_icrs=[30.0 + r[2] * _AS for r in rows],
                      A_world=[r[3] * _AS for r in rows], B_world=[r[4] * _AS for r in rows],
                      angle=[float(r[5]) for r in rows], flag=np.zeros(n), type=np.array([r[0] for r in rows], "U1"),
                      Z=np.full(n, 0.01), ZERR=np.full(n, 1e-4), ZWARN=np.zeros(n),
                      CLASS=np.array([r[6] for r in rows], "U18")))


ROWS = [("C", 0, 0, 60, 60, 0, "GALAXY"), ("T", -1.5, 0, 6, 4, 30, "GALAXY"), ("T", 1.5, 0, 6, 6, 0, "STAR"),
        ("M", 5, 5, 3, 3, 0, "")]


@pytest.fixture
def field(tmp_path):
    cube = write_cube(tmp_path / "stackcube_1.fit")
    path = tmp_path / "x_targets_mod.fits"
    table = patch_table(ROWS)
    table.write(path)
    return cube, path, table


def ids(cube, **kwargs):
    return gen_targlist(cube, "IFU", **kwargs)[0]


def test_every_aperture_of_the_table_has_the_spaxels_the_ellipse_selects(field, tmp_path):
    cube, path, table = field
    base = tmp_path / "x_targets.fits"
    table.write(base)
    assert pm.write_for_tables(cube, tmp_path, "x", path, [base]) == tmp_path / "x_patchmap.fits"
    patch_map = pm.PatchRegions(path)
    assert pm.PatchRegions(base).path == patch_map.path
    for row in table[table["type"] != "M"]:
        aperture = pm.aperture_of(row)
        assert np.array_equal(patch_map.aps_ids(aperture), ids(cube, area=aperture))
        gal = pm.aperture_of(row, 0.5)          # the default aperture of the Gal stage
        assert np.array_equal(patch_map.aps_ids(gal), ids(cube, area=gal))
    assert patch_map.aps_ids(pm.aperture_of(table[3])) is None          # a mask row is cut, not a region


def test_the_table_keeps_its_columns_and_rows(field, tmp_path):
    cube, path, table = field
    before = Table.read(path)
    pm.write_for_tables(cube, tmp_path, "x", path)
    after = Table.read(path)
    assert after.colnames == before.colnames and len(after) == len(before)
    for name in before.colnames:
        assert np.array_equal(np.asarray(after[name]), np.asarray(before[name])), name
    assert fits.getheader(path, 1)[pm.CARD] == "x_patchmap.fits"


def test_the_loader_takes_the_same_spaxels_from_the_map_as_from_the_ellipse(field, tmp_path):
    cube, path, table = field
    pm.write_for_tables(cube, tmp_path, "x", path)
    patch_map = pm.PatchRegions(path)
    masks = [pm.aperture_of(table[3])]
    mine, other = pm.aperture_of(table[1]), pm.aperture_of(table[2])
    for user_ids in (None, ids(cube, area=mine)[::2]):
        aps_ids, area = pm.select(patch_map.aps_ids(mine), user_ids, mine)
        assert area is None
        with_map = ids(cube, aps_ids=aps_ids, area=area, mask_areas=masks, exclusive=(mine, [other]))
        ellipse = ids(cube, aps_ids=user_ids, area=mine, mask_areas=masks, exclusive=(mine, [other]))
        assert with_map.size and np.array_equal(with_map, ellipse)


def test_owner_layer_gives_a_shared_spaxel_to_one_target(field, tmp_path):
    cube, path, table = field
    pm.write_for_tables(cube, tmp_path, "x", path)
    owner = fits.getdata(tmp_path / "x_patchmap.fits", "OWNER")
    assert owner.shape == (36, 40) and set(np.unique(owner)) == {0, 1, 2}
    first = ids(cube, area=pm.aperture_of(table[1])) - 1
    second = ids(cube, area=pm.aperture_of(table[2])) - 1
    shared = np.intersect1d(first, second)
    assert shared.size and set(np.unique(owner.ravel()[shared])) == {1, 2}
    assert np.all(owner.ravel()[np.union1d(first, second)] > 0)


def test_an_edited_row_or_a_table_without_a_map_uses_the_ellipse(field, tmp_path):
    cube, path, table = field
    assert pm.PatchRegions(path).path is None
    assert pm.PatchRegions(None).aps_ids(pm.aperture_of(table[1])) is None
    pm.write_for_tables(cube, tmp_path, "x", path)
    edited = table[1:2].copy()
    edited["A_world"] *= 1.5
    assert pm.PatchRegions(path).aps_ids(pm.aperture_of(edited[0])) is None
    assert pm.select(None, [1, 2], [1, 2, 3, 4, 5]) == ([1, 2], [1, 2, 3, 4, 5])
    pm.clear(tmp_path, "x", [path])
    assert not (tmp_path / "x_patchmap.fits").exists() and pm.CARD not in fits.getheader(path, 1)


def test_extragalactic_factor_of_a_single_target_is_in_the_map(tmp_path):
    cube = write_cube(tmp_path / "stackcube_1.fit")
    path = tmp_path / "x_targets_mod.fits"
    table = patch_table([("T", 0, 0, 4, 4, 0, "GALAXY")])       # no field row, one target: ExGal takes 3 x
    table.write(path)
    pm.write_for_tables(cube, tmp_path, "x", path)
    wide = pm.aperture_of(table[0], 3.0)
    assert np.array_equal(pm.PatchRegions(path).aps_ids(wide), ids(cube, area=wide))
