"""LIFU fields with holes: how much was never observed, the interpolated image, and candidates next to a gap."""
import numpy as np
from astropy.io import fits

from PyAPS import aps_ifu_collapse


def _cube(folder, image, mode="LIFU", name="stackcube_1.fit"):
    head = fits.Header({"OBSMODE": mode, "FPMODE": mode, "AGXSEE": 1.0, "AGYSEE": 1.0})
    wcs = fits.Header({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 150.0, "CRVAL2": 2.0, "CRPIX1": 40,
                       "CRPIX2": 40, "CD1_1": -0.5 / 3600, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 0.5 / 3600,
                       "RADESYS": "ICRS"})
    hdus = [fits.PrimaryHDU(header=head)] + [fits.ImageHDU() for _ in range(5)] + [fits.ImageHDU(image, wcs)]
    path = folder / name
    fits.HDUList(hdus).writeto(path)
    return str(path)


def _full():
    return np.ones((80, 80), dtype=np.float32)


def _lattice():
    image = _full()
    image[::2] = np.nan
    image[:, ::3] = np.nan
    return image


def test_full_field_has_no_holes(tmp_path):
    assert aps_ifu_collapse.hole_fraction([_cube(tmp_path, _full())]) < 0.02


def test_lattice_is_holes(tmp_path):
    assert aps_ifu_collapse.hole_fraction([_cube(tmp_path, _lattice())]) > aps_ifu_collapse.MAX_HOLE_FRACTION


def test_a_file_that_cannot_be_opened_is_left_to_the_reading_step(tmp_path):
    bad = tmp_path / "bad.fit"
    bad.write_text("not FITS")
    assert aps_ifu_collapse.hole_fraction([str(bad), str(tmp_path / "missing.fit")]) == 0.0


def test_a_cube_without_its_collapsed_image_counts_as_holes(tmp_path):
    head = fits.Header({"OBSMODE": "LIFU"})
    path = tmp_path / "short.fit"
    fits.PrimaryHDU(header=head).writeto(path)
    assert aps_ifu_collapse.hole_fraction([str(path)]) == 1.0


def test_other_modes_are_not_measured(tmp_path):
    assert aps_ifu_collapse.hole_fraction([_cube(tmp_path, _lattice(), mode="MIFU")]) == 0.0


def test_interpolation_fills_the_gaps_and_keeps_the_level(tmp_path):
    out = aps_ifu_collapse.interpolate_gaps(_lattice(), 2.2)
    inside = out[10:70, 10:70]
    assert np.isfinite(inside).all()
    np.testing.assert_allclose(inside, 1.0, rtol=1e-6)


def test_candidate_next_to_a_gap_inside_the_field(tmp_path):
    from astropy.wcs import WCS
    image = _full()
    image[38:42, 38:42] = np.nan
    cube = _cube(tmp_path, image)
    wcs = WCS(fits.getheader(cube, 6)).celestial
    ra, dec = wcs.all_pix2world([40, 20], [40, 20], 0)
    assert list(aps_ifu_collapse.near_hole([cube], ra, dec)) == [True, False]


def test_the_ragged_edge_is_not_a_hole(tmp_path):
    from astropy.wcs import WCS
    image = _full()
    image[0:2, 30:33] = np.nan
    cube = _cube(tmp_path, image)
    ra, dec = WCS(fits.getheader(cube, 6)).celestial.all_pix2world([31], [3], 0)
    assert not aps_ifu_collapse.near_hole([cube], ra, dec)[0]
