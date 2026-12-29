"""A LIFU observation without a complete dither is one patch: the check that decides it."""
import numpy as np
from astropy.io import fits

from PyAPS import aps_ifu_collapse

OFFSETS = [(0.0, 0.0), (1.9, 0.0), (1.0, -1.7)]


def _observation(folder, offsets=OFFSETS, stacked=None, filled=True, mode="LIFU", keep_singles=True):
    """A stack cube and its single exposures; `stacked` is the number of singles in the stack (default all)."""
    names = [f"single_{i}.fit" for i in range(len(offsets))]
    used = names[: len(names) if stacked is None else stacked]
    head = fits.Header({"OBSMODE": mode, "FPMODE": mode, "NCOMB": len(used)})
    for i, name in enumerate(used, 1):
        head[f"PROV{i:04d}"] = name
    image = np.ones((60, 60), dtype=np.float32)
    if not filled:
        image[::2] = np.nan
        image[:, ::3] = np.nan
    hdus = [fits.PrimaryHDU(header=head)] + [fits.ImageHDU() for _ in range(5)] + [fits.ImageHDU(image)]
    cube = folder / "stackcube_1.fit"
    fits.HDUList(hdus).writeto(cube)
    if keep_singles:
        for name, (ra, dec) in zip(names, offsets):
            h = fits.Header({"OBID": 1, "OBSTART": 61000.5, "CAMERA": "WEAVERED", "RAOFF": ra, "DECOFF": dec})
            fits.PrimaryHDU(header=h).writeto(folder / name)
    return [str(cube)]


def test_complete_dither(tmp_path):
    assert aps_ifu_collapse.dither_fault(_observation(tmp_path)) == ""


def test_one_exposure(tmp_path):
    assert "1 exposure" in aps_ifu_collapse.dither_fault(_observation(tmp_path, offsets=OFFSETS[:1]))


def test_two_exposures(tmp_path):
    assert "2 exposure" in aps_ifu_collapse.dither_fault(_observation(tmp_path, offsets=OFFSETS[:2]))


def test_no_offsets(tmp_path):
    fault = aps_ifu_collapse.dither_fault(_observation(tmp_path, offsets=[(0.0, 0.0)] * 3, filled=False))
    assert "1 dither position" in fault


def test_one_exposure_left_out_of_the_stack(tmp_path):
    fault = aps_ifu_collapse.dither_fault(_observation(tmp_path, offsets=OFFSETS + [(0.5, 0.5)], stacked=3))
    assert "does not include single_3.fit" in fault


def test_gaps_without_the_single_exposures(tmp_path):
    fault = aps_ifu_collapse.dither_fault(_observation(tmp_path, filled=False, keep_singles=False))
    assert "gaps between the fibres" in fault


def test_unreadable_cube_counts_as_not_complete(tmp_path):
    cube = tmp_path / "stackcube_bad.fit"
    cube.write_text("not FITS")
    assert "could not be checked" in aps_ifu_collapse.dither_fault([str(cube)])


def test_other_modes_are_not_checked(tmp_path):
    assert aps_ifu_collapse.dither_fault(_observation(tmp_path, offsets=OFFSETS[:1], mode="MIFU")) == ""
