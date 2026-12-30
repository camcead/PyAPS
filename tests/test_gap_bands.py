"""The red end of the high-resolution red arm in the table of masked bands."""
from PyAPS import aps_constants


def test_hr_red_end_is_the_same_in_every_mode():
    red = {k: v for k, v in aps_constants.gap_bands.items() if k.endswith("HR_RED")}
    assert len(red) == 5
    for bands in red.values():
        assert len(bands) == 3                    # aps_rr takes the middle entry as the CCD gap
        assert bands[-1][0] == 6765.0             # [N II] 6583 at z = 0.026 (6755 A) is kept
        assert bands[-1][1] > 6825.0              # last wavelength with data
