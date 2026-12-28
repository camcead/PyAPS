"""The ``flag`` column of a patch table is provenance (3: added by seg3d); the flag bits of sep do not go into it.
Synthetic data only."""
import numpy as np
from astropy.table import Table
from astropy.wcs import WCS

from PyAPS import aps_ifu_prepare as prep
from PyAPS import aps_ifu_seg3d


def test_the_flag_bits_of_sep_stay_out_of_the_patch_table(tmp_path, capsys):
    """sep sets 1 (merged), 2 (truncated) and both, 3, which in a patch table means "added by seg3d"."""
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval, wcs.wcs.crpix = [150.0, 30.0], [50.0, 50.0]
    wcs.wcs.cdelt = [-0.5 / 3600.0, 0.5 / 3600.0]
    wcs.wcs.radesys = "ICRS"
    objects = np.zeros(5, dtype=[(n, "f8") for n in ("x", "y", "a", "b", "theta", "flux")] + [("flag", "i4")])
    objects["x"] = objects["y"] = [20.0, 30.0, 40.0, 50.0, 60.0]
    objects["a"], objects["b"] = 2.0, 1.0
    objects["flux"] = [5.0, 4.0, 3.0, 2.0, 1.0]
    objects["flag"] = [0, 1, 2, 3, 4]
    step = object.__new__(prep.ifu_seg2d)
    step.__dict__.update(objects=objects, extc_wcs=wcs, outpath=str(tmp_path), headname="x", radii_factor=7.0,
                         icrs_param=dict(RA_CENT=150.0, DEC_CENT=30.0, RA_WIDTH=0.02, DEC_WIDTH=0.02),
                         mask_stars=False, gaia_stars=None, field_rules=None, _class_ntop=1,
                         segmap=np.zeros((100, 100), np.int32), whiteimage=str(tmp_path / "none.fits"))
    step.create_aps_targets()
    written = Table.read(tmp_path / "x_targets.fits")
    assert list(written["flag"]) == [0.0] * 6
    assert aps_ifu_seg3d.SEG3D_PROVENANCE_FLAG == 3.0 and not np.any(written["flag"] == 3.0)
    assert "2: 1, 3: 2, 4: 3, 5: 4" in capsys.readouterr().out
