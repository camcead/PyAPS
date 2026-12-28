"""Patch areas from the segments of a gap-aware detection (aps_ifu_segment)."""
import numpy as np
import pytest
from astropy.io import fits

from PyAPS import aps_ifu_segment as seg


def single_file(path, east_arcsec=0.0, north_arcsec=0.0, n=20):
    """a single exposure with a FIBTABLE: TARG = FIBRE + the offset"""
    ra = 150.0 + np.arange(n) * 2.0 / 3600.0
    dec = np.full(n, 30.0)
    use = np.array(["T"] * (n - 4) + ["S"] * 4)
    columns = [fits.Column(name="Nspec", format="J", array=np.arange(n) + 1),
               fits.Column(name="FIBRERA", format="D", array=ra), fits.Column(name="FIBREDEC", format="D", array=dec),
               fits.Column(name="TARGRA", format="D", array=ra + east_arcsec / 3600.0 / np.cos(np.radians(30.0))),
               fits.Column(name="TARGDEC", format="D", array=dec + north_arcsec / 3600.0),
               fits.Column(name="TARGUSE", format="1A", array=use)]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(columns, name="FIBTABLE")]).writeto(path)
    return str(path), ra, dec, fits.getdata(path, "FIBTABLE")


def test_fibres_are_placed_on_the_cube_by_their_fibre_position(tmp_path):
    path, ra, dec, table = single_file(tmp_path / "single_1.fit", east_arcsec=3.0, north_arcsec=2.0)
    order = np.array([5, 0, 19, 7])
    r = np.append(table["TARGRA"][order], [10.0, np.nan])
    d = np.append(table["TARGDEC"][order], [30.0, np.nan])
    out_ra, out_dec, nspec = seg.place_on_cube([path], r, d)
    assert np.allclose(out_ra[:4], ra[order], rtol=0, atol=1e-10) and np.allclose(out_dec[:4], dec[order])
    assert list(nspec) == [6, 1, 20, 8, -1, -1] and np.isnan(out_ra[4:]).all()


def test_an_observation_with_two_different_position_columns_is_flagged(tmp_path, capsys):
    good = single_file(tmp_path / "single_1.fit", east_arcsec=0.5)[0]
    bad = single_file(tmp_path / "single_2.fit", east_arcsec=3.0, north_arcsec=3.0)[0]
    assert seg.position_offset([bad]) == (pytest.approx(3.0, abs=1e-3), pytest.approx(3.0, abs=1e-3))
    worst, flagged = seg.offset_flag([[good]])
    assert worst == pytest.approx(0.5, abs=1e-3) and not flagged and "WARNING" not in capsys.readouterr().out
    worst, flagged = seg.offset_flag([[good], [bad]])
    assert worst == pytest.approx(3.0 * np.sqrt(2), abs=1e-2) and flagged and "report it to CPS" in capsys.readouterr().out

