"""A stage without any result is flagged and named; spectra without a usable pixel are not fitted. Synthetic data only."""
import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from PyAPS import ExGalPrepare, IFUExGalPrepare, MOSExGalPrepare, aps_constants, aps_L2merge
from test_ifu_zwarn import merge_inputs  # noqa: F401 - fixture

NAN = [np.nan, np.nan]
OK = [1.0, np.nan]                    # one measured row is enough


def write(outpath, head, ids, v=OK, flux=OK, index=OK, vrad=OK, teff=OK, teff_name="TEFF", error=1.0):
    key = {"BIN_ID": [0, 1], **ids}
    Table({**key, "V": v}).write(f"{outpath}/{head}_ppxf.fits", overwrite=True)
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(Table({"name": ["Ha"]}), name="SETUP"),
                  fits.BinTableHDU(Table({**key, "FLUX_Ha": flux, "EBMV": [0.1, 0.1]}))]).writeto(f"{outpath}/{head}_emippxf_BIN.fits", overwrite=True)
    Table({**key, "Hbeta_o": index, "ERR_Hbeta_o": NAN, "FWHM_FLAG": [3, 3]}).write(f"{outpath}/{head}_ls_ADAPTED.fits", overwrite=True)
    star = ids or {"BIN_ID": [0, 1]}
    Table({**star, "VRAD": vrad}).write(f"{outpath}/rvs_{head}.fits", overwrite=True)
    Table({**star, teff_name: teff}).write(f"{outpath}/ferre_{head}.fits", overwrite=True)
    Table({"BIN_ID": [0, 1], "ESPEC": np.full((2, 5), error)}).write(f"{outpath}/{head}_BINSpectra.fits", overwrite=True)
    Table({"BIN_ID": [0, 1]}).write(f"{outpath}/{head}_table.fits", overwrite=True)


IDS = {"APS_ID": [1, 2], "TARGID": ["a", "b"], "CNAME": ["c", "d"]}


@pytest.mark.parametrize("values, bits, empty", [
    ({}, 0, None),
    ({"flux": NAN, "index": NAN, "error": 1e18}, 4, "EMI,LS"),
    ({"index": NAN}, 4, "LS"),
    ({"teff": NAN}, 2, "FERRE"),
    ({"vrad": NAN, "v": NAN}, 6, "RVS,PPXF"),
])
def test_mos(merge_inputs, capsys, values, bits, empty):   # noqa: F811
    infiles, outpath = merge_inputs
    write(outpath, "x", IDS, **values)
    for name in ("zbest", "zspec", "rvsspec", "ferre_spec"):
        Table({**IDS, name: [1.0, 1.0]}).write(f"{outpath}/{name}_x.fits", overwrite=True)
    for name in ("ppxf_spec", "emippxf_spec_BIN"):
        Table({**IDS, name: [1.0, 1.0]}).write(f"{outpath}/x_{name}.fits", overwrite=True)
    assert aps_L2merge.mosL2merge(infiles, outpath, "x") == 0
    header, log = fits.getheader(f"{outpath}/x_APS.fits"), capsys.readouterr().out
    assert header["APSQFLAG"] == bits and header.get("APSEMPTY") == empty
    for stage in (empty or "").split(","):
        assert not stage or f"stage {stage} has no result: no finite value in 2 rows" in log
    assert ("2 of 2 input spectra have no pixel with a usable error" in log) == ("error" in values)


@pytest.mark.parametrize("values, bit, empty", [({}, 0, None), ({"index": NAN}, 8, "LS")])
def test_ifu_exgal(merge_inputs, values, bit, empty):   # noqa: F811
    infiles, outpath = merge_inputs
    write(outpath, "x_P0001", {}, **values)
    assert aps_L2merge.ifuExGalL2merge(infiles, outpath, "x_P0001", patch_id=1, no_spec_ext=True) == 0
    header = fits.getheader(f"{outpath}/x_P0001_APS.fits")
    assert header["APSQFLAG"] == bit and header.get("APSEMPTY") == empty


def test_ifu_gal_without_a_ferre_file(merge_inputs, capsys):   # noqa: F811
    infiles, outpath = merge_inputs
    write(outpath, "x_P0001", {}, teff_name="TEFF_FERRE")
    os.remove(f"{outpath}/ferre_x_P0001.fits")
    assert aps_L2merge.ifuGalL2merge(infiles, outpath, "x_P0001", patch_id=1, no_spec_ext=True) == 0
    header = fits.getheader(f"{outpath}/x_P0001_APS.fits")
    assert header["APSQFLAG"] == 2 and header["APSEMPTY"] == "FERRE"
    assert "stage FERRE has no result: no file ferre_x_P0001.fits" in capsys.readouterr().out


def test_unknown_columns_are_not_called_empty(tmp_path, capsys):
    Table({"BIN_ID": [0], "OTHER": [np.nan]}).write(tmp_path / "x.fits")
    assert aps_L2merge.stage_problem("FERRE", str(tmp_path / "x.fits"), 1) is None
    assert "not checked" in capsys.readouterr().out


@pytest.mark.parametrize("module", [MOSExGalPrepare, IFUExGalPrepare])
def test_no_usable_pixel_leaves_none(module):
    good, limit = np.arange(1, 5), aps_constants.large_error
    assert len(module.MaskGaps(np.full(6, 1e18), good, limit)) == 0
    assert len(module.MaskGaps(np.full(6, np.nan), good, limit)) == 0
    assert list(module.MaskGaps(np.array([1, 1, 1e18, 1, 1, 1.0]), good, limit)) == [1, 3, 4]


def test_a_dust_value_too_large_is_not_applied(capsys):
    configs = {"EBmV_APPLIED": 0.0}
    applied = ExGalPrepare.record_sfd(configs, [266.4, 192.86], [-28.9, 27.13], [33.7, 0.1], aps_ids=[1, 2])
    assert list(applied) == [0.0, 0.1] and "1 of 2 spectra are not corrected" in capsys.readouterr().out
    value, error = ExGalPrepare.ebmv_columns(configs, [1, 2])
    assert list(value) == [0.0, 0.1] and np.isnan(error[0]) and error[1] == pytest.approx(0.016)
    header = fits.Header()
    ExGalPrepare.write_ebmv_header(header, configs)
    assert header["EBMVFLAG"] == 3 and header["EBMVNOFF"] == 1
    assert list(ExGalPrepare.record_sfd({"EBmV_MAX": 50}, 266.4, -28.9, 33.7)) == [33.7]
