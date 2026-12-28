"""A failed sky subtraction travels with the products as the header card APSSKYQC. Synthetic data only."""
import json
from pathlib import Path

import pytest
from astropy.io import fits
from astropy.table import Table

from PyAPS import aps_ifu_skyqc, aps_L2merge
from test_ifu_failures import GAL, Field
from test_ifu_zwarn import merge_inputs  # noqa: F401 - fixture


def sky(monkeypatch, flag):
    monkeypatch.setattr(aps_ifu_skyqc, "check_observation",
                        lambda infiles: dict(flag=flag, exposures=[], limits={}))


def test_the_patch_tables_carry_the_flag(tmp_path, monkeypatch):
    sky(monkeypatch, "failed")
    field = Field(tmp_path, monkeypatch, {0: GAL, 1: GAL})
    field.run()                                                              # the stage does not stop
    for tail in ("_targets.fits", "_targets_mod.fits"):
        with fits.open(field.path(tail), checksum=True) as hdul:
            assert hdul[1].header["APSSKYQC"] == "failed"
            assert hdul[1].columns.names == ["id", "RA_icrs", "DEC_icrs", "A_world", "B_world", "angle", "flag",
                                             "type", "Z", "ZERR", "ZWARN", "CLASS"]
    assert not list(tmp_path.glob("*.tmp"))


def test_the_candidate_table_is_marked_and_keeps_its_rows(tmp_path, monkeypatch):
    sky(monkeypatch, "suspect")
    aps_ifu_skyqc.report([], str(tmp_path), "x")
    path = tmp_path / "x_seg3d_candidates.fits"
    Table({"id": [1, 2], "snr": [7.0, 8.0]}).write(path)
    aps_ifu_skyqc.mark_tables(str(tmp_path), "x", [path, tmp_path / "missing.fits", tmp_path / "targets.txt"])
    table = Table.read(path)
    assert table.meta["APSSKYQC"] == "suspect" and list(table["id"]) == [1, 2]


def test_a_check_that_fails_leaves_no_earlier_flag(tmp_path, monkeypatch):
    (tmp_path / "x_skyqc.json").write_text(json.dumps({"flag": "failed"}))
    assert aps_ifu_skyqc.read_flag(tmp_path, "x_P0012") == "failed"

    def broken(infiles):
        raise RuntimeError("no header")

    monkeypatch.setattr(aps_ifu_skyqc, "check_observation", broken)
    with pytest.raises(RuntimeError):
        aps_ifu_skyqc.report([], str(tmp_path), "x")
    assert aps_ifu_skyqc.read_flag(tmp_path, "x_P0012") is None


@pytest.mark.parametrize("merge", [aps_L2merge.ifuExGalL2merge, aps_L2merge.ifuGalL2merge])
@pytest.mark.parametrize("flag", ["failed", "ok", None])
def test_the_l2_product_carries_the_flag(merge_inputs, merge, flag):   # noqa: F811
    infiles, outpath = merge_inputs
    for name in ("x_P0001_table", "x_P0001_BINSpectra"):
        Table({"BIN_ID": [0, 1]}).write(f"{outpath}/{name}.fits")
    if flag:
        Path(outpath, "x_skyqc.json").write_text(json.dumps({"flag": flag}))     # written for the field, not the patch
    assert merge(infiles, outpath, "x_P0001", patch_id=1) == 0
    assert fits.getheader(f"{outpath}/x_P0001_APS.fits").get("APSSKYQC") == flag
def test_the_patch_tables_carry_the_flag(tmp_path, monkeypatch):
    sky(monkeypatch, "failed")
    field = Field(tmp_path, monkeypatch, {0: GAL, 1: GAL})
    field.run()                                                              # the stage does not stop
    for tail in ("_targets.fits", "_targets_mod.fits"):
        with fits.open(field.path(tail), checksum=True) as hdul:
            assert hdul[1].header["APSSKYQC"] == "failed"
            assert hdul[1].columns.names == ["id", "RA_icrs", "DEC_icrs", "A_world", "B_world", "angle", "flag",
                                             "type", "Z", "ZERR", "ZWARN", "CLASS"]
    assert not list(tmp_path.glob("*.tmp"))


def test_the_candidate_table_is_marked_and_keeps_its_rows(tmp_path, monkeypatch):
    sky(monkeypatch, "suspect")
    aps_ifu_skyqc.report([], str(tmp_path), "x")
    path = tmp_path / "x_seg3d_candidates.fits"
    Table({"id": [1, 2], "snr": [7.0, 8.0]}).write(path)
    aps_ifu_skyqc.mark_tables(str(tmp_path), "x", [path, tmp_path / "missing.fits", tmp_path / "targets.txt"])
    table = Table.read(path)
    assert table.meta["APSSKYQC"] == "suspect" and list(table["id"]) == [1, 2]


def test_a_check_that_fails_leaves_no_earlier_flag(tmp_path, monkeypatch):
    (tmp_path / "x_skyqc.json").write_text(json.dumps({"flag": "failed"}))
    assert aps_ifu_skyqc.read_flag(tmp_path, "x_P0012") == "failed"

    def broken(infiles):
        raise RuntimeError("no header")

    monkeypatch.setattr(aps_ifu_skyqc, "check_observation", broken)
    with pytest.raises(RuntimeError):
        aps_ifu_skyqc.report([], str(tmp_path), "x")
    assert aps_ifu_skyqc.read_flag(tmp_path, "x_P0012") is None


@pytest.mark.parametrize("merge", [aps_L2merge.ifuExGalL2merge, aps_L2merge.ifuGalL2merge])
@pytest.mark.parametrize("flag", ["failed", "ok", None])
def test_the_l2_product_carries_the_flag(merge_inputs, merge, flag):   # noqa: F811
    infiles, outpath = merge_inputs
    for name in ("x_P0001_table", "x_P0001_BINSpectra"):
        Table({"BIN_ID": [0, 1]}).write(f"{outpath}/{name}.fits")
    if flag:
        Path(outpath, "x_skyqc.json").write_text(json.dumps({"flag": flag}))     # written for the field, not the patch
    assert merge(infiles, outpath, "x_P0001", patch_id=1) == 0
    assert fits.getheader(f"{outpath}/x_P0001_APS.fits").get("APSSKYQC") == flag
