"""Every step of the IFU route that measures light or noise uses the wavelength ranges of the script parameters."""
import inspect

import numpy as np
import pytest
import yaml
from astropy.io import fits

from PyAPS import (aps_common_args, aps_ifu_collapse, aps_ifu_lines, aps_ifu_seg3d_residual, aps_ifu_sources, aps_utils)


def info(mode, res, cameras):
    return dict(mode=mode, res_mode=[res] * len(cameras), camera=cameras, wlranges=[[1.0, 2.0]] * len(cameras))


@pytest.fixture
def shipped(monkeypatch, tmp_path):
    """no filled-in script parameters: the shipped example is what remains"""
    monkeypatch.setenv("PYAPS_CONFIGDIR", str(tmp_path))
    monkeypatch.delenv("PYAPS_HOME", raising=False)
    return aps_utils.script_params_ranges(aps_utils.Path(aps_utils.__file__).resolve().parents[2]
                                          / "configs" / "script_params.yaml.example")


@pytest.mark.parametrize("mode", ["LIFU", "MIFU", "MOSLIFU", "MOSMIFU"])
@pytest.mark.parametrize("res, cameras", [("LR", ["BLUE", "RED"]), ("HR", ["BLUE", "RED"]), ("HR", ["GREEN", "RED"])])
def test_every_ifu_setup_has_a_range(shipped, mode, res, cameras):
    for low, high in aps_utils.ranges_of_setups(info(mode, res, cameras), shipped):
        assert 3000 < low < high < 10000


def test_a_setup_without_a_range_keeps_the_file_and_says_so(capsys):
    assert aps_utils.ranges_of_setups(info("LIFU", "LR", ["BLUE"]), {}) == [[1.0, 2.0]]
    assert "LIFU_LR_BLUE" in capsys.readouterr().out


def test_the_file_in_use_comes_before_the_example(monkeypatch, tmp_path):
    (tmp_path / "script_params.yaml").write_text(yaml.safe_dump({"LIFU_LR_BLUE": "3850.0,5900.0", "SQ_wlranges": "None"}))
    monkeypatch.setenv("PYAPS_CONFIGDIR", str(tmp_path))
    assert aps_utils.script_params_ranges() == {"LIFU_LR_BLUE": "3850.0,5900.0"}


def primary(path, mode):
    fits.PrimaryHDU(header=fits.Header([("OBSMODE", mode)])).writeto(path)
    return str(path)


def test_a_run_without_ranges_takes_the_configured_ones_for_ifu_only(monkeypatch, tmp_path):
    monkeypatch.setattr(aps_utils, "configured_wlranges", lambda files, config=None: [[4.0, 5.0]] * len(files))
    cube, mos = primary(tmp_path / "a.fit", "LIFU"), primary(tmp_path / "b.fit", "MOS")
    assert aps_utils.ifu_wlranges([cube]) == [[4.0, 5.0]]
    assert aps_utils.ifu_wlranges([cube], [[1.0, 9.0]]) == [[1.0, 9.0]]          # what is given stays
    assert aps_utils.ifu_wlranges([mos]) is None                                  # MOS as before
    assert aps_utils.ifu_wlranges([str(tmp_path / "none.fit")]) is None            # the reader names the missing file


def test_the_command_line_uses_it():
    assert "ifu_wlranges(args.infiles, wlranges)" in inspect.getsource(aps_common_args.resolve_common_args)


def test_the_single_exposures_of_an_arm_get_its_range(monkeypatch):
    monkeypatch.setattr(aps_ifu_collapse, "_arm_name", lambda path: str(path)[0])
    flags = aps_ifu_collapse.flags_for(["r1", "r2", "b1"], ["b", "r"], dict(wlranges=[[1, 2], [3, 4]], arms_ratio=[1, 0.8]))
    assert flags["wlranges"] == [[3, 4], [3, 4], [1, 2]] and flags["arms_ratio"] == [0.8, 0.8, 1.0]
    with pytest.raises(ValueError, match="wlranges"):
        aps_ifu_collapse.flags_for(["g1"], ["b", "r"], dict(wlranges=[[1, 2], [3, 4]]))


def test_the_white_image_and_the_fibres_are_read_in_the_ranges(monkeypatch):
    seen = {}

    def reader(files, **kw):
        seen.update(kw)
        raise RuntimeError("read")

    monkeypatch.setattr(aps_utils, "APSOB", reader)
    with pytest.raises(RuntimeError, match="read"):
        aps_ifu_collapse.load_arms(["x"], wlranges=[[1.0, 2.0]])
    assert seen["wlranges"] == [[1.0, 2.0]]
    assert "load_arms" in inspect.getsource(aps_ifu_sources.load_field)


def cube_header(path, start, step, n):
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((n, 2, 2), "f4"), fits.Header(
        [("CRVAL3", start), ("CD3_3", step)]))]).writeto(path)
    return str(path)


def test_the_margin_of_the_line_search_is_not_taken_twice(tmp_path):
    """the margin at the ends of an arm counts from the arm, so a configured range inside it is searched whole"""
    ends = aps_ifu_collapse.arm_ends([cube_header(tmp_path / "c.fit", 3600.0, 0.5, 4701)])
    assert ends == [(3600.0, 5950.0)]
    wave = np.arange(3800.0, 5950.1, 0.5)
    good = np.ones((3, len(wave)), bool)
    assert wave[aps_ifu_lines._channels(wave, good, ends=ends[0])].min() == 3800.0
    assert wave[aps_ifu_lines._channels(wave, good)].min() > 3849.0
    red = np.arange(5900.0, 9280.0, 0.5)
    both = aps_ifu_seg3d_residual.searched_waves([wave, red], "LOWRES", [ends[0], (5825.0, 9505.5)])
    assert wave[both[0]].min() == 3800.0 and wave[both[0]].max() < 5825.0 and red[both[1]].min() > 5950.0
