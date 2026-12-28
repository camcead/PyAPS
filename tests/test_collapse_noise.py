"""The errors of a collapsed patch spectrum allow for the fibres that neighbouring spaxels share."""
import numpy as np
import pytest

from PyAPS import aps_cube_corrections as cc


def fake_factors(monkeypatch, values):
    calls = []

    def factors(path, bins):
        calls.append((path, [list(b) for b in bins]))
        return np.array([values[path]]), "geometry"

    monkeypatch.setattr(cc, "bin_error_factors", factors)
    return calls


def test_one_factor_per_arm_for_the_spaxels_of_the_set(monkeypatch):
    monkeypatch.delenv("APS_BIN_COVARIANCE", raising=False)
    calls = fake_factors(monkeypatch, {"blue": 2.5, "red": 3.0})
    assert cc.collapse_error_factors(["blue", "red"], [1, 2, 40], 2) == ([2.5, 3.0], "geometry")
    assert calls == [("blue", [[0, 1, 39]]), ("red", [[0, 1, 39]])]          # APS_ID - 1
    assert cc.collapse_error_factors(["blue", "red"], [1], 1)[0] == [2.75]   # joined arms: the mean


def test_the_switch_turns_it_off(monkeypatch):
    monkeypatch.setenv("APS_BIN_COVARIANCE", "0")
    assert cc.collapse_error_factors(["unused"], [1, 2], 2) == ([1.0, 1.0], "off")


def test_only_cubes_get_the_factor():
    """the collapse of fibre spectra (MOS modes) is left as it is"""
    from pathlib import Path
    source = (Path(cc.__file__).parent / "aps_utils.py").read_text()
    block = source[source.index("collapse_eta = [1.0] * len(self._setups)"):]
    assert block.index("if self._mode in aps_cube_corrections.CUBE_MODES:") < block.index("collapse_error_factors(")
    assert set(cc.CUBE_MODES) == {"IFU", "LIFU", "MIFU"}
    assert "ivar_arr = ivar_arr / collapse_eta[nstp] ** 2" in source
