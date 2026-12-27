"""APS-built white image (aps_ifu_collapse) on synthetic spectra."""
import json
import pathlib

import numpy as np
import pytest

from PyAPS import aps_ifu_collapse as C


def _arm(nspax, lo, hi, sigma, level, rng=None, step=1.0):
    wave = np.arange(lo, hi, step)
    flux = np.full((nspax, len(wave)), float(level))
    if rng is not None:
        flux = flux + rng.normal(0.0, sigma, flux.shape)
    ivar = np.full(flux.shape, 1.0 / sigma ** 2)
    return wave, flux, ivar


@pytest.mark.parametrize("weighting", C.WEIGHTINGS)
def test_flat_spectrum_is_returned_whatever_the_weighting(weighting):
    white = C.collapse_spectra([_arm(5, 3700, 3900, 2.0, 7.0), _arm(5, 6000, 6300, 5.0, 7.0)], weighting)
    assert np.allclose(white.image, 7.0)
    assert np.allclose(white.coverage, 1.0)


def test_error_matches_the_scatter():
    rng = np.random.default_rng(1)
    arms = [_arm(4000, 3700, 3900, 2.0, 1.0, rng), _arm(4000, 6000, 6300, 6.0, 1.0, rng)]
    white = C.collapse_spectra(arms)
    assert np.std(white.image) == pytest.approx(np.median(white.error), rel=0.05)


def test_noisy_channels_are_down_weighted():
    wave, flux, ivar = _arm(6, 3700, 3900, 1.0, 1.0)
    flux[:, :20] = 100.0          # a noisy arm end with a wrong level
    ivar[:, :20] = 1.0 / 100.0 ** 2
    assert C.collapse_spectra([(wave, flux, ivar)]).image[0] == pytest.approx(1.0, abs=0.01)
    assert C.collapse_spectra([(wave, flux, ivar)], "uniform").image[0] > 9.0


def test_masked_and_uncovered_spaxels():
    wave, flux, ivar = _arm(4, 3700, 3900, 1.0, 3.0)
    ivar[1, :50] = 0.0            # a quarter masked: still measured
    flux[1, :50] = 999.0          # masked values must not enter
    ivar[2, :150] = 0.0           # three quarters masked: blank
    ivar[3, :] = 0.0              # no data
    white = C.collapse_spectra([(wave, flux, ivar)])
    assert white.image[1] == pytest.approx(3.0)
    assert white.coverage[1] == pytest.approx(0.75)
    assert np.isnan(white.image[2]) and np.isnan(white.image[3])
    assert white.coverage[3] == 0.0


def test_channels_without_data_do_not_count_against_coverage():
    wave, flux, ivar = _arm(3, 3700, 3900, 1.0, 3.0)
    ivar[:, 50:150] = 0.0         # a gap common to the whole field
    assert np.allclose(C.collapse_spectra([(wave, flux, ivar)]).coverage, 1.0)


def test_grid_follows_aps_id():
    image = C.to_grid(np.array([10.0, 20.0]), np.array([1, 6]), (2, 3))
    assert image[0, 0] == 10.0 and image[1, 2] == 20.0
    assert np.isnan(image[0, 1])


def test_unknown_weighting_is_rejected():
    with pytest.raises(ValueError):
        C.collapse_spectra([_arm(2, 3700, 3800, 1.0, 1.0)], "median")


def test_footprint_fill_tells_full_cubes_from_lattices():
    full = np.full((60, 60), np.nan)
    full[10:50, 10:50] = 1.0
    full[25, 25] = np.nan           # one hole
    assert C.footprint_fill(full) > 0.99
    lattice = full.copy()
    lattice[::3] = np.nan
    lattice[1::3] = np.where(np.isfinite(lattice[1::3]), lattice[1::3], np.nan)
    assert C.footprint_fill(lattice) < 0.75
    assert C.footprint_fill(np.zeros((5, 5))) == 0.0


@pytest.mark.parametrize("value,expected", [("2.5", 2.5), ("3", 3.0), ("calibrate", None), ("Calibrate", None)])
def test_aps_thresh_argument(value, expected):
    from PyAPS.aps_ifu_prepare import _aps_thresh_arg
    assert _aps_thresh_arg(value) == expected


@pytest.mark.parametrize("value", ["0", "-1", "auto"])
def test_aps_thresh_argument_rejects(value):
    from PyAPS.aps_ifu_prepare import _aps_thresh_arg
    with pytest.raises(ValueError):
        _aps_thresh_arg(value)


def test_shipped_lifu_configs_use_the_aps_image():
    root = pathlib.Path(__file__).resolve().parents[1] / "configs" / "ExGal_configs"
    for name in ("LR11", "LR21", "LR41", "HR11", "HR21", "HR41"):
        cfg = json.loads((root / f"LIFU{name}.json").read_text())
        flat = json.dumps(cfg)
        assert '"seg2d_white_src": "APS"' in flat and '"seg2d_aps_thresh": "2.5"' in flat
