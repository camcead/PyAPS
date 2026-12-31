"""An archetype that ends a little inside the spectrum is continued with its last value (aps_rr._reaching_trapz_rebin)."""
import numpy as np
import pytest

pytest.importorskip("redrock")
from redrock import archetypes, rebin                                   # noqa: E402

from PyAPS import aps_rr                                                # noqa: E402,F401

WAVE = np.arange(450.2, 10000.0, 1.0)
FLUX = np.vstack([np.full(WAVE.size, 2.0), WAVE / 1000.0])


def test_the_highest_qso_redshifts_have_an_archetype():
    grid = np.arange(3581.0, 5864.0, 0.5)
    x = WAVE * (1 + 6.989)                                              # starts at 3597 A
    with pytest.raises(ValueError):
        rebin.trapz_rebin(x, FLUX, grid)
    out = archetypes.trapz_rebin(x, FLUX, grid)
    assert out.shape == (grid.size, 2) and np.allclose(out[:, 0], 2.0)
    inside = grid > x[0] + 1
    assert np.allclose(out[inside, 1], grid[inside] / 7989.0) and np.allclose(out[grid < x[0] - 1, 1], FLUX[1, 0])
    assert np.allclose(archetypes.trapz_rebin(x, FLUX[1], grid), out[:, 1])


def test_nothing_changes_where_the_archetype_covers_the_spectrum():
    grid = np.arange(3581.0, 5864.0, 0.5)
    x = WAVE * 3.0
    assert np.array_equal(archetypes.trapz_rebin(x, FLUX, grid), rebin.trapz_rebin(x, FLUX, grid))


def test_a_spectrum_far_outside_is_still_an_error():
    with pytest.raises(ValueError):
        archetypes.trapz_rebin(WAVE * 9.0, FLUX, np.arange(3581.0, 5864.0, 0.5))
