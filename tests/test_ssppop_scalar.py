"""ssppop_fitting on NumPy 2.5: the interpolated model index of one point is one number.

Before: compute_indices() put the (1,) array of interpolate() into one element, which raised
"setting an array element with a sequence". IFUExGalLS / MOSExGalLS caught it ("MCMC fitting
failed") and wrote NaN for the age and metallicity of every spectrum. Synthetic model grid only.
"""
import numpy as np
import pytest
from scipy.spatial import Delaunay

ssppop = pytest.importorskip("PyAPS.ssppop_fitting")

# index = OFFSET + SLOPE . (age, metallicity, alpha): linear, so the interpolation is exact
OFFSET = np.array([2.0, 5.0, 3.0, 2.5, 2.0])
SLOPE = np.array([[-0.15, -0.3, 0.1],
                  [0.10, 2.0, -0.5],
                  [0.12, 1.5, 1.0],
                  [0.08, 1.2, -0.4],
                  [0.05, 1.0, -0.3]])
TRUE = np.array([6.0, -0.3, 0.15])


def _grid():
    axes = np.meshgrid([1.0, 5.0, 9.0, 13.0], [-1.0, -0.4, 0.2], [0.0, 0.2, 0.4], indexing="ij")
    params = np.column_stack([a.ravel() for a in axes])
    return OFFSET + params @ SLOPE.T, params, Delaunay(params, qhull_options="QJ")


@pytest.mark.filterwarnings("error:Conversion of an array:DeprecationWarning")   # NumPy < 2.5 only warns
def test_compute_indices_gives_the_model_at_the_point():
    models, params, tri = _grid()
    data = OFFSET + SLOPE @ TRUE
    out = ssppop.compute_indices(TRUE, data, models, params, tri)
    assert out.shape == data.shape
    assert out == pytest.approx(data, abs=1e-6)


def test_fit_fills_the_arrays_of_the_pipeline(tmp_path):
    models, params, tri = _grid()
    data = OFFSET + SLOPE @ TRUE
    nwalkers, nchain, labels = 10, 40, ["AGE", "METAL", "ALPHA"]
    vals = np.zeros(len(labels) * 3 + 2)
    chains = np.zeros((int(nwalkers * nchain / 2), len(labels)))
    vals[:], chains[:, :] = ssppop.ssppop_fitting(
        data, 0.1 + 0 * data, models, params, tri, labels, nwalkers, nchain, False, 0, 0, 1, str(tmp_path) + "/")
    assert np.all(np.isfinite(vals))
    assert np.all(np.isfinite(chains))
    assert np.all((chains >= params.min(axis=0)) & (chains <= params.max(axis=0)))
