"""Touching detections (seg2d_touching = dip) and the beam filter, on synthetic images."""
import numpy as np
import sep

from PyAPS import aps_ifu_touch as touch

SHAPE = (100, 100)


def blob(x, y, sigma, peak):
    yy, xx = np.indices(SHAPE)
    return peak * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma ** 2))


def halves(image, column):
    """a segmentation that cuts everything above 1 along `column`"""
    segmap = np.where(image > 1.0, 1, 0).astype(np.int32)
    segmap[:, column:][segmap[:, column:] > 0] = 2
    objects = np.zeros(2, dtype=[(n, float) for n in ("x", "y", "a", "b", "theta", "flux", "peak", "npix")])
    for k in (1, 2):
        for name, value in touch.measure(image, segmap == k).items():
            objects[name][k - 1] = value
    return segmap, objects


def test_one_object_cut_in_two_is_joined():
    image = blob(45, 50, 10.0, 50.0) + blob(62, 50, 10.0, 40.0)        # no real dip between them
    segmap, objects = halves(image, 54)
    out, joined, own = touch.resolve(image, segmap, objects, image, 1.0)
    assert len(out) == 1 and joined.max() == 1 and own == {}
    assert 45 < out["x"][0] < 62 and out["npix"][0] == (segmap > 0).sum()


def test_a_companion_keeps_its_own_light_and_not_the_halo():
    image = blob(35, 50, 8.0, 100.0) + blob(70, 50, 4.0, 30.0) + blob(35, 50, 25.0, 6.0)
    segmap, objects = halves(image, 57)
    out, _new, own = touch.resolve(image, segmap, objects, image, 1.0)
    assert len(out) == 2 and list(own) == [1]
    assert own[1][50, 70] and own[1].sum() < (segmap == 2).sum()


def test_the_beam_kernel_is_one_beam_wide_and_sums_to_one():
    kernel = touch.beam_kernel(6.0)
    assert kernel.shape[0] >= 9 and np.isclose(kernel.sum(), 1.0)
    image = np.ascontiguousarray(blob(50, 50, 3.0, 20.0), dtype=np.float32)
    assert len(sep.extract(image, 2.5, err=1.0, filter_kernel=kernel, filter_type="conv")) == 1
