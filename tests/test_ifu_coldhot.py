"""Cold and hot detection (seg2d_region = coldhot) on a synthetic white image."""
import numpy as np

from PyAPS import aps_ifu_coldhot as coldhot
from PyAPS import aps_ifu_segment as seg

SHAPE = (160, 160)


def blob(x, y, sigma, peak):
    yy, xx = np.indices(SHAPE)
    return peak * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma ** 2))


def run(image):
    outline = np.ones(SHAPE, bool)
    nulls = [np.random.default_rng(k).normal(0.0, 1.0, SHAPE) for k in (5, 6)]
    noise = seg.NoiseMap(outline, 15, nulls)
    white = image + np.random.default_rng(4).normal(0.0, 1.0, SHAPE)
    parts = [image + np.random.default_rng(k).normal(0.0, 1.4, SHAPE) for k in (7, 8)]     # the two arms
    return coldhot.segment_field(white, noise, 5.0, 0.5, parts)


def test_a_knot_on_a_galaxy_is_a_child_and_the_galaxy_stays_one():
    _objects, segmap, areas, info = run(blob(80, 80, 18.0, 30.0) + blob(104, 80, 2.2, 60.0))
    assert info["n_large"] == 1
    children = [a for a in areas if a["rule"] == "child"]
    knot = [a for a in children if a["region"][80, 104]]
    assert len(knot) == 1 and len(children) <= 2            # the hot pass allows 0.5 false sources a field
    assert areas[knot[0]["parent"]]["region"][80, 104]              # the galaxy keeps the pixels
    assert segmap[80, 104] == 1


def test_two_stars_apart_are_two_parents():
    _objects, _segmap, areas, info = run(blob(50, 60, 2.2, 60.0) + blob(100, 90, 2.2, 60.0))
    assert info["n_large"] == 0 and info["n_children"] == 0
    assert sum(a["region"][60, 50] for a in areas) == 1 and sum(a["region"][90, 100] for a in areas) == 1
