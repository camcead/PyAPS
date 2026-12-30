"""The faster IFU preparation gives what the slower one gave: threads, shared reads, patches side by side. No files."""
import os

import numpy as np
import pytest
from scipy import ndimage

from PyAPS import aps_ifu_segment, aps_ifu_threads, aps_utils
from PyAPS import aps_ifu_prepare as P


def test_threads_keep_the_order_and_the_errors():
    try:
        for n in (1, 5):
            aps_ifu_threads.allow(n)
            assert aps_ifu_threads.run(lambda v: v * v, range(20), most=3) == [v * v for v in range(20)]
            assert np.concatenate([np.arange(103)[p] for p in aps_ifu_threads.parts(103)]).tolist() == list(range(103))
            with pytest.raises(ZeroDivisionError):
                aps_ifu_threads.run(lambda v: 1 / v, [1, 0, 2])
    finally:
        aps_ifu_threads.allow(1)


@pytest.mark.parametrize("offset", [0, 1, 2, 5, 10, 13])
def test_the_gaps_grow_as_with_a_dilation(offset):
    iv = np.asfortranarray(np.random.default_rng(3).random((40, 300)).astype("f4"))
    iv[np.random.default_rng(4).random(iv.shape) < 0.01] = 0
    wide = ndimage.binary_dilation(iv == 0, np.ones((1, 2 * offset + 1))) if offset else iv == 0
    want = np.where(wide, 0, iv)
    got, rows = aps_utils.vectorized_gap_masking(iv.copy(order="K"), offset)
    assert (got == want).all() and (rows == wide.any(1)).all()


def plain_weights(points, tolerance):
    """Khachiyan's algorithm with numpy, as it was before it was compiled"""
    lifted = np.column_stack([points, np.ones(len(points))]).T
    weight = np.full(len(points), 1.0 / len(points))
    for _ in range(100000):
        value = np.sum(lifted * np.linalg.solve((lifted * weight) @ lifted.T, lifted), axis=0)
        k = int(np.argmax(value))
        if value[k] <= 3.0 * (1.0 + tolerance):
            break
        step = (value[k] - 3.0) / (3.0 * (value[k] - 1.0))
        weight *= 1.0 - step
        weight[k] += step
    return weight


def test_the_compiled_ellipse_is_the_same():
    yy, xx = np.indices((90, 90))
    region = ((xx - 40) / 25.0) ** 2 + ((yy - 50 + 0.3 * xx) / 9.0) ** 2 < 1
    region[60:64, 20:50] = True
    points = np.argwhere(region)[::7][:60, ::-1] + 0.5
    one, two = (f(points - points.mean(0), 1e-4) for f in (aps_ifu_segment._ellipse_weights, plain_weights))
    assert np.allclose(one, two, atol=1e-9)
    x, y, a, b, angle = aps_ifu_segment.enclosing_ellipse(region, 0.5)
    assert aps_ifu_segment.inside_ellipse(region.shape, x, y, a, b, angle, 0.5)[region].all()


def test_what_the_patches_share_is_made_once_and_only_inside_the_context():
    made = []

    def make():
        made.append(1)
        return len(made)
    assert [aps_utils.shared("k", make) for _ in range(2)] == [1, 2]
    with aps_utils.shared_reads():
        assert [aps_utils.shared("k", make) for _ in range(3)] == [3, 3, 3] and aps_utils.shared("other", make) == 4
    assert aps_utils._SHARED is None


@pytest.mark.parametrize("ncpus", [1, 3])
def test_patches_side_by_side_answer_in_their_order(ncpus):
    here = os.getpid()

    def work(task, _inner=1):
        if task["id"] == 5 and os.getpid() != here:
            os._exit(9)                                         # a process that dies: its patch is done again here
        bad = task["id"] in (1, 4)
        return dict(id=task["id"], outputs=task["id"] ** 2, status="failed" if bad else None, error=None)
    answers = P._side_by_side([dict(id=i) for i in range(1, 9)], work, ncpus)
    assert [a["id"] for a in answers] == list(range(1, 9)) and [a["outputs"] for a in answers] == [i * i for i in range(1, 9)]
    assert [a["status"] for a in answers] == ["failed", None, None, "failed", None, None, None, None]
    assert P._side_by_side([], work, ncpus) == []
