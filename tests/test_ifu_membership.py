"""Membership by velocity of compact detections on a large object (synthetic spectra)."""
from __future__ import annotations

import numpy as np
import pytest

from PyAPS import aps_ifu_membership as M

SHAPE = (60, 60)
CKMS = M.CKMS


def _spectrum(wave, velocity, strength=1.0):
    """A few emission lines at a velocity."""
    out = np.zeros(wave.size)
    for line in (4861.3, 5006.8, 6562.8, 6583.4, 6716.4):
        centre = line * (1.0 + velocity / CKMS)
        out += strength * np.exp(-0.5 * ((wave - centre) / 2.0) ** 2)
    return out


def _cube(clumps, seed=0, noise=0.05):
    """A disc at 5000 km/s plus clumps {(y, x): velocity offset or None for continuum only}."""
    rng = np.random.default_rng(seed)
    arms = []
    ids = np.arange(SHAPE[0] * SHAPE[1]) + 1
    yy, xx = np.indices(SHAPE)
    for lo, hi in ((4400.0, 5500.0), (6200.0, 6900.0)):
        wave = np.arange(lo, hi, 1.0)
        flux = 1.0 + np.tile(_spectrum(wave, 5000.0), (ids.size, 1)) + noise * rng.standard_normal((ids.size, wave.size))
        for (cy, cx), offset in clumps.items():
            inside = (np.hypot(yy - cy, xx - cx) <= 3).ravel()
            flux[inside] += 2.0 if offset is None else _spectrum(wave, 5000.0 + offset, 3.0)
        arms.append((wave, flux.astype(np.float32), np.full(flux.shape, 1.0 / noise ** 2, np.float32)))
    return M.Cube(arms, ids, SHAPE)


def _rows(clumps, parent=1):
    segmap = np.zeros(SHAPE, np.int32)
    yy, xx = np.indices(SHAPE)
    segmap[np.hypot(yy - 30, xx - 30) <= 25] = 1
    layers = [dict(id=1, kind="large", parent_id=0)]
    for n, (cy, cx) in enumerate(clumps, 2):
        segmap[np.hypot(yy - cy, xx - cx) <= 3] = n
        layers.append(dict(id=n, kind="compact", parent_id=parent))
    return segmap, layers


@pytest.mark.parametrize("parent", [1, 0])
def test_velocity_classes(parent):
    clumps = {(20, 20): 0.0, (20, 40): 1200.0, (40, 20): None, (42, 42): -60.0}
    segmap, layers = _rows(clumps, parent)
    before, rows = segmap.copy(), [(r["id"], r["kind"], r["parent_id"]) for r in layers]
    out = M.classify(_cube(clumps), segmap, layers, {1: (30.0, 30.0)}, np.ones(SHAPE, bool), 0.5)
    assert np.array_equal(segmap, before) and [(r["id"], r["kind"], r["parent_id"]) for r in out] == rows   # labels only
    by_id = {row["id"]: row for row in out}
    assert by_id[2]["velocity_class"] == "same" and abs(by_id[2]["dv_kms"]) < 60
    assert by_id[3]["velocity_class"] == "different" and by_id[3]["dv_kms"] == pytest.approx(1200.0, abs=80)
    assert by_id[4]["velocity_class"] == "unknown"
    assert by_id[5]["velocity_class"] == "same" and by_id[5]["dv_kms"] == pytest.approx(-60.0, abs=60)
    assert by_id[1]["velocity_class"] == ""


def test_in_between_velocities_are_unknown_and_nothing_to_compare_with_is_left_blank():
    assert M.velocity_class(300.0, 0.9) == "unknown"
    assert M.velocity_class(10.0, 0.1) == "unknown"
    segmap, layers = _rows([(20, 20)])
    out = M.classify(_cube({(20, 20): 0.0}), segmap, layers[1:], {}, np.ones(SHAPE, bool), 0.5)
    assert out[0]["velocity_class"] == ""
