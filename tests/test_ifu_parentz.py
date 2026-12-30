"""The redshift of a part against that of its object (aps_ifu_parentz): made-up chi2 curves."""
import numpy as np
import pytest
from astropy.table import Table

from PyAPS import aps_ifu_parentz as pz


def scan(dips, level=5000.0):
    """chi2 of a galaxy template over 0 to 1.7 with dips {z: depth}, and of a star and a quasar without any"""
    z = np.expm1(np.arange(0.0, np.log(2.7), 3e-4))
    chi2 = np.full(len(z), level)
    for at, depth in dips.items():
        chi2 = np.minimum(chi2, level - depth * np.exp(-0.5 * (pz.velocity(z, at) / 200.0) ** 2))
    flat = np.linspace(0.0, 6.0, 400)
    return {"GALAXY:::NONE:::1": dict(redshifts=z, zchi2=chi2), "QSO:::Z:::1": dict(redshifts=flat, zchi2=np.full(400, level)),
            "STAR:::A:::1": dict(redshifts=np.linspace(-0.002, 0.002, 9), zchi2=np.full(9, level))}


def table(z):
    n = len(z)
    t = Table(dict(id=np.arange(n) + 1, RA_icrs=10.0 + np.arange(n) * 1e-3, DEC_icrs=np.zeros(n), A_world=np.full(n, 1e-3),
                   B_world=np.full(n, 1e-3), angle=np.zeros(n), type=["T"] * n))
    t["Z"], t["ZERR"] = np.array(z, float), np.full((n, 3), 1e-4)
    t["ZWARN"], t["CLASS"] = np.zeros((n, 3)), np.full((n, 3), "GALAXY", "U18")
    return t


def outcome(z, dips, host=0.02):
    from PyAPS.aps_ifu_patchmap import aperture_of
    t = table([[host, np.nan, np.nan], z])
    found = pz.check(t, [(aperture_of(t[1]), aperture_of(t[0]))], {1: (scan(dips), 5000)})
    return t, found[0][1]


def test_a_chance_fit_hardly_better_than_that_of_the_parent_gives_way():
    t, found = outcome([0.479, 0.9, 0.3], {0.479: 40.0, 0.0203: 36.0})
    assert found["status"] == "parent" and t["Z"][1][0] == pytest.approx(0.0203, abs=2e-4)
    assert list(t["Z"][1][1:]) == [0.479, 0.9] and int(t["ZWARN"][1][0]) & pz.WEAK == pz.WEAK
    assert 0 < t["ZERR"][1][0] < 1e-3


def test_a_listed_fit_at_the_redshift_of_the_parent_is_used_as_it_is():
    t, found = outcome([0.479, 0.0201, 0.3], {0.479: 40.0, 0.0201: 36.0})
    assert found["status"] == "parent" and list(t["Z"][1]) == [0.0201, 0.479, 0.3]


def test_a_source_behind_the_galaxy_keeps_its_redshift_and_is_reported():
    t, found = outcome([0.479, 0.9, 0.3], {0.479: 400.0, 0.02: 30.0})
    assert found["status"] == "differs" and list(t["Z"][1]) == [0.479, 0.9, 0.3] and found["worse"] > found["margin"]


def test_the_same_redshift_and_nothing_to_compare_change_nothing():
    assert outcome([0.0205, np.nan, np.nan], {0.0205: 100.0})[1]["status"] == "same"
    assert outcome([0.0205, np.nan, np.nan], {0.0205: 100.0}, host=np.nan)[1]["status"] == "none"
    assert outcome([np.nan] * 3, {})[1]["status"] == "none"
