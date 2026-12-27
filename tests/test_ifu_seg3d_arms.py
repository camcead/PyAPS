"""The 3D line search runs arm by arm, on each arm's own wavelength grid, and does not fail silently."""
import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from PyAPS import aps_ifu_prepare, aps_ifu_seg3d as seg3d

NY, NX = 48, 48
BLUE_HR, RED_HR = (3985.0, 4680.0), (5930.0, 6825.0)
BLUE_LR, RED_LR = (5500.0, 5960.0), (5790.0, 6300.0)


def header():
    h = fits.Header()
    for key, value in (("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", 150.0), ("CRVAL2", 30.0),
                       ("CRPIX1", 24.0), ("CRPIX2", 24.0), ("CD1_1", -0.5 / 3600), ("CD2_2", 0.5 / 3600)):
        h[key] = value
    return h


def fake_loader(lines, loads):
    """noise cubes with Gaussian lines: lines = [(wavelength, y, x, peak)]"""
    def load(infiles, lmin, lmax, **kwargs):
        loads.append((infiles[0], lmin, lmax))
        wave = np.arange(lmin, lmax, 1.0)
        rng = np.random.default_rng(int(lmin))
        data = rng.normal(0, 1, (len(wave), NY, NX))
        yy, xx = np.mgrid[:NY, :NX]
        for centre, y, x, peak in lines:
            if lmin < centre < lmax:
                spatial = np.exp(-0.5 * ((yy - y) ** 2 + (xx - x) ** 2) / 2.0 ** 2)
                data += peak * np.exp(-0.5 * ((wave - centre) / 2.0) ** 2)[:, None, None] * spatial
        return seg3d.Cube(data, np.ones_like(data), header(), wave, np.ones((NY, NX)), np.ones((NY, NX)))
    return load


def search(tmp_path, monkeypatch, ranges, lines, **kwargs):
    files = [f"arm{i}.fit" for i in range(len(ranges))]
    loads = []
    monkeypatch.setattr(seg3d, "load_wavelength_range", fake_loader(lines, loads))
    monkeypatch.setattr(seg3d, "_native_wave_range", dict(zip(files, ranges)).get)
    out = seg3d.run_seg3d(files, "x", str(tmp_path), spatial_bin=1, pixscale_arcsec=1.0, spatial_fwhm_arcsec=4.0,
                          continuum_method="median", no_bright_mask=True, **kwargs)
    return out, files, loads


def near(table, wave, x, y):
    return table[(np.abs(table["wave_A"] - wave) <= 3) & (np.abs(table["ix"] - x) <= 2) & (np.abs(table["iy"] - y) <= 2)]


def test_every_high_resolution_arm_is_searched_on_its_own_grid(tmp_path, monkeypatch):
    lines = [(4363.0, 12, 14, 4.0), (6563.0, 30, 32, 4.0)]
    out, files, loads = search(tmp_path, monkeypatch, [RED_HR, BLUE_HR], lines)
    assert loads == [(files[1], *BLUE_HR), (files[0], *RED_HR)]          # one arm per load, blue first, no gap
    assert out["ranges"] == [BLUE_HR, RED_HR]
    assert len(near(out["table"], 4363.0, 14, 12)) == 1 and len(near(out["table"], 6563.0, 32, 30)) == 1


def test_a_line_in_the_overlap_of_two_arms_is_one_candidate(tmp_path, monkeypatch):
    out, _, loads = search(tmp_path, monkeypatch, [BLUE_LR, RED_LR], [(5875.0, 20, 22, 5.0)])
    assert len(loads) == 2
    assert len(near(out["table"], 5875.0, 22, 20)) == 1
    assert all(n_pos >= n_neg >= 0 for _, n_pos, n_neg, _ in out["purity_scan"][:1])


def test_limits_clip_the_arms_and_leave_out_one_that_adds_nothing(tmp_path, monkeypatch):
    files = ["b", "r"]
    monkeypatch.setattr(seg3d, "_native_wave_range", dict(zip(files, [BLUE_LR, RED_LR])).get)
    assert seg3d.arm_ranges(files) == [("b", *BLUE_LR), ("r", *RED_LR)]
    assert seg3d.arm_ranges(files, 5600.0, 6000.0) == [("b", 5600.0, 5960.0), ("r", 5790.0, 6000.0)]
    assert seg3d.arm_ranges(files, 5600.0, 5965.0) == [("b", 5600.0, 5960.0)]          # red adds 5 A only
    with pytest.raises(ValueError, match="overlap"):
        seg3d.arm_ranges(files, 7000.0, 8000.0)


def test_merging_arms_keeps_the_stronger_measurement_and_other_lines():
    make = lambda wave, snr, arm, ix=5: seg3d.Candidate(0, 5, ix, wave, snr, 9, arm=arm)
    kept = seg3d.merge_arm_candidates([make(5875, 7, 0), make(5877, 9, 1), make(5900, 6, 1), make(5875, 8, 1, ix=20),
                                       make(5878, 6.5, 1)])
    assert sorted((c.wave, c.snr) for c in kept) == [(5875, 8), (5877, 9), (5878, 6.5), (5900, 6)]


@pytest.mark.parametrize("value, expected", [("None", None), ("none", None), ("3700.0", 3700.0)])
def test_the_range_options_accept_none(value, expected):
    assert aps_ifu_prepare._float_or_none(value) == expected


def test_a_failure_of_the_search_fails_the_step_and_is_recorded(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("no usable channel")

    monkeypatch.setattr(seg3d, "run_seg3d", broken)
    params = tmp_path / "params.json"
    params.write_text(json.dumps({}))
    patch = tmp_path / "x_targets.fits"
    row = (1, 150.0, 30.0, 0.01, 0.01, 0.0, 1.0, "T", [0.01] * 3, [1e-4] * 3, [0] * 3, ["GALAXY"] * 3)
    columns = "id RA_icrs DEC_icrs A_world B_world angle flag type Z ZERR ZWARN CLASS".split()
    table = Table(rows=[row], names=columns)
    table.replace_column("type", np.array(["T"], dtype="S1"))
    table.write(patch)
    with pytest.raises(RuntimeError, match="no usable channel"):
        aps_ifu_prepare.ifu_worker_prepare([str(tmp_path / "a.fit")], "x", str(tmp_path) + "/", str(patch),
                                           IFU_params=str(params), seg3d=True, seg2d=False, class_patch=False)
    assert "no usable channel" in fits.getheader(tmp_path / "x_seg3d_candidates.fits", 1)["SEG3DERR"]


def test_fibre_gaps_are_not_the_field_edge():
    covered = np.zeros((80, 80), bool)
    yy, xx = np.mgrid[:80, :80]
    for cy in range(12, 70, 7):                                  # one pointing: discs with gaps between them
        for cx in range(12, 70, 7):
            covered |= (yy - cy) ** 2 + (xx - cx) ** 2 <= 2.6 ** 2
    assert covered[12:68, 12:68].mean() < 0.55
    outline = seg3d.field_footprint(covered)
    assert outline[20:60, 20:60].all() and not outline[:5].any() and not outline[:, -5:].any()
    binned = seg3d.field_footprint(covered, 4)
    assert binned.shape == (20, 20) and binned[5:15, 5:15].all() and not binned[0].any()
