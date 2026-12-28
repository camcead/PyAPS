"""seg3d: group purity scan settings, purity threshold grid and merged-list duplicates (synthetic data only)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from PyAPS import aps_ifu_seg3d as sg

ROOT = Path(__file__).resolve().parent.parent


def _cube(nwave=60, ny=24, nx=24, seed=3):
    rng = np.random.default_rng(seed)
    hdr = fits.Header()
    for key, value in (("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", 150.0), ("CRVAL2", 30.0),
                       ("CRPIX1", nx / 2), ("CRPIX2", ny / 2), ("CDELT1", -0.5 / 3600), ("CDELT2", 0.5 / 3600),
                       ("CUNIT1", "deg"), ("CUNIT2", "deg")):
        hdr[key] = value
    data = rng.normal(0.0, 1.0, (nwave, ny, nx)).astype(np.float32)
    ivar = np.ones_like(data)
    wave = 5000.0 + np.arange(nwave, dtype=float)
    return sg.Cube(data=data, ivar=ivar, header=hdr, wave=wave, collapse=data.mean(axis=0),
                   collapse_ivar=ivar.sum(axis=0))


def _run(monkeypatch, **kw):
    monkeypatch.setattr(sg, "load_wavelength_range", lambda *a, **k: _cube())
    monkeypatch.setattr(sg, "arm_ranges", lambda *a: [("x", 5000.0, 5060.0)])
    seen = {}
    real = sg.post_veto_group_purity_scan

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(sg, "post_veto_group_purity_scan", spy)
    out = sg.run_seg3d(["x"], "x", ".", spatial_bin=2, continuum_method="running", ivar_calibration="global", **kw)
    return out, seen


def test_group_purity_scan_uses_the_configured_minimum_number_of_lines(monkeypatch):
    assert _run(monkeypatch, group_min_lines=3)[1]["min_lines"] == 3
    assert _run(monkeypatch)[1]["min_lines"] == 2
    assert _run(monkeypatch, group_min_lines=None)[1]["min_lines"] == 2    # group path off: scan still reported
    text = (ROOT / "py/PyAPS/aps_ifu_prepare.py").read_text()
    assert "group_min_lines=seg3d_merge_group_min_lines,\n            )\n            candidates_fname" in text


def test_purity_scan_reaches_above_the_shipped_merge_floors(monkeypatch):
    out, _ = _run(monkeypatch)
    for scan in (out["purity_scan"], out["group_purity_scan"]):
        thresholds = [row[0] for row in scan]
        assert max(thresholds) >= 3 * 15.0 and 15.0 in thresholds


def test_measured_purity_below_target_at_the_floor_raises_the_threshold():
    # passes at 8, measured and failing at the floor of 15, passes again at 18
    scan = [(8.0, 100, 2, 0.98), (15.0, 40, 8, 0.80), (18.0, 30, 0, 1.0), (30.0, 3, 0, 1.0)]
    assert sg.resolve_merge_min_snr(scan, min_snr_floor=15.0, purity_target=0.95)[0] == 18.0
    assert sg.resolve_group_min_snr(scan, min_snr_floor=15.0, purity_target=0.95)[0] == 18.0
    # nothing above the floor passes: no merge
    assert sg.resolve_merge_min_snr(scan[:2], min_snr_floor=15.0, purity_target=0.95)[0] is None
    assert sg.resolve_group_min_snr(scan[:2], min_snr_floor=15.0, purity_target=0.95)[0] is None
    # too few candidates at and above the floor to measure: the floor stays, as before
    assert sg.resolve_merge_min_snr([(8.0, 100, 2, 0.98), (15.0, 4, 2, 0.5)], 15.0, 0.95)[0] == 15.0
    # the floor passes: unchanged
    assert sg.resolve_merge_min_snr([(8.0, 100, 2, 0.98), (15.0, 40, 0, 1.0)], 15.0, 0.95)[0] == 15.0


def _patch_table():
    from astropy.table import Table
    nan3 = [[np.nan] * 3]
    return Table([[1], [150.1], [30.1], [1e-3], [1e-3], [0.0], [0.0], ["T"], nan3, nan3, nan3, [["", "", ""]]],
                 names=("id", "RA_icrs", "DEC_icrs", "A_world", "B_world", "angle", "flag", "type", "Z", "ZERR",
                        "ZWARN", "CLASS"),
                 dtype=[int, float, float, float, float, float, float, "U1", float, float, float, "U18"])


def _candidates(offsets_arcsec, snrs):
    from astropy.table import Table
    n = len(snrs)
    return Table(dict(id=np.arange(1, n + 1), RA_icrs=np.full(n, 150.0),
                      DEC_icrs=30.0 + np.asarray(offsets_arcsec) / 3600.0, wave_A=np.arange(n) * 100.0 + 5000.0,
                      snr=np.asarray(snrs, float), no_continuum_counterpart=np.ones(n, bool),
                      group_id=np.arange(n), n_group_lines=np.ones(n, int)))


def test_one_object_is_merged_once():
    # four detections of one object (0, 1, 2 and 2.9 arcsec) and a separate one at 20 arcsec
    cands = _candidates([1.0, 0.0, 2.0, 2.9, 20.0], [30.0, 40.0, 25.0, 20.0, 22.0])
    merged, n_new, n_dup, ids = sg.merge_into_patch_table(_patch_table(), cands, min_snr=15.0, class_ntop=3)
    assert n_new == 2 and n_dup == 3
    assert sorted(ids.tolist()) == [2, 5]          # the brightest of the clump, and the separate one
    assert len(merged) == 3


def test_neighbours_further_than_the_radius_are_all_kept():
    cands = _candidates([0.0, 3.5, 7.0], [20.0, 19.0, 18.0])
    assert sg.merge_into_patch_table(_patch_table(), cands, min_snr=15.0, class_ntop=3)[1] == 3


def _row(table, i, ra, dec, a_arcsec, b_arcsec, angle, kind):
    row = table[0]
    table.add_row(row)
    r = table[-1]
    r["id"], r["RA_icrs"], r["DEC_icrs"] = i, ra, dec
    r["A_world"], r["B_world"], r["angle"], r["type"] = a_arcsec / 3600.0, b_arcsec / 3600.0, angle, kind


def test_the_whole_field_row_does_not_reject_a_source_at_the_centre():
    patches = _patch_table()
    _row(patches, 2, 150.0, 30.0, 100.0, 90.0, 0.0, "C")
    merged, n_new, n_dup, _ = sg.merge_into_patch_table(patches, _candidates([0.0], [30.0]), min_snr=15.0,
                                                        class_ntop=3)
    assert n_new == 1 and n_dup == 0


def test_the_whole_field_row_is_recognised_in_a_table_read_from_fits(tmp_path):
    from astropy.table import Table
    patches = _patch_table()
    _row(patches, 2, 150.0, 30.0, 100.0, 90.0, 0.0, "C")
    patches[["id", "RA_icrs", "DEC_icrs", "A_world", "B_world", "angle", "flag", "type"]].write(tmp_path / "p.fits")
    read = Table.read(tmp_path / "p.fits")
    assert read["type"].dtype.kind == "S"                    # bytes: the case this test is about
    for name in ("Z", "ZERR", "ZWARN", "CLASS"):
        read[name] = patches[name]
    _, n_new, n_dup, _ = sg.merge_into_patch_table(read, _candidates([0.0], [30.0]), min_snr=15.0, class_ntop=3)
    assert n_new == 1 and n_dup == 0


def test_a_detection_inside_a_patch_ellipse_is_the_same_object():
    # a 30 x 6 arcsec ellipse, long axis along RA (angle 0): offsets in Dec of 2 (inside) and 8 arcsec (outside)
    patches = _patch_table()
    _row(patches, 2, 150.0, 30.0, 30.0, 6.0, 0.0, "T")
    cands = _candidates([2.0, 8.0], [30.0, 25.0])
    cands["RA_icrs"] = 150.0 + np.array([10.0, 0.0]) / 3600.0 / np.cos(np.radians(30.0))
    merged, n_new, n_dup, ids = sg.merge_into_patch_table(patches, cands, min_snr=15.0, class_ntop=3)
    assert ids.tolist() == [2] and n_dup == 1


def test_a_patch_over_most_of_the_field_is_noted_and_does_not_absorb_the_candidates():
    patches = _patch_table()
    _row(patches, 2, 150.0, 30.0, 80.0, 70.0, 0.0, "T")                      # a galaxy that fills the field
    cands = _candidates([0.0, 10.0], [30.0, 25.0])
    assert sg.merge_into_patch_table(patches, cands.copy(), min_snr=15.0, class_ntop=3)[1] == 0
    _, n_new, n_dup, _ = sg.merge_into_patch_table(patches, cands, min_snr=15.0, class_ntop=3,
                                                   field_area_arcsec2=80.0 * 90.0 * 0.75)
    assert n_new == 2 and n_dup == 0 and cands["on_field_parent"].tolist() == [True, True]


def test_the_continuum_sources_with_variance_noise_and_zero_level_find_a_galaxy_over_the_whole_image():
    rng = np.random.default_rng(4)
    y, x = np.indices((60, 60))
    galaxy = 40.0 * np.exp(-0.5 * ((x - 30) ** 2 + (y - 30) ** 2) / 25.0 ** 2)          # fills the image
    image = galaxy + rng.normal(0.0, 1.0, galaxy.shape)
    found = sg.sep_catalog(image, variance=np.ones_like(image), minarea=20)
    assert max(o["npix"] for o in found) > 0.5 * image.size
    assert max((o["npix"] for o in sg.sep_catalog(image, minarea=20)), default=0) < 0.5 * image.size


def test_the_bright_source_mask_only_flags_with_field_filling(monkeypatch):
    def bright(*a, **k):
        cube = _cube()
        cube.collapse = cube.collapse + 50.0 * np.exp(-0.5 * ((np.indices(cube.collapse.shape) - 12.0) ** 2).sum(0) / 16.0)
        return cube

    monkeypatch.setattr(sg, "load_wavelength_range", bright)
    monkeypatch.setattr(sg, "arm_ranges", lambda *a: [("x", 5000.0, 5060.0)])
    run = lambda **kw: sg.run_seg3d(["x"], "x", ".", spatial_bin=2, continuum_method="running",
                                    ivar_calibration="global", threshold=4.0, **kw)
    plain, filled = run(), run(field_filling=True)
    assert plain["n_bright_masked"] > 0 and filled["n_bright_masked"] == 0
    assert "on_bright_source" not in plain["table"].colnames and filled["footprint_arcsec2"] > 0
    if len(filled["table"]):
        assert "on_bright_source" in filled["table"].colnames
