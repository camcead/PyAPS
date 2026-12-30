"""What the seg2d stage does round the detection: switches, failures of a step, ids after the classification. Made-up
fields, no network."""
import json
import re
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from test_cube_corrections import write_cube
from test_ifu_patchmap import patch_table

import PyAPS
from PyAPS import aps_ifu_lines, aps_ifu_patchmap as pm, aps_ifu_prepare as prepare, aps_runner

SHAPE = (120, 120)
SOURCE = Path(PyAPS.__file__).parent


# ---------------------------------------------------------------- settings
def test_every_seg2d_switch_of_the_stage_is_passed_by_the_runner():
    flags = set(re.findall(r'"(--(?:seg2d|patch_map|class_z)[a-z0-9_]*)"', (SOURCE / "aps_ifu_prepare.py").read_text()))
    runner = (SOURCE / "aps_runner.py").read_text()
    missing = {f for f in flags if f"' {f} '" not in runner} - {"--seg2d_max_targets"}      # not a setting before
    assert "--seg2d_exposure_scale" in flags and not missing


def test_the_new_steps_are_off_by_default_in_the_stage_and_in_the_runner():
    import inspect
    off = dict(seg2d_exposure_scale=False, seg2d_whole_field=False, seg2d_touching="off", seg2d_lines=False,
               seg2d_star_mask="auto", seg2d_star_radius="auto", seg2d_region="ellipse", patch_map=False,
               seg2d_margin=False, seg2d_children=False, seg2d_star_patches=False, seg2d_keep_star_pixels=False)
    stage = inspect.signature(prepare.ifu_worker_prepare).parameters
    runner = (SOURCE / "aps_runner.py").read_text()
    for name, value in off.items():
        assert stage[name].default == value, name
        assert re.search(r"'%s', +'%s'" % (name, value), runner), name


def test_the_cube_switches_go_before_every_command_only_when_asked_for():
    assert aps_runner.cube_switches({}, {}) == ""
    assert aps_runner.cube_switches(dict(cube_pm_fix="True"), {}) == "env APS_CUBE_PM_FIX=1 "
    assert aps_runner.cube_switches(None, dict(fibre_placement="auto")) == "env APS_FIBRE_PLACEMENT=auto "
    assert aps_runner.cube_switches(None, dict(fibre_placement="TARG")) == "env APS_LSF_FIBRE_POSITION=TARG "


# ---------------------------------------------------------------- the stage on a made-up white image
@pytest.fixture
def stage_on(tmp_path, monkeypatch):
    """the stage on a given white image; no Gaia, no single exposures"""
    now = {}
    cube = write_cube(tmp_path / "stackcube_1.fit")
    header = WCS(naxis=2)
    header.wcs.ctype, header.wcs.crval, header.wcs.crpix = ["RA---TAN", "DEC--TAN"], [150.0, 30.0], [60.0, 60.0]
    header.wcs.cdelt = [-0.5 / 3600.0, 0.5 / 3600.0]
    path = tmp_path / "H_white.fits"

    def build_white(infiles, headname, outpath, **kw):
        fits.writeto(path, now["image"].astype(np.float32), header.to_header(), overwrite=True)
        return str(path)

    monkeypatch.setattr(prepare.aps_ifu_collapse, "build_white", build_white)
    monkeypatch.setattr(prepare.aps_ifu_starmask, "beam_arcsec", lambda cube: 3.0)
    monkeypatch.setattr(prepare, "write_image", lambda *a, **k: None)
    monkeypatch.setattr(prepare, "_build_source_detection_figure", lambda *a, **k: None)

    def run(image, **options):
        now["image"] = image
        return prepare.ifu_seg2d([str(cube)], "H", str(tmp_path), white_src="APS", search_gaia=False, mask_stars=False,
                                 ext_thresh=3.0, minarea=20, **options)
    return run


@pytest.fixture
def white(stage_on):
    """the stage on a field with one galaxy and one star"""
    rng = np.random.default_rng(4)
    yy, xx = np.indices(SHAPE)
    image = rng.normal(0.0, 1.0, SHAPE) + 60 * np.exp(-((xx - 45) ** 2 + (yy - 60) ** 2) / 200.0) \
        + 80 * np.exp(-((xx - 95) ** 2 + (yy - 90) ** 2) / 12.0)

    def run(**options):
        stage = stage_on(image, **options)
        return stage, [tuple(r) for r in stage.patch_table["id", "RA_icrs", "DEC_icrs", "A_world", "B_world", "type"]]
    return run


def test_a_line_image_that_fails_does_not_stop_the_stage(white, monkeypatch, capsys):
    _stage, plain = white()

    def broken(*a, **k):
        raise RuntimeError("no such line")

    monkeypatch.setattr(aps_ifu_lines, "line_image", broken)
    stage, rows = white(lines=True)
    assert rows == plain and len(rows) == 3 and "seg2d lines failed" in capsys.readouterr().out
    assert "no such line" in stage.line_summary["error"]


def test_a_star_mask_that_fails_does_not_stop_the_stage(white, monkeypatch, capsys):
    _stage, plain = white()

    def broken(*a, **k):
        raise RuntimeError("no stars")

    nothing = dict(ra=np.array([]), dec=np.array([]), g=np.array([]), source_id=np.array([], np.int64),
                   provenance=dict(state="saved"))
    monkeypatch.setattr(prepare.aps_ifu_gaia, "stars_of_field", lambda *a, **k: nothing)
    monkeypatch.setattr(prepare.ifu_seg2d, "_mask_stars", broken)
    _stage, rows = white(star_mask=True)
    assert rows == plain and "star mask failed" in capsys.readouterr().out


def test_an_mifu_bundle_is_one_patch_with_the_contrast_setting_and_its_own_white_image(tmp_path, monkeypatch, capsys):
    """the mIFU settings files keep the white image of the cube, which region = contrast refuses on a LIFU field"""
    class Past(Exception):
        pass

    def past(*a, **k):
        raise Past
    cube = write_cube(tmp_path / "stackcube_1.fit")
    monkeypatch.setattr(prepare.aps_ifu_deblend, "parse_mode", past)
    options = dict(white_src="weave", region="contrast", search_gaia=False, mask_stars=False)
    with pytest.raises(AssertionError):
        prepare.ifu_seg2d([str(cube)], "H", str(tmp_path), **options)
    fits.setval(cube, "OBSMODE", value="MIFU")
    with pytest.raises(Past):
        prepare.ifu_seg2d([str(cube)], "H", str(tmp_path), **options)
    assert "one patch" in capsys.readouterr().out


def test_plain_settings_record_nothing_new(white, tmp_path):
    (tmp_path / "H_seg2d_candidates.fits").write_text("of an earlier run")
    stage, _rows = white()
    assert not (tmp_path / "H_seg2d_candidates.fits").exists()
    record = json.loads((tmp_path / "H_seg2d_summary.json").read_text())
    assert not {"star_mask", "whole_field", "holes_share"} & set(record)
    assert stage.map_extra is None and stage.field_rules is None and not stage.star_mask


# ---------------------------------------------------------------- ids after the classification
def test_parents_are_right_after_the_classification_renumbered_the_rows(tmp_path):
    """a large star comes before the galaxy once the table is sorted, and the galaxy is split in two classes"""
    cube = write_cube(tmp_path / "stackcube_1.fit")
    table = patch_table([("T", 0, 0, 6, 6, 0, ""), ("T", 1, 0, 2, 2, 0, ""), ("T", -3, 0, 9, 9, 0, "")])
    table["id"] = [1, 2, 3]
    classes = [["GALAXY", "STAR"], ["GALAXY", ""], ["STAR", ""]]
    for name in ("Z", "ZERR", "ZWARN"):
        table[name] = np.where(np.array(classes) != "", 0.01, np.nan)
    table["CLASS"] = np.array(classes, "U18")
    areas = [dict(aperture=pm.aperture_of(row), spaxels=np.arange(k, k + 3), rule="parent", truncated=False,
                  parent_id=parent) for k, (row, parent) in enumerate(zip(table, (0, 1, 0)))]
    pm.name_parents(areas, table)
    candidates = [dict(parent_id=1, parent_aperture=pm.aperture_of(table[0])), dict(parent_id=0, parent_aperture=None)]
    record = dict(region="contrast", contrast=dict(candidates=candidates), whole_field=dict(patch_id=1))
    (tmp_path / "x_seg2d_summary.json").write_text(json.dumps(record))
    fits.HDUList([fits.PrimaryHDU(), fits.table_to_hdu(Table(dict(ID=[1, 2], PARENT=[1, 0])))]).writeto(
        tmp_path / "x_seg2d_candidates.fits")
    first, mod = tmp_path / "x_targets.fits", tmp_path / "x_targets_mod.fits"
    table.write(first)
    final = prepare.update_patch_table(table, debug=False, ctarg_excluded=True)
    final.write(mod)
    prepare._patch_map(True, [str(cube)], tmp_path, "x", first, mod, areas)
    rows = fits.getdata(tmp_path / "x_patchmap.fits", "REGIONS")
    galaxy = [int(r["id"]) for r in final if abs(float(r["A_world"]) * 3600 - 6) < 0.01]
    assert len(galaxy) == 2 and 1 not in galaxy
    knots = {int(r["PARENT"]) for r in rows if abs(r["A"] - 2) < 0.01}
    assert knots == {galaxy[0]} and {int(r["PARENT"]) for r in rows if abs(r["A"] - 2) > 0.01} == {0}
    assert list(fits.getdata(tmp_path / "x_seg2d_candidates.fits", 1)["PARENT"]) == [galaxy[0], 0]


def test_the_candidate_list_holds_the_parent_and_its_lines(tmp_path, capsys):
    from astropy.wcs import WCS
    wcs = WCS(naxis=2)
    wcs.wcs.ctype, wcs.wcs.crval, wcs.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [150.0, 30.0], [-0.5 / 3600, 0.5 / 3600]
    table, region = patch_table([("T", 0, 0, 40, 30, 0, "")]), np.ones((5, 5), bool)
    table["id"] = [7]
    one = dict(x=5, y=6, a_arcsec=2.0, b_arcsec=2.0, angle=0.0, n_spaxels=12, wave=6600.5, sn=6.0, extended=False)
    stage = prepare.ifu_seg2d.__new__(prepare.ifu_seg2d)
    stage.outpath, stage.headname, stage.extc_wcs, stage.segment_info = tmp_path, "x", wcs, {}
    stage.area_regions = [dict(region=region, aperture=pm.aperture_of(table[0]))]
    stage.candidates = [dict(one, inside=region, own_line=6601.0, parent_lines=[[6601.0, 5], [5010.0, 3]]),
                        dict(one, inside=None, own_line=None, parent_lines=[])]
    stage._write_candidates(table)
    rows = fits.getdata(tmp_path / "x_seg2d_candidates.fits", 1)
    assert list(rows["PARENT"]) == [7, 0] and list(rows["PARENT_LINE"]) == [6601.0, 0.0]
    assert list(rows["PARENT_LINES"]) == ["6601.0:5 5010.0:3", ""] and "1 of them inside" in capsys.readouterr().out


def test_the_class_spectrum_is_taken_at_the_light_of_the_patch(tmp_path, monkeypatch):
    table = patch_table([("T", 0, 0, 40, 30, 0, ""), ("T", 20, 0, 6, 6, 0, "")])
    for name in ("Z", "ZERR", "ZWARN"):
        table[name] = np.nan
    path = tmp_path / "x_targets.fits"
    table.write(path)
    taken = []

    def redshift(infiles, templates, area=None, **kw):
        taken.append(area)
        return (None,) * 4, prepare.aps_ifu_patch_status.NO_SPECTRA, RuntimeError("stub")

    monkeypatch.setattr(prepare, "_patch_redshift", redshift)
    nucleus = float(table["RA_icrs"][0]) + 0.002, float(table["DEC_icrs"][0]) - 0.001
    prepare.ifu_class(["cube"], "x", str(path), str(tmp_path), class_templates_ARC=str(tmp_path), z_rad=2.5,
                      class_at=[(pm.aperture_of(table[0]), *nucleus)])
    assert tuple(taken[0][:2]) == nucleus and taken[0][2] == 5.0
    assert taken[1][:2] == [float(table["RA_icrs"][1]), float(table["DEC_icrs"][1])]
