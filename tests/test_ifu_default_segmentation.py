"""The settings of the segmentation: every IFU settings file, the example of the script parameters, the runner and the command
line have the same ones, with the same values; settings that are gone are ignored, not an error."""
import json
import re
from pathlib import Path

import pytest
import yaml

from PyAPS.aps_common_args import REMOVED_SETTINGS
from slurm_script_harness import generate

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "py" / "PyAPS" / "aps_runner.py"
LIFU = {"seg2d_white_src": "APS", "seg2d_star_mask": "True", "seg2d_line_children": "True", "seg2d_single_line_patches": "False",
        "seg2d_own_line_knots": "True", "seg3d": "True"}
MIFU = dict(LIFU, seg2d_white_src="weave", seg2d_extract="False", seg2d_star_mask="False", seg3d="False")
CUBE = {"cube_pm_fix": "False", "fibre_placement": "FIBRE"}


@pytest.mark.parametrize("mode, expected", (("LIFU", LIFU), ("MIFU", MIFU)))
def test_settings_files(mode, expected):
    files = sorted((ROOT / "configs/ExGal_configs").glob(mode + "*.json"))
    assert len(files) == 6
    for path in files:
        settings = json.loads(path.read_text())
        assert {k: settings.get(k) for k in {**expected, **CUBE}} == {**expected, **CUBE}, path.name


def test_the_settings_files_of_all_modes_have_the_same_keys():
    folder = ROOT / "configs/ExGal_configs"
    for modes in (("LIFU", "MIFU"), ("MOS",)):
        keys = {p.name: set(json.loads(p.read_text())) for m in modes for p in folder.glob(m + "*.json")}
        assert len(set(map(frozenset, keys.values()))) == 1, keys
        assert {"BIAS_PPXF", "EBmV_MAX"} <= next(iter(keys.values()))


def test_no_file_has_a_setting_that_is_gone():
    settings = yaml.safe_load((ROOT / "configs/script_params.yaml.example").read_text())
    assert not REMOVED_SETTINGS & set(settings)
    for path in (ROOT / "configs/ExGal_configs").glob("[LM]IFU*.json"):
        assert not REMOVED_SETTINGS & set(json.loads(path.read_text())), path.name


def test_script_parameters_example():
    settings = yaml.safe_load((ROOT / "configs/script_params.yaml.example").read_text())
    assert {k: settings.get(k) for k in {**LIFU, **CUBE}} == {**LIFU, **CUBE}


def test_every_setting_is_explained():
    text = (ROOT / "doc/CONFIGURATION.md").read_text()
    for name in [*LIFU, *CUBE, "seg2d_extract", "BIAS_PPXF", "EBmV_MAX", "pca_grids_FR", "regrid_FR", "IFU_patch_workers"]:
        assert "`%s`" % name in text, name


def test_runner_and_command_line_defaults():
    runner = RUNNER.read_text()
    stage = (ROOT / "py/PyAPS/aps_ifu_prepare.py").read_text()
    for name, value in LIFU.items():
        assert re.search(r"get_ifu_param\(conf_json, conf, '%s', +'(\w+)'\)" % name, runner)[1] == value, name
        assert re.search(r"--%s '" % name, runner), name
        assert re.search(r'\("--%s",\), dict\(.*?default="?(\w+)"?' % name, stage, re.S)[1] == value, name
        assert re.search(r"^    %s=[\"']?(\w+)[\"']?," % name, stage, re.M)[1] == value, name      # ifu_worker_prepare


def _command(folder):
    words = next(folder.rglob("*_IFU_Prepare.sh")).read_text().split()
    return {w: v for w, v in zip(words, words[1:]) if w.startswith("--")}, words


@pytest.mark.parametrize("res", ["LR", "HR"])
def test_the_runner_with_a_script_parameters_file_of_before(tmp_path, monkeypatch, capsys, res):
    """removed keys in it are named and ignored; keys it does not have come from the settings file of the mode"""
    old = {"seg3d_merge": "True", "seg3d_threshold": "6.0", "seg2d_deblend_mode": "fixed", "rr_profile": "legacy",
           "seg2d_white_src": "weave", "seg3d": "False", "PyAPS_EXGALCONFIG": str(ROOT / "configs/ExGal_configs")}
    generate(RUNNER, "LIFU", res, 1, "m", tmp_path, monkeypatch, conf_extra=old)
    said = capsys.readouterr().out
    assert "no longer used, ignored in" in said and "rr_profile, seg2d_deblend_mode, seg3d_merge, seg3d_threshold" in said
    option, words = _command(tmp_path)
    assert {k: option["--" + k] for k in LIFU} == LIFU
    assert not {"--" + k for k in REMOVED_SETTINGS} & set(words)


def test_the_runner_for_an_mifu_bundle(tmp_path, monkeypatch):
    generate(RUNNER, "MIFU", "LR", 1, "m", tmp_path, monkeypatch, conf_extra={"PyAPS_EXGALCONFIG": str(ROOT / "configs/ExGal_configs")})
    option, _words = _command(tmp_path)
    assert {k: option["--" + k] for k in MIFU} == MIFU
