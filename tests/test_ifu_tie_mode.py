"""The line tying of the integral-field gas fit is a setting (EMI_TIE_MODE)."""
import json
from pathlib import Path

import pytest

from PyAPS import IFUExGalEMIPPXF, aps_ifu_ExGal

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "ExGal_configs"


def run_patch(monkeypatch, configs):
    seen = {}
    prep = dict(cube={"velscale": 1.0}, configs=configs, LSF_Data=None, LSF_Templates=None, figdir="x",
                bin_to_bucket=None, LSF_Data_by_bucket=None)
    monkeypatch.setattr(aps_ifu_ExGal, "ifu_ExGal_prepare", lambda *a, **k: prep)
    monkeypatch.setattr(IFUExGalEMIPPXF, "runModule_EMIPPXF", lambda *a, **k: seen.update(k))
    monkeypatch.setattr(aps_ifu_ExGal, "ifuExGalL2merge", lambda *a, **k: None)
    ctx = dict.fromkeys(("IFU_params wlranges aps_ids targsrvy targclass mask_aps_ids sens_corr mask_gaps safe_mask_gaps "
                         "vacuum tellurics fill_gap arms_ratio join_arms catdir caldir spaxel_weighted_lsf UAPSID "
                         "no_spec_ext IFU_config_dir ExGal_templates infiles").split())
    ctx.update(headname="h", outpath="o/", PPXF=False, EMIPPXF=True, LS=False)
    task = dict(id=1, pos=None, patch_area=None, mask_patch_area=None, z=0.01, zerr=1e-4, class_value="GALAXY")
    assert aps_ifu_ExGal._run_exgal_patch(task, 1, ctx)["outcome"] == "written"
    return seen["tie_mode"]


def test_the_default_is_the_optimised_tying(monkeypatch):
    assert run_patch(monkeypatch, {}) == "optimised"


@pytest.mark.parametrize("mode", ["aggressive", "legacy"])
def test_the_setting_reaches_the_gas_fit(monkeypatch, mode):
    assert run_patch(monkeypatch, {"EMI_TIE_MODE": mode}) == mode


def test_the_shipped_configurations_keep_the_default():
    files = sorted(CONFIGS.glob("[LM]IFU*.json"))
    assert files
    for path in files:
        assert json.loads(path.read_text())["EMI_TIE_MODE"] == "optimised", path.name
