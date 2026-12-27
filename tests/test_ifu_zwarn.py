"""An IFU product says whether the redshift its patch was analysed at carries a redrock warning."""
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from PyAPS import aps_ifu_ExGal, aps_ifu_Gal, aps_L2merge
from PyAPS.aps_ifu_utils import first_valid_z


@pytest.fixture
def merge_inputs(tmp_path, monkeypatch):
    """An L1-like file and the intermediate tables a merge needs to write its product."""
    infile = tmp_path / "stackcube_1.fit"
    fits.PrimaryHDU(header=fits.Header([("OBSMODE", "LIFU"), ("BUNDLEID", 0), ("CCNAME1", "TEST")])).writeto(infile)
    for name in ("x_table", "x_BINSpectra"):
        Table({"BIN_ID": [0, 1]}).write(tmp_path / (name + ".fits"))
    monkeypatch.setattr(aps_L2merge, "l1_fileinfo",
                        lambda files, **k: {"infiles": [str(infile)], "camera": ["BLUE"]})
    monkeypatch.setattr(aps_L2merge, "stack_level", lambda name: 3)
    monkeypatch.setattr(aps_L2merge, "operational_outpath_updater", lambda path: path)
    return [str(infile)], str(tmp_path)


@pytest.mark.parametrize("merge", [aps_L2merge.ifuExGalL2merge, aps_L2merge.ifuGalL2merge])
@pytest.mark.parametrize("zwarn, card", [(0.0, 0), (4.0, 4), (1028.0, 1028), (np.nan, -1), (None, None)])
def test_the_product_header_carries_the_warning(merge_inputs, merge, zwarn, card):
    infiles, outpath = merge_inputs
    assert merge(infiles, outpath, "x", patch_id=1, zwarn=zwarn) == 0
    header = fits.getheader(outpath + "/x_APS.fits")
    assert header.get("APSZWARN") == card
    assert header["P_ID"] == 1


def test_the_redshift_used_is_the_first_solution_whatever_its_warning():
    row = {"Z": [0.02, 0.5, 1.2], "ZERR": [1e-4, 2e-4, 3e-4], "ZWARN": [4, 0, 0]}
    assert first_valid_z(row) == (0.02, 1e-4, 4)


class Stop(Exception):
    pass


@pytest.mark.parametrize("module, run, class_str", [(aps_ifu_ExGal, "ifu_ExGal", "GALAXY"),
                                                    (aps_ifu_Gal, "ifu_Gal", "STAR")])
def test_the_patch_loop_hands_the_warning_to_each_patch(tmp_path, monkeypatch, capsys, module, run, class_str):
    from PyAPS import aps_ifu_patch_pool

    seen = []

    def capture(tasks, *args, **kwargs):
        seen.extend(tasks)
        raise Stop

    monkeypatch.setattr(aps_ifu_patch_pool, "run_patches", capture)
    patch = module.make_patch_array(150.0, 30.0, 10.0, 10.0, z=0.001, zerr=1e-4, class_str=class_str, zwarn=4)
    settings = Path(__file__).resolve().parents[1] / "configs" / "ExGal_configs" / "LIFULR11.json"
    kwargs = dict(patch_array=patch, IFU_params=str(settings))   # given, so no L1 file is read
    args = ([str(tmp_path / "c.fit")], "x", str(tmp_path) + "/", str(tmp_path))
    if run == "ifu_ExGal":
        args += (str(tmp_path),)
    with pytest.raises(Stop):
        getattr(module, run)(*args, **kwargs)
    assert [(t["z"], t["zwarn"]) for t in seen] == [(0.001, 4)]
    assert "ZWARN=4" in capsys.readouterr().out


def test_an_exgal_patch_gives_the_warning_to_its_merge(tmp_path, monkeypatch):
    given = {}
    prep = dict(cube={"velscale": 1.0}, configs={}, LSF_Data=None, LSF_Templates=None, figdir="",
                bin_to_bucket=None, LSF_Data_by_bucket=None)
    monkeypatch.setattr(aps_ifu_ExGal, "ifu_ExGal_prepare", lambda *a, **k: prep)
    monkeypatch.setattr(aps_ifu_ExGal, "ifuExGalL2merge", lambda *a, **k: given.update(k))
    ctx = dict.fromkeys(["infiles", "IFU_config_dir", "ExGal_templates", "IFU_params", "wlranges", "aps_ids",
                         "targsrvy", "targclass", "mask_aps_ids", "sens_corr", "mask_gaps", "safe_mask_gaps",
                         "vacuum", "tellurics", "fill_gap", "arms_ratio", "join_arms", "UAPSID", "catdir", "caldir",
                         "no_spec_ext", "spaxel_weighted_lsf"])
    ctx.update(headname="x", outpath=str(tmp_path) + "/", PPXF=False, EMIPPXF=False, LS=False)
    task = dict(id=3, z=0.02, zerr=1e-4, zwarn=4, class_value="GALAXY", patch_area=[0, 0, 1, 1, 0],
                mask_patch_area=None)
    assert aps_ifu_ExGal._run_exgal_patch(task, 1, ctx)["outcome"] == "written"
    assert given["zwarn"] == 4 and given["patch_id"] == 3


def test_a_gal_patch_gives_the_warning_to_its_merge(tmp_path, monkeypatch):
    from PyAPS import aps_ifu_rvs

    given = {}
    configs = {"RVS_CONFIG": "c", "FERRE_GRID_IDS": "1", "FERRE_GRID_PREFIX": "n"}
    prep = dict(configs_gal=configs, lsf_values=None, figdir="", bin_to_bucket=None, lsf_by_bucket=None)
    monkeypatch.setattr(aps_ifu_Gal, "ifu_Gal_prepare", lambda *a, **k: prep)
    monkeypatch.setattr(aps_ifu_rvs, "run_rvs_for_ifu_gal", lambda **k: True)
    monkeypatch.setattr(aps_ifu_Gal, "ifuGalL2merge", lambda *a, **k: given.update(k))
    ctx = dict.fromkeys(["infiles", "IFU_config_dir", "IFU_params", "rvs_config", "ferre_exe", "ferre_templates",
                         "ferre_grid_ids", "ferre_grid_prefix", "spbin_size_gal", "min_snr_gal", "voronoi_gal",
                         "target_snr_gal", "wlranges", "aps_ids", "targsrvy", "targclass", "mask_aps_ids",
                         "sens_corr", "mask_gaps", "safe_mask_gaps", "vacuum", "tellurics", "fill_gap",
                         "arms_ratio", "overwrite", "UAPSID", "catdir", "caldir", "no_spec_ext",
                         "spaxel_weighted_lsf"])
    ctx.update(headname="x", outpath=str(tmp_path) + "/")
    task = dict(id=2, z=0.0, zerr=1e-4, zwarn=32, class_value="STAR", patch_area=[0, 0, 1, 1, 0])
    assert aps_ifu_Gal._run_gal_patch(task, 1, ctx)["outcome"] == "written"
    assert given["zwarn"] == 32 and given["patch_id"] == 2
