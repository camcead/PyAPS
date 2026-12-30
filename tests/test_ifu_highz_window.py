"""At a high redshift the rest-frame window can be too narrow for pPXF (and the emission lines): the preparation sets
LMIN / LMAX to None and a SKIP flag, and the patch must then run without that fit instead of failing. Synthetic data
only."""
from collections import defaultdict

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from PyAPS import aps_ifu_ExGal as exgal

HEAD = "x_P0007"
# what a run of the three fits writes and the merge reads
PRODUCTS = {"PPXF": ["_ppxf.fits", "_ppxf_spec.fits"],
            "EMIPPXF": ["_emippxf_BIN.fits", "_emippxf_spec_BIN.fits"],
            "LS": ["_ls_ADAPTED.fits"]}


def test_hr_quasar_leaves_room_for_the_lines_only():
    """High resolution covers so little rest-frame range at z = 3.3 that only the emission line window is wide enough."""
    obs = dict(obs_lmin=4690.0, obs_lmax=6825.0, lib_lmin=1200.0, lib_lmax=10000.0)
    assert exgal.ppxf_limits(3.3, lowz_lmin=3000.0, lowz_lmax=6000.0, cah_blue_edge=3000.0, **obs) == (None, None)
    lmin, lmax = exgal.ppxf_limits(3.3, lowz_lmin=2000.0, lowz_lmax=6400.0, min_window=200.0,
                                   cah_blue_clamp=False, **obs)
    assert 200.0 <= lmax - lmin < 500.0


def test_the_line_window_reaches_the_end_of_the_spectrum():
    """HR red arm to 6780 A: at z = 0.026 it ends at 6608 A (rest), after [N II] 6583; 50 A less would hide H-alpha."""
    lmin, lmax = exgal.emi_limits(0.026, np.array([4760.0, 6780.0]), {"LMIN_EMI": 2000.0, "LMAX_EMI": 8600.0})
    assert (lmin, lmax) == pytest.approx((4760.0 / 1.026, 6780.0 / 1.026))
    assert exgal.emi_limits(0.026, np.array([3800.0, 9280.0]), {"LMIN_EMI": 2000.0, "LMAX_EMI": 8600.0}) == (2000.0, 8600.0)
    assert exgal.emi_limits(2.5, np.array([3800.0, 9280.0]), {})[0] == 1266.0                  # still off Ly-alpha


def run_patch(tmp_path, monkeypatch, flags, requested=("PPXF", "EMIPPXF", "LS")):
    """One patch through ``_run_exgal_patch`` with the preparation, the fits and the merge replaced."""
    configs = {"LS_MODE": 1, "LS_RES": "ADAPTED", "SKIP_PPXF": False, "SKIP_EMI": False, "SKIP_LS": False, **flags}
    prepared = dict(cube={"velscale": 30.0}, configs=configs, LSF_Data=None, LSF_Templates=None, figdir=None,
                    bin_to_bucket=None, LSF_Data_by_bucket=None, n_bins=1)
    called = []
    monkeypatch.setattr(exgal, "ifu_ExGal_prepare", lambda *a, **k: prepared)
    monkeypatch.setattr(exgal.IFUExGalPPXF, "runModule_PPXF", lambda *a, **k: called.append("PPXF"))
    monkeypatch.setattr(exgal.IFUExGalEMIPPXF, "runModule_EMIPPXF", lambda *a, **k: called.append("EMIPPXF"))
    monkeypatch.setattr(exgal.IFUExGalLS, "runModule_LINESTRENGTH", lambda *a, **k: called.append("LS"))
    monkeypatch.setattr(exgal, "ifuExGalL2merge", lambda *a, **k: called.append("merge") or 0)
    ctx = defaultdict(lambda: None, headname="x", outpath=str(tmp_path) + "/",
                      **{name: name in requested for name in PRODUCTS})
    task = dict(id=7, z=3.3, zerr=0.001, zwarn=0, class_value="QSO", patch_area=[0.0, 0.0, 1.0, 1.0, 0.0],
                mask_patch_area=None)
    return exgal._run_exgal_patch(task, 1, ctx), called


def old_files(tmp_path):
    for tails in PRODUCTS.values():
        for tail in tails:
            (tmp_path / (HEAD + tail)).write_text("earlier run")


def left(tmp_path):
    return sorted(p.name[len(HEAD):] for p in tmp_path.glob(HEAD + "*"))


@pytest.mark.parametrize("flags, fitted, removed", [
    ({}, ["PPXF", "EMIPPXF", "LS"], []),
    ({"SKIP_PPXF": True, "SKIP_LS": True}, ["EMIPPXF"], ["PPXF", "LS"]),
    ({"SKIP_PPXF": True, "SKIP_LS": True, "SKIP_EMI": True}, [], ["PPXF", "EMIPPXF", "LS"]),
    ({"SKIP_EMI": True}, ["PPXF"], ["EMIPPXF", "LS"]),
])
def test_a_fit_without_a_window_is_not_run(tmp_path, monkeypatch, flags, fitted, removed):
    old_files(tmp_path)
    answer, called = run_patch(tmp_path, monkeypatch, flags)
    assert answer["outcome"] == "written" and not answer["fault"]
    assert called == fitted + ["merge"]
    assert left(tmp_path) == sorted(t for name, tails in PRODUCTS.items() if name not in removed for t in tails)


def test_a_fit_that_was_not_asked_for_stays_off(tmp_path, monkeypatch):
    old_files(tmp_path)
    answer, called = run_patch(tmp_path, monkeypatch, {}, requested=("PPXF",))
    assert answer["outcome"] == "written" and called == ["PPXF", "merge"]
    assert len(left(tmp_path)) == 5


def test_viewer_opens_a_product_without_any_fit(tmp_path):
    """Both windows too narrow: the product has the patch table and the binned spectra, and empty galaxy extensions."""
    viewer = pytest.importorskip("PyAPS.aps_IFUviewer")
    two = np.array([0, 1])
    table = fits.BinTableHDU.from_columns(
        [fits.Column(name=n, format="J", array=two) for n in ("BIN_ID", "X", "Y", "XBIN", "YBIN")], name="PATCH_TABLE")
    table.header["PIXSIZE"] = 0.5
    spectra = fits.BinTableHDU.from_columns(
        [fits.Column(name="BIN_ID", format="J", array=two),
         fits.Column(name="SPEC", format="3D", array=np.ones((2, 3))),
         fits.Column(name="LOGLAM", format="3D", array=np.tile(np.log([4000.0, 4001.0, 4002.0]), (2, 1)))],
        name="PATCH_BINSPEC")
    empty = [fits.BinTableHDU(Table(), name=name) for name in ("GALAXY_TABLE", "GALAXY_SPEC")]
    fits.HDUList([fits.PrimaryHDU(), table, spectra, *empty]).writeto(tmp_path / "x_P0007_APS.fits")
    st = viewer._load_aps_fits(str(tmp_path / "x_P0007"))
    assert not (st["ppxf_available"] or st["emippxf_available"] or st["ls_available"])
    assert st["galaxy_table_rec"] is None
