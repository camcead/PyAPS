"""A failed IFU patch stays visible, no stale patch file is used, the aperture does not depend on redrock's other
guesses, and a stage without a product does not end as a success. Synthetic data only."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table, hstack

from PyAPS import aps_ifu_ExGal, aps_ifu_Gal, aps_ifu_patch_pool, aps_rr, aps_utils
from PyAPS import aps_ifu_prepare as prep
from PyAPS.aps_ifu_patch_report import PatchTally
from PyAPS.aps_ifu_utils import decode_class, first_valid_class, load_and_split_patch_file

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = str(ROOT / "configs" / "ExGal_configs" / "LIFULR11.json")
RA0, DEC0 = 150.0, 30.0


def patch_table(rows, ntop=3):
    """An unclassified patch table as the segmentation writes it. rows: (id, type, size in deg)."""
    n = len(rows)
    base = Table()
    base["id"] = [r[0] for r in rows]
    base["RA_icrs"] = [RA0 + 0.001 * r[0] for r in rows]
    base["DEC_icrs"] = [DEC0] * n
    base["A_world"] = [r[2] for r in rows]
    base["B_world"] = [r[2] for r in rows]
    base["angle"] = [0.0] * n
    base["flag"] = [0.0] * n
    base["type"] = [r[1] for r in rows]
    cls = Table([[[np.nan] * ntop for _ in range(n)], [[np.nan] * ntop for _ in range(n)],
                 [[np.nan] * ntop for _ in range(n)], [[""] * ntop for _ in range(n)]],
                names=("Z", "ZERR", "ZWARN", "CLASS"), dtype=("float", "float", "float", "U18"))
    return hstack([base, cls])


class Field:
    """A preparation run on a synthetic field: the segmentation and redrock are replaced, everything between is real.

    `outcome[id]` is the list of redrock guesses of the patch, or an exception raised while its spectra are read."""

    def __init__(self, tmp_path, monkeypatch, outcome, sizes=None, ntop=3):
        self.tmp, self.outcome, self.ntop = tmp_path, outcome, ntop
        sizes = sizes or {}
        rows = [(i, "C" if i == 0 else "T", sizes.get(i, 0.02 if i == 0 else 0.004 - 0.0001 * i))
                for i in sorted(outcome)]
        real_worker = aps_rr.rrweave_worker
        field = self

        class Seg2d:
            def __init__(self, infiles, headname, outpath, **kwargs):
                self.patch_table = patch_table(rows, ntop)
                self.fname = Path(outpath) / (headname + "_targets.fits")
                fits.table_to_hdu(self.patch_table).writeto(self.fname, overwrite=True)

            def get_targets_fname(self):
                return self.fname

        def worker(infiles, templates, **kwargs):
            patch_id = int(round((kwargs["area"][0] - RA0) / 0.001))
            guess = field.outcome[patch_id]
            if isinstance(guess, BaseException):
                def read_spectra(*a, **k):
                    raise guess
                monkeypatch.setattr(aps_rr, "read_spectra", read_spectra)
                return real_worker(infiles, templates, **kwargs)
            n = len(guess)
            zbest = Table({"Z": [[0.01 * (i + 1) for i in range(n)]], "ZERR": [[1e-4] * n], "ZWARN": [[0.0] * n],
                           "CLASS": [list(guess)]})
            return {}, zbest, None, None

        monkeypatch.setattr(prep, "ifu_seg2d", Seg2d)
        monkeypatch.setattr(prep, "rrweave_worker", worker)

    def path(self, tail):
        return self.tmp / ("x" + tail)

    def run(self):
        return prep.ifu_worker_prepare([str(self.tmp / "c.fit")], "x", str(self.tmp), seg2d=True,
                                       class_templates=str(self.tmp), class_templates_ARC=str(self.tmp),
                                       class_ntop=self.ntop, IFU_params=SETTINGS)

    def mod(self):
        """{patch table size in deg: (id, type, first class)} of the _mod file, as the workers read it."""
        table, _ = load_and_split_patch_file(str(self.path("_targets_mod.fits")))
        return {round(float(r["RA_icrs"]) - RA0, 3): (int(r["id"]), str(r["type"]), first_valid_class(r)) for r in table}


GAL = ["GALAXY", "GALAXY", "GALAXY"]


# ------------------------------------------------------------------------------- 1. a failure is not "outside the footprint"
def test_a_redrock_failure_keeps_the_patch_with_its_error(tmp_path, monkeypatch, capsys):
    field = Field(tmp_path, monkeypatch, {0: GAL, 1: GAL, 2: RuntimeError("template grid broken")})
    result = field.run()
    out = capsys.readouterr().out
    assert "template grid broken" in out and "likely outside the WEAVE footprint" not in out
    assert field.mod() == {0.001: (1, "T", "GALAXY"), 0.002: (2, "T", "RRFAILED")}
    status = json.loads(field.path("_patch_status.json").read_text())
    assert [(p["id"], p["status"]) for p in status["failed"]] == [(2, "redrock_failed")]
    assert "RuntimeError: template grid broken" in status["failed"][0]["error"]
    assert (result["n_usable"], result["n_failed"]) == (1, 1)


def test_a_patch_without_spectra_is_reported_as_that(tmp_path, monkeypatch):
    field = Field(tmp_path, monkeypatch, {0: GAL, 1: GAL, 2: aps_utils.NoSpectraError("NO spectrum")})
    field.run()
    assert field.mod()[0.002] == (2, "T", "NOSPECTRA")
    status = json.loads(field.path("_patch_status.json").read_text())
    assert [p["status"] for p in status["failed"]] == ["no_spectra"]


def test_an_empty_selection_raises_the_no_spectra_error(monkeypatch):
    keys = ("infiles mode setups wlranges_def wlranges camera resolution obid obsdate res_mode lsf_template "
            "arms_ratio cat_names xbin ybin calfiles lsffiles fpmode caldate").split()
    info = dict.fromkeys(keys, ["20300101"])
    info.update(infiles=["c.fit"], mode="LIFU")
    monkeypatch.setattr(aps_utils, "l1_fileinfo", lambda *a, **k: info)
    monkeypatch.setattr(aps_utils, "validate_and_set_configdir", lambda *a, **k: "/nonexistent")
    monkeypatch.setattr(aps_utils.os, "makedirs", lambda *a, **k: None)
    origin = {"TARGRA_0": [RA0], "TARGDEC_0": [DEC0]}
    monkeypatch.setattr(aps_utils, "gen_targlist", lambda *a, **k: (np.array([], int), {}, origin, None, None))
    with pytest.raises(aps_utils.NoSpectraError):
        aps_utils.APSOB(["c.fit"])


def test_a_table_without_a_valid_pixel_has_no_spectra(tmp_path, monkeypatch):
    class Spectrum:
        ivar = np.zeros(10)

    class Target:
        spectra = [Spectrum(), Spectrum()]

    monkeypatch.setattr(aps_rr, "read_spectra", lambda *a, **k: ([Target()], {}))
    with pytest.raises(aps_utils.NoSpectraError):
        aps_rr.rrweave_worker([], str(tmp_path), raise_errors=True)


def test_other_callers_of_redrock_get_none_as_before(tmp_path, monkeypatch):
    def read_spectra(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(aps_rr, "read_spectra", read_spectra)
    assert aps_rr.rrweave_worker([], str(tmp_path), return_outputs=True) == (None, None, None, None)


# ------------------------------------------------------------------------------- 2. every patch failed, stale files
@pytest.mark.parametrize("ntop", [1, 3])
def test_every_target_failed_keeps_the_good_whole_field_target(tmp_path, monkeypatch, ntop):
    bad = RuntimeError("boom")
    field = Field(tmp_path, monkeypatch, {0: GAL[:ntop], 1: bad, 2: bad}, ntop=ntop)
    result = field.run()
    mod = field.mod()
    assert mod[0.0][1:] == ("C", "GALAXY")
    assert [mod[k][2] for k in (0.001, 0.002)] == ["RRFAILED", "RRFAILED"]
    assert (result["n_usable"], result["n_failed"], result["ctarg_excluded"]) == (1, 2, False)


@pytest.mark.parametrize("ntop", [1, 3])
def test_everything_failed_does_not_crash(tmp_path, monkeypatch, ntop):
    bad = RuntimeError("boom")
    field = Field(tmp_path, monkeypatch, {0: bad, 1: bad}, ntop=ntop)
    result = field.run()
    assert (result["n_usable"], result["n_failed"]) == (0, 2)
    assert sorted(v[2] for v in field.mod().values()) == ["RRFAILED", "RRFAILED"]


def test_a_preparation_without_a_usable_patch_fails(tmp_path, monkeypatch):
    bad = RuntimeError("boom")
    Field(tmp_path, monkeypatch, {0: bad, 1: bad})
    monkeypatch.setattr(sys, "argv", ["aps_ifu_prepare"])
    monkeypatch.setattr(prep, "print_args", lambda *a, **k: None)
    nothing = dict.fromkeys(["wlranges", "arms_ratio", "aps_ids", "targsrvy", "targclass", "mask_aps_ids"])
    monkeypatch.setattr(prep, "resolve_common_args", lambda args: SimpleNamespace(**nothing))     # reads the L1 files
    templates = str(tmp_path)
    with pytest.raises(SystemExit) as stop:
        prep.ifu_runner(["--infiles", str(tmp_path / "c.fit"), "--headname", "x", "--outpath", str(tmp_path),
                         "--seg2d", "True", "--class_templates", templates, "--class_templates_ARC", templates,
                         "--IFU_params", SETTINGS, "--IFU_config_dir", templates])
    assert "no patch" in str(stop.value)


def test_single_class_fields_also_get_the_mod_file(tmp_path, monkeypatch):
    field = Field(tmp_path, monkeypatch, {0: ["GALAXY"], 1: ["GALAXY"]}, ntop=1)
    field.run()
    assert field.mod() == {0.001: (1, "T", "GALAXY")}


def test_nothing_of_an_earlier_run_survives_a_failed_preparation(tmp_path, monkeypatch):
    field = Field(tmp_path, monkeypatch, {0: GAL, 1: GAL})
    stale = [field.path(t) for t in ("_targets.fits", "_targets_mod.fits", "_patch_status.json")]
    for path in stale:
        path.write_text("from an earlier run")

    class Broken:
        def __init__(self, *a, **k):
            raise MemoryError

    monkeypatch.setattr(prep, "ifu_seg2d", Broken)
    with pytest.raises(MemoryError):
        field.run()
    assert not any(p.exists() for p in stale)


def test_a_supplied_patch_file_is_never_removed(tmp_path):
    table = patch_table([(1, "T", 0.004)])
    table["CLASS"][0] = ["GALAXY", "", ""]
    table["Z"][0] = [0.01, np.nan, np.nan]
    path = tmp_path / "x_targets_mod.fits"
    fits.table_to_hdu(table).writeto(path)
    result = prep.ifu_worker_prepare([str(tmp_path / "c.fit")], "x", str(tmp_path), patch_file=str(path),
                                     IFU_params=SETTINGS)
    assert path.exists() and result["n_usable"] == 1


@pytest.mark.parametrize("own_patch_file", [False, True])
def test_the_submit_script_removes_old_patch_files_first(tmp_path, monkeypatch, own_patch_file):
    pytest.importorskip("PyAPS.aps_runner")
    import slurm_script_harness as H

    kwargs = {}
    if own_patch_file:
        mine = tmp_path / "mine_targets.fits"
        mine.write_text("x")
        kwargs["patch_file"] = str(mine)
    facts = H.generate(ROOT / "py" / "PyAPS" / "aps_runner.py", "LIFU", "LR", 1, "m", tmp_path, monkeypatch, **kwargs)
    assert facts["driver"]
    scripts = {p.name.split("_", 1)[1]: p.read_text() for p in tmp_path.rglob("abcdef012345_*.sh")}
    for name in ("PyAPS_slurm.sh", "IFU_Prepare.sh"):
        lines = [ln for ln in scripts[name].splitlines() if "rm -f" in ln]
        assert bool(lines) != own_patch_file, name
        if lines:
            assert "hn_targets.fits" in lines[0] and "hn_targets_mod.fits" in lines[0]
    if not own_patch_file:
        driver = scripts["PyAPS_slurm.sh"]
        assert driver.index("rm -f") < driver.index("jid_PR=")


# ------------------------------------------------------------------------------- 3. aperture and the other guesses
def capture_tasks(monkeypatch, module, run, table, tmp_path):
    """The patches a stage would run for this patch table."""
    class Stop(Exception):
        pass

    seen = []

    def capture(tasks, *a, **k):
        seen.extend(tasks)
        raise Stop

    monkeypatch.setattr(aps_ifu_patch_pool, "run_patches", capture)
    path = tmp_path / "x_targets_mod.fits"
    fits.table_to_hdu(table).writeto(path, overwrite=True)
    args = ([str(tmp_path / "c.fit")], "x", str(tmp_path) + "/", str(tmp_path))
    if run == "ifu_ExGal":
        args += (str(tmp_path),)
    with pytest.raises(Stop):
        getattr(module, run)(*args, patch_file=str(path), IFU_params=SETTINGS)
    return seen


@pytest.mark.parametrize("guesses", [["GALAXY", "GALAXY", "GALAXY"], ["GALAXY", "STAR", "QSO"],
                                     ["STAR", "GALAXY", "STAR"]])
def test_the_aperture_of_a_source_does_not_depend_on_its_guesses(tmp_path, monkeypatch, guesses):
    table = patch_table([(1, "T", 0.004)])           # one source, the central target excluded
    table["CLASS"][0] = guesses
    table["Z"][0] = [0.01, 0.0, 0.5]
    table["ZERR"][0] = [1e-4] * 3
    table["ZWARN"][0] = [0.0] * 3
    tasks = capture_tasks(monkeypatch, aps_ifu_ExGal, "ifu_ExGal", table, tmp_path)
    assert [t["patch_area"][2] for t in tasks] == [pytest.approx(0.004 * 3600 * 3)]


def test_two_small_sources_stay_unenlarged(tmp_path, monkeypatch):
    table = patch_table([(1, "T", 0.004), (2, "T", 0.003)])
    for row, guesses in enumerate((["GALAXY", "STAR", "QSO"], ["GALAXY", "GALAXY", "GALAXY"])):
        table["CLASS"][row] = guesses
        table["Z"][row] = [0.01, 0.0, 0.5]
        table["ZERR"][row] = [1e-4] * 3
        table["ZWARN"][row] = [0.0] * 3
    tasks = capture_tasks(monkeypatch, aps_ifu_ExGal, "ifu_ExGal", table, tmp_path)
    assert [t["patch_area"][2] for t in tasks] == [pytest.approx(0.004 * 3600), pytest.approx(0.003 * 3600)]


def test_the_gal_stage_takes_the_whole_field_star_when_every_source_failed(tmp_path, monkeypatch):
    table = patch_table([(0, "C", 0.02), (1, "T", 0.004)])
    table["CLASS"][0] = ["STAR", "", ""]
    table["Z"][0] = [0.0001, np.nan, np.nan]
    table["ZERR"][0] = [1e-5, np.nan, np.nan]
    table["ZWARN"][0] = [0.0, np.nan, np.nan]
    table["CLASS"][1] = ["RRFAILED", "", ""]
    tasks = capture_tasks(monkeypatch, aps_ifu_Gal, "ifu_Gal", table, tmp_path)
    assert [t["id"] for t in tasks] == [0]


def test_empty_classes_read_back_from_fits_are_not_classes(tmp_path):
    path = tmp_path / "t.fits"
    fits.table_to_hdu(patch_table([(1, "T", 0.004)])).writeto(path)
    table = Table.read(path)
    table["CLASS"] = table["CLASS"].filled(np.nan)
    assert decode_class(table["CLASS"][0][0]) == ""
    assert prep.patch_table_needs_modification(table)[0] is False
    split = prep.update_patch_table(table, debug=False, ctarg_excluded=True)
    assert len(split) == 1 and first_valid_class(split[0]) == ""


# ------------------------------------------------------------------------------- 4. zero products is not success
def test_one_patch_and_no_product_is_a_failure(tmp_path):
    tally = PatchTally("ExGal", tmp_path, "x")
    tally.attempt()
    tally.no_valid_spaxels()
    assert tally.finish() is True
    assert PatchTally("Gal", tmp_path, "x").finish() is False      # nothing to do is not decided here


def run_stage(monkeypatch, module, run, tmp_path, rows, merge_code=None):
    """Run a stage on a classified table; the patch preparation finds no spaxel (or the merge writes `merge_code`)."""
    table = patch_table([(i, t, 0.004) for i, t, _ in rows])
    for n, (_, _, cls) in enumerate(rows):
        table["CLASS"][n] = [cls, "", ""]
        if cls in ("GALAXY", "STAR"):
            table["Z"][n] = [0.001, np.nan, np.nan]
            table["ZERR"][n] = [1e-4, np.nan, np.nan]
            table["ZWARN"][n] = [0.0, np.nan, np.nan]
    path = tmp_path / "x_targets_mod.fits"
    fits.table_to_hdu(table).writeto(path, overwrite=True)
    name = "ExGal" if run == "ifu_ExGal" else "Gal"
    ready = None
    if merge_code is not None:
        ready = dict(cube={"velscale": 1.0}, configs={}, LSF_Data=None, LSF_Templates=None, figdir="",
                     bin_to_bucket=None, LSF_Data_by_bucket=None)
        monkeypatch.setattr(module, "ifu%sL2merge" % name, lambda *a, **k: merge_code)
    monkeypatch.setattr(module, "ifu_%s_prepare" % name, lambda *a, **k: ready)
    args = ([str(tmp_path / "c.fit")], "x", str(tmp_path) + "/", str(tmp_path))
    kwargs = dict(patch_file=str(path), IFU_params=SETTINGS)
    if run == "ifu_ExGal":
        args += (str(tmp_path),)
        kwargs.update(PPXF=False, EMIPPXF=False, LS=False)
    getattr(module, run)(*args, **kwargs)


STAGES = [(aps_ifu_ExGal, "ifu_ExGal", "GALAXY", "STAR"), (aps_ifu_Gal, "ifu_Gal", "STAR", "GALAXY")]


@pytest.mark.parametrize("module, run, own, other", STAGES)
def test_a_small_ob_without_any_product_fails(tmp_path, monkeypatch, module, run, own, other):
    with pytest.raises(SystemExit):
        run_stage(monkeypatch, module, run, tmp_path, [(1, "T", own)])


@pytest.mark.parametrize("module, run, own, other", STAGES)
def test_a_table_of_failed_patches_fails_both_stages(tmp_path, monkeypatch, module, run, own, other):
    with pytest.raises(SystemExit):
        run_stage(monkeypatch, module, run, tmp_path, [(0, "C", "NOSPECTRA"), (1, "T", "RRFAILED")])


@pytest.mark.parametrize("module, run, own, other", STAGES)
def test_a_stage_with_nothing_of_its_class_still_succeeds(tmp_path, monkeypatch, module, run, own, other):
    run_stage(monkeypatch, module, run, tmp_path, [(1, "T", other)])


def test_a_merge_that_writes_nothing_is_not_a_product(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        run_stage(monkeypatch, aps_ifu_ExGal, "ifu_ExGal", tmp_path, [(1, "T", "GALAXY")], merge_code=-1)
    assert json.loads((tmp_path / "x_ExGal_patches.json").read_text())["written"] == 0
