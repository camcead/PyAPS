"""The LSF / FWHM interpolator cache is shared by patches that run side by side: a reader never sees a partly written
file, and a damaged file is built again. Synthetic data only."""
import os
import pickle

import pytest

from PyAPS import aps_fwhm, aps_lsf


class Peek:
    """Reads the target file while the cache is being pickled, as a second process would."""

    def __init__(self, path, seen):
        self.path, self.seen = path, seen

    def __reduce__(self):
        self.seen.append(self.path.read_bytes() if self.path.exists() else None)
        return (str, ("done",))


class Broken:
    def __reduce__(self):
        raise RuntimeError("stopped while writing")


def test_target_is_old_or_complete(tmp_path):
    path = tmp_path / "A__B.dill"
    path.write_bytes(b"old")
    seen = []
    aps_lsf.atomic_pickle_dump([b"x" * 1_000_000, Peek(path, seen)], path)
    assert seen == [b"old"]
    with open(path, "rb") as f:
        assert aps_lsf.PICKLE_MODULE.load(f)[1] == "done"
    assert os.listdir(tmp_path) == [path.name]


def test_failed_write_keeps_the_old_file(tmp_path):
    path = tmp_path / "A__B.dill"
    path.write_bytes(b"old")
    with pytest.raises(RuntimeError):
        aps_lsf.atomic_pickle_dump([b"x" * 1_000_000, Broken()], path, pickle)
    assert path.read_bytes() == b"old"
    assert os.listdir(tmp_path) == [path.name]


def test_permissions_follow_the_umask(tmp_path):
    old = os.umask(0o002)
    try:
        path = tmp_path / "A.dill"
        aps_lsf.atomic_pickle_dump(1, path, pickle)
    finally:
        os.umask(old)
    assert path.stat().st_mode & 0o777 == 0o664


@pytest.mark.parametrize("cls", [aps_lsf.LSFInterpolator, aps_fwhm.FWHMInterpolator])
def test_saving_an_interpolator_never_exposes_a_partial_file(tmp_path, cls):
    path = tmp_path / "cache.dill"
    path.write_bytes(b"old")
    seen = []
    interpolator = cls()
    interpolator.peek = Peek(path, seen)
    interpolator.save(str(path))
    assert seen == [b"old"]
    assert os.listdir(tmp_path) == [path.name]


@pytest.mark.parametrize("damaged", [b"", b"\x00" * 4096, b"\x80\x04\x95"])
def test_damaged_lsf_cache_is_built_again(tmp_path, monkeypatch, damaged):
    monkeypatch.setattr(aps_lsf.LSFInterpolator, "create_from_files", lambda self, *a, **k: True)
    files = ["GREENH11_LIFU.fit", "REDH11_LIFU.fit"]
    path = tmp_path / os.path.basename(aps_lsf.get_output_pickle_path(files, str(tmp_path)))
    path.write_bytes(damaged)
    assert aps_lsf.run_lsf_analysis(files, pickle_dir=str(tmp_path)) is not None
    assert isinstance(aps_lsf.LSFInterpolator.load(str(path)), aps_lsf.LSFInterpolator)
    assert os.listdir(tmp_path) == [path.name]
