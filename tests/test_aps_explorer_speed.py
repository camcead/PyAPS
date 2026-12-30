"""
Tests of what makes the explorer fast: partial reads of the spectra, datasets shared between sessions, compact figures. The rule in
all of them is that the numbers on the page are those of the file, for the right target and the right person.
"""
import base64
import gc
import gzip
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

pytest.importorskip("dash")


# --------------------------------------------------------------------------- #
# Reading single spectra
# --------------------------------------------------------------------------- #

@pytest.fixture
def product(tmp_path):
    rng = np.random.default_rng(1)
    n, m = 7, 50
    curves = np.empty(n, dtype=object)
    for i in range(n):
        curves[i] = rng.normal(size=3 + i).astype(np.float32)
    columns = [
        fits.Column("APS_ID", "J", array=np.arange(n) * 3 + 1),
        fits.Column("TARGID", "12A", array=[f"target{i}" for i in range(n)]),
        fits.Column("FLUX", f"{m}E", unit="Jy", array=rng.normal(size=(n, m)).astype(np.float32)),
        fits.Column("MODEL", f"{3 * m}D", dim=f"({m},3)", array=rng.normal(size=(n, 3, m))),
        fits.Column("CURVE", "PE()", array=curves),
        fits.Column("COUNTS", f"{m}I", bzero=32768, array=rng.integers(0, 60000, size=(n, m)).astype(np.uint16)),
        fits.Column("GOOD", "4L", array=rng.integers(0, 2, size=(n, 4)).astype(bool)),
    ]
    path = tmp_path / "x_APS.fits"
    before = fits.BinTableHDU.from_columns([fits.Column("A", "17E", array=np.zeros((3, 17)))], name="OTHER")
    fits.HDUList([fits.PrimaryHDU(), before, fits.BinTableHDU.from_columns(columns, name="SPEC")]).writeto(path)
    return path


def test_single_cells_are_those_of_astropy(product):
    from PyAPS.aps_explorer_data import SpectrumTable

    table = SpectrumTable(product, "SPEC")
    with fits.open(product) as hdul:
        data = hdul["SPEC"].data
        assert len(table) == len(data) and table.columns.names == data.columns.names
        assert table.columns["FLUX"].unit == "Jy"
        for name in ("APS_ID", "FLUX", "MODEL", "CURVE", "COUNTS", "GOOD"):
            for row in range(len(data)):
                np.testing.assert_array_equal(table[name][row], data[name][row], err_msg=f"{name}[{row}]")
        assert list(table.TARGID) == list(data.TARGID)
        np.testing.assert_array_equal(table.FLUX[2, 5:9], data.FLUX[2, 5:9])
        np.testing.assert_array_equal(table.FLUX.rows([4, 0, 4]), data.FLUX[[4, 0, 4]])
        np.testing.assert_array_equal(np.asarray(table.MODEL), data.MODEL)
        np.testing.assert_array_equal(table.FLUX[-1], data.FLUX[-1])
    assert table.FLUX[0].dtype == np.float32 and table.FLUX[0].dtype.isnative
    with pytest.raises(IndexError):
        table.FLUX[7]
    with pytest.raises(KeyError):
        table["NOTHERE"]
    assert not hasattr(table, "NOTHERE")


def test_a_truncated_file_is_an_error_and_not_zeros(product):
    from PyAPS.aps_explorer_data import SpectrumTable

    table = SpectrumTable(product, "SPEC")
    with open(product, "r+b") as fh:
        fh.truncate(table._start + 10)
    with pytest.raises(OSError, match="open it again"):
        table.FLUX[3]


# --------------------------------------------------------------------------- #
# Datasets shared between sessions
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("how", ["over", "renamed"])
def test_a_file_written_over_is_an_error_and_not_the_spectra_of_another(tmp_path, how):
    from PyAPS import aps_explorer_data as d

    def write(path, value):
        spec = fits.BinTableHDU.from_columns([
            fits.Column("APS_ID", "J", array=np.arange(5)), fits.Column("FLUX", "4E", array=np.full((5, 4), value)),
            fits.Column("FLAG", "4L", array=np.full((5, 4), value > 1))], name="CLASS_SPEC")
        fits.HDUList([fits.PrimaryHDU(), spec]).writeto(path)

    path, new = tmp_path / "a.fits", tmp_path / "b.fits"
    write(path, 1), write(new, 3)
    table = d.SpectrumTable(path, "CLASS_SPEC")
    assert table.FLUX[2].tolist() == [1] * 4
    if how == "over":  # the same file, other content
        with open(path, "r+b") as f:
            f.write(new.read_bytes())
        with pytest.raises(d.FileChanged, match="a.fits has changed"):
            table.FLUX[2]
    else:  # another file under the same name: the open one still has the old spectra
        os.replace(new, path)
        assert table.FLUX[2].tolist() == [1] * 4
    with pytest.raises(d.FileChanged):  # a column that is read through the name of the file
        table["FLAG"]


def test_a_file_that_changes_while_it_is_loaded_is_not_used(tmp_path):
    from PyAPS import aps_explorer_data as d

    path = tmp_path / "a_APS.fits"
    path.write_bytes(b"1")

    def load(prefix):
        path.write_bytes(b"22")
        return "half old, half new"

    with pytest.raises(d.FileChanged):
        d.shared_product("mos", str(tmp_path / "a"), load)
    assert d.shared_product("mos", str(tmp_path / "a"), lambda p: "new").value == "new"


def test_a_dataset_is_loaded_once_and_freed_with_its_last_session():
    from PyAPS import aps_explorer_data as d

    loads = []

    def load():
        loads.append(1)
        time.sleep(0.05)
        return {"x": np.zeros(3)}

    held = [None] * 6
    threads = [threading.Thread(target=lambda i=i: held.__setitem__(i, d.shared(("t", "one"), load))) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(loads) == 1 and len({id(h.value) for h in held}) == 1
    assert d.shared(("t", "two"), load).value is not held[0].value
    held.clear()
    gc.collect()
    assert ("t", "one") not in d._datasets
    d.shared(("t", "one"), load)
    assert len(loads) == 3


def test_a_failed_load_is_not_remembered():
    from PyAPS import aps_explorer_data as d

    def broken():
        raise ValueError("no")

    with pytest.raises(ValueError):
        d.shared(("t", "broken"), broken)
    assert d.shared(("t", "broken"), lambda: 5).value == 5


def test_a_rewritten_file_is_another_dataset(tmp_path):
    from PyAPS import aps_explorer_data as d

    path = tmp_path / "a_APS.fits"
    path.write_bytes(b"1")
    first = d.shared_product("ifu", str(tmp_path / "a"), lambda p: object())
    assert d.shared_product("ifu", str(tmp_path / "a"), lambda p: object()) is first
    assert d.shared_product("mos", str(tmp_path / "a"), lambda p: object()) is not first
    path.write_bytes(b"22")
    assert d.shared_product("ifu", str(tmp_path / "a"), lambda p: object()) is not first
    with pytest.raises(FileNotFoundError):
        d.shared_product("ifu", str(tmp_path / "b"), lambda p: object())


def test_values_outside_the_bin_table_are_empty_and_not_those_of_another_bin():
    from PyAPS.aps_IFUviewer import _not_fitted, _to_spaxels

    by_bin = np.array([[1.0], [2.0]])
    out = _to_spaxels(by_bin, np.array([1, -1, 0]))
    np.testing.assert_array_equal(out[:, 0], [2.0, np.nan, 1.0])
    # GOODPIX_* holds sample numbers filled up with -1, not a mask
    np.testing.assert_array_equal(_not_fitted(np.array([1, 2, -1, -1]), 4), [True, False, False, True])


# --------------------------------------------------------------------------- #
# Browser sessions and tabs
# --------------------------------------------------------------------------- #

@pytest.fixture
def sessions():
    from PyAPS import aps_explorer_session as sess
    sess._sessions.clear()
    yield sess
    sess._sessions.clear()


def _bind(sess, sid, tab=None):
    bundle, sid, token = sess.bind_request(sid, tab)
    sess.unbind_request(token)
    return bundle, sid


def test_two_tabs_have_a_dataset_each(sessions):
    first, sid = _bind(sessions, None)
    a, sid_a = _bind(sessions, sid, "tab-aaaaaaaa")
    b, sid_b = _bind(sessions, sid, "tab-bbbbbbbb")
    assert sid_a == sid_b == sid
    assert a is not b
    assert _bind(sessions, sid, "tab-aaaaaaaa")[0] is a


def test_a_session_id_from_outside_is_never_accepted(sessions):
    """Else somebody could give a victim a link with a chosen id and look over the shoulder of the session."""
    chosen = "a" * 32
    _, sid = _bind(sessions, chosen)
    assert sid != chosen


def test_the_number_of_tabs_is_limited(sessions):
    _, sid = _bind(sessions, None)
    for i in range(3 * sessions._MAX_ENTRIES):
        _bind(sessions, sid, f"tab-{i:08d}")
    assert len(sessions.bundles_of(sid)) <= sessions._MAX_ENTRIES + 1


class _Data:
    def __init__(self, gigabytes):
        self.size, self.value = gigabytes * 1e9, {}


def _open(sessions, sid, tab, dataset):
    bundle, sid = _bind(sessions, sid, f"tab-{tab:08d}")
    sessions.hold(bundle, dataset)
    return bundle


def test_one_person_cannot_fill_the_memory(sessions, monkeypatch):
    monkeypatch.setattr(sessions, "MAX_BYTES", 8e9)
    _, sid = _bind(sessions, None)
    _, other = _bind(sessions, None)
    colleague = _open(sessions, other, 0, _Data(7))
    tabs = [_open(sessions, sid, i, _Data(3.5)) for i in range(4)]
    assert ["_held" in b.slots for b in tabs] == [False, False, True, True]
    assert "closed" in tabs[0].slots["_closed"] and set(tabs[0].slots) <= {"_closed", "log"}  # nothing of the data is left
    assert "_held" in colleague.slots
    huge = _open(sessions, sid, 9, _Data(20))  # one that is too large alone still opens, and only it stays
    assert "_held" in huge.slots and not any("_held" in b.slots for b in tabs)
    again = _open(sessions, sid, 0, _Data(1))
    assert "_closed" not in again.slots and "_held" not in huge.slots


def test_the_same_dataset_in_several_tabs_counts_once(sessions, monkeypatch):
    monkeypatch.setattr(sessions, "MAX_BYTES", 8e9)
    _, sid = _bind(sessions, None)
    same = _Data(5)
    tabs = [_open(sessions, sid, i, same) for i in range(4)]
    assert all("_held" in b.slots for b in tabs)


def test_many_small_datasets_and_tabs_that_go_on_asking(sessions):
    """Open pages ask for the log all the time. A page whose dataset was closed must not push out the others by that."""
    _, sid = _bind(sessions, None)
    n = sessions.MAX_TABS + 3
    tabs = [_open(sessions, sid, i, _Data(0.01)) for i in range(n)]
    for _ in range(3):
        for i in range(n):
            assert _bind(sessions, sid, f"tab-{i:08d}")[0] is tabs[i]
    assert ["_held" in b.slots for b in tabs] == [False] * 3 + [True] * sessions.MAX_TABS


@pytest.fixture
def server(sessions, monkeypatch):
    """A server with 30 GB whose datasets are only numbers. `open(person, tab, name, size)` is a load that takes twice the size."""
    from PyAPS import aps_explorer_data as data

    monkeypatch.setattr(data, "used_memory", lambda: 0)
    monkeypatch.setattr(sessions, "SERVER_BYTES", 30e9)
    monkeypatch.setattr(sessions, "_WAIT_SECONDS", 0)
    monkeypatch.setattr(data, "memory_of", lambda value: value["size"])
    data._datasets.clear()
    sids = {}

    def open_(person, tab, name, size, during=lambda: None):
        bundle, sids[person], token = sessions.bind_request(sids.get(person), f"tab-{tab:08d}")
        try:
            before = bundle.slots.pop("_held", None)
            dataset = data.shared(name, lambda: during() or {"size": size * 1e9}, 2 * size * 1e9)
            del before
            sessions.hold(bundle, dataset)
        finally:
            sessions.unbind_request(token)
        return bundle

    sessions.open = open_
    yield sessions
    del sessions.open
    data._datasets.clear()


def _is_open(bundle):
    return "_held" in bundle.slots


def _unused(bundle, seconds, hidden=False, silent=0):
    bundle.note_use(seconds, hidden)
    bundle.last_accessed -= silent
    bundle.last_used -= silent


def test_a_full_server_takes_datasets_out_of_sight_first_and_then_the_least_recently_used(server):
    pages = [server.open(f"p{i}", 0, f"d{i}", 4) for i in range(5)]  # 22.5 GB; the next one needs 8
    _unused(pages[0], 3000)  # in sight, not used for long
    _unused(pages[1], 500, hidden=True)
    _unused(pages[2], 600)
    _unused(pages[3], 100, silent=300)  # closed without a word
    _unused(pages[4], 5)
    order = []
    for i in range(4):
        _unused(server.open(f"new{i}", 0, f"n{i}", 4), 0)
        order += [k for k, b in enumerate(pages) if not _is_open(b) and k not in order]
    assert order == [1, 3, 0, 2]
    assert "not in use" in pages[1].slots["_closed"] and set(pages[1].slots) <= {"_closed", "log"}


def test_a_dataset_somebody_works_with_is_never_closed_for_another_person(server):
    from PyAPS.aps_explorer_data import ServerFull

    pages = [server.open(f"p{i}", 0, f"d{i}", 4) for i in range(5)]
    loaded = []
    with pytest.raises(ServerFull, match="in a few minutes"):
        server.open("late", 0, "one more", 4, during=lambda: loaded.append(1))
    assert not loaded and all(_is_open(b) for b in pages)
    _unused(pages[2], 200)
    assert _is_open(server.open("late", 0, "one more", 4)) and [_is_open(b) for b in pages] == [True, True, False, True, True]


def test_a_page_in_a_background_tab_has_the_two_minutes_too(server):
    """Going back for the next link, or comparing two datasets in two tabs, hides a page somebody is working with."""
    from PyAPS.aps_explorer_data import ServerFull

    pages = [server.open(f"p{i}", 0, f"d{i}", 4) for i in range(5)]
    _unused(pages[1], 5, hidden=True)
    with pytest.raises(ServerFull):
        server.open("late", 0, "one more", 4)
    assert all(_is_open(b) for b in pages)
    _unused(pages[1], 130, hidden=True)
    server.open("late", 0, "one more", 4)
    assert [_is_open(b) for b in pages] == [True, False, True, True, True]


@pytest.fixture
def measured(server, monkeypatch):
    """What the system says: `extra` that nobody counted, the datasets, and what the running loads have taken by now."""
    from PyAPS import aps_explorer_data as data

    now = {"extra": 0, "loads": 0}
    monkeypatch.setattr(data, "used_memory", lambda: now["extra"] + now["loads"] + data.held_bytes())
    return now


def test_a_load_that_just_started_is_added_to_the_measured_memory(server, measured):
    """15 GB that nobody counted, and a load that will take 10: another one of 8 does not fit, although neither is seen yet."""
    from PyAPS.aps_explorer_data import ServerFull

    measured["extra"] = 15e9
    refused = []

    def during():
        with pytest.raises(ServerFull):
            server.open("b", 0, "second", 4)
        refused.append(1)

    server.open("a", 0, "first", 5, during)
    assert refused and _is_open(server.open("b", 0, "second", 4))


def test_no_page_is_closed_because_a_load_is_counted_twice(server, measured):
    """Half through a load its memory is in the measured number and still promised. The next load waits for that, and closes nothing."""
    from PyAPS.aps_explorer_data import ServerFull

    idle = server.open("idle", 0, "d", 3)
    _unused(idle, 1000)

    def during():
        measured["loads"] = 10e9
        with pytest.raises(ServerFull):
            server.open("b", 0, "second", 4)
        measured["loads"] = 0

    server.open("a", 0, "first", 5, during)
    assert _is_open(idle) and _is_open(server.open("b", 0, "second", 4)) and _is_open(idle)


def test_closing_stops_when_it_does_not_help(server, monkeypatch):
    """The memory does not fall after a dataset was closed: the others are left alone."""
    from PyAPS import aps_explorer_data as data

    pages = [server.open(f"p{i}", 0, f"d{i}", 2) for i in range(5)]
    for i, b in enumerate(pages):
        _unused(b, 1000 - i)
    monkeypatch.setattr(data, "used_memory", lambda: 27e9)
    with pytest.raises(data.ServerFull):
        server.open("late", 0, "one more", 2)
    assert [_is_open(b) for b in pages] == [False, True, True, True, True]


def test_closing_goes_on_when_it_helps_a_little_less_than_expected(server, measured, monkeypatch):
    from PyAPS import aps_explorer_data as data

    pages = [server.open(f"p{i}", 0, f"d{i}", 2) for i in range(5)]
    for i, b in enumerate(pages):
        _unused(b, 1000 - i)
    monkeypatch.setattr(data, "used_memory", lambda: 18.5e9 + 0.9 * data.held_bytes())  # 27.5; 4 GB are needed
    assert _is_open(server.open("late", 0, "one more", 2))
    assert [_is_open(b) for b in pages] == [False, True, True, True, True]
    monkeypatch.setattr(data, "used_memory", lambda: 20.9e9 + 0.9 * data.held_bytes())  # 1.9 too much, one gives 1.8
    server.open("later", 0, "another", 1)
    assert [_is_open(b) for b in pages] == [False, False, False, True, True]


def test_nothing_is_closed_when_that_would_not_be_enough(server):
    from PyAPS.aps_explorer_data import ServerFull

    pages = [server.open(f"p{i}", 0, f"d{i}", 4) for i in range(5)]
    _unused(pages[0], 500)
    with pytest.raises(ServerFull, match="in a few minutes"):
        server.open("late", 0, "large", 10)
    with pytest.raises(ServerFull, match="more than this server has"):
        server.open("late", 0, "larger", 15)
    assert all(_is_open(b) for b in pages)


def test_a_dataset_that_is_open_already_needs_no_room(server):
    pages = [server.open(f"p{i}", 0, f"d{i}", 4) for i in range(5)]
    again = server.open("late", 0, "d3", 4)
    assert again.slots["_held"][1] is pages[3].slots["_held"][1] and all(_is_open(b) for b in pages)


def test_a_dataset_is_in_use_if_one_of_its_pages_is(server):
    pages = [server.open(f"p{i}", 0, "same" if i < 2 else f"d{i}", 6) for i in range(4)]  # 20.3 GB
    _unused(pages[0], 5000, hidden=True)
    _unused(pages[2], 300)
    server.open("late", 0, "one more", 6)
    assert [_is_open(b) for b in pages] == [True, True, False, True]


def test_one_person_who_opens_many_does_not_push_out_the_others(server):
    others = [server.open(f"p{i}", 0, f"d{i}", 4) for i in range(3)]
    for b in others:
        _unused(b, 1000, hidden=True)
    mine = [server.open("me", i, f"m{i}", 4) for i in range(4)]
    assert all(_is_open(b) for b in others) and [_is_open(b) for b in mine] == [False, False, True, True]


def test_loads_at_the_same_time_do_not_add_up_to_too_much(server, monkeypatch):
    """Five persons click at once: each load alone would fit."""
    monkeypatch.setattr(server, "_WAIT_SECONDS", 20)
    running, highest, failed = [0], [0], []
    lock = threading.Lock()

    def during():
        with lock:
            running[0] += 1
            highest[0] = max(highest[0], running[0])
        time.sleep(0.2)
        with lock:
            running[0] -= 1

    def person(i):
        try:
            server.open(f"p{i}", 0, f"d{i}", 5, during)
        except Exception as e:
            failed.append(e)

    threads = [threading.Thread(target=person, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not failed and highest[0] == 2 and not server._loads


def test_memory_that_nobody_counted_is_seen(server, monkeypatch):
    from PyAPS import aps_explorer_data as data

    monkeypatch.setattr(data, "used_memory", lambda: 25e9)
    with pytest.raises(data.ServerFull):
        server.open("a", 0, "d", 4)


def test_a_failed_load_gives_its_room_back(server):
    for _ in range(5):
        with pytest.raises(ZeroDivisionError):
            server.open("a", 0, "d", 10, during=lambda: 1 / 0)
    assert not server._loads


def test_no_limit_for_one_user_on_the_own_machine(server):
    with server.room_for(1e15):
        assert not server._loads


def test_the_limit_of_the_container_is_found(tmp_path):
    from PyAPS.aps_explorer_data import memory_limit, used_memory

    def limit(groups, files):
        root = tmp_path / str(len(list(tmp_path.iterdir())))
        root.mkdir()
        (root / "groups").write_text(groups)
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        return memory_limit(str(root), str(root / "groups"))

    machine = limit("0::/\n", {})
    assert machine > 1e8
    assert limit("0::/\n", {"memory.max": "max\n"}) == machine
    assert limit("0::/\n", {"memory.max": "3000000\n"}) == 3000000
    assert limit("0::/a/b\n", {"a/memory.max": "2000000\n", "a/b/memory.max": "max\n"}) == 2000000
    assert limit("5:cpu,memory:/x\n4:pids:/y\n", {"memory/x/memory.limit_in_bytes": "4000000\n", "memory/memory.limit_in_bytes": "9223372036854771712\n"}) == 4000000
    assert limit("5:memory:/host/path\n", {"memory/memory.limit_in_bytes": "5000000\n"}) == 5000000
    assert used_memory() > 1e7


def test_a_full_server_is_explained_and_the_shown_dataset_stays(monkeypatch):
    from PyAPS import aps_explorer as ex

    bundle = ex._sess.SessionBundle()
    bundle.slots["l1"] = "still there"
    out = ex._reload_failed(bundle, ex.ServerFull("no room now"))
    assert "no room now" in str(out[-1]) and bundle.slots["l1"] == "still there"


def test_the_page_says_whether_it_is_used(sessions):
    bundle, _ = _bind(sessions, None, "tab-aaaaaaaa")
    now = time.time()
    for idle, hidden, seconds in (("90", "1", 90), (None, None, 0), ("nonsense", None, 0), ("-5", None, 0), ("nan", None, 0)):
        bundle.note_use(idle, hidden)
        assert abs(now - seconds - bundle.last_used) < 5 and bundle.hidden is bool(hidden)


def test_the_page_is_told_that_its_dataset_was_closed(monkeypatch):
    from PyAPS import aps_explorer as ex

    told = []
    monkeypatch.setattr(ex, "set_props", lambda name, props: told.append((name, props)))
    ex.update_log_panel(0)
    assert not told
    monkeypatch.setitem(ex._sess.current_bundle().slots, "_closed", "why")
    ex.update_log_panel(0)
    assert told == [("session-closed", {"data": "why"})]


def test_the_size_of_a_dataset():
    from PyAPS.aps_explorer_data import memory_of

    class Holder:
        pass

    class Slots:
        __slots__ = ("x", "y")

    flux = np.zeros(1000)
    a, b = Holder(), Slots()
    a.flux, a.view, a.self, a.text = flux, flux[::2], a, "text"
    b.x = [np.zeros(10, np.float32), {"k": np.ma.masked_array(np.zeros(4), mask=[0, 1, 0, 1])}]
    boxed = np.empty(1, dtype=object)
    boxed[0] = np.zeros(5)
    assert memory_of([a, b, flux, boxed]) == 8000 + 40 + 32 + 4 + 8 + 40


# --------------------------------------------------------------------------- #
# Web server
# --------------------------------------------------------------------------- #

@pytest.fixture
def client():
    from PyAPS import aps_explorer as ex
    return ex.app.server.test_client()


def test_scripts_are_kept_by_the_browser_and_data_never(client):
    from PyAPS import aps_explorer as ex

    page = client.get("/")
    assert page.headers["Cache-Control"].startswith("no-store")
    layout = client.get("/_dash-layout", headers={"Accept-Encoding": "gzip"})
    assert layout.headers["Cache-Control"].startswith("no-store")
    logo = client.get(ex._WEAVE_LOGO_URI)
    assert "max-age=31536000" in logo.headers["Cache-Control"]


def test_invented_addresses_do_not_fill_the_memory(client):
    """Anybody can ask for a script with any mark behind it, without signing in."""
    from PyAPS import aps_explorer_web as web

    client.get("/assets/explorer_ui.js?v=0", headers={"Accept-Encoding": "gzip"})
    before = len(web._packed)
    for i in range(50):
        for address in (f"/assets/explorer_ui.js?v={i}", f"/assets/explorer_ui.js?m={i}&x={i}",
                        f"/_dash-component-suites/dash/dcc/dash_core_components.v{i}m{i}.js"):
            assert client.get(address, headers={"Accept-Encoding": "gzip"}).headers["Content-Encoding"] == "gzip"
    assert len(web._packed) <= before + 1


def test_answers_are_compressed_only_when_asked(client):
    plain = client.get("/_dash-layout")
    packed = client.get("/_dash-layout", headers={"Accept-Encoding": "gzip"})
    assert "Content-Encoding" not in plain.headers and packed.headers["Content-Encoding"] == "gzip"
    assert "Accept-Encoding" in packed.headers["Vary"]
    assert len(packed.data) < len(plain.data) / 3
    assert len(gzip.decompress(packed.data)) == pytest.approx(len(plain.data), rel=0.02)


@pytest.mark.parametrize("path", ["/etc/passwd", "/_static/logo/../aps_explorer.py", "/_static/logo/..%2F..%2Faps_explorer.py", "/nothing"])
def test_unknown_addresses_are_not_found(client, path):
    assert client.get(path).status_code == 404


def test_the_web_service_lists_no_directories(monkeypatch):
    from dash.exceptions import PreventUpdate
    from PyAPS import aps_explorer as ex

    state = {"open": True, "cwd": "/", "mode": "file"}
    for multi, listed in ((False, True), (True, False)):
        monkeypatch.setattr(ex._sess, "MULTI_SESSION", multi)
        try:
            shown = str(ex.render_path_browser_listing(state))
        except PreventUpdate:
            shown = ""
        assert ("etc" in shown) is listed


def _handoff(monkeypatch, claims):
    """Open a weaveOR link in a new session; (answer of the page, bundle)."""
    from PyAPS import aps_explorer as ex

    monkeypatch.setattr(ex._auth, "verify_token", lambda token: claims)
    bundle = ex._sess.SessionBundle()
    token = ex._sess._current_bundle.set(bundle)
    try:
        with ex.app.server.test_request_context("/"):
            return ex.handle_url_handoff("?token=x", 0), bundle
    finally:
        ex._sess._current_bundle.reset(token)


def test_an_exposure_of_other_surveys_is_not_even_loaded(monkeypatch, tmp_path):
    from PyAPS import aps_explorer as ex

    infile = tmp_path / "single_1.fit"
    infile.touch()
    loaded = []
    monkeypatch.setattr(ex._auth, "REQUIRE_WEAVEOR_AUTH", True)
    monkeypatch.setattr(ex, "_load_l1", lambda args: loaded.append(args) or 1)
    monkeypatch.setattr(ex, "l1_fileinfo", lambda *a, **k: {"srvys": ["SURVEYA", "SURVEYB"]})
    claims = {"user": "u", "kind": "l1", "infiles": [str(infile)], "allowed_surveys": ["SURVEYC"]}
    answer, bundle = _handoff(monkeypatch, claims)
    assert not loaded and ex._auth._AUTH_SLOT not in bundle.slots
    assert "handoff-error" in str(answer) and str(tmp_path) not in str(answer)
    # an exposure shared by two surveys opens for the members of either, as in weaveOR
    for n, person in enumerate((["SURVEYA"], ["SURVEYB"], ["SURVEYA", "SURVEYB"]), 1):
        _, bundle = _handoff(monkeypatch, {**claims, "allowed_surveys": person})
        assert len(loaded) == n and ex._auth._AUTH_SLOT in bundle.slots


def _l2_file(folder, codes, table="CLASS_TABLE", column="TARGSRVY"):
    from astropy.io import fits

    columns = [fits.Column("APS_ID", "J", array=np.arange(len(codes))),
               fits.Column(column, "36A", dim="(12,3)", array=np.array(codes, dtype="U12"))]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(columns, name=table)]).writeto(folder / "x_APS.fits")


@pytest.mark.parametrize("codes, person, opens", [
    ([["SURVEYA"] * 3, [""] * 3], ["SURVEYA"], True),
    ([["SURVEYA"] * 3, ["SURVEYB"] * 3, [""] * 3], ["SURVEYB"], True),  # shared exposure: one of its surveys is enough
    ([["SURVEYA"] * 3, ["SURVEYB"] * 3], ["SURVEYC"], False),
    ([["SURVEYA"] * 3], [], False),
    ([[""] * 3, [""] * 3], ["SURVEYA", ""], False),  # no survey at all
])
def test_an_l2_mos_file_is_checked_before_it_is_loaded(monkeypatch, tmp_path, codes, person, opens):
    from PyAPS import aps_explorer as ex

    _l2_file(tmp_path, codes)
    loaded = []
    monkeypatch.setattr(ex._auth, "REQUIRE_WEAVEOR_AUTH", True)
    monkeypatch.setattr(ex, "aps_file_info", lambda path: {"schema": "mos"})
    monkeypatch.setattr(ex, "_route_and_load_l2", lambda *a: loaded.append(a) or 1)
    claims = {"user": "u", "kind": "l2", "outpath": str(tmp_path), "headname": "x", "allowed_surveys": person}
    answer, bundle = _handoff(monkeypatch, claims)
    assert (len(loaded) == 1) is opens and (ex._auth._AUTH_SLOT in bundle.slots) is opens
    assert ("handoff-error" in str(answer)) is not opens and str(tmp_path) not in str(answer)


def _in_session(monkeypatch, bundle, call, *args, **kw):
    from PyAPS import aps_explorer as ex

    token = ex._sess._current_bundle.set(bundle)
    try:
        with ex.app.server.test_request_context("/"):
            return call(*args, **kw)
    finally:
        ex._sess._current_bundle.reset(token)


@pytest.mark.parametrize("now, opens", [("SURVEYB", False), ("SURVEYA", True)])
def test_a_reload_looks_at_the_surveys_again(monkeypatch, tmp_path, now, opens):
    """The name of the file is allowed; what is in it now may be another product."""
    from PyAPS import aps_explorer as ex

    _l2_file(tmp_path, [["SURVEYA"] * 3])
    loaded = []
    monkeypatch.setattr(ex._auth, "REQUIRE_WEAVEOR_AUTH", True)
    monkeypatch.setattr(ex, "aps_file_info", lambda path: {"schema": "mos"})
    monkeypatch.setattr(ex, "_route_and_load_l2", lambda *a: loaded.append(a) or 1)
    claims = {"user": "u", "kind": "l2", "outpath": str(tmp_path), "headname": "x", "allowed_surveys": ["SURVEYA"]}
    _, bundle = _handoff(monkeypatch, claims)
    assert len(loaded) == 1
    (tmp_path / "x_APS.fits").unlink()
    _l2_file(tmp_path, [[now] * 3])
    answer = _in_session(monkeypatch, bundle, ex.handle_l2_load, 1, None, None, None, 1)
    assert (len(loaded) == 2) is opens and (ex._auth._AUTH_SLOT in bundle.slots) is opens
    assert ("not authorized" in str(answer)) is not opens


def test_a_file_exchanged_between_check_and_load_is_not_shown(monkeypatch, tmp_path):
    from PyAPS import aps_explorer as ex

    _l2_file(tmp_path, [["SURVEYA"] * 3])
    monkeypatch.setattr(ex._auth, "REQUIRE_WEAVEOR_AUTH", True)
    monkeypatch.setattr(ex, "aps_file_info", lambda path: {"schema": "mos"})

    def load(*_):
        (tmp_path / "x_APS.fits").unlink()
        _l2_file(tmp_path, [["SURVEYB"] * 3])
        ex._sess.current_bundle().slots["mos"] = "the other survey"
        return 1

    monkeypatch.setattr(ex, "_route_and_load_l2", load)
    claims = {"user": "u", "kind": "l2", "outpath": str(tmp_path), "headname": "x", "allowed_surveys": ["SURVEYA"]}
    answer, bundle = _handoff(monkeypatch, claims)
    assert "has changed" in str(answer) and "mos" not in bundle.slots


def test_a_cube_is_not_kept_with_a_dataset_it_is_not_of(monkeypatch):
    """The tab gets another dataset while the cube of the first one is worked out."""
    from PyAPS import aps_explorer as ex

    bundle, a, b = ex._sess.SessionBundle(), _Data(1), _Data(1)
    monkeypatch.setattr(ex, "_flux_cube_data", lambda: (0, 0, 0, 0, 0, 0.1, "circle"))
    ex._sess.hold(bundle, a)
    monkeypatch.setattr(ex, "reduce_cube", lambda *args, **kw: "cube of a")
    assert _in_session(monkeypatch, bundle, ex._binned_cube, 50)[0] == "cube of a"
    assert a.value["_cubes"][50][0] == "cube of a"

    def slow(*args, **kw):
        ex._sess.hold(bundle, b)
        return "cube of a"

    monkeypatch.setattr(ex, "reduce_cube", slow)
    _in_session(monkeypatch, bundle, ex._binned_cube, 20)
    assert not a.value["_cubes"].get(20) and not b.value.get("_cubes")


def test_l1_values_are_kept_with_the_dataset_they_are_of(monkeypatch):
    from PyAPS import aps_l1_preview as l1

    st, a, b = l1.AppState(), _Data(1), _Data(1)
    a.value.update(targs="a", derived={})
    b.value.update(targs="b", derived={})
    st._dataset, st.targs, st.derived = a, "a", a.value["derived"]

    def slow(targs, color_by):
        st._dataset, st.targs, st.derived = b, "b", b.value["derived"]
        return np.array([ord(targs)])

    monkeypatch.setattr(l1, "_target_values", slow)
    l1._color_by_values(st, "flux")
    assert not b.value["derived"] and a.value["derived"]["flux"] == ord("a")


def test_l2_files_without_the_survey_column(monkeypatch, tmp_path):
    from PyAPS import aps_explorer as ex

    _l2_file(tmp_path, [["A"] * 3], column="OTHER")
    monkeypatch.setattr(ex, "aps_file_info", lambda path: {"schema": "mos"})
    assert ex._l2_surveys(tmp_path, "x") == []  # refused
    monkeypatch.setattr(ex, "aps_file_info", lambda path: {"schema": "ifu_exgal"})
    assert ex._l2_surveys(tmp_path, "x") is None  # IFU products never have one: left to weaveOR


def test_every_l1_file_of_a_link_needs_a_survey(monkeypatch, tmp_path):
    from PyAPS import aps_explorer as ex

    a, b = str(tmp_path / "a.fit"), str(tmp_path / "b.fit")
    (tmp_path / "a.fit").touch(), (tmp_path / "b.fit").touch()
    loaded, surveys = [], {a: ["SURVEYA"], b: []}
    monkeypatch.setattr(ex._auth, "REQUIRE_WEAVEOR_AUTH", True)
    monkeypatch.setattr(ex, "_load_l1", lambda args: loaded.append(args) or 1)
    monkeypatch.setattr(ex, "l1_fileinfo", lambda files, **k: {"srvys": [s for f in files for s in surveys[f]]})
    claims = {"user": "u", "kind": "l1", "infiles": [a, b], "allowed_surveys": ["SURVEYA"]}
    assert "No survey" in str(_handoff(monkeypatch, claims)[0]) and not loaded
    surveys[b] = ["SURVEYA"]
    _handoff(monkeypatch, claims)
    assert len(loaded) == 1


# --------------------------------------------------------------------------- #
# Figures as they are sent
# --------------------------------------------------------------------------- #

def _unpacked(figure):
    sent = [np.frombuffer(base64.b64decode(a["bdata"]), dtype="<" + a["dtype"]) for a in figure["layout"]["meta"]["pyaps"]]
    return [(sent[t["x"]["pyaps"]], sent[t["y"]["pyaps"]]) for t in figure["data"]]


def _spectrum(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    wave = np.linspace(4000.0, 9000.0, n)
    return wave, 100 + rng.normal(scale=5, size=n)


def _figure(wave, flux, model, **kw):
    from PyAPS.apsPlot.spectra import spectrum_overlay_figure
    return spectrum_overlay_figure(["R"], {"R": wave}, {"R": flux}, {"R": model}, **kw)


def test_a_live_figure_has_every_sample():
    from PyAPS.apsPlot.live import live_figure

    wave, flux = _spectrum()
    model = np.full_like(flux, 100.0)
    fig = _figure(wave, flux, [model, model + 1], ivar={"R": np.ones_like(flux)})
    live = live_figure(fig)
    assert len(live["data"]) == len(fig.data)
    for (x, y), trace in zip(_unpacked(live), fig.data):
        np.testing.assert_array_equal(x, trace.x)
        np.testing.assert_allclose(y, trace.y, rtol=1e-6)
    # wavelengths, flux and ivar are in it once although both ranks show them
    assert len(live["layout"]["meta"]["pyaps"]) == 5
    assert fig.layout.width == 1100 and "width" not in live["layout"]  # the figure of the pipeline is untouched
    linked = {k: v.get("matches") for k, v in live["layout"].items() if k.startswith("xaxis")}
    assert set(linked.values()) == {None, "x"}


def test_gaps_are_empty_but_single_zeros_are_data():
    from PyAPS.apsPlot.live import live_figure

    wave, flux = _spectrum()
    flux[2000:2100] = 0.0
    flux[50] = 0.0
    live = live_figure(_figure(wave, flux, np.where(np.arange(len(flux)) < 2050, 0.0, 100.0)))
    (_, y), (_, model) = _unpacked(live)
    assert np.isnan(y[2000:2100]).all() and np.isfinite(np.delete(y, np.arange(2000, 2100))).all() and y[50] == 0
    assert np.isnan(model[2000:2050]).all() and (model[2050:2100] == 100).all()  # a model in the gap is still shown
    lo, hi = live["layout"]["yaxis"]["range"]
    assert lo > 50  # zeros of the gap do not count for the range


def test_the_flux_range_shows_lines_but_not_every_spike():
    from PyAPS.apsPlot.live import flux_range

    wave, flux = _spectrum()
    lo, hi = flux_range(flux)
    assert 80 < lo < 100 < hi < 120
    line = flux + 60 * np.exp(-0.5 * ((np.arange(len(flux)) - 3000) / 4.0) ** 2)
    assert flux_range(line)[1] > line.max() - 5
    spike = flux.copy()
    spike[3000] = 1e5
    assert flux_range(spike)[1] == pytest.approx(hi, rel=0.02)
    noisy = flux.copy()
    noisy[:300] += np.random.default_rng(3).normal(scale=2000, size=300)
    assert flux_range(noisy)[1] < 5 * hi
    assert flux_range(np.full(10, np.nan)) is None
    assert flux_range(np.ones(5000)) == (1.0, 1.0)


def test_masks_of_a_panel_become_one_shape_at_the_same_places():
    from PyAPS.apsPlot.live import live_figure

    wave, flux = _spectrum()
    mask = np.zeros(len(wave), dtype=bool)
    mask[[10, 11, 12, 500, 501, 900]] = True
    fig = _figure(wave, flux, flux, mask={"R": mask})
    boxes = [(s.x0, s.x1) for s in fig.layout.shapes]
    shapes = live_figure(fig)["layout"]["shapes"]
    assert len(boxes) == 3 and len(shapes) == 1
    corners = [part.split("L") for part in shapes[0]["path"].strip("Z").split("Z")]
    sent = [(float(c[0].strip("M").split(",")[0]), float(c[1].split(",")[0])) for c in corners]
    np.testing.assert_allclose(sent, boxes, rtol=1e-7)


def test_background_fwhm_curves_follow_the_full_ones():
    from PyAPS.apsPlot.fwhm import _cloud

    wave = np.linspace(4000, 9000, 5000)
    curves = [np.clip(2 + 0.3 * np.sin(wave / 500 + k) + 0.1 * k, 1.9, None) for k in range(5)]
    x, y, drawn, distinct = _cloud(wave, curves + curves[:2], 1000)
    assert drawn == distinct == 5
    ends = np.flatnonzero(np.isnan(y))
    span = max(c.max() for c in curves) - min(c.min() for c in curves)
    for k, end in enumerate(ends):
        start = ends[k - 1] + 1 if k else 0
        assert np.abs(np.interp(wave, x[start:end], y[start:end]) - curves[k]).max() < 0.01 * span


# --------------------------------------------------------------------------- #
# Maps and the cube
# --------------------------------------------------------------------------- #

def _bins_at(fig, x, y):
    trace = fig.data[0]
    return trace.customdata[round((y - trace.y0) / trace.dy), round((x - trace.x0) / trace.dx)]


@pytest.mark.parametrize("dithered", [False, True])
def test_every_spaxel_of_a_map_is_at_its_place(dithered):
    from PyAPS.apsPlot.spaxel_map import NO_BIN, spaxel_map_figure

    x, y = (g.ravel() for g in np.meshgrid(np.arange(-3.0, 4.0), np.arange(-2.0, 3.0)))
    if dithered:
        x = np.where(y % 2 == 0, x + 1 / 3, x)
    bins = np.arange(len(x)) + 100
    value = bins * 1.5
    value[4] = np.nan
    fig = spaxel_map_figure(x, y, value, bins, size=1.0, vmin=0, vmax=300)
    trace = fig.data[0]
    for i in range(len(x)):
        assert _bins_at(fig, x[i], y[i]) == bins[i]
        z = trace.z[round((y[i] - trace.y0) / trace.dy), round((x[i] - trace.x0) / trace.dx)]
        assert np.isnan(z) if i == 4 else z == pytest.approx(value[i])
    if not dithered:
        assert trace.z.shape == (5, 7) and NO_BIN not in trace.customdata
    assert (trace.zmin, trace.zmax) == (0, 300)


def test_a_stretched_map_keeps_the_real_values():
    from PyAPS.apsPlot.spaxel_map import spaxel_map_figure

    x = np.arange(5.0)
    fig = spaxel_map_figure(np.tile(x, 2), np.repeat([0.0, 1.0], 5), np.arange(10.0), np.arange(10), scale="log", vmin=0, vmax=9)
    trace = fig.data[0]
    assert (trace.zmin, trace.zmax) == (0, 1) and trace.text[1, 4] == 9 and "%{text" in trace.hovertemplate
    assert float(trace.colorbar.ticktext[-1]) == 9.0


def test_velocity_maps_are_white_at_zero():
    from PyAPS.apsPlot.style import auto_range

    v = np.concatenate([np.linspace(-20, 60, 500), [np.nan]])
    lo, hi = auto_range(v, colorscale="RdBu_r")
    assert lo == -hi and hi > 55
    assert auto_range(v, vmin=-10, vmax=30, colorscale="RdBu_r") == (-10, 30)  # the user's own limits stay as they are
    assert auto_range(v, colorscale="Viridis")[0] == pytest.approx(-20, abs=2)


def test_points_without_a_value_are_not_coloured_as_the_lowest():
    from PyAPS.aps_explorer_sky import NO_VALUE, SkyPoints, colour_levels

    levels = colour_levels([np.nan, 0.0, 5.0, 10.0, 99.0, -3.0], 0.0, 10.0)
    assert list(levels) == [NO_VALUE, 0, 127, 254, 254, 0]
    points = SkyPoints([1, 2, 3], [10.0, np.nan, 12.0], [1.0, 2.0, 3.0], [NO_VALUE, 0, 254], [f"c{i}" for i in range(255)])
    assert list(points.items) == [1, 3] and points.colours() == [None, "c254"]


def test_the_cube_sums_every_spectrum_into_its_own_column():
    from PyAPS.aps_explorer_data import FluxRows
    from PyAPS.apsPlot.flux_cube import reduce_cube

    rng = np.random.default_rng(5)
    ra, dec = (g.ravel() for g in np.meshgrid(10 + 0.001 * np.arange(20), 0.001 * np.arange(20)))
    spectra = rng.normal(10, 1, size=(9, 60)).astype(np.float32)
    spectra[2, 5] = np.nan
    spectrum_of = rng.integers(0, 9, size=400)
    matrix = spectra[spectrum_of]
    wave = np.linspace(4000, 4590, 60)
    whole = reduce_cube(ra, dec, wave, matrix, np.arange(400), shape="square", n_wave_bins=6)
    np.testing.assert_allclose(whole.binned, np.nan_to_num(matrix).reshape(400, 6, 10).sum(axis=2), rtol=1e-5)
    asked = []
    lazy = FluxRows(400, 60, lambda k: asked.append(len(k)) or matrix[k], spectrum_of)
    np.testing.assert_array_equal(reduce_cube(ra, dec, wave, lazy, np.arange(400), shape="square", n_wave_bins=6).binned, whole.binned)
    assert sum(asked) == len(np.unique(spectrum_of))  # a bin is read once, however many spaxels it has
    small = reduce_cube(ra, dec, wave, matrix, np.arange(400), shape="square", n_wave_bins=6, max_items=100)
    assert small.block == 2 and len(small.items) == 100
    np.testing.assert_allclose(small.binned.mean(axis=0), whole.binned.mean(axis=0))  # averaged, nothing left out
    for item in (0, 57, 399):
        c = small.column_of(item)
        assert abs(small.ra[c] - ra[item]) < 0.0011 and abs(small.dec[c] - dec[item]) < 0.0011


def test_a_click_on_a_target_map_finds_its_number():
    """Dash looks the clicked number up in `customdata[point]`, which works for a list but not for an array packed as binary."""
    from PyAPS.apsPlot.source_map import source_map_figure
    fig = source_map_figure(np.array([10.0, 10.1, 10.2]), np.array([1.0, 1.1, 1.2]), np.array([5.0, np.nan, 7.0]), np.array([11, 12, 13]))
    assert json.loads(fig.to_json())["data"][0]["customdata"] == [11, 13]


def test_the_sky_map_reports_nothing_to_its_makers():
    import PyAPS.aps_explorer_web as web
    assert "log: false" in (Path(web.__file__).parent / "assets" / "explorer_sky.js").read_text()


def test_a_missing_spaxel_does_not_make_its_block_fainter():
    from PyAPS.apsPlot.flux_cube import reduce_cube

    y, x = np.divmod(np.arange(400), 20)
    flux = np.full((400, 10), 2.0)
    flux[y % 2 == 1] = np.nan
    cube = reduce_cube(150 + x / 3600, y / 3600, np.arange(10.0), flux, np.arange(400), shape="square", n_wave_bins=2, max_items=100)
    assert cube.block == 2
    np.testing.assert_allclose(cube.binned, 10)


def test_spaxels_are_drawn_with_equal_width_at_any_ra():
    from PyAPS.apsPlot.flux_cube import flux_cube_figure

    y, x = np.divmod(np.arange(100), 10)
    side = 0.5 / 3600
    fig = flux_cube_figure(350 + x * side, y * side, np.arange(10.0), np.ones((100, 10)), np.arange(100), shape="square",
                           selected_item=5, n_wave_bins=1)
    corners = np.unique(np.asarray(fig.data[0].x, dtype=np.float32))
    edges = corners[np.r_[True, np.diff(corners) > side / 10]]
    np.testing.assert_allclose(np.diff(edges.astype(float)) * 3600, 0.5, atol=0.002)
    lo, hi = sorted(fig.layout.scene.xaxis.range)
    assert lo < min(fig.data[1].x) and max(fig.data[1].x) < hi and "350.001" in fig.layout.scene.xaxis.title.text
