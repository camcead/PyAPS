"""
Data access of the explorer: read only what a plot needs, and keep one copy of a dataset for all sessions that show it.

**Reading.** A merged `_APS.fits` product is mostly spectra (`CLASS_SPEC`, `STAR_SPEC`, `GALAXY_SPEC`, `PATCH_BINSPEC`): up to
several GB, of which one selected target needs a few hundred kB. `SpectrumTable` opens such an extension without reading it and
fetches single cells (one target, one column) when they are asked for. It uses positioned reads on one open file and not a memory
map: when a product is truncated on the archive while somebody looks at it, a read fails with an error message for that person, whereas a
page of a memory map that is gone kills the whole server with everybody's session. Every read looks at the time and size of the file:
spectra of a file that was written over are never shown under the names and redshifts of the old one.

**Sharing.** `shared(key, load)` gives every session that shows the same dataset the same object, so a second person opening it
costs neither the loading time nor the memory. The registry holds *weak* references: a dataset lives exactly as long as some
session shows it. It knows nothing about permissions, and must not: the caller asks for a dataset only after its own checks for
this session have passed (see `aps_explorer_auth.check_load_authorized`), and nothing in this module can list or hand out what
others have loaded. Shared objects are read-only by convention; everything a session can change (selection, colours, ranges)
stays in the session's own state objects.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import os
import re
import threading
import types
import weakref

import numpy as np
from astropy.io import fits
from astropy.table import Table


_VARIABLE = re.compile(r"\d*([PQ])([BIJKED])")
_ELEMENT = {"B": "u1", "I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "D": ">f8"}


class ServerFull(Exception):
    """A dataset is not loaded, because the memory of the server does not allow it now."""


class FileChanged(OSError):
    """The file is not the one that was loaded."""

    def __init__(self, path):
        super().__init__(f"{os.path.basename(path)} has changed on disk since it was opened. Please open it again.")


class SpectrumColumn:
    """One array column of a `SpectrumTable`: `col[i]` or `col[i, :]` reads the array of row `i`, `col.rows(ids)` those of several
    rows, `np.asarray(col)` all of them. Always native byte order, in the precision of the file. In a column of variable-length
    arrays (the RVS and FERRE curves) every row has its own length; there only `col[i]` exists."""

    def __init__(self, table, name):
        self._table, self._name = table, name
        self._dtype, self._offset, self._element = table._fields[name]
        self.shape = (table.nrows,) + self._dtype.shape
        self.unit = table.units.get(name)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, item):
        if isinstance(item, tuple):
            row, rest = item[0], item[1:]
        else:
            row, rest = item, ()
        if not isinstance(row, (int, np.integer)):
            return self.rows(np.arange(len(self))[row])[(slice(None),) + rest]
        n = len(self)
        if not -n <= row < n:
            raise IndexError(f"row {row} of {n} in {self._name}")
        row = int(row) % n
        t = self._table
        value = t._read(t._start + row * t._row_bytes + self._offset, self._dtype)
        if self._element is not None:
            count, offset = (int(v) for v in value)
            value = t._read(t._heap + offset, np.dtype((self._element, (count,))))
        return value[rest] if rest else value

    def rows(self, ids):
        out = np.empty((len(ids),) + self._dtype.shape, dtype=self._dtype.base.newbyteorder("="))
        for k, row in enumerate(ids):
            out[k] = self[int(row)]
        return out

    def __array__(self, dtype=None, copy=None):
        out = self.rows(range(len(self)))
        return out if dtype is None else out.astype(dtype, copy=False)


class SpectrumTable:
    """One binary-table extension of a FITS file, read cell by cell. Behaves like the `FITS_rec` it replaces as far as the viewers
    use one: `t.NAME` / `t["NAME"]` is the column, `len(t)`, `t.columns.names`, `t.columns[name].unit`.

    The columns named in `keep` (the identifiers) are read at once, as astropy gives them. Columns that need more than a change of
    byte order (scaled, logical, text) are handed to astropy when they are asked for."""

    def __init__(self, path, extname, keep=("APS_ID", "BIN_ID", "TARGID", "CNAME")):
        self.path, self.extname = str(path), extname
        self._fd = os.open(self.path, os.O_RDONLY)
        self._close = weakref.finalize(self, os.close, self._fd)
        self._stamp = _stamp(os.fstat(self._fd))
        self._kept = {}
        with self._opened() as hdul:
            hdu = hdul[extname]
            self.columns = _Columns(hdu.columns)
            self.units = {c.name: c.unit for c in hdu.columns}
            self.nrows = int(hdu.header["NAXIS2"])
            self._row_bytes = int(hdu.header["NAXIS1"])
            self._start = hdu.fileinfo()["datLoc"]
            self._heap = self._start + int(hdu.header.get("THEAP", self._row_bytes * self.nrows))
            dtype = hdu.columns.dtype.newbyteorder(">")  # on disk
            self._fields = {}
            for col in hdu.columns:
                field, offset = dtype.fields[col.name][:2]
                variable = _VARIABLE.match(str(col.format))
                scaled = col.bscale not in (None, "", 1) or col.bzero not in (None, "", 0)
                if variable and not scaled:
                    self._fields[col.name] = (field, offset, _ELEMENT[variable.group(2)])
                elif field.base.kind in "fiu" and not scaled and str(col.format).strip("0123456789")[:1] not in ("P", "Q", "L", "X"):
                    self._fields[col.name] = (field, offset, None)
                if col.name in keep:
                    self._kept[col.name] = np.array(hdu.data[col.name])
            header = hdu.header
            self.meta = {k: header[k] for k in ("VACUUM",) if k in header}

    @contextlib.contextmanager
    def _opened(self):
        """The file for astropy, if its name still leads to the file this table belongs to, before and after the use."""
        with open(self.path, "rb") as f:
            if _stamp(os.fstat(f.fileno())) != self._stamp:
                raise FileChanged(self.path)
            with fits.open(f, memmap=True) as hdul:
                yield hdul
        if _stamp(os.stat(self.path)) != self._stamp:
            raise FileChanged(self.path)

    def _read(self, where, dtype):
        want = dtype.itemsize
        data = os.pread(self._fd, want, where)
        if len(data) != want or _stamp(os.fstat(self._fd)) != self._stamp:  # after the read: what was read is of the old file
            raise FileChanged(self.path)
        value = np.frombuffer(data, dtype=dtype.base).reshape(dtype.shape)
        return value.astype(dtype.base.newbyteorder("="))

    def __len__(self):
        return self.nrows

    def __contains__(self, name):
        return name in self.units

    def __getitem__(self, name):
        if name in self._kept:
            return self._kept[name]
        if name in self._fields:
            return SpectrumColumn(self, name)
        if name in self.units:
            with self._opened() as hdul:
                self._kept[name] = np.array(hdul[self.extname].data[name])
            return self._kept[name]
        raise KeyError(name)

    def __getattr__(self, name):
        if name.startswith("_") or name in ("units", "columns"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def colnames(self):
        return self.columns.names

    def row_table(self, row, names=None):
        """The one row as an astropy `Table` with units, for plot functions written for the whole table."""
        out = Table(meta=dict(self.meta))
        for name in names or self.columns.names:
            out[name] = np.asarray(self[name][row])[None]
            if self.units.get(name):
                out[name].unit = self.units[name]
        return out


class FluxRows:
    """A flux matrix (one row per fibre or spaxel) that is put together only where it is looked at: `rows[indices]` calls
    `get(indices)`, `np.asarray(rows)` gives all of it. For a stacked cube all of it is several GB. `spectrum_of` (optional) is a
    number for every row; rows with the same number have the same spectrum, as the spaxels of a bin do."""

    def __init__(self, n_rows, n_wave, get, spectrum_of=None):
        self.shape = (n_rows, n_wave)
        self._get = get
        self.spectrum_of = spectrum_of

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, indices):
        return self._get(np.atleast_1d(np.arange(len(self))[indices]))

    def __array__(self, dtype=None, copy=None):
        out = self[:]
        return out if dtype is None else out.astype(dtype, copy=False)


class _Columns:
    """Names and units of the columns, without astropy's own column objects, which would keep the file mapped."""

    class _Unit:
        def __init__(self, unit):
            self.unit = unit

    def __init__(self, columns):
        self.names = list(columns.names)
        self._units = {c.name: self._Unit(c.unit) for c in columns}

    def __getitem__(self, name):
        return self._units[name]


def read_table(path, extname, skip=()):
    """`Table.read(path, hdu=extname)` without the columns whose name starts with one of `skip` (they are not read)."""
    with fits.open(path, memmap=True) as hdul:
        hdu = hdul[extname]
        cols = [c for c in hdu.columns if not c.name.startswith(tuple(skip))] if skip else None
        if cols is None or len(cols) == len(hdu.columns):
            return Table.read(path, hdu=extname)
        return Table.read(fits.BinTableHDU.from_columns(cols, name=extname))


def read_rec(path, extname):
    """The (small) table `extname` in memory as a `FITS_rec`; nothing of the file stays open or mapped."""
    with fits.open(path, memmap=False) as hdul:
        return hdul[extname].data


# --------------------------------------------------------------------------- #
# One copy of a dataset for all sessions that show it
# --------------------------------------------------------------------------- #

class _Dataset:
    __slots__ = ("value", "size", "__weakref__")

    def __init__(self, value):
        self.value = value
        self.size = memory_of(value)


def memory_of(value):
    """Bytes of all arrays that can be reached from `value`."""
    total, seen, keep, todo = 0, set(), [], [value]
    while todo:
        item = todo.pop()
        if item is None or isinstance(item, (str, bytes, int, float, np.generic, type, types.FunctionType, types.ModuleType)):
            continue
        if id(item) in seen:
            continue
        seen.add(id(item))
        keep.append(item)  # or its id could be given to another object
        if isinstance(item, np.ndarray):
            if isinstance(item.base, np.ndarray):
                todo.append(item.base)
            else:
                total += item.nbytes
            if isinstance(item, np.ma.MaskedArray):
                todo.append(item.mask)
            if item.dtype == object:
                todo.extend(item.ravel().tolist())
        elif isinstance(item, dict):
            todo.extend(item.values())
        elif isinstance(item, (list, tuple, set)):
            todo.extend(item)
        elif isinstance(item, Table):
            todo.extend(item.columns.values())
        elif hasattr(item, "memory_usage"):  # pandas
            total += int(np.sum(item.memory_usage(index=False)))
        else:
            todo.extend(getattr(item, "__dict__", {}).values())
            todo.extend(getattr(item, name, None) for name in getattr(type(item), "__slots__", ()) if name != "__weakref__")
    return total


_datasets = weakref.WeakValueDictionary()
_loading = {}
_lock = threading.Lock()


def _stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def file_stamp(path):
    """What makes a file on disk *this* file: a product that is written anew gets another stamp, so it is loaded anew."""
    return (os.path.realpath(path),) + _stamp(os.stat(path))


def load_unchanged(files, load):
    """`load()`, unless one of the `files` was replaced or written while it ran: its parts could come from different versions."""
    before = [file_stamp(f) for f in files]
    value = load()
    for path, stamp in zip(files, before):
        if file_stamp(path) != stamp:
            raise FileChanged(path)
    return value


def held_bytes():
    """Memory of all datasets that are loaded now."""
    with _lock:
        return sum(d.size for d in list(_datasets.values()))


def memory_limit(cgroup="/sys/fs/cgroup", proc="/proc/self/cgroup"):
    """The bytes this process may use: the limit of its container (or the smallest one, if containers are nested), at most the
    memory of the machine."""
    limits = [os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")]
    try:
        with open(proc) as f:
            groups = [line.strip().split(":", 2) for line in f if line.count(":") >= 2]
    except OSError:
        groups = []
    for _, controllers, path in groups + [["0", "", "/"]]:
        if controllers and "memory" not in controllers.split(","):
            continue
        base, name = (os.path.join(cgroup, "memory"), "memory.limit_in_bytes") if controllers else (cgroup, "memory.max")
        parts = [p for p in path.split("/") if p not in ("", "..")]
        for n in range(len(parts) + 1):  # inside a container the path may be that of the host; its own limit is at the top then
            try:
                with open(os.path.join(base, *parts[:n], name)) as f:
                    limits.append(int(f.read()))
            except (OSError, ValueError):
                pass  # no such level, or "max"
    return min(limits)


def used_memory():
    """Bytes of this process that the system cannot take back (files it has mapped are not counted); 0 where that is not known."""
    try:
        with open("/proc/self/status") as f:
            return next(int(line.split()[1]) * 1024 for line in f if line.startswith("RssAnon:"))
    except (OSError, StopIteration):
        return 0


# Around every load that needs `need` bytes for a while. A server with several users puts its own rule here, which makes room for them
# or raises ServerFull (aps_explorer_session.room_for).
room_for = contextlib.nullcontext


def shared(key, load, need=0):
    """The dataset `key`: the object other sessions already show, or `load()`, which takes up to `need` bytes while it runs. Two
    sessions asking at the same moment load it once. The caller must keep the returned holder for as long as it uses
    `holder.value`."""
    with _lock:
        held = _datasets.get(key)
        if held is not None:
            return held
        gate = _loading.setdefault(key, threading.Lock())
    with gate:
        with _lock:
            held = _datasets.get(key)
        if held is not None:
            return held
        try:
            with room_for(need):
                held = _Dataset(load())
                with _lock:
                    _datasets[key] = held
            return held
        finally:
            with _lock:
                _loading.pop(key, None)


def shared_product(kind, dirprefix, load):
    """`shared` for a merged L2 product: `load(dirprefix)`, once per file as it is on disk now."""
    aps_file = dirprefix + "_APS.fits"
    if not os.path.isfile(aps_file):
        raise FileNotFoundError(f"No such file: {aps_file}")
    need = 0.3e9 + 0.2 * os.path.getsize(aps_file)  # the spectra stay in the file; measured: at most 0.1 of a large one
    return shared((kind, dirprefix, file_stamp(aps_file)), lambda: load_unchanged([aps_file], lambda: load(dirprefix)), need)


def few_memory_pools():
    """Let the threads of the server share two memory pools. The C library otherwise gives each its own, and with 32 threads the
    unused rest of every pool adds up to hundreds of megabytes. Call it before the threads start."""
    try:
        ctypes.CDLL(None).mallopt(-8, 2)  # M_ARENA_MAX
    except (OSError, AttributeError):
        pass  # not glibc


def release_memory():
    """Give memory of datasets nobody shows any more back to the system. Python frees the arrays by itself, but the C library keeps
    small ones (a fibre spectrum is one) for later use, so the server would stay as big as it ever was."""
    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (OSError, AttributeError):
        pass  # not glibc
