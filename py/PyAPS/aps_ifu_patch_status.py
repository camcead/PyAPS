"""aps_ifu_patch_status.py -- the state of an IFU patch whose redshift could not be measured.

Such a patch keeps its row in the patch table: the first CLASS slot holds NOSPECTRA (the aperture has no usable
spectrum, e.g. outside the field) or RRFAILED (redrock or the reading of the spectra failed), Z / ZERR / ZWARN stay
NaN. The reason is written to `<headname>_patch_status.json`. ExGal and Gal take no such row. Also here: the removal
of the patch files of an earlier run, so that a failed preparation never leaves them to ExGal and Gal."""
import json
import shlex
from pathlib import Path

import numpy as np

NO_SPECTRA = "NOSPECTRA"
RR_FAILED = "RRFAILED"
FAILED = {NO_SPECTRA: "no_spectra", RR_FAILED: "redrock_failed"}      # CLASS value -> status in the JSON file
USABLE_CLASSES = ("GALAXY", "QSO", "STAR", "WD")

# what a preparation run makes and a later stage reads
PREPARATION_FILES = ("_targets.fits", "_targets_mod.fits", "_patch_status.json")


def preparation_files(outpath, headname):
    return [Path(outpath) / (headname + tail) for tail in PREPARATION_FILES]


def remove_old_patch_files(outpath, headname):
    for path in preparation_files(outpath, headname):
        if path.exists():
            path.unlink()
            print("INFO: removed %s of an earlier run" % path.name)


def remove_command(outpath, headname, suffix=".fits"):
    """The same as a shell command, for the generated scripts (the preparation job may never start)."""
    names = [headname + "_targets" + suffix, headname + "_targets_mod" + suffix, headname + "_patch_status.json"]
    return "rm -f -- " + " ".join(shlex.quote(str(Path(outpath) / name)) for name in names)


def widen_class_column(patch_table):
    """A CLASS column read from a file can be too narrow for the two status words."""
    col = patch_table["CLASS"]
    width = col.dtype.itemsize // (4 if col.dtype.kind == "U" else 1)
    if width < 18:
        patch_table["CLASS"] = col.astype("U18")


def mark_failed(row, status, error, errors=None):
    """Write `status` into a patch-table row and add the reason to `errors`."""
    if np.ndim(row["CLASS"]) == 0:
        row["CLASS"] = status
    else:
        row["CLASS"] = [status] + [""] * (len(row["CLASS"]) - 1)
    reason = "%s: %s" % (type(error).__name__, error)
    print("WARNING: patch %d (RA=%.6f DEC=%.6f): %s -- %s" % (row["id"], row["RA_icrs"], row["DEC_icrs"],
                                                               FAILED[status], reason))
    if errors is not None:
        errors.append(dict(id=int(row["id"]), ra=float(row["RA_icrs"]), dec=float(row["DEC_icrs"]),
                           type=str(row["type"]), status=FAILED[status], error=reason[:1000]))


def is_usable(row):
    """A target row that a later stage can analyse: a class and a redshift (masks are not)."""
    from PyAPS.aps_ifu_utils import first_valid_class, first_valid_z
    return (str(row["type"]).strip().upper() != "M" and first_valid_class(row) in USABLE_CLASSES
            and not np.isnan(first_valid_z(row)[0]))


def count_usable(patch_table, types=("T", "C")):
    return sum(1 for row in patch_table if str(row["type"]).strip().upper() in types and is_usable(row))


def write_status(outpath, headname, errors, n_usable):
    """`id` is the id at classification (the _targets file); the _mod file is renumbered, match on ra / dec."""
    path = Path(outpath) / (headname + "_patch_status.json")
    with open(path, "w") as fh:
        json.dump(dict(headname=str(headname), n_usable=n_usable, failed=errors), fh, indent=1, sort_keys=True)
    print("WARNING: %d patch(es) without a redshift, see %s" % (len(errors), path))
