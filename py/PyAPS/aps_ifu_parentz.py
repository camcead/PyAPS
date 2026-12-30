"""The redshift of a part against that of the object it lies in (patches with a PARENT, seg2d_region = contrast).

A part of a galaxy has little light of its own, and redrock looks for its redshift over the whole range: the best of many
chance fits can be a little better than the right one. The place of the part says where to look first. So the fit at the
redshift of the parent is compared with the best one, and wins when the best is not better by more than
2 ln(range searched / range of the parent), what the longer search gains by chance (the prior of a uniform redshift;
chi2 in units of its own value per pixel, when that is above one). A part that is fitted better elsewhere keeps its
redshift and is reported as 'differs': it may be a source behind the galaxy. Nothing is forced.
"""
import numpy as np

C = 299792.458
INSIDE = 1000.0         # km/s: what moves in or with a galaxy; the limit by which redrock tells two redshifts apart
WEAK = 4 | (1 << 27)    # ZWARN of APS: the chi2 is not the lowest one (aps_rr)
STAR_LIKE = ("STAR", "WD", "")


def velocity(z, reference):
    return C * (z - reference) / (1.0 + reference)


def _scans(scan):
    """[(class, z, chi2)] of the templates of one target"""
    return [(str(name).split(":")[0].strip(), np.asarray(s["redshifts"], float), np.asarray(s["zchi2"], float))
            for name, s in scan.items() if isinstance(s, dict) and "zchi2" in s]


def compare(scan, parent_z, pixels):
    """dict(z, zerr, worse, margin): the best galaxy fit within INSIDE of the parent, how much worse than the best of all
    it is, and what it may be worse by; None when no galaxy template was tried there"""
    scans = _scans(scan)
    near = []
    for name, z, chi2 in scans:
        if name == "GALAXY":
            i = np.flatnonzero((np.abs(velocity(z, parent_z)) <= INSIDE) & np.isfinite(chi2))
            near += [(chi2[k], z[k], z, chi2, k) for k in i]
    best = min([np.nanmin(chi2) for _n, _z, chi2 in scans if np.isfinite(chi2).any()], default=np.nan)
    if not near or not np.isfinite(best):
        return None
    low, at, z, chi2, k = min(near, key=lambda q: q[0])
    ends = {}
    for name, grid, _c in scans:
        ends.setdefault(name, []).extend([np.log1p(grid.min()), np.log1p(grid.max())])
    searched = sum(max(q) - min(q) for q in ends.values())
    unit = max(1.0, best / max(pixels, 1))
    zerr = np.nan
    if 0 < k < len(z) - 1:              # parabola through the lowest point of the scan
        a, b, _c = np.polyfit(z[k - 1:k + 2] - at, chi2[k - 1:k + 2] - low, 2)
        if a > 0:
            at, zerr = at + float(np.clip(-b / (2 * a), z[k - 1] - at, z[k + 1] - at)), float(np.sqrt(unit / a))
    return dict(z=float(at), zerr=zerr, worse=float((low - best) / unit),
                margin=float(2 * np.log(max(searched / (2 * INSIDE / C), 1.0))))


def put_first(row, z, zerr):
    """the fit at the parent's redshift becomes the first of `row`, the others follow. One that redrock listed is used"""
    zs, names = np.ravel(np.asarray(row["Z"], float)), [str(c).strip() for c in np.ravel(row["CLASS"])]
    errors, warns = (np.ravel(np.asarray(row[k], float)) for k in ("ZERR", "ZWARN"))
    listed = [k for k in range(len(zs)) if names[k] == "GALAXY" and abs(velocity(zs[k], z)) <= INSIDE]
    k = listed[0] if listed else len(zs) - 1
    new = (zs[k], errors[k], warns[k], names[k]) if listed else (z, zerr, 0, "GALAXY")
    order = [i for i in range(len(zs)) if i != k]
    shape = np.shape(row["Z"])
    for column, first, values in (("Z", new[0], zs), ("ZERR", new[1], errors), ("ZWARN", int(new[2]) | WEAK, warns),
                                  ("CLASS", new[3], names)):
        row[column] = np.array([first] + [values[i] for i in order]).reshape(shape)


def check(table, parents, scans):
    """[(aperture, dict)] for the rows of `table` that have a parent: `parents` [(aperture, aperture of the parent)], `scans`
    {row: (chi2 against redshift of redrock, pixels)}. Rows whose fit at the parent's redshift is good enough get it.
    status: 'same' the redshift of the parent; 'parent' it was taken; 'differs' it was not; 'none' nothing to compare"""
    from PyAPS import aps_ifu_patchmap

    apertures = [aps_ifu_patchmap.aperture_of(row) for row in table]

    def row_of(aperture):
        return next((k for k, one in enumerate(apertures) if str(table["type"][k]).strip() == "T"
                     and aps_ifu_patchmap.same(one, aperture)), None)
    out = []
    for own, parent in parents:
        k, p = row_of(own), row_of(parent)
        if k is None or p is None:
            continue
        host_z, host = float(np.ravel(table["Z"][p])[0]), str(np.ravel(table["CLASS"][p])[0]).strip()
        z = float(np.ravel(table["Z"][k])[0])
        found = dict(id=int(table["id"][k]), status="none", parent_z=host_z, z=z, worse=None, margin=None)
        if np.isfinite(z) and np.isfinite(host_z) and host not in STAR_LIKE:
            name = str(np.ravel(table["CLASS"][k])[0]).strip()
            fit = compare(*(scans[k][:1] + (host_z,) + scans[k][1:])) if k in scans else None
            found.update(worse=fit and fit["worse"], margin=fit and fit["margin"])
            if name not in STAR_LIKE and abs(velocity(z, host_z)) <= INSIDE:
                found["status"] = "same"
            elif fit is not None and fit["worse"] <= fit["margin"]:
                put_first(table[k], fit["z"], fit["zerr"])
                found.update(status="parent", taken=float(np.ravel(table["Z"][k])[0]))
            else:
                found["status"] = "differs"
        out.append((own, found))
        print("INFO: patch %d in an object at z %.4f: %s (z %.4f%s)" % (
            found["id"], host_z, {"same": "the same redshift", "parent": "fits its redshift as well, taken",
                                  "differs": "another redshift, kept", "none": "no redshift to compare"}[found["status"]], z,
            "" if found["worse"] is None else "; chi2 %.1f above the best, allowed %.1f" % (found["worse"], found["margin"])))
    return out
