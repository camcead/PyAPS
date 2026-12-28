"""
Patch areas of an IFU field as the segments of a detection made on a gap-aware image (``seg2d_region = segment``);
off by default.

Fibre positions. CPS builds the cube from the FIBRERA/FIBREDEC columns of the single exposures (weave_cube.c), while
APS reads TARGRA/TARGDEC for the spaxels of a fibre file. The two agree on most observations and differ by several
arcsec on some with one exposure. Whatever is placed on the cube here uses FIBRERA/FIBREDEC, and an observation
where the columns differ by more than half a fibre is flagged.
"""
import numpy as np
from astropy.io import fits

HALF_FIBRE = 1.3        # arcsec: a larger median difference of the two position columns flags the observation
_DECIMALS = 8           # degrees: two TARG positions are one fibre to this many decimals


def _columns(path):
    with fits.open(path, memmap=True, lazy_load_hdus=True) as hdul:
        table = hdul["FIBTABLE"].data
        number = "Nspec" if "Nspec" in table.columns.names else "NSPEC"
        out = {name: np.asarray(table[name], float) for name in ("TARGRA", "TARGDEC", "FIBRERA", "FIBREDEC")}
        out["NSPEC"] = np.asarray(table[number], int)
        out["TARGUSE"] = np.char.strip(np.char.upper(np.asarray(table["TARGUSE"]).astype(str)))
    return out


def place_on_cube(files, ra, dec):
    """(ra, dec, nspec) on the cube of spaxels that APS returned with the positions TARGRA/TARGDEC = (ra, dec).

    files : the single files of the exposure. The fibre of a spaxel is found by its TARG position; a spaxel that no
    fibre, or two fibres at different places, answer to gets NaN and nspec -1.
    """
    known = {}
    for path in files:
        table = _columns(path)
        for i in range(table["NSPEC"].size):
            key = (round(float(table["TARGRA"][i]), _DECIMALS), round(float(table["TARGDEC"][i]), _DECIMALS))
            value = (float(table["FIBRERA"][i]), float(table["FIBREDEC"][i]), int(table["NSPEC"][i]))
            if known.setdefault(key, value) not in (value, None):
                known[key] = None       # two fibres at one TARG position
    out_ra, out_dec = np.full(len(ra), np.nan), np.full(len(ra), np.nan)
    nspec = np.full(len(ra), -1, dtype=int)
    for i, (r, d) in enumerate(zip(ra, dec)):
        if not (np.isfinite(r) and np.isfinite(d)):
            continue
        found = known.get((round(float(r), _DECIMALS), round(float(d), _DECIMALS)))
        if found is not None:
            out_ra[i], out_dec[i], nspec[i] = found
    return out_ra, out_dec, nspec


def position_offset(files):
    """(east, north) in arcsec: the median of TARG minus FIBRE over the object fibres of the single files"""
    east, north = [], []
    for path in files:
        table = _columns(path)
        use = table["TARGUSE"] == "T"
        cos = np.cos(np.radians(table["FIBREDEC"][use]))
        east.append((table["TARGRA"][use] - table["FIBRERA"][use]) * cos * 3600.0)
        north.append((table["TARGDEC"][use] - table["FIBREDEC"][use]) * 3600.0)
    east, north = np.concatenate(east), np.concatenate(north)
    if not np.isfinite(east).any():
        return 0.0, 0.0
    return float(np.nanmedian(east)), float(np.nanmedian(north))


def offset_flag(exposures):
    """(largest offset in arcsec over the exposures, flagged) of [files of one exposure, ...]"""
    offsets = [float(np.hypot(*position_offset(files))) for files in exposures]
    worst = max(offsets, default=0.0)
    if worst > HALF_FIBRE:
        print("WARNING: TARGRA/TARGDEC and FIBRERA/FIBREDEC differ by %.1f arcsec: the positions of this cube, which "
              "CPS builds from FIBRERA/FIBREDEC, may be wrong by that much; report it to CPS" % worst)
    return worst, worst > HALF_FIBRE

