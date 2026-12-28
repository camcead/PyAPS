"""Line search directly on the fibres of all single exposures of an IFU field (option S1 of the seg3d benchmark).

No resampled cube is searched. At every position of a sky grid the fibres of all exposures around it are combined
with a matched filter (the part of a point source each fibre receives, the line template, the measured noise), as
HETDEX does for its fibres (Gebhardt et al. 2021, ApJ 923, 217). Both signs are searched the same way. Candidates
are then judged by the exposure score of ``aps_ifu_seg3d_verify`` (confirmation V1).

Nothing here masks a pixel because of a source: the bright-source mask of the cube search is only a flag."""
from __future__ import annotations

import argparse
import os

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy import ndimage, sparse

from PyAPS import aps_ifu_clean, aps_ifu_seg3d as S, aps_ifu_seg3d_verify as V
from PyAPS.aps_ifu_spaxel_contrib import resolve_single_exposure_files

#: flags of a candidate (bit mask)
ON_BRIGHT_SOURCE = 1        # inside the continuum-source mask of the cube search
FIXED_WAVELENGTH = 2        # in the table of fixed instrument wavelengths
CROWDED_WAVELENGTH = 4      # many candidates of the same sign at this wavelength
ABSORPTION = 8              # sign-flipped, on detected continuum, not deeper than it
NARROW_EVENT = 16           # a narrow event (aps_ifu_clean) in a fibre at this place and wavelength

#: resolving power used to call a feature narrower than the instrument's lines: the narrowest sky lines measured
#: (LR: 2.0 A at 5577 A, 2.4 A at 8400 A), not the nominal 2500. High resolution is scaled, not measured.
NARROW_R = {"LOWRES": 3500.0, "HIGHRES": 28000.0}
GRID_BIN = 2                 # the search grid: the cube's spaxels binned by this (1")
REACH_ARCSEC = 3.0           # fibres used at one position
MIN_SOURCE_SIGMA_ARCSEC = 0.45
CROWDED_COUNT = 8
CROWDED_CHANNELS = 2
MIN_NPIX = 3
CHANNEL_CHUNK = 1000


def read_arm(cube_file: str, clean: bool = False) -> list[dict]:
    """The single exposures behind a cube, as ``aps_ifu_seg3d_verify.read_fibres``, with the file name, the sky of
    each channel (NOSS - sky-subtracted, median of the sky fibres) and ``plain``: the data with that plain sky
    taken off instead of the pipeline's sky subtraction. ``clean`` leaves out narrow events of either sign."""
    out = []
    mode = str(fits.getheader(cube_file, 0).get("MODE", "")).upper()
    for path in resolve_single_exposure_files(cube_file) or []:
        e = V.read_fibres(path)
        e["path"] = path
        narrow = e["wave"] / NARROW_R.get(mode, NARROW_R["LOWRES"]) / e["step"]
        flags = aps_ifu_clean.narrow_features(e["d"], e["iv"], float(np.median(narrow)))
        e["narrow"] = flags
        if clean:
            bad = aps_ifu_clean.flag_width(flags, e["d"], e["iv"])
            e["d"] = np.where(bad, 0, e["d"])
            e["iv"] = np.where(bad, 0, e["iv"])
        with fits.open(path) as hdul:
            arm = hdul[1].name.split("_")[0]
            if f"{arm}_DATA_NOSS" in hdul:
                noss = np.nan_to_num(np.asarray(hdul[arm + "_DATA_NOSS"].data, np.float32))
                data = np.nan_to_num(np.asarray(hdul[arm + "_DATA"].data, np.float32))
                is_sky = np.array([str(x).strip() for x in hdul["FIBTABLE"].data["TARGUSE"]]) == "S"
                if is_sky.sum() >= 5:
                    e["sky"] = np.median((noss - data)[is_sky], axis=0)
                    plain = noss - np.median(noss[is_sky], axis=0)[None, :]
                    e["plain"] = remove_continuum(plain, e["iv"], e["block"])
        out.append(e)
    return out


def remove_continuum(data: np.ndarray, iv: np.ndarray, block: int) -> np.ndarray:
    """The continuum removal of ``read_fibres``: medians of blocks, a running median of them, interpolated."""
    n = data.shape[1] // block
    masked = np.where(iv > 0, data, np.nan)
    with np.errstate(all="ignore"):
        cont = np.ma.median(np.ma.masked_invalid(masked[:, :n * block].reshape(len(data), n, block)), axis=2)
    cont = ndimage.median_filter(np.ma.filled(cont, 0.0), size=(1, V.CONTINUUM_MEDIAN_BLOCKS), mode="nearest")
    centres = (np.arange(n) + 0.5) * block
    smooth = np.array([np.interp(np.arange(data.shape[1]), centres, row) for row in cont], np.float32)
    return ((data - smooth) * (iv > 0)).astype(np.float32)


class Grid:
    """Sky positions of the search (the cube's spatial grid binned by ``GRID_BIN``) and, per exposure, the part of
    a point source at each position that each target fibre receives."""

    def __init__(self, cube_file: str, exposures: list[dict], model: V.SourceModel, seeing: float):
        header = fits.getheader(cube_file, 1)
        self.wcs = S.rebin_wcs(WCS(header).celestial, GRID_BIN)
        self.shape = (header["NAXIS2"] // GRID_BIN, header["NAXIS1"] // GRID_BIN)
        yy, xx = np.indices(self.shape)
        sky = self.wcs.pixel_to_world(xx.ravel(), yy.ravel())
        self.ra, self.dec = np.asarray(sky.ra.deg), np.asarray(sky.dec.deg)
        self.cosd = float(np.cos(np.radians(np.median(self.dec))))
        sigma = max(seeing / V.FWHM_SIGMA, MIN_SOURCE_SIGMA_ARCSEC) * model.scale
        profile = model.fraction(sigma, model.distance)
        reach = REACH_ARCSEC * model.scale
        self.p = []
        for e in exposures:
            rows, cols, values = [], [], []
            for j in np.flatnonzero(e["use"]):
                d = np.hypot((self.ra - e["ra"][j]) * self.cosd, self.dec - e["dec"][j]) * 3600
                near = np.flatnonzero(d < reach)
                rows.append(near)
                cols.append(np.full(len(near), j))
                values.append(np.interp(d[near], model.distance, profile))
            self.p.append(sparse.csr_matrix(
                (np.concatenate(values).astype(np.float32), (np.concatenate(rows), np.concatenate(cols))),
                shape=(len(self.ra), len(e["use"]))))
        # a position is searched when a fibre of some exposure covers it
        self.covered = np.zeros(len(self.ra), bool)
        for p in self.p:
            self.covered |= np.asarray(p.max(axis=1).todense()).ravel() > 0.5 * profile[0]


def weighted(exposure_lines):
    """(flux x weight, weight) of fibre x channel line fluxes and errors."""
    flux, error = exposure_lines
    with np.errstate(divide="ignore"):
        w = np.where(np.isfinite(error) & (error > 0), 1.0 / np.square(error), 0).astype(np.float32)
    return flux * w, w


def search_cube(grid: Grid, parts: list) -> np.ndarray:
    """S/N [channel, y, x] of the matched filter over all exposures; ``parts``: ``weighted`` of every exposure."""
    nchan = parts[0][0].shape[1]
    out = np.zeros((nchan, len(grid.ra)), np.float32)
    squared = [p.multiply(p).tocsr() for p in grid.p]
    for lo in range(0, nchan, CHANNEL_CHUNK):
        c = slice(lo, min(nchan, lo + CHANNEL_CHUNK))
        num = sum(p @ fw[:, c] for p, (fw, _) in zip(grid.p, parts))
        den = sum(p2 @ w[:, c] for p2, (_, w) in zip(squared, parts))
        ok = (den > 0) & grid.covered[:, None]
        out[c] = np.where(ok, num / np.sqrt(np.where(ok, den, 1)), 0).T
    return out.reshape(nchan, *grid.shape)


def bright_flag_mask(cube_files: list[str], field_filling: bool = False) -> tuple:
    """The continuum-source mask of the cube search on its 4x binned grid, its sources and the searched spaxels.
    ``field_filling`` as in ``run_seg3d``: zero sky level and the noise of the variance."""
    collapse = variance = 0.0
    for name, lo, hi in S.arm_ranges(cube_files):
        cube = S.load_wavelength_range([name], lo, hi, sens_corr=True, mask_gaps=True, safe_mask_gaps=True,
                                       tellurics=False, vacuum=False, arms_ratio=[1.0], crr=False)
        collapse = collapse + S.bin_image_spatial(cube.collapse, 4)
        if field_filling:
            ivar = np.asarray(cube.collapse_ivar, float)
            var = np.divide(1.0, ivar, out=np.zeros_like(ivar), where=np.isfinite(ivar) & (ivar > 0))
            variance = variance + S.bin_image_spatial(var, 4)
        del cube
    objects = S.sep_catalog(collapse, bw=8, bh=8, minarea=max(3, 20 // 16),
                            variance=variance if field_filling else None)
    mask = S.bright_source_mask(collapse.shape, objects) if len(objects) else np.zeros(collapse.shape, bool)
    return mask, objects, np.nan_to_num(collapse) != 0


def exposure_snr(grid: Grid, parts: list, position: int, channel: int) -> list:
    """S/N of each exposure of an arm at one grid position and channel (nan where it does not cover it)."""
    out = []
    for p, (fw, w) in zip(grid.p, parts):
        row = p.getrow(position)
        den = float((row.multiply(row) @ w[:, channel])[0]) if row.nnz else 0.0
        out.append(float((row @ fw[:, channel])[0]) / np.sqrt(den) if den > 0 else np.nan)
    return out


def search_field(cube_files: list[str], clean: bool = False, threshold: float = 6.0,
                 config: V.VerifyConfig | None = None, verbose=print, field_filling: bool = False) -> dict:
    """Candidates and sign-flipped detections of one field, judged by the exposure score.

    Returns dict(table = candidate table of both signs, confirm = outcome of each, files, summary)."""
    cube_files = sorted(cube_files, key=lambda f: fits.getheader(f, 1)["CRVAL3"])
    head0 = fits.getheader(cube_files[0], 0)
    mode = str(head0.get("MODE", "")).upper()
    model = V.SourceModel(0.5 if V.aps_cube_corrections.ifu_mode(head0) == "MIFU" else 1.0)
    seeing = V.seeing_arcsec(head0)
    mask, objects, searched_area = bright_flag_mask(cube_files, field_filling)

    arms, grid = [], None
    found, flipped, arm_widths, files = [], [], [], []
    per_arm = []
    for arm, cube_file in enumerate(cube_files):
        exposures = read_arm(cube_file, clean=clean)
        arms.append(exposures)
        files += [(arm, e["path"]) for e in exposures]
        if not exposures:
            arm_widths.append([])
            per_arm.append(None)
            continue
        if len({(e["wave"][0], len(e["wave"])) for e in exposures}) != 1:
            raise ValueError(f"{cube_file}: the single exposures are on different wavelength grids")
        grid = Grid(cube_file, exposures, model, seeing)
        wave, step = exposures[0]["wave"], exposures[0]["step"]
        widths = S.line_template_widths(cube_file, wave)
        arm_widths.append([w * step for w in widths])
        cubes = []
        for width in widths:
            parts = [weighted(V.filtered(e, width * step)) for e in exposures]
            snr = search_cube(grid, parts)
            searched = grid.covered.reshape(grid.shape)
            y, x = np.indices(grid.shape)
            free = searched & ~mask[np.minimum(y * GRID_BIN // 4, mask.shape[0] - 1),
                                    np.minimum(x * GRID_BIN // 4, mask.shape[1] - 1)]
            noise = S.measured_noise(snr, free if free.sum() >= S.MIN_FREE_SPAXELS else searched)
            snr /= np.where(noise > 0, noise, 1.0)[:, None, None]
            cubes.append(snr)
        for sign, store in ((1, found), (-1, flipped)):
            new = S.bank_candidates_from_cubes([sign * c for c in cubes], widths, wave, threshold)
            new = [c for c in new if c.npix >= MIN_NPIX]
            for c in new:
                c.arm = arm
            store.extend(new)
        verbose(f"  arm {arm + 1}: {len(exposures)} exposures, {sum(c.arm == arm for c in found)} candidates, "
                f"{sum(c.arm == arm for c in flipped)} sign-flipped")
        per_arm.append((grid, widths, step, wave))
        del cubes
    dwave = max([5.0] + [4 * p[2] for p in per_arm if p])
    found = S.merge_arm_candidates(found, dwave=dwave)
    flipped = S.merge_arm_candidates(flipped, dwave=dwave)

    everything = found + flipped
    signs = [1] * len(found) + [-1] * len(flipped)
    n_exp = max((len(a) for a in arms), default=0)
    snr_exp = np.full((len(everything), n_exp), np.nan, np.float32)
    ra, dec = np.zeros(len(everything)), np.zeros(len(everything))
    flags = np.zeros(len(everything), int)
    sky_rel = np.full(len(everything), np.nan)
    snr_plain = np.full(len(everything), np.nan)
    for arm, exposures in enumerate(arms):
        if per_arm[arm] is None:
            continue
        grid, widths, step, wave = per_arm[arm]
        mine = [i for i, c in enumerate(everything) if c.arm == arm]
        for width in widths:
            these = [i for i in mine if everything[i].template_fwhm_pix == width]
            if not these:
                continue
            parts = [weighted(V.filtered(e, width * step)) for e in exposures]
            plain = [weighted(V.filtered(dict(e, d=e["plain"]), width * step)) if "plain" in e else None
                     for e in exposures]
            for i in these:
                c = everything[i]
                position = c.iy * grid.shape[1] + c.ix
                snr_exp[i, :len(exposures)] = exposure_snr(grid, parts, position, c.iwave)
                if all(p is not None for p in plain):
                    num = den = 0.0
                    for p, (fw, w) in zip(grid.p, plain):
                        row = p.getrow(position)
                        num += float((row @ fw[:, c.iwave])[0])
                        den += float((row.multiply(row) @ w[:, c.iwave])[0])
                    snr_plain[i] = signs[i] * num / np.sqrt(den) if den > 0 else np.nan
        sky = [e["sky"] for e in exposures if "sky" in e]
        sky = np.median(sky, axis=0) if sky else None
        for i in mine:
            c = everything[i]
            position = c.iy * grid.shape[1] + c.ix
            ra[i], dec[i] = grid.ra[position], grid.dec[position]
            my, mx = min(c.iy * GRID_BIN // 4, mask.shape[0] - 1), min(c.ix * GRID_BIN // 4, mask.shape[1] - 1)
            flags[i] |= ON_BRIGHT_SOURCE * bool(mask[my, mx])
            if sky is not None:
                near = np.abs(wave - c.wave) <= 60
                sky_rel[i] = float(sky[c.iwave] / max(np.median(sky[near]), 1e-30))
            for e in exposures:
                close = np.hypot((e["ra"] - ra[i]) * grid.cosd, e["dec"] - dec[i]) * 3600 <= 2.0 * model.scale
                window = np.abs(e["wave"] - c.wave) <= 4
                if (e["narrow"][e["use"] & close][:, window] == signs[i]).any():
                    flags[i] |= NARROW_EVENT
        for sign in (1, -1):
            channels = np.array([everything[i].iwave for i in mine if signs[i] == sign])
            for i in mine:
                if signs[i] == sign and (np.abs(channels - everything[i].iwave) <= CROWDED_CHANNELS).sum() >= CROWDED_COUNT:
                    flags[i] |= CROWDED_WAVELENGTH

    # confirmation V1: the exposure score against shifted exposures, on the same (cleaned) fibres
    config = config or V.VerifyConfig()
    continuum = []
    if len(objects):
        wcs4 = S.rebin_wcs(WCS(fits.getheader(cube_files[0], 1)).celestial, 4)
        sky4 = wcs4.pixel_to_world(np.asarray(objects["x"], float), np.asarray(objects["y"], float))
        continuum = [(float(r), float(d), float(np.sqrt(max(a * b, 0.0))) * 2.0)   # arcsec, 4x binned
                     for r, d, a, b in zip(sky4.ra.deg, sky4.dec.deg, objects["a"], objects["b"])]
    air = [c.wave for c in everything]
    widths_A = [c.template_fwhm_pix * per_arm[c.arm][2] for c in everything]
    checked = V.verify_candidates(everything, list(zip(ra.tolist(), dec.tolist())), air, widths_A, signs,
                                  cube_files, continuum, config, arms=arms, arm_widths_A=arm_widths)
    rows = [dict(sign=s, wave=w, width=wd, snr=c.snr, ra=r.get("ra", ra[i]), dec=r.get("dec", dec[i]),
                 pos_error=r.get("pos_error", 0.0), score=r.get("score", np.nan), ts=r.get("ts", np.nan),
                 fixed=r["fixed"], absorption=r.get("absorption", False),
                 bright=config.bright_uncertain and bool(flags[i] & ON_BRIGHT_SOURCE))
            for i, (c, s, w, wd, r) in enumerate(zip(everything, signs, air, widths_A, checked["results"]))]
    if config.bright_uncertain:
        S.state_bright_share(mask, searched_area)
    verdicts, summary = V.judge(rows, checked["events"], alpha=config.alpha, n_shifts=config.n_shifts,
                                n_trials=checked["n_trials"], windows=checked["windows"],
                                high_resolution=checked["high_resolution"], psf=checked["psf"],
                                reach=checked["reach"], scale=checked["scale"], detection_threshold=threshold,
                                pool=V.load_pool(config.pool, checked["mode"]))
    results = checked["results"]
    for i, r in enumerate(results):
        flags[i] |= FIXED_WAVELENGTH * bool(r.get("fixed", False)) | ABSORPTION * bool(r.get("absorption", False))

    table = Table()
    table["id"] = np.arange(1, len(everything) + 1)
    table["RA"], table["DEC"] = ra, dec
    table["wave_A"] = np.array(air, float)
    table["width_A"] = np.array(widths_A, float)
    table["snr"] = np.array([c.snr for c in everything], float)
    table["sign"] = np.array(signs, int)
    table["on_parent"] = np.full(len(everything), -1, int)
    table["flags"] = flags
    table["arm"] = np.array([c.arm for c in everything], int)
    table["exp_snr"] = snr_exp * np.array(signs, np.float32)[:, None] if len(everything) else snr_exp
    table["exp_score"] = np.array([r.get("score", np.nan) for r in results], float)
    table["exp_cover2"] = np.array([r.get("cover2", np.nan) for r in results], float)
    table["sky_rel"] = sky_rel
    table["snr_plain_sky"] = snr_plain
    names = {}
    for arm, path in files:
        names.setdefault(arm, []).append(os.path.basename(path))
    for arm, mine in names.items():
        for k, name in enumerate(mine):
            table.meta[f"EXPF{arm}_{k}"] = name
    table.meta.update(MODE=mode, CLEAN="C2" if clean else "C0", SEARCH="S1", THRESH=threshold)
    confirm = Table()
    confirm["id"] = table["id"]
    confirm["status"] = np.array([v["outcome"] for v in verdicts], dtype="U12")
    confirm["reason"] = np.array([v["reason"] or r["reason"] for v, r in zip(verdicts, results)], dtype="U60")
    return dict(table=table, confirm=confirm, summary=summary, wcs=None, grid_bin=GRID_BIN)


def mark_parents(table: Table, parents_file: str) -> None:
    """``on_parent``: the value of the parent image (integers, with WCS) at each candidate; 0: blank sky."""
    with fits.open(parents_file) as hdul:
        hdu = next(h for h in hdul if h.data is not None and h.data.ndim == 2)
        image, wcs = np.asarray(hdu.data), WCS(hdu.header).celestial
    x, y = wcs.world_to_pixel_values(np.asarray(table["RA"], float), np.asarray(table["DEC"], float))
    x, y = np.round(x).astype(int), np.round(y).astype(int)
    inside = (x >= 0) & (y >= 0) & (x < image.shape[1]) & (y < image.shape[0])
    table["on_parent"] = np.where(inside, image[np.clip(y, 0, image.shape[0] - 1), np.clip(x, 0, image.shape[1] - 1)], 0)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cubes", nargs="+", help="the L1 stack cubes of one field (their single exposures are searched)")
    parser.add_argument("--out", required=True, help="output folder: candidates.fits and confirm_V1.fits")
    parser.add_argument("--clean", choices=("C0", "C2"), default="C0", help="C2: leave out narrow events, both signs")
    parser.add_argument("--parents", help="integer image of the seg2d parents, with WCS")
    parser.add_argument("--threshold", type=float, default=6.0)
    parser.add_argument("--field_filling", action="store_true", help="bright-source flag for a filled field")
    parser.add_argument("--bright_uncertain", action="store_true", help="confirm nothing on a bright source")
    args = parser.parse_args(argv)
    result = search_field(args.cubes, clean=args.clean == "C2", threshold=args.threshold,
                          field_filling=args.field_filling,
                          config=V.VerifyConfig(bright_uncertain=args.bright_uncertain))
    if args.parents and os.path.exists(args.parents):
        mark_parents(result["table"], args.parents)
    os.makedirs(args.out, exist_ok=True)
    result["table"].write(os.path.join(args.out, "candidates.fits"), overwrite=True)
    result["confirm"].write(os.path.join(args.out, "confirm_V1.fits"), overwrite=True)
    s = result["summary"]
    print(f"S1: {len(result['table'])} detections of both signs, {s['n_confirmed']} confirmed, "
          f"{s['n_uncertain']} uncertain")


if __name__ == "__main__":
    main()
