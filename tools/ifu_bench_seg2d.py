#!/usr/bin/env python
"""Run seg2d options of the IFU benchmark on one field (development tool; nothing of the pipeline is written).

    ifu_bench_seg2d.py <field_dir> <option[,option...]> <out_dir> [--obid N] [--sky today|min|zero]
                       [--noise variance|skyfibres|difference] [--field-parent] [--margin] [--stars FILE]

field_dir holds the stackcube_*.fit of one observation (the arms) and the single_*.fit they were made from. An option
is I0D1 to I3D3 (aps_ifu_segment_options), or "all". With one option the products go to out_dir, with several to
out_dir/<option>:

    patches.fits   one row per patch: id, RA_icrs, DEC_icrs, A_world, B_world, angle (the smallest ellipse around
                   the patch; full axes, deg), type,
                   parent_id (0: not inside another one), snr, flags (1 possible blend, 2 reaches the field edge),
                   rule, NPIX, OUTSIDE (share of the ellipse's data pixels outside the area), CENTRES_IN (other patch
                   centres inside the ellipse), SPAXELS (0-based y * nx + x on the cube grid; the area of the patch),
                   DETECTED_SPAXELS (the detected pixels, before any margin)
    segments.fits  the patches that are not inside another one (pixel = id), children.fits the others
    noise.fits     the S/N map of the detection
    run.json       thresholds, PSF, sky correction and level, code version

--sky: the level taken off each image before the detection. today (default): the clipped median of the image, as
the preparation does; on a field-filling galaxy that is the galaxy's own light. min: the lower of that and the
median of the sky fibres (light can only raise the image's level; the image is right where the object fibres sit
below the sky fibres). zero: nothing (the cube is sky subtracted; the slit residual from the sky fibres stays where
its gate accepts; only where the median of the image is then below zero by 3 times its error, which only a sky error can
make, that median is taken off), noise from the variance maps instead of the image, Gaussian thresholds.

--field-parent (off by default): where the light fills the field (aps_ifu_segment_options.field_filled, on the I1
image with --sky zero and the variance noise, whatever --sky and --noise say for the detection) one row is added with
the whole footprint (rule "field", type C, whatever fills the field). The other
rows are those of the same run without the flag; those not inside another patch name it as their parent. segments.fits
and children.fits stay as without the flag.

--noise (with --sky zero): variance (default) takes the variance maps alone; skyfibres adds the scatter of the sky
fibres (of one exposure, over the square root of the number of exposures), which holds what the variance does not:
the fibre-to-fibre residuals that dominate a white image; difference takes the noise from the exposure-difference
images, as the today and min choices do (the light of a galaxy cancels in them), and falls back to the variance with
one exposure.

--margin (off by default): every patch's pixels (SPAXELS) and ellipse take in a margin round the detected pixels (one
fibre diameter, or the PSF when wider; aps_ifu_exclusion). DETECTED_SPAXELS holds the pixels before the margin; for the
field row, whose SPAXELS are the whole footprint, those whose light is above the noise. run.json then says how much
area the margin adds and how much is left to the line search.

--stars (with --field-parent): csv with columns ra, dec (deg, ICRS, at the observing date) of secure foreground stars;
a circle of one PSF
radius around each is left out of the field parent.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from PyAPS import aps_cube_corrections, aps_ifu_collapse, aps_ifu_exclusion  # noqa: E402
from PyAPS import aps_ifu_noise, aps_ifu_seg3d                          # noqa: E402
from PyAPS import aps_ifu_segment as seg                                # noqa: E402
from PyAPS import aps_ifu_segment_options as options                    # noqa: E402

FLAGS = dict(sens_corr=True, mask_gaps=True, safe_mask_gaps=True)
EVERY = ["I%dD%d" % (i, d) for i in range(4) for d in (1, 2, 3)]


def version():
    try:
        return subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "describe", "--always", "--dirty"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class Field:
    """what the options share: the grid, the cube's spectra, the arm images, the PSF"""

    def __init__(self, directory, obid=None, sky="today", stars=None, noise="variance"):
        self.sky, self.levels, self.stars_file, self.noise_from = sky, [], stars, noise
        stacks = sorted(glob.glob(os.path.join(directory, "stackcube_*.fit")))
        if obid is not None:
            stacks = [f for f in stacks if str(fits.getheader(f).get("OBID")) == str(obid)]
        found = {str(fits.getheader(f).get("OBID")) for f in stacks}
        if len(found) != 1:
            raise SystemExit("%s: expected the cubes of one observation, found OBID %s" % (directory, sorted(found)))
        self.stacks, self.obid = stacks, found.pop()
        self.shape, self.header = aps_ifu_collapse.cube_grid(stacks)
        self.pixscale = float(np.sqrt(abs(np.linalg.det(WCS(self.header).celestial.pixel_scale_matrix)))) * 3600.0
        self.arms, self.ids = aps_ifu_collapse.load_arms(stacks, **FLAGS)
        white = self.grid(aps_ifu_collapse.collapse_spectra(self.arms).image)
        self.footprint = np.isfinite(white)
        self.outline = seg.field_outline(self.footprint)
        fwhm = aps_ifu_seg3d.estimate_psf_fwhm_pix(np.nan_to_num(white))
        fwhm = fwhm[0] if isinstance(fwhm, tuple) else fwhm
        psf = float(fwhm) * self.pixscale if fwhm and np.isfinite(fwhm) else seg.PSF_MIN_ARCSEC
        self.psf_pix = float(np.clip(psf, seg.PSF_MIN_ARCSEC, seg.PSF_MAX_ARCSEC)) / self.pixscale
        self.views = [(None, 0), (None, 1)]
        images, _nulls, _variances, _sigmas, _slit = self.channels(self.views, nulls=False)
        self.parts = [seg.arm_snr(i, self.psf_pix, self.outline) for i in images]

    def grid(self, values):
        return aps_ifu_collapse.to_grid(values, self.ids, self.shape)

    def channels(self, views, nulls=True, sky=None, noise=None):
        """(images, difference images, variances, sky errors, slit info) of the views of the cube; `sky` and `noise`
        default to those of the run"""
        sky, noise = sky or self.sky, noise or self.noise_from
        corrections, sigmas, slit = seg.slit_correction(self.stacks, self.header, self.shape, views=views, **FLAGS)
        ceilings = self.sky_fibres(views)[0] if sky == "min" else [np.inf] * len(views)
        extra = self.sky_fibres(views)[1] if sky == "zero" and noise == "skyfibres" else [0.0] * len(views)
        images, variances, self.levels = [], [], []
        eta = self.eta() if sky == "zero" else None
        for view, correction, sigma, ceiling, scatter in zip(views, corrections, sigmas, ceilings, extra):
            value = aps_ifu_collapse.collapse_view(self.arms, view)
            image = self.grid(value.image)
            have = np.isfinite(image)
            image = np.where(have, image + correction, np.nan)
            variances.append(np.where(have, self.grid(value.error) ** 2 + scatter ** 2, np.nan))
            if sky == "zero":
                level, median, error = options.zero_level(image, variances[-1], self.outline, float(sigma), eta)
                self.levels.append(dict(used=level, image=median, error=error))
                images.append(image - level)
                continue
            clean, _blank = aps_ifu_seg3d.prepare_white(image)
            back, _rms, _info = aps_ifu_seg3d.robust_background(clean, ~have, bw=64, bh=64)
            level = np.minimum(back.back(), ceiling)
            self.levels.append(dict(image=float(np.median(back.back())), used=float(np.median(level)),
                                    sky_fibres=float(ceiling) if np.isfinite(ceiling) else None))
            images.append(np.where(have, clean - level, np.nan))
        differences = [[] for _ in views]
        if nulls and (sky != "zero" or noise == "difference"):
            differences = seg.noise_images(self.stacks, images, self.header, None, self.pixscale, views=views, **FLAGS)
        return images, differences, variances, sigmas, slit

    def sky_fibres(self, views):
        """(median, noise) of the sky fibres in each view: the median of all of them (inf where there is none) and the
        robust scatter within one exposure over the square root of the number of exposures (0 where there is none)"""
        values = [[] for _ in views]
        for files in aps_ifu_noise.exposure_groups(self.stacks):
            arms, _ids, (_ra, _dec, targuse) = aps_ifu_collapse.load_arms(files, fibres=True, **FLAGS)
            for view, kept in zip(views, values):
                value = aps_ifu_collapse.collapse_view(arms, view).image
                kept.append(value[(targuse == "S") & np.isfinite(value)])
        joined = [np.concatenate(v) if v else np.array([]) for v in values]
        noise = []
        for kept in values:
            spread = [1.4826 * np.median(np.abs(k - np.median(k))) for k in kept if k.size > 2]
            noise.append(float(np.median(spread) / np.sqrt(len(spread))) if spread else 0.0)
        return [float(np.median(v)) if v.size else np.inf for v in joined], noise

    def eta(self):
        ys, xs = np.nonzero(self.footprint)
        return aps_cube_corrections.eta_by_size(str(aps_cube_corrections.reference_cube(self.stacks)),
                                                1 + ys * self.shape[1] + xs)

    def stars(self):
        """(mask, list) of the foreground stars of --stars inside the field"""
        mask = np.zeros(self.shape, bool)
        if not self.stars_file:
            return mask, None
        wcs = WCS(self.header).celestial
        yy, xx = np.indices(self.shape)
        used = []
        for row in Table.read(self.stars_file, format="ascii.csv"):
            x, y = wcs.all_world2pix(float(row["ra"]), float(row["dec"]), 0)
            near = np.hypot(xx - x, yy - y) <= self.psf_pix
            if (near & self.outline).any():
                mask |= near
                used.append([float(row["ra"]), float(row["dec"])])
        return mask, used

    def image_option(self, name):
        """(Channels, slit info) of I0 to I3"""
        if name in ("I0", "I1"):
            views, how = [(None, None)], "one"
        elif name == "I2":
            views, how = [(s, None) for s in options.SPECTRA], "max"
        else:
            ranges = [(float(w[0]), float(w[-1])) for w, _f, _i in self.arms]
            views, how = [(s, None) for s in options.bands(ranges)], "chi"
        images, nulls, variances, sigmas, slit = self.channels(views)
        if not all(nulls):
            nulls = [[] for _ in views]
        eta = None if any(nulls) else self.eta()
        levels = self.levels
        channels = options.Channels(self.outline, seg.NOISE_WINDOW_PSF * self.psf_pix, images, nulls, variances,
                                    how=how, plain=name == "I0", eta=eta, sigma_sky=float(np.mean(sigmas)))
        return channels, dict(slit=slit, levels=levels)


def write(field, out, patches, snr, info, whole=None, margin=None, zero=None):
    """patches.fits, the maps and run.json of one option. margin: arcsec round the detected pixels (None: none);
    zero: (white image without a sky level, its error, its exposure-difference images) for what is left to the line
    search"""
    out.mkdir(parents=True, exist_ok=True)
    kept, found, _map = seg.areas(patches, field.footprint, field.outline, field.psf_pix)
    wcs = WCS(field.header).celestial
    frame = str(field.header.get("RADESYS", "ICRS")).strip().lower()
    rows = []
    parents, children = np.zeros(field.shape, np.int32), np.zeros(field.shape, np.int32)
    inner = len(found)
    if whole is not None:                                   # the field parent is the last row, over everything
        region = whole["region"] & field.footprint
        edge = field.outline & ~ndimage.binary_erosion(field.outline)
        kept = kept + [whole]
        found = found + [dict(region=region, rule=whole["rule"], truncated=bool((region & edge).any()), parent=-1,
                              blend=False)]
    taken, seen = np.zeros(field.shape, bool), np.zeros(field.shape, bool)
    for k, (patch, area) in enumerate(zip(kept, found)):
        detected = region = area["region"]
        if k >= inner:
            detected = whole["detected"] & field.footprint
        elif margin:
            grown = aps_ifu_exclusion.grow(detected, margin / field.pixscale) & field.outline
            region = grown & field.footprint
        x, y, a, b, angle = seg.enclosing_ellipse(grown if margin and k < inner else region, field.pixscale)
        inside = seg.inside_ellipse(field.shape, x, y, a, b, angle, field.pixscale) & field.footprint
        outside = 1.0 - (inside & region).sum() / max(int(inside.sum()), 1)
        others = sum(bool(inside[int(round(o["y"])), int(round(o["x"]))])
                     for j, o in enumerate(kept[:inner]) if j != k)
        ra, dec = wcs.all_pix2world(x, y, 0)
        place = SkyCoord(float(ra) * u.deg, float(dec) * u.deg, frame=frame).icrs
        parent = area["parent"] + 1
        if k < inner:                                       # the maps are those of the detection alone
            (children if parent else parents)[detected] = k + 1
            if whole is not None and not parent:
                parent = inner + 1
        if k < inner:
            taken |= region
            seen |= detected
        rows.append((k + 1, place.ra.deg, place.dec.deg, a / 3600.0, b / 3600.0, angle, "T" if k < inner else "C",
                     parent, float(np.max(snr[area["region"]])), int(area["blend"]) + 2 * int(area["truncated"]),
                     area["rule"], int(region.sum()), float(outside), int(others),
                     np.flatnonzero(region).astype(np.int32), np.flatnonzero(detected).astype(np.int32)))
    names = ("id", "RA_icrs", "DEC_icrs", "A_world", "B_world", "angle", "type", "parent_id", "snr", "flags", "rule",
             "NPIX", "OUTSIDE", "CENTRES_IN", "SPAXELS", "DETECTED_SPAXELS")
    columns = list(zip(*rows)) if rows else [[] for _ in names]
    formats = ("K", "D", "D", "D", "D", "D", "1A", "K", "E", "K", "8A", "K", "E", "K", "PJ()", "PJ()")
    cards = []
    for name, form, values in zip(names, formats, columns):
        if form == "PJ()":
            array = np.empty(len(values), dtype=object)
            array[:] = list(values)
        else:
            array = np.array(values, dtype="U8" if "A" in form else None)
        cards.append(fits.Column(name=name, format=form, array=array))
    table = fits.BinTableHDU.from_columns(cards, name="PATCHES")
    if margin:
        table.header[aps_ifu_exclusion.MARGIN_CARD] = round(margin, 3)
    table.writeto(out / "patches.fits", overwrite=True)
    if zero is not None:
        spaxel = field.pixscale ** 2
        excluded = aps_ifu_exclusion.exclude_map(out / "patches.fits", field.header, field.shape, image=zero[0],
                                                 error=zero[1], psf_arcsec=field.psf_pix * field.pixscale,
                                                 noise_images=zero[2])
        info.update(margin_arcsec=margin, margin_area_arcsec2=round(float((taken & ~seen).sum()) * spaxel, 1),
                    field_area_arcsec2=round(float(field.footprint.sum()) * spaxel, 1),
                    left_for_seg3d_arcsec2=round(float((field.footprint & ~excluded).sum()) * spaxel, 1))
    for filename, image in (("segments.fits", parents), ("children.fits", children),
                            ("noise.fits", snr.astype(np.float32))):
        fits.writeto(out / filename, image, field.header, overwrite=True)
    info.update(n_patches=len(rows), n_children=int(sum(r[7] > 0 for r in rows)),
                n_blend=int(sum(r[9] & 1 for r in rows)), n_truncated=int(sum(bool(r[9] & 2) for r in rows)),
                nx=field.shape[1], ny=field.shape[0])
    (out / "run.json").write_text(json.dumps(info, indent=1, sort_keys=True))
    return Table(rows=[r[:-2] for r in rows], names=names[:-2]) if rows else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("field_dir")
    parser.add_argument("option")
    parser.add_argument("out_dir")
    parser.add_argument("--obid")
    parser.add_argument("--sky", choices=("today", "min", "zero"), default="today")
    parser.add_argument("--stars")
    parser.add_argument("--field-parent", action="store_true")
    parser.add_argument("--margin", action="store_true")
    parser.add_argument("--noise", choices=("variance", "skyfibres", "difference"), default="variance")
    args = parser.parse_args()
    wanted = EVERY if args.option == "all" else args.option.split(",")
    unknown = [o for o in wanted if o not in EVERY]
    if unknown:
        parser.error("unknown option %s; use %s or all" % (unknown, " ".join(EVERY)))

    start = time.time()
    field = Field(args.field_dir, args.obid, args.sky, args.stars, args.noise)
    built, first = {}, {}

    def image(name):
        if name not in built:
            built[name] = field.image_option(name)
        return built[name]

    def detection(name, how):
        if (name, how) not in first:
            first[(name, how)] = options.detect(how, image(name)[0], field.psf_pix, field.parts)
        return first[(name, how)]

    for option in wanted:
        began = time.time()
        name, how = option[:2], option[2:]
        channels, record = image(name)
        patches, snr, thresholds = detection(name, how)
        if name == "I3":
            reference, snr_first, _t = detection("I1", how)
            patches = options.area_from_first(patches, reference, snr_first)
            snr = snr_first
        info = dict(option=option, obid=field.obid, cubes=[os.path.basename(f) for f in field.stacks],
                    thresholds={k: round(v, 2) for k, v in thresholds.items()},
                    psf_arcsec=field.psf_pix * field.pixscale, sigma_sky=channels.sigma_sky,
                    noise_images=len(channels.nulls[0]), arms=len(field.parts), code=version(),
                    slit=record["slit"], sky=args.sky, noise_from=args.noise, sky_levels=record["levels"],
                    casuvers=str(fits.getheader(field.stacks[0]).get("CASUVERS", "")))
        whole, zero, margin = None, None, None
        if args.margin:
            margin = aps_ifu_exclusion.margin_arcsec(field.psf_pix * field.pixscale)
        if args.field_parent or args.margin:
            images, nulls, variances, sigmas, _slit = field.channels([(None, None)], nulls=True, sky="zero",
                                                                     noise="difference")
            zero = (images[0], np.sqrt(variances[0]), nulls[0])     # nulls: empty with one exposure
        if args.field_parent:
            filled, sectors = options.field_filled(zero[0], variances[0], field.outline, float(sigmas[0]),
                                                   field.eta(), field.pixscale)
            info.update(field_parent=True, field_filled=bool(filled),
                        sectors=[[round(v, 3), round(e, 3)] for v, e in sectors])
            if filled:
                mask, used = field.stars()
                whole = options.field_patch(zero[0], field.outline, field.psf_pix, mask)
                whole["detected"] = aps_ifu_exclusion.lit_pixels(zero[0], zero[1], field.outline, field.psf_pix,
                                                              noise_images=zero[2]) & ~mask
                info.update(stars_left_out=used,
                            smooth_share=round(options.smooth_share(zero[0], whole["region"], field.psf_pix), 3),
                            covered_share=round(float((whole["region"] & field.footprint).sum()
                                                      / field.footprint.sum()), 3))
        out = Path(args.out_dir) if len(wanted) == 1 else Path(args.out_dir) / option
        write(field, out, [dict(p) for p in patches], snr, info, whole, margin, zero)
        print("BENCH %s obid %s: %d patches (%d inside another, %d possible blends), thresholds %s, %.0f s (%.0f s since "
              "start)" % (option, field.obid, info["n_patches"], info["n_children"], info["n_blend"],
                          info["thresholds"], time.time() - began, time.time() - start), flush=True)


if __name__ == "__main__":
    main()
