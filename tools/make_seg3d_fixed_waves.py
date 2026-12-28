#!/usr/bin/env python3
"""Make the table of fixed instrument wavelengths of the seg3d verification (py/PyAPS/data).

Input: seg3d candidate files written with ``--seg3d_verify True`` from many unrelated fields. A verified negative
detection (sign-flipped, exposure score above --min_score, not an absorption line) cannot be a source. Where
verified negatives of several unrelated fields fall at the same observed wavelength, far more often than a uniform
spread would give, that wavelength belongs to the instrument or the reduction.

    python tools/make_seg3d_fixed_waves.py <candidate files> --out py/PyAPS/data/ifu_seg3d_fixed_waves.ecsv

Run it on files made with an empty table (VerifyConfig(fixed_waves="none")) or with any table: the table does
not change the detections or their scores, only their outcomes. Do not use the fields the table is tested on.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy import stats

MIN_SCORE = 25.0              # exposure score of a verified negative (feasibility study on development data)
MIN_FIELDS = 3                # fewer unrelated fields at one wavelength never make a window
FALSE_WINDOWS = 0.05          # expected number of windows made by chance in the table of one mode
HALF_BIN_A = 5.0              # fields are counted within this of a wavelength, or 2 resolution elements if wider
UNRELATED_ARCMIN = 10.0       # fields closer than this on the sky count once
RESOLUTION = {"LOWRES": 2500.0, "HIGHRES": 20000.0}


def read_field(path):
    """(mode, ra, dec, wavelengths of the verified negatives, wavelength range searched) of one candidate file."""
    with fits.open(path) as hdul:
        header = hdul[1].header
        if "SEG3DFLIP" not in hdul or not header.get("SEG3DVER"):
            raise ValueError(f"{path}: not written with --seg3d_verify")
        data = hdul["SEG3DFLIP"].data
        mode = "HIGHRES" if "HIGH" in header["S3MODE"] else "LOWRES"
        keep = (np.nan_to_num(data["exp_score"], nan=0.0) > MIN_SCORE) & ~data["verify_absorption"]
        ranges = []
        for part in str(header["S3RANGE"]).split():
            lo, hi = part.split("-")
            ranges.append((float(lo), float(hi)))
        return mode, float(header["S3RA"]), float(header["S3DEC"]), np.sort(data["wave_A"][keep].astype(float)), ranges


def group_fields(positions):
    """index of the field of every file: files within UNRELATED_ARCMIN of a field's first file share it"""
    firsts, index = [], []
    for ra, dec in positions:
        for n, (r, d) in enumerate(firsts):
            if np.hypot((ra - r) * np.cos(np.radians(dec)), dec - d) * 60 < UNRELATED_ARCMIN:
                index.append(n)
                break
        else:
            index.append(len(firsts))
            firsts.append((ra, dec))
    return index, len(firsts)


def windows(waves, fields, n_fields, span_A, resolution):
    """(lo, hi, fields) of the fixed windows from the wavelengths of verified negatives and their field numbers."""
    waves, fields = np.asarray(waves, float), np.asarray(fields, int)
    if not len(waves):
        return []
    half = np.maximum(HALF_BIN_A, 2 * waves / resolution)
    near = [np.abs(waves - w) <= h for w, h in zip(waves, half)]
    counts = np.array([len(set(fields[m])) for m in near])
    inside = np.zeros(len(waves), bool)
    for _ in range(2):                  # the background rate is taken from the events outside the windows
        background = len({(int(f), int(w // (2 * h))) for w, f, h, i in zip(waves, fields, half, inside) if not i})
        expected = background * 2 * half / span_A
        chance = stats.poisson.sf(counts - 1, expected) * span_A / (2 * half)
        inside = (counts >= MIN_FIELDS) & (chance < FALSE_WINDOWS)
    merged = []
    for w in waves[inside]:
        pad = max(3.0, w / resolution)
        if merged and w - pad <= merged[-1][1]:
            merged[-1][1] = w + pad
        else:
            merged.append([w - pad, w + pad])
    out = []
    for lo, hi in merged:                           # a window itself holds events of MIN_FIELDS fields or more
        n = len(set(fields[(waves >= lo) & (waves <= hi)].tolist()))
        if n >= MIN_FIELDS:
            out.append((float(lo), float(hi), n))
    return out


def build(files):
    """the table of all modes present in the files"""
    fields_of = {}
    for path in files:
        mode, ra, dec, waves, ranges = read_field(path)
        fields_of.setdefault(mode, []).append((ra, dec, waves, ranges))
    rows = []
    for mode, entries in sorted(fields_of.items()):
        index, n_fields = group_fields([(e[0], e[1]) for e in entries])
        waves = np.concatenate([e[2] for e in entries])
        fields = np.concatenate([np.full(len(e[2]), i) for e, i in zip(entries, index)])
        covered = np.zeros(200000, bool)                                  # 0.1 A cells, searched by any field
        for e in entries:
            for lo, hi in e[3]:
                covered[int(lo * 10):int(hi * 10)] = True
        order = np.argsort(waves, kind="stable")
        for lo, hi, n in windows(waves[order], fields[order], n_fields, covered.sum() / 10, RESOLUTION[mode]):
            rows.append((mode, round(lo, 1), round(hi, 1), n, n_fields))
    table = Table(rows=rows or None, names=("mode", "lo_A", "hi_A", "n_fields", "n_searched"),
                  dtype=("U8", float, float, int, int))
    table.meta["comments"] = ["Observed wavelengths (air) where verified sign-flipped detections of unrelated fields",
                              "pile up. Nothing inside is confirmed by the seg3d verification.",
                              "Made by tools/make_seg3d_fixed_waves.py"]
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    table = build(args.files)
    table.write(args.out, format="ascii.ecsv", overwrite=True)
    print(f"{len(table)} windows written to {args.out}")
    for row in table:
        print(f"  {row['mode']:8s} {row['lo_A']:8.1f} - {row['hi_A']:8.1f}  {row['n_fields']} of {row['n_searched']} fields")
    return 0


if __name__ == "__main__":
    sys.exit(main())
