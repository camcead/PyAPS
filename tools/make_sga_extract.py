"""Make the galaxy table of ``seg2d_galaxy_table`` from the Siena Galaxy Atlas 2020. No catalogue is shipped.

usage: python tools/make_sga_extract.py OUT.csv [--sga SGA-2020.fits]

Without ``--sga`` the file is downloaded (about 0.7 GB) to the folder of OUT. It is checked against the checksum
below. Kept: D26 >= 1 arcmin (smaller galaxies cannot fill half a LIFU field) and Dec >= -35 deg (below what is
observed from La Palma). Columns: ra, dec [deg], d26 [arcmin], ba, pa [deg E of N]. A record of source, date and
checksums is written to OUT.json.

Source and acknowledgement: Moustakas et al. 2023, ApJS 269, 3 (arXiv:2307.04888); conditions of use at
https://www.legacysurvey.org/sga/sga2020 (read them before sharing the file made here).
"""
import argparse
import datetime
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
from astropy.io import fits

URL = "https://portal.nersc.gov/project/cosmo/data/sga/2020/SGA-2020.fits"
SHA256 = "f5af6dd009bb69bd46f305a3fe330f4d4213171fb68ff7fc7cd7f69ba9438ef5"
MIN_D26 = 1.0      # arcmin
MIN_DEC = -35.0    # deg


def checksum(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def extract(columns):
    """the kept rows as csv lines, in a fixed order, from the columns RA, DEC, D26, BA, PA"""
    ra, dec, d26, ba, pa = (np.asarray(columns[c], float) for c in ("RA", "DEC", "D26", "BA", "PA"))
    keep = np.flatnonzero((d26 >= MIN_D26) & (dec >= MIN_DEC))
    lines = ["ra,dec,d26,ba,pa"]
    for i in keep[np.lexsort((dec[keep], ra[keep]))]:
        lines.append("%.6f,%.6f,%.3f,%.2f,%.1f" % (ra[i], dec[i], d26[i], ba[i] if ba[i] > 0 else 1.0,
                                                   pa[i] if np.isfinite(pa[i]) else 0.0))
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--sga", type=Path, help="a copy of SGA-2020.fits already downloaded")
    args = parser.parse_args(argv)
    source = args.sga
    if source is None:
        source = args.out.with_name("SGA-2020.fits")
        if not source.exists():
            part = source.with_suffix(".part")
            print("downloading %s" % URL)
            urllib.request.urlretrieve(URL, part)
            part.replace(source)
    found = checksum(source)
    if found != SHA256:
        raise SystemExit("%s has checksum %s, expected %s" % (source, found, SHA256))
    with fits.open(source, memmap=True) as hdus:
        lines = extract(hdus["ELLIPSE"].data)
    args.out.write_text("\n".join(lines) + "\n")
    record = dict(source=URL, release="SGA-2020", source_sha256=found, sha256=checksum(args.out),
                  rows=len(lines) - 1, min_d26_arcmin=MIN_D26, min_dec_deg=MIN_DEC,
                  date=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                  citation="Moustakas et al. 2023, ApJS 269, 3 (arXiv:2307.04888)")
    Path(str(args.out) + ".json").write_text(json.dumps(record, indent=1) + "\n")
    print("%d galaxies written to %s" % (record["rows"], args.out))


if __name__ == "__main__":
    main()
