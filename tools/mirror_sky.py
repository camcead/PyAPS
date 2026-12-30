#!/usr/bin/env python
"""Copy the colour image of the Digitized Sky Survey for the sky map of aps_explorer, so that a server needs no outside sky server.

    python tools/mirror_sky.py <folder> --dry-run         # how much is still to come
    python tools/mirror_sky.py <folder>                   # everything, can be stopped and started again
    python tools/mirror_sky.py <folder> --check                      # is every tile there and complete? asks no server
    export PYAPS_EXPLORER_SKY_DIR=<folder>                # for the explorer

The image is the HiPS ``CDS/P/DSS2/color``: JPEG tiles of 512 pixels. Every order doubles the resolution and takes three times the
space of all orders before it. Order 9 is the last one, with 0.8 arcsec per pixel. All tiles north of ``--dec-min`` are fetched in the
order of their number. So the server they come from learns nothing about the fields that somebody observes.

An order counts once all its tiles are there: only then is it entered in ``properties``, which tells the map how far it can zoom.

Permission: MAST gives the DSS under CC BY-NC-SA 4.0 (no commercial use, https://archive.stsci.edu/publishing/data-use); CDS gives
the tiles under ODbL 1.0 and allows one generation of copies from its own server (``clonableOnce``). The copy is therefore marked
``private mirror unclonable``: do not take it as the source of another public copy. The texts are written to ``LICENCE.txt``.
"""

import argparse
import http.client
import os
import re
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SOURCE = "https://alasky.cds.unistra.fr/DSS/DSSColor"
TILE_KB = {0: 60, 1: 50, 2: 45, 3: 42, 4: 55, 5: 74, 6: 90, 7: 97, 8: 83, 9: 66}  # measured on samples, for the estimate only

LICENCE = """Sky image: Digitized Sky Survey 2, colour, HiPS CDS/P/DSS2/color, copied from {source}

The Digitized Sky Surveys were produced at the Space Telescope Science Institute under U.S. Government grant NAG W-2166. The images are
based on photographic data obtained using the Oschin Schmidt Telescope on Palomar Mountain and the UK Schmidt Telescope. Rights: UK
SERC/PPARC (now STFC), Anglo-Australian Observatory Board, California Institute of Technology, AURA; by plate.
Licence of the images: CC BY-NC-SA 4.0, no commercial use. https://archive.stsci.edu/publishing/data-use
Colour composition and HEALPix tiles: CDS, CNRS/Universite de Strasbourg (A. Oberto, P. Fernique), ODbL 1.0.
"""


def centre_dec(order, tiles):
    """Declination of the centres of HEALPix tiles (nested numbers)."""
    nside = 1 << order
    face, inside = np.divmod(np.asarray(tiles, dtype=np.int64), nside * nside)
    diagonal = np.zeros_like(inside)  # x + y in the face; the bits of x and y alternate in the number
    for bit in range(order):
        diagonal += (((inside >> 2 * bit) & 1) + ((inside >> (2 * bit + 1)) & 1)) << bit
    ring = (face // 4 + 2) * nside - diagonal - 1
    z = np.where(ring < nside, 1 - ring ** 2 / (3 * nside ** 2),
                 np.where(ring > 3 * nside, -1 + (4 * nside - ring) ** 2 / (3 * nside ** 2), (2 * nside - ring) * 2 / (3 * nside)))
    return np.degrees(np.arcsin(z))


def tiles_of(order, dec_min):
    """The numbers of all tiles that reach north of `dec_min`."""
    tiles = np.arange(12 * 4 ** order)
    return tiles[centre_dec(order, tiles) > dec_min - 60 / (1 << order)]  # no tile is larger than that from centre to corner


def tile_path(order, tile):
    return f"Norder{order}/Dir{tile // 10000 * 10000}/Npix{tile}.jpg"


class Source:
    """One kept connection per thread, all together not more than `rate` requests per second."""

    def __init__(self, url, rate):
        self.parts, self._local = urllib.parse.urlsplit(url), threading.local()
        self._gap, self._next, self._lock = 1 / rate, 0.0, threading.Lock()

    def _wait(self):
        with self._lock:
            start = self._next = max(self._next + self._gap, time.monotonic())
        time.sleep(max(0.0, start - time.monotonic()))

    def get(self, name, tries=7):
        for attempt in range(tries):
            self._wait()
            try:
                link = getattr(self._local, "link", None)
                if link is None:
                    kind = http.client.HTTPSConnection if self.parts.scheme == "https" else http.client.HTTPConnection
                    link = self._local.link = kind(self.parts.netloc, timeout=60)
                link.request("GET", f"{self.parts.path}/{name}", headers={"User-Agent": "PyAPS-sky-mirror/1.0"})
                answer = link.getresponse()
                body = answer.read()
                if answer.status == 200:
                    return body
                if answer.status == 404:
                    return None
                raise OSError(f"status {answer.status}")
            except (OSError, http.client.HTTPException) as e:
                self._local.link = None
                if attempt == tries - 1:
                    raise OSError(f"{name}: {e}") from e
                time.sleep(5 * 2 ** attempt)  # in the end 5 minutes: a server that is busy or restarts


def write(path, body):
    part = path.with_name(path.name + ".part")
    part.write_bytes(body)
    os.replace(part, path)


def is_jpeg(body):
    return body is not None and body[:2] == b"\xff\xd8" and body[-2:] == b"\xff\xd9"


def write_properties(folder, original, order):
    text = original
    for key, value in (("hips_order", order), ("hips_status", "private mirror unclonable")):
        text = re.sub(rf"(?m)^({key}\s*=).*$", rf"\g<1> {value}", text)
    text = re.sub(r"(?m)^(hips_service_url|hips_estsize|hips_pixel_scale)\s*=.*\n", "", text)
    write(folder / "properties", text.encode())


def fetch_order(source, folder, order, dec_min, threads):
    """Fetch what is missing of one order. Returns the number of tiles that could not be had."""
    tiles = tiles_of(order, dec_min).tolist()
    for directory in sorted({t // 10000 for t in tiles}):
        (folder / f"Norder{order}/Dir{directory * 10000}").mkdir(parents=True, exist_ok=True)
    failed, count, size, t0, lock = [], 0, 0, time.time(), threading.Lock()

    def one(tile):
        nonlocal count, size
        if len(failed) > 100:  # the server is not well; leave it alone
            return
        path = folder / tile_path(order, tile)
        if not path.exists():
            try:
                body = source.get(tile_path(order, tile))
                if not is_jpeg(body):
                    raise OSError(f"{path.name}: " + ("not there" if body is None else "not a complete image"))
                write(path, body)
            except OSError as e:
                failed.append(str(e))
                return
            with lock:
                size += len(body)
        with lock:
            count += 1
            if count % 5000 == 0:
                print(f"  order {order}: {count} of {len(tiles)}, {size / 1e9:.1f} GB in {(time.time() - t0) / 60:.0f} min", flush=True)

    with ThreadPoolExecutor(threads) as pool:
        for start in range(0, len(tiles), 20000):  # in pieces, so that millions of waiting tasks do not fill the memory
            list(pool.map(one, tiles[start:start + 20000]))
    print(f"order {order}: {count} of {len(tiles)} tiles, {size / 1e9:.2f} GB new, {(time.time() - t0) / 60:.1f} min", flush=True)
    for line in failed[:5]:
        print("  " + line, flush=True)
    return len(tiles) - count


def check(folder, order, dec_min, threads):
    """Remove broken tiles of one order and return how many tiles are missing."""
    def good(tile):
        path = folder / tile_path(order, tile)
        try:
            with open(path, "rb") as f:
                start = f.read(2)
                f.seek(-2, os.SEEK_END)
                if is_jpeg(start + f.read()):
                    return True
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError:  # shorter than two bytes
            path.unlink()
        return False

    tiles, there = tiles_of(order, dec_min).tolist(), 0
    with ThreadPoolExecutor(threads) as pool:
        for start in range(0, len(tiles), 20000):
            there += sum(pool.map(good, tiles[start:start + 20000]))
    print(f"order {order}: {there} of {len(tiles)} tiles are there and complete", flush=True)
    return len(tiles) - there


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--max-order", type=int, default=9)
    p.add_argument("--dec-min", type=float, default=-40.0, help="southern limit in degrees (default -40, below what WEAVE can reach)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--rate", type=float, default=80, help="at most so many tiles per second (default 80)")
    p.add_argument("--source", default=SOURCE)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--check", action="store_true", help="look at the copy only; broken tiles are removed")
    args = p.parse_args()

    if args.dry_run:
        total = 0
        for order in range(args.max_order + 1):
            tiles = tiles_of(order, args.dec_min)
            gigabytes = len(tiles) * TILE_KB[order] / 1e6
            total += gigabytes
            print(f"order {order}: {len(tiles):8d} tiles, about {gigabytes:6.1f} GB, {206265 * 1.0233 / (512 * 2 ** order):5.1f} arcsec per pixel")
        print(f"together about {total:.0f} GB")
        return 0

    if args.check:
        missing = sum(check(args.folder, order, args.dec_min, args.threads) for order in range(args.max_order + 1))
        print("complete" if not missing else f"{missing} tiles missing: start again without --check")
        return 1 if missing else 0

    args.folder.mkdir(parents=True, exist_ok=True)
    source = Source(args.source, args.rate)
    original = source.get("properties").decode()
    if not re.search(r"(?m)^hips_frame\s*=\s*equatorial", original) or "unclonable" in original:
        sys.exit("this survey is not in equatorial tiles or may not be copied from this server")
    args.max_order = min(args.max_order, int(re.search(r"(?m)^hips_order\s*=\s*(\d+)", original)[1]))
    write(args.folder / "LICENCE.txt", LICENCE.format(source=args.source).encode())
    for order in range(args.max_order + 1):
        failed = fetch_order(source, args.folder, order, args.dec_min, args.threads)
        if failed:
            sys.exit(f"order {order}: {failed} tiles missing; start again to fetch them")
        write_properties(args.folder, original, order)
    print("all fetched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
