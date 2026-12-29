"""
What the explorer sends over the network, apart from its callbacks: compression, browser caching, the logos, and an empty sky.

* Text answers (pages, scripts, callback results) are compressed. A plot or table answer shrinks by a factor 3 to 10, the scripts
  by 3 to 4; scripts are compressed once and the result is kept.
* Scripts and style sheets whose address changes with their content may be kept by the browser for a year. **Everything else keeps
  `no-store`**: pages, layouts and callback answers hold survey data of one session and must not stay in any cache.
* An address that does not exist answers 404. Dash itself answers every unknown address with the whole start page.
* `blank_sky_url` is an empty HiPS survey served by the explorer: the map always has a valid background and works without any sky
  server, which are asked only when somebody switches the sky image on.
"""

from __future__ import annotations

import gzip
import hashlib
import re
import struct
import threading
import zlib
from pathlib import Path

from flask import Response, request, send_file

_YEAR = "public, max-age=31536000, immutable"
_NEVER = "no-store, no-cache, must-revalidate, max-age=0"
_MIN_BYTES = 1024
_TEXT = ("text/", "application/json", "application/javascript", "image/svg+xml")

# Dash puts version and modification time in the address of its scripts: dash_core_components.v4_4_1m1764000000.js
_FINGERPRINT = re.compile(r"\.v[\w-]+m\d+\.")

_packed = {}
_packed_lock = threading.Lock()


def versioned(url, path):
    """`url` with a mark of the content of the file `path`, so that it falls under `_is_static`."""
    return f"{url}?v={hashlib.sha1(Path(path).read_bytes()).hexdigest()[:10]}"


def _is_static(path, prefix, args):
    """True for addresses that change whenever their content does."""
    rest = path[len(prefix):]
    if rest.startswith("_dash-component-suites/"):
        return bool(_FINGERPRINT.search(rest))
    if rest.startswith("assets/"):
        return "m" in args or "v" in args
    return rest.startswith("_static/") and "v" in args


def _accepts_gzip():
    return "gzip" in (request.headers.get("Accept-Encoding") or "").lower()


def _compress(response, static):
    if (response.status_code != 200 or response.headers.get("Content-Encoding") or not _accepts_gzip()
            or not (response.mimetype or "").startswith(_TEXT) or request.method == "HEAD"):
        return
    response.direct_passthrough = False
    data = response.get_data()
    if len(data) < _MIN_BYTES:
        return
    if static:
        key = request.full_path
        packed = _packed.get(key)
        if packed is None:
            packed = gzip.compress(data, compresslevel=6, mtime=0)
            with _packed_lock:
                _packed[key] = packed
    else:
        # level 1: the answers are mostly numbers, higher levels take several times longer for a few per cent
        packer = zlib.compressobj(1, zlib.DEFLATED, 31)
        packed = packer.compress(data) + packer.flush()
    response.set_data(packed)
    response.headers["Content-Encoding"] = "gzip"
    response.headers.pop("ETag", None)
    response.headers.add("Vary", "Accept-Encoding")


# --------------------------------------------------------------------------- #
# Files of the page: logos and the empty sky
# --------------------------------------------------------------------------- #

_BLANK_PROPERTIES = """creator_did          = ivo://PyAPS/P/blank
obs_title            = none
dataproduct_type     = image
hips_version         = 1.4
hips_frame           = equatorial
hips_order           = 3
hips_order_min       = 0
hips_tile_width      = 64
hips_tile_format     = png
hips_status          = public master clonable
"""


def _png(width, height):
    """A fully transparent PNG, written by hand so that no image library is needed."""
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    rows = b"".join(b"\0" + b"\0" * (4 * width) for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


_BLANK_TILE = _png(64, 64)


class Static:
    """The addresses of the explorer's own files, for use in the layout."""

    def __init__(self, prefix, data_dir):
        self.prefix, self.data_dir = prefix, Path(data_dir)
        self.blank_sky_url = f"{prefix}_static/sky"
        self._logos = {}

    def logo_url(self, filename):
        """Address of an image in the package's data folder, or None if it is not there."""
        path = self.data_dir / filename
        try:
            digest = hashlib.sha1(path.read_bytes()).hexdigest()[:10]
        except OSError:
            return None
        self._logos[filename] = path
        return f"{self.prefix}_static/logo/{filename}?v={digest}"

    def serve(self, name):
        if name.startswith("logo/"):
            path = self._logos.get(name[len("logo/"):])  # only what logo_url() has handed out
            return send_file(path) if path else Response(status=404)
        if name == "sky/properties":
            return Response(_BLANK_PROPERTIES, mimetype="text/plain")
        # (No Allsky.png: Aladin takes the tiles one by one then. One of another size than it expects makes it crash.)
        if re.fullmatch(r"sky/Norder\d+/Dir\d+/Npix\d+\.png", name):
            return Response(_BLANK_TILE, mimetype="image/png")
        return Response(status=404)


def install(server, prefix, static):
    """Add the above to the Flask `server`. Must come before the session hooks, so that its `after_request` runs last."""

    @server.after_request
    def _finish(response):
        path = request.path
        known = _is_static(path, prefix, request.args) and response.status_code in (200, 304)
        sky = path.startswith(static.blank_sky_url + "/") and response.status_code == 200
        if known or sky:
            response.headers["Cache-Control"] = _YEAR
            response.headers.pop("Pragma", None)
        else:
            response.headers["Cache-Control"] = _NEVER
            response.headers["Pragma"] = "no-cache"
        _compress(response, static=known)
        return response

    @server.before_request
    def _unknown_address():
        view_args = request.view_args or {}
        if request.endpoint and str(request.url_rule).endswith("/<path:path>") and set(view_args) == {"path"}:
            return Response("Not found", status=404, mimetype="text/plain")
        return None

    server.add_url_rule(f"{prefix}_static/<path:name>", "pyaps_static", static.serve)
