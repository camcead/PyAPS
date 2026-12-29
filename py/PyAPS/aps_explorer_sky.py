"""
The points of the sky map in the form the browser gets them (see assets/explorer_sky.js for the other side).

Positions go out once per dataset, as binary arrays. A change of colours sends one byte per point: its place in a table of 255
colours, or `NO_VALUE` for a point whose quantity is not defined. Such a point is drawn grey; it used to get the colour of the lowest
value, which reads as a measurement.
"""

from __future__ import annotations

import base64
import hashlib

import numpy as np
import plotly.colors as pc

from PyAPS.apsPlot import style

N_COLOURS = 255
NO_VALUE = 255


def pack(array, dtype):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def colour_table(colorscale):
    return pc.sample_colorscale(colorscale, [i / (N_COLOURS - 1) for i in range(N_COLOURS)])


def colour_levels(values, vmin, vmax, scale="linear"):
    """The place of every value in the colour table for the range `vmin`..`vmax`; values outside get the end colours."""
    values = np.asarray(values, dtype=np.float64)
    known = np.isfinite(values)
    levels = np.full(len(values), NO_VALUE, dtype=np.uint8)
    frac = np.clip((values[known] - vmin) / ((vmax - vmin) or 1.0), 0.0, 1.0)
    levels[known] = np.rint(style.apply_color_scale(frac, scale) * (N_COLOURS - 1)).astype(np.uint8)
    return levels


class SkyPoints:
    """Ids, positions and colours of the points that have a position."""

    def __init__(self, items, ra, dec, levels, lut, *, square=False, size_deg=None):
        ra, dec = np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
        here = np.isfinite(ra) & np.isfinite(dec)
        self.items, self.ra, self.dec = np.asarray(items)[here].astype(np.int32), ra[here], dec[here]
        self.levels, self.lut = np.asarray(levels, dtype=np.uint8)[here], list(lut)
        self.square, self.size_deg = square, size_deg

    def __len__(self):
        return len(self.items)

    def colours(self):
        """The colour of every point (None: no value)."""
        return [None if k == NO_VALUE else self.lut[k] for k in self.levels]

    def payload(self, *, true_size=False, positions=True):
        """What the browser gets. Without `positions` it applies the colours to the points it has under the same `key`."""
        places = self.items.tobytes(), self.ra.tobytes(), self.dec.tobytes()
        out = dict(key=hashlib.sha1(b"".join(places)).hexdigest(), n=len(self), levels=pack(self.levels, "u1"), lut=self.lut,
                   square=self.square, size_deg=self.size_deg, true_size=bool(true_size))
        if positions:
            out.update(items=pack(self.items, "<i4"), ra=pack(self.ra, "<f8"), dec=pack(self.dec, "<f8"))
        return out
