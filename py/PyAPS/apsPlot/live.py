"""The version of a spectrum figure that the explorer sends to the browser.

The figure builders (`spectra.py` and the modules on top of it) also make the PNG files of the pipeline, so they stay as they are.
`live_figure` takes such a figure and prepares it for the web page:

* every array is sent once, however many panels show it, and fluxes travel in single precision, the precision of the FITS files;
* runs of exact zeros (the gaps between the detectors) are left empty instead of being drawn as lines down to zero;
* the flux range includes the lines that stand out of the noise, which the percentile range of the builder cuts off;
* panels with the same wavelengths zoom together;
* title, legend and panel titles get lines of their own above the first panel instead of lying on top of each other;
* the many small boxes of masked pixels of a panel become one shape, drawn behind the spectrum.

All samples are sent: nothing is thinned out. `assets/explorer_plots.js` puts the arrays back in place before Plotly sees the figure.
"""
import base64

import numpy as np
from scipy.ndimage import median_filter

GAP = 10          # this many exact zeros in a row are a gap, not a measurement
BLOCK = 128       # samples in which the local level and noise are measured
SIGNIFICANT = 6   # a line counts when it is this many times the local noise
SVG_MAX = 80000   # up to here Plotly draws lines faster as SVG, which needs no graphics card and none of the browser's few WebGL slots
NOISY = 4         # times the median noise of the spectrum
TALLEST = 3       # lines may widen the range of the continuum by this factor; "full range" on the page shows the rest


def gaps(y):
    """True where `y` belongs to a run of at least `GAP` exact zeros."""
    zero = np.concatenate(([False], np.asarray(y) == 0, [False]))
    edges = np.flatnonzero(zero[1:] != zero[:-1])
    out = np.zeros(len(zero) - 2, dtype=bool)
    for start, end in zip(edges[::2], edges[1::2]):
        if end - start >= GAP:
            out[start:end] = True
    return out


def flux_range(y, percentiles=(2, 98)):
    """The range of a flux axis: the percentiles of the spectrum with a margin, widened to the lines that stand out of the noise.
    None if there is nothing to show."""
    y = np.asarray(y, dtype=np.float64)
    y = y[np.isfinite(y)]
    if not y.size:
        return None

    def around(values):
        lo, hi = np.percentile(values, percentiles)
        return lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)

    lo, hi = around(y)
    blocks = len(y) // BLOCK
    if blocks < 4 or hi <= lo:
        return float(lo), float(hi)
    cut = y[:blocks * BLOCK].reshape(blocks, BLOCK)
    step = np.abs(cut[:, 3:] - cut[:, :-3])
    noise = 1.4826 / np.sqrt(2) * np.median(step, axis=1)
    # the ends of an arm, where the noise is many times that of the rest, count with their level but not with their noise
    quiet = noise <= NOISY * np.median(noise)
    lo, hi = around(np.concatenate([cut[quiet].ravel(), y[blocks * BLOCK:] if quiet[-1] else [], np.repeat(np.median(cut, axis=1), BLOCK // 4)]))
    if hi <= lo:
        return around(y)
    at = (np.arange(blocks) + 0.5) * BLOCK
    where = np.arange(len(y))
    noise = np.interp(where, at, noise)
    level = np.interp(where, at, np.median(cut, axis=1))
    # the median of 5 samples ignores single bad pixels: a line has at least 3 samples above the noise
    height = median_filter(y, size=5, mode="nearest") - level
    line = np.abs(height) > SIGNIFICANT * np.maximum(noise, 1e-30)
    if line.any():
        span = hi - lo
        margin = 0.05 * span
        hi = max(hi, min(y[line].max() + margin, hi + (TALLEST - 1) * span))
        lo = min(lo, max(y[line].min() - margin, lo - (TALLEST - 1) * span))
    return float(lo), float(hi)


class _Arrays:
    """The arrays of one figure, each kept once."""

    def __init__(self):
        self.sent = []
        self.known = {}

    def add(self, values, dtype):
        data = np.ascontiguousarray(values, dtype=dtype).tobytes()
        if (dtype, data) not in self.known:
            self.known[dtype, data] = len(self.sent)
            self.sent.append({"dtype": dtype, "bdata": base64.b64encode(data).decode("ascii")})
        return {"pyaps": self.known[dtype, data]}


def _array(value):
    return None if value is None or np.ndim(value) != 1 else np.asarray(value)


def _joined(shapes):
    """Boxes over the full height of the same panel, in the same style, as one shape."""
    out, groups = [], {}
    for shape in shapes:
        shape = shape.to_plotly_json()
        whole = shape.get("type") == "rect" and str(shape.get("yref", "")).endswith("domain") and (shape["y0"], shape["y1"]) == (0, 1)
        line = shape.get("line") or {}
        if not whole or line.get("width"):
            out.append(shape)
            continue
        key = (shape["xref"], shape["yref"], shape.get("fillcolor"), shape.get("opacity"))
        if key not in groups:
            groups[key] = dict(type="path", path="", xref=shape["xref"], yref=shape["yref"], fillcolor=shape.get("fillcolor"),
                               opacity=shape.get("opacity"), line=dict(width=0), layer="below")
            out.append(groups[key])
        x0, x1 = float(shape["x0"]), float(shape["x1"])
        groups[key]["path"] += f"M{x0:.8g},0L{x1:.8g},0L{x1:.8g},1L{x0:.8g},1Z"
    return out


def take_boxes(fig):
    """Takes the text tables out of the margins of an emission-line figure and returns their texts: the page shows them beside the
    plot, which then has the whole width."""
    notes = [a for a in fig.layout.annotations if a.font.family == "monospace" and a.width]
    if notes:
        fig.layout.annotations = [a for a in fig.layout.annotations if not (a.font.family == "monospace" and a.width)]
        fig.update_layout(height=fig.layout.height - fig.layout.margin.t + 60, margin=dict(l=60, r=30, t=60))
    return [note.text.replace("<br>", "\n") for note in notes]


def _heading(layout, named):
    """One line after the other above the first panel: title, legend, panel title. The panels keep their size."""
    lines = 0
    title = layout.get("title") or {}
    title = title.get("text") if isinstance(title, dict) else title
    if title:
        if len(title) > 55 and "<br>" not in title and " — " in title[20:]:
            title = "<br>".join(title.rsplit(" — ", 1))  # else it runs under the tool bar
        lines = 1 + title.count("<br>") + title.count("\n")
    above = 8 + max(24, 19 * lines)      # the tool bar of Plotly is beside the title and 24 pixels high
    legend = above
    if len(named) > 1:
        # it takes a second row when the page has no room for one: about 45 pixels for a line and 7 for a letter, on 850 pixels
        above += 24 * int(np.ceil(sum(45 + 7 * len(name) for name in named) / 850))
    first = 0
    layout["annotations"] = [a for a in layout.get("annotations", []) if a.get("text") != "Arm: bin"]  # a cube has no arms here
    for note in layout["annotations"]:
        note["text"] = str(note.get("text", "")).replace("\n", "<br>")
        note.pop("bgcolor", None)        # white and pastel boxes hide the text in the dark theme; the page puts its own colour
        if note.get("yref", "").endswith("domain") and note.get("y", 0) > 1:
            note.update(y=1.0, yanchor="bottom", x=0.0, xanchor="left")
            if note["yref"] == "y domain":
                first = max(first, 1 + note["text"].count("<br>"))
        elif note.get("textangle") and note.get("y") == 1:
            first = max(first, 5)        # names of emission lines, written upwards
    above += 15 * first + 6
    margin = layout.setdefault("margin", {})
    height = layout["height"] = (layout.get("height") or 320) + above - margin.get("t", 60)
    margin["t"] = above
    if title:
        layout["title"] = dict(text=title.replace("\n", "<br>"), x=0, xref="paper", xanchor="left", y=1 - (6 + 9 * (lines - 1)) / height, yref="container",
                               yanchor="top", font=dict(size=14))
    layout["legend"] = dict(orientation="h", x=0, xanchor="left", yref="container", y=1 - legend / height, yanchor="top")


def live_figure(fig, fit_all=False):
    """The figure as a dict for `dcc.Graph(figure=...)`; the width follows the page. `fit_all`: every panel is a spectrum, so the
    flux range is chosen here also where the builder set none."""
    arrays, traces, ranges, axes_of = _Arrays(), [], {}, {}
    # all lines of a figure or none: WebGL lines would cover the SVG ones
    svg = all(len(t.y) <= SVG_MAX for t in fig.data if t.mode == "lines" and t.y is not None)
    layout = fig.layout.to_plotly_json()
    layout.pop("width", None)
    layout["autosize"] = True
    panels = {}
    for trace in fig.data:
        panels.setdefault((trace.xaxis or "x", trace.yaxis or "y"), []).append(trace)
    empty = {}
    for key, members in panels.items():
        first = _array(members[0].y)
        empty[key] = gaps(first) if first is not None else None
    for trace in fig.data:
        key = trace.xaxis or "x", trace.yaxis or "y"
        spec = trace.to_plotly_json()
        x, y = _array(trace.x), _array(trace.y)
        if x is None or y is None or trace.type not in ("scatter", "scattergl") or x.dtype.kind not in "iuf" or y.dtype.kind not in "iuf":
            traces.append(spec)
            continue
        if trace.mode == "lines":
            if svg:
                spec["type"] = "scatter"
            blank = empty[key]
            if trace.fill == "tozeroy":
                y = np.nan_to_num(y, nan=0.0)  # else the filled area is drawn straight across the masked samples
            elif blank is not None and blank.any() and len(blank) == len(y):
                y = np.where(blank & (y == 0), np.nan, y)
        spec["x"] = arrays.add(x, "f8")
        spec["y"] = arrays.add(y, "f4")
        axes_of.setdefault(spec["x"]["pyaps"], [])
        if key[0] not in axes_of[spec["x"]["pyaps"]]:
            axes_of[spec["x"]["pyaps"]].append(key[0])
        name = "yaxis" + key[1][1:]
        given = (layout.get(name) or {}).get("range") is not None
        if given or (fit_all and trace.fill != "tozeroy" and trace.mode == "lines"):
            if name not in ranges:
                spec["meta"] = "measured"  # the page may smooth it; never a model
            ranges.setdefault(name, []).append(y)
        traces.append(spec)
    for name, shown in ranges.items():
        new = flux_range(shown[0])
        if new is None:
            continue
        lo, hi = new
        old = layout.setdefault(name, {}).get("range") or new
        span = max(old[1] - old[0], hi - lo)
        for model in shown[1:]:  # a model has no noise, so all of it belongs in view, within the same limit
            model = model[np.isfinite(model)]
            if model.size:
                hi = max(hi, min(float(model.max()), new[1] + span))
                lo = min(lo, max(float(model.min()), new[0] - span))
        layout[name]["range"] = [lo, hi]
    for same in axes_of.values():
        for axis in same[1:]:
            layout.setdefault("xaxis" + axis[1:], {})["matches"] = same[0]
    _heading(layout, [t.name for t in fig.data if t.name and t.showlegend is not False])
    layout["shapes"] = _joined(fig.layout.shapes)
    layout["meta"] = {"pyaps": arrays.sent}
    return {"data": traces, "layout": layout}
