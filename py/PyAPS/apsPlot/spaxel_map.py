"""
Clickable IFU map of one quantity for mapviewer — port of the
matplotlib `plotMap` scatter (`mapviewer/plotData.py`) in the legacy
`aps_Mapviewer.py`.

Framework-agnostic: returns a `plotly.graph_objects.Figure`. Unlike the
legacy version, this actually wires up per-quantity colourscale
selection (the equivalent `selectColormap` helper existed in the legacy
code but was never called — every map used a hardcoded 'viridis').
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from scipy.spatial import cKDTree

from . import style


def select_colorscale(maptype: str) -> str:
    """Per-quantity colourscale, matching the *intent* of legacy's
    unused `selectColormap` helper (Plotly colourscale names, not
    matplotlib's — `RdBu_r`/`RdYlBu_r`/`Viridis` all exist natively in
    Plotly under the same names; `tab10` has no Plotly equivalent, so
    categorical maps (BIN_ID) fall back to a cyclical-looking `Turbo`).
    """
    if any(x in maptype for x in ("V_", "PPXF_V", "V_SFH", "V_Dif", "VRAD")):
        return "RdBu_r"
    if any(x in maptype for x in ("H3", "H4", "H5", "H6")):
        return "RdBu_r"
    if any(x in maptype for x in ("SIGMA_", "PPXF_SIGMA", "FLUX_", "AMPL_", "AON_", "AGE", "SNR", "NSPAX")):
        return "Viridis"
    if any(x in maptype for x in ("METALS", "ALPHA", "LS_", "FEH", "FERRE_MH")):
        return "RdYlBu_r"
    if any(x in maptype for x in ("DETECTION", "COMPONENT", "TIE_GROUP", "BIN_ID")):
        return "Turbo"
    return "Inferno"


NO_BIN = -2147483648  # a pixel of the image without a spaxel


def spaxel_image(x, y, size=None, finest=600):
    """Which spaxel covers each pixel of an image of the field: (number of the spaxel or -1 [rows, columns], x of the columns, y of
    the rows). A spaxel is a square of `size`; where squares overlap, the nearest one counts. Spaxels on a regular grid give one
    pixel each; those of dithered exposures, which are not on one, are drawn with four pixels per spaxel side."""
    positions = np.column_stack([x, y])
    apart = cKDTree(np.unique(np.round(positions, 3), axis=0)).query(np.round(positions, 3), k=2)[0][:, 1]
    apart = apart[np.isfinite(apart)]
    size = max(size or 0.0, float(np.median(apart)) if apart.size else 0.0) or 1.0
    low, high = positions.min(axis=0), positions.max(axis=0)
    cells = (positions - low) / size
    regular = np.abs(cells - np.round(cells)).max() < 0.1
    pixel = size if regular else max(size / 4, float((high - low + size).max()) / finest)
    edge = 0.0 if regular else size / 2 - pixel / 2
    axes = [np.arange(low[k] - edge, high[k] + edge + 0.01 * pixel, pixel) for k in (0, 1)]
    gx, gy = np.meshgrid(*axes)
    away, nearest = cKDTree(positions).query(np.column_stack([gx.ravel(), gy.ravel()]), p=np.inf, distance_upper_bound=size * 0.51)
    return np.where(np.isfinite(away), nearest, -1).reshape(gx.shape), axes[0], axes[1]


def spaxel_map_figure(x, y, data, indices, *, size=None, title=None, colorbar_label="", colorscale=None, vmin=None, vmax=None,
                      scale="linear", width=650, height=600):
    """The map of one quantity as an image, east to the left (`X` of the files grows to the west).

    Parameters
    ----------
    x, y : array
        Position of the spaxels (arcsec).
    data : array
        The value of every spaxel; one without a value is left empty.
    indices : array[int]
        The number of the bin of every spaxel. It becomes the `customdata` of the image: the page draws the outline of the
        selected bin from it (assets/explorer_plots.js).
    size : float, optional
        The side of a spaxel (arcsec), by default the distance between neighbours.
    colorscale : str, optional
        By default that of `select_colorscale(title)`.
    vmin, vmax : float, optional
        The user's limits; without them see `style.auto_range`.
    scale : str
        One of `style.COLOR_SCALE_OPTIONS`. The hover text shows the real value with every scale.
    width : int or None
        None fills the width of the page.
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    data, indices = np.asarray(data, dtype=np.float64), np.asarray(indices)
    if colorscale is None:
        colorscale = select_colorscale(title or "")
    vmin, vmax = style.auto_range(data, vmin, vmax, colorscale)
    colour, cmin, cmax = style.stretch_for_marker_color(data, vmin, vmax, scale)
    bar = style.map_colorbar(colorbar_label, vmin, vmax, scale)

    fig = go.Figure()
    if x.size:
        which, xs, ys = spaxel_image(x, y, size)
        covered = which >= 0
        pick = lambda values, empty: np.where(covered, values[which], empty)  # noqa: E731
        stretched = scale not in ("linear", None)
        fig.add_trace(go.Heatmap(
            x0=xs[0], dx=xs[1] - xs[0] if len(xs) > 1 else 1.0, y0=ys[0], dy=ys[1] - ys[0] if len(ys) > 1 else 1.0,
            z=pick(colour, np.nan).astype(np.float32), zmin=cmin, zmax=cmax, colorscale=colorscale, colorbar=bar,
            text=pick(data, np.nan).astype(np.float32) if stretched else None,
            customdata=pick(indices, NO_BIN).astype(np.int32), hoverongaps=False, name="",
            hovertemplate="x=%{x:.2f}″  y=%{y:.2f}″<br>value=%{" + ("text" if stretched else "z") + ":.4g}<br>bin %{customdata}<extra></extra>",
        ))
    base_layout = {k: v for k, v in style.BASE_LAYOUT.items() if k not in ("hovermode", "margin")}
    fig.update_layout(
        **base_layout, hovermode="closest", height=height, **({"autosize": True} if width is None else {"width": width}),
        # left of the tool bar, which is always at the right
        title=dict(text=title, x=0.02, xanchor="left", y=0.98, yanchor="top", font=dict(size=14)),
        xaxis=dict(title="X [arcsec], west to the right", showgrid=False, zeroline=False, constrain="domain"),
        yaxis=dict(title="Y [arcsec]", scaleanchor="x", showgrid=False, zeroline=False, constrain="domain"),
        margin=dict(l=60, r=20, t=40, b=45),
    )
    return fig
