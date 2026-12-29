"""
Clickable sky map of a MOS field, coloured by one quantity: the counterpart of `spaxel_map.py` for fibres, used by the additional
map panels of the explorer.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from . import style


def source_map_figure(ra, dec, data, indices, *, title=None, colorbar_label="", colorscale="Viridis", vmin=None, vmax=None,
                      scale="linear", width=650, height=600):
    """The map of one quantity, one point per target, east to the left.

    Parameters
    ----------
    ra, dec : array
        Position of the targets (degrees).
    data : array
        The value of every target; targets without one are not shown.
    indices : array[int]
        The number (APS_ID) of every target. It becomes the `customdata` of the points: the page finds the selected target and
        the clicked one with it (assets/explorer_plots.js).
    vmin, vmax : float, optional
        The user's limits; without them see `style.auto_range`.
    scale : str
        One of `style.COLOR_SCALE_OPTIONS`. The hover text shows the real value with every scale.
    width : int or None
        None fills the width of the page.
    """
    ra, dec, data = (np.asarray(v, dtype=np.float64) for v in (ra, dec, data))
    indices = np.asarray(indices)
    use = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(data)
    ra, dec, data, indices = ra[use], dec[use], data[use], indices[use]
    vmin, vmax = style.auto_range(data, vmin, vmax, colorscale)
    colour, cmin, cmax = style.stretch_for_marker_color(data, vmin, vmax, scale)

    # The numbers go as a list: Dash cannot look up the clicked one in an array, which Plotly sends as packed binary.
    fig = go.Figure(go.Scatter(
        x=ra, y=dec, mode="markers", text=data, customdata=indices.tolist(), name="",
        marker=dict(size=7, color=colour, colorscale=colorscale, cmin=cmin, cmax=cmax, showscale=True,
                    colorbar=style.map_colorbar(colorbar_label, vmin, vmax, scale), line=dict(width=0.5, color="rgba(0,0,0,0.3)")),
        hovertemplate="RA=%{x:.5f}°  Dec=%{y:.5f}°<br>value=%{text:.4g}<br>APS_ID %{customdata}<extra></extra>",
    ))
    cos_dec = np.cos(np.radians(np.mean(dec))) if dec.size else 1.0
    lo, hi = (float(ra.min()), float(ra.max())) if ra.size else (0.0, 1.0)
    pad = (hi - lo) * 0.05 or 0.001
    base_layout = {k: v for k, v in style.BASE_LAYOUT.items() if k not in ("hovermode", "margin")}
    fig.update_layout(
        **base_layout, hovermode="closest", height=height, **({"autosize": True} if width is None else {"width": width}),
        title=dict(text=title, x=0.02, xanchor="left", y=0.98, yanchor="top", font=dict(size=14)),
        # a fixed range, not autorange="reversed", which would undo every zoom of the user at the next change
        xaxis=dict(title="RA (deg)", range=[hi + pad, lo - pad]),
        yaxis=dict(title="Dec (deg)", scaleanchor="x", scaleratio=1.0 / cos_dec if cos_dec else 1.0),
        margin=dict(l=60, r=20, t=40, b=45),
    )
    return fig
