"""
FWHM diagnostic figures for aps_l1_preview — port of
`L1_preview_interactive.plot_fwhm_all_fibers` (win5, overview) and
`plot_fwhm_detailed` (win6, detail) in the legacy `aps_l1_preview.py`.

Framework-agnostic: both return `plotly.graph_objects.Figure`. FWHM
values themselves are not computed here (same as legacy — they come
from `APSOB.get_fwhm()`'s cached interpolators); these functions only
render arrays the caller has already evaluated.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import style


def _hsv_color(i, n):
    """Distinct per-fiber colour, same HSV-spaced scheme as legacy's
    `QColor.fromHsv(hue, 200, 200)` (hue = i*360/n)."""
    import colorsys
    hue = (i * 360.0 / max(n, 1)) % 360.0
    r, g, b = colorsys.hsv_to_rgb(hue / 360.0, 200 / 255.0, 200 / 255.0)
    return f"rgb({int(r*255)},{int(g*255)},{int(b*255)})"


_MAX_CLOUD_FIBERS = 1000  # a full MOS field (960 fibres) is shown complete
_CLOUD_POINTS = 250  # at most, per background curve; the global and the highlighted one keep all their points
_CLOUD_ERROR = 0.002  # of the range of the panel (half a pixel): how far a background curve may be from the full one


def _knots(y, tolerance, most):
    """The samples from which straight lines follow every row of `y` to within `tolerance`."""
    known = np.isfinite(y).all(axis=1)
    y = y[known] if known.any() else np.nan_to_num(y)
    where = np.arange(y.shape[1])
    knots = [0, len(where) - 1]
    while len(knots) < min(most, len(where)):
        right = np.clip(np.searchsorted(knots, where), 1, len(knots) - 1)
        a, b = np.array(knots)[right - 1], np.array(knots)[right]
        line = y[:, a] + (y[:, b] - y[:, a]) * ((where - a) / (b - a))
        error = np.abs(line - y).max(axis=0)
        # one new sample in every interval that is not good enough yet
        new = {int(i) for lo, hi in zip(knots[:-1], knots[1:]) for i in [lo + int(np.argmax(error[lo:hi + 1]))] if error[i] > tolerance}
        if not new:
            break
        knots = sorted(set(knots) | new)
    return np.array(knots)


def _cloud(wave, curves, max_curves):
    """All background curves of one arm as a single line with gaps, instead of one trace per fibre (up to 1000 traces and 20 MB per
    figure). Fibres that share one curve, as all spaxels of a stacked cube do, are drawn once. Returns x, y, the number of curves
    drawn and the number of distinct ones."""
    curves = list({id(c): c for c in curves if c is not None}.values())
    if not curves:
        return None, None, 0, 0
    n_distinct = len(curves)
    curves = curves[::max(1, -(-n_distinct // max_curves))]
    step = max(1, len(wave) // _CLOUD_POINTS)
    pick = np.unique(np.append(np.arange(0, len(wave), step), len(wave) - 1))
    y = np.stack([np.asarray(c, dtype=np.float32)[pick] for c in curves])
    keep = _knots(y, _CLOUD_ERROR * float(np.ptp(y[np.isfinite(y)])) if np.isfinite(y).any() else 0.0, _CLOUD_POINTS)
    pick, y = pick[keep], y[:, keep]
    gap = np.full((len(curves), 1), np.nan, dtype=np.float32)
    y = np.hstack([y, gap]).ravel()
    x = np.tile(np.append(np.asarray(wave, dtype=np.float32)[pick], np.nan), len(curves))
    return x, y, len(curves), n_distinct


def fwhm_overview_figure(arm_names, wavelength_grids, fiber_fwhm, global_fwhm,
                          aps_ids, *, highlighted_aps_id=None, mode_label=None,
                          height_per_row=260, width=900, max_cloud_fibers=_MAX_CLOUD_FIBERS):
    """Build the FWHM overview figure: one panel per arm, each showing
    every fiber's FWHM curve as a thin translucent gray line (the
    "cloud"), a bold black global-FWHM curve on top, and — if
    `highlighted_aps_id` is given — that fiber's curve redrawn bold and
    coloured.

    Parameters
    ----------
    arm_names : sequence[str]
    wavelength_grids : sequence[array]
        Per-arm wavelength grid the FWHM curves were evaluated on.
    fiber_fwhm : dict[int, sequence[array or None]]
        Per-fiber (keyed by APS_ID), per-arm FWHM values.
    global_fwhm : sequence[array]
        Per-arm global (all-fibre) FWHM values.
    aps_ids : sequence[int]
        Fibre APS_IDs, in the same order used to colour-index
        `_hsv_color` (must be stable across calls for consistent colours).
    max_cloud_fibers : int
        Caps how many distinct curves the background shows — see the
        comment below for why this exists at all.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    n_arms = len(arm_names)
    fig = make_subplots(rows=n_arms, cols=1, vertical_spacing=0.12)
    n_fibers = len(aps_ids)

    # The number of curves is capped because a cube can have 30,000 spaxels with a curve each: that figure would be close to a
    # gigabyte of JSON, which has broken connections and the server before. Curves shared by several fibres count once, so for a
    # stacked cube nothing is left out. The highlighted fibre is drawn separately and never falls under the cap.
    n_shown = n_fibers
    for row, arm in enumerate(arm_names, start=1):
        wave = wavelength_grids[row - 1]
        x, y, n_curves, n_distinct = _cloud(
            wave, [fiber_fwhm[a][row - 1] for a in aps_ids if fiber_fwhm.get(a) is not None], max_cloud_fibers)
        if n_curves < n_distinct:
            n_shown = min(n_shown, n_curves)
        if x is not None:
            fig.add_trace(go.Scattergl(
                x=x, y=y, mode="lines", connectgaps=False,
                line=dict(color="rgba(100,100,100,0.25)", width=0.7),
                showlegend=False, hoverinfo="skip",
            ), row=row, col=1)

        gv = global_fwhm[row - 1] if row - 1 < len(global_fwhm) else None
        if gv is not None:
            fig.add_trace(go.Scattergl(
                x=wave, y=gv, mode="lines",
                # Reverted to plain "black" — see apsPlot.style.
                # DATA_COLOR's own comment for why: dark-mode
                # trace-colour visibility is now handled client-side
                # (explorer_ui.js's themePlotlyFigures) instead of at
                # the shared Python source, which pipeline diagnostic
                # exports also depend on.
                line=dict(color="black", width=3),
                name="Global FWHM", legendgroup="global",
                showlegend=(row == 1),
            ), row=row, col=1)

        if highlighted_aps_id is not None and highlighted_aps_id in fiber_fwhm:
            vals = fiber_fwhm[highlighted_aps_id]
            if vals[row - 1] is not None:
                idx = list(aps_ids).index(highlighted_aps_id)
                fig.add_trace(go.Scattergl(
                    x=wave, y=vals[row - 1], mode="lines",
                    line=dict(color=_hsv_color(idx, n_fibers), width=2.5),
                    name=f"Fibre {highlighted_aps_id}", legendgroup="highlight",
                    showlegend=(row == 1),
                ), row=row, col=1)

        fig.update_yaxes(title_text="FWHM [Å]", row=row, col=1)
        fig.add_annotation(
            text=f"<b>{arm}</b>", xref="x domain", yref="y domain",
            x=0.01, y=0.98, showarrow=False, xanchor="left", yanchor="top",
            font=dict(size=11), bgcolor="rgba(255,255,255,0.7)", row=row, col=1,
        )
        if row == n_arms:
            fig.update_xaxes(title_text="Wavelength [Å]", row=row, col=1)

    base_layout = {k: v for k, v in style.BASE_LAYOUT.items() if k != "margin"}
    title = "FWHM Overview"
    if mode_label:
        title += f" — {mode_label}"
    if n_shown < n_fibers:
        title += f" — showing {n_shown:,} of {n_fibers:,} fibres"
    if highlighted_aps_id is not None:
        title += f" — Fibre {highlighted_aps_id} highlighted"
    fig.update_layout(
        **base_layout,
        title=title,
        width=width, height=max(300, height_per_row * n_arms),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def fwhm_detail_figure(arm_names, wavelength_grids, fiber_fwhm, global_fwhm,
                        raw_points, aps_id, *, height_per_row=260, width=900):
    """Build the per-fibre detailed FWHM inspection figure: per arm, a
    dashed gray global-FWHM curve, a bold blue interpolated fibre-FWHM
    curve, and up to 3 scatter categories of raw arc-line measurements
    (used / excluded / large-residual).

    Parameters
    ----------
    raw_points : sequence[dict or None]
        Per-arm dict with keys `wavelengths`, `fwhm`, `weights`
        (optional), `residuals` (optional) — same fields as legacy's
        `meta[setup]['fwhm']['fiber_file_fits'][file]`.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    n_arms = len(arm_names)
    fig = make_subplots(rows=n_arms, cols=1, vertical_spacing=0.12)

    for row, arm in enumerate(arm_names, start=1):
        wave = wavelength_grids[row - 1]

        gv = global_fwhm[row - 1] if row - 1 < len(global_fwhm) else None
        if gv is not None:
            fig.add_trace(go.Scattergl(
                x=wave, y=gv, mode="lines",
                line=dict(color="rgb(150,150,150)", width=2, dash="dash"),
                name="Global FWHM", legendgroup="global", showlegend=(row == 1),
            ), row=row, col=1)

        fv = fiber_fwhm[row - 1] if row - 1 < len(fiber_fwhm) else None
        if fv is not None:
            fig.add_trace(go.Scattergl(
                x=wave, y=fv, mode="lines",
                line=dict(color="blue", width=3),
                name=f"Fibre {aps_id} (interpolated)", legendgroup="fiber",
                showlegend=(row == 1),
            ), row=row, col=1)

        rp = raw_points[row - 1] if row - 1 < len(raw_points) else None
        if rp is not None:
            raw_wave = np.asarray(rp["wavelengths"])
            raw_fwhm = np.asarray(rp["fwhm"])
            weights = np.asarray(rp["weights"]) if rp.get("weights") is not None else None
            residuals = np.asarray(rp["residuals"]) if rp.get("residuals") is not None else None

            if weights is not None:
                excluded = weights == 0
            else:
                excluded = np.zeros(len(raw_wave), dtype=bool)
            good = ~excluded

            if good.any():
                fig.add_trace(go.Scattergl(
                    x=raw_wave[good], y=raw_fwhm[good], mode="markers",
                    marker=dict(symbol="circle", size=8, color="rgba(70,130,180,0.8)",
                                line=dict(color="blue", width=1)),
                    name="Used in fit", legendgroup="used", showlegend=(row == 1),
                ), row=row, col=1)
            if excluded.any():
                fig.add_trace(go.Scattergl(
                    x=raw_wave[excluded], y=raw_fwhm[excluded], mode="markers",
                    marker=dict(symbol="x", size=10, color="rgba(128,128,128,0.6)",
                                line=dict(color="gray", width=2)),
                    name="Excluded (weight=0)", legendgroup="excluded", showlegend=(row == 1),
                ), row=row, col=1)
            if residuals is not None:
                large_resid = (np.abs(residuals) > 0.15) & good
                if large_resid.any():
                    fig.add_trace(go.Scattergl(
                        x=raw_wave[large_resid], y=raw_fwhm[large_resid], mode="markers",
                        marker=dict(symbol="circle-open", size=12, color="orange",
                                    line=dict(color="orange", width=2)),
                        name="Large residual (>0.15Å)", legendgroup="large_resid",
                        showlegend=(row == 1),
                    ), row=row, col=1)

        fig.update_yaxes(title_text="FWHM [Å]", row=row, col=1)
        fig.add_annotation(
            text=f"<b>{arm}</b>", xref="x domain", yref="y domain",
            x=0.01, y=0.98, showarrow=False, xanchor="left", yanchor="top",
            font=dict(size=11), bgcolor="rgba(255,255,255,0.7)", row=row, col=1,
        )
        if row == n_arms:
            fig.update_xaxes(title_text="Wavelength [Å]", row=row, col=1)

    base_layout = {k: v for k, v in style.BASE_LAYOUT.items() if k != "margin"}
    fig.update_layout(
        **base_layout,
        title=f"Detailed FWHM Inspection — Fibre {aps_id}",
        width=width, height=max(300, height_per_row * n_arms),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
