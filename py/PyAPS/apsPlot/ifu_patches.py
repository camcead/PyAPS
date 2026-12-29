"""
One picture per IFU field of what the preparation decided, on the APS white image, in one panel.

It reads only what the pipeline records next to each other in one folder:

    <head>_white.fits           the APS white image and its WCS (APSINTRP: gaps interpolated)
    <head>_targets.fits         the patch table (T patches, C whole field, M star mask rows; flag 3 = seg3d)
    <head>_patchmap.fits        REGIONS (ANALYSIS: the spaxels are the analysis area) and LEFTOUT, where written
    <head>_gaia_sources.fits    Gaia stars with motion (HDU 1) and, where written, HDU NOTMOVING
    <head>_seg2d_summary.json   holes, whole-field share and switches
    <head>_seg3d_accepted.fits  sources of the strict seg3d list, where written

Anything that is not there is not drawn; the title says so for the files a reader would otherwise assume.
Nothing outside the observed footprint is drawn as a source.

usage: python -m PyAPS.apsPlot.ifu_patches OUTPATH HEADNAME [PICTURE [LABEL]]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy import ndimage

from . import style
from .export import write_image

# LEFTOUT bits of the patch map: (bit, legend, colour)
LEFT_OUT = ((1, "left out: excluded star", "rgba(230,40,40,0.55)"),
            (2, "left out: other moving star", "rgba(255,150,0,0.50)"),
            (4, "left out of the whole field: another source", "rgba(170,60,210,0.45)"),
            (8, "left out: wing of a star outside", "rgba(150,90,40,0.60)"),
            (16, "never observed", "rgba(60,130,220,0.45)"))
NEVER_OBSERVED = 16
ANALYSIS_COLOUR = "rgba(60,200,120,0.28)"
STAR_MASK_FLAG = 4
SEG3D_FLAG = 3
SOFTENING = 5.0      # sky noise units at which the asinh stretch turns from linear to logarithmic
CLOSING = 8          # pixels: gaps narrower than this belong to the footprint
RIM = 3              # pixels: the ragged edge of the fibre hexagon is not drawn as never observed


def _table(path, hdu=1):
    with fits.open(path) as h:
        names = [x.name for x in h]
        if isinstance(hdu, str) and hdu not in names:
            return None
        return Table.read(h[hdu])


def read_products(outpath, headname):
    """What the preparation recorded for one field; a missing product is None."""
    base = Path(outpath)
    path = lambda suffix: base / (headname + suffix)
    out = dict(headname=headname, patches=None, regions=None, leftout=None, map_header=None, stars=None,
               not_moving=None, summary=None, accepted=None)
    with fits.open(path("_white.fits")) as h:
        out["image"] = np.asarray(h[0].data, float)
        out["wcs"] = WCS(h[0].header).celestial
        out["interpolated"] = bool(h[0].header.get("APSINTRP", False))
    if path("_targets.fits").exists():
        out["patches"] = _table(path("_targets.fits"))
    if path("_patchmap.fits").exists():
        with fits.open(path("_patchmap.fits")) as h:
            names = [x.name for x in h]
            out["map_header"] = dict(h[0].header)
            if "REGIONS" in names:
                out["regions"] = Table.read(h["REGIONS"])
            if "LEFTOUT" in names:
                out["leftout"] = np.asarray(h["LEFTOUT"].data, int)
    if path("_gaia_sources.fits").exists():
        out["stars"] = _table(path("_gaia_sources.fits"))
        out["not_moving"] = _table(path("_gaia_sources.fits"), "NOTMOVING")
    if path("_seg2d_summary.json").exists():
        out["summary"] = json.loads(path("_seg2d_summary.json").read_text())
    if path("_seg3d_accepted.fits").exists():
        out["accepted"] = _table(path("_seg3d_accepted.fits"))
    return out


class _Frame:
    """pixels of the white image to arcsec east and north of its centre"""

    def __init__(self, image, wcs):
        self.wcs = wcs
        self.ny, self.nx = image.shape
        self.pix = float(np.abs(wcs.proj_plane_pixel_scales()[0].to_value(u.arcsec)))
        self.cx, self.cy = (self.nx - 1) / 2.0, (self.ny - 1) / 2.0
        self.data = np.isfinite(image) & (image != 0)
        self.footprint = ndimage.binary_fill_holes(ndimage.binary_closing(self.data, iterations=CLOSING))

    def offsets(self, x, y):
        return -(np.asarray(x, float) - self.cx) * self.pix, (np.asarray(y, float) - self.cy) * self.pix

    def pixel(self, ra, dec):
        x, y = self.wcs.world_to_pixel(SkyCoord(np.asarray(ra, float) * u.deg, np.asarray(dec, float) * u.deg))
        return np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)

    def inside(self, x, y):
        """True where the pixel lies on the observed footprint"""
        xi, yi = np.round(x).astype(int), np.round(y).astype(int)
        ok = (xi >= 0) & (yi >= 0) & (xi < self.nx) & (yi < self.ny)
        out = np.zeros(len(xi), bool)
        out[ok] = self.footprint[yi[ok], xi[ok]]
        return out

    def layer(self, values, **kwargs):
        """a heatmap of an image-shaped array, east to the left (the columns turned so that x ascends)"""
        east = self.offsets(np.arange(self.nx)[::-1], 0)[0]
        north = self.offsets(0, np.arange(self.ny))[1]
        return go.Heatmap(x=east, y=north, z=values[:, ::-1], hoverongaps=False, **kwargs)

    def mask_layer(self, mask, colour):
        return self.layer(np.where(mask, 1.0, np.nan), colorscale=[[0, colour], [1, colour]], showscale=False,
                          hoverinfo="skip", zmin=0, zmax=1)

    def ellipse(self, row):
        """outline of a patch-table row, by the aperture convention the extraction uses"""
        from PyAPS.aps_utils import aperture_sky_region
        region = aperture_sky_region(row["RA_icrs"], row["DEC_icrs"], row["A_world"] * 3600.0,
                                     row["B_world"] * 3600.0, row["angle"]).to_pixel(self.wcs)
        t = np.linspace(0, 2 * np.pi, 121)
        a, b = region.width / 2.0, region.height / 2.0
        angle = region.angle.to_value(u.rad)
        x = region.center.x + a * np.cos(t) * np.cos(angle) - b * np.sin(t) * np.sin(angle)
        y = region.center.y + a * np.cos(t) * np.sin(angle) + b * np.sin(t) * np.cos(angle)
        return self.offsets(x, y), self.offsets(region.center.x, region.center.y)


def _key(fig, name, colour, symbol="square", size=14):
    """a legend entry for something that has no trace of its own"""
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name,
                             marker=dict(color=colour, symbol=symbol, size=size)))


def _title(products):
    summary = products["summary"] or {}
    header = products["map_header"] or {}
    holes = summary.get("holes_share")
    whole = summary.get("whole_field") or {}
    share = whole.get("patch_share", header.get("WFSHARE"))
    stars = summary.get("star_mask") or {}
    onoff = lambda value: "not recorded" if value is None else ("on" if value else "off")
    first = [products.get("label") or products["headname"],
             "holes %s" % ("not recorded" if holes is None else "%.0f%%" % (100 * holes))]
    if whole.get("on") is not None:
        first.append("largest patch %s of the field%s"
                     % ("-" if share is None else "%.0f%%" % (100 * share),
                        ", whole field analysed for patch %s" % whole["patch_id"] if whole.get("patch_id") else ""))
    if products["interpolated"]:
        first.append("IMAGE INTERPOLATED over gaps")
    second = ["star mask %s" % onoff(stars.get("on")),
              "star pixels kept %s" % onoff(whole.get("keep_star_pixels")),
              "whole field %s" % onoff(whole.get("on"))]
    if whole.get("share_setting") is not None:
        second.append("from a share of %.0f%%" % (100 * whole["share_setting"]))
    if stars.get("catalogue_ok") is False:
        second.append("NO GAIA CATALOGUE")
    if products["regions"] is None:
        second.append("no patch map written")
    return "%s<br><sup>%s</sup>" % (" | ".join(first), " | ".join(second))


def build_figure(products):
    """the figure of one field, from :func:`read_products`"""
    image = products["image"]
    frame = _Frame(image, products["wcs"])
    fig = go.Figure()
    # A gentle asinh stretch: the sky noise takes only a few percent of the grey scale, the faint outskirts and the
    # structure of a bright centre stay visible. The sky noise is measured below the median, where no source lies.
    seen = image[frame.data]
    level = float(np.median(seen)) if seen.size else 0.0
    below = level - seen[seen < level]
    noise = float(1.4826 * np.median(below)) if below.size else 1.0
    shown = np.where(frame.data, np.arcsinh((image - level) / (SOFTENING * (noise or 1.0))), np.nan)
    top = float(np.nanpercentile(shown, 99.5)) if seen.size else 1.0
    fig.add_trace(frame.layer(shown, colorscale="gray", showscale=False,
                              zmin=float(np.arcsinh(-2.0 / SOFTENING)), zmax=max(top, float(np.arcsinh(4.0))),
                              hoverinfo="skip"))

    # the analysis area of the patch the whole field is taken for
    regions = products["regions"]
    if regions is not None and "ANALYSIS" in regions.colnames:
        for row in regions[np.asarray(regions["ANALYSIS"], bool)]:
            mask = np.zeros(image.size, bool)
            spaxels = np.asarray(row["SPAXELS"], int)
            mask[spaxels[(spaxels >= 0) & (spaxels < image.size)]] = True
            fig.add_trace(frame.mask_layer(mask.reshape(image.shape), ANALYSIS_COLOUR))
            _key(fig, "analysis area of patch %d (ExGal and Gal)" % row["ID"], ANALYSIS_COLOUR)

    # spaxels left out, by reason; without the map only what the image itself shows as not observed
    leftout = products["leftout"]
    if leftout is not None and leftout.shape != image.shape:
        leftout = None
    if leftout is None and not products["interpolated"]:
        leftout = np.where(frame.footprint & ~frame.data, NEVER_OBSERVED, 0)
    if leftout is not None:
        for bit, name, colour in LEFT_OUT:
            mask = (leftout & bit) > 0
            if bit == NEVER_OBSERVED:
                mask &= ndimage.binary_erosion(frame.footprint, iterations=RIM)
            if mask.any():
                fig.add_trace(frame.mask_layer(mask, colour))
                _key(fig, name, colour)

    # patches
    patches = products["patches"]
    drawn = set()
    for row in patches if patches is not None else ():
        kind, flag = str(row["type"]).strip().upper(), float(row["flag"])
        (east, north), (ce, cn) = frame.ellipse(row)
        if kind == "C":
            name, line = "whole field", dict(color="rgba(200,200,200,0.8)", width=1.2, dash="dot")
        elif kind == "M":
            name, line = "star mask row", dict(color="red", width=2, dash="dash")
        elif flag == SEG3D_FLAG:
            name, line = "patch added by seg3d", dict(color="magenta", width=2.2)
        else:
            name, line = "patch (id)", dict(color="cyan", width=2.2)
        fig.add_trace(go.Scatter(x=east, y=north, mode="lines", line=line, name=name, legendgroup=name,
                                 showlegend=name not in drawn, hoverinfo="skip"))
        drawn.add(name)
        if kind == "T":
            fig.add_annotation(x=float(ce), y=float(cn), text="<b>%d</b>" % row["id"], showarrow=False,
                               font=dict(color=line["color"], size=16), bgcolor="rgba(0,0,0,0.55)")

    # Gaia: stars with motion, and entries without; only on the observed footprint
    stars = products["stars"]
    if stars is not None and len(stars):
        x, y = frame.pixel(stars["ra"], stars["dec"])
        keep = frame.inside(x, y)
        if "place" in stars.colnames:
            keep &= np.char.strip(np.asarray(stars["place"], str)) != "wing"
        if "moving" in stars.colnames:
            keep &= np.asarray(stars["moving"], bool)
        if keep.any():
            east, north = frame.offsets(x[keep], y[keep])
            g = np.asarray(stars["g"], float)[keep]
            gone = np.asarray(stars["excluded"], bool)[keep] if "excluded" in stars.colnames else np.zeros(len(g), bool)
            fig.add_trace(go.Scatter(x=east, y=north, mode="markers+text", name="Gaia: moving star (G)",
                                     marker=dict(symbol="star", size=13, color="yellow",
                                                 line=dict(color=["red" if v else "black" for v in gone], width=2)),
                                     text=["%.1f" % v for v in g], textposition="top right",
                                     textfont=dict(color="yellow", size=13)))
    other = products["not_moving"]
    if other is not None and len(other):
        x, y = frame.pixel(other["ra"], other["dec"])
        keep = frame.inside(x, y)
        if keep.any():
            east, north = frame.offsets(x[keep], y[keep])
            fig.add_trace(go.Scatter(x=east, y=north, mode="markers", name="Gaia: entry without motion",
                                     marker=dict(symbol="x-thin", size=10, line=dict(color="white", width=2))))

    accepted = products["accepted"]
    if accepted is not None and len(accepted):
        x, y = frame.pixel(accepted["RA_icrs"], accepted["DEC_icrs"])
        keep = frame.inside(x, y)
        if keep.any():
            east, north = frame.offsets(x[keep], y[keep])
            fig.add_trace(go.Scatter(x=east, y=north, mode="markers+text", name="seg3d accepted source",
                                     marker=dict(symbol="diamond-open", size=18, line=dict(color="lime", width=3),
                                                 color="lime"),
                                     text=["s%d" % v for v in np.asarray(accepted["source"], int)[keep]],
                                     textposition="bottom center", textfont=dict(color="lime", size=14)))

    half_x, half_y = frame.nx * frame.pix / 2.0, frame.ny * frame.pix / 2.0
    size = 900.0 / max(half_x, half_y)
    layout = {k: v for k, v in style.BASE_LAYOUT.items() if k not in ("margin", "legend")}
    fig.update_layout(**layout)
    fig.update_layout(title=dict(text=_title(products), x=0.01, xanchor="left"),
                      width=int(size * half_x) + 130, height=int(size * half_y) + 290,
                      margin=dict(l=70, r=30, t=100, b=170),
                      legend=dict(orientation="h", yanchor="top", y=-0.08, x=0, font=dict(size=14)))
    fig.update_xaxes(range=[half_x, -half_x], title_text="arcsec east of the image centre", showgrid=False,
                     zeroline=False, constrain="domain")
    fig.update_yaxes(range=[-half_y, half_y], title_text="arcsec north", showgrid=False, zeroline=False,
                     scaleanchor="x", scaleratio=1, constrain="domain")
    return fig


def write_figure(outpath, headname, path=None, label=None, **kwargs):
    """Draw the field and write it (default <outpath>/figs/<head>_patches.pdf). True when written."""
    products = read_products(outpath, headname)
    products["label"] = label
    fig = build_figure(products)
    if path is None:
        figdir = Path(outpath) / "figs"
        os.makedirs(figdir, exist_ok=True)
        path = figdir / (headname + "_patches.pdf")
    return write_image(fig, str(path), **kwargs)


if __name__ == "__main__":
    _args = sys.argv[1:5] + [None] * (4 - len(sys.argv[1:5]))
    print("written" if write_figure(*_args) else "not written")
