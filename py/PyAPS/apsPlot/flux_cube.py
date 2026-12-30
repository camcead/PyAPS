"""
"Flux cube" — a 3D alternative to the Aladin coordinate-map panel.
x/y are the same sky coordinates the 2D map itself uses; z is real
wavelength; colour is the summed flux within each (item, wavelength-bin)
cell. Aladin Lite has no 3D mode at all, so this is a plain Plotly 3D
scene instead — genuinely rotatable/zoomable in the browser the same way
any Plotly 3D figure is.

Framework-agnostic: plain arrays in, `go.Figure` out — same convention
as `fiber_map.py`/`spectra.py`/`slit_explorer.py`. Explicit user request:
"can we have an option that instead of the aladin coordinate map, we have
a 3d data, so x and y are coordinates and z could be the sum flux over a
range of wavelength... I want something that I can rotate or change FOV
or angle and go inside the cube and out. However for selection, it must
be only by selecting from the xy coordinate as it is now."
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go

from . import style

# A real L1 IFU stackcube can have tens of thousands of spaxels; at even a
# modest wavelength-bin count each one becomes a whole ring/box per depth
# layer, so the item count needs a much tighter cap here than e.g.
# fwhm.py's own _MAX_CLOUD_FIBERS (500) — WebGL orbit/zoom starts to
# stutter well before that multiplied-out geometry count would. Evenly
# subsampled (not truncated), same reasoning as that precedent. Explicit
# follow-up acknowledging this exact tradeoff for the "connected cubic
# spaxels" feature below: "...unless we have selected a masked wavelength
# or masked area or we have [the] option to show 1 out of N spaxels to
# speed up" — this cap *is* that "1 out of N" mechanism (automatic rather
# than a separate user-facing toggle), and the resulting gaps on a
# dataset larger than this cap are exactly the acknowledged exception.
MAX_ITEMS = 1200

DEFAULT_N_WAVE_BINS = 30

# User-facing wavelength-binning control, replacing a raw bin *count* —
# explicit follow-up: "I guess it is better if user be able to change the
# width in wavelength range where those bins stacked (sum) together to
# create one cross section... I do not know the golden number for the
# default binned size... do it yourself." 100 Å is the chosen default: a
# conventional, "nice round number" narrow-band-imaging bin width in
# astronomy (many real narrowband filters are themselves ~50-100 Å FWHM),
# and it lands in the same practical bin-*count* ballpark the previous
# fixed `DEFAULT_N_WAVE_BINS=30` did across WEAVE's own real wavelength
# ranges (a single HR arm spans ~2000-2400 Å -> ~20-24 bins; a full
# LR LIFU/MIFU blue+red range spans ~5900 Å -> ~59 bins) — familiar
# territory, not a wild guess. See `wave_bin_width_angstrom`'s own
# docstring for how this is applied.
DEFAULT_WAVE_BIN_WIDTH_ANGSTROM = 100.0

# Defensive cap on the *derived* bin count from a user-chosen bin width —
# an intentionally small width (e.g. 1 Å) on a wide wavelength range could
# otherwise request thousands of bins, each multiplying total vertex count
# by that many again; same "protect WebGL responsiveness" reasoning as
# MAX_ITEMS's own comment, just for the z-axis instead of the item count.
MAX_WAVE_BINS = 300

# shape="circle" (real fibre aperture — L1 fibre-level, MOS): each item's
# own column through the cube is a real *filled* disc per wavelength bin
# (a `go.Mesh3d` fan-triangulated from a ring of vertices around a real
# fibre-aperture radius, plus its own centre vertex — see
# flux_cube_figure's own circle-branch comment for the full mesh
# construction). Design history, oldest to current: originally a
# scattered ring of disconnected points ("For Fibre level data at 3d I
# see a ring[]e of circular points for each fibre at each sec[t]ion...
# it should be a connected circle not a set of points forming a
# circle"), then a connected but hollow outline, then this — explicit
# follow-up request: "instead of showing circles as fibre[s] in 3d view
# I want filled circles with the same filling as they are already in
# their circular borders... fill up the circles... it makes more
# sense." _RING_POINTS is the polygon's own vertex count (10 — enough to
# read as genuinely circular, not a decagon-ish outline).
_RING_POINTS = 10

# shape="square" (genuinely pixel-based data — IFU spaxel, stacked/
# co-added L1 cube's own WCS grid cell): each (item, wavelength-bin) cell
# is a real, filled, connected cuboid — explicit follow-up request: "is
# it possible tha[t] for 3d data when viewing at 3d level, we have
# cubic[] spa[x]els instead of circular? You can get the x y size of the
# cube from the data based on the sampling and also the z as the high[t]
# of each cubic spaxel from the wavelength cut you apply. It means, all
# these cubic spaxels must[] be connected." A real `go.Mesh3d` (Plotly's
# own solid-surface 3D trace) rather than another ring-of-points illusion
# — there's no equivalent trick for a literal filled box. See
# flux_cube_figure's own square-branch comment for the full geometry.

# The original marker-size default (2.5, later 4.5) read as "very
# separated... very scatery" for the old scattered-point rings — no
# longer relevant to either shape's *main* trace now that both are real
# solid `go.Mesh3d` surfaces (no gaps between adjacent vertices the way
# isolated marker sprites did), but the "selected item" highlight
# overlay (both shapes) still uses a small marker cloud for a simple,
# consistent "this one's currently selected" emphasis, sized here.
_SELECTED_MARKER_SIZE = 5

# Low-signal points fading toward invisible, high-signal points reading
# as solidly opaque — explicit request: "some level of transparency in
# 3D mode so if signal (total flux) is lower [it's] more transparent, so
# the 3d map is not dominated by [low-signal] bins." `scatter3d.marker.
# opacity` (and, confirmed later, `mesh3d.opacity`) turned out to be
# scalar-only properties (confirmed directly — passing an array raises a
# plotly.py ValueError immediately) — two real gl3d/3D-trace API
# limitations caught this project by testing rather than assuming, after
# the plotly_click one.
#
# First attempt baked transparency directly into a literal RGBA colour
# *string* per point (`marker.color=[...144,000 strings...]`), bypassing
# `cmin`/`cmax`/`colorscale` entirely. That rendered correctly but turned
# out to make the whole callback take 7+ seconds on a real ~20,000-spaxel
# IFU dataset — profiled directly (cProfile against real data, not
# guessed) to Plotly.py's own colour-array validator: a *string* array is
# validated one element at a time (regex `fullmatch` + a `dir()` call per
# element — confirmed 576,000+ `dir()` calls for 144,000 points), while a
# *numeric* array of the same size validates in bulk (confirmed directly:
# 0.2s vs 3.4s for an identical 144,000-point trace, string vs numeric).
#
# Fixed by going back to a genuinely *numeric* colour array (`marker.
# color`/`line.color`/`intensity` depending on trace type — all three
# confirmed to accept the same numeric-array + colorscale/cmin/cmax
# mechanism directly, not assumed) and baking the alpha gradient into the
# *colourscale* instead: a small (`_N_ALPHA_STOPS`, not one-per-point)
# set of stops whose colours come from the requested named colourscale
# with an alpha channel blended in, `_MIN_ALPHA` at the low end to
# `_MAX_ALPHA` at the high end — Plotly.js linearly interpolates all four
# RGBA channels between stops client-side (same mechanism it already
# uses for hue), so the browser-visible result is the same continuous
# colour+transparency gradient a per-point string array would give, at a
# small, fixed cost instead of one that scales with point count.
_MIN_ALPHA = 0.05
_MAX_ALPHA = 0.9
_N_ALPHA_STOPS = 32

# RA/Dec (degrees) and wavelength (Angstrom) have no shared physical unit
# to compare directly, so there's no "natural" 1:1:1 aspect ratio at all —
# the scene used to force a perfect visual cube (`aspectmode="cube"`)
# purely for simplicity. Explicit follow-up request: "probably better if
# we scale it along z to show longer along z... I do not know what scale
# is good, but give it a try and tell me." `aspectmode="manual"` +
# `aspectratio` is Plotly's own documented mechanism for an explicit,
# non-cubic bounding-box shape; 2.5 (z drawn 2.5x as "long" as x/y) is a
# first, reasoned attempt — noticeably elongated/depth-reading along
# wavelength without going so thin that orbiting it becomes awkward or
# individual slices get hard to make out. A single named constant, easy
# to retune from this one spot once there's feedback on whether 2.5 reads
# well or wants to be larger/smaller.
_Z_ASPECT_STRETCH = 2.5

# Square-mode cells are genuine flat *plates* (a thin 2D sheet at one z),
# not extruded solid cuboids — explicit follow-up, after live-testing the
# extruded-voxel design this replaced: "I do not like the making a cube
# out of x and y and z... instead of cubes we just have a plate along x
# and y (ra and dec) and for z, then when for example you stack data from
# 3000 to 3100 then we have a plane representing that slice at the middle
# of 3000-3100 which is 3050." Each (item, bin) is drawn at a single
# z = that bin's own real centre wavelength (`bin_centers_wave`), with no
# z-extent at all — the visible gap between consecutive slices this
# project earlier added via a shrink factor is now automatic by
# construction (two flat sheets at different z simply don't touch,
# nothing to explicitly shrink), and this halves both vertex count (4 vs
# 8 per element) and triangle count (2 vs 12) versus the extruded design,
# a genuine performance win alongside the requested visual change.


def _auto_square_radius_deg(ra, dec, cos_dec, fallback=None):
    """Real half-width (degrees) of one square voxel — measured directly
    from the actual loaded item positions, not trusted from any header/
    physical-fibre value. Explicit request: "You can get the x y size of
    the cube from the data based on the sampling."

    This also fixes a real, confirmed bug: for a stacked/co-added L1
    cube, the caller used to pass the single-*fibre*'s own physical
    aperture diameter (a real WEAVE fibre's footprint on the sky) as this
    size — but a stacked cube's "square" cell is the *reconstructed
    cube's* own WCS pixel spacing, a different (and typically much
    smaller) number entirely; using the fibre diameter made every voxel
    several times too large, so neighbouring voxels heavily overlapped
    instead of tiling cleanly — confirmed live: "I guess if you select
    the right spaxel size these should not have overlapped at all as
    they are blocks." Measuring the real spacing directly from the data
    itself sidesteps needing to know which header field (if any) means
    the right thing for a given dataset/shape.

    Uses each item's own nearest-neighbour distance via a
    `scipy.spatial.cKDTree` (RA pre-multiplied by `cos_dec` so the tree
    operates in a locally flat, isotropic degree frame — same convention
    `flux_cube_figure`'s own RA/Dec-offset math already uses elsewhere),
    and takes the *median* across every item, not the minimum — a
    handful of unusually close/duplicate points would otherwise collapse
    every voxel down to an unrealistically tiny size. Falls back to
    `fallback` (or a small fraction of the field's own on-sky spread,
    matching `flux_cube_figure`'s own `fibre_radius_deg=None` fallback)
    whenever fewer than 2 finite points exist to measure a spacing from
    at all.
    """
    n = len(ra)
    if n >= 2:
        from scipy.spatial import cKDTree
        xy = np.column_stack([ra * cos_dec, dec])
        tree = cKDTree(xy)
        dists, _ = tree.query(xy, k=2)
        nn = dists[:, 1]
        nn = nn[np.isfinite(nn) & (nn > 0)]
        if nn.size:
            return float(np.median(nn)) / 2.0
    if fallback is not None:
        return fallback
    span = max(float(np.nanmax(ra) - np.nanmin(ra)) * cos_dec if n else 0.0,
               float(np.nanmax(dec) - np.nanmin(dec)) if n else 0.0, 1e-6)
    return span / 60.0


@dataclass
class CubeBins:
    """What the 3D view draws: one row of `binned` (flux summed per wavelength bin) for every column of the cube."""
    ra: np.ndarray
    dec: np.ndarray
    items: np.ndarray        # the ID a click on the column selects
    binned: np.ndarray
    wave_edges: np.ndarray
    n_all: int               # fibres or spaxels in the data
    block: int = 1           # spaxels per side that are averaged into one column
    half_side: float | None = None  # degrees, for averaged spaxels
    member_items: np.ndarray | None = None  # every ID of the data and the column it went into
    member_column: np.ndarray | None = None

    @property
    def origin(self):
        """Position the drawn coordinates count from. The graphics card has single precision: at RA 350 that is 0.1 arcsec, too
        coarse for a spaxel."""
        return round(float(self.ra.mean()), 3), round(float(self.dec.mean()), 3)

    @property
    def bin_centres(self):
        return (self.wave_edges[:-1] + self.wave_edges[1:]) / 2.0

    def column_of(self, item):
        """The column in which `item` is, or None."""
        ids = self.items if self.member_items is None else self.member_items
        found = np.flatnonzero(ids == item)
        if not found.size:
            return None
        return int(found[0]) if self.member_column is None else int(self.member_column[found[0]])


def reduce_cube(ra, dec, wave, flux_rows, items, *, shape="circle", n_wave_bins=DEFAULT_N_WAVE_BINS,
                wave_bin_width_angstrom=None, wave_min=None, wave_max=None, max_items=MAX_ITEMS):
    """Sum the flux of every item in wavelength bins and bring the number of columns below `max_items`. Returns `CubeBins`, or None
    if there is nothing to show. The parameters are those of `flux_cube_figure`; `flux_rows` is the flux matrix, a `FluxRows`
    or a function that returns the rows of the given indices, so that the whole matrix (3 GB for a stacked cube) never has to exist.

    Too many fibres (`shape="circle"`) are thinned evenly. Too many spaxels are averaged in blocks of 2x2, 3x3, ...: the blocks
    cover the field without gaps and every spaxel counts, whereas thinning leaves out most of them and with them any source smaller
    than the gaps. A click on a block selects its brightest spaxel."""
    ra, dec = np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
    wave = np.asarray(wave, dtype=np.float64)
    # IDs straight from a FITS table are big-endian, which Plotly's JSON writer refuses
    items = np.asarray(items).astype(np.int64)
    rows = flux_rows if callable(flux_rows) else (flux_rows if hasattr(flux_rows, "shape") else np.asarray(flux_rows)).__getitem__

    use = np.flatnonzero(np.isfinite(ra) & np.isfinite(dec))
    n_all = len(use)
    # A range is a selection of samples before the binning, not a crop of the display: a narrow one is binned finely.
    samples = np.ones(len(wave), dtype=bool)
    if wave_min is not None or wave_max is not None:
        lo, hi = sorted((wave_min if wave_min is not None else -np.inf, wave_max if wave_max is not None else np.inf))
        samples = (wave >= lo) & (wave <= hi)
        wave = wave[samples]
    if not n_all or not len(wave):
        return None

    n_wave = len(wave)
    if wave_bin_width_angstrom is not None and wave_bin_width_angstrom > 0 and n_wave >= 2:
        n_wave_bins = max(1, min(MAX_WAVE_BINS, round(float(wave[-1] - wave[0]) / wave_bin_width_angstrom)))
    # Bins of an equal number of samples; WEAVE's sampling is close enough to linear for these to be of nearly equal width too.
    edges = np.unique(np.linspace(0, n_wave, max(1, min(n_wave_bins, n_wave)) + 1).round().astype(int))
    wave_edges = wave[np.minimum(edges, n_wave - 1)].copy()
    if n_wave >= 2:
        wave_edges[-1] = wave[-1] + (wave[-1] - wave[-2])  # the end of the last sample, not its position

    block, half_side, column, columns = 1, None, None, None
    if n_all > max_items:
        if shape == "square":
            cos_dec = np.cos(np.radians(dec[use].mean())) or 1.0
            half = _auto_square_radius_deg(ra[use], dec[use], cos_dec)
            block = int(np.ceil(np.sqrt(n_all / max_items)))
            side = 2 * half * block
            x0, y0 = ra[use].min() - half / cos_dec, dec[use].min() - half
            ix = np.floor((ra[use] - x0) * cos_dec / side + 1e-6).astype(np.int64)
            iy = np.floor((dec[use] - y0) / side + 1e-6).astype(np.int64)
            columns, column = np.unique(ix * (iy.max() + 1) + iy, return_inverse=True)
            cx, cy = np.divmod(columns, iy.max() + 1)
            half_side = side / 2
        else:
            use = use[np.linspace(0, n_all - 1, max_items).round().astype(int)]

    def summed(k):
        flux = np.asarray(rows(k))
        unknown = np.isnan(flux)
        if unknown.any():
            flux = np.where(unknown, 0, flux)
        return np.add.reduceat(flux if samples.all() else flux[:, samples], edges[:-1], axis=1, dtype=np.float64)

    # small steps: 128 spectra fit into the processor cache
    spectrum_of = getattr(flux_rows, "spectrum_of", None)
    if spectrum_of is None:
        def binned_rows(k):
            return np.concatenate([summed(k[i:i + 128]) for i in range(0, len(k), 128)])
    else:
        _, first, same = np.unique(np.asarray(spectrum_of)[use], return_index=True, return_inverse=True)
        distinct = np.concatenate([summed(use[first[i:i + 128]]) for i in range(0, len(first), 128)])
        row_of = np.full(len(ra), -1)
        row_of[use] = same

        def binned_rows(k):
            return distinct[row_of[k]]

    if column is None:
        return CubeBins(ra[use], dec[use], items[use], binned_rows(use), wave_edges, n_all)

    total = np.zeros((len(columns), len(edges) - 1))
    counted = np.zeros_like(total)  # spaxels with data: a missing one must not make the block fainter
    brightest, best = np.zeros(len(columns), dtype=np.int64), np.full(len(columns), -np.inf)
    for k in range(0, len(use), 512):
        part, where = binned_rows(use[k:k + 512]), column[k:k + 512]
        np.add.at(total, where, part)
        np.add.at(counted, where, part != 0)  # the sum is exactly 0 only where every sample is missing or 0
        for j, (c, light) in enumerate(zip(where.tolist(), np.nan_to_num(part.sum(axis=1), nan=-np.inf).tolist())):
            if light > best[c]:
                best[c], brightest[c] = light, use[k + j]
    total /= np.maximum(counted, 1)
    return CubeBins(x0 + (cx + 0.5) * side / cos_dec, y0 + (cy + 0.5) * side, items[brightest], total, wave_edges, n_all,
                    block, half_side, items[use], column)


def selected_marker(cube, selected_item, outline):
    """The coordinates (counted from `cube.origin`) of the markers around the column of the selected item, one outline per wavelength bin. `outline` holds the
    offsets (dra, ddec) of the corners or ring points. Empty lists if nothing is selected."""
    column = cube.column_of(selected_item) if selected_item is not None else None
    if column is None:
        return dict(x=[], y=[], z=[])
    z, (ra0, dec0) = cube.bin_centres, cube.origin
    return dict(x=np.tile(cube.ra[column] - ra0 + outline[0], len(z)), y=np.tile(cube.dec[column] - dec0 + outline[1], len(z)),
                z=np.repeat(z, len(outline[0])))


def cube_outline(cube, shape, fibre_radius_deg=None):
    """(half side or radius in degrees, corner offsets in RA, in Dec) of one column."""
    cos_dec = np.cos(np.radians(float(cube.dec.mean()))) or 1.0
    r = cube.half_side or _auto_square_radius_deg(cube.ra, cube.dec, cos_dec, fallback=fibre_radius_deg)
    if shape == "square":
        return r, np.array([-1.0, 1.0, 1.0, -1.0]) * r / cos_dec, np.array([-1.0, -1.0, 1.0, 1.0]) * r
    theta = np.linspace(0, 2 * np.pi, _RING_POINTS, endpoint=False)
    return r, r * np.cos(theta) / cos_dec, r * np.sin(theta)


def _solid(dx, dy, shape, depth_mode):
    """The mesh of one cell of the cube: offsets of its vertices, whether each belongs to the upper face, and the triangles (vertex
    numbers). `dx`, `dy` is the outline of a column. "slice": a flat plate or disc at the centre of the wavelength bin; "cube": a
    box or cylinder from one edge of the bin to the other."""
    n = len(dx)
    k = np.arange(n)
    following = (k + 1) % n
    if shape == "square":
        if depth_mode == "cube":
            tri = ([0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3], [2, 3, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4], [1, 2, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7])
            return np.tile(dx, 2), np.tile(dy, 2), np.repeat([False, True], n), np.array(tri).T
        return dx, dy, np.zeros(n, dtype=bool), np.array(([0, 0], [1, 2], [2, 3])).T
    if depth_mode == "cube":
        bottom, top = 2 * n, 2 * n + 1  # the centres of the two faces
        tri = np.concatenate([
            np.column_stack([np.full(n, bottom), following, k]), np.column_stack([np.full(n, top), n + k, n + following]),
            np.column_stack([k, following, n + following]), np.column_stack([k, n + following, n + k])])
        return (np.concatenate([dx, dx, [0.0, 0.0]]), np.concatenate([dy, dy, [0.0, 0.0]]),
                np.concatenate([np.repeat([False, True], n), [False, True]]), tri)
    return (np.append(dx, 0.0), np.append(dy, 0.0), np.zeros(n + 1, dtype=bool),
            np.column_stack([np.full(n, n), k, following]))


def flux_cube_figure(ra=None, dec=None, wave=None, flux_matrix=None, items=None, *, cube=None, keep_marker=False, fibre_radius_deg=None,
                      n_wave_bins=DEFAULT_N_WAVE_BINS, wave_bin_width_angstrom=None,
                      wave_min=None, wave_max=None,
                      colorscale="Jet", shape="circle", depth_mode="slice",
                      scale="linear", vmin=None, vmax=None, transparent=False,
                      selected_item=None, max_items=MAX_ITEMS, height=600, camera=None):
    """Build the 3D flux-cube figure.

    Parameters
    ----------
    cube : CubeBins, optional
        The result of `reduce_cube`, if the caller has it already (binning is most of the work, and does not depend on colours or
        on the selection); the data arguments and those of the binning are then ignored.
    keep_marker : bool
        Add the trace of the selected item even if nothing is selected, so that it is always `data[1]` and can be moved.
    ra, dec : array, shape (n_items,)
        Sky position per item (fibre/target/bin) — the same x/y the 2D
        Aladin overlay itself uses, in degrees.
    wave : array, shape (n_wave,)
        Shared wavelength grid every row of `flux_matrix` is sampled on
        (Angstrom, whatever convention the caller's own spectra use —
        only relative spacing matters here, not absolute calibration).
    flux_matrix : array, shape (n_items, n_wave)
        Per-item flux at each wavelength in `wave`. NaNs are treated as
        zero contribution to a bin's sum (`np.nansum`), not propagated.
    items : array, shape (n_items,)
        Per-item ID (APS_ID/BIN_ID) — attached as `customdata` on every
        single vertex in the figure (every ring/box vertex, every
        wavelength bin), so a click *anywhere* in an item's own column
        resolves to the same ID the 2D map's own click handler already
        expects — explicit requirement: "for selection, it must be only
        by selecting from the xy coordinate as it is now."
    fibre_radius_deg : float, optional
        Real angular radius (degrees) of one item's own footprint (WEAVE
        fibre core radius — whatever the caller's "true fibre/spaxel
        size" logic already resolves this to for the same dataset). Used
        only as a *fallback*, for both shapes (see `_auto_square_radius_
        deg`'s own docstring), when fewer than 2 finite items exist to
        measure a real spacing from — the normal case instead measures
        each disc's/plate's own real radius/half-width directly from the
        actual loaded item positions (so two genuinely-adjacent WCS
        pixels' plates touch edge-to-edge with no gap or overlap, and
        `shape="circle"`'s own discs render at a size that's actually
        visible on screen). This literal value is deliberately NOT used
        as-is for `shape="circle"` any more — confirmed directly that a
        real WEAVE fibre's true footprint is routinely ~1/10,000th of a
        typical multi-object field's own on-sky span, meaning a *filled*
        disc at that true size would be sub-pixel and invisible at any
        normal zoom (unlike the outline design this replaced, whose
        visibility came from a fixed-*screen*-pixel line width,
        independent of data-space scale — see the circle branch's own
        comment for the full account). `None` falls back to a small
        fixed fraction of the field's own on-sky spread.
    n_wave_bins : int
        Number of wavelength bins along z — each is a *sum*, not a mean,
        of every native wavelength sample that falls inside it (matching
        how a real integrated-flux narrow-band image would be built).
        Overridden by `wave_bin_width_angstrom` when that's given (see
        its own docstring) — this raw bin-*count* form is kept mainly for
        direct/programmatic callers (and this module's own tests) that
        want an exact bin count regardless of the real wavelength span.
    wave_bin_width_angstrom : float, optional
        Wavelength width (Å) of one bin/cross-section — the user-facing
        control this project settled on in place of a raw bin count,
        explicit follow-up: "I guess it is better if user be able to
        change the width in wavelength range where those bins stacked
        (sum) together to create one cross section... add the width of
        the z axis bin in angstrom to the top of the 3d panel so users
        can set it[,] but give a default one." When given (and positive),
        `n_wave_bins` is derived from it (`round(wave_span /
        wave_bin_width_angstrom)`, clamped to `[1, MAX_WAVE_BINS]` — see
        that constant's own comment) rather than taken as a literal count
        — so the same width produces a comparable number of slices
        regardless of how wide a given dataset's own wavelength coverage
        happens to be, instead of a fixed bin *count* silently meaning a
        very different real width from one dataset to the next. `None`
        (the default) leaves `n_wave_bins` as given/defaulted, unchanged.
    wave_min, wave_max : float, optional
        Restrict the cube to just this wavelength sub-range (Å, same
        convention as `wave`) before any binning happens — a real
        selection of which native samples participate at all, not a
        post-hoc display crop, so a narrow window still gets finely
        binned across just that span rather than reusing the full
        range's coarser bins. Explicit request: "scroll through the
        wavelength range and select a start and end." Either or both
        `None` (the default) leaves that end of the range wide open,
        i.e. the dataset's own full native coverage — unchanged from
        before this was added. Swapped automatically if `wave_min` is
        given larger than `wave_max` rather than silently producing an
        empty cube.
    colorscale : str
        Plotly colorscale name — sampled into a small (`_N_ALPHA_STOPS`)
        set of colourscale stops (see `_MIN_ALPHA`/`_MAX_ALPHA`'s own
        comment for why), not passed to Plotly as a bare name directly,
        since the alpha gradient needs to be blended into those same
        stops.
    scale : "linear", "log", "sqrt", "power", or "asinh"
        The same astronomical-image "stretch" options the 2D Aladin
        overlay's own "Scale" dropdown offers (`apsPlot.style.
        apply_color_scale`) — explicit follow-up request: "in 3d view can
        we have other scaling as we have in 2d like log, sinh, power
        etc?" Implemented as *non-uniform colourscale stop positions*
        (each stop still spans the same `cmin`..`cmax` numeric range and
        the colour array stays the real, genuinely numeric flux value —
        see `_MIN_ALPHA`'s own comment for why that matters for
        performance) rather than remapping the flux values themselves,
        so hover text and the colourbar's own axis both keep showing
        real flux values, not a 0-1 stretched fraction — only *where*
        each colour sits along that real range changes.
    vmin, vmax : float, optional
        Explicit colour range override — `None` (either or both) falls
        back to the 1st/99th percentile of the actual binned flux values
        (the same convention `_l1_active_color_params`/`_aladin_legend_
        info` use for the 2D view). Deliberately *not* wired to the
        shared 2D "Colour range" Min/Max control by the caller
        (`aps_explorer.update_map_mode`) even though `scale` is — that
        control's numbers describe whatever quantity the 2D catalog is
        currently coloured by (e.g. S/N, a handful to a few hundred), a
        different quantity entirely from this figure's own per-bin summed
        flux (routinely 1e5-1e7 on real data), so reusing them here would
        silently saturate/blank the whole cube. Exposed as a real
        parameter anyway (not simply removed) since a future caller with
        a scale-appropriate range in hand should still be able to use it.
    transparent : bool
        `False` (the default) renders every vertex at full, constant
        opacity — explicit report: "when I look at the cross section of
        3d data cubes, I do not see what I usually see in 2d maps...
        probably due to transparency issue" — a 2D map's own points are
        always fully opaque regardless of signal strength, so a 3D
        cross-section faded by signal (the *previous* default) genuinely
        doesn't match what the same data looks like in 2D. `True` restores
        the original low-signal-fades-toward-invisible behaviour (still
        useful for seeing through a dense cube to find bright structure),
        via `_MIN_ALPHA`/`_MAX_ALPHA` exactly as before.
    shape : "circle" or "square"
        `"circle"` draws each item's own column as a real *filled* disc
        (a `go.Mesh3d` fan-triangulated from a ring at its true angular
        radius plus its own centre vertex), one disc per wavelength bin
        — a genuine fibre aperture, for real fibre data (L1 fibre-level,
        MOS). Originally a hollow outline (explicit follow-up: "fill up
        the circles... it makes more sense"). `"square"` draws each (item,
        wavelength-bin) cell as a real, flat *plate* (a `go.Mesh3d`
        quad) sitting at that bin's own centre wavelength — for
        genuinely pixel-based data with no physical aperture at all (an
        IFU spaxel, or a stacked/co-added L1 cube's own WCS grid cell).
        Originally a solid extruded cuboid (explicit request: "is it
        possible tha[t] for 3d data... we have cubic[] spa[x]els instead
        of circular?"); replaced with a flat plate after live testing,
        explicit follow-up: "I do not like the making a cube out of x
        and y and z... instead of cubes we just have a plate along x and
        y (ra and dec) and for z... a plane representing that slice at
        the middle of [the bin's own wavelength range]." `depth_mode`
        below brings the extruded form back as an *opt-in* alternative
        rather than reverting this default.
    depth_mode : "slice" or "cube"
        `"slice"` (the default, unchanged from the shape docstring
        above) draws each (item, bin) with no z-extent at all — a flat
        plate or a flat disc, sitting exactly at that bin's own centre
        wavelength. `"cube"` extrudes the *same* (item, bin) cells to
        genuinely fill their bin's real depth instead — explicit
        request: "I have a radio botton that be select between slice or
        cube. IF slice we show wavelenght slices as thery are..and if
        cube. then instead of a slice, I want you to add a dept to each
        element along z ...for examle if a slice is coverig 3000-3100 I
        want a cube that fill this space." `shape="square"` becomes a
        real solid box (top/bottom/4 side walls — the original
        extruded-cuboid geometry from before the flat-plate switch
        above, reconstructed here as an option rather than the only
        choice); `shape="circle"` becomes a real solid cylinder (top/
        bottom rings + side wall, same fan-triangulated-disc convention
        as the flat "circle" case for each cap). Both stay driven by the
        exact same `bin_centers_wave`/`wave_edges` this function already
        computes for "slice" — the *centre* used for "slice" is just the
        midpoint between the same two edges "cube" extrudes to, so
        switching modes never changes which real wavelength range a
        given element represents, only whether it's drawn with real
        depth or not.
    selected_item : int, optional
        Currently-selected item — drawn as a second, small-marker trace
        (both shapes) so the current selection stays visible while
        rotating/zooming, the same "always show what's selected"
        convention as every other panel in this app.
    max_items : int
        Defensive cap — see MAX_ITEMS's own comment.
    height : int
        Figure height in px.
    camera : dict, optional
        Explicit `scene.camera` (`{"eye": {...}, "up": {...}, "center":
        {...}}`) to render with instead of this figure's own default
        top-down view — explicit report: "when I click on a map[[a
        point]] in 3d view, it reload[s] the image prob[a]bly because it
        want[s] to put that point in the centre... I do not want that any
        click on the ma[p] end up with a reload of the 3d view [...] it
        change[s] the 3d orientation every time i click on a point." Every
        click/selection/colour-range/scale/palette/transparency change
        rebuilds this figure from scratch server-side (a brand-new
        `go.Figure`), and Plotly.js's `Plotly.react()` (what `dcc.Graph`
        calls under the hood on every `figure` prop change) resets the
        camera back to whatever `scene.camera` the new figure specifies
        on *every single one* of those rebuilds unless told otherwise —
        reading exactly like an unwanted "reload/recentre."

        `layout.uirevision` — Plotly's own *documented* mechanism for
        exactly this — was tried first and confirmed NOT to work for this
        `dcc.Graph` in this app's installed Dash/Plotly.js combination
        (4.4.1/3.1.1): reading `dcc.Graph`'s own async-graph.js bundle
        directly shows its `plotly_relayout` handler unconditionally
        writes the *live* `gd.layout[key]` value for every changed,
        non-autosize/width/height layout section (which includes `scene`,
        i.e. the camera) back into the component's own `figure` *prop* —
        this is the exact same "`dcc.Graph` corrupts `uirevision`'s own
        bookkeeping by writing zoomed state back into `figure` on every
        interaction" gotcha this project already hit and fixed a
        different way for the (since-removed) 2D Plotly map. Since that
        write-back happens regardless, the caller doesn't need `uirevision`
        at all — it can just *read back* that same live camera value
        (`aps_explorer.update_map_mode` does this via `State("flux-cube-
        graph", "figure")`, the same "read back the graph's own current
        state and manually reapply it" shape the 2D map's own fix used)
        and pass it straight back in here, so every rebuild explicitly
        re-renders with wherever the user last rotated/zoomed to instead
        of silently snapping back to the hardcoded default. `None` (the
        default, and what a genuinely *new* dataset load passes) uses the
        default top-down `camera=dict(eye=dict(x=0,y=0,z=2.5), ...)`
        below — matching "default orientation is top-down on first switch
        to 3D."

    Returns
    -------
    plotly.graph_objects.Figure
    """
    if cube is None:
        cube = reduce_cube(ra, dec, wave, flux_matrix, items, shape=shape, n_wave_bins=n_wave_bins,
                           wave_bin_width_angstrom=wave_bin_width_angstrom, wave_min=wave_min, wave_max=wave_max,
                           max_items=max_items)
    fig = go.Figure()
    if cube is None:
        fig.update_layout(**style.BASE_LAYOUT, height=height,
                           title="No data available for the flux cube.")
        return fig
    ra, dec, items, binned, wave_edges = cube.ra, cube.dec, cube.items, cube.binned, cube.wave_edges
    n_items, n_bins = binned.shape
    bin_centers_wave = cube.bin_centres

    dec0 = float(np.nanmean(dec)) if n_items else 0.0
    cos_dec = np.cos(np.radians(dec0)) or 1.0
    if fibre_radius_deg is None:
        span = max(float(np.nanmax(ra) - np.nanmin(ra)) * cos_dec if n_items else 0.0,
                    float(np.nanmax(dec) - np.nanmin(dec)) if n_items else 0.0, 1e-6)
        fibre_radius_deg = span / 60.0  # a small, always-sane fallback footprint

    finite_c = np.isfinite(binned)
    if vmin is None:
        vmin = float(np.nanpercentile(binned[finite_c], 1)) if finite_c.any() else 0.0
    if vmax is None:
        vmax = float(np.nanpercentile(binned[finite_c], 99)) if finite_c.any() else 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0
    # A small (_N_ALPHA_STOPS, not one-per-vertex) colourscale with the
    # requested named colourscale's own colours plus a blended-in alpha
    # gradient — see _MIN_ALPHA/_MAX_ALPHA's own comment for why this
    # replaces per-vertex RGBA colour strings. The colour array passed to
    # each trace below stays genuinely numeric (the real flux values), so
    # Plotly's normal fast bulk-array validation applies, and its own
    # cmin/cmax/colorscale/colorbar machinery works unmodified.
    #
    # `scale` (log/sqrt/power/asinh) is applied to the stops' own
    # *positions* along cmin..cmax, not to the flux values themselves —
    # Plotly.js linearly interpolates colour between whichever two stops
    # bracket a vertex's own (still perfectly linear) cmin/cmax-
    # normalized position, so concentrating stops non-uniformly (e.g.
    # bunched near cmin for "log") produces the same *visual* stretch a
    # value-remapping would, without ever touching the flux values/hover
    # text — those all stay real, honest numbers throughout.
    import plotly.colors as pc
    frac_uniform = np.linspace(0.0, 1.0, _N_ALPHA_STOPS)
    stop_pos = np.clip(style.apply_color_scale(frac_uniform, scale), 0.0, 1.0)
    stop_pos[0], stop_pos[-1] = 0.0, 1.0  # guard float round-off at the ends
    stop_rgb = pc.sample_colorscale(colorscale, frac_uniform.tolist())
    # Full, constant opacity by default — see `transparent`'s own
    # docstring for why (a 2D map's own points are always fully opaque,
    # so a faded-by-signal 3D cross-section didn't match). `transparent=
    # True` restores the original low-signal-fades gradient.
    stop_alpha = (_MIN_ALPHA + (_MAX_ALPHA - _MIN_ALPHA) * frac_uniform if transparent
                  else np.ones_like(frac_uniform))
    alpha_colorscale = [
        [float(p), rgb.replace("rgb(", "rgba(").rstrip(")") + f", {a:.3f})"]
        for p, rgb, a in zip(stop_pos, stop_rgb, stop_alpha)
    ]
    # Horizontal, sitting under the scene — explicit request: "make sure
    # the color bar is the same shape as the 2d map['s legend] which
    # sit[s] at the bottom" (the 2D view's own colourbar is a thin
    # horizontal CSS-gradient bar directly under the map, not Plotly's
    # own default vertical/right-hand colorbar this used before).
    colorbar = dict(title=dict(text="Flux/bin", side="top"), orientation="h",
                     thickness=14, len=0.8, x=0.5, xanchor="center", y=-0.08, yanchor="top")

    r, dx, dy = cube_outline(cube, shape, fibre_radius_deg)
    vdx, vdy, upper, triangles = _solid(dx, dy, shape, depth_mode)
    grid = (n_items, n_bins, len(vdx))
    ra0, origin_dec = cube.origin
    z_of_bin = np.where(upper, wave_edges[1:, None], wave_edges[:-1, None]) if depth_mode == "cube" else np.repeat(
        bin_centers_wave[:, None], len(vdx), axis=1)
    corners = triangles[None] + (np.arange(n_items * n_bins) * len(vdx))[:, None, None]
    # Single precision is what the graphics card gets anyway, and half the size on the way to the browser.
    fig.add_trace(go.Mesh3d(
        x=np.broadcast_to((ra - ra0)[:, None, None] + vdx, grid).ravel().astype(np.float32),
        y=np.broadcast_to((dec - origin_dec)[:, None, None] + vdy, grid).ravel().astype(np.float32),
        z=np.broadcast_to(z_of_bin[None], grid).ravel().astype(np.float32),
        i=corners[..., 0].ravel().astype(np.int32), j=corners[..., 1].ravel().astype(np.int32),
        k=corners[..., 2].ravel().astype(np.int32),
        intensity=np.broadcast_to(binned[:, :, None], grid).ravel().astype(np.float32),
        customdata=np.broadcast_to(items[:, None, None], grid).ravel().astype(np.int32),
        cmin=vmin, cmax=vmax, colorscale=alpha_colorscale,
        hovertemplate="Item=%{customdata}<br>Flux/bin=%{intensity:.3g}<extra></extra>",
        colorbar=colorbar, name="flux cube",
    ))
    marker = selected_marker(cube, selected_item, (dx, dy))
    if len(marker["x"]) or keep_marker:
        fig.add_trace(go.Scatter3d(
            **marker, mode="markers",
            marker=dict(size=_SELECTED_MARKER_SIZE, color="red", opacity=1.0, line=dict(width=1, color="white")),
            hoverinfo="skip", showlegend=False, name="selected",
        ))

    title = "Drag to rotate, scroll to zoom, right-drag to pan"
    if cube.block > 1:
        shown = f"{cube.n_all:,} spaxels, averaged {cube.block}×{cube.block}, "
    elif n_items < cube.n_all:
        shown = f"{n_items:,} of {cube.n_all:,} fibres, "
    else:
        shown = ""
    # the bin width that was realised: a requested width is rounded to a whole number of bins
    title += f"<br>{shown}{n_bins} × ~{float(wave_edges[-1] - wave_edges[0]) / n_bins:.0f} Å wavelength bins"

    # The ranges are fixed. The page hides the part of the cube outside the chosen wavelengths, and with automatic ranges the axes
    # would shrink to what is left, which looks as if the camera had moved.
    z_lo, z_hi = float(bin_centers_wave.min()), float(bin_centers_wave.max())
    z_pad = max((z_hi - z_lo) * 0.04, 1.0)
    zaxis_range = [z_lo - z_pad, z_hi + z_pad]
    # As on the sky map: east (larger RA) on the left, and one arcsecond as long in Dec as in RA.
    xaxis_range = [float(np.nanmax(ra)) - ra0 + r / cos_dec, float(np.nanmin(ra)) - ra0 - r / cos_dec]
    yaxis_range = [float(np.nanmin(dec)) - origin_dec - r, float(np.nanmax(dec)) - origin_dec + r]
    width_ra, width_dec = (xaxis_range[0] - xaxis_range[1]) * cos_dec, yaxis_range[1] - yaxis_range[0]
    longest = max(width_ra, width_dec)
    # a very elongated field is not squeezed beyond 1:4, or nothing could be picked in it
    aspect_x, aspect_y = max(width_ra / longest, 0.25), max(width_dec / longest, 0.25)

    base_layout = {k: v for k, v in style.BASE_LAYOUT.items() if k not in ("margin", "hovermode")}
    fig.update_layout(
        **base_layout,
        # Explicit report: "The font on 3d plot saying scrol to zoom and
        # pan and ... on the top of the 3d plot is very large font and
        # overstack the frame...make it much smaller" — Plotly's default
        # title font (unset here previously) is sized independently of,
        # and noticeably larger than, BASE_LAYOUT's own 12px body font;
        # against this figure's fairly short top margin (t=40, below)
        # that meant the (often two-line, once the item-count/bin-width
        # suffixes above are appended) title text ran into the scene
        # itself. Matches the small-annotation-label size (11px) used
        # elsewhere in this codebase (e.g. fwhm.py's arm-name badges).
        # x=0.5/xanchor="center" — explicit follow-up: "...centre align
        # it" — centres both the always-present first line and the now-
        # separate (see title's own `<br>` above) bin-count/width line
        # under it.
        title=dict(text=title, font=dict(size=11), x=0.5, xanchor="center"),
        height=height,
        # t=52 (was 40) — the title is now reliably two lines (the
        # `<br>` above always fires whenever n_bins/n_wave allow it,
        # which is every real render), so the top margin needs to fit
        # both lines without the scene creeping up under them again.
        margin=dict(l=0, r=0, t=52, b=0),
        scene=dict(
            # Full dicts (not the xaxis_title-style bare-string shorthand
            # this used before) — needed to also carry `range`/
            # `autorange` alongside `title` here; plotly.py's magic-
            # underscore expansion of a bare `xaxis_title=`/`yaxis_title=`
            # kwarg and an explicit `xaxis=dict(...)`/`yaxis=dict(...)` in
            # the same call would collide over which one actually defines
            # `scene.xaxis`/`scene.yaxis`. See xaxis_range/yaxis_range's
            # own comment above for why this needs to be fixed at all.
            xaxis=dict(title=f"RA − {ra0:.3f} (deg)", range=xaxis_range, autorange=False),
            yaxis=dict(title=f"Dec {-origin_dec:+.3f} (deg)".replace("-", "− ").replace("+", "+ "), range=yaxis_range, autorange=False),
            zaxis=dict(title="Wavelength (Å)", range=zaxis_range, autorange=False),
            # See _Z_ASPECT_STRETCH's own comment — a non-cubic bounding
            # box, z drawn longer than x/y, rather than the previous
            # "cube" aspect (RA/Dec degrees and wavelength Angstrom have
            # no shared unit to compare 1:1 in the first place).
            aspectmode="manual",
            aspectratio=dict(x=aspect_x, y=aspect_y, z=_Z_ASPECT_STRETCH),
            # Explicit request: "change the default orientation to the
            # case we see x and y and line of sight along z like a 2d
            # map, and we can rotate then" — looking straight down the
            # wavelength axis (camera positioned high on +z, "up"
            # pointing along +y) makes the very first view of the cube
            # look exactly like the familiar 2D RA/Dec map, wavelength
            # receding directly away from the viewer, before any
            # rotation — same standard `layout.scene.camera` mechanism
            # every Plotly 3D figure supports, not a custom addition.
            # Plotly normalizes each axis to the scene's own unit cube
            # for camera-positioning purposes regardless of the axis's
            # real data range, so this needed no adjustment when z
            # switched from a small integer bin index to real wavelength
            # (now in the thousands of Angstrom).
            #
            # `camera or {...default...}` — see `camera`'s own docstring
            # above for why this (explicitly re-rendering with whatever
            # camera the caller read back from the graph's own live
            # state), not `uirevision`, is what actually keeps the user's
            # current view from resetting on every rebuild in this app's
            # Dash/Plotly.js combination.
            camera=camera or dict(eye=dict(x=0.0, y=0.0, z=2.5), up=dict(x=0.0, y=1.0, z=0.0)),
        ),
    )
    return fig
