# aps_explorer — Complete Documentation

**The single interactive Dash web app for viewing WEAVE L1 (raw/reduced per-fibre
spectra) and L2 (`_APS.fits` analysis products) data.** No need to pick the right
script by hand: give it a dataset — via CLI args or the in-browser "Load dataset"
form — and it detects which of L1, L2 MOS/fibre-level, or L2 IFU Voronoi-patch it is
and routes to the matching view automatically.

This document is the complete feature reference. For install/quick-start, see the
main [README.md](../README.md#-aps_explorer--unified-l12-explorer).

## Table of Contents

1. [Architecture](#architecture)
2. [Loading a dataset](#loading-a-dataset)
3. [The spatial view (Aladin panel)](#the-spatial-view-aladin-panel)
4. [2D vs 3D mode](#2d-vs-3d-mode)
5. [The 3D flux cube](#the-3d-flux-cube)
6. [Tabs, per dataset kind](#tabs-per-dataset-kind)
7. [Additional map panels (L2 IFU/MOS)](#additional-map-panels-l2-ifumos)
8. [The Slit Explorer (L1 only)](#the-slit-explorer-l1-only)
9. [Value tables and CSV export](#value-tables-and-csv-export)
10. [The live log panel](#the-live-log-panel)
11. [Server / multi-user deployment](#server--multi-user-deployment)
12. [Running on a JupyterHub server](#running-on-a-jupyterhub-server)
13. [Environment variable reference](#environment-variable-reference)
14. [Known limitations / experimental features](#known-limitations--experimental-features)

---

## Architecture

`aps_explorer.py` owns the one real Dash `app` and every callback; it holds no
data-loading or figure-building logic of its own. `aps_l1_preview.py`,
`aps_IFUviewer.py`, and `aps_MOSviewer.py` — each once a standalone PyQt5/Dash app in
its own right — are imported purely as libraries now (their own `AppState`/`STATE`
singletons, loaders, figure builders, and layout-piece/callback-logic functions are
reused directly, undecorated, no `Dash()` app or CLI of their own left). Where a
concern is genuinely shared across all three kinds (the map, the tabs, ID-driven
selection) there is one set of component IDs and one callback here that branches on
which kind is loaded; where a kind produces structurally different panels (settings
row, value tables, the load form itself) the shared container's *children* are
swapped wholesale, reusing each library's own layout-piece function unchanged.

Dataset-kind detection for L2 uses `aps_utils.aps_file_info()`'s minimal-I/O,
headers-only inspection (`CLASS_TABLE` present → MOS/fibre-level; `PATCH_TABLE` +
`GALAXY_TABLE`/`STAR_TABLE` → IFU ExGal/Gal) — never the filename or headname.

## Loading a dataset

A single "☰ Dataset & Settings" button (always present, top-left banner) opens an
in-browser sidebar covering both L1 and L2 loading. It remembers whatever values
were last used and lets you tweak one parameter and reload in place, without
restarting the process or losing your browser tab.

**L1 section** — every `aps_l1_preview` CLI option is exposed: `--infiles`/
`--infiles_list`, `--caldir`/`--catdir` (for LSF/FWHM diagnostics),
`--l1ref`/`--l2ref`, target-selection filters (`--apsids`/`--targsrvy`/`--targclass`/
`--maskids`), spatial/wavelength masking (`--area`/`--mask_areas`/`--wlranges`),
`--arms_ratio`, processing flags (`sens_corr`, `safe_mask_gaps`, `mask_gaps`,
`tellurics`, `join_arms`, `vacuum`, `fill_gap`), advanced flags (LSF type, IVAR
normalisation mode, edge-pixel masking, gap-offset, flux-unit scale, template
sigma₀, Galactic extinction correction — see below), and a one-click **"Load
raw/unmodified L1 data"** toggle that forces off every processing flag above
regardless of what the individual checkboxes say.

**Galactic extinction correction** (`extinction_corr`, under "Advanced
processing options", off by default): the same opt-in SFD98+Fitzpatrick99
per-target dereddening validated for REDROCK and default-on for ExGal — see
`doc/aps_rr.md`'s "Galactic Extinction Correction" section for the method,
the real validation numbers, and why full strength (`ebv_scale=1.0`, not
separately exposed here) isn't automatically the right choice for every
target class. Ticking it and reloading applies the real correction through
the same `APSOB(extinction_corr=True)` code path the pipeline itself uses —
not a separate display-only approximation — so the flux/ivar shown are
genuinely dereddened, not just visually adjusted.

**L2 section** — either `--outpath`+`--headname`, or a full `_APS.fits` path
pasted directly.

Both sections' path fields have a **📁 browse button** next to them: a small
in-browser server-side directory listing (not a native OS file picker — this app
typically runs on a remote server, so the browser's own local filesystem is the
wrong machine entirely). Click it, navigate, click a file/directory to fill the
field — the field stays freely editable by hand either way.

Once a dataset is loading, a **full-page white loading overlay** covers everything
except the log panel (see [below](#the-live-log-panel)), so it's visible that
something is happening instead of the page looking frozen — shown from the instant
"Load / Reload" is clicked (both L1's and L2's own separate buttons wire this
independently, since Dash's `dcc.Tabs` only mounts whichever tab is currently
active), hidden again the moment the new dataset is actually ready. A client-side
30-second safety timer clears it even if a load fails outright, so a failed load
never leaves the page stuck white.

### How data reach the page

- **Only what a plot needs is read** (`aps_explorer_data.py`). Most of an `_APS.fits` product is spectra. `SpectrumTable` opens
  such a table without reading it, and fetches the cells of one target when it is selected. For L1, flux and error are kept once
  per distinct spectrum (`FluxRows`): the spaxels of one bin share theirs.
- **One copy per dataset.** Sessions that show the same files share one read-only copy, freed when the last of them closes. A
  session asks for it only after its own access check has passed. Selection, colours and ranges stay in the session.
- **Every browser tab is a session of its own**, so two datasets can be open side by side.
- **Figures are compact** (`apsPlot/live.py`, `assets/explorer_plots.js`). An array used by several curves is sent once, as binary
  numbers, and the page puts the curves together. No spectrum is thinned out. The only curves drawn with fewer points are the
  background curves of the FWHM overview, which stay within 0.2% of the plotted range.
- **Compression and browser cache** (`aps_explorer_web.py`): answers are sent gzipped, scripts and styles are kept by the browser.

`tools/bench_explorer.py` measures the real server with a real browser: time, bytes, server CPU and memory of every step, and several
users at once. Its header explains the use.

## The spatial view (Aladin panel)

All three dataset kinds share one spatial "click-to-select" view: an embedded
**Aladin Lite** sky panel (not a Plotly figure) showing:

- A clickable catalog overlay — one point per spaxel/fibre/target, coloured by
  whichever quantity is currently selected in "Colour by" (discrete colour buckets
  approximating a continuous colourmap for IFU/L1's own flux/S-N choices, exact
  per-category colours for MOS's Class-type/redshift/S-N choices).
- A colour legend underneath the panel — a gradient bar with min/max labels for
  continuous quantities, discrete swatches for MOS's categorical "Class type".
- **DSS background imagery**: the Digitized Sky Survey behind the points, on by default, with a checkbox. The map starts on an
  empty sky served by the explorer itself, so the points appear at once and the map works without any sky server; the DSS image is
  laid over it when a server answers. The browser asks, in this order, ESA Sky's mirror (`https://skies.esac.esa.int/DSSColor`) and
  CDS (`https://alasky.cds.unistra.fr/DSS/DSSColor`), 4 s each. The browser console names the one in use; a note at the map says when none answered.
  What counts is what the *user's* network can reach, not the server's. To add or reorder sources edit `DSS` in
  `assets/explorer_sky.js` (a source must send `Access-Control-Allow-Origin`).

  **Own copy of the image.** `python tools/mirror_sky.py <folder>` copies it from CDS and `PYAPS_EXPLORER_SKY_DIR=<folder>` makes the
  explorer serve it (`<prefix>_sky/`), to the browsers that may see data. It is asked first. The copy takes about 245 GB down to
  declination -40 (0.8 arcsec per pixel; 74 GB with `--max-order 8`, 1.6 arcsec per pixel); it can be used while it grows. All
  tiles of the sky are fetched in the order of their number, so the copying says nothing about the observed fields.
  Terms: the DSS is under CC BY-NC-SA 4.0 (no commercial use; [MAST](https://archive.stsci.edu/publishing/data-use)), the colour tiles of CDS
  under ODbL 1.0, one generation of copies allowed. The credit line below the map must stay.

  **With weaveOR's sign-in** the page loads nothing from any other server: without an own copy the map has no sky image. The
  Content-Security-Policy of the page makes the browser refuse other addresses, and the layer menu of Aladin (outside surveys and
  catalogues) is left out; the name search of its position box finds nothing.
- **"True fibre/spaxel size"** — off by default (a fixed-pixel marker stays
  comfortably clickable at any zoom); when checked, each catalog point is drawn at
  its real angular footprint instead (WEAVE fibre core diameter for MOS/L1
  fibre-level data, the IFU pixel/spaxel scale for IFU) — the scientifically
  meaningful view, but individual points can render very small at typical zoom.
- An info box showing the currently-selected point's ID and RA/Dec.
- A **"Go to bin/target ID"** box — types straight to a selection, same effect as
  clicking that point on the map.
- **"Show contributing exposures"** (L1 stacked/superstacked/cube loads only — not
  meaningful for fibre-level data, hidden otherwise) — overlays every single
  exposure that went into the stack, each with its own checkbox to show/hide
  individually; purely client-side once built, no server round trip per toggle.

Clicking a point selects it — updating every tab and value table, and recentring
the view on its exact coordinates.

Colour range (min/max) and stretch (**Linear / Sqrt / Log / Power / Asinh** — the
same "astronomical image stretch" family `astropy.visualization`/DS9 offer) and
palette are all adjustable below the panel, and apply identically whether looking
at the 2D map or the [3D flux cube](#the-3d-flux-cube).

## 2D vs 3D mode

A radio toggle at the top of the spatial-view column switches between the 2D
Aladin coordinate map (default) and a genuine, rotatable/zoomable **3D flux cube**
— real 3D since Aladin Lite itself has no 3D mode. Switching to 3D for the first
time on a given dataset builds the cube lazily; switching back to 2D just
hides it, no rebuild needed to switch back again.

## The 3D flux cube

x/y are the same sky coordinates the 2D map uses; z is real wavelength; colour is
the summed flux within each (item, wavelength-bin) cell.

- **Shape**: fibre data (L1 fibre-level, MOS) renders as a real **filled disc**
  per item per wavelength bin (a `go.Mesh3d` fan-triangulated from a ring plus its
  own centre vertex); pixel-based data (IFU spaxels, a stacked/co-added L1 cube's
  own WCS grid) renders as a real **filled flat plate** at each bin's own centre
  wavelength. Disc/plate size is measured directly from the real spacing between
  neighbouring items in the loaded dataset, not the literal physical fibre
  aperture or pixel scale — a real WEAVE fibre footprint is routinely ~1/10,000th
  of a typical multi-object field's own on-sky span, so filling at the true
  physical size would render as genuinely sub-pixel and invisible at normal zoom.
- **Wavelength bin width (Å)**: how many native wavelength samples get summed into
  one z-slice — a user-set width (not a raw bin count), so the same width means a
  comparable slice count regardless of how wide a given dataset's own wavelength
  coverage happens to be. A default is provided; edit and the cube rebuilds.
- **Wavelength range (Start – End)**: restricts the cube to a sub-range of the
  full native coverage. The server always builds the *full* range once per genuine
  rebuild (dataset load, new selection, colour/scale/bin-width change); scrolling
  the range itself is **entirely client-side** — every vertex already carries its
  own real wavelength, so narrowing/widening/shifting the window just shows/hides
  already-downloaded geometry in the browser, with zero server round trip and no
  re-render delay. Prefilled with the dataset's own real full coverage on every
  fresh load.
  - **◀ / ▶** buttons scroll the whole window back/forward by one bin width.
  - **"Lock range width to bin width"** ties End to Start + the bin-width field
    automatically, so scrolling through fixed-width windows is just editing Start.
- **Camera position** (rotation/zoom/pan) survives every rebuild caused by a
  click/colour-range/scale/palette/transparency/2D↔3D-toggle change — captured
  directly off Plotly's own `plotly_relayout` event, not reset to the default
  top-down view until a genuinely *different* dataset loads.
- **Transparency by signal** — off by default (full, constant opacity, matching
  how the 2D map's own points always look); when on, low-signal bins fade toward
  invisible so the cube isn't dominated by low-signal noise.
- **"Enable click-to-select in 3D view"** — off by default (experimental; can be
  slow on large datasets, since resolving a click to an item requires hit-testing
  many points client-side). Selecting by clicking a point on the 2D map, or the
  "Go to ID" box, always works regardless of this toggle.
- **Large fields**: above 1200 fibres the cube shows an even selection of them. Too many spaxels are averaged in blocks (2x2, 3x3,
  ...), so the field has no gaps and every spaxel counts; a click on a block selects its brightest spaxel. The number of
  wavelength bins is limited to 300.

## Tabs, per dataset kind

Above the spectra are three choices, which the browser remembers:

- **Smoothing**: a running mean of the measured spectrum, for looking only. Models, residuals and errors stay as they are.
- **Full flux range**: by default the flux axis fits the bulk of the spectrum and its significant lines, so that a cosmic ray or a
  noisy edge does not flatten everything else. Values outside are there (double click, or this choice, shows them all).
- **Keep zoom**: the wavelength range you zoomed to stays when you select the next target.

The panels of one tab share the wavelength axis. Gaps between the arms and masked ranges are left open and not drawn as zero.

- **L1**: **Spectra** (flux + inverse-variance panels per arm), **FWHM** (a
  dataset-wide overview plot — every fibre's own FWHM curve faintly overlaid, the
  selected fibre's highlighted, up to a capped number of "cloud" fibres for
  large datasets — plus a per-fibre detail plot of the raw arc-line/twilight
  measurements the interpolator was built from), **Header** (primary FITS header,
  one section per input file this dataset was loaded from). The background curves
  are prepared once per dataset.
- **L2 MOS/fibre-level**: **Redrock** (all fitted ranks, always present — every
  target has a classification/redshift attempt), plus whichever of **Stellar
  (RVS)**, **Stellar (FERRE)**, **Galaxy (PPXF)**, **Galaxy (EMI)** actually have
  results for the currently-selected target (a single target commonly has both a
  stellar and a galaxy result at once — tabs for both are shown, not a forced
  either/or).
- **L2 IFU Voronoi-patch**: **Spectrum** (raw per-bin spectrum), plus whichever of
  **Stellar (PPXF)**, **Emission** (with an AoN-threshold-filtered line overlay),
  **Line Strength**, **Stellar (RVS)**, **Stellar (FERRE)** apply to this
  dataset's own schema (ExGal datasets get PPXF/Emission/Line-Strength; Gal
  datasets get RVS/FERRE — never both, per the underlying pipeline's own two
  mutually-exclusive `_APS.fits` flavours), and always a **Processing History**
  tab — the pipeline-only target-detection table, segmentation map, and
  target-selection/Voronoi-binning diagnostic images that can't be regenerated
  live from the final merged `_APS.fits` (unlike the per-bin fit tabs, which can).

Every tab-content area is held to the same fixed on-page footprint via a
scrollable box (`pyaps-scrollbox`, an always-visible custom scrollbar rather than
an OS overlay one that can be invisible except while actively scrolling) — a tab
whose real content is short just doesn't fill it; one whose content is taller
scrolls inside it rather than pushing the rest of the page down.

## Additional map panels (L2 IFU/MOS)

Below the master map + spectrum row, IFU and MOS datasets (not L1 — there's no
equivalent concept for per-fibre raw data) get an optional grid of extra 2D
quantity maps, each fully independent of the master Aladin view above it. Nothing
shows until you ask for it: **Rows** and **Columns** dropdowns both default to
`0`, and setting either one away from `0` automatically bumps the other up to `1`
if it's still `0` — so a single dropdown change is enough to see a panel. The
grid caps at 3 rows × 6 columns (18 panels).

Each panel has its own, fully independent controls:

- **Map** — any quantity: for IFU, the same large set of per-bin/per-spaxel
  quantities the main map itself can show (a single flat, searchable dropdown
  here, not the main map's own two-level Category+Map split — this feature's
  own panels are meant to stay simple); for MOS, the same "Colour by" list
  (redshift, S/N, etc.).
- **Scale** — Linear/Sqrt/Log/Power/Asinh, the same stretch family the main map
  and 3D cube use.
- **Palette** and **Min/Max range** — independent per panel, so several panels
  can show the same quantity with deliberately different colour ranges, or
  completely different quantities side by side.

The first panels start with a different quantity each. IFU maps are images: every spaxel at its true size and place, empty where
there is no value, and the value and bin number under the cursor. MOS maps show the targets as points. There is no sky image
behind them.

**Clicking a point in any panel selects it exactly like clicking the master
map**, and a selection made anywhere is outlined in every open panel. The browser draws the outline; the server is not asked and no
map is built again. All maps come from the dataset in memory.

**Save layout** / **Load layout** save and restore the whole panel
configuration — grid size, and each panel's own Map/Scale/Palette/Min/Max — as
a small JSON file. Clicking **Save layout** prompts for a filename at that
moment (the closest a web page can get to a native "Save As" dialog — there's
no way for a browser page to offer a real filesystem save-location picker);
cancelling the prompt produces no download. **Load layout** uploads a
previously-saved file and rebuilds the grid to match, after checking its
structure (rows/cols in range, panels a real list, each panel's own fields the
right type) and showing a specific error next to the button instead of
silently producing a broken grid for anything that fails that check. A saved
file describes only the *view* — grid shape and each panel's own display
settings — never any data, so it can be freely reused against a different
dataset of the same kind (IFU or MOS); a saved Map that doesn't exist in
whatever is currently loaded falls back to that panel's first available option
rather than erroring. This works identically in standalone single-user mode
and in a shared server deployment — it's a plain browser download/upload, with
no server-side file storage or extra CLI flag involved either way.

## The Slit Explorer (L1 only)

A compact strip showing every fibre's own position on the spectrograph slit
(NSPEC) — click a point to select that fibre (same effect as clicking it on the
Aladin map), or drag to scroll along the slit. Sits directly above the tabs.

## Value tables and CSV export

Every table anywhere in the app — L1 header/metadata, L2 value tables (MOS
Class/Stellar/Galaxy parameters, IFU Spaxel/Bin data), the top dataset-info panel
— has its own **⬇ Export CSV** button (directly above the table) that saves it
exactly as currently shown: respects whatever sorting/filtering/hidden columns are
active in that specific table at the moment of export.

For L1/Raw target tables specifically (occasionally hundreds to thousands of
rows), pagination is client-side: the full target list is sent once and paged
through in the browser, rather than the server re-querying per page.

## The live log panel

A `Pre`-formatted panel at the bottom of the page tees every `print()`/traceback
from the loading pipeline (APSOB, calibration, LSF/FWHM building, etc.) into the
browser live, polled every 700ms — otherwise long loads (well over a minute for
some LIFU cubes) give zero visible feedback in a plain terminal-less deployment.
Server-mode deployments (see below) collapse any absolute filesystem path down to
just its basename before a line ever reaches the browser, so a shared server never
leaks its own directory layout to a session that didn't set it. Stays above the
full-page loading overlay (a higher stacking order) so it's readable throughout a
load, not just before/after.

## Server / multi-user deployment

See the main README's own
[Server / multi-user deployment](../README.md#server--multi-user-deployment-docker),
[Sharing one host across several projects](../README.md#sharing-one-host-across-several-projects),
and
[Authenticated handoff from a trusted upstream app](../README.md#authenticated-handoff-from-a-trusted-upstream-app)
sections for the full Docker/session-isolation/idle-timeout/weaveOR-handoff design
— reproduced here only as a environment-variable quick reference below, so this
document alone is enough to look up what a given deployment flag does.

## Running on a JupyterHub server

On a JupyterHub server (a pod of a hosted analysis platform, or any JupyterHub whose single-user image has `jupyter-server-proxy`) port 8080 exists only
inside the pod, so `http://localhost:8080/` in the browser of your own computer shows nothing ("can't connect"). The server's built-in
proxy publishes any pod port behind your own JupyterHub login, and the explorer now detects this by itself. Nothing to configure:

```bash
python PyAPS/py/PyAPS/aps_explorer.py --outpath results/<folder>/ --headname <head> --port 8080
```

prints the address to open, in any tab of your normal browser, on the same host name as your JupyterLab:

```
<your JupyterLab address up to the host name>/user/<you>/<server-name>/proxy/absolute/8080/
```

(where a hub is mounted under a sub-path the path starts with that hub's own prefix; the printed line always has the right one).

What happens: when `JUPYTERHUB_SERVICE_PREFIX` is set (JupyterHub sets it in every server) and `PYAPS_EXPLORER_URL_PREFIX` is not, the app is
mounted at `<service prefix>proxy/absolute/<port>/` (the `--port` of the command line is used, default 8080), and it listens on the loopback
address only, so no other pod can open it; the proxy and your login are the only door. Use a different `--port` for a second explorer.

* `PYAPS_EXPLORER_PUBLIC_URL=https://<host>` (or JupyterHub's own `JUPYTERHUB_HOST`) makes the printed line a complete URL.
* `PYAPS_EXPLORER_NO_JUPYTER_PROXY=1` switches the automatic mode off (plain `http://localhost:<port>/`, all interfaces, as before).
* `PYAPS_EXPLORER_HOST` forces the listening interface in any mode.
* A browser inside the pod's own desktop (noVNC) still works with `http://localhost:8080/` only when the proxy mode is off.
* The Aladin panel fetches its sky images from the internet in *your* browser, not from the pod.
* On a laptop or workstation of your own nothing changes: plain `http://localhost:8080/`.

---

## Environment variable reference

| Variable | Default | Effect |
|---|---|---|
| `PYAPS_EXPLORER_MULTI_SESSION` | off | Each browser gets its own isolated session (dataset, selection, log) instead of one shared global. Implied by `PYAPS_EXPLORER_REQUIRE_WEAVEOR_AUTH`. |
| `PYAPS_EXPLORER_URL_PREFIX` | `/` (unset) | Mounts the whole app under a sub-path (e.g. `/weave/`) instead of the host root — for sharing one reverse-proxied host across several tools. `/healthz` always stays unprefixed. |
| `PYAPS_EXPLORER_PUBLIC_URL` | unset | Host part (`https://host`) printed in front of the proxy path on a JupyterHub server; falls back to `JUPYTERHUB_HOST`. |
| `PYAPS_EXPLORER_NO_JUPYTER_PROXY` | off | `1` switches off the automatic `proxy/absolute/<port>/` mode on a JupyterHub server. |
| `PYAPS_EXPLORER_HOST` | `::` (`127.0.0.1` on a JupyterHub server) | Interface the server listens on. |
| `PYAPS_EXPLORER_REQUIRE_WEAVEOR_AUTH` | off | Only a signed token from a trusted upstream app (e.g. weaveOR) may load a dataset; the loaded session is then locked to that one dataset for the rest of the visit. Requires `PYAPS_EXPLORER_WEAVEOR_SECRET`. The survey codes in the file are compared with those in the token before loading: at least one must be allowed, and an L1 or L2 MOS file without any is refused; L2 IFU products have none, there the token alone decides. |
| `PYAPS_EXPLORER_WEAVEOR_SECRET` | — | HMAC secret shared with the token-issuing app (`itsdangerous.URLSafeTimedSerializer`). Server refuses to start under `REQUIRE_WEAVEOR_AUTH` without it. |
| `PYAPS_EXPLORER_WEAVEOR_TOKEN_MAX_AGE` | `300` (seconds) | How long a minted handoff token stays valid before the explorer rejects it as expired. |
| `PYAPS_EXPLORER_WEAVEOR_URL` | unset | Where "back to the upstream app" links in a locked session point; unset shows an explanation without a redirect. |
| `PYAPS_EXPLORER_SKY_DIR` | unset | Folder with an own copy of the sky image (`tools/mirror_sky.py`), served to the browsers that may see data. |
| `PYAPS_EXPLORER_DEFAULT_CALDIR` / `_DEFAULT_CATDIR` | — | Deployment-wide fallback `caldir`/`catdir` used when a load doesn't specify its own — lets a shared server hide these paths from a locked session's own load form while still resolving LSF/calibration files correctly. |
| `PYAPS_EXPLORER_IDLE_TIMEOUT_MINUTES` | `10` | Minutes of genuine client-side inactivity (no mouse/keyboard/click/scroll) before a session's server-side memory is freed. |
| `PYAPS_EXPLORER_SESSION_TTL_SECONDS` | `14400` (4h) | Passive backstop session lifetime for the rarer case that client-side JS never runs at all (disabled JS, a tab killed outright). |
| `PYAPS_EXPLORER_MAX_GB_PER_USER` | `10` | Memory of all datasets one person may have open (the two arm cubes of a full LIFU field take 4.6 GB, and 8 GB more while they are loaded). Above it, and above 8 tabs with a dataset, the ones opened first are closed; their tabs say so. A single larger dataset still opens. |
| `PYAPS_EXPLORER_MAX_GB_SERVER` | 85 % of the memory limit of the container (without one: of the machine) | Memory of the whole server: all datasets and all loads that are running. The rest is a reserve. A load that finds no room first closes datasets that nobody has in sight (page closed or in a background tab), then those not used for the longest time; their pages say why. A page that was used in the last two minutes, in sight or in a background tab, is never closed for somebody else. If that is not enough the load waits up to 90 seconds for other loads to end, and is then refused with a message. |
| `PYAPS_CONFIGDIR` | — | Real, writable, persistent config/cache directory — needed whenever the repo-bundled `configs/ExGal_configs` isn't shipped with a deployment. Also where LSF/FWHM interpolator cache pickles end up. |

## Known limitations / experimental features

- **3D click-to-select** is opt-in and can be slow on large datasets (see above) —
  prefer the 2D map or "Go to ID" for routine selection.
- **The 3D cube is drawn by the browser.** Without a graphics card (remote desktop, virtual machine) turning it is slow; a larger bin
  width helps.
- **The first load of an L1 dataset** of a new calibration date takes longer, because the line-spread curves are built and stored in
  the configuration directory. Later loads read them from there.
