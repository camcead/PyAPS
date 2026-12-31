# IFU cube corrections (`aps_cube_corrections.py`)

What APS does to WEAVE L1 IFU stackcubes when it reads them. The L1 files are never changed. How CPS builds the cubes is in
[aps_cps_cubes.md](aps_cps_cubes.md).

## 1. Flux per spaxel

A CPS cube spaxel holds the weighted mean of the fibres that overlap it: flux per *fibre* area (5.31 arcsec2 for
LIFU), not the flux that falls on the 0.5" x 0.5" spaxel (0.25 arcsec2). A sum of spaxels taken as it is counts the
light 21.24 times (LIFU; 5.31 times for mIFU with 0.5" spaxels, not tested on data).

`APSOB` multiplies the flux of every IFU cube spaxel by spaxel area / fibre area (`cube_flux_scale=True`, the
default) and divides the inverse variance by the square. This is done once, at load time, so every user of the
spaxels (patches, spatial and Voronoi bins, collapsed spectra, the 3D detection) sees flux per spaxel.

* Changes by the factor: single-spaxel spectra, collapsed (mean) spectra, bin spectra, emission-line fluxes.
* Does not change: S/N per spaxel, chi-squared, redshifts, velocities, equivalent widths, line ratios.

A surface brightness is the spaxel flux divided by the spaxel area.

`ESPEC` of bin spectra is a standard deviation. The line-strength steps (IFU, and MOS on `ERROR_EMI`) took its square
root before 2026-12-27, which made the index errors depend on the flux unit.

The factor of each arm is in the target metadata (`meta[arm]["CUBE_FLUX_SCALE"]`, IFU cubes only; a list after
`join_arms`), in `APSOB.cube_flux_factor()` and in the header card `APSFSCAL` (section 4).

## 2. Errors of sums of spaxels

Neighbouring spaxels share fibres, so their noise is correlated and the quadrature sum of their errors is too
small. The Gal and ExGal routes multiply the error of each final bin, and `SNRBIN`, by

    eta = true sigma / quadrature-sum sigma

computed from the fibre positions of the single exposures behind the cube (found through the `PROV` cards) with the
overlap weights of `weave_cube`, assuming equal variance in all fibres. Typical values for three dithered
exposures: 2.4 for 8 spaxels, 3.9 for 200. If the single exposures cannot be read, a table by bin size
(`ETA_TABLE`) is used; it is within a few per cent for three or more exposures and about 20 per cent low for a
single exposure.

Not covered: the noise of the common sky model, which also correlates spaxels; per-fibre differences in noise.

The bins themselves are unchanged by this: the Voronoi target and `MIN_SNR` still refer to the quadrature-sum
noise, so the true S/N of a bin is its target divided by eta. `SNRBIN` shows the true value.

`voronoi_binning` adds errors in quadrature (before version of 2026-12-27 it returned sqrt(sum of sigma)). The Gal
and ExGal loads pass `normalize_ivar=False` to `APSOB`, so that the errors written to L2 are not rescaled to give
the two arms equal weight.

## 3. Position

The overlap weights of `weave_cube` place the light of a fibre about +0.87 (x) and +0.71 (y) pixel from where the
WCS of the cube says (LIFU). APS adds these to `CRPIX1`, `CRPIX2` when it reads a cube. Every position taken from
a cube goes through the helper, so that detections, patches and selected spaxels are on one grid:

| Reader | How |
|---|---|
| `gen_targlist`, `APSOB` (spaxel positions, patch selection, extinction) | `cube_wcs()` |
| white-light image of `aps_ifu_prepare` (each arm), field footprint, single-target patch | `file_header()` |
| 3D detection (`aps_ifu_seg3d`), region plot, field extinction of ExGal | `file_header()` |
| `aps_make_joint_cube` | writes the corrected grid |

A header moved this way carries `APSWCSFX` and is never moved again; the white-light image and the segmentation
map keep the card. Cubes written by APS carry `APSFSCAL` too and their flux is not scaled again. New code that
takes a sky position from a cube or from an image built from one must use `cube_wcs()` or `file_header()`.
`bin_error_factors()` uses the unchanged header, the grid on which CPS built the cube.

## 4. Header cards in IFU products

| Card | Meaning |
|---|---|
| `APSFSCAL` | factor applied to the cube spaxel flux |
| `APSWCSDX`, `APSWCSDY` | pixels added to `CRPIX1`, `CRPIX2` of the cube |
| `APSBERR` | bin errors: `geometry`, `table` or `off` |
| `APSBETA` | median eta over the bins of the patch |

They are written to the `_table.fits`, the bin spectra and the pPXF, emission-line and line-strength products.
No column of any L2 table or of the patch table changes.

## 5. Switches and CPS versions

| Switch | Effect |
|---|---|
| `APS_CUBE_FLUX_SCALE=0` | spaxels are not scaled |
| `APS_CUBE_WCS_FIX=0` | the WCS is used as stored |
| `APS_BIN_COVARIANCE=0` | bin errors are the quadrature sum |

When a CPS version fixes one of these in the L1 files, add its `CASUVERS` to `CPS_FIXED_VERSIONS` under `flux`,
`wcs` or `variance`; the list is empty today.

### The CPS variance

CPS writes var = sum(f v) / sum(f)^2 for a spaxel made of fibres with overlap f and variance v. The variance of
the weighted mean is sum(f^2 v) / sum(f)^2, which is smaller or equal. The two differ only where fibres overlap a
spaxel partially, that is near gaps and edges; with three or more dithered exposures the median spaxel is
unaffected. APS takes the variance as CPS writes it. If CPS changes to squared weights, list the version under
`variance`: eta is then computed against that formula.

## 6. Tests

`tests/test_cube_corrections.py`: the scale factors, the switches, the WCS shift, eta against a Monte Carlo of
both variance formulas, quadrature in `voronoi_binning`, and the `SNRBIN` update.
