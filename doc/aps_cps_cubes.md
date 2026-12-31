# How CPS builds LIFU and mIFU cubes: what to know when using them

The L1 cubes (`stackcube_*.fit`, `stackcubelet_*.fit` and the super-cubes) are made by the CPS routine
`weave_cube`. This page says what that routine does, as far as it matters to a user of the cubes. It was read
from the CPS source (`weave_cube.c`, version of September 2025). What APS changes on reading a cube is in
[aps_cube_corrections.md](aps_cube_corrections.md).

## Grid

* A tangent-plane grid, north up and east left, with square spaxels (0.5 arcsec in production).
* The grid is centred on the middle of the range of fibre positions (`FIBRERA`, `FIBREDEC`) of all input
  exposures. Sky fibres are left out of this range (mIFU sky bundle excepted).
* The wavelength grid is that of the first input file.

## Resampling

* A fibre is a circle of radius 1.3 arcsec (LIFU; 0.65 arcsec mIFU) at its position.
* A spaxel takes a fibre when the circle covers more than a quarter of it.
* The spaxel value is the mean of those fibres over all exposures, **weighted by the covered fraction only**.
  The inverse variance of the fibres is not used as a weight.
* A pixel of a fibre with zero inverse variance is left out of the sum of weights, but its value is still added
  to the numerator.
* There is **no clipping or other outlier rejection** between exposures.
* The value is in flux per fibre area, not per spaxel (see the corrections page).

## Variance

* var = sum(f v) / sum(f)^2, with f the covered fraction and v the fibre variance.
* The stored inverse variance is capped at 1 (`min(1, 1/var)`).
* One fibre contributes to about twenty spaxels (LIFU), so neighbouring spaxels are correlated and errors of sums
  of spaxels added in quadrature are too small (see the corrections page).

## Position

* **Take positions from the world coordinates of the cube extension, never from the primary header.** `RA`/`DEC`,
  `CAT-RA`/`CAT-DEC` and `FLDRA`/`FLDDEC` there give the telescope pointing, which for LIFU is about 5.7 arcmin
  from the centre of the field (checked on 26 stack cubes, 2023 to 2026). Matching, or grouping repeat visits,
  by those cards is wrong.
* In PyAPS use `aps_cube_corrections.file_header()` or `cube_wcs()`, which also apply the offset of about one
  pixel between the light and the stored WCS.

## Cosmic rays

Because exposures are averaged without rejection, a cosmic ray left in **one** single exposure stays in the stack
cube, only diluted by the other fibres of the spaxel, and can look like an emission line. Before believing a weak
or unrepeated line in a stack cube:

* check that it is still there without the strongest exposure (the `single_*.fit` files of the observation, named
  in the `PROV` cards of the cube), or
* check another visit of the same field.
