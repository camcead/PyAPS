# Gaia stars and the whole-field target in the IFU preparation (`aps_ifu_gaia.py`)

Both are off by default. With the shipped settings the preparation behaves as before.

| Setting (CLI `--...`) | Default | Meaning |
|---|---|---|
| `seg2d_gaia_mode` | `off` | `catalog`: saved Gaia DR3 catalogue (`aps_ifu_catalog.md`); replaces `seg2d_search_gaia` and `seg2d_mask_stars` |
| `seg2d_field_target` | `current` | `galaxy`: keep the whole-field target when a galaxy fills the field |
| `seg2d_galaxy_table` | none | galaxies: `ra`, `dec` (deg), `d26` (arcmin), `ba`, `pa` (deg E of N) |
| `seg2d_star_chi2_margin` | 9 | see "Class of a star" |

## Stars (`catalog`)

* One catalogue per field, saved as `<head>_gaia.json`: a rerun uses it and needs no network. With no catalogue the
  stage goes on and records it (`GAIACAT = failed`): the field is then **not** known to be free of stars.
* Positions are moved to the date of observation. With three detections on stars or more, the median offset of the
  field is applied to the stars.
* Detection is not masked. A detection on a star (1.5", or 0.8" with a field offset) stays a target.
* A star whose disc (radius `mask_radius(G)`) touches another target's aperture gets a mask row in the patch table
  (`type = M`, `flag = 4`), which the extragalactic route cuts out. Where the discs would take more than 25% of an
  aperture, only those of highest contrast are kept. Mask rows are not classified and are numbered after the targets.

### A patch for every star that is cut (`seg2d_star_patches`, off by default)

Meant for foreground stars in front of galaxies. With `catalog` and `--seg2d_star_patches True`:

* A star is cut from a patch only if it is point-like in Gaia (RUWE below the limit, in neither the galaxy nor the
  quasar candidates) and lies inside an extended patch that is not centred on it (further than the PSF width, or 1.5"
  when larger, from the patch centre). Extended: the half-peak diameter of the light is more than 1.5 PSF widths; the
  whole-field row counts as extended. No class of the source is used. So a star is never cut from another point
  source's patch, and a galaxy nucleus is not cut.
* Every star that is cut and has no detection gets a patch of its own: a `T` row on the star, of the diameter of its
  mask disc, with `flag = 5`. Such rows do not count as targets for the x3 aperture factor and get none themselves.
  The sidecar column `own_patch_added` marks them.
* ExGal does not apply a star's mask row to the patch centred on the star (this holds also without the setting).
  Gal applies no mask rows.
* Where the two pairs of fibre positions of the exposures differ (`aps_ifu_positions`) and the pair the cube was built
  from is not the one the Gaia stars, or else the plate geometry, support, the star positions are moved into the frame
  of the cube (sidecar header `GAIAMVE`, `GAIAMVN`, arcsec).
* With fewer than three detected stars no field offset is fitted, and a cube can sit a few arcsec off the catalogue.
  Then the light peak of each star inside the field is looked for within 6"; if two stars or more have a clear peak
  and their offsets agree within 1.0" of their median, all stars are moved by the median
  (sidecar header `GAIAPKE`, `GAIAPKN`). With one star nothing is moved. The 1.0" comes from 25 point-like stars on
  four development fields: their offsets scatter about the field's median by 0.3" (median), at most 0.8"; one further
  peak was a wrong one, 4" away, and the limit leaves it out.

## Class of a star

Redrock's galaxy and quasar ranks of a detection on a star are dropped only when STAR is its best class, or its
chi2 is within the margin of the best. The margin is 9 (redrock's `min_deltachi2`), which is meaningful only with
the shared-fibre factor on the patch noise (`APS_BIN_COVARIANCE` on, the default). When STAR does not win, all classes
stay and the star's mask row is withdrawn.

## Whole-field target (`galaxy`)

1. A galaxy of the table covers half of the valid pixels or more: the whole-field row takes its centre, D26, axis
   ratio and angle; a detection within 2" of the centre is part of it; class and redshift come from the brightest
   region of the ellipse that has data, away from stars.
2. Else, detections that are not stars cover half of the valid pixels or more: the whole-field row is kept.
3. Else as before.

A field kept by either rule is checked after classification: with no galaxy or quasar rank, or the best such rank
beyond z = 0.1 (a galaxy that fills half a field is nearby), the field is treated as without the rule. The patch table
is rebuilt as today, the field target and returned rows are classified, and the sidecar says `FIELDTGT = fallback`.
The catalogue redshift is not used. A wrong redshift below 0.1 is not caught.

The table can be made from SGA-2020 with `tools/make_sga_extract.py`; none is shipped.

## Line candidates of the 3D detection

With `catalog`, the candidate table of seg3d gets `label`, `promote`, `star_source_id` and `star_sep_arcsec`. A
candidate within `mask_radius(G)` of a star is labelled `star`: it stays in the list and is not merged into the
patch table.

## One owner per spaxel (`--exclusive_spaxels` of ExGal and Gal)

Off by default. Targets (`T` rows) compete for the spaxels their patch-table apertures share: a spaxel goes to the
one with the smaller elliptical radius in units of its own aperture. The downstream size factors do not change who
owns it. The whole-field row and its sources may share. Not yet applied to the class spectrum of the preparation.

## Output

`<head>_gaia_sources.fits`: the stars with `detected` and `mask_radius`; header: catalogue state, release, date,
service, checksum, query, field offset, rule used, chi2 margin, largest area cut, apertures with discs left out.

## Not done

A mask radius from the star's contrast with the local light (the upper limit is used);
"probable stars" without significant astrometry.

Tests: `tests/test_ifu_gaia.py` (no network).
