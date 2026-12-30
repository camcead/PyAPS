# Gaia stars and the whole-field target in the IFU preparation (`aps_ifu_gaia.py`)

All are off by default. The star mask (`seg2d_star_mask`, next section) is on only with `seg2d_region = contrast`.

| Setting (CLI `--...`) | Default | Meaning |
|---|---|---|
| `seg2d_gaia_mode` | `off` | `catalog`: saved Gaia DR3 catalogue (`aps_ifu_catalog.md`); replaces `seg2d_search_gaia` and `seg2d_mask_stars` |
| `seg2d_field_target` | `current` | `galaxy`: keep the whole-field target when a galaxy fills the field |
| `seg2d_galaxy_table` | none | galaxies: `ra`, `dec` (deg), `d26` (arcmin), `ba`, `pa` (deg E of N) |
| `seg2d_star_chi2_margin` | 9 | see "Class of a star" |

## Stars masked before sizing (`seg2d_star_mask = auto`: on with `seg2d_region = contrast`, off otherwise; LIFU)

A bright foreground star on a galaxy was detected as a patch of its own of the galaxy's light, or enlarged the galaxy's
ellipse. With the switch on (`aps_ifu_starmask.py`), before the detection:

* The stars are the Gaia sources with parallax or proper motion above 5 sigma (the `STAR` class of
  `aps_ifu_catalog.md`, which also asks for a good single-source fit or a high star probability and leaves out galaxy
  centres and Gaia's galaxy and quasar candidates), at the date of observation. Where the light of two or more stars
  agrees on an offset, all are moved by it; a star with a light peak of its own within 1.0" is put on that peak.
* The radius of a star's disc is `mask_radius(G)` for the beam of the field (fibre and seeing of the header).
* The image is detected once with every disc filled from the light round it. A star whose disc touches an extended
  source of that detection (light wider than 1.5 beams, or more than four beam areas) is **excluded**; a source that
  is only the rest of the star's own light does not count.
* **A star on the core of an extended object is not excluded** (`cores`): the nucleus of a galaxy or the central star
  of a nebula stays in its object and in its spectra. The disc sits on a core when, with the stars subtracted as point
  sources, the brightest place of the extended light is in it, or the light falls outward from it in five of six
  directions faster than the wing of the star; or when the star makes less than 85 % of the light the disc would take
  away and a peak is left under it (lone stars: 87 to 120 %). A knot much fainter than the star on it is not seen
  in white light; `seg2d_region = contrast` looks for it in the emission lines of the field, which a star does not have
  (two lines seen at three places or more, over 120 A apart), and puts the star back.
  The summary counts them as `n_core`.
* **In a star cluster or a star field the stars are the targets** (`made_of_stars`): when the discs of three stars or
  more take over a quarter of an extended region, and the stars are not as many per area beside it, the region is made
  of stars and none of them is excluded. When they take over half of it, or it covers over half of the field, the second is
  not asked.
* The detection, the sizes and the figure are then made from the image with the discs of the excluded stars filled.
  Every other star is left in the image and is a target like any source.
* An excluded star gets a mask row (`type = M`, `flag = 4`). Its spaxels are in no spectrum: not in the class and
  redshift spectrum, not in ExGal or Gal (binning included). A patch centred within 1.5" of the star keeps it (the
  patch is then the star itself or a nucleus). Line candidates on a star are not merged (below). Filled values are never
  part of a spectrum.
* The sidecar says `STARMASK = on` and lists `excluded` and `light_seen` for every star. Without a catalogue no star is
  masked, the log says `Gaia catalogue: NONE for this field`, the other settings apply as before and the sidecar says `GAIACAT = failed`, `STARMASK = off`.
  `star_mask` of `<head>_seg2d_summary.json` then has `on: false` and `catalogue_ok: false`. The services are asked
  twice, 20 s apart. The answer is kept as `<head>_gaia.json` with the products and used again by the next run, so a
  rerun has the same stars and the same patches; delete the file to ask again.
* Not for mIFU bundles (one patch each) and not with `seg2d_mode = layered`.

Only Gaia entries on the observed field (the footprint of the data, not the rectangle of the image) enter: the others
are no source, get no patch and no mask row, are not listed in the sidecar and are not counted. The one case kept is a
star brighter than G 16.5 just outside whose disc reaches into the field: the spaxels under it are filled for the
detection and left out of the spectra by its mask row (`place = wing`); it is not counted as a source. The same holds
for `seg2d_gaia_mode = catalog`.

### A galaxy over half of the field (`seg2d_whole_field`, off by default, LIFU)

When the ellipse of a patch covers more than `seg2d_whole_field_share` (0.5) of the observed field, ExGal and Gal
(binning included) take the whole field for that patch instead of the ellipse. The row, its ellipse and its class and
redshift spectrum do not change. The spaxels are in the patch map (`ANALYSIS` rows).

* Left out by default: the spaxels of every moving Gaia star on the field, wherever it is.
  `seg2d_keep_star_pixels = True` keeps star pixels in ExGal and Gal, for every patch; sizing and the class spectrum
  still leave excluded stars out.
* Other sources outside the ellipse keep their own patches and their pixels are part of the whole-field analysis;
  `seg2d_whole_field_sources = False` leaves them out. No redshift is compared.
* Not for mIFU bundles, and only with the APS white image (the grid of the cube).

### What is recorded

* `<head>_patchmap.fits` (written whenever the star mask is on or a patch takes the whole field): header `KEEPSTAR`,
  `WHOLEFLD`, `WFSHARE`, `WFSRC`, `WFID` (patch id, 0 none); `REGIONS` column `ANALYSIS`; image `LEFTOUT` on the cube
  grid, bits 1 excluded star, 2 other moving star, 4 other source (left out of the whole field), 8 wing of a star
  outside, 16 never observed.
* `<head>_seg2d_summary.json`: `star_mask`, `whole_field`, `holes_share`, `footprint_spaxels`.
* `<head>_gaia_sources.fits`: columns `excluded`, `light_seen`, `place`, `moving`; HDU `NOTMOVING` lists the other Gaia
  sources on the field.

With the switch on, `seg2d_search_gaia` and `seg2d_mask_stars` are not used, and `seg2d_star_patches` is not either.
`--seg2d_star_mask False` gives the behaviour described below.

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
  Gal applies the star rows (`flag = 4`) too.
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
