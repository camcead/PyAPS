# Gaia sources of an IFU field (`aps_ifu_catalog.py`)

A saved, repeatable Gaia DR3 catalogue for one field, and the rules that say which sources are stars.

Used by the star mask of the IFU preparation (`seg2d_star_mask`, `aps_ifu_gaia.md`).

## 1. The catalogue

`get_catalogue(ra, dec, radius_deg, path)` returns `(table, provenance)`.

* One cone, all sources (up to 50 000; a full answer is an error, never a silent cut).
* Services in turn: the ESA, Heidelberg and Potsdam TAP services, then VizieR (`I/355/gaiadr3`). Each has 30 s.
* The rows are written to `path` (JSON) with the release, service, query, date and checksum. A later call for a
  cone inside the saved one reads the file and needs no network. A file of another release or selection (the saved
  `request`), damaged, or without a date is not used.
* If nothing answers: `(None, {"error": ...})`. The caller must flag the field; it must not treat it as a field
  without stars.

`positions_at(table, mjd)` applies the proper motion to the date of observation.

## 2. Which sources are stars

`classify(table, galaxies=())`, first rule that applies:

| Class | Rule |
|---|---|
| `GALAXY_CENTRE` | within 2" of the centre of a catalogued galaxy (only when `galaxies` is given) |
| `GALAXY_LIKE` | Gaia galaxy or quasar candidate, or that probability above 0.5, without a significant parallax |
| `STAR` | parallax or proper motion above 5 sigma, and RUWE < 1.4 or star probability above 0.5 (inside a catalogued galaxy only RUWE < 1.4) |
| `UNDECIDED` | the rest: nothing is masked for them |

Parallax alone misses many distant stars, and proper motion alone takes many galaxies of cluster fields: both
tests and the galaxy veto are needed. No catalogue of galaxy centres is shipped yet.

## 3. Helpers

* `mask_radius(G, fwhm)`: upper limit of the masked radius, `max(3.25, 3.70 + 0.85 (16 - G))` arcsec, scaled by
  FWHM / 2.4 arcsec.
* `match()`, `field_offset()`: detections to stars (1.5" without a field offset) and the offset of a field from
  three stars or more.
* `label_candidates()`: a line candidate of the 3D detection that sits on a star's position is labelled `star` and
  marked not to be made into a patch. It stays in the candidate list. Only the position counts: no redshift, velocity
  or line match removes or demotes a candidate.

Tests: `tests/test_ifu_catalog.py` (no network).
