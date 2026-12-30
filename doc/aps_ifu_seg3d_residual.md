# seg3d on what seg2d leaves (`aps_ifu_seg3d_residual`)

Looks for faint, separate emission sources on the part of a LIFU field that no patch of seg2d covers. Off by default.
Made to be believed, not to be complete: a false patch is much worse than a missed one, and most fields give nothing.

Sections 1 to 4 were written before the first run on data. A later change is added at the end with its date and reason.

## 1. Input

- The fibre spectra of the single exposures, read by `aps_ifu_sources.load_field` (APSOB), and the patch map of seg2d
  (`seg2d_region = contrast`), all rows: whole objects, sources, parts and masked stars.
- Only fields with full dithering: at least 3 exposures, at most 10 % of the field never observed. Else nothing is searched.
- mIFU: not searched (one bundle is one patch).

## 2. Search

1. **Area.** Half a beam and more from every patch, one beam from the edge and from any spot never observed (beam: fibre and
   seeing). Fibres inside a patch are not used at all.
2. **Wavelengths.** Left out: 100 A at both arm ends, sky lines, fixed instrument wavelengths, at low resolution all that
   both arms cover.
3. **Spectra.** Running median continuum (120 A) and slit residual taken off; line filters of the instrument profile and
   broadened by 100 and 250 km/s.
4. **Fit.** At each place and channel a point source (seeing and fibre) on a constant level, in every exposure alone. The noise is
   the measured scatter per channel, fibre, place; the S/N has unit scatter by construction.
5. **A line:** S/N >= 4.5; >= 2.5 without any one exposure; >= 2 without any one physical fibre; fluxes of the exposures
   agree (p > 0.01); at least 3 exposures cover the place; no line 10 times brighter within 3 places on the slit.
6. **A source:** two or more such lines within 1.3 arcsec, not the same line twice. Combined S/N of the best two >= 8 and
   above everything the controls of the field give.

No redshift, line list, catalogue or single line enters. Two lines may be at any two wavelengths.

## 3. Controls, reported beside every result

| Control | What it tests |
|---|---|
| sign of the spectra turned | residuals of sky, slit and calibration, which come with both signs |
| exposures shifted against each other in wavelength (8 shifts) | chance peaks and cosmic rays |
| turned sources sent through the same confirmation | whether the confirmation lets false ones pass |
| the confirmation at wavelengths beside the lines | its chance rate at that very place |
| the same fibres at the same wavelengths in other fields | a defect of the detector or the fibre |

## 4. Pass criteria

**One source is confirmed** when all hold:
1. It is in the accepted list of one visit (section 2).
2. The other visits of the same place, not used to find it, show both lines at the same place (within 1 pixel, 0.5 arcsec, after the
   visits are aligned) and wavelength: each S/N >= 2.5, together >= 5.
3. The same measurement at 200 pairs of wavelengths beside the lines gives as much in at most 1 % of them.
4. The fibres that saw it show nothing there in other fields.
5. A picture (line images of both visits, spectra) shows a compact source and two lines. This can only remove, not add.

With one visit only, a source is called "seen in separate exposures", not confirmed.

**The method passes** when, on fields not used to set it up:
- the turned copy gives at most 1 accepted source per 20 fields, LR and HR apart, and none of them is confirmed;
- the shifted copies give at most 0.05 accepted per field;
- of the accepted sources whose second visit is deep enough (expected S/N of both together >= 7), at least 90 % are confirmed;
- the number per field is small: median 0. A field with more than 5 is looked at by eye before anything is believed.

If the turned copy fails, the threshold goes up or the method is dropped; the finds are then not reported as confirmed.

**Fields.** Repeated pointings of galaxies and clusters first; then quasar, lens and blank fields. No star clusters, Galactic nebulae or
rich star fields. A quarter of the pointings (by a hash of the group number) sets up the method; the numbers above are from the
others, run once with the frozen code. One visit per pointing is searched (the deepest); all others only confirm.

**Completeness.** Point sources with two lines put into the fibre spectra on searched places, S/N 5 to 12 per line. Reported, not
a criterion.
