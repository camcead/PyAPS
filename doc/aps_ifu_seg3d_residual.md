# seg3d: emission-line sources on what seg2d leaves (`aps_ifu_seg3d_residual`)

Looks for faint, separate emission sources on the part of a LIFU field that no patch of seg2d covers.
On by default for LIFU LR and HR since version 2.1 (setting `seg3d`).
Made to be believed, not to be complete: a false patch is much worse than a missed one, and most fields give nothing.

Sections 1 to 4 were written before the first run on data. A later change is added at the end with its date and reason.

## 1. Input

- The fibre spectra of the single exposures, read by `aps_ifu_sources.load_field` (APSOB), and the patch map of seg2d
  ([aps_ifu_contrast.md](aps_ifu_contrast.md)), all rows: whole objects, sources, parts and masked stars.
- Only fields with full dithering: at least 3 exposures, at most 10 % of the field never observed. Else nothing is searched.
- An mIFU bundle is one patch, so there is nothing outside it to search.

A field that does not qualify is skipped with a line in the log (`INFO: seg3d: not searched ...`).

## 2. Search

1. **Area.** Half a beam and more from every seg2d source and masked star, one beam from the edge and from any spot never observed
   (beam: fibre and seeing). The faint light of a whole object is searched where its continuum is below 1.5 times the noise of one
   fibre and channel. Fibres on a source or on brighter light are not used at all.
2. **Wavelengths.** The ranges of the mode in `script_params.yaml`. Left out in them: 100 A at both ends of the arm as CPS delivers it (mostly outside the ranges already), sky lines, fixed instrument wavelengths, 12 A (HR 5 A) round detector gaps, at
   low resolution all that both arms cover.
3. **Spectra.** Running median continuum (120 A) and slit residual taken off; line filters of the instrument profile and
   broadened by 100 and 250 km/s.
4. **Fit.** At each place and channel a point source (seeing, at least 1 arcsec, and fibre) on a constant level, in every exposure
   alone. The noise is the measured scatter per channel, fibre and place, and within 60 A of the line.
5. **A line** has S/N >= 4.5 and
   - >= 3 without any one exposure, and not much less than a steady source leaves there; >= 2.5 without any one physical fibre;
   - fluxes that agree between the exposures (p > 0.01);
   - S/N >= 3 also without taking off the level round it (a gap in extended light is no source when the sign is turned);
   - a profile not narrower than the instrument (cosmic rays are);
   - no dip beside it, no light 5 times stronger, of either sign, within 3 places on the slit.
6. **A source:** two such lines of S/N >= 5.5 each, measured at the same place, more than 30 A apart. Together >= 8 and above
   everything the controls of the field give. The image of the two lines has a peak of its own there: the wing of a seg2d source is
   no new source (section 6).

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

## 5. Changes before the evaluation (30 December 2026)

Made on the 26 pointings that set up the method, before any of the others was searched. Reasons:
- Galaxy fields left no place to search because the whole object covers them: its faint light is searched now (2.1).
- Both lines are measured at one place; before, each had its own peak and real pairs fell apart.
- One exposure 3 instead of 2.5, one fibre 2.5 instead of 2, second line 5.5 instead of 4.5, 30 A apart, narrow and dip tests, gaps: each
  removed sources that the second visit did not show, or structure near 5600 A that both signs had.
- Confirmation: fibres on seg2d sources are left out in the other visits too; the 200 chance wavelengths avoid other lines of the place.

The pass criteria of section 4 are unchanged. After this commit the search is frozen for the evaluation.

## 6. Second version, after the first evaluation (30 December 2026)

The first run on the 78 evaluation pointings met the criteria for reality but not for *separate*: the first picture looked at showed the wing of
a bright knot that seg2d already has, 3 arcsec away. Its lines are real, the patch is not new. Added, as a rule that can
only remove: with all fibres used, the image of the two lines must have a peak of its own within half a beam of the place, outside every
seg2d source, 3 sigma above the saddle to anything brighter, and at least 15 % of the brightest light within 2.5 beams (the ripple of the
fibre pattern). It was written after one picture and before any other was opened. All other values are unchanged. Both runs are reported.

## 7. Third version (30 December 2026)

The two turned "sources" above S/N 8 (one in the set-up fields, one in the evaluation fields) came back in the other visits. Both lie
beside a much brighter line on the slit, 9 to 220 times stronger and of the other sign: the correction of the cross-talk
takes off too much there. The rule against leaks looked only at light of the same sign and 10 times stronger. It now takes either sign and 5 times.
Found on the controls alone, not on the sources. This again can only remove. Nothing else is changed.

## 8. Results (30 December 2026)

104 repeated LIFU pointings, one visit of each searched. LIFU only: an mIFU bundle is one patch. Sources with S/N >= 8 (both lines together):

| run | fields | sources | turned copy | shifted copies per field | confirmed / deep enough | no deep second visit |
|---|---|---|---|---|---|---|
| version 1 (frozen), evaluation, LR | 60 | 27 | 1 | 0.002 | 19 / 23 | 4 |
| version 1 (frozen), evaluation, HR | 18 | 21 | 0 | 0.014 | 19 / 21 | 0 |
| version 3, evaluation, LR | 60 | 19 | 0 | 0.002 | 13 / 16 | 3 |
| version 3, evaluation, HR | 18 | 13 | 0 | 0.014 | 11 / 13 | 0 |
| version 3, set-up, LR | 20 | 9 | 0 | 0.000 | 9 / 9 | 0 |
| version 3, set-up, HR | 6 | 0 | 0 | 0.000 | 0 / 0 | 0 |

Against the criteria of section 4:
- **Turned copy.** Version 1 failed: its one turned source was "confirmed" by the other visits. Version 3 has none, but it was written after that failure
  was seen, so these fields are no blind test of it. A new set of fields is needed for that.
- **Shifted copies.** Pass.
- **At least 90 % confirmed.** Not reached: 38 of 44 (86 %) and 24 of 29 (83 %). The target was set to 80 % after this result. Of the five missed by version 3, three just fail a limit and have the line ratios
  of one redshift; two look false.
- **Few per field.** Median 0, most 5 in the evaluation fields; 6 in one set-up field, a giant HII region.

**The pictures** (criterion 5) removed 12 of the 33 confirmed: all 6 of the giant HII region (real gas, but no separate source: bridges, edges and
over-subtraction beside very bright knots), 3 with a source that moves or is spread out in the second visit, one with a different flux and place there, and 2 whose second
line cannot be seen by eye in it. **21 are left, in 11 fields**: 15 LR and 6 HR; 18 of them in the evaluation fields. The pictures were judged by one reader, who
knew which visit was which.

**Same fibres in other fields.** For each of the 21, the fibres were measured at the same two wavelengths in up to 64 (LR) and 22 (HR) other
fields. Both lines above 2.5 happened in at most one of them. No fibre or detector feature explains any source.

**Line ratios, looked at afterwards only.** The search knows no lines. For all 21 the two wavelengths are a pair of well known lines at one redshift
(for example 5007 and 6563 A, or 4959 and 5007 A), for one of them only when the peak of its double line is used. A random second wavelength does this in about 5 % of cases.
One pair (6563 and 4959 A) asks for a stronger 5007 A line at a wavelength that the search leaves out as sky. It is there in both visits, S/N 23 and 21, three
times as strong as the 4959 A line, as it must be.

**Completeness** (made-up sources, the shipped settings): of those with each line at S/N 7 to 12, about half are found (93 of 195); at S/N 5 to 6 about one in seventeen (7 of 116). An empty
field therefore says little. Most losses are places where one exposure or one fibre carries the light.

**Pipeline.** The preparation stage run with the setting on gives the same three sources, with the same numbers, as the test scripts for the field tried.

**Use.** With one visit only, a source is a candidate: about 1 in 14 of the testable ones looks false, and about a third is not a clean separate source. A picture
of each should be looked at, and none believed without one in fields of bright, crowded gas.

## 9. What the pipeline makes of a source

`<head>_seg3d_residual.fits` lists the sources with their two best lines and has their pixels in the image `PATCH`; the header holds the
numbers of the controls of this field (`S3LIMIT`, `S3FLIP`, `S3SLID`, ...). Each source is also a patch of the field (`add_patches`): a row
with `flag = 3`, the smallest ellipse round its pixels, and its pixels in the patch map (`RULE = seg3d`; `PARENT` is the object whose
faint light it lies in). It then goes through classification, ExGal and Gal as every other patch. The redshift is that of the
classification; the search itself gives none. A failure of the search is a warning in the log and changes no other patch.

**Inside a galaxy.** The light of a galaxy between its knots is searched; the knots are known sources and are not, although they have no patch of
their own. A source found inside an extended object, in the ellipse round it or within three beams, is part of that object when the object's own spectrum,
without the fibres within a beam of the source, shows one of its two lines within 200 km/s (`is_part`; 4.5 times the error). The mean
spectrum of hundreds of fibres has so little noise that the rest of a sky line stands far above it. What the dedicated sky fibres show at that wavelength is therefore
taken off, its scatter between their bundles is part of the error, and masked channels do not count. The limit in velocity is that narrow because the spectrum of the
object holds light at the velocity of each of its parts. Such a source then gets no patch, and the object takes in its pixels. When the object shows neither line, the source is something else and
is a patch. No redshift and no line list is used. A part can be what links the
next source to the object. The column `PART` of the list has the number of the object (from 1), 0 for a source of its own.
