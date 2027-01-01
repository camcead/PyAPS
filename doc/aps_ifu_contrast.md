# Sources of a LIFU field: local contrast and emission lines 

`aps_ifu_sources.py` and `aps_ifu_linesearch.py`, used by `ifu_seg2d` in the preparation of every LIFU field (the
default since version 2.1; `aps_ifu_prepare.SEG2D_REGION`). It needs `seg2d_white_src: APS`. An mIFU bundle is one patch.
Detection only: no spectrum, no measured flux and no redshift is touched or used. SEP finds the pixels.

## Why one SEP pass misses what the eye sees

The eye compares a spot with what is right beside it. One SEP pass over the white image compares it with one sky level
and one noise value for the field. When a galaxy fills the field, that "noise" is the light of the galaxy, and a knot
must be brighter than the galaxy itself to count. Smoothing without a new noise value makes it worse: the filter lowers
the peaks, the threshold stays. The noise of the pipeline errors does not help either: in white light the scatter between
exposures is several times the formal error, because calibration, sky residuals and sampling dominate.

## Steps

1. **Fibres.** All fibres of the array of every single exposure (also those with TARGUSE = S inside the array), at their
   fibre positions, exposures brought to one level (`aps_ifu_expscale`), white light with the weights of the collapse,
   in the wavelength ranges of the mode (`script_params.yaml`).
   Cosmic rays are taken out before the sum (`spikes`): channels where a fibre stands far above its continuum and the fibres of
   the other exposures at the same place see nothing, less than half of what any source in that fibre would give them. An emission
   line, also of a point source, is seen by them and stays. The cube and the spectra are not changed.
2. **Light of the slit** (`aps_ifu_slit.py`). Fibres side by side on the slit share two things that are not on the sky. A
   little of the light of a bright fibre falls on its neighbours, and the sky subtraction leaves the same remainder at the
   same slit place in every exposure. Both are measured where fibres of two exposures overlap: these saw the same sky,
   which cancels. The remainder is taken off only when it predicts exposures it was not fitted to (chance of taking one
   where there is none: `FALSE`), and when it makes the dedicated sky fibres more alike, which take no part in the fit.
   What could be smooth light on the sky as well stays on the sky.
3. **Stars** (`aps_ifu_starfit.py`). All catalogued moving stars are fitted together and taken off before the detection, so
   their rings and halo make no source and no whole object; each comes back as one source whose size follows its brightness.
   They keep the places the catalogue gives them relative to each other, which tells the members of a blend apart. Every
   exposure has its own shift, transmission and width; the field has one Moffat slope and one factor for the faint wing at
   each radius. What the model may miss joins the noise: a part of the light, the error of the places times the gradient,
   the error of the wing, and for a star it describes badly the part it misses. For extended light this error is not
   made smaller by smoothing, since fibres beside each other share it. A star that is badly described may have a galaxy under
   it: wider light at the same place is then fitted as well, and stays.
   A star cut out of its galaxy (`seg2d_star_mask`) has a patch of its own, which belongs to nothing; its disc is filled
   from the light round it for the galaxy. A star on the brightest place of an extended object is taken for one only when the
   shape of the other stars fits and little wider light is under it; otherwise it is the middle of the object and stays.
   A wide source that hardly stands out from the light round it, and needs no star once wider light is allowed there, stays too.
   Halos differ between fields (0.0002 to 0.0008 of the height of a star at 5 arcsec, falling as 1/r); that scatter counts as error of extended light.
4. **Noise.** Each fibre minus the overlap-weighted fibres of the OTHER exposures. Its size follows
   `s0^2 + (c light)^2 + (h gradient)^2`, fitted per field, times a factor for fibres of a noisy part of the slit. A fibre
   that one exposure alone lifts is dropped. 200 noise fields with random signs and the measured tails go through the
   weights of the cube and through every filter below. The step from fibre to fibre that the hexagonal pattern leaves
   on a slope of the light is taken off with a smooth model of the field.
5. **Compact sources.** SEP runs on the difference of two smoothings, at four scales (half, one, two and four beams), in
   units of its own noise, without a background and without a kernel. A split is kept only when its dip is significant. A
   source must stand without any one exposure, also above a plane through the light round it: on the slope beside a nucleus the
   slope itself looks like light of a source in every exposure. At the two wide scales it must be
   higher than the deepest dip of the empty sky: residual that is dark somewhere is bright somewhere else.
6. **Extended light.** Compact sources filled, smoothed over two beams, compared with the level of the dedicated sky
   fibres and its error (of a few bundles, so with the tails of Student's distribution); one region is one object, never
   split. In a field so crowded that most of the region is within a beam of a star, it is the light of fainter stars and no
   object.
7. **Emission lines.** The continuum of each fibre is taken off, and every wavelength slice is searched for a compact
   source with its own noise (from the exposures and from the dedicated sky fibres), so no list of sky lines, no line
   list and no redshift is needed. Two heights are measured per field. `chance`: what Gaussian noise reaches `FALSE` times
   over all places and channels. `alone`: what is reached when the exposures are shifted against each other in wavelength
   (a real line then stands in one exposure only), or when the sign of the spectra is turned. A peak above `alone` counts;
   one between the two needs a second, independent one (same wavelength elsewhere, or another line at the same place).
   Every peak must stand in more than one exposure. Then steps 5 and 6 run on the weighted sum of the slices that hold a
   source. A line that is lower than the continuum and the same part of it in every fibre (correlation with the white light
   above 0.95) is a feature all stars share or a step of the calibration and is left out (`follow_continuum`). The zero of
   the line light is the sky bundle with the least of it: a nebula that covers sky fibres does not
   remove itself.
8. **One list, one patch for each object.** A galaxy, nebula or shell and everything in it or linked to it is ONE patch; its knots
   have no patches of their own, and their spaxels are all in it. Overlapping extended light of the two images is one object. Linked by
   position: a source in the light of the object, or a source of the line image within half a beam of its outline. Linked by its light: a source of
   the line image in the ellipse round the object or within three beams of it, when the object shows one of its lines
   within 200 km/s, above what the sky fibres show there (`shows_line`; two lines, or all it has, when the source is also seen in white light). What is linked to a part is linked to the object, so
   an arm or a filament is followed from knot to knot. A line source and a white one closer than one beam are the same source.
   Patches of their own keep:
   - catalogued moving stars;
   - a source of the line image alone with two lines or more of which the object shows none within 200 km/s: something behind it;
   - galaxies that share their light (`galaxies_of`): a second peak with at least 0.3 of the height of the nucleus over the sky and 3 times the light at the
     highest pass between them. In the fields tried the three pairs had 14 to 35 times, the brightest knots 1.9. A pixel goes to the galaxy its steepest way up in light leads to.
   A source in white light alone, inside the object, cannot be told from a knot without its spectrum: it belongs to the object.
   `LINE_CHILDREN` in `aps_ifu_prepare.py` (not a setting) gives the knots patches of their own again, with PARENT in the patch map.
   A source that only the line image shows and only one emission line carries is no patch, so no spectrum, class or
   redshift is made of it: it goes to `<head>_seg2d_candidates.fits` (place, size, wavelength, S/N, id of the object it
   lies in, 0 for none; also in the summary file). One line: without it, and what is within 30 channels of it, less than
   2 sigma of the source is left; for a source found in one slice, no other line at the same place. Seen in white light
   as well, or with a second line, it is a patch. `--seg2d_single_line_patches True`: these are patches too.
   The file also gives the lines of the object it lies in round the source (`PARENT_LINES`: wavelength and directions of six that show it).
   Such a source is part of its object, and no candidate, when its wavelength is one of those lines, see below. No region is smaller than one beam. The row of the patch table is
   the smallest ellipse round the region; the region itself is in the patch map.

The class spectrum of an object is taken on its nucleus, the place of its highest light, not at the middle of its ellipse.

If the line image cannot be made, this is printed, `contrast.lines.error` in `<head>_seg2d_summary.json` says why, and
the patches of the white light stay. If the whole step fails, the usual ellipses are used, with a warning. A field with
holes (more than 10 %) and a single exposure keep their own rules (one pass, nothing split). A patch without an observed
spaxel is dropped, in every mode. Extended light that peaks at a moving star and leaves nothing two beams wide where no star shines, or at the edge beside a star
whose wing enters the field, is the halo of that star and no patch (`star_halos` in the summary). `<head>_seg2d_images.fits` holds the two images that were searched.

## A knot on the line of its own galaxy

The lines of the object are looked for round the knot, 1.5 to 4 beams from it: outside its light, and where the object
moves as it does at the knot. The average spectrum of the fibres there, continuum off, must show a line above the level that
chance passes 0.05 times in the whole spectrum, above the channels beside it, in every exposure and in at least three of
six directions. Its error holds the scatter of the fibres, that of the dedicated sky bundles (they sit at different places of
the slit, so this is what a sky line leaves) and the structure of the average spectrum round it (what the stars leave).
The wavelength of the knot must lie within the width of that line at half of its peak: the
instrument profile and the motions there, as measured. No redshift, no line list, no chosen velocity.

Checked on 37 fields: 14 knots in 4 galaxies were kept, 37 candidates inside an object were not. With one exposure left
out, 18 of 42 kept knots came back, 193 of 543 of the other sources of the line image alone, 18 of 112 of the rejected
candidates (without a nebula whose lines also cover the sky fibres: there 10 of 12 come back and none is kept, so the rule
misses some). A knot at a chance wavelength passes in 0.04 to 1 % of the cases (2 % in a nebula with many lines), at
wavelengths with sky residuals in 0 to 3.5 %.

## The redshift of a part (`aps_ifu_parentz.py`)

Only used when parts have patches of their own (`LINE_CHILDREN`), and for a source of seg3d inside an object.

A part of a galaxy is faint, and the best of the many redshifts tried can be a chance fit. After the classification the fit at
the redshift of the parent (within 1000 km/s) is compared with the best one. It is taken when the best is not better by
more than 2 ln(range searched / 2000 km/s) in chi2 (per its value per pixel, when that is above one), which is what the longer
search gains by chance. Otherwise the part keeps its redshift: it may lie behind the galaxy. The patch map says which:
`PARENTZ` = `same`, `parent` (taken, with the ZWARN bits of a fit that is not the lowest), `differs` or `none`, and `DCHI2PZ`.
Parts whose parent is a star or has no redshift are not touched.

## The numbers

| Number | Value | Where it comes from |
|---|---|---|
| beam | sqrt(fibre^2 + seeing^2) | fibre 2.6 arcsec, seeing of the header |
| scales | 1/2, 1, 2, 4 beams | steps of two (undecimated wavelets); nothing is sharper than half a beam |
| `FALSE` | 0.05 per field and scale | chosen: the false patches one accepts; the thresholds follow from the noise fields |
| `LEVEL` | 2 sigma | chosen: outline of a region, and what is left of a source without one exposure |
| peak threshold | about 4 to 5 sigma | measured per field and scale: exceeded by `FALSE` noise peaks |
| noise `s0`, `c`, `h`, fibre factor | per field | exposures against each other |
| smallest area | one fibre (21 pixels) | instrument |
| ripple of one source | about 1 to 15 % of its peak | computed from the dither pattern of the field |
| slit window (line images) | 17 places, 20 places apart | a few times the profile of a fibre bundle on the slit |
| light of a fibre in others on the slit | 4.0, 2.4, 1.2, 0.3 in 10000 at 2, 3-4, 5-8, 9-16 places | measured in twelve fields of 2023 to 2026: the same; each field may move it within the scatter |
| size and step of the slit remainder | per field | what predicts exposures left out |
| places of fibres against the headers | -0.85, +0.35, -1.20, -0.25 % (x from x, y; y from x, y) | measured in ten star fields: the same; half an arcsec at the edge of the field; free within 0.3 % |
| continuum | median of 120 A | wide against a line, narrow against the sensitivity |
| line filters | 3 and 9 channels | instrument profile and three times it |
| shift of the exposures | 65 A | wider than any line filter and not a distance of strong sky lines |
