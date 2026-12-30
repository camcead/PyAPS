# Sources of a LIFU field: local contrast and emission lines (`seg2d_region = contrast`)

`aps_ifu_sources.py` and `aps_ifu_linesearch.py`, used by `ifu_seg2d` with `--seg2d_region contrast` (off by default).
Detection only: no spectrum, no measured flux and no redshift is touched or used. SEP finds the pixels.

## Why one SEP pass misses what the eye sees

The eye compares a spot with what is right beside it. One SEP pass over the white image compares it with one sky level
and one noise value for the field. When a galaxy fills the field, that "noise" is the light of the galaxy, and a knot
must be brighter than the galaxy itself to count. Smoothing without a new noise value makes it worse: the filter lowers
the peaks, the threshold stays. The noise of the pipeline errors does not help either: in white light the scatter between
exposures is several times the formal error, because calibration, sky residuals and sampling dominate.

## Steps

1. **Fibres.** All fibres of the array of every single exposure (also those with TARGUSE = S inside the array), at their
   fibre positions, exposures brought to one level (`aps_ifu_expscale`), white light with the weights of the collapse.
2. **Slit residual.** What fibres side by side on the slit show and their neighbours on the sky do not, is taken off.
3. **Stars.** Every catalogued moving star that shows is fitted with one point spread for the field (a Moffat profile, its
   width per exposure, `aps_ifu_starfit.py`) and taken off before the detection, so its rings and halo make no source and no
   whole object; it comes back as one source whose size follows its brightness. The discs of the stars cut out of an
   extended source (`seg2d_star_mask`) are filled from the light round them.
4. **Noise.** Each fibre minus the overlap-weighted fibres of the OTHER exposures. Its size follows
   `s0^2 + (c light)^2 + (h gradient)^2`, fitted per field, times a factor for fibres of a noisy part of the slit. A fibre
   that one exposure alone lifts is dropped. 200 noise fields with random signs and the measured tails go through the
   weights of the cube and through every filter below. The step from fibre to fibre that the hexagonal pattern leaves
   on a slope of the light is taken off with a smooth model of the field.
5. **Compact sources.** SEP runs on the difference of two smoothings, at four scales (half, one, two and four beams), in
   units of its own noise, without a background and without a kernel. A split is kept only when its dip is significant. A
   source must stand without any one exposure, and at the two wide scales
   higher than the deepest dip of the empty sky: residual that is dark somewhere is bright somewhere else.
6. **Extended light.** Compact sources filled, smoothed over two beams, compared with the level of the dedicated sky
   fibres and its error; one region is one object, never split.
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
8. **One list.** Overlapping extended light of the two images is one object. A source in its light is its child (PARENT
   of the patch map); the object encloses it. A catalogued moving star that is not cut out is never a child.
   A source that only the line image shows and only one emission line carries is no patch, so no spectrum, class or
   redshift is made of it: it goes to `<head>_seg2d_candidates.fits` (place, size, wavelength, S/N, id of the object it
   lies in, 0 for none; also in the summary file). One line: without it, and what is within 30 channels of it, less than
   2 sigma of the source is left; for a source found in one slice, no other line at the same place. Seen in white light
   as well, or with a second line, it is a patch. `--seg2d_single_line_patches True`: these are patches too.
   The file also gives the lines of the object it lies in round the source (`PARENT_LINES`: wavelength and directions of six that show it).
   Such a source stays a patch when its wavelength is one of those lines, see below (`--seg2d_own_line_knots False`: never).
   `--seg2d_line_children False`: no rows for children. No region is smaller than one beam. The row of the patch table is
   the smallest ellipse round the region; the region itself is in the patch map.

Every object gets a source on its nucleus, the place of its highest light, also when no compact source is found there,
and the class spectrum of the object is taken there, not at the middle of its ellipse.

If the line image cannot be made, this is printed, `contrast.lines.error` in `<head>_seg2d_summary.json` says why, and
the patches of the white light stay. If the whole step fails, the usual ellipses are used, with a warning. A field with
holes (more than 10 %) and a single exposure keep their own rules (one pass, nothing split). A patch without an observed
spaxel is dropped, in every mode. Extended light round a moving star that is masked, or at the edge beside a star whose
wing enters the field, is the halo of that star and no patch (`star_halos` in the summary). `<head>_seg2d_images.fits` holds the two images that were searched.

## A knot on the line of its own galaxy (`seg2d_own_line_knots`, on by default)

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
| slit window | 17 places, 20 places apart | a few times the profile of a fibre bundle on the slit |
| continuum | median of 120 A | wide against a line, narrow against the sensitivity |
| line filters | 3 and 9 channels | instrument profile and three times it |
| shift of the exposures | 65 A | wider than any line filter and not a distance of strong sky lines |
