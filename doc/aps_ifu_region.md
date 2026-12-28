# Weighted, grown region for patch redshifts (`aps_ifu_region.py`)

Setting `class_region` of the IFU preparation: `circle` (default, unchanged) or `light`.

With `light`, the spectrum from which a segmentation patch gets its class and redshift is built as follows:

1. Candidates: the spaxels of the patch outline of the 2D segmentation and those within 10 arcsec of the patch
   position. Spaxels of other patches, and 2 pixels round them, are left out.
2. Weight: the white-light image of the segmentation minus sky (median outside all patches), smoothed with a
   Gaussian of 1.5 pixels; positive values only. One weight per spaxel, the same at every wavelength.
3. Growth: 8 spaxels first, then 1.6 times more at each step, brightest first. The S/N of a step is the median per
   channel of flux over error, with the shared-fibre noise factor of exactly those weights, summed in quadrature
   over the arms. A larger region replaces the best one only when the S/N rises by 2% or more.
4. A channel without data in a spaxel is left out and the weights renormalised.

The circle is kept for the whole-field row, for line-only rows of the 3D detection, for a position that is in no
segment, and when the run has no 2D segmentation of its own. The same input gives the same region (ties are broken
by pixel number). The values 1.5 pixels, 10 arcsec and 2% were set before the study that led to the rule and were
not tuned.
