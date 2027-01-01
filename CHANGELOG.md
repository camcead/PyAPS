# Changelog

All notable changes to PyAPS are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/) (`MAJOR.MINOR`, patch releases as `MAJOR.MINOR.PATCH`).

## [2.1.0] - unreleased (2.1.0rc1)

The release candidate runs in the WEAVE production pipeline since 2026-12-31, with the settings files as shipped. All changes since 2.0. The summary says what differs with the shipped settings; the record below has every change with its date and reason.

### Summary

**On by default**

- **LIFU, seg2d:** sources are found by local contrast in white light and by their emission lines, from the fibres of the single exposures, with thresholds
  from the measured noise. An object is one patch of its own shape, with all its knots; separate galaxies and stars keep theirs. Moving Gaia stars are masked first
  (`seg2d_star_mask`). Before: one SEP pass on the white image, and ellipses. `doc/aps_ifu_contrast.md`, `doc/aps_ifu_gaia.md`
- **LIFU, seg3d:** a new search for sources with two or more emission lines on the sky that no patch covers. Its finds are patches
  (`flag = 3`) with class, redshift and products like every other. It replaces the search on the binned cube.
  `doc/aps_ifu_seg3d_residual.md`
- Both are for LR and HR, and need full dithering. With more than 10 % of the field unobserved, seg2d uses the SEP pass and seg3d is skipped, with a line in the log.
  An mIFU bundle is one patch, classified and analysed as a LIFU patch.
- **Redrock, all modes:** the settings measured on objects with public redshifts. On 503 held-back LR objects: right 292 -> 366, wrong without a
  warning 172 -> 24. For MOS, CHI2 and DELTACHI2 are on another scale than before. `doc/aps_rr.md`
- **Emission lines and stellar kinematics (IFU and MOS):** widths, fluxes and errors corrected; some columns change meaning. H-alpha and [N II] in high-resolution products.
- **Line strengths (IFU and MOS):** only emission lines with amplitude/noise of at least `aon_threshold` (4, in the emission line list) are subtracted
  before the indices are measured, and with a detected H-beta the other Balmer lines too. Before, every fitted line was subtracted, detected or not. All indices near a line change.
- **IFU cubes:** arm cubes of different size, places of fibres, noise of summed spaxels, bins.
- **FERRE:** incomplete runs are never merged; calibrated errors; new meaning of `FLAG_FR`; metallicity columns `MH`.
- **FERRE speed (MOS and IFU):** `pca_grids_FR` and `regrid_FR` are `True` in `configs/script_params.yaml.example`. PCA-compressed grids are used
  where they exist, otherwise the full grids; every spectrum is put once on the pixels of the grid, so parameters and chi^2 are not identical to those
  of the former method. A script parameters file without the two keys keeps both off. `doc/aps_ferre.md`, 4.4 and 4.5
- **FERRE line mask, high resolution:** also used for LIFU and mIFU patches (`use_linemasks_FR`), as for MOS. `doc/aps_ferre.md`, 6.3
- **Stages without any result** are marked: `APSQFLAG` is then not 0 and `APSEMPTY` names them. The job still ends well.
- **High-resolution red arm:** the mask at its end starts at 6765 A.

**Settings.** Every one is explained in `doc/CONFIGURATION.md`. The settings files of all modes have the same keys.

- *Added:* `seg2d_star_mask`, `seg2d_single_line_patches`, `cube_pm_fix`, `fibre_placement`, `BIAS_PPXF`,
  `EMI_TIE_MODE`, `EBmV_MAX` (settings files of the modes); `IFU_patch_workers`, `pca_grids_FR`, `regrid_FR`, `wd_nomask_FR` (script parameters).
- *New meaning:* `seg3d` now switches the new search. In 2.0 it switched the search on the cube.
- *Changed value:* LIFU `seg2d_white_src` `weave` -> `APS`, `seg3d` `True` (new meaning); mIFU `seg2d_extract` and `seg2d_exclude_ctarg` `False`;
  high resolution `LMAX_EMI` 6400 -> 8600.
- IFU runs without `--wlranges` use the ranges of the mode in the script parameters.
- `TARGET_SNR` and `TARGET_SNR_GAL` are the real S/N of a bin. Automatic values: 7.5, 15, 20 or 30 (2.0: 20, 30 or 40, on a S/N that took neighbouring spaxels as independent).
- *Removed:* every other `seg3d_*` key. What they set is switched in the code only (`aps_ifu_prepare.CUBE_SEG3D`, off).
- *Named in the record below but in no release, and not settings any more:* `seg2d_region`, `seg2d_mode`, `seg2d_aps_thresh`, `seg2d_deblend_mode`,
  `seg2d_deblend_params`, `seg2d_gaia_mode`, `seg2d_line_children`, `seg2d_own_line_knots` and the other `seg2d_*` options, `patch_map`, `--exclusive_spaxels`, `seg3d_residual` (now `seg3d`), `rr_profile`, `APS_RR_PROFILE` and `TARGET_SNR_SCALE`.
- A removed key in an existing settings file, script parameters file or command is named in the log and ignored.

**To do when updating:** products of LIFU fields, and all products with emission lines, made before must not be mixed with new ones. Bring the new keys into
`configs/script_params.yaml` (`doc/CONFIGURATION.md`); an old file works too.

### Fixed (IFU_ExGal: the largest galaxy of a field got too few workers, 2027-01-01)

- The patches that start first share the workers by their number of bins. That number was cut at the number of workers before it was used, so with 40 workers a galaxy of 3600 bins and one of 50 bins got the same share, and the large
  one ran on for hours after the others had ended. The real numbers are used now (`aps_ifu_patch_pool.WidthBroker`). The products do not change.
- Tests: `tests/test_ifu_patch_pool.py`.

### Fixed (IFU and MOS: stellar kinematics that stopped at a wrong solution, and their errors, 2027-01-01; doc/aps_ifu_ExGal.md)

- **Cause:** with a narrow line profile the search of pPXF, which starts at 200 km/s, could stop with h3 or h4 at its limit of 0.3 although another solution fits far better. In synthetic low-resolution galaxies with
  a dispersion of 80 km/s most bins gave 53 km/s. The Monte Carlo fits of good bins stopped there too now and then, so the quoted error of `SIGMA` was up to ten times too large (11 instead of 1.2 km/s).
- **Now:** a fit, also of the simulations, that ends with h3 or h4 above 0.295 is repeated from the velocity and dispersion of a fit without h3 and h4, and the one with the lower chi^2 is taken. Other fits do not change.
  Where many fits end at the limit (low S/N, or a dispersion far below the resolution) the pPXF step takes up to three times longer.
- **He I 5876** in emission is left out of the stellar fit in the bins that show it (5 sigma and 5 % of the continuum). It is next to Na D and was always in the fit. With an H-beta equivalent width of 60 A it moved the velocity of a synthetic high-resolution galaxy by
  13 km/s and its dispersion from 150 to 105 km/s. Spectra without the line keep all their pixels. `PPXF_MASK_EMISSION: 0` switches this off as well.
- **MOS** had the same two faults and has the same two changes. Of 108 synthetic low-resolution fibres, 2 had stopped at the limit (54 and 55 instead of 80 km/s, now 81), and at 80 km/s the median quoted error of `SIGMA` was 10 km/s and is now 2.5, with
  a median true error of 0.8. The median line fluxes do not change. With an H-beta equivalent width of 60 A at z = 0.08, He I had made a dispersion of 150 km/s at high resolution 6 km/s too low, now 2.
- Tests: `tests/test_ifu_arm_join_fit.py`, `tests/test_mos_ppxf_second_start.py`.

### Fixed (LIFU: sources behind a galaxy counted as part of it, 2027-01-01; doc/aps_ifu_seg3d_residual.md)

- **Cause:** a source of emission lines in or beside a galaxy is part of it when the galaxy shows one of its lines. The galaxy's spectrum is a mean of hundreds of fibres with so little noise that the rest of a sky line, or a masked channel, counted as a line: at wavelengths without
  any line the test said yes in one of four cases. It also took any line of the galaxy within 500 km/s.
- **Now:** what the dedicated sky fibres show is taken off, its scatter between their bundles is part of the error, masked channels do not count, and the line must lie within 200 km/s. Used by seg2d and seg3d (`aps_ifu_linesearch.shows_line`).
- Tests: `tests/test_ifu_sources.py`.

### Changed (IFU: signal-to-noise of spaxels and bins, 2026-12-31; doc/aps_ifu_ExGal.md, 5.2.1)

- **Why:** the S/N of a spaxel was the mean flux over the rms error of its spectrum. A few pixels with very large errors (blue end, sky lines) set the noise, so the S/N was too low, most in high
  resolution with its short ranges, and bins became larger than the target asks for.
- **Now:** the spectrum is cut into blocks of 50 pixels; the medians of flux and variance in the blocks are added with inverse-variance weights that are the same for all spaxels of a patch (`aps_ifu_snr`).
  The S/N of a bin is still sum(signal) / sqrt(sum(noise^2)) / shared-fibre factor. Used in ExGal, Gal and the cube preview, for LIFU and mIFU. MOS is not changed.
- **The automatic target** is the value of 7.5, 15, 20, 30 nearest to the 90th percentile of the S/N *with shared fibres*, the quantity the bins are judged by. Before, the percentile was taken without that factor, which
  is about 1.8 for elements of 4 spaxels.
- **Effect:** compared with the scatter round the fits, the S/N of a bin is now right in low resolution (0.97-0.99, before 0.68-0.73) and 0.84-0.86 in high resolution (before 0.68-0.70), where the
  pipeline errors are larger than the scatter. The S/N of a spaxel rises by 1.6 (LR) and 1.3 (HR) in the median. Bins no longer overshoot the target, so there are more of them: 13 development fields, nearly all with target 7.5, have
  1626 instead of 809 bins, and 8 bright ones 9542 instead of 2933. The target changes in few patches (3 up, 3 down of 18 bright ones). In a nebula the S/N is now that of the continuum, not of the lines, and can be lower than before.
  `MIN_SNR` keeps slightly more spaxels. **IFU_ExGal takes 1.5 to 2.5 times longer** in fields that get two or three times the bins; a bright field can have over 3000 bins. To have fewer, set `TARGET_SNR`.
- The spectra of a bin are added as before. Weighted sums and the rejection of outliers were tested: they lose flux or change the velocity field for at most 9 % more S/N. The comparison is in the documentation.
- Tests: `tests/test_ifu_snr.py`, `tests/test_ifu_binning.py`.

### Fixed (IFU: the wavelength ranges of the mode are used everywhere, 2026-12-31)

- The ranges in `script_params.yaml` (`LIFU_LR_BLUE`, ...) were not used by the white image, the noise maps and the line searches of seg2d and seg3d, which took the whole cube with its unreliable ends, nor by any run
  without `--wlranges`. Now they are used by all of these. A run without `--wlranges` takes the ranges of its mode (IFU only, also `ifu_ExGal`, `ifu_Gal`, the L1 preview and the cube preview from Python) and says so in the log.
- No other wavelengths are cut. The margin that the line searches leave at the ends of an arm is counted from the end of the arm in the file, not from the range.
- Low-resolution fields keep their patches. In high resolution the noise at the ends of the arms was large enough to raise the detection thresholds: a nebula has more sources in white light and fewer weak ones from `seg3d`.
- Tests: `tests/test_ifu_wlranges.py`.

### Fixed (IFU: stellar dispersion at 1000 km/s in faint outer bins, 2026-12-31; doc/aps_ifu_ExGal.md)

- **Cause:** L1 sky subtraction can leave a smooth residual that is different in the two low-resolution arms. In the sum of hundreds of faint spaxels it is a step where the arms are joined, and pPXF follows it with a very broad line profile.
- **Now:** a bin with such a step is fitted on one arm, and a bin that still ends at the limit once more with twice the `MDEG`. All other bins keep their fit. In the development field with the fault, 9 of the 10 bins at the limit are cured. In 37 of 209 bins of its galaxy the fit uses one arm; the good ones among them change by 2 km/s in velocity and
  4 km/s in dispersion (median), and H-alpha does not change.
  Bins that stay at the limit are named in the log; there is no new column in L2.
- Tests: `tests/test_ifu_arm_join_fit.py`.

### Fixed (line strengths: the age and metallicity fit gave nothing on NumPy 2.5, 2026-12-31)

- `ssppop_fitting.compute_indices` put an array of length 1 into one element, which NumPy 2.5 refuses. The fit of the indices to single stellar populations (IFU and MOS, not part of the
  survey settings, `LS_MODE` 1) failed for every spectrum; the pipeline logged a warning and wrote NaN for ages and metallicities. Line-strength indices were not affected.

### Changed (IFU: the target S/N of the Voronoi bins is the real one, 2026-12-31; doc/aps_ifu_ExGal.md)

- **Why:** the target was a number for independent spaxels, multiplied by `TARGET_SNR_SCALE` before use. Nobody could read from the settings what S/N a bin gets.
- **Now:** nothing is multiplied. With `TARGET_SNR = None` the target is the value of 7.5, 15, 20, 30 nearest to the 90th percentile of the S/N of the spaxels:
  below 11.25 it is 7.5, to 17.5 it is 15, to 25 it is 20, above it is 30. The S/N of a bin includes the shared fibres. A number in `TARGET_SNR` or `TARGET_SNR_GAL` is used as it is.
  LIFU and mIFU, ExGal and Gal, and the cube preview use the same rule.
- `TARGET_SNR_SCALE` is removed from the code and all settings files. In an older file it is named in the log and ignored. **A number written for the old scale must be changed by hand:** times 0.375 gives the same bins.
- The numbers here are before the new S/N of the spaxels (the entry above), with which most patches get more bins.
- Faint patches (target 7.5) keep their bins. Bright ones get fewer bins with a higher S/N, because their target was 7.5 to 15 and is now 15 to 30: in bright LIFU fields large patches
  went from 598, 463, 1031 and 997 bins to 212, 169, 545 and 384, with a median S/N of 23, 24, 27 and 14 before and 35, 34, 55 and 22 now. Small bright patches (about 50 arcsec^2) can end with one or two bins
  (10 to 1, 11 to 2, 12 to 1, 23 to 2 bins). No patch failed that did not fail before. To keep more bins in such a field, set `TARGET_SNR`.
- With `APS_BIN_COVARIANCE=0` the target is the same number, but it is compared with a S/N that takes the spaxels as independent: bins are smaller, and their real S/N is below the target.

### Fixed (IFU: memory of IFU_ExGal, very slow Gal patches, redrock at the end of its range, 2026-12-31)

- **Memory:** every patch lane read both cubes again for every patch, and with a fixed E(B-V) the dust curve was computed once per spaxel. A high-resolution lane held 24 GB for a moment, and
  12 lanes together 286 GB in a job of 160 GB. Now the cubes are read once, before the lanes start, the lanes share them, and one dust curve serves all spaxels. The field that reached 286 GB now stays at 11 GB with 3 lanes and takes
  6 minutes on 20 CPUs (before: 9 minutes on 40). The requests (96 GB, high resolution 160 GB) are unchanged. IFU_Gal reads the cubes once too.
  Products are identical. `doc/SLURM_RESOURCES.md`, 13.8
- **Gal patches of galaxies:** when a detected galaxy also has STAR among its likely classes, the Gal analysis took its whole area in 2 arcsec bins, up to 1460 of them, each with a fit of 9 FERRE grids. In 2.0 the ellipse was
  half as large on both axes; this was lost when patches got their detected area. Such a row now uses the ellipse of half the axes (at least 10 arcsec), round the place of the class spectrum, so a star in front of the nucleus is still analysed.
  A field whose Gal stage took 3 h 42 min now takes 37 min (438 bins instead of 1460); its two star patches are identical. Patches whose best class is STAR keep their whole area, and so do patch maps made before (they do not have the three new columns `LIGHTRA`, `LIGHTDEC`, `BESTCLS`). `doc/aps_ifu_Gal.md`
- **Redrock, "edges must be within input x range":** the QSO archetypes do not reach the blue end of a low-resolution spectrum for z > 6.954, but redshifts are searched to 6.993. One such candidate stopped the classification of the patch, or of the whole MOS run,
  with the `tied` solver. The archetype now keeps its end value over the missing part (at most 2 % of its range). All other results are the same. `doc/aps_rr.md`, Known Limitations
- Tests: `tests/test_ifu_binning.py`, `tests/test_ifu_segment.py`, `tests/test_ifu_patch_pool.py`, `tests/test_rr_archetype_reach.py`.

### Added (IFU: the line mask of FERRE in high resolution, 2026-12-31; doc/aps_ferre.md, 6.3)

- The FERRE fit of LIFU and mIFU patches uses the line mask of the MOS fit, in high resolution only. It reads the same two script parameters,
  `use_linemasks_FR` (`True` as shipped) and `linemask_FR`; there is no new one. `aps_ifu_Gal.py` has the options `--uselinemasks` and `--linemask`.
  Before, high-resolution cubes were fitted without a mask. Low resolution is unchanged.
- Pixels in a masked window keep their flux and get a very large error in the fit only. `SNR_FERRE` and `CHISQ_FERRE` are taken over the fitted pixels, as for MOS.
  The header of the FERRE product says what was used (`LMASKUSE`, `LMASK`).
- Tested on high-resolution LIFU fields with stars. For giants of M 13 ([Fe/H] about -1.5) the median [M/H] of the bins goes from -0.95 to -1.32 in green and from -0.71 to -1.26 in blue
  for the brightest place; a fainter one goes from -1.13 to -1.93. Chi^2 is lower by a factor of 1.4 to 2.4 for these places. The mask does not have to be wider for the resolution of the LIFU:
  windows wider by 0.1 or 0.2 A on each side change the results by less than the scatter of the bins.
- White dwarfs: the MOS fit leaves them out of the mask (`wd_nomask_FR`). The IFU fit has no class of white dwarfs and uses the mask for every star.
- Tests: `tests/test_ifu_ferre_linemask.py`.

### Record: Redrock (2026-12-28 to 2026-12-30)

- Redrock: if the header of the first file cannot be read, the read is tried once more. If that fails too and the run still goes on, it uses the settings without a profile, and the product now says `RRPROF = none` (it said `measured`).
- Redrock: options rr_swap_rule (off/flag/keep) and rr_gap_cut; mark is ZWARN bits 2 and 27 (`choose` sets bit 28); rr_arm_balance (default on); rr_class_hint and rr_astrom_hint (off/warn/choose); DELTACHI2 recomputed after a swap.
- Redrock: `rr_astrom_hint` never acted: it looked for the files without their folder. Fixed.
- Redrock: `rr_solver tied` (shared template coefficients plus level terms per arm and CCD), `rr_sky_var` (variance and shapes of the sky residuals from the sky fibres, MOS), `rr_swap_rule none`, `rr_conflict_cut`; the measured settings choose them per observing mode.
- Redrock: `rr_dust star|all`: Galactic dust in the templates (a fitted E(B-V) with the SFD map value as a prior of bounded weight, so that a wrong map near the Galactic plane does not decide the answer). Without it the tied solver took reddened stars for QSOs at high redshift. On by default.
- Redrock: `rr_range_prior`: classes compared by chi2 + 2 ln(redshift range searched), so that a faint star does not lose to the many more trials of the other classes. On by default.
- Redrock: header keys that say how a product was made (`RRPROF`, `RRSOLVER`, ...); the options of one call no longer act on later calls; the tied solver also runs for one arm; the CCD step is never put on a telluric band; fallback conflicts are marked whatever the chi2 gap; `rr_swap_rule none` keeps bit 20.

### Changed (IFU: the preparation of a LIFU field is 4 to 8 times faster, 2026-12-30; doc/SLURM_RESOURCES.md, section 14)

- Wall times with the same patches: 22 -> 3.4 min (LR, 14 patches), 27 -> 5.6 min (HR, 11), 75 -> 9 min (LR, 44).
- The cube was read, corrected and put on the grid again for every patch. It is now read once and shared (`aps_utils.shared_reads`), as are the Redrock templates
  (`aps_rr`). Whole-cube reads no longer go through a memory map, and the gap mask is made without a loop over shifts.
- Patches are classified side by side in processes that share the cube, as many as the CPUs and the memory of the job allow (`aps_ifu_prepare.CLASS_LANE_GB`).
- The smallest ellipse round a region is compiled, the noise maps and the shifted copies of `seg3d` use threads (`aps_ifu_threads`, up to `mp_prep`) and less memory.
- The products do not change: images, pixels of the patches, classes and redshifts are identical bit by bit, ellipses to 1e-13. No new setting. The CPUs and the memory of the
  Slurm request are the same, and the time limit stays 6 h. Tests: `tests/test_ifu_prepare_speed.py`.

### Changed (IFU: one patch for each object, 2026-12-30; doc/aps_ifu_contrast.md, step 8)

- **A galaxy, nebula or shell with everything in it or linked to it is one patch.** Before, every knot and the nucleus had a patch of its own
  inside it. The settings `seg2d_line_children` and `seg2d_own_line_knots` are gone; `aps_ifu_prepare.LINE_CHILDREN` (off) gives the former patches.
- Knots beside the outline belong to it by their place (half a beam) or because the object shows their lines (in its ellipse or within three beams).
  What is linked to a knot of the object is linked to the object.
- Separate patches stay: catalogued stars, a line source of which the object shows no line, and galaxies that share their light, which are now taken
  apart. In twelve LR and HR fields there are 140 patches instead of 294: a spiral that fills the field 1 (45), an inclined spiral with three catalogued stars
  4 (26), a nebula with its stars 33 (59), a star field 43 (44). Three close pairs of galaxies are two patches each.
- `seg3d` knows the knots of an object although they have no patch, and a source it finds in an object is a patch only when the object shows
  neither of its two lines within 500 km/s; else it is part of the object (column `PART`).
- Tests: `tests/test_ifu_sources.py`, `tests/test_ifu_seg3d_residual.py`.

### Fixed (IFU: a cosmic ray was a patch, 2026-12-30)

- White light is summed from single exposures, and a cosmic ray of one channel could double the light of a fibre. Such channels are left out of the sum and of the line search
  when the fibres of the other exposures at the same place see nothing. Emission lines stay: they are on the sky in every exposure.
- The test that a source stands without any one exposure was passed on the slope beside a bright nucleus by the slope itself. It is now also made above a plane
  through the light round the source.
- A line source and a white one closer than one beam are one source (before: half a beam). Six fields compared: the false patch beside a nucleus
  is gone. The noise is measured without the hits, so sources near the threshold change too: 3 with S/N below 7 go and 7 come.

### Changed (arm joining: only the bad part of a faulty arm is dropped, 2026-12-30; doc/aps_utils.md, step 17)

- **Why:** where the levels of the two low-resolution arms differ by more than 50 % in their overlap, 5800-6800 A was dropped, with H-alpha and [N II]. Often only
  the blue end of the red arm is bad and the arm is normal 50 to 400 A further on.
- **Now** (`aps_utils.arm_fault_ranges`): each arm is dropped from the join to where it follows the continuum that fits both arms away from the join. If the
  data do not show that (faint spectrum, wrong level of an arm, no end before 6400 A), 5800-6800 A is dropped as before.
- **Effect:** in 13 LIFU fields 2.3 % of the spectra have a faulty arm with the wavelength ranges of the pipeline, and 10 % with the full arms; a fifth to a
  quarter of these, the brighter ones, now lose 80 to 540 A instead of 1000 A. The others are mostly faint and lose the same as before. In 12 MOS fields it is 1.8 %
  and a tenth. A field observed on two nights, one with faults: what is kept in the faulty spectra agrees with the other night within 5 % (median; 20 % for 95 % of
  the 20 A bins), better than the spectra without a fault; H-alpha/H-beta of a galaxy beside its centre is 5.1 (before 5.8, other night 5.0).
- IFU, and MOS ExGal, in low resolution; high-resolution arms do not overlap. Classes and redshifts do not change: Redrock is run on the separate arms.
  Tests: `tests/test_arm_overlap.py`.

### Fixed (IFU: a spaxel without data no longer spoils its bin, 2026-12-30)

- **Spatial and Voronoi bins, ExGal and Gal, since 2.0.** The errors of the spaxels of a bin were added in quadrature with the no-data error (1e18) of the masked
  ones among them, so one masked spaxel took the whole bin out of every fit at those wavelengths, and its masked flux was in the sum. Now the spaxels with data
  are summed, and flux and error are scaled by the same factor to the light of the whole bin (`ExGalPrepare.coadd_spectra`). Pixels where every spaxel has data
  do not change, nor do the bins. In low resolution most cases are 5800-6800 A, masked per spaxel where the two arms disagree in their overlap: H-alpha, [N II]
  and [O I] could be NaN with the line in the spectrum. In 11 LIFU fields, more than 5 % of the spectrum comes back in 8 % of the ExGal and 15 % of the Gal
  bins of the seven low-resolution fields (more than half of the bins in the worst one), in none of the four high-resolution ones, where only single masked
  pixels return. In a galaxy of the worst field H-alpha is measured in 31 of 32 bins, before in 14. Stellar kinematics, emission lines, line strengths, RVS
  and FERRE of such bins change. Tests: `tests/test_ifu_binning.py`.

### Fixed (line strengths and excluded spaxels, 2026-12-30)

- **Lines that are not detected are no longer subtracted before the line strengths (IFU and MOS).** `FLUX_CLEAN_EMI`, the spectrum of the line-strength step, was the
  spectrum less every fitted line. In galaxies without emission the fit takes up noise and template mismatch with weak lines, and their subtraction moved the
  indices (medians in three galaxies: HdA -0.64, Mgb -0.34, Fe5270 -0.40 Angstrom). Now it is less the lines whose `AON_<line>` is at least `aon_threshold` of
  `configs/ExGal_configs/ppxf-emission-lines.yaml` (4.0, not changed). That setting was only written to the products before. No new parameter. A line with `AON` NaN (not
  observed) is not subtracted. `EMISSION_EMI` and `MODEL_EMI` still hold all fitted lines; `MODEL_CLEAN_EMI` is the continuum as before. The header has the threshold as
  `AONMIN`. `aon_threshold` 0 gives the former result. Tests: `tests/test_line_tables.py`.
- **With a detected H-beta the other fitted Balmer lines of that spectrum are subtracted too, also below the threshold (IFU and MOS).** Judged alone, H-gamma and H-delta
  stayed in the spectrum although H-beta was clearly there. With lines of known flux added to four LIFU galaxies (H-beta equivalent width 1 Angstrom) the median error of HdA
  goes from -0.39 to -0.08 Angstrom and that of HgA from -0.36 to +0.19; Hbeta and the metal indices do not change, nor does a spectrum without a detected H-beta. No new
  setting; not with `aon_threshold` 0, where all lines are subtracted. Emission without a detected H-beta stays in the index: see `doc/aps_ifu_ExGal.md`.
- **IFU: excluded spaxels next to Voronoi bin 0 counted as its members.** Excluded spaxels carry minus the number of the nearest bin, and minus 0 is 0. They now
  take the nearest of the other bins (-1 if there is only one bin), so `BIN_ID` of an excluded spaxel is always negative. The bin spectra never held these spaxels;
  `BIN_ID`, `NSPAX` of bin 0 in patches with spatial pre-binning, and the maps change, where there are such spaxels (none in the 141 patches checked). Tests: `tests/test_ifu_binning.py`.

### Fixed (stages without any result, 2026-12-30)

- Fields with a very large SFD dust value (close to the Galactic plane) had empty emission-line and index
  tables (IFU patches could be lost as a whole): the dust correction multiplied flux and errors by up to 1e55 and every pixel then counted as one without data. A map
  value above 4 mag (new key `EBmV_MAX` of the ExGal parameter files) is no longer applied. The spectra are then not
  corrected for dust, `EBMV` is 0, `ERR_EBMV` NaN, and the headers have bit 2 in `EBMVFLAG` and the number in `EBMVNOFF`.
  Other fields do not change.
- pPXF fitted all pixels of a spectrum that had no usable one, and wrote kinematics without meaning. Such a spectrum now has
  no result (NaN), MOS and IFU.
- **`APSQFLAG` is no longer 0 when a stage gave nothing.** The bit of STAR_TABLE or GALAXY_TABLE is set when RVS, FERRE, PPXF,
  EMI or LS has no file, no rows, or not one finite value. The new header card `APSEMPTY` names the stages and the merge
  writes the reason to the log. Before, only an extension without any input file was flagged.
- The log of the MOS emission-line stage says how many targets failed and why.

### Changed (IFU: the release settings, 2026-12-30)

- `seg3d` finds are patches of the field, with their pixels in the patch map (`aps_ifu_seg3d_residual.add_patches`).
- `seg2d_white_src` other than `APS`: one SEP pass with ellipses, with a line in the log.
- The Gaia services are asked four times over about seven minutes (before: twice, 20 s apart). A field without a catalogue has
  no star masked, and the light of bright stars can then leave false sources; run it again later (`GAIACAT = failed` in `<head>_gaia_sources.fits`).

### Fixed (FERRE: runs of ferre.x that do not finish, 2026-12-30)

- **An older fault, in every version so far:** when a `ferre.x` died before its end (killed for memory, for example), the results
  it had written were merged as if they were complete. The run counted as a success, stars without a result in one grid
  silently got the parameters of another grid, and with several threads, whose rows are sorted only at the end, models and
  parameters could go to the wrong star. Now a grid counts only if its three files have one complete row for every star, in the
  order of the input, and `ferre.x` was not ended by a signal. Files of an earlier run are removed before the start.
- `opfmerge` matches the rows of the grids by identifier, not by position, and leaves out a grid with missing rows.
- A MOS run fails (exit code not 0, no product) if one of the requested grids has no complete result. Before, 2 of 9 grids were
  enough for a product.
- IFU: a bin gets no result if one of its grids failed; the patch fails if `ferre.x` was killed, as after a time-out. A grid
  without template files no longer shifts the numbers of the grids after it.
- The time limit of a `ferre.x` run was too short for HR and for 5D grids. It is now 600 s + 120 s per GB of the grid file + 120 s
  per spectrum, times pixels / 10000 for spectra longer than that, times 2.5 for 5D. It does not depend on the size of a PCA file otherwise.

### Added (FERRE: PCA-compressed grids, 2026-12-29)

- `pca_grids_FR` (`--pca_grids` of `aps_ferre` and `aps_ifu_Gal`), on in the shipped script parameters: FERRE reads PCA-compressed versions of the
  grids, `p_` for `m_` and `q_` for `n_`; the grid prefixes `p` and `q` switch it on too. Built with `tools/ferre_pca`
  (doc/aps_ferre.md, 4.4).
- `regrid_FR` (`--regrid`), on in the shipped script parameters: the spectra are put on the pixels of the FERRE grid once, instead of every model on
  the observed pixels; much less CPU time with the same `ferre.x` (doc/aps_ferre.md, 4.5).
- IFU: every bin is shifted to rest velocity before FERRE, as MOS spectra always were (doc/aps_ferre.md, 6.2). Before, a star
  with a radial velocity was fitted with its lines in the wrong place. The velocity is that of RVSpecFit for the bin, else the
  redshift of the patch. `LAMBDA_FERRE` is then at rest. `FERRE_RESTVEL: 0` gives the former behaviour. The new columns
  `VREST_FERRE` and `VREST_SRC_FERRE` (`RVS`, `PATCH`, `NONE`, `OFF`) say for each bin which velocity was used; the log names bins
  whose two velocities are more than 100 km/s apart.
- FERRE on mIFU data uses the MOS grids when there is no mIFU grid, and says so in the log (4.6).

### Added (IFU: the local contrast, `seg2d_region = contrast`, 2026-12-29; doc/aps_ifu_contrast.md)

- SEP on local-contrast images at four scales, in units of the noise measured between the exposures and sent through
  the same filter; a second pass for extended light above the dedicated sky fibres.
- Emission lines found in every wavelength slice, without a line list or a redshift, are always part of it.
- One patch for a whole object, its knots as children (`seg2d_line_children`); a residual along the slit is removed.

- `seg2d_single_line_patches` (off by default): with it off, a source that only one emission line shows, and the white
  light does not, is listed in `<head>_seg2d_candidates.fits` and is no patch.

- Catalogued stars are fitted and taken off before the detection; an object has a source and its class spectrum on its
  nucleus; `seg2d_own_line_knots` (on, only with this mode): a single-line knot on a line of its own galaxy is a patch.

- Stars, second version: all stars of a field in one fit with the relative places of the catalogue and a shift, transmission
  and width per exposure, so that bright blends leave no false object; a foreground star on a galaxy has its own patch.
- Light of the slit, second version (`aps_ifu_slit.py`): what bright fibres give their neighbours, and the remainder of the sky
  subtraction, both measured where exposures overlap. The noise between the fibres falls by 10 to 40 %.
- The redshift of a part of an object is held against that of the object (`aps_ifu_parentz.py`; columns `PARENTZ` and
  `DCHI2PZ` of the patch map).

### Fixed (IFU, 2026-12-30)

- `arms_ratio` with a value per arm stopped every step that reads single exposures; the pipeline always passes it.
- Knots and candidates name their object by the id it has in the final patch table.
- `seg2d_touching`: a chain of faint pieces does not join two objects with a real dip between them.
- `seg2d_star_mask`: no star of a cluster or star field is cut from every spectrum.
- An emission-line search, star fit or exposure scaling that fails leaves the patches of the white light.

### Fixed (tests, 2026-12-30)

- A failed assertion that quotes the placeholder of the data path was reported as skipped ("no WEAVE data"). It hid two tests that looked for
  source text; they test the behaviour of the seg2d and seg3d steps now.

### Fixed (IFU, 2026-12-29)

- `seg2d_star_mask`: a moving star on the core of an extended object (nucleus, central star of a nebula, a knot with
  emission lines in the contrast mode) is not cut out any more; `n_core` in the summary counts them.
- The light put in the place of a star at the edge of the field could run away by many orders of magnitude (a plane
  fitted to a one-sided ring); it stays within the values of the ring now.
- A seg2d patch without a single observed spaxel is dropped from the patch table.
- Fibres that L1 used as sky (TARGUSE = S) but that lie inside the array count as fibres of the array in the exposure
  scaling and in the noise images; they were left out.

### Fixed (IFU: a failed Gaia query no longer stops seg2d, 2026-12-29)

- Its multi-line message is written to the header on one line.

### Added (IFU seg2d: touching detections and the light of stars, off by default, 2026-12-29; doc/aps_ifu_prepare.md)

- `seg2d_lines`: emission-line knots belong to their galaxy (its ellipse encloses them; child patches,
  `seg2d_line_children`); a line source linked to nothing is its own patch.
- `seg2d_star_radius = light`: a star is masked only where its point-like light shows, as far as it shows.
- `seg2d_touching = dip`: touching detections with no real dip in the light between them are one object; a fainter one
  that stays apart is sized from its own pixels above the dip (a companion no longer takes the halo of its neighbour).

### Added (IFU: emission-line image for seg2d)

- IFU: new `aps_ifu_lines.line_image`: an emission-line image of a cube with no line list and no redshift (second detection image for seg2d; spectra and fluxes unchanged). Sky lines are masked from the subtracted sky; nothing is returned when the sign-flipped control finds as much.


### Added (IFU: `seg2d_region = coldhot`, experimental and off by default, 2026-12-29; doc/aps_ifu_prepare.md)

- A cold pass for large objects (no deblending, split only at a dip) and a hot pass for compact ones, which are
  children inside a large object. Its settings are not yet tuned or measured.

### Added (IFU: foreground stars are masked before anything is sized, on by default, 2026-12-29; doc/aps_ifu_gaia.md)

- `seg2d_star_mask` (`--seg2d_star_mask`, LIFU): moving Gaia stars are masked for the detection and the sizes. A star on
  an extended source is excluded from every spectrum (class and redshift, ExGal, Gal); any other star is a target.
- ExGal and now also Gal leave out the spaxels of star mask rows (`flag = 4`).
- Gaia entries outside the observed footprint are dropped (except the wing of a bright star just outside).
- `seg2d_whole_field` (on): for a patch whose ellipse covers more than `seg2d_whole_field_share` (0.5) of the
  field, ExGal and Gal take the whole field (`seg2d_keep_star_pixels`, `seg2d_whole_field_sources` say what stays
  in). The patch map records the analysis area and the pixels left out, by reason.

### Added (IFU: seg2d parents and children from the fibres, both off by default, 2026-12-29; doc/aps_ifu_prepare.md)

- `seg2d_region = parents`: one patch per connected region of detected light, without deblending, its ellipse the
  smallest one round the region and a margin of one fibre; no size factor in ExGal and Gal.
- `seg2d_children`: a patch for every source seen in both arms inside a parent of stars or a star cluster, and for
  every compact one away from the middle of a galaxy; a second source needs a dip in the light between it and every
  brighter one; parents keep all their pixels.
- A star's mask row is no longer applied to a patch within 1.5" of the star (was 1"): a patch that close is the star's
  own, and the mask emptied it.

### Added (IFU: fibre noise, and point sources fitted to the fibres, both off by default, 2026-12-29; doc/aps_ifu_prepare.md)

- `seg2d_fibre_noise`: gains of the exposures, bad fibres and the fibre noise, recorded in the seg2d summary.
- `seg2d_beam`: the same, and `<head>_beam_sources.fits`, point sources fitted over a local plane, with noise images and
  a threshold at 0.5 false peaks per image. The patch table is not changed.

### Changed (IFU: the sky along the slit is read through APSOB, 2026-12-29)

- `aps_ifu_segment.slit_fit` reads the single exposures through `aps_utils.APSOB` as every other cube read does.
  On five development fields the predicted residual moved by at most 0.0012 (values up to 0.09); on one exposure the
  gate, whose gain sat at its error, changed from applied to not applied.

### Fixed (IFU: an over-subtracted sky hid lit pixels from the exclusion map, 2026-12-29)

- `aps_ifu_exclusion` takes a negative median of the white image off before testing which pixels are lit.

### Changed (IFU: star positions from their light need agreement within 1.0", 2026-12-29; doc/aps_ifu_gaia.md)

- The light of each star is found by its centroid; two or more offsets must agree within 1.0".

### Added (IFU: a patch for every star that is cut, off by default, 2026-12-29; doc/aps_ifu_gaia.md)

- `seg2d_star_patches` (`--seg2d_star_patches`, with `seg2d_gaia_mode = catalog`): a point-like star is cut only from
  an extended patch that holds it and is not centred on it; every star that is cut and was not detected gets a patch
  (`flag = 5`), which does not count for the x3 aperture factor. Star positions follow the cube's pair of fibre
  positions when the two pairs differ, and, with fewer than three detected stars, the light of two or more stars
  that agree on an offset.

### Fixed (IFU: a star's mask row emptied the star's own patch, 2026-12-29)

- ExGal applied every mask row to every row. The mask of a star (`flag = 4`) is no longer applied to the patch
  centred on that star.

### Added (IFU: margin round the seg2d patches, and what is left to the line search, off by default, 2026-12-28)

- IFU: the exclusion map measures the noise of the whole-field row from the exposure differences when given.
- `seg2d_margin` (`--seg2d_margin`, default off): every seg2d ellipse holds its detected pixels and a margin round them
  (one fibre diameter, or the PSF of the image when wider); an ellipse that does already stays, none gets smaller.
- `aps_ifu_exclusion.exclude_map`: the pixels the line search leaves alone, by geometry only: every detection ellipse
  with its margin, the star mask rows, and of the whole-field row only the pixels whose light is above the noise.

### Fixed: H-alpha and [N II] in high-resolution products

- `configs/ExGal_configs/*HR*.json` (LIFU, mIFU and MOS): `LMAX_EMI` 6400 -> 8600 A (rest), as in the low-resolution files.
- IFU: the emission-line window is no longer cut 50 A before the ends of the spectrum (MOS never did this). At high resolution the
  cut would have hidden [N II] 6583 from z = 0.022 and H-alpha from z = 0.025. In low resolution the window changes only where
  8600 A (rest) is not covered (from z = 0.08), by the 50 A at each end. The window of the stellar fit is unchanged.
- What this gives with the default wavelength ranges (IFU and MOS), when H-alpha is in the red arm: H-alpha is fitted up to
  z of about 0.030 and [N II] 6548, 6583 up to about 0.027; [S II] 6716, 6731 only below about 0.005. The limit is not the end of the
  spectrum at 6780 A but the mask from 6765 A (observed; `gap_bands`, used with `safe_mask_gaps`; see the next entry).
- H-beta changes too, because it shares velocity and width with H-alpha, which is now in the fit: little where the lines are strong,
  by a factor of a few where H-beta is at the noise.
- A line is no longer reported without its partner (IFU and MOS, all resolutions; part of `EMI_UNOBSERVED_NAN`): [N II] 6548
  without 6583, [O III] 4959 without 5007, [O I] 6364 without 6300, the [N II] lines without H-alpha, and one line of a close pair
  ([S II], [O II], N IV, Si III) without the other. The stronger line of a doublet and H-alpha stay when only the weaker line is
  missing. The first three are also NaN when the stronger line got zero flux, and the [N II] lines when they are so wide that they
  took the flux of H-alpha.
- High-resolution galaxy products made before this need a rerun to have these lines.

### Changed: end of the high-resolution red arm

- `gap_bands`, all `*HR_RED` entries: the mask at the red end starts at 6765 A (observed), not 6750 A. Measured on the sky light in
  LIFU and MOS spectra: a fibre loses light over about the last 20 A before the end of its own spectrum (6775 to 6825 A, depending
  on the slit position and the date), and the inverse variance does not show it. At 6750-6765 A the fibres at the slit ends keep at
  least 90 % of their light (median) in all periods; at 6765-6770 A they keep 77 % in LIFU data of April to September 2024. Data from
  2025 on are good to about 6770 A. mIFU: same limit, not measured, because there were no high-resolution mIFU data to test.

### Changed (explorer: speed, memory and plots, 2026-12-29; doc/aps_explorer.md)

- The explorer reads from an `_APS.fits` product only the spectra of the selected target, not the whole file, and keeps one copy
  of a dataset for all sessions that show it (`aps_explorer_data.py`).
- Figures are sent as compact binary data and drawn once; scripts and styles are kept by the browser.
- The 3D cube and the FWHM overview are built from the distinct spectra only. Spaxels of a large field are averaged in blocks in
  the cube; before, most of them were left out.
- The map appears at once on an empty sky; the DSS image follows when a sky server answers.
- Additional IFU maps are images with every spaxel at its true size and place, and start with a different quantity each.
- Spectra: gaps between arms and masked ranges are left open, the panels of a tab share the wavelength axis, and the flux range
  follows the spectrum instead of its outliers.
- `tools/bench_explorer.py` measures times, bytes and memory with the real server and a browser.

### Added (explorer, 2026-12-29)

- Smoothing (display only), full flux range and keep zoom for the spectra. The browser remembers them.
- Every browser tab has a session of its own: two datasets can be open side by side.
- The sky image can come from the explorer's own server (`tools/mirror_sky.py`, `PYAPS_EXPLORER_SKY_DIR`). Opened from weaveOR, a
  page loads nothing from other servers.

### Fixed (explorer, 2026-12-29)

- The "continuum-subtracted" spectrum of the IFU emission tab still contained the continuum, without the emission lines. It is now
  the observed spectrum minus the fitted continuum.
- The masked ranges of the IFU emission tab came from a list of pixel numbers read as flags, so they were at the wrong
  wavelengths. Models are no longer drawn as zero in masked ranges.
- Session handling and access checks of the shared server are stricter.
- With weaveOR's sign-in the surveys of L2 MOS products are checked as well, and a file without a survey name is refused. An
  exposure shared by two surveys opens for the members of either; before, L1 files needed both.
- The sky map no longer reports its use to the makers of Aladin Lite.
- A failed link or load says why.
- A product that is written over while somebody looks at it gives a message to open it again, not new spectra under old names; the
  surveys are checked again at every reload.
- On a shared server one person can have 10 GB of datasets open (`PYAPS_EXPLORER_MAX_GB_PER_USER`); the ones opened first are closed.
- All datasets and loads of a shared server together stay below 85 % of the memory of its container (`PYAPS_EXPLORER_MAX_GB_SERVER`).
  When it is full, datasets nobody looks at are closed first, then the least recently used; a new load is refused rather than the
  server killed.
- Cube blocks at the edge of a field keep their brightness; the cube axes count from the field centre, so that spaxels are drawn
  with equal width.

### Security (lock file: certifi 2026.11.20, pillow 13.0.0, 2026-12-29)

- `requirements-lock-20261006.txt`: the versions of certifi and pillow with published critical flaws are raised.

### Fixed (line-spread function and emission-line fluxes, IFU and MOS, 2026-12-29)

Columns that change **meaning**: `SIGMA_<line>` (now the dispersion of the gas), `FLUX_<line>` and `ERR_FLUX_<line>` (now
integrated fluxes, unit without the 1/Angstrom). Columns that change **value**: these, `AMPL_`, `AON_`, `EW_` and all
their errors, `ERR_Z_` and `ERR_SIGMA_` of lines, `V`, `SIGMA`, `H3`, `H4`, the line indices, and the RVS and FERRE
results of the IFU. Products made before must not be mixed with new ones.

- The resolution curves of the bins went into the rest-frame fits without the division by 1 + z, and were read at the
  rest wavelength. Stellar and line dispersions of IFU_ExGal were too small, more so with redshift (none at z = 0), and
  the line-strength broadening was wrong by the same factor. `LSF_REST_FRAME: 0` gives the former behaviour.
- Emission-line templates of IFU_ExGal have the full width of the data in every kind of fit. With a fixed stellar
  continuum (the default) the lines were fitted with templates of no width: `SIGMA_<line>` held the instrumental width
  and could not go below the larger of 25 km/s and half the stellar dispersion. In the other fits the width of the
  stellar library stayed in it. The lower limit is now 1 km/s. `SIGMA_<line>` is therefore the dispersion of the gas, no
  longer the observed width. `EMI_LSF_FULL: 0` gives the former behaviour.
- With several resolution groups, only the line templates of the first group were scaled, while the fluxes of all bins
  were divided by the scale: line fluxes and amplitudes of bins in different groups differed by a constant factor.
  `EMI_SCALE_ALL_GROUPS: 0` gives the former behaviour.
- The fibres behind a spaxel are found from `FIBRERA`/`FIBREDEC`, the positions the cube was built from, not from the
  requested `TARGRA`/`TARGDEC`. Where the two differ by arcseconds, spaxels got the curve of the wrong fibre or the
  general one. `APS_LSF_FIBRE_POSITION=TARG` in the environment gives the former behaviour.
- MOS had the same faults except the first half of the first one: the curve of a fibre was read at the rest wavelength
  (PPXF, EMIPPXF, LS), and the lines were fitted without width and with the same lower limit. Same keys. The stellar
  continuum under the lines was made for all targets with one general curve and the redshift of the first target; each
  target now has its own (also `LSF_REST_FRAME`).
- `FLUX_<line>` is the flux of the line, the integral over observed wavelength (IFU and MOS), corrected for Galactic dust
  like the spectrum it is measured on (that correction is on by default). Before it was the
  weight of the template divided by its scale: wrong by the square of the scale (differs from target to target) and
  without the width of a pixel. `AMPL_<line>` is the height of the line in the spectrum; before it was wrong by the
  scale and left out the broadening by the gas. `AON_<line>` is `AMPL` over the error at the line. Ratios of lines of one
  target or bin were nearly right. `EMI_FLUX_ABSOLUTE: 0` gives the former values.
- MOS, several processes: line values stood under the names of other lines when targets with different lines finished out of
  order (since version 2.0). Names now move with their target. A failed target no longer stops the run.
- Lines that were not observed (chip gaps, between the arms, masked pixels) got any flux and `AON` up to 1e10. All their
  values are now NaN (`EMI_UNOBSERVED_NAN: 0`: as before).
- The headers say what was done: `LINEREV` 2 (absent in older products) and the state of each switch (`SW...` keywords, see
  `doc/weave_datamodel_v8.md`). `AMPL_` columns of `emippxf_BIN` have their unit. The version numbers are unchanged.
- The switches of this section can be 1/0, true/false or the same as text; the text "0" or "False" was read differently by
  IFU and MOS.
- Monte Carlo errors of the lines: the simulated spectra held the stars too, but were fitted with lines only, and had
  half the noise. They now hold the lines and the noise of the error spectrum, scaled to the scatter about the fit.
  `EMI_MC_LINES: 0` gives the former ones. Formal errors of flux and amplitude come from the fit (before: one constant).
- The stellar fit that gives the continuum under the lines (IFU and MOS) did not leave out the emission lines: strong lines
  lifted the continuum and lost flux and width. 800 km/s on each side of the strong lines are now left out.
  `EMI_MASK_STELLAR_FIT: 0` gives the former behaviour. The first stellar fit, which gives `V` and `SIGMA`,
  did not leave them out either and now does (`PPXF_MASK_EMISSION: 0`: as before; He I 5876 stays in, its mask would hide part of Na D). Very strong lines moved `V` by hundreds
  of km/s, and the line fit then failed.
- `EBMV` of the emission-line tables is the Galactic E(B-V) the spectrum was corrected for (before: NaN), `ERR_EBMV` 16 per
  cent of it. At |b| < 5 deg the SFD map is not reliable: `ERR_EBMV` is NaN, the headers have `EBMVFLAG` 1 and the number of
  such values in `EBMVNLOW`, and the log warns. The correction is still applied.
- `EW_<line>` took the continuum at `rest wavelength x (1 + z)` on the rest-frame axis, that is at the wrong place. This and
  the `EBMV` columns have no switch.
- IFU RVSpecFit and FERRE use the resolution curve of the bin, which they were given but did not use. The models are
  broadened from the width of the templates to that of the data; where the data are sharper than the templates nothing
  is done, and the log says for how much of the spectrum. `RVS_LSF: 0` and `FERRE_LSF: 0` give the former behaviour.
- RVSpecFit on mIFU data, in `aps_ifu_rvs` and `aps_rvs`: the library has LIFU and MOS templates only, so it failed. Without
  mIFU templates the MOS ones are now used, with a line in the log; mIFU templates are preferred where they exist.
- `aps_ferre.lambda_synth` gives all wavelengths of a PCA grid (`sum(NPCA)`), so that the LSF file has the right length.

### Changed (IFU: LIFU fields with holes, 2026-12-29)

- The share of the field never observed (gaps between fibres inside the outline, from the collapsed image of each stack
  cube) decides. Up to 10%: seg2d and seg3d run as before, and a seg3d candidate within one beam (fibre and seeing) of a
  gap inside the field, more than 3 arcsec from its edge, is dropped. Above 10% (missing dither steps): seg3d is not run,
  seg2d works on the APS white image with the gaps interpolated (`APSINTRP` in its header; a picture for finding
  extended light, not for flux), in `sep` mode and without splitting any detection. Sources that fell into a gap are
  missed. This replaces the one-patch rule of the same day.

### Changed (IFU: an mIFU bundle is one patch, 2026-12-28)

- The MIFU settings have `seg2d_extract` and `seg2d_exclude_ctarg` "False": no source extraction, the whole bundle is
  one patch, classified and analysed as a LIFU patch. Until now the runner asked for this but the settings files had
  priority and switched extraction on. To segment mIFU later, change these keys.
- The whole-field patch of an mIFU is the ellipse through the corners of the cube, so no fibre is outside it.

### Fixed (IFU: arm cubes of one observation that differ in size, 2026-12-28)

- CPS can write the two arm cubes of one observation with different widths or heights (same pixel scale). An APS
  id is a row and column number of a cube and APSOB used the ids of the blue cube for the red one, so it joined
  the red spectrum of another place on the sky (or stopped with `KeyError` on a full field). The ids are now those
  of the bluest cube (`aps_cube_corrections.reference_cube`); APSOB translates them for the other arm by sky
  position and leaves out, with a message, the spaxels that one arm does not have. Preparation, collapse, ExGal
  and Gal read the grid from the same cube. Cubes of equal size are read as before. Arms apart by a part of a
  pixel (up to half) are paired pixel by pixel as before, with a warning.
- seg2d and seg3d take cube data from `aps_utils`: `ifu_cube` (the spectra APSOB read, as a cube) and
  `read_l1_collapse` (CPS's collapsed image on the same grid, for the settings that still use it for seg2d).
- seg3d reads the arms once, joined by APSOB (LR and HR), and searches each arm's wavelength stretch of that cube.
  Before, it read one arm at a time and stopped on cubes of different size. In the low-resolution overlap it now sees
  the combined spectrum of the two arms. Its continuum-source image (before: CPS's collapse) and its line outlines
  (before: raw cube values, second arm left out for another size) now come from that calibrated, masked cube.
- `ifu_cube` also returns the position of every spaxel and the calibration line spread function; seg3d passes
  `caldir` to APSOB (it did not, so no curve was built) and takes the instrumental width of its line templates from it
  instead of the nominal R (low resolution red arm: about 2.4 A, not 3.1 A).
  It also asks for the spaxel-weighted curve, as ExGal and Gal do, and keeps one per spaxel
  (`IFUCube.fwhm_at`), for the checks of single candidates.
- `ifu_cube` gives weight 0 and flux 0 to every masked channel, also where APSOB marks it with the huge error (both
  arms masked in the joined overlap), so that `ivar > 0` means usable for everything built on it.
- The cube is held in single precision (as APSOB delivers the values), cleaned in place, and the APSOB object and the
  unbinned cube are freed when no longer needed, to keep seg3d's memory within the preparation job's.
- APSOB renames the per-spaxel line curves of the second arm to the ids of the first cube as it does its spaxels.
- Products of observations whose arm cubes differ in size, made before this fix, need a rerun.

### Fixed (IFU: fibres are placed on the cube by the pair of position columns the cube was built with, 2026-12-28)
- A single exposure has TARGRA/TARGDEC and FIBRERA/FIBREDEC. APS placed fibres on cubes (spaxel-weighted LSF, noise
  images, L1 preview) by TARGRA/TARGDEC, while the cube is built from FIBRERA/FIBREDEC, and on some observations the
  two differ by several arcsec. New `aps_ifu_positions`: where they agree (0.26 arcsec) nothing changes; where they
  differ the fibres are placed by the pair the cube itself was built with (found from where the cube has data), the
  observation is reported, and the patch tables get the header cards APSPOSOF (offset), APSPOSCU (pair the cube
  follows), APSPOSPL (pair used), APSPOSGE (pair the plate geometry supports), APSPOSGA
  (pair Gaia stars support), CASUVERS, CASUDATE and DATE-OBS. The world coordinates of a cube are never changed, and
  positions written to products are as before.

### Added (IFU seg2d benchmark options, development tool, 2026-12-28)

- `tools/ifu_bench_seg2d.py` runs the seg2d options of the benchmark on one field: four images (today's white, the
  PSF-filtered one, three source spectra, chi of six bands) times three detections (two passes, one pass without
  deblending, three smoothing scales), all under the blend rule. `aps_ifu_segment_options`; the pipeline does not use it.
- Its `--sky` choices: `today`, `min` (at most the sky fibres' median), `zero` (no level from the image; a level only
  where the image's median is significantly negative; `--noise` takes the noise from the variance maps, the variance
  plus the sky-fibre scatter, or the exposure-difference images).
- Its `--field-parent` (off by default): where light fills the field, one row over the whole footprint (`field`)
  is added as the parent; the other detections stay as they are.

### Added (IFU seg2d: detected areas, off by default, 2026-12-28; doc/aps_ifu_prepare.md)
- `--seg2d_region segment` (IFU setting `seg2d_region`; default `ellipse`, today): detection and area of every
  seg2d patch from `aps_ifu_segment`; ExGal and Gal apply no size factor to these rows.
- Step 1: fibres are placed on the cube by the pair of columns the cube was built with (the fix above).
- Step 2, slit residual of the white image (blue arm). Per exposure, the sky-subtracted continuum of the sky fibres
  in per cent of the subtracted sky, smoothed along the slit, with the width chosen by leaving one sky bundle out and
  bundles with light clipped. It is applied only if it predicts the left-out bundles better than no correction by more
  than the jackknife uncertainty of that gain (paired mean square per bundle). The error left is returned as the sky
  error; an exposure the gate refuses gets the pooled value of 1.1 per cent. `load_arms` takes `skysub=False`.
  On 8 development observations (23 blue exposures) the gate applied it to 13 and lowered the object-block rms in all
  13; on the red arm it is not used.
- Step 3, noise of the filtered white image: the local rms (disc of radius 2 PSF widths) of the filtered
  exposure-difference images, fibres at FIBRERA/FIBREDEC; with one exposure the variance of the white image with the
  shared-fibre factor. The filter is gap-aware: the kernel average of the data under it.
- Step 4, detection on the gap-aware S/N map: sep with no filter of its own, masked only outside the field outline.
  The threshold is the lowest, not below the Gaussian value, with at most 0.5 false detections per field on the
  exposure-difference images, counted where the real image shows no source.
- Step 5, large objects first: the gap-aware median of the image in a circle of radius 2 PSF widths, its noise from
  the same median of the difference images and the error of the sky level in quadrature; no deblending, at least the
  area of the circle.
- Step 6, compact objects: SEP with its default deblending on the image minus that median. The detection at the centre
  of a large object is part of it; the others are judged by the blend rule below.
- Blends: every region found without deblending is a patch and keeps all its pixels; a component is a further patch,
  sharing them, only when the split is secure (apart by more than the PSF, above the saddle by the detection threshold,
  seen in both arms). Patch map columns `PARENT` and `BLEND`.
- The table row of a detected area carries the smallest ellipse around it (pixel corners inside, centre as
  RA_icrs/DEC_icrs); ExGal and Gal extract it with no size factor; the patch map keeps the detected area.
- Step 7, the area: the segment joined with one PSF-wide circle, marked truncated at the edge of the field. The patch
  map has `AREA`, `RULE` and `TRUNCATED`. The growth rules built before this and their constants are removed.

### Added (IFU: patch map, off by default, 2026-12-28; doc/aps_ifu_prepare.md)

- `--patch_map` (IFU setting `patch_map`): the preparation step writes `<head>_patchmap.fits` with the spaxels of
  every patch and names it in the `PATCHMAP` card of the patch tables. The ExGal and Gal stages take the spaxels from
  it instead of the ellipse. The columns of the patch table do not change, and with the areas of today the selected
  spaxels are those of the ellipses. The classification step is unchanged (it uses its own small circle). This is the
  way an area of another shape can reach the later stages.

### Changed (IFU seg3d: low resolution lists candidates and makes no patches, 2026-12-28; doc/aps_ifu_prepare.md)
- `seg3d_merge` is now "False" in the LIFU low-resolution settings (LR11, LR21, LR41), as it already was for high resolution and mIFU. A cautious choice: how reliable the line-only patches at low resolution are is still being measured. The candidate table is unchanged. A real source seen only in lines gets no patch until this is solved; `seg3d_merge: "True"` turns it on.

### Fixed (IFU seg3d: merge into a patch table read from disk, 2026-12-28)

- `merge_into_patch_table` now recognises the mask and whole-field rows when the `type` column holds bytes (a table
  read back from FITS). Before, the whole-field row rejected every candidate as a duplicate. The pipeline builds the
  table in memory and was not affected.

### Fixed (IFU seg3d: the purity checks skipped the single-exposure test, 2026-12-28)

- The exposure test now applies to candidates and sign-flipped detections alike before the single purity, the group
  purity and the loudest flipped event. Before, the single purity and the loudest event used it for neither sign, and
  the group purity for the candidates only.

### Added (IFU seg3d: measured outline for line sources, off by default, 2026-12-28)

- `seg3d_merge_outline`: the patch of a seg3d source takes its size, centre and angle from the source's own
  continuum-removed narrow-band image instead of the fixed circle. Off by default. On development data its sizes and two-visit agreement meet the values set in advance, but the line S/N of
  point sources in the outline is 3% below that in the circle, against a requirement of no loss: not to be enabled.

### Fixed (IFU seg3d: the whole-arm range of the field settings did not apply, 2026-12-28)
- The runner read `"seg3d_lmin": "None"` / `"seg3d_lmax": "None"` of the `IFU_params` JSON as not set and took the numbers of the site `script_params.yaml` (3700 and 9390 A on some). An explicit `"None"` now searches the whole arm; a number or a missing key is read as before. Where the YAML clipped, low-resolution candidate lists can change. Tests: `tests/test_ifu_seg3d_range.py`.

### Fixed (IFU: flag 3 of a patch table did not mean "added by seg3d", 2026-12-28; doc/aps_ifu_prepare.md)
- The extraction flags of `sep` went into the `flag` column, so a target that was merged and truncated also had 3. The column of a seg2d target is now 0; the preparation log lists sep's flags. 3 (seg3d) and 4 (star mask) are unchanged. Tests: `tests/test_ifu_patch_flag.py`.

### Added (IFU: a failed sky subtraction is marked on the products, 2026-12-28; doc/aps_ifu_prepare.md)
- The sky check only logged a warning and wrote `<head>_skyqc.json`. Its flag is now in the header card `APSSKYQC` (`ok`, `suspect`, `failed`, `unknown`) of the patch tables, the seg3d candidate table and the IFU L2 primary header. No column changes and the stage does not stop. The JSON of an earlier run is removed before the check. Tests: `tests/test_ifu_sky_mark.py`.

### Fixed (IFU: a patch below the target S/N was left unbinned, 2026-12-28)
- IFU binning: a patch that cannot reach the target S/N as a whole is one bin. PowerBin raised IndexError there, the retries at lower targets did not help, and the stage went on with no binning (every spaxel its own bin).

### Fixed (IFU ExGal: a patch failed at a redshift where pPXF has no window, 2026-12-28; doc/aps_ifu_ExGal.md)
- When the rest-frame window is too narrow the preparation sets `LMIN_PPXF` / `LMAX_PPXF` (or `LMIN_EMI` / `LMAX_EMI`) to `None` and says the fit is skipped, but the fit was still called and the patch failed with `TypeError: '>' not supported between instances of 'float' and 'NoneType'`. The skip is now applied to pPXF, the emission lines and the line strengths. The patch gets its product with what can be fitted: the lines without stellar kinematics, or only the table and binned spectra. Files of an earlier run for a skipped fit are removed. High resolution reaches this at a lower redshift than low resolution, as it covers less wavelength. The IFU viewer opens a product with an empty `GALAXY_TABLE` / `GALAXY_SPEC`. Patches with a window are unchanged. Tests: `tests/test_ifu_highz_window.py`.

### Fixed (LSF / FWHM cache read while another patch wrote it, 2026-12-28)
- Patches running side by side built and saved the same cache file in place, so one could read a part of it (`invalid load key, '\x00'`). `aps_lsf.atomic_pickle_dump` writes a temporary file in the same folder and moves it over the cache with `os.replace`; both cache writers use it. A damaged cache is built again, as before. Tests: `tests/test_lsf_cache_atomic.py`.

### Fixed (FERRE: a stage could hang for ever in ferre.x, 2026-12-28)
- FERRE: a ferre.x run has a time limit (600 s + 60 s per spectrum, or `PYAPS_FERRE_TIMEOUT` seconds) and is stopped there; its outputs are removed. In IFU Gal the patch is then reported failed (its product keeps the RVS results). IFU Gal also leaves out pixels outside the wavelength range of the grids: ferre.x does not finish on such a spectrum (HR with the full arm range instead of the `mod_wlranges` one).

### Added (IFU: one owner per spaxel between targets, off by default, 2026-12-28; doc/aps_ifu_gaia.md)
- `--exclusive_spaxels` of `aps_ifu_ExGal` / `aps_ifu_Gal` (runner key `seg2d_exclusive_spaxels`): a spaxel inside the patch-table aperture of another target, and at a smaller normalised elliptical radius there, is left to that target. The whole-field target may share. Tests: `tests/test_ifu_exclusive.py`.

### Added (IFU: line candidates on stars are labelled and not made patches, 2026-12-28; doc/aps_ifu_gaia.md)
- With `seg2d_gaia_mode = catalog` the seg3d candidate table gets `label`, `promote`, `star_source_id`, `star_sep_arcsec`; the merge skips `promote = False`. No candidate is removed. Without the setting nothing changes.

### Fixed (IFU seg3d: broad and off-centre lines lost, 2026-12-28)
- The line templates were 3 and 8 channels wide at any resolution. They are now the instrumental width of each arm, alone and combined with 50 (high resolution only), 200 and 500 km/s.
- The check of the single exposures looked at one position and one width. It now takes the best of positions within 1 arcsec and several widths (up to the template that found the line), chosen from all exposures together (only places two exposures cover), before leaving the strongest out. Tests: `tests/test_ifu_seg3d_arms.py`.

### Fixed (IFU: field centre of a field across RA = 0, 2026-12-28)
- The whole-field target of such a field was put at RA 180 with a width of 360 degrees. The radius of the earlier Gaia query also used sin(Dec) instead of cos(Dec) for the RA width.

### Changed (IFU: star mask radius law refitted, 2026-12-28)
- IFU, `seg2d_field_target = galaxy`: when the whole-field redshift cannot be right (no galaxy or quasar rank, or z > 0.1: a galaxy that fills half a field is nearby) the field is treated as without the rule, so no whole-field product is written that today's settings would not write.
- `aps_ifu_catalog.mask_radius` is `max(3.25, 3.70 + 0.85 (16 - G))` arcsec at an image FWHM of 2.4 arcsec (was `max(3.5, 4.0 + 1.1 (16 - G))`). It is a median fit to 1059 isolated stars of development observations only, each radius first scaled to FWHM 2.4 arcsec, because the function multiplies by the field FWHM / 2.4. Only used with `seg2d_gaia_mode = catalog`.

### Added (IFU: Gaia stars and the whole-field target in the preparation, off by default, 2026-12-28; doc/aps_ifu_gaia.md)
- `seg2d_gaia_mode = catalog`: saved Gaia DR3 catalogue, star rule with a galaxy veto, no mask on detection, stars cut only from other targets' apertures (mask rows `flag = 4`, at most 25 % of an aperture). `seg2d_field_target = galaxy`: the whole-field target stays when a galaxy fills the field. A saved catalogue of another release or selection is not used. Tests: `tests/test_ifu_gaia.py`.
- Fixed: the earlier Gaia option (`seg2d_search_gaia`) failed with the pinned astroquery (`radius` must be a keyword), and a failed query stopped the stage.

### Changed (IFU seg3d: high resolution stays a candidate list, 2026-12-28)
- `seg3d_merge` is `False` in the LIFU high-resolution configurations: candidates are listed and none is made into a patch until the search passes its tests at high resolution. Low resolution is unchanged.

### Fixed (IFU: failed patches, stale patch files, apertures and empty results, 2026-12-28)
- A failure of redrock was reported as "likely outside the WEAVE footprint" and the patch disappeared from `_targets_mod.fits`. The two cases are now told apart and the patch keeps its row: `CLASS` = `NOSPECTRA` or `RRFAILED`, `Z` NaN, reason in the new `<head>_patch_status.json` (written only when a patch failed). Failed rows come last when the table is renumbered.
- When every target patch failed, preparation crashed (`KeyError: 'A_world'`; empty classes read back as `b'nan'` counted as classes). The central target is now kept when no extracted target has a class and a redshift, and preparation exits with an error when no patch has them.
- ExGal and Gal could load the patch table of an earlier run. Preparation removes `_targets.fits`, `_targets_mod.fits` and `_patch_status.json` first, the generated scripts too, and `_targets_mod.fits` is now always written (also with `class_ntop = 1` or nothing to split).
- The factor 3 on the ExGal aperture of a single source depended on redrock's 2nd and 3rd class guesses. It now counts the sources of the patch table, not its class rows. Apertures can differ from before.
- A stage could end successfully without a product. `IFU_ExGal` / `IFU_Gal` now fail when they attempted any patch and wrote none (before: only from 10 patches on), when no patch of the table has a class and a redshift, and a merge that writes no file is no longer counted as written.
- Tests: `tests/test_ifu_failures.py`.
### Fixed (IFU seg2d sep: patches made of noise, 2026-12-28)
- With the automatic minimum area (the default), a smooth white image gave areas of 3-8 pixels, below one fibre, and noise peaks became patches. The area is now never below one fibre (21 pixels for LIFU). On 20 development cubes, detections without a catalogue counterpart went from 284 to 63; catalogue objects found 73 to 70 of 132, of which by chance 9.0 to 6.8. Mean false count per field on noise unchanged (0.75, 0.76); it rose on two undithered cubes, where the calibrated threshold came out lower. Tests: `tests/test_seg2d_robust.py`.

### Fixed (IFU seg2d layered: images with nothing to measure, crowded fields, 2026-12-28)
- An image without data, or with one value everywhere, raised an error; it now gives no objects, with a warning and `noise_source: no usable image` in the seg2d summary, as sep mode gives none.
- A crowded field (more than 40 sharp peaks) is now said to be one: a warning, and `n_peaks` and `crowded` in the summary. In such fields star clumps can be taken for large objects and sources are missed; `seg2d_mode: sep` is safer there. Detection itself is unchanged. Tests: `tests/test_ifu_layered.py`.

### Fixed (IFU: noise of the collapsed patch spectrum allows for shared fibres, 2026-12-28)
- **Why:** the spectrum given to redrock for a patch adds the inverse variances of its spaxels as if they were independent. Neighbouring cube spaxels share fibres, so the errors were too small and with them ZERR.
- **Now:** for cube inputs the inverse variance of the collapsed spectrum is divided by the square of the shared-fibre factor of exactly those spaxels, arm by arm. The flux is unchanged. Fibre spectra (MOS) are unchanged; `APS_BIN_COVARIANCE=0` switches it off. Tests: `tests/test_collapse_noise.py`.

### Changed (IFU: very small Voronoi bins join a neighbour, 2026-12-28)
- With the target on the S/N with shared fibres, a faint field could get a few large bins and fragments of S/N below 1 between them. A bin below half the target is now merged into an adjacent bin; where that would leave fewer than three bins, a quarter of the target is tried once. Fields without such a bin are unchanged. Tests: `tests/test_ifu_binning.py`.

### Added (quality flag for a failed sky subtraction in IFU preparation, 2026-12-27)
- The preparation stage reads the sky fibres of the single exposures behind each cube (`aps_ifu_skyqc`) and reports `ok`, `suspect` (sky fibres disagree) or `failed` (sky over- or under-subtracted): a `SKYQC` line, a warning and `<head>_skyqc.json`. A flag only; no data change. Tests: `tests/test_ifu_skyqc.py`.

### Fixed (seg3d merge added one object many times, 2026-12-27)
- Candidates were compared with the existing targets but not with each other. Of the candidates within 3 arcsec only the one of highest S/N is now merged. On candidate tables of earlier runs, 22-61 % of the targets merged at the floor of 15 were such repeats.

### Fixed (seg3d purity scan could not ask for a threshold above the merge floor, 2026-12-27)
- IFU seg3d: a candidate has to remain (3 sigma) when the strongest single exposure is left out, which removes cosmic rays left in one exposure (new candidate column `exposure_snr`); where the single exposures cannot be read the candidates stay listed and none is promoted.
- IFU seg3d: continuum is a running median (same input, same table), the noise is measured on the filtered cube away from sources, a position is searched when half the template has data (replaces the edge veto, so undithered cubes are searched), partly covered spatial bins are scaled to full area, and a cube with nothing searchable fails the step.
- IFU seg3d: a candidate inside an existing patch ellipse counts as the same object, and the whole-field row no longer counts in the duplicate check (a source at the field centre was rejected). Candidates stay in the candidate table.
- The scan grid ended at S/N 15, which is the merge floor of the shipped LIFU configs. It now reaches 50. A threshold where the purity is measured below `seg3d_merge_min_purity` is no longer used: the next higher passing one is taken, or nothing is merged. This can only raise thresholds or enable a merge above 15 on fields where nothing passed before.

### Fixed (seg3d group purity scan ignored the configured minimum number of lines, 2026-12-27)
- The scan counted groups of 2 lines while the merge asked for `seg3d_merge_group_min_lines` (3 in the shipped LIFU configs). It now uses the same number. Tests: `tests/test_seg3d_merge.py`.
### Fixed (IFU seg2d after review, 2026-12-28)
- With these configs a LIFU cube is run by default in `seg2d_mode = sep` on the APS white image with the fixed 2.5 (calibrated on gappy cubes). This is neither the earlier default (`sep` on the CPS image, "today" in comparisons) nor `layered`; comparisons report it on its own.
- `layered`: a field filled by a large object no longer gets an unusable noise value with a fixed threshold (compact sources vanished silently); a confirmed star close to a nucleus no longer removes the galaxy (only a candidate whose light is gathered round the star); the arms of one exposure are grouped by start time within a tolerance; `calibration_ok` is false when the blank-field threshold was taken.

### Changed (layered IFU seg2d after the cube corrections, 2026-12-27; doc/aps_ifu_seg2d_layered.md)
- The APS white image and the noise images are in flux per fibre beam (the cube-spaxel factor is divided out) and on the corrected position grid.
- `aps_ifu_ExGal`: the aperture of a large object from `seg2d_mode = layered` is not tripled (it is the isophotal diameter already); other targets as before. The sidecar gets `ra`, `dec`.
- Single-exposure fields: the threshold from the inverted image is not below 4 noise units.
- Compact search on a removed galaxy: the level and small-scale scatter of what is left (medians over 9") replace the scatter of each ring, which with a badly fitting ellipse was the galaxy's own light (17-38 times the noise) and hid real sources.

### Added (layered IFU seg2d core: large objects first on the 24 mag isophote, compact objects on the rest, threshold from noise, 2026-12-27; `seg2d_mode = layered`, default stays `sep`)
- New modules `aps_ifu_layered`, `aps_ifu_size`, `aps_ifu_membership` (velocity relative to the large object, labels only), `aps_ifu_noise` (noise-only images from exposure differences); the APS white maps file gets a 5500-7000 A image (`SIZEBAND`); `doc/aps_ifu_seg2d_layered.md`.
- Noise is judged where the image has the least light, and light above 3 noise units is left out of the noise images: a plain scatter took galaxy and nebula light for noise (thresholds of 8-10 noise units on several tuning fields). Without a usable threshold the blank-field value (4) is taken.

### Changed (IFU LIFU seg2d now runs on the APS white-light image; fixed threshold 2.5 on full-coverage cubes, 2026-12-27; doc/aps_ifu_seg2d_aps.md)
- LIFU configs: `seg2d_white_src = APS`, `seg2d_aps_thresh = 2.5` (new key and `--seg2d_aps_thresh`: a number or `calibrate`). Gappy cubes keep the per-image calibration. Checked on held-out cubes; targets and therefore L2 patches can differ from before.

### Added (IFU seg2d: white-light image built by APS, `seg2d_white_src = APS`, 2026-12-27; new module `aps_ifu_collapse.py`)
- The image comes from the spectra APSOB delivers (sensitivity function, sky subtraction, gap masks), full range of both arms, one weight per wavelength from the field's median variance; `<headname>_white_maps.fits` holds error and coverage maps. The default stays `weave` (CPS COLLAPSE3).
- Templates: PyAPS no longer looks for templates in the personal scratch area of a checkout. An installation that
  keeps them only there sets `PYAPS_TEMPLATES_DIR`.

- Tests: the suite runs to the end again (a skipped test carried an empty expected-failure reason, which crashed the
  summary), and the SLURM golden test no longer reads the DMS config of the pod it runs on. No change to the pipeline.

### Changed (IFU 3D detection searches every arm on its own grid, 2026-12-28)
- **Why:** the high-resolution settings searched 4800-6740 A, so the 3985-4680 A arm was never searched; wider limits put the empty gap into the continuum step, which failed, and the failure was only a warning.
- **Now:** `run_seg3d` loads and searches each arm separately, over the arm's whole range from the file (`seg3d_lmin` / `seg3d_lmax` = `None`, the new default, or a number to clip). Candidates are combined; one line seen by both low-resolution arms is kept once. A failure of seg3d is recorded in the candidate file (`SEG3DERR`) and fails the preparation step after the patch files are written.
- Low-resolution results change too: no joined grid, and the range is 3600-9490 A instead of 3700-9390 A. Tests: `tests/test_ifu_seg3d_arms.py`.

### Added (IFU: the emission line tying is a setting, 2026-12-28)
- `EMI_TIE_MODE` in the ExGal configurations of the LIFU and MIFU (`optimised`, as before, `aggressive` or `legacy`). No change of results with the shipped configurations. Tests: `tests/test_ifu_tie_mode.py`.

### Changed (IFU: Voronoi bins are built on the S/N with shared fibres, 2026-12-28)
- **Why:** the binning counted neighbouring spaxels as independent, so bins reached a much lower real S/N than `TARGET_SNR` says.
- **Now:** the binning divides by the shared-fibre factor and aims at `TARGET_SNR x TARGET_SNR_SCALE` (new setting, 0.375; removed again on 2026-12-31, see above). Bin numbers over ten fields stay close to before; bins are smaller where the signal is high and larger where it is low. Gal binning (`VORONOI_GAL`) likewise.
- **Fixed with it:** when the binning library's regularisation fails, its accretion bins are used instead of halving the target until the field was left unbinned.
- Tests: `tests/test_ifu_binning.py`.

### Added (IFU products say when the patch redshift has a redrock warning, 2026-12-28)
- A patch is analysed at the first of its redrock solutions, also when that solution has `ZWARN` > 0, and nothing in the product said so. New primary header card `APSZWARN` in the IFU ExGal and Gal patch products: the `ZWARN` of the redshift used (0 none, -1 unknown). The pipeline log prints the value for such a patch. A non-zero value is not by itself a doubtful redshift: bits 0-15 are redrock warnings, bits 16-26 record what the APS fallback did, and some of those report agreement (see [doc/aps_rr.md](doc/aps_rr.md)). Which redshift is used does not change; tables and columns are unchanged.

### Fixed (IFU 3D detection loads the measured ivar of each arm, 2026-12-27)
- The `seg3d` cube load still rescaled the two arms' ivar to equal chi-square before joining them. It now keeps the measured ivars, as the Gal and ExGal loads do. Where the arms overlap, the joined flux is weighted by the measured noise.

### Added (IFU: Gaia catalogue module, not yet wired in, 2026-12-27)
- `aps_ifu_catalog`: a saved, repeatable Gaia DR3 catalogue per field (three TAP services, then VizieR; no 50-row cut; works offline once saved), proper motion applied, a star rule with a galaxy veto, mask radius by magnitude and seeing, and a label for line candidates that sit on a star (they stay in the list and are not made into patches). `aps_ifu_prepare` is unchanged for now.
- Tests: `tests/test_ifu_catalog.py`; doc `doc/aps_ifu_catalog.md`.

### Added (IFU: measured noise of collapsed images and cubes, not yet used by the pipeline, 2026-12-27)
- `aps_ifu_noisemodel`: noise against aperture size from the source-free spaxels of a field, for the collapsed image and for narrow slices of the cube, and the true over pipeline noise per wavelength. On blank sky the noise of a collapsed image is many times its error map; see [doc/aps_ifu_noisemodel.md](doc/aps_ifu_noisemodel.md).
- Tests: `tests/test_ifu_noisemodel.py`.

### Fixed (arm joining no longer removes 5800-6800 A because of noise, 2026-12-27)
- **Why:** `APSTARG.join_arms` compared the two arms' median flux in the overlap, over different wavelengths (their gap masks differ) and without any uncertainty, and with a relative difference above 0.2 zeroed the IVAR of 5800-6800 A. In faint spaxels and fibres the medians are noise: in two low-resolution LIFU cubes 97% and 75% of spaxels lost the H-alpha region, and most sky and faint fibres of the MOS files checked were flagged.
- **Now** (`aps_utils.arm_overlap_state`): the arms are compared on common valid pixels and a difference must be significant (`bad_overlap_nsigma` = 8). A significant step above 0.2 drops only the overlap (the arms are not averaged); only above `bad_overlap_fault_epsilon` = 0.5 is 5800-6800 A dropped as well.
- **Effect:** more usable pixels wherever arms are joined (IFU, and MOS ExGal with `join_arms_ExGal`); fits that used such spectra change.
- Tests: `tests/test_arm_overlap.py`.

### Fixed (IFU cubes: flux of summed spaxels, bin errors, position of spaxels, 2026-12-27)
- **Flux scale.** A CPS cube spaxel holds flux per fibre area, so summed spaxels (patches, spatial and Voronoi bins) were too bright by the area ratio, 21.24 for LIFU. `APSOB` now scales IFU cube spaxels to flux per spaxel (`cube_flux_scale=True`, default; `APS_CUBE_FLUX_SCALE=0` switches it off). Single-spaxel spectra, collapsed (mean) spectra and IFU line fluxes change by the same factor; velocities, redshifts, equivalent widths and S/N do not.
- **Voronoi bin errors.** `ExGalPrepare.voronoi_binning` returned sqrt(sum of sigma) for bins of two or more members; errors are now added in quadrature.
- **Shared fibres.** Neighbouring spaxels share fibres, so bin errors formed in quadrature were too small (about 2.3 times for 8 spaxels, 4 times for 200). `ESPEC` and `SNRBIN` of the Gal and ExGal routes are multiplied by a factor computed per bin from the fibre positions of the single exposures, with a table by bin size as fallback (`APS_BIN_COVARIANCE=0` switches it off). The bins themselves are unchanged: the Voronoi target still refers to the quadrature-sum noise.
- **Arm weights.** The Gal and ExGal binning loads no longer apply the equal-chi2 rescaling of the arm ivars (`normalize_ivar=False`); it changed the errors written to L2.
- **Position.** CPS places the light about +0.87, +0.71 pixel from the position of its own WCS (LIFU). APS moves the WCS on reading; L1 files are not changed (`APS_CUBE_WCS_FIX=0` switches it off). The white-light image, the patch table, the 3D detection and the spaxel selection use the same grid; cubes written by `aps_make_joint_cube` are marked and not corrected a second time.
- New header cards in IFU products: `APSFSCAL` (flux factor), `APSWCSDX`, `APSWCSDY` (pixels added to CRPIX), `APSBERR` (`geometry`, `table` or `off`), `APSBETA` (median factor on the bin errors). L2 table and patch formats are unchanged.
- CPS versions (`CASUVERS`) that already carry a fix are listed in `aps_cube_corrections.CPS_FIXED_VERSIONS`, empty today.
- Binning uses the measured ivars now, so the number of bins of a patch can change.
- **IFU line-strength errors.** `IFUExGalLS` took the square root of `ESPEC`, which is already a standard deviation, so the errors of the indices depended on the flux unit and were wrong. The MOS route (`MOSExGalLS`, on `ERROR_EMI`) had the same step and is corrected too: MOS line-strength errors change.
- **MOS ExGal S/N.** The noise of a target was the mean square root of its error spectrum, so the `SNR` column of the MOS table depended on the flux unit. It is the rms of the errors now, as in the IFU route; no threshold reads that column.
- **Monte-Carlo errors repeat.** pPXF, emission-line, line-strength and population Monte-Carlo runs are seeded from the spectrum (`aps_seed`), so two runs on the same data give the same errors (they differed by 10-40%). MOS and IFU.
- Tests: `tests/test_cube_corrections.py`.

### Changed (`FLAG_FR` is a quality bitmask, 0 = no remark; opfmerge never chooses a failed grid; `*_ERR_CAL` NaN for bad FERRE errors, 2026-12-22; APS_FR_V 2.3)
- **Why:** the old `FLAG_FR` (1 when CHISQ_TOT < 1 and SNR_FR > 5) mostly selected S/N 5-10, because the reduced chi2 grows with S/N, and it flagged none of the real problems. In 63 HR stacks (6196 rows, production line mask): a star with no valid pixel got FERRE's start point as its result (Teff 4750, logg 2.5, [M/H] -2, CHISQ_TOT 0); 32 rows had error -1000 (FERRE could not compute it); 139 had SNR_FR <= 0; about 1000 had a parameter at a limit of the grid that was chosen.
- **`FLAG_FR` (FR_TABLE and, through `aps_L2merge`, the L2 STAR_TABLE; still 64-bit integer, 0 = no remark):** 1 fit failed: every grid failed or no pixel fitted (TEFF, LOGG, MH, ALPHA, MICRO, their `_ERR`, COVAR and CHISQ_TOT are NaN); 2 SNR_FR <= 0; 4 an error of a fitted parameter is not finite, <= 0 or larger than its range in the chosen grid (the `_ERR` value is kept); 8 / 16 / 32 / 64 / 128 TEFF / LOGG / MH / ALPHA / MICRO within 0.5 % of the chosen grid's range of one of its limits (FESWI v2's edge rule). The bit meanings are written as COMMENT cards to FR_TABLE. **The meaning is inverted compared with before (old 1 = good):** code that selects `FLAG_FR == 1` must change to `FLAG_FR == 0` (or a mask of the bits it cares about), and products with APS_FR_V < 2.3 keep the old meaning.
- **`opfmerge` (MOS and IFU):** a grid whose fit failed (log10 chi2 = -Infinity when no pixel is valid, or FERRE's -999.999) is never chosen; before, -Infinity always won the chi2 minimum, because only exactly -1000 was excluded. New argument `keep_failed` (default False): an object whose grids all failed is skipped as before (IFU: that bin has no FERRE result); `aps_ferre` (MOS) passes True, so the star keeps its row with FLAG_FR bit 1. The chosen grid per object is returned (`chosen_grid`) and written to `<pixel>.grd` in the FR work directory.
- **Calibrated errors:** `<P>_ERR_CAL` is NaN where the FERRE error of that parameter is bad (bit 4 rule); before, -1000 was calibrated into a large positive error. `aps_stellar_err_cal.apply/calibrate` get an optional `bad_err` argument; without it a not-finite or <= 0 FERRE error gives NaN. RVS unchanged.
- Tests: `tests/test_ferre_flag_fr.py` (every bit and tolerance, grid limits from the headers, opfmerge with and without `keep_failed`, IFU bin with all grids failed, ferre_outdict and ferre_write_fits end to end, ERR_CAL rules). Docs: `doc/aps_ferre.md` (FLAG_FR bitmask replaces the FERRE_WARN table, which no code wrote; opfmerge), `doc/weave_datamodel_v8.md`.

### Added (`aps_feswi.py --feswi_fr_err {raw,cal}`: FESWI v2 can propagate the calibrated FR errors, 2026-12-22; config key `FESWI_fr_err`)
- **What:** FESWI fixes the stellar parameters at the FR values and, with propagation on, adds their uncertainty (FR_TABLE `COVAR`) to each abundance error. FESWI v2 (github.com/thastro/feswi_2.0, commit `70c8c5d`) has a new option `fr_err`: `raw` = FERRE's `COVAR` as before; `cal` = `COVAR` rescaled to the calibrated errors `<P>_ERR_CAL` of FR_TABLE (D COVAR D, D = diag(ERR_CAL / ERR), so FERRE's correlations are kept). Stars without the calibrated errors (S/N_FR <= 5) keep the raw `COVAR`, without a flag. FESWI v2 writes the header card `FRERR` (and with `cal` copies `ECALMFR` / `ECALVFR` from FR_TABLE).
- **PyAPS:** `aps_feswi.py` gets `--feswi_fr_err {raw,cal}` (default `raw`) and passes it to `feswi_v2.feswi(fr_err=...)`; the value is logged with the window and zero-point line. FESWI v1 ignores it. `aps_runner.py` adds `--feswi_fr_err` from the **optional** config key `FESWI_fr_err` (missing = `raw`), so existing configs and results are unchanged. `configs/script_params.yaml.example`: `FESWI_fr_err: 'raw'`.
- **Needs:** `cal` needs FR products of aps_ferre >= 2.2 (APS_FR_V 2.2, FR_TABLE with `*_ERR_CAL`) and a FESWI v2 checkout at `70c8c5d` or later; otherwise FESWI v2 stops and the CS_FESWI job fails. With `--err_cal_method_fr none` the columns exist but are NaN, so every star falls back to `raw` (header `ECALMFR = none` shows it).
- Tests: `tests/test_feswi_fr_err.py` (option default and choices, pass-through to `feswi_v2.feswi`, non-HR stacks, runner command with the `raw` default, example config); `tests/test_aps_common_args.py` (flag set of aps_feswi.py).

### Added (calibrated FERRE and RVSpecFit errors: `*_ERR_CAL` columns in FR_TABLE / RVS_TABLE and the L2 STAR_TABLE, 2026-11-30; new module `aps_stellar_err_cal.py`, `configs/err_cal/`)
- **Why:** the pipeline errors of FERRE and RVSpecFit underestimate the real scatter of a star between OBs. The errors were calibrated (Thomas Hajnik) on stacked spectra of the same stars observed in two or more different OBs, per setup (HR BLUE1+RED, HR BLUE2+RED, LR) and parameter, with three error models (e = pipeline error, S = SNR_FR or SNR_RVS): constant f + floor `sqrt((f e)^2 + s^2)`, f(S/N) + floor `sqrt((f_inf S/sqrt(S^2+S0^2) e)^2 + s^2)` (default) and S/N-minimum `max(a e + b, c1 exp(-c2 S) + c3)`.
- **New columns** (the existing ones are unchanged): FR_TABLE `TEFF_ERR_CAL`, `LOGG_ERR_CAL`, `MH_ERR_CAL`, `ALPHA_ERR_CAL`, `MICRO_ERR_CAL`, `ERR_CAL_FLAG_FR`; RVS_TABLE `VRAD_ERR_CAL`, `TEFF_ERR_CAL_RVS`, `LOGG_ERR_CAL_RVS`, `FEH_ERR_CAL_RVS`, `ALPHA_ERR_CAL_RVS`, `ERR_CAL_FLAG_RVS`; through `aps_L2merge` (no change there) all twelve in the L2 STAR_TABLE. Units and dtype as the `*_ERR` column. FR_SPEC, RVS_SPEC and COVAR are not touched.
- **Which rows get a value:** single-OB stacks with S/N > 5; for FERRE only 5-D fits (finite ALPHA_ERR and MICRO_ERR). NaN without a flag: single exposures, S/N <= 5, non-5-D FERRE rows. Flag bits (int16): 1 = S/N > 100 (value given), 2 = setup without coefficients, e.g. single-arm OBs (NaN), 4 = super product (NaN), 8 = RVS only: `RVS_WARN != 0`, value given but outside the calibrated sample (such errors were found to be about 2-5x too small).
- **Header cards** (FR_TABLE / RVS_TABLE): `ECALMFR` / `ECALMRV` method, `ECALFFR` / `ECALFRV` calibration JSON file name, `ECALVFR` / `ECALVRV` its `label` (the calibration version); `none` when switched off.
- **Choice of method:** `configs/err_cal/err_cal.yaml` (the calibration JSON, default method `fsnr_floor` for both), or per run `--err_cal_method_fr` / `--err_cal_method_rvs` (`constant_f_floor`, `fsnr_floor`, `snr_minimum`, `none`). The options are optional, so existing runner and SLURM scripts work unchanged. The config is read at the start of the run, so a bad config stops it before any fit. The library functions (`proc_ferre`, `ferre_write_fits`, `proc_rvs`, `rvs_write_fits`) add the columns only when given an `err_cal` object (FESWI's own FERRE run is unchanged).
- **Coefficients:** read from one JSON in the format written by the standalone error calibration (`coefficients.<product>.<setup>.<column>.methods.<method>.coef`, with bootstrap errors and fit details), kept as `configs/err_cal/fr_rvs_err_cal_v<NNN>.json`; a new calibration is used by copying its JSON into `configs/err_cal/` as the next version and naming it in `err_cal.yaml`. A setup in the JSON without some column leaves only that column NaN (warning at the start). Shipped: `fr_rvs_err_cal_v001.json` (label `v001`; standalone-tool run label `frlm001-2026-12-01`), the standalone error calibration of 2026-12-01: HR FERRE fits with the production line mask `fr_lm_v001`, LR FERRE and RVSpecFit stacks as in the calibrations of 2026-11-13 / 2026-11-23, all L1-selected stars of the 63 calibration stacks. Coefficients are valid for products made with the same settings as the calibration (SNR_FR over the fitted pixels, aps_ferre >= 4.3; line mask `fr_lm_v001` for HR, none for LR; input-error weighting).
- Versions: `APS_FR_V` 2.2, `APS_RV_V` 2.1; DATAMVER unchanged (the official L2 data model needs the new columns added separately).
- Tests: `tests/test_stellar_err_cal.py` (formulas, config and JSON reading incl. errors and a missing entry, setup keys, row and flag rules, `none`, writers: new columns in FR_TABLE/RVS_TABLE only and existing columns and cards unchanged); `tests/test_aps_common_args.py` (the two new flags, and the missing `--wd_nomask` of aps_ferre); `tests/test_ferre_mh_columns.py` (version check `>= 2.1`).

### Added (`BIAS_PPXF`: the penalisation of the stellar-kinematics pPXF fit can be chosen in the config files, IFU and MOS ExGal, 2026-11-25; doc/aps_ifu_prepare.md "pPXF penalisation of the stellar kinematics")
- **Request (J. Falcon, who calibrated it on WEAVE data):** with pPXF's default `bias` the h3 and h4 maps are extremely flat (zero); a bias of about 0.2 - 0.3 works better, and it should be selectable in the config files.
- **New optional config key `BIAS_PPXF`** (float >= 0, or absent / `null` / `"None"` = pPXF's own default). `ExGalutil.ppxf_bias(configs)` reads and checks it (a bad value stops the run at the start); `IFUExGalPPXF.run_ppxf` and `MOSExGalPPXF.run_ppxf` get a `bias=None` argument for the main fit (the IFU pool worker tuple carries it as its last element). **Nothing changes for existing configs**: no key = the same pPXF call as before, byte-identical outputs. When set, the run prints it and `<head>_ppxf.fits` gets the header card `PPXF_BIA`. The Monte-Carlo error simulations keep `bias=0` as before; the EMIPPXF regularisation is separate and untouched.
- **The default was NOT changed**: 0.2 - 0.3 is one user's calibration, not yet checked on a set of OBs; changing the default would change every result. To use it today: `"BIAS_PPXF": 0.25` in the config JSON. Whether to ship a new default is a science decision for the WEAVE team.
- Tests: `tests/test_ppxf_bias.py` (21: parsing and errors, the bias reaches the main fit and not the Monte-Carlo fits in both modules, the default call is unchanged). Checked with the real pPXF on a synthetic spectrum (bias 0 / 0.3 / 2 give clearly different h3/h4).

### Added (aps_explorer on a JupyterHub server: reachable from the user's own browser, 2026-11-25; doc/aps_explorer.md "Running on a JupyterHub server")
- **The problem (reported by a user running PyAPS in his JupyterHub pod):** the explorer printed `Dash is running on http://:::8080/` and listened on port 8080 inside the pod, which nothing outside the pod can reach, so no browser could open it.
- **Fix:** where `JUPYTERHUB_SERVICE_PREFIX` is set (every JupyterHub server) and no `PYAPS_EXPLORER_URL_PREFIX` is given, the app is mounted at `<prefix>proxy/absolute/<port>/`, the path the server's own `jupyter-server-proxy` publishes behind the user's JupyterHub login, and it listens on `127.0.0.1` only. The start prints the address to open. New variables `PYAPS_EXPLORER_PUBLIC_URL`, `PYAPS_EXPLORER_NO_JUPYTER_PROXY`, `PYAPS_EXPLORER_HOST`. Outside a JupyterHub server nothing changes except that the start now also prints `http://localhost:<port>/` (Dash's own line shows the listening address `:::8080`, which is not an address to type).
- Checked end to end with a real `jupyter-server` + `jupyter-server-proxy` (page, `_dash-layout`, callbacks through `/user/<name>/proxy/absolute/<port>/`, no console errors). Tests: `tests/test_aps_explorer_session.py` (5 new).

### Changed (IFU Galactic mode: the FERRE metallicity columns `FEH_FERRE` / `FEH_ERR_FERRE` renamed `MH_FERRE` / `MH_ERR_FERRE`, 2026-11-16; doc/aps_ferre.md section 12)
- **Same reason and rule as the MOS rename of 2026-11-12 (Thomas Hajnik, aps_ferre 2.1):** the FERRE grid dimension METALS is the overall metallicity [M/H], not [Fe/H]. `aps_ifu_ferre` (1.2) writes `MH_FERRE` / `MH_ERR_FERRE` in `FERRE_IFU_TABLE` of `<head>_P####_FERRE.fits` and, through `aps_L2merge.ifuGalL2merge` (generic, by column name), in the IFU Gal L2 `STAR_TABLE`. Values, units (`dex`), the white-dwarf marker (-10) and the column position are unchanged; the header card `APS_FR_V` (= `__aps_ferre_version__`, 2.1) is now also written to the IFU FERRE table, a file without it has the old names. `FEH_RVS` / `FEH_ERR_RVS` (RVSPECFIT, really [Fe/H]) keep their names.
- **Readers accept both names, so old IFU L2 files keep working:** `aps_IFUviewer` (`_ferre_mh_col`: map option `FERRE_MH`, a saved `FERRE_FEH` map type is the same column, FERRE fit panel title `[M/H]`), `apsPlot.spaxel_map` colour rule.
- **Not affected (checked):** the IFU L2 templates in `doc/L2_templates` have no FERRE columns (IFU_ExGal templates; the Galactic-mode STAR_TABLE has no template); FESWI reads only the MOS `ferre_<head>.fits`; `aps_L2merge` joins by `BIN_ID` and copies whatever columns exist. WEAVE-ICD-027 v8.00 still lists `FEH`.
- Test: `tests/test_ifu_ferre_mh_columns.py`.

### Added (IFU_PR `seg2d_deblend_mode`: blends of stars in a crowded field are split, nothing else changes; OB 14699 of night 20260315, 2026-11-13; doc/aps_ifu_seg2d_robust.md section 7)
- **The problem.** In OB 14699 (globular cluster M3) the coarse deblending (`seg2d_deblend_nthresh` 4) left 15 of 44 detections as blends of 2 to 13 stars (the largest a chain of 8 stars, a = 12 arcsec); each blend is one IFU patch and the Galactic stage bins it and runs FERRE on every bin.
- **New parameter `seg2d_deblend_mode`**: `fixed` = exactly the previous behaviour; `auto` (default) = the same extraction, then, only in a crowded field (>= 10 compact point-like detections), a parent is replaced by its children when two or more of them are real sources (>= 7 % of the flux, prominence >= 10 % of their peak and >= 6 sigma, peaks >= 1.5 x PSF apart), the parent is not extended (a galaxy breaks into dozens of fragments and keeps whatever touches it whole), every child is point-like, none holds more than 70 % of the flux, and the split saves at least 10 Galactic-stage bins and 15 %. A detection that fails any rule is kept exactly as sep returned it, and when nothing is split the arrays are returned untouched (bit for bit the `fixed` result). Children get their own `a`, `b`, `theta`, `x`, `y`, `flux`, `npix`, ... (sep's formulas) and their own `A_world` / `B_world`; the segmentation map is relabelled consistently. `seg2d_max_targets` is applied after the split and a split never goes over it.
- **Plumbing**: `--seg2d_deblend_mode` (`aps_ifu_prepare.py`, `ifu_worker_prepare`, `ifu_seg2d`), `aps_runner.py` (JSON > YAML > `auto`), the shipped LIFU / MIFU `IFU_params` JSON, `script_params.yaml.example`, `doc/aps_ifu_prepare.md`. **To turn it off: `"seg2d_deblend_mode": "fixed"`.** `<head>_seg2d_summary.json` and the `SEG2D_SUMMARY` line say the mode, `n_parents`, `n_parents_split`, `n_children` and (auto) the gate, PSF size, reasons parents were kept whole and the list of splits. Any exception in the step is caught: the normal extraction is used and a WARNING is printed. New module `py/PyAPS/aps_ifu_deblend.py`.
- **Real data** (Imperial pod, read-only, thresholds of each OB): OB 14699 44 -> 49 detections, largest a 12.0 -> 5.0 arcsec, estimated Galactic-stage bins 494 -> 412. Of all 108 different finished white-light images, 107 give exactly the same detections and segmentation map in both modes (44 pass the gate, among them the fields with the largest galaxies); OB 14699 is the only one that changes. Not decidable from the collapsed image (fibres of 2.6 arcsec): a compact galaxy with two knots looks like two stars; the rules are deliberately strict, and a galaxy-only survey can set `fixed`.
- Tests: `tests/test_seg2d_deblend.py` (24: chain split into the stars with the right positions; sparse field, isolated galaxy with knots, galaxy with knots in a crowded field untouched; crowded field with a galaxy; cap; `fixed` pinned against the old code path; sep's columns; summary; wiring; OB 14699 where `PYAPS_TEST_DATA` has it); `tests/test_aps_common_args.py` (the new flag).

### Investigated (FESWI on a real OB: the renamed metallicity column and pandas 3, 2026-11-15; no code change)
- **A/B on real data.** OB 26140 of night 20261106, head `single_3155960__single_3155959` (MOS, 235 FERRE rows), real inputs (L1, `zbest`, `rvs`, `ferre_` and `ferre_spec_` files), the production command line of `CS_FESWI`, FESWI 2d86c5e, scratch folders only. Run A: the file as written today (`FEH` / `FEH_ERR`) with the code of the pod. Run B: the same file with the two columns renamed `MH` / `MH_ERR` (what `aps_ferre` 2.1 writes) with `aps_feswi.py` of dev. The `*-feswi.fits` products are identical in all four HDUs (PRIMARY, INPUT, ELEMS, SPEC): every column of every table equal, only `DATETIME` and the `CHECKSUM` cards that follow from it differ. Without `feswi_param_file` run B stops at FESWI's `param_table['FEH']` with a KeyError, as expected.
- **FESWI does not finish on the pod venv at all (pandas 3.0.6).** FESWI reads its FERRE outputs with `pd.read_table(..., delim_whitespace=True)` (feswi.py lines 1713 and 1960); pandas 3 removed that argument and run A (the unchanged old code and data) ends with `TypeError: read_table() got an unexpected keyword argument 'delim_whitespace'` after FERRE has run. The runs above used a scratch copy of FESWI with `sep=r"\s+"` (the same parsing); the pod's FESWI was not changed. Patch for FESWI's maintainers: `doc/feswi_pandas3.patch`. No SLURM job named FESWI exists since 2026-10-25 on either pod, so production does not hit this today; it will the first time the stage is switched on.
- Not the rename and not new: the old code fails the same way on the same data.

### Fixed (IFU_ExGal: the serial path `--mp_ExGal 1` and the pool gave different emission lines, because FITS arrays are big-endian and a pickle makes them native; `aps_native.py`, doc/fits_byte_order.md, 2026-11-15)
- **Symptom** (from the investigation of 2026-11-14): OB 26140 patch 3 (LR, 21 bins) run with 1 and with 2 workers differed in one bin only, the last: its emission-line FLUX / AMPL / AON / V / SIGMA / FORM_ERR in `emippxf.fits`, `emippxf_BIN`, `emippxf_lines_BIN`, `emippxf_spec_BIN`, the cleaned spectrum and the line strengths derived from it (the strongest lines by 1e-6 to 1e-4, weak lines of that bin by tens of per cent: `[FeVII]` 5720 amplitude 45 %, the formal velocity error of the Balmer lines a factor 3). Each path was exactly repeatable, so it was not the Monte-Carlo noise.
- **Cause.** FITS tables are big-endian and astropy returns them that way (`>f8`). `np.array(hdu[1].data.SPEC.T)` keeps the byte order, so the serial loop handed `bin_data[:, i]` and `noise[:, i]` to the fits as big-endian strided views. A `multiprocessing` queue pickles every job and a pickled non-contiguous slice comes out native, so a pool worker fitted native `float64`. The two byte orders of the same numbers are not computed the same way: numpy reduces byte-swapped data through its buffered cast in chunks of 8192 values and native contiguous data in one pairwise pass, so a sum of 8000 to 10000 pixels differs in the last digit (8 of the 21 bins: `np.sum` of the good pixels; `np.std`, which sets the regularisation `bias` of the stellar re-fit, in exactly one: bin 20, 5.7e-14). The stellar re-fit of bin 20 then moved by 1e-10 (the ill-conditioned fit amplifies it; bins 0 to 19 are bit for bit the same either way) and the emission fit that subtracts that stellar model by up to the sizes above. Shown in one process by fitting the same bin with `>f8` and with native copies (only bin 20 differs), and by logging the arguments of `run_ppxf_emi` in both modes: they differ in dtype (`>f8` against `float64`) and, for bin 20 only, in `stellar_bestfit`. Not BLAS threads (excluded 2026-11-15), not the shared inputs, not the seed.
- **Fix.** `py/PyAPS/aps_native.py` (`native_array`, `is_native`): the spectra, errors and stellar model that IFU_ExGal fits are made native where they are read (`IFUExGalPPXF` SPEC / ESPEC, `IFUExGalEMIPPXF` SPEC / ESPEC / MODEL_PPXF), same values, same memory order, still a copy. A serial loop, a pool worker and a lane now fit the same bytes.
- **Checked on real data** (OB 26140 patch 3, dev pod, scratch, `PYAPS_PATCH_SEED=7`, all 17 products compared column by column without the random `ERR_*` columns): after the change serial = 2 workers = 3 workers (0 differing columns in 17 files); 2 and 3 workers before against after: 0 differing columns, so **the production (pool) path is unchanged to the bit**; only the serial path changed, to the pool result. This settles the "within 7.5e-4 relative for another patch" remark of the serial-path entry of 2026-11-13.
- Tests: `tests/test_native_byte_order.py` (7: value-for-value conversion, native input stays a copy, memory order kept, what a worker receives equals what the serial loop sees, reductions agree, the two stages read through the helper).
- **Not changed, same pattern** (listed in doc/fits_byte_order.md): the MOS stages read their spectra the same way (`MOSExGalPPXF`, `MOSExGalPrepare`, `MOSExGalEMIPPXF`, `MOSExGalLS`) and have a serial branch; the parent-only reader `IFUExGalPrepare.loadAllSpectra` (Voronoi binning) was left because a change there could move a bin edge. Neither was run end to end here; take the same step with an A/B like the one above.

### Changed (IFU_ExGal: the width of each patch is set when its bins are known, 2026-11-14; aps_ifu_patch_pool.py `WidthBroker`)
- **Why**: the lane plan from the area of the apertures cannot work for ExGal. Voronoi bins follow the S/N, not the area (384 patches of 29 OBs on Imperial: area 3974 arcsec^2 -> 2 bins, 4035 -> 505, 6908 -> 606, 12154 -> 3326). OB 26037 (one patch of 606 bins, ten of 2) therefore ran one patch after the other, 53 min on 24 CPUs; the uneven lanes of the entry below only help when the estimate is right (they stay for IFU_Gal, where bins do follow the area: 420 predicted, 495 measured).
- **What**: `plan_workers(..., dynamic=True)` (IFU_ExGal, default; `PYAPS_PATCH_WIDTH=static` returns to the lanes planned from the area; `--patch_workers 1` is still the serial code) makes as many lanes as memory and budget allow (7 at 96 GB). After its binning (`ifu_ExGal_prepare` now returns `n_bins`) a patch asks the `WidthBroker` for inner workers: the first patch of every lane wait for each other and share the budget with `fill_widths` (everyone gets 2, then one worker at a time to the patch that would finish last: OB 26037 on 40 CPUs: 606 bins -> 28 workers, ten small patches 2 each; equal patches get equal widths); a patch that starts later takes `min(bins, free workers / lanes without workers)`, at least 2, and waits while fewer than 2 are free. The sum of the widths never exceeds `mp`. A skipped or failed patch tells the barrier it has no work; a lane that dies gives its workers back (run_patches). `run_patches` hands the first patches to the lanes by width so the largest does not land in a narrow lane.
- Tests: `tests/test_ifu_patch_pool.py` +7 (fill_widths, dynamic plan, giant gets the budget and the total never exceeds it, a skipped patch does not block the barrier, a lane that dies gives its workers back).

### Changed (IFU_Gal / IFU_ExGal lane plan: a wide lane for one giant patch, 2026-11-14; aps_ifu_patch_pool.py)
- **Why**: OB 26037 (night 20261112, Imperial): IFU_ExGal had ONE patch of 606 Voronoi bins (1941 s on 24 workers) and ten single stars (84-153 s each, mostly the fixed work of reading and binning the aperture). `plan_workers` only tried lanes of EQUAL width, which slow the giant patch by the same factor as they are narrower, so it chose one lane ("one lane is as fast") and the job took 53 min (3194 s). Estimated wall time of the new plan on the same costs: 24 CPUs `[22, 2]` -20 %, 40 CPUs `[36, 2, 2]` -33 % (the estimate comes from the logged patch times, to be confirmed by a re-run).
- **What**: after the equal-width plans `plan_workers` also tries uneven lane sets (`_best_skewed`: the first lane as wide as pays, the rest even, then single workers moved between lanes while the estimate falls) and takes one only when it is more than `AUTO_TOLERANCE` (5 %) shorter than the best equal plan, so fields of similar patches (OB 16940: 41 patches, 6 lanes of 4) keep their plan. `min_inner` and the memory lane cap still hold. Reason shows as "auto, wide lane for the big patches".
- **Dispatch**: with lanes of different width the shared queue could hand the giant patch to the narrow lane (a race). `run_patches` now gives the first patches, largest first, to the lanes by width (widest lane gets the largest); the rest goes through the queue as before.
- Tests: `tests/test_ifu_patch_pool.py` +4 (giant patch gets a wide lane at 24 and 40 workers, similar patches keep equal lanes, `min_inner` and the cap hold, the widest lane runs the largest patch in 5 runs); the ordering test no longer assumes that all lanes fork at the same instant. Also fixed the stale `--mp_ExGal 24` expectation of the runner test (resources are 40 again). 363 pool tests pass on the Imperial pod environment; the whole suite shows the same 78 golden failures as before this change and no other.

### Added (IFU_PR: the thresholds of `seg2d_deblend_mode: auto` can be set from the configuration, 2026-11-13; doc/aps_ifu_seg2d_robust.md section 7.3a)
- `seg2d_deblend_params` (`IFU_params` JSON > `script_params.yaml` > `none`; `--seg2d_deblend_params` of `aps_ifu_prepare.py`): `name=value,name=value` over the keys of `aps_ifu_deblend.AUTO_PARAMS` (crowding gate, child rules, PSF size, saving). An unknown name or a non-number stops the stage with the list of valid names; the overrides are recorded in the segmentation summary (`deblend_auto.params_overridden`). The defaults are unchanged.

### Fixed (IFU_Gal: a FERRE run that wrote its output was logged as failed)
- `aps_ferre.ferre_exe_worker` did not recognise the per-bin control file name `<pixel>.nml<grid>` (it looked for `.nml_`), so a run that ended with exit code 1 and the IEEE underflow note, but had written `<pixel>.opf<grid>`, was printed as "FERRE failed" and left a `.error` file (5175 of each on OB 14699). The results were never affected (the caller checks the output file); the worker now looks for exactly that file.

### Changed (IFU_Gal and IFU_ExGal process PATCHES side by side inside the CPUs of the job; resources follow, 2026-11-13; doc/SLURM_RESOURCES.md section 13)
- **One driver for both stages**: `py/PyAPS/aps_ifu_patch_pool.py`. The CPU budget `mp` (`--mp_Gal` / `--mp_ExGal`) is split into lanes (a lane = one process that takes patches from a queue and gives each `capacity` inner workers: RVS pool and FERRE bins for IFU_Gal, the PPXF / EMIPPXF / LS pool for IFU_ExGal); the capacities add up to at most `mp`, so there are never more worker processes than CPUs and the pool of a patch is not counted twice. New option `--patch_workers` (script_params `IFU_patch_workers`): `0` / unset = automatic from the patch sizes, `1` = one patch after the other in table order with `mp` workers inside (the old behaviour), `N` = N lanes. With `mp` 1 every setting is the old serial loop, in the same process. Patches start largest first (LPT); the number of lanes is capped by the memory of the job (`SLURM_MEM_PER_NODE` / cgroup / free RAM; 2.5 GB per IFU_Gal lane, 12 GB per IFU_ExGal lane); lines of a patch in a lane start with `[PNNNN] `; the plan is printed.
- **The loop body is a function** (`_run_gal_patch`, `_run_exgal_patch`) that returns `{outcome, fault, proper_drop, ...}`; the parent adds the answers up in table order, so `<head>_<stage>_patches.json`, `IFU_PATCH_SUMMARY` and the exit rules are as before and do not depend on completion order. A failing patch (exception, `sys.exit`, killed worker) does not stop the others.
- **Same results.** IFU_Gal on OB 14699: every column of every product table (`ferre_`, `ferre_spec_`, `rvs_`, `rvsspec_`, `BINSpectra_linear`, `_table`, `_APS`) is identical (difference 0) between the old serial run (-O0 `ferre.x`), the new serial path and the new lanes (mp 8 and mp 10). IFU_ExGal on OB 26140: all columns identical to the production run and to the old code except the `ERR_*` columns of the Monte-Carlo fits (random, as between two runs of the old code). `PYAPS_PATCH_SEED=<n>` seeds numpy with n + patch id per IFU_ExGal patch for comparing runs; lanes start from a fresh random state.
- **Three latent faults of the serial path (`mp_ExGal` 1) of IFU_ExGal**, never taken in production where the pool is always > 1: `IFUExGalPPXF` handed the good pixels returned for one bin to the next bin as its input (every bin started from the pixels the previous one had kept: other results than the pool path, e.g. H3, GOODPIX_PPXF, optimal template of OB 26140 patch 3); `ExGalutil.prettyOutput_Error` did not exist (the EMIPPXF stellar re-fit error handler raised `AttributeError` and failed the patch); and its pPXF bounds were not validated as in the pool path (a start sigma below 25 km/s refused the bin). IFU_ExGal lanes always get at least 2 workers so the pool path is the one that runs; only a stage run with `--mp_ExGal 1` takes the serial path, after the fixes it agrees with the pool path (OB 26140: PPXF identical, EMIPPXF / LS identical for one patch and within 7.5e-4 relative for another; narrowed on 2026-11-14 and settled on 2026-11-15: identical to the pool once the arrays are native, see the entry on byte order below); its EMIPPXF main loop and line-strength branches were not otherwise compared.
- **Resources (`v2`)**: IFU_Gal **10 CPUs** (one ferre.x per grid: 9 grids + 1, as MOS FR asks 9), memory 48 GB (HR the same, was 96), time unchanged; `v2_openmp` IFU_Gal now equals `v2` (OpenMP threads do not help single-object bins); `laptop` IFU_Gal 4 CPUs; IFU_ExGal **40 CPUs / 96 GB (HR 160)** (24 CPUs on 2026-11-13, back to 40 on 2026-11-14: OB 26037, one giant patch, ran 53 min on 24 against 42 on 40; OB 16940, 41 patches, 19 min on 24 against 93 on 40 with the old code) instead of 48 (80) GB; lanes of 12-13 GB share the CPUs the pool of one patch had; `footprint` IFU_Gal 4 + 2 GB per worker (was 8), IFU_ExGal 14 + 0.4 GB. The 2026-11-06 cut to 2 CPUs read the busy cores of the serial code as the size of the job. Measured on the Imperial pod: 62-65 s per bin and worker (-O2 `ferre.x`), PSS 13 GB with 4 lanes and 20 GB with 10 for IFU_Gal, 48.8-51.5 GB for 4 IFU_ExGal lanes.
- **Standalone**: README ("IFU stages on a workstation"), `doc/aps_ifu_Gal.md` 7.7, `tools/check_env.py` warns when `ferre.x` does not link libgomp (the signature of the slow -O0 build).
- Tests: `tests/test_ifu_patch_pool.py` (order, budget arithmetic, memory cap, isolation, aggregation, serial equivalence of both stage functions with fakes), `tests/test_slurm_resources.py`, `tests/test_slurm_machine_checks.py`, `tests/test_check_env.py`.

### Fixed (IFU_Gal ran its FERRE jobs one after the other: OB 14699 of night 20260315 timed out after 24 h with 15 of 44 patches; ferre.x was built without optimisation, 2026-11-13; doc/SLURM_RESOURCES.md)
- **Bins run side by side.** `aps_ifu_ferre.proc_ferre_ifu` handled the spatial bins of a patch one by one and `run_ferre_on_bin` ran the 9 grids of a bin one by one (each a single-thread `ferre.x` of 3-30 s), so the stage used one core of the CPUs it asked for (SLURM's sampled accounting even showed 8-20 %, because processes of 10-30 s fall between its 30 s samples). The work of one bin is now a function (`_one_bin`) and `run_bins` runs `nthreads` (= `--mp_Gal`) of them at the same time, results in the order of the bins; `nthreads` 1 is the old serial loop. A failed bin still only drops that bin.
- **One control file per bin and grid.** `input.nml_<grid>` in the shared work directory is now `<pixel>.nml<grid>` (e.g. `bin0004.nml3`): with bins side by side the old name would have been overwritten while `ferre.x` read it. (The MOS path, `aps_ferre.py`, is unchanged.)
- **Resources.** `v2` asks 4 CPUs / 48 GB (HR 96 GB) for IFU_Gal again (2 / 32 / 64 since 2026-11-06, when the code was serial); `v2_openmp` memory 32 -> 48 GB (HR 96). Re-measure after the first nights.
- **FERRE build.** Upstream commit 60be172 (2026-07-25) changed the makefile to `OPT = -O0` by accident (no optimisation, no OpenMP: `NTHREADS` has no effect); upstream reverted it in be05232 (2026-10-16, reported by Thomas Hajnik). The production pod ran a build of 0e05a6a. `externals/README.md` now says to build upstream f50a006 or later and how to check (`ldd ferre.x | grep gomp`). Measured on one IFU bin (OB 14699, grids 1, 2, 6): output files identical, 18.3 -> 6.5 s, 30.8 -> 10.9 s, 9.4 -> 3.4 s per run (-O2 build, 2.9 times faster).
- Tests: `tests/test_ifu_ferre_parallel_bins.py` (order, overlap, edge cases, unique control files); `tests/test_slurm_resources.py` follows the new request.

### Added (FERRE: white dwarfs without Balmer mask and linemask, 2026-11-12; doc/aps_ferre.md section 13)
- **`aps_ferre --wd_nomask`** (config key `wd_nomask_FR`, default `False`; `aps_runner` passes it to the MOS FR job, older YAMLs without the key keep `False`): white dwarfs are fitted without the Balmer mask (`--maskbalmer`) and the linemask (`--uselinemasks`). A target is a white dwarf if `TARGSRVY` contains the survey code `WD` or `TARGCLASS` is `STAR_WD`; the Redrock classification (rank 0, `CLASS` STAR with a white dwarf `SUBCLASS`) is used only for targets with `TARGCLASS` empty or `UNKNOWN`. All other targets are processed exactly as before.
- With the option on: `<headname>_wd_nomask.csv` in the FERRE working directory (decision per target) and the header cards `WDNOMASK`, `NWDCAT`, `NWDRR` in `FR_TABLE` / `FR_SPEC`. No new columns; with the option off the output is unchanged.
- Test: `tests/test_ferre_wd_nomask.py`.

### Changed (FERRE: metallicity columns `FEH` / `FEH_ERR` renamed `MH` / `MH_ERR`, 2026-11-12; doc/aps_ferre.md section 12, doc/weave_datamodel_v8.md STAR_TABLE)
- **`aps_ferre` writes `MH` / `MH_ERR`** instead of `FEH` / `FEH_ERR` in `FR_TABLE` of `ferre_<head>.fits`, and through `aps_L2merge` in the L2 `STAR_TABLE` (TTYPE cards included). The FERRE grid dimension METALS is the overall metallicity [M/H], not [Fe/H]. Values, units (`dex`), the white-dwarf placeholder (-10, error NaN) and the column position are unchanged. `__aps_ferre_version__` 2.0 -> **2.1**, so the `APS_FR_V` header card tells readers which naming a file uses. Only the MOS FERRE columns are renamed: the IFU columns `FEH_FERRE` / `FEH_ERR_FERRE` and the RVSPECFIT columns `FEH_RVS` / `FEH_ERR_RVS` keep their names.
- **Readers accept both names**, so L2 files written before this change still work: `aps_MOSviewer` (FERRE figure), `aps_rrlew` (STAR_TABLE metallicity) and `aps_l1_multi_plot` (L2 reference selection) use `MH` when it is present and `FEH` otherwise. `apsPlot.ferre.build_figure` reads `MH`; the figure title shows `MH=`.
- **FESWI**: the FESWI code installed from CS/README.md reads `FEH` / `FEH_ERR` from `ferre_<head>.fits` and fails with a KeyError on files written by this version until its reader accepts `MH` / `MH_ERR`.
- `doc/L2_templates/{single,stack,stacked,superstack}_*_APS.fits`: STAR_TABLE TTYPE23 / TTYPE24 are `MH` / `MH_ERR` (checksums refreshed, data unchanged). WEAVE-ICD-027 v8.00 still lists `FEH` / `FEH_ERR`; doc/weave_datamodel_v8.md says from which version the name changed.
- Test: `tests/test_ferre_mh_columns.py`.
- **FESWI keeps working (dev):** `aps_feswi.feswi_param_file` hands FESWI a temporary copy of `ferre_<head>.fits` with `FEH` / `FEH_ERR` added from `MH` / `MH_ERR` (same base name, so FESWI's output names do not change; the original keeps `MH`; files that already have `FEH` are passed as they are). The FESWI product keeps its own column names. `doc/feswi_accept_mh.patch` is the same fix inside FESWI (`_get_param_table`), tested on FESWI 2d86c5e. Test: `tests/test_feswi_mh_compat.py`.
- **Promoted to prod 2026-11-15** (prod `20e5580`: dev `c1cac86` + `66ee04f`, carrying the byte-order fix `fe64882` that the Imperial pod needed anyway). Order that was followed: CASPER pod tools (`pyaps-tools` reads `MH` next to `FEH`) deployed to both pods; push to prod; hub explorers rebuilt, prod `prod-20e5580` and dev `dev-3a5ede3` (the MOS viewer of the old image read `FEH` only and would have failed on a new file); Imperial pod updated with `pod_update.sh` (old head `c35ad5e`, first runner cycle clean). The dev pod already ran the code (it self-pulls dev). Still open, for people: thastro to confirm the name `MH`; a WEAVE-ICD-027 change request with the WAS team (the ICD still lists `FEH`). Old L2 files keep `FEH`; nothing was reprocessed.

### Fixed (MOS line strengths still all NaN after the LS fixes: the MOS EMIPPXF stage failed for every fibre, OB 26133, 2026-11-06; doc/MOS_GETTING_STARTED_TUTORIAL.md section 13)
- **`aps_utils.apply_redshift_to_fwhm_corrected` returned `float(1-element array)`** for a scalar wavelength; NumPy 2.5 made that an error ("only 0-dimensional arrays can be converted to Python scalars"). `IFUExGalEMIPPXF.prepare_emission_template` (used by the MOS EMIPPXF) calls the LSF per emission line, caught the error (`ERROR in batch template creation`), found no emission templates and `emi kinematics analysis failed for 553 targets`: `FLUX_CLEAN_EMI` was NaN in 100 % of the pixels of every fibre, so `MOSExGalLS` had nothing to measure (0 finite of 13,272 index cells, FWHM_FLAG 3 = `Convolution produced invalid values`). Fix: `float(np.ravel(x)[0])`. Test `tests/test_lsf_scalar_call.py`. Checked on the pod with the real files of the OB (8 fibres, scratch copy): EMI templates build, `FLUX_CLEAN_EMI` finite, LS indices finite (36 to 54 of 102 per fibre; the others are outside the rest-frame spectrum).
- **`MOSExGalLS.run_ls` threw away a whole bin** when none of the SSP-conversion indices (spp = 1) was inside the spectrum (UV-only fibres: 3 of 8 test fibres), although the other indices had been measured (22 to 43 finite per fibre). It now keeps them, like `IFUExGalLS`. Test `tests/test_mos_ls_keeps_other_indices.py`.
- Not bugs: fibres without valid data (`preparePPXF failed ... null spectrum after LMIN/LMAX masking`, 111 of 553, then `VELSCALE_RATIO must be an integer`) stay NaN with FWHM_FLAG 3; IFU patch P0001 of OB 26133 covers 1759-4123 A only (400 of 432 cells inside the coverage are finite, the other indices lie outside); `D4000` is never computed (bands without red continuum); `NH3360` / `NH3375` need a positive UV continuum.

### Fixed (line strengths: every index was NaN and the broadening to the LIS resolution never ran, OB 26133, 2026-11-06; doc/aps_ifu_ExGal.md section 17)
- **`lsindex_spec.sum_counts` returned a 1-element array** when a band edge falls inside a pixel (always, for real bands); on NumPy 2.5 `index[k] = index0[0]` then raised `setting an array element with a sequence`, `run_ls` caught it (`lsindex measurement failed`) and wrote NaN. Result on OB 26133 (IFU_ExGal, 4 patches, and the MOS LS product): **0 finite values out of ~59,000 index and error cells**. Fix: the fractional-pixel terms are summed to a scalar. Test: `tests/test_lsindex_scalar.py`.
- **`gaussian_filter1d() got an unexpected keyword argument 'truncate'`** (hundreds of WARNINGs per IFU_ExGal / MOS LS run; 14 in OB 26133 IFU_ExGal, about half of the 553 MOS bins): `IFUExGalLS.py` and `MOSExGalLS.py` called `ppxf.ppxf_util.gaussian_filter1d(spec, sigma, truncate=, mode=)`; that pPXF function (same signature in pPXF 9.5.0 on both pods, and in every pPXF version) is `(spec, sig)`, a deprecated per-pixel-sigma convolution, and takes neither argument. The `TypeError` was caught, a WARNING printed and the spectrum was kept **unbroadened** (FWHM_FLAG = 3), so the line-strength indices of every bin that needed broadening were measured at the original resolution, not at the LIS 8.4 A system. New `py/PyAPS/aps_ls_broaden.py` (`broaden_variable_sigma`, NumPy only, +-4 sigma kernel of the local width, edge pixel continued; independent of the pPXF and SciPy versions) replaces the call in both modules. The former 3 / 2 sigma "adaptive truncate" tiers for wide kernels (they were never executed) are not carried over: they would have narrowed the Gaussian by up to 12 %. Tests: `tests/test_ls_broaden.py` (matches scipy for a constant sigma, FWHM follows sigma per pixel, NaN stays local, both modules call the helper with arguments it accepts). Doc: `doc/aps_ifu_ExGal.md` (FWHM_FLAG table).
- **Width of the extra Gaussian was computed for the wrong pixel grid** (found while testing the fix above; separate commit): `sigma = FWHM_dif / wave * c / 2.355 / velscale` is in pixels of the LOG grid, but the spectra are rebinned to a LINEAR grid (`log_unbinning`) before the broadening. On the OB 26133 grid (0.3356 A/pixel, 24.4 km/s log step) the width was right only at 4122 A, 18 % too small at 5000 A, 31 % too small at 6000 A and 37 % too large at 3000 A, i.e. a 3 A line broadened 'to 8.4 A' came out at 6.9 A at 5200 A and 6.2 A at 6000 A (10.2 A at 3300 A), so the Lick region was left narrower than the LIS system. New `fwhm_to_sigma_pixels(FWHM, wave)` (local pixel step, valid for linear and log grids) in both modules. Effect on 9 bins of OB 26133 patch P0010 (LSF taken as 2.6 A, sigma_v 143 km/s): Mgb 0.47 A, NaD 0.61 A, Fe5335 0.37 A, Fe4383 0.12 A, Fe5270 0.13 A different from the log-grid formula; against the unbroadened spectra (what flag 3 products contain) Mgb -1.7, Fe5270 -1.0, Fe5335 -1.1, NaD +2.2, Hbeta +0.4, HdeltaA -1.2, HgammaA +1.4 A. Tests in `tests/test_ls_broaden.py`.

### Changed (SLURM resources re-measured after the seg2d fix, 2026-11-06; doc/SLURM_RESOURCES.md section 12)
- **Statistics per stage** from the accounting of both pods (n, elapsed p50 / p95 / max, busy cores, MaxRSS) and the eight large-IFU observations of night 20261104 (OB 26133: IFU_PR 13 min, IFU_ExGal 9 min, IFU_Gal 39 min after the fix); how MaxRSS overstates the footprint, why the history is an upper bound (images on, old allocation), how to repeat it.
- **`v2`**: IFU_Gal 4 -> **2 CPUs**, 48 / 96 -> **32 / 64 GB** (serial `ferre.x`: 1.0-1.3 busy cores, MaxRSS at most 10.9 GB); IFU_ExGal 80 / 128 -> **48 / 80 GB** (PSS 14-20 GB). **`v2_openmp`** keeps IFU_Gal at 4 CPUs (OpenMP threads, unmeasured) with the new memory. `default`, the golden files and every MOS row are unchanged; no time limit was changed (reasons in the doc).
- **Machine check**: the line at the top of every stage log is now `PyAPS machine check: policy=.. site=.. target=.. profile=<profile> asked ..`; `aps_runner.slurm_time_arg` (compatibility wrapper) no longer pins the profile `default` but uses the shared resolution (environment, the pod's DMS config, script_params, table default).
- Tests: `tests/test_slurm_resources.py` (new IFU values and their margins, `v2_openmp`), `tests/test_dms_settings.py` (profile in the machine-check line, `slurm_time_arg` follows the DMS config).

### Fixed (IFU seg2d: 226 noise patches on OB 26133, 2026-11-06; doc/aps_ifu_seg2d_robust.md)
- **Robust sky and noise for all seg2d steps** (`aps_ifu_seg3d.robust_background`, `prepare_white`): the white-light image of a WEAVE LIFU cube is a mosaic of single-fibre footprints; plain `sep.Background` was biased by two very bright sources (back 3111, rms 7428 against a clipped sky of 8527 / 9530), the auto threshold sat 0.37 sigma above the true sky, and the sign-flip purity check, which used the same background, recommended the lowest threshold: 148 detections, 226 patch products, an 8.4 h IFU run, almost all noise. PSF estimate, purity calibration, `object_extract` and `sep_catalog` now share the robust helper.
- **Calibration guards**: threshold grid extended to 8, a threshold needs purity >= 0.9 and an excess of 3 detections over the sign-flipped image, a failed calibration is reported (`calibration_ok`, WARNING) instead of silent. `calibrate_sep_purity` keeps its return value (wrapper of `calibrate_sep_purity_ex`).
- **`minarea` floor of half a fibre footprint** on fibre-mosaic white-light images (11 px for LIFU); other images unchanged.
- **New option `--seg2d_max_targets`** (default 150, 0 = off) keeps the brightest detections and warns; IFU_PR prints `SEG2D_SUMMARY` and writes `<headname>_seg2d_summary.json`.
- **Patch reporting in IFU_ExGal / IFU_Gal** (`aps_ifu_patch_report.py`): `IFU_PATCH_SUMMARY` line and `<headname>_<stage>_patches.json` (attempted / written / no_valid_spaxels / failed), warning below 50% yield, job fails when >= 10 patches were attempted and none produced a product (before: COMPLETED with 222 of 226 patches lost).
- Not changed on purpose: the GALAXY/STAR class split of `update_patch_table` (by design, paper Table 5); the legacy `aps_ifu_v0.py`.
- Real data, same code: OB 26133 148 -> 8 detections; 24311 123 -> 114, 25931 47 -> 39, 24316 18 -> 23, 24282 3 -> 1, 24266 0 -> 0. Tests: `tests/test_seg2d_robust.py`, `tests/test_aps_common_args.py` (flag). Docs: `doc/aps_ifu_seg2d_robust.md`, `doc/aps_ifu_prepare.md`, the tutorial defaults (the tutorial still listed 2.5 / 300 while the shipped default is None).

### Fixed (Explorer: the DSS background did not show, 2026-11-06)
- `aps_explorer.py`: Aladin Lite was given the bare CDS id `P/DSS2/color`, which it resolves and loads from CDS (`alasky.cds.unistra.fr`) only. CDS resets HTTPS connections from the IoA servers and from other networks, so the map stayed grey on "DSS colored loading..." for ever (reproduced with the vendored aladin.js 3.8.2 in headless Chromium). The browser now probes **ESA Sky's mirror of the same HiPS** (`https://skies.esac.esa.int/DSSColor`) first, then CDS (`https://alasky.cds.unistra.fr/DSS/DSSColor`), and gives Aladin the first source whose `properties` file answers within 4 s; if none answers it uses the old id (the previous behaviour). The chosen source is logged once (`PyAPS: DSS background source: ...`). Tested in headless Chromium (ESA reachable: DSS tiles load; nothing reachable: previous behaviour, no new errors). `doc/aps_explorer.md`, `assets/vendor/README.md`, test `test_dss_background_source_is_chosen_in_the_browser_with_a_fallback`.
### Added (one place decides the profile, limits policy, site and plot-export mode: the pod's DMS config counts)
- **`py/PyAPS/aps_dms_settings.py`** (standard library only): reads exactly five keys of the DMS config (`slurm_profile`, `plot_export`, `slurm_limits`, `slurm_site`, `max_inflight_obs`; nothing else of the file, which holds the database password) from `PYAPS_DMS_CONFIG` or `~/.private_env_configs/PyAPS_dms_config.json`, and holds the precedence chain: option > environment > **DMS config** > script_params > site / profile / table default. A caller that passes its own `env` never sees a pod's file.
- `aps_slurm_resources.resolve()`, `choose_profile_ex()`, `detect_environment()` (module 1.2.0) and `apsPlot.export.resolve_mode()` use it, so the operator commands `show | explain | check | site`, a runner started by hand and `aps-offline` take the pod's configured profile (`v2` or `v2_openmp`) instead of `default`. The order for a run the DMS starts is unchanged (the DMS passes the same values as options).
- `show | explain | check | site` and the runner print a `settings` block: the value of each setting, the source that set it and what it overrides (`--json` of `site` / `check`: `settings`). New options `--dms-config FILE|none` and `--plot-export`.
- Tests: `tests/test_dms_settings.py` (12 tests: only the five keys are read and the password never printed, file location, broken file, every precedence step, the machine-check header, the runner, the CLI); `tests/conftest.py` switches the DMS lookup off for every test.
- Documentation: `doc/SLURM_RESOURCES.md` section 11 (how the profile is resolved, the DMS config, why a `slurm_profile` key in `script_params.yaml` of a pod is overwritten by the next render: PyAPS_admin `pyaps-admin local` from `pyaps_site_setup.sh --ensure`).

### Added (the resource checks know the machine: probe, sites, limits policy; depth-first order of the jobs)
- **Machine probe** (`py/PyAPS/aps_resource_probe.py`, standard library only): a SLURM cluster (version, plugins, partitions, every node's CPUs / `RealMemory` / allocation / state; `scontrol` with `sinfo` as the fallback, 5 s per command, a hung controller is tried once) or this machine (CPUs with `sched_getaffinity` and the cgroup v1/v2 quota, RAM with `/proc/meminfo` and the cgroup limit, swap, load, Linux / WSL / macOS, container) and whether `ferre.x` links OpenMP. Every failure is "unknown" with a message, never an exception; the answer is cached for a minute.
- **Limits policy** `limits: off | warn | clamp | error` (new: `error`), chosen by `--slurm_limits`, `PYAPS_SLURM_LIMITS`, script_params `slurm_limits`, the site, the profile. `warn` (the default of every production profile) prints the request that does not fit with the value and the `--slurm_set` that would fit and **keeps** it; `clamp` lowers only what does not fit; `error` refuses before anything is submitted, only when the request can never run (the 380 GB FERRE request on a 351 GB node), listing every stage and the alternative. A request that fits is never changed. The check compares CPUs and memory against the same node (no node with 40 CPUs and 300 GB together is also a finding).
- **Sites**: the table's `sites:` now describes a place (`match`, `profile`, `profile_openmp`, `ferre_openmp`, `limits`, `mem_fraction`, `cpu_fraction`, `expect`; the old `max_*` pins still work for a named site). Generic sites `local` and `slurm` are in the table; an installation lists its own in `slurm_sites.yaml` (`PYAPS_SLURM_SITES_FILE`, `slurm_sites_file`, or `PyAPS_CONFIG`). The site is detected from the machine or named (`--slurm_site`, `PYAPS_SLURM_SITE`, `slurm_site`); the word `site` as profile (`--slurm_profile site`) takes the site's profile (nothing chooses it by itself, so no profile changes). New profile `laptop`.
- **Machines without SLURM** (a bash run, `--hpc 1`): the CPUs are a share (`cpu_fraction`) of what the process may use and the RAM a share (`mem_fraction`) of what is available, both divided by `--parallel_jobs`; a stage whose workers do not fit in the RAM runs with fewer workers (table section `footprint`, measured PSS per stage). Default policy of the `local` site: `clamp`.
- **Operator commands**: `python -m PyAPS.aps_slurm_resources probe|site|check` (read only; `check` exits 0 / 1 / 3; `--machine-file` previews another machine).
- **Recorded**: `slurm_resources_effective.json` gets `environment`, per stage `requested`, `adjustments`, `fits`, `footprint_gb`, `limits_policy`, `nice`, `comment`, and the run's `priority`; every stage log starts with a `PyAPS machine check:` line.
- **Depth-first order of the jobs** (table section `priority`; policy `depth_first`, **off in every profile**: in the private experiments of 2026-11-05 the nice offsets did not change the order, see `doc/SLURM_RESOURCES.md` section 10): every job gets a non-negative `--nice` (class base + 800 x stages still to come + 100 x pair index) and `--comment pyaps:<uapsid>:p<pair>:<class>:<STAGE>`, so the first pair of a night completes first (the queue is FIFO by eligible time and the late stages of the first pair used to queue behind the first stages of every later pair). Classes `scheduled` (4500) and `offline` (no nice at all: it rises above the queue's floor of 1 with its age and passes the scheduled jobs that sit at the floor): a run someone waits for is ahead of the daemon's jobs. `--slurm_priority`, `--priority_class`, `--pair_index` (env `PYAPS_SLURM_PRIORITY`, `PYAPS_PRIORITY_CLASS`, `PYAPS_PAIR_INDEX`). An escalation retry keeps the pair index of its chain. Bounded below 10000, nothing starves. Doc: `doc/SLURM_RESOURCES.md`, sections 9 and 10.
- Tests: `tests/test_resource_probe.py`, `tests/test_slurm_machine_checks.py` (fake clusters, a laptop, a container with cgroup limits, a hung `scontrol`, garbage output; no ordinary run on a production-like fake cluster is blocked or changed); the golden tests of the `default` profile are unchanged.
- Changed: with no look possible (no SLURM, no probe) nothing is checked; the old `limits` argument of `resolve()` and the `sites` pins behave as before; `resolve()` returns a dict that also carries `.environment` and `.priority`.


### Changed (static plot images are OFF by default)
- **`PYAPS_PLOT_EXPORT` unset now means `off`** (`PyAPS.apsPlot.export.DEFAULT_MODE`; it was `worker`). The diagnostic PNG/PDF pictures are rendered by Plotly through Kaleido and a headless Chrome, which was most of the wall time and CPU of an L2 job in the SLURM audit of 2026-11-04 (one RR job: 81 min and 520 CPU-minutes with pictures, 18 min and 117 CPU-minutes without; Chrome used 17-18 threads on an 8-CPU job and 13-22 GB in RVS and IFU_ExGal). No data product depends on a picture: `write_image` never raises and no caller reads its result; FITS products of the same OB with the pictures on and off were compared bit for bit (`tools/compare_l2_products.py` of PyAPS_admin), see `doc/SLURM_RESOURCES.md` section 8.
- Turn them on again with `aps_runner.py --plot_export on`, the script_params key `plot_export: 'on'`, or `PYAPS_PLOT_EXPORT=worker` in the environment of the runner (order: option, environment, file, `off`). `PYAPS_PLOT_EXPORT` accepts `off`, `worker` (also `on`, `true`, `1`) and `inprocess`; an unknown word is ignored. The runner writes `export PYAPS_PLOT_EXPORT=<mode>` into every job script, prints `PyAPS plot export: mode=... source=...` at the top of every job log and with the resource table, and records it as `plot_export` in `slurm_resources_effective.json`.
- With the default a skipped picture logs one INFO line per process, not a warning per picture.
- Tests: `tests/test_plot_export.py` (default off, aliases, precedence option > environment > file > off, the runner's script lines; the worker tests set `PYAPS_PLOT_EXPORT=worker`).
- Documentation: README "Static plot images", `doc/aps_runner.md`, `doc/SLURM_RESOURCES.md` section 8, `configs/script_params.yaml.example`.

### Added (SLURM resources: one table, memory requests, thread consistency)
- **One table for the CPUs, memory and time limit of every job** (`configs/slurm_resources.yaml`, `py/PyAPS/aps_slurm_resources.py`, `doc/SLURM_RESOURCES.md`). The CPU lists the caller used to hand to the runner (`--mp_MOS 8,12,18,10,20,6,1` ...), the HR doubling, the FERRE halving for single exposures, the `--mem` of FERRE / IFU_ExGal / FESWI and the 48 h limits were separate pieces of code; they are now the rows and rules of the profile `default`, which reproduces them value for value (golden test `tests/test_slurm_resources_golden.py`: 29 observation classes, the `sbatch` lines and the `#SBATCH` pragmas of the old code against the new). A profile `v2` carries the allocation from the measurements; rows without a measurement are marked `unmeasured` and hold the old value. A profile can extend another, a row can carry rules (`when` resolution / stack level / FERRE grid), and the table is validated with named errors (`python -m PyAPS.aps_slurm_resources validate|show|explain`).
- Choose a profile with `--slurm_profile`, `PYAPS_SLURM_PROFILE` or the script_params key `slurm_profile`; change one stage with `--slurm_set STAGE.cpus|mem_gb|time=...` or the script_params keys `slurm_cpus_<STAGE>`, `slurm_mem_gb_<STAGE>`, `slurm_time_<STAGE>` (the last one existed before). The legacy `--mp_*` lists still work and replace the base CPU counts.
- Every job states what it asked for and what SLURM gave it at the top of its own log (profile, CPUs, memory, time, `SLURM_NTASKS`, a warning when they differ); the runner prints the table and writes `slurm_resources_effective.json` beside the job scripts. A request larger than the biggest node (read from `sinfo`, or the `sites` entry named by `slurm_site`) is reported, or lowered with the profile's `limits: clamp`.
- Escalation record (`slurm_resources_escalation.json` beside the scripts, written by the operations layer): a stage that ended OUT_OF_MEMORY or TIMEOUT is generated again once with 1.5 x its memory / time limit (never beyond the largest node or the partition limit).
- **FERRE threads match the CPUs of the stage** (`aps_ferre.ferre_threads_per_process`): the stage runs one `ferre.x` per grid at the same time and wrote `NTHREADS = --mp` into each `input.nml`, i.e. 9 grids x 18 threads on 18 CPUs; each process now gets `max(1, mp // min(mp, grids))` threads (`PYAPS_FERRE_THREADS=mp` restores the old value, a number sets it). A `ferre.x` built without OpenMP ignores `NTHREADS`: no change for it.
- The effective values and the escalation record are kept per run (the uapsid, `<uapsid>:CS` for the CS chain) in the scripts folder of the OB, which holds the scripts of every pair of the OB. The runner looks for `slurm_resources.yaml` in the `PyAPS_CONFIG` folder of its script_params first, then in its own checkout (`slurm_resources_file` / `PYAPS_SLURM_RESOURCES_FILE` name another).
- `aps_job_report.py` also reports a job that SLURM killed for exceeding its memory request but listed as FAILED (the job's own script is killed with it and writes no line); it reads the `.err` file.

### Changed (SLURM resources)
- A run without any `--mp_MOS/--mp_LIFU/--mp_MIFU/--mp_CS` list now takes the CPU counts of the table (it used to get one CPU per stage). `slurm_time_arg()` and `DEFAULT_SLURM_TIME` remain as thin wrappers over the table.
- No change of behaviour with the `default` profile.

### Changed
- **Every L2 SLURM stage may run 48 hours** (`DEFAULT_SLURM_TIME` of `py/PyAPS/aps_runner.py`, the partition limit; owner decision 2026-10-26). The earlier limits (RR/FR/PPXF 8 h, RVS/LS/L2merge 2 h, EMI 6 h, IFU 18 h) killed the FR (FERRE) stage of all 12 configurations of three OBs at 8 h. Per-stage values: `slurm_time_<STAGE>` in `script_params`.

### Added
- Version control of the template sets (`py/PyAPS/aps_templates.py`, `tools/pyaps_templates.py`, `pyaps templates ...`, `doc/TEMPLATES.md`, `tests/test_aps_templates.py`): every set (`full`, `mini`) carries a `TEMPLATES_MANIFEST.json` with set, calendar version, layout, tree digest, per-folder digests and (small sets) per-file SHA-256; `check`/`status` report match / older / newer / modified / unstamped / incompatible / missing, `verify`, `diff`, `manifest` and `stamp` build and compare manifests (stamp is a dry run unless `--yes`), `install --set mini` downloads, verifies and installs a released mini set. The script generator and `tools/check_env.py` read the manifest at start-up and warn (stop only on a layout mismatch; `PYAPS_TEMPLATES_CHECK=off|warn|major|strict`). The explorer shows the template set under its version and serves `/templatesz`. Standard library only; nothing is written by the start-up check.

### Security / public hygiene
- New guard `tools/check_public_hygiene.py` (+ `tests/test_public_hygiene.py`, pre-commit hook, CI step) that fails on secrets, internal hosts/IPs, personal account names, e-mail addresses and absolute machine paths in tracked files, and applies a stricter check to module headers and `__main__` demo blocks. Rules, placeholders and allow-list: `doc/PUBLIC_HYGIENE.md`.
- Docs, README, examples, tests and the demo blocks of the `aps_*.py` modules use placeholders (`<PYAPS_DATA>`, `$PYAPS_DATA`, `<night>`, `<runid>`, `<obid>`) instead of absolute paths and real run identifiers.
- `aps_squeze` finds its default SQUEzE data files through `PYAPS_CS_DIR` / `PYAPS_HOME` / the source checkout instead of a hard-coded path. The contributor e-mail written to the `CS_MAIL` FITS keyword by `aps_amy`, `aps_squeze` and `aps_alfa-neat` now comes from `PYAPS_CS_MAIL_AMY` / `PYAPS_CS_MAIL_SQUEZE` / `PYAPS_CS_MAIL_ALFA` (or `PYAPS_CS_MAIL`) and is empty when unset.

### Changed (dependencies, Python)
- Rebuilt on the newest released versions of every dependency (numpy 2.5, scipy 1.18, pandas 3.0, astropy 8.0, matplotlib 3.11, scikit-learn 1.9, plotly 7.1, dash 4.4, kaleido 1.5, flask 3.1, numba 0.68, gunicorn 26, ...). Python 3.12 is now the minimum (3.12 and 3.13 in CI; 3.14 also passes); the Docker image uses `python:3.12-slim`. Dependency floors in `pyproject.toml` follow the new versions; `requirements.txt` (loose) and `requirements-lock-20261006.txt` (frozen, tested) are new. `setuptools>=77` and an SPDX `license = "MIT"` in the packaging metadata.
- `ssppop_fitting.py` imports `scipy.spatial.Delaunay` instead of the deprecated `scipy.spatial.qhull` module; `aps_amy.py` uses timezone-aware `datetime.now(timezone.utc)` (`utcnow()` is deprecated in 3.12).

### Fixed (dependency upgrade)
- Regular expressions and LaTeX labels written as plain string literals (`'\s*#'`, `'$\pm$'`, ...) now escape the backslash: Python 3.12 warns about the invalid escape sequences and a later version will make them syntax errors (`aps_rrlew.py`, `lsindex_spec.py`, `MOSExGalLS.py`, `IFUExGalLS.py`, `aps_ifu_prepare.py`, `aps_ifu_v0.py`, `aps_space.py`). The strings themselves are unchanged.
- `ExGalPrepare.read_voronoi_fits_table`: the retry loop never left the loop after a successful open and referred to an undefined `delay`; it now breaks on success and waits 1 s between attempts. `aps_cubepreview.py` imports `read_ascii_patchfile`; `ssppop_fitting.py` imports its optional `corner`, `joblib` and `h5py` where they are used (they were undefined names).
- Tests: ten explorer tests (five of them only run with real WEAVE data) asserted the old `display:block/none` behaviour of the sidebar, the old six-argument signature and three-value return of `update_map_mode`, the old callback id, and passed a dict to `aps_MOSviewer._color_by_values`; they now follow the code (sliding drawer via `transform`/`visibility`, the nine-argument callback, the `l2-info-table` CSV export, the `AppState` argument). An autouse fixture resets the explorer state between test files (the layout test failed in a full run after an earlier file loaded a dataset), and the token-tamper test changes a character inside the signature (altering the last base64 character sometimes decoded to the same signature, so it failed at random).

### Fixed
- L2 jobs on a host running Python 3.12 with NumPy 2.5: `ExGalPrepare.prepare_spec_file` (MOS PPXF) and `voronoi_binning` stored a size-1 array (`np.mean(..., axis=0)` of an `(npix, 1)` slice) in a scalar element, which NumPy 2 rejects with "setting an array element with a sequence"; both now store the scalar mean of the bin.
- RVS jobs found the template library only through `template_lib` of `configs/rvs_config.yaml` and ignored the `templates_RVS` key of the `script_params` file ("Filename .../ccf_*.h5 does not exist"). The generated job scripts now export `PYAPS_RVS_TEMPLATES` from `templates_RVS`; `configs/rvs_config.yaml` has `template_lib: '${PYAPS_RVS_TEMPLATES}'`; `aps_rvs` and `aps_ifu_rvs` use `$PYAPS_RVS_TEMPLATES`, else a real `template_lib`, and stop with an error naming the configuration key when the directory is not set or does not exist (no fallback to any other location). **Action for existing hosts:** make sure `templates_RVS` of the local `script_params*.yaml` is correct; jobs whose scripts were generated before this change have no export and stop with that error until they are regenerated.
- `aps_ferre` exits at once with a clear message when the RVS output it needs does not exist (the FR job is submitted `afterany` the RVS job, so it also starts when RVS failed) instead of a `FileNotFoundError` traceback from astropy after loading the L1 data.
- IFU galaxy jobs (`ifu_Gal_prepare`): a cached LSF/FWHM interpolator (`*.dill`) written under another Python minor version (e.g. 3.11) unpickled without an error and then failed on its first call with `SystemError: error return without exception set` (dill stores the closures as bytecode), so every galaxy target failed. `aps_lsf.run_lsf_analysis` and `aps_fwhm.run_fwhm_analysis` now call the cached global interpolation function once after loading and rebuild the cache when that fails or when its Python stamp (`_cache_python`, new) differs.
- The official dev/prod code and the tracked configuration never read `PyAPS_local` (a personal, untracked scratch area): `configs/script_params.yaml.example` now defaults to `${PYAPS_HOME}/PyAPS_data` and `${PYAPS_HOME}/PyAPS_templates` (both git-ignored directories or symlinks), and `tests/test_no_pyaps_local_in_official_code.py` fails when tracked code or config mentions it (docs prose, README, CHANGELOG, ignore files allowed).
- Failed SLURM jobs are visible in the runner log: with the new optional `runner_log` key of the `script_params` file (a file, 'None' = off), a stage that ends with a non-zero exit code appends `[time] ERROR: SLURM job <id> <name> failed with exit code <n>; stderr: <path of its .err>` to it, and the MOS L2merge stage (which runs after all other stages, whatever their outcome) also reports the jobs of its OB that were TIMEOUT / CANCELLED / OUT_OF_MEMORY / NODE_FAIL (`aps_job_report.py`). The `--dependency=afterany` chains are unchanged.
- `tests/test_l2_job_failures.py` covers these failures with small synthetic inputs.
- Redrock per-arm chi2 modification (`aps_rr.py`): per-camera archetype columns are solved on, and averaged over, the arms in which they are non-zero (the stored Legendre coefficients were diluted by 1/n_arm; reported chi2 and rankings were unaffected); an arm to which the template does not contribute now adds its weighted flux squared to the chi2, as in the upstream joint fit, instead of discarding the trial redshift.
- `tests/test_aps_common_args.py` reads only the option lines of `--help`, skips scripts whose optional dependencies are missing, and lists the flags added since the original snapshot.

### Added
- `--rr_solver perarm|joint` (default `perarm`, unchanged behaviour) to select the per-arm or the upstream joint multi-arm solve; `tests/test_rr_perarm_patch.py` (synthetic tests, including the scope of the modification).

### Fixed (static plot images can no longer hang a job)
- Eleven L2 jobs (PPXF, EMI, RR, FR, RVS) of two APS hosts stopped at the plotting step in October 2026 and ran into the 2-day SLURM limit: `fig.write_image()` renders through Kaleido 1.x, which drives a headless Chrome and waits for it without a deadline while it starts, navigates and closes (only the render itself has the 90 s limit). In the hung jobs Chrome was alive and idle, Python was waiting for it, no CPU was used, and the night stayed PROCESSING because the runner saw failed jobs for two days. A diagnostic picture must never cost a night.
- New `PyAPS.apsPlot.export.write_image(fig, path, scale=...)` replaces every `fig.write_image(...)` of the pipeline (a test enforces it). It renders in a separate worker process (`apsPlot/_export_worker.py`, its own session, one browser for many images, so also about ten times faster than a browser per image); each image has a deadline (`PYAPS_PLOT_TIMEOUT`, default 120 s; first image `PYAPS_PLOT_START_TIMEOUT`, 180 s); on timeout the worker's stack and the last lines of its log are written to the job log, worker and browser are killed, the picture is skipped and the next one starts a new worker; after `PYAPS_PLOT_MAX_FAILURES` (3) timeouts in a row the pictures of the process are switched off; the worker is replaced every `PYAPS_PLOT_RECYCLE` (200) images. It returns False instead of raising, so a figure never stops a data product. `PYAPS_PLOT_EXPORT=inprocess` restores the plain call (no deadline), `off` writes no static image. Files are written under a temporary name and renamed, so a killed render leaves no truncated picture. `tests/test_plot_export.py` (fake worker: hang, death, errors, fork safety; an opt-in test with the real Kaleido: `PYAPS_TEST_KALEIDO=1`).
- Every L2 SLURM job now has a `--time` limit sized from the jobs that completed (`aps_runner.DEFAULT_SLURM_TIME`: RR/FR/PPXF 8 h, EMI 6 h, RVS/LS/L2merge 2 h, IFU stages 18 h; the longest completed job of each kind is at most half of it), so a job that waits for ever dies in hours instead of 2 days. Override one stage with the `script_params` key `slurm_time_<STAGE>` (quoted, e.g. `'12:00:00'`) or switch it off with `'None'`. The CS stages have no limit. `tests/test_slurm_time_limits.py`.

### Fixed (aperture convention)
- Aperture definition made consistent and documented. `A_world`/`B_world` (patch tables), the `area`/`mask_areas`
  entries and `make_patch_array(a_arcsec, b_arcsec)` are FULL axis lengths (diameters), the `width`/`height` of the
  extraction ellipse, as the Gaia mask rows, the SEP rows and the MOS circular selection already assumed. Docs and
  labels that called them semi-axes (`doc/aps_ifu_prepare.md`, the IFU tutorial, the cube preview
  printout, the `make_patch_array` docstrings) now say full axis. A single helper, `aps_utils.aperture_sky_region`,
  builds the region and is covered by aperture-boundary tests (`tests/test_aperture_convention.py`).
  **No numerical behaviour changed**: patch-table products are unaffected; `make_patch_array(10, 6)` has always
  extracted within 5" and 3" of the centre, and the seg3d merged-target aperture setting
  (`seg3d_merge_aperture_arcsec`, default 2.0) has always been a diameter (1.0" extraction radius). Past L2 products
  therefore need no reprocessing; read those numbers as diameters.

### Fixed (interactive mask tool)
- `aps_ifu_utils.add_mask_region` (the `mask <ra> <dec> <radius_arcsec>` command of the patch-table editor) stored the
  typed radius as the full axis length, so the masked radius was half of what was typed. It now stores the diameter, like
  the Gaia mask rows, so the typed radius is the real masked radius. Only mask rows added by hand with that command are
  affected: they masked half the intended radius.

### Added (Galactic aperture factor)
- `gal_aperture_factor` (CLI `--gal_aperture_factor`) for the Galactic IFU route: an explicit factor applied to both
  full aperture axis lengths. The default (`None`) keeps the old behaviour, 0.5 for patch-file rows and 1.0 for a
  `patch_array`, so existing results are unchanged; set a number to make both routes select the same spaxels.

### Documentation
- `doc/aps_rr.md` states where the per-arm solve is active (coarse scan and per-camera archetype solve; Redrock's fine scan keeps the joint solver), what the returned coefficients mean, and removes the unsupported claims of independence from IVAR scaling and of removing a joint-fit bias.

### Documentation (README)
- The README now says plainly that PyAPS is the processing pipeline and that processing needs the `pipeline` installation option; a plain install is the lighter explorer and viewer set. (Whether the pipeline should become the default installation is open for the next release.)

### Changed
- Archived on Zenodo: version DOI 10.5281/zenodo.23042511 (2.0), concept DOI 10.5281/zenodo.23042510 (all versions).
  Added to `CITATION.cff` and the README (badge, citation block, BibTeX).

### Known limitations
- A regular (non-editable) `pip install` does not bundle `configs/ExGal_configs`; set `PYAPS_CONFIGDIR`
  or use `pip install -e .` from a clone.

## [2.0] - 2026-09-29

First public release of PyAPS as a standalone, installable package.

### Added
- Public repository with installation instructions per use case (`pip install .` for the explorer,
  extras `[pipeline]`, `[cs]`, `[server]`, `[performance]`, `[dev]`, `[docs]`) and a table of exactly
  which packages each extra brings in.
- Environment variables for site-independent configuration: `PYAPS_HOME`, `PYAPS_PKG_DIR`,
  `PYAPS_CONFIGDIR`, `PYAPS_DATA_DIR`, `PYAPS_TEST_DATA`, `PYAPS_CS_MAIL`.
- `configs/script_params.yaml` written with `${PYAPS_HOME}` / `${PYAPS_PKG_DIR}` so it works unchanged
  from any checkout.
- Generic multi-user explorer `Dockerfile` with configurable UID/GID and thread count
  (`PYAPS_GUNICORN_THREADS`).
- Optional extension hook: separately installed add-on packages can contribute modules to the
  `PyAPS` namespace through the `pyaps.extensions` entry point. Nothing changes when none is installed.
- Test guard `tests/test_internal_imports.py` (every intra-package import resolves inside the tree)
  and a shared `tests/conftest.py` that skips data-dependent tests when no WEAVE data is available.
- Project files: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue and pull-request
  templates, continuous integration, release workflow, dependency-update configuration.

### Changed
- Version stamped into all APS products (`aps_constants`) is now **2.0**.
- Minimum supported Python is **3.9**.
- Documentation and demo code use placeholders (`<PYAPS_DIR>`, `<PYAPS_DATA>`, `<FERRE_DIR>`, ...)
  instead of machine-specific absolute paths.
- The explorer's upstream-app handoff no longer has a built-in redirect URL; set
  `PYAPS_EXPLORER_WEAVEOR_URL` to enable it.
- The RR Lyrae contributed modules read the `CS_MAIL` header value from `PYAPS_CS_MAIL`
  instead of a hard-coded address.
- `TESTING.md` trimmed to the parts useful to any user.
- Dependency lists now reflect what the code imports; unused packages were removed from the extras.

### Removed
- Obsolete conda installation guide (`doc/PyAPS_conda_install.txt`); use the installation section of the README.
- Site-specific operational tooling, scratch/debug code and internal documents moved out of this
  repository (they were never part of the scientific pipeline).
- Tracked symlinks to local data volumes.

## [1.9] - 2026-08-24
Last version developed in the previous single repository.
