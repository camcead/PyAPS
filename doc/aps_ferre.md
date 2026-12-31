# aps_ferre — Stellar Parameter Estimation with FERRE

## WEAVE PyAPS Pipeline — Module Reference Guide

**Module:** `PyAPS.aps_ferre`, `PyAPS.aps_ifu_ferre`
**Used by:** MOS Galactic mode (`aps_mosGAL`), IFU Galactic mode (`aps_ifu_Gal`)
**Depends on:** `aps_rvs` (radial velocities as initial conditions), `aps_rr` (classification)
**External code:** [FERRE](https://github.com/callendeprieto/ferre) — C. Allende Prieto et al.
**Maintained by:** CASU, Institute of Astronomy, University of Cambridge

---

## Table of Contents

1. [Overview](#1-overview)
2. [What FERRE Does](#2-what-ferre-does)
3. [Module Architecture](#3-module-architecture)
4. [FERRE Grids](#4-ferre-grids)
5. [MOS Mode — aps_ferre](#5-mos-mode--aps_ferre)
6. [IFU Mode — aps_ifu_ferre](#6-ifu-mode--aps_ifu_ferre)
7. [LSF Handling in FERRE](#7-lsf-handling-in-ferre)
8. [Spectral Arm Handling](#8-spectral-arm-handling)
9. [Multi-Grid Strategy and opfmerge](#9-multi-grid-strategy-and-opfmerge)
10. [Error Handling and IEEE Warnings](#10-error-handling-and-ieee-warnings)
11. [Input and Output File Formats](#11-input-and-output-file-formats)
12. [Output FITS Products](#12-output-fits-products)
13. [Configuration Parameters](#13-configuration-parameters)
14. [Running from the Command Line](#14-running-from-the-command-line)
15. [Running from Python](#15-running-from-python)
16. [Complete API Reference](#16-complete-api-reference)
17. [Troubleshooting](#17-troubleshooting)

---

## 1. Overview

`aps_ferre` is the PyAPS wrapper around the FERRE stellar parameter fitting code. It
determines fundamental stellar atmospheric parameters — effective temperature (T_eff),
surface gravity (log g), and overall metallicity ([M/H]), and optionally alpha-element
abundance ([α/Fe]) — by fitting observed WEAVE spectra against a library of synthetic
stellar spectra.

The module operates in two modes:

- **MOS mode** (`aps_ferre.py`): Processes individual fibre spectra from MOS observations.
  Runs after RVS to benefit from accurate initial radial velocities. Designed for large
  samples (hundreds to thousands of targets per observation block).

- **IFU mode** (`aps_ifu_ferre.py`): Processes spatially binned spectra from IFU Galactic
  mode observations. Handles the additional complexity of spatially binned spectra and
  stricter arm-overlap splitting requirements.

Both modes share the same underlying FERRE execution engine, grid merging logic, and
output format.

---

## 2. What FERRE Does

FERRE (Full Spectrum Fitting with a Grid of Stellar Models) fits observed spectra by
interpolating within a pre-computed grid of synthetic spectra. For each target it:

1. Takes the observed spectrum and its error array
2. Applies a radial velocity correction (from RVS results)
3. Applies a running mean normalisation to both the observed and the synthetic spectra
4. Searches the grid for the synthetic spectrum that minimises χ²
5. Returns the best-fit parameters with formal uncertainties from the covariance matrix

The fitting is done in log-wavelength space (as output by the WEAVE pipeline) and can
handle multi-arm spectra by concatenating the arms into a single array with a matching
synthetic grid.

FERRE is a Fortran code and is called as an external subprocess by PyAPS. It reads
its parameters from a Fortran namelist file (`input.nml`) and writes its results to
text output files (`.opf`, `.mdl`, `.nrd`).

---

## 3. Module Architecture

```
aps_runner / aps_dms
      │
      ▼
proc_ferre()                          ← MOS entry point (aps_ferre.py)
proc_ferre_ifu()                      ← IFU entry point (aps_ifu_ferre.py)
      │
      ├── Read L1 data via APSOB
      ├── Read RVS results (initial velocity guess)
      ├── Apply velocity correction and normalisation
      ├── write_ferre_input()         ← write .frd, .err, .wav, .vrd
      │
      ├── For each grid k (run in parallel via ThreadPool):
      │       mknml()                 ← build Fortran namelist dict
      │       writenml()              ← write input.nml_k
      │       ferre_exe_worker()      ← launch FERRE subprocess, capture output
      │
      ├── opfmerge()                  ← wait for output, merge across grids
      │       ├── Wait for .opf, .mdl, .nrd files per grid
      │       ├── For each target: select grid with lowest χ²
      │       └── Write merged .opf, .mdl, .nrd
      │
      └── parse_ferre_output()        ← read merged output → FITS table
```

---

## 4. FERRE Grids

FERRE grids are pre-computed libraries of synthetic spectra that span the stellar
parameter space. PyAPS uses multiple grids simultaneously, each optimised for a
different stellar population or parameter range. The pipeline runs FERRE once per grid
and then selects the best-fitting grid for each target.

### 4.1 Grid types used by PyAPS

| Grid index | Stellar type | Temperature range | Dimensionality |
|---|---|---|---|
| 1–5 | Main sequence and giant stars | T_eff 3500–8000 K | 3D or 5D |
| 6–9 | White dwarfs | T_eff 5000–80000 K | 3D |

The exact number and configuration of grids depends on the observation mode and
resolution. For LR mode, 9 grids are used; for HR mode, a subset is used.

### 4.2 Grid dimensionality

**3D grids** fit T_eff, log g, [M/H]. Used for white dwarfs and low-resolution data.

**5D grids** fit T_eff, log g, [M/H], [α/Fe], and microturbulence. Used for
giant and main-sequence stars at low resolution.

**PCA-compressed grids** store synthetic spectra in principal component form to
reduce disk space and memory footprint. FERRE handles the decompression internally.

See 4.4 for the switch and the limits.

### 4.3 Grid file naming

Grid files follow the convention:

```
<grid_name>-<MODE>_<ARM>.hdr       ← header file (FERRE reads this)
<grid_name>-<MODE>_<ARM>.unf       ← binary flux data
```

Example: `GKgiant_LR-MOS_BLUEL11.hdr` for blue-arm LR MOS data.

For single-arm runs the arm suffix is omitted; for multi-arm runs each arm gets its
own matching grid file. FERRE reads all arm grids simultaneously and fits the
concatenated spectrum.

### 4.4 PCA-compressed grids (`pca_grids_FR`, `--pca_grids`)

On in the shipped `script_params.yaml.example`; off if the key is left out, and for the command option unless it is given.
With `pca_grids_FR: 'True'` the MOS FR and the IFU_Gal stages give FERRE the compressed version of a grid if
there is one, otherwise the full grid. The compressed grid lies beside the full one and has its name with another first letter:

| Full grid | PCA version | Content |
|---|---|---|
| `m_...` | `p_...` | 5D grids (and the white dwarfs of that family) |
| `n_...` | `q_...` | 3D grids (and the white dwarfs of that family) |

The grid prefixes `p` and `q` are a short form for `m` and `n` with the switch on. Wavelengths, limits, FWHM and LSF files
still come from the headers of the full grids, which must stay in `templates_FR`. (The `p_` files of the years before 2026 were
an earlier attempt and are not these.)

- **LSF.** FERRE interpolates the coefficients, expands them to the pixels of the full grid and then convolves with the
  LSF of the target (`LSF=14`). The grids are compressed at their own resolution, without any extra convolution.
- **File.** `NPCA` holds the number of pixels of each section; `NPIX` is the number of coefficients. All sections have the
  same number of components (a condition of FERRE). FERRE cannot read two PCA files in one run, so the two arms are in one
  file, `p_<grid>-<MODE>_<ARM1>+<ARM2>`, with one namelist block (`MULTI`) per arm.
- **Basis.** No mean is subtracted and the coefficients scale with the flux, so interpolating coefficients is the same as
  interpolating fluxes, up to the truncation.
- **Accuracy.** Section widths and components are chosen so that the truncation moves the parameters by less than 0.3 of
  the noise error (rms over the grid) at S/N 100 per pixel in LR and 50 in HR.
- **Build.** `tools/ferre_pca/build_all.sh <templates_FR> <folder> m "1 2 3 4 5 6 7 8 9" "LIFU MOS"`, then
  `build_pca.py publish <folder> <templates_FR>` copies the finished files under their final names. The full grids are only
  read, and no file is overwritten. `<name>.json` beside each file records the choice and the comparison of every spectrum with the full grid.

### 4.5 Spectra on the grid pixels (`regrid_FR`, `--regrid`)

On in the shipped `script_params.yaml.example`; off if the key is left out, and for the command option unless it is given.
Works with full and PCA grids. `ferre.x` interpolates every trial model to the observed wavelengths
(`WINTER=2`) and searches the grid pixels from the first one each time: about 90% of its CPU time. With this option each
spectrum is put once on the pixels of the grid (`aps_ferre_regrid`), `ferre.x` compares pixel by pixel (`WINTER=0`), and
the model is put back on the observed pixels, so the later steps find the usual files. `ferre.x` itself is unchanged.

- **Accuracy.** `WINTER=2` interpolates linearly, which smooths each model a little. The regridded spectrum is interpolated
  with a cubic, so the result is not identical to that of `WINTER=2`: at S/N 100 the difference can exceed the quoted
  error, and tests with synthetic spectra that favour neither method show a smaller bias with this option.
- **Edges.** Where the grid goes on beyond the data, the running mean (`NCONT`) of the model uses pixels that the data do
  not have. The outer `NCONT / 2` pixels of each arm are therefore masked (about 13 Angstrom in LR, 30 Angstrom in HR).
- **Continuum.** `ferre.x` divides model and spectrum by their running mean over `NCONT` grid pixels, one number for both arms, so
  the width in Angstrom differs a little between arms and grids. For the products and chi^2 the model is therefore put back to
  what it was before that division, and then model and spectrum are both divided by their own running mean over the `NCONT`
  observed pixels of the present method. The window is the same for every grid, so the chi^2 values can be compared.
- **Gaps.** Pixels without data (flux 0, between two detectors) are filled with a straight line before `ferre.x` takes the
  continuum. With zeros it falls to half next to a gap, which gives those pixels a large chi^2. So chi^2 is a few per cent
  lower than with the present method.
- **chi^2.** `LOG(chi^2)` in `.opf` is computed again on the observed pixels, without the masked edges and scaled to the number of
  valid pixels, so that a grid with wider edges has no advantage. The model is put back with a cubic spline.

### 4.6 mIFU

mIFU has the resolution of MOS and no grids of its own. If the grid `<prefix>_rweave<id>-MIFU_<setup>` does not exist, the MOS
grid is used (full and PCA), with one line per grid in the log. An mIFU grid is preferred if there is one.

---

## 5. MOS Mode — aps_ferre

### 5.1 Processing flow

```
proc_ferre(nthreads, infiles, outdir, configdir, rootname, configs,
           wlranges, aps_ids, targsrvy, targclass, mask_aps_ids, area,
           mask_areas, cat_list, hpc, debug)
```

**Step 1 — Target selection**

Targets classified by RR as stars (`CLASS_STAR=1` or `SPECTYPE` matching stellar
templates) are selected for FERRE analysis. Targets already processed in a previous
run are skipped if `overwrite_FR=False` in the config.

**Step 2 — RVS data read**

The RVS output file (`rvs_<rootname>.fits`) is read to extract:
- Radial velocity for each target (used as initial condition and for de-redshifting)
- `RVS_WARN` bitmask (targets with fatal RVS failures are excluded)

If no RVS file exists, FERRE runs with zero initial velocity.

**Step 3 — Spectrum preparation**

For each target:
- Spectrum and error arrays are read from the L1 FITS file via APSOB
- The spectrum is shifted to rest frame using the RVS radial velocity
- A running mean normalisation is applied to both the observed and synthetic spectra (order set by `CONT_ORDER_FR`)
- Bad pixels (IVAR = 0) are flagged with a large error value

**Step 4 — FERRE execution**

All targets are batched into a single FERRE run (not one per target). The input files
for all targets are written together and FERRE processes them in one pass per grid.
Grids run in parallel using Python's `ThreadPool`.

**Step 5 — Grid merging**

`opfmerge()` selects the best-fitting grid for each target based on χ² per degree of
freedom, subject to temperature thresholds (some grids are only valid within their
designed temperature range).

**Step 6 — Output**

Results are written to `ferre_<rootname>.fits`.

### 5.2 Parallelisation

FERRE itself is multi-threaded (controlled by `nthreads` in the namelist). PyAPS
additionally runs multiple grids simultaneously via a Python `ThreadPool`. The total
CPU load is therefore `nthreads × n_grids`. For a 9-grid run with 8 threads per
grid, this uses 72 CPU cores. In practice `aps_runner` sets `mp_MOS` to control
`nthreads` and caps the thread pool automatically.

---

## 6. IFU Mode — aps_ifu_ferre

IFU Galactic mode processes spatially binned spectra produced by `aps_ifu_Gal`
(Voronoi or adaptive binning). Each spatial bin is processed independently.

### 6.1 Key differences from MOS mode

| Aspect | MOS | IFU |
|---|---|---|
| Input | Individual fibre spectra | Spatially binned spectra |
| Entry point | `proc_ferre()` | `proc_ferre_ifu()` |
| Targets per run | All targets batched together | One bin at a time |
| Arm handling | Arms concatenated in APSOB | Explicit split at overlap centre |
| Parallelisation | ThreadPool over grids | ThreadPool over grids per bin |

### 6.2 Rest velocity (`FERRE_RESTVEL`)

FERRE has no velocity parameter, so a spectrum must be at rest before the fit. MOS has always done that; the IFU stage does it
since 2026-12-29. For every bin the wavelengths (and the LSF curve, wavelength and width) are divided by 1 + v/c after the arms
are split; no pixel is interpolated for it. The velocity is, in this order:

1. `VRAD` of RVSpecFit for this bin, from the table that the RVS step of the same patch has just written (used if it is inside
   the search range and its error is below 30 km/s);
2. the redshift of the patch (Redrock), as MOS uses the class redshift without RVS;
3. none: the bin is fitted as observed, with a warning.

The log says for every bin without an RVS velocity what was used, and how many bins had which source. `LAMBDA_FERRE` is then in
the rest frame of the bin, as in MOS (header keyword `FR_REST`). `VREST_FERRE` (km/s) and `VREST_SRC_FERRE` (`RVS`, `PATCH`, `NONE`, `OFF`)
give velocity and source of each bin; the log warns if RVS and patch redshift are more than 100 km/s apart (the RVS one is used). `FERRE_RESTVEL: 0` in the IFU configuration restores the old
behaviour.

### 6.3 Line mask in high resolution (`use_linemasks_FR`, `linemask_FR`)

High-resolution cubes (setups `BLUEH`, `GREENH`, `REDH`) are fitted with the line mask of the MOS fits, chosen with the same two keys.
`aps_runner` gives them to the IFU_Gal job as `--uselinemasks` and `--linemask`. The pixels of a bin inside a window of the file, at rest
(6.2), get the error of a bad pixel. Their flux stays, because the running mean of the continuum is taken over them. Low resolution is
fitted as before, and so is every cube if a key is missing, the switch is `False` or the file does not exist (the log says so).

- `SNR_FERRE` and `CHISQ_FERRE` are those of the fitted pixels when a mask is used, as `SNR_FR` and `CHISQ_TOT` of MOS.
- The spectra table keeps the measured flux and error of the masked pixels and the model there.
- `LMASKUSE` (1 or 0) and `LMASK` (file name) in both tables say what was done.
- The windows are rest wavelengths, so `FERRE_RESTVEL` must be on.
- The Balmer mask (`mask_balmer_FR`) and the exception for white dwarfs (`wd_nomask_FR`) are for MOS only: a patch has no catalogue class.

### 6.4 IFU processing flow

```
proc_ferre_ifu()
      │
      ├── read_binned_spectra_for_ferre()
      │       Reads BINSpectra.fits from aps_ifu_Gal output
      │       Returns list of (bin_id, wave, flux, error) tuples
      │
      ├── For each bin:
      │       split_spectrum_by_setup()   ← split arms at overlap centre
      │       write_ferre_input_files()   ← write per-bin .frd, .err, .wav, .vrd
      │       run_ferre_on_bin()          ← execute FERRE on this bin
      │               ├── mknml_ifu()
      │               ├── writenml()
      │               ├── ferre_exe_worker() × n_grids (parallel)
      │               └── opfmerge()
      │       parse_ferre_output_ifu()    ← extract parameters for this bin
      │
      └── Assemble all bins → write FITS output
```

### 6.5 Overlap handling

When the blue and red arms overlap in wavelength (common for WEAVE LR mode where the
overlap region is ~5900–5950 Å), `split_spectrum_by_setup()` finds the centre of the
overlap and splits each arm there:

```
Blue arm: 3800 → 5924 Å   (cut at overlap centre)
Red arm:  5924 → 9280 Å   (starts at overlap centre)
```

This avoids the same wavelength pixels being included in both arms, which would
violate FERRE's assumption of independent pixels. The cut point is logged for each bin.

---

## 7. LSF Handling in FERRE

FERRE does not convolve the synthetic spectra internally at runtime. Instead, PyAPS pre-convolves each synthetic grid to the WEAVE instrumental resolution before storing it. The LSF (characterised as FWHM in Å as a function of wavelength, from either `aps_lsf` or `aps_fwhm`) is applied during grid construction by the grid-generation scripts in `py/grids_generators/FR/`. The resulting grids already encode the instrumental broadening for a specific setup (arm, resolution, mode), which is why separate grids exist per setup (e.g. `GKgiant_LR-MOS_BLUEL11.hdr`). At run time, no further LSF convolution is performed — FERRE compares the observed normalised spectrum directly against the pre-broadened synthetic grid.

---

## 8. Spectral Arm Handling

### 7.1 Single-arm runs

When only one arm is present (e.g. HR blue only), FERRE is given a single grid file
and a single flux array. The namelist parameter `NSYNTH` is set to 1.

### 7.2 Two-arm runs (LR mode)

For LR observations with both blue and red arms, FERRE receives two synthetic grid
files (one per arm) and a concatenated flux array with the two arms joined end-to-end.
The namelist parameter `NSYNTH` is set to 2. FERRE fits both arms simultaneously,
which is important because it breaks the temperature–metallicity degeneracy that
affects single-arm fits.

The arm concatenation order is always blue first, red second, matching the order of
the grid files in the namelist.

### 7.3 Wavelength files

FERRE reads the wavelength array from a `.wav` file (one wavelength per pixel, in the
same order as the flux array). For two-arm runs the wavelength file contains the
concatenated blue+red wavelength array. These files are written by
`write_ferre_input()` / `write_ferre_input_files()`.

---

## 9. Multi-Grid Strategy and opfmerge

Running FERRE on multiple grids is the core of the PyAPS stellar parameter strategy.
Each grid covers a different region of parameter space, and different stellar types
(giants, dwarfs, white dwarfs) have their own optimal grid. Rather than pre-classify
targets and assign them to grids (which would require knowing the answer before the
fit), PyAPS fits all grids and selects the best result for each target.

### 8.1 opfmerge — how it works

```python
opfmerge(pixel, grid_ids, grid_prefix, path,
         min_grids_required=5,
         wait_time=10, max_wait=300, cooldown=5, keep_failed=False)
```

**Waiting for output files**

FERRE writes its output asynchronously. `opfmerge` polls the output directory for
`.opf`, `.mdl`, and `.nrd` files from each grid, waiting up to `max_wait` seconds.
If a grid's files do not appear within the timeout, that grid is marked as failed and
excluded from the merge.

**Minimum grid requirement**

A grid is used only if its three files have one complete row for every target of the input; the rows are matched by identifier.
With fewer than `min_grids_required` such grids `opfmerge` raises an error. The stages ask for all the grids they started: the
best of the grids that are left could be the wrong one for a star. A MOS run then ends with an error and without a product. In
IFU mode the bin has no result, or the whole patch fails if `ferre.x` was stopped or killed from outside.

A `ferre.x` run is accepted if it was not ended by a signal and its results are complete, whatever its exit code (it is 1 after
harmless floating-point notes). It is stopped after 600 s + 120 s per GB of its grid file + 120 s per spectrum (more for spectra
of over 10000 pixels, in proportion, and 2.5 times for 5D grids); `PYAPS_FERRE_TIMEOUT` sets the seconds by hand.

**Grid selection per target**

For each target in the batch, `opfmerge` reads the χ² values from all successful
grid output files and selects the grid with the lowest χ² per degree of freedom.
Temperature thresholds are applied: if a target's best-fit temperature from grid k
falls outside the valid range for that grid, the next-best grid is used instead.

A grid whose fit failed is never selected (since APS_FR_V 2.3): FERRE writes log10(χ²) = −Infinity when no pixel
is valid and −999.999 when the fit status failed, and both used to win the χ² minimum (only exactly −1000 was
excluded). If every grid failed, the target is skipped (default, IFU) or, with `keep_failed=True` (MOS
`aps_ferre`), keeps the first grid's lines so that it still gets a row; `aps_ferre` then sets `FLAG_FR` bit 1 and
NaN values.

**Output files**

The merged results are written to:
- `<pixel>.opf` — parameter values (T_eff, log g, [M/H], etc.) and χ²
- `<pixel>.mdl` — best-fit synthetic spectrum at each pixel
- `<pixel>.nrd` — normalised observed spectrum

### 8.2 Grid tracking metadata

`opfmerge` writes `<pixel>_opfmerge_metadata.txt` (grids requested, successful and failed; the FR_TABLE header
cards `NGRIDS`, `GRIDSUSED`, `GRIDSFAIL`) and, since APS_FR_V 2.3, `<pixel>.grd` with the grid chosen for each
target (one line: ID, grid ID; `0` = every grid failed). The chosen grid is also returned as
`result['chosen_grid']`; `aps_ferre` uses it for the grid-edge bits of `FLAG_FR`.

---

## 10. Error Handling and IEEE Warnings

### 9.1 ferre_exe_worker

FERRE is called as a subprocess with its stdout and stderr captured in real time.
The worker function `ferre_exe_worker()` returns a tuple `(success, return_code, error_msg)`.

```python
success, return_code, error_msg = ferre_exe_worker(
    [nml_path, ferre_executable, True])
```

### 9.2 IEEE floating-point warnings

FERRE (a Fortran code) frequently emits IEEE floating-point warnings on completion:

```
Note: The following floating-point exceptions are signalling:
IEEE_OVERFLOW_FLAG IEEE_UNDERFLOW_FLAG IEEE_DENORMAL
STOP 1
```

These warnings appear in `STDERR` and cause FERRE to exit with a non-zero return code
(`STOP 1`). However, they do not corrupt the output — FERRE has already written all
output files before encountering the floating-point condition. PyAPS therefore treats
this situation as a success if:

1. The output `.opf` file exists and has non-zero size
2. The word `quit: Run ended` appears in stdout (indicating normal completion)
3. No actual error (`ERROR:` in stderr) was reported

```python
# In ferre_exe_worker():
if return_code != 0 and output_file_exists and run_ended_normally:
    # IEEE warning only — treat as success
    return (True, return_code, None)
```

This prevents large fractions of targets being lost to a benign Fortran quirk.

### 9.3 True failures

A true FERRE failure is indicated by one or more of:
- `ERROR:` in stderr
- Missing output file
- `quit: Run ended` absent from stdout
- Return code non-zero AND output file absent

In these cases `ferre_exe_worker()` returns `(False, return_code, error_msg)` and
the grid is excluded from the merge.

---

## 11. Input and Output File Formats

### 10.1 FERRE input files

All input files are written per pixel (MOS: one pixel = all targets in one batch;
IFU: one pixel = one spatial bin).

| File | Content |
|---|---|
| `<pixel>.frd` | Flux array, one target per row, space-separated |
| `<pixel>.err` | Error array, matching `.frd` layout |
| `<pixel>.wav` | Wavelength array (one row, shared across all targets) |
| `<pixel>.vrd` | Initial parameter guesses (T_eff, log g, [M/H], RV, ...) |
| `input.nml_k` | Fortran namelist for grid k |

### 10.2 FERRE output files (per grid)

| File | Content |
|---|---|
| `<pixel>.opf<k>` | Best-fit parameters for each target, from grid k |
| `<pixel>.mdl<k>` | Best-fit synthetic spectrum for each target |
| `<pixel>.nrd<k>` | Normalised observed spectrum |

After merging:

| File | Content |
|---|---|
| `<pixel>.opf` | Merged best-fit parameters (one row per target) |
| `<pixel>.mdl` | Merged best-fit synthetic spectra |
| `<pixel>.nrd` | Merged normalised observed spectra |

### 10.3 .opf column layout

The `.opf` file has a fixed column structure that depends on the grid dimensionality:

**3D grid (19 columns)**

```
ID  Teff  logg  FeH  chi2  snr  flag  cov11 cov12 cov13 cov22 cov23 cov33  [...]
```

**5D grid (39 columns)**

```
ID  Teff  logg  FeH  alphaFe  micro  chi2  snr  flag  [covariance matrix ...]
```

**White dwarf grid (12 columns)**

```
ID  Teff  logg  chi2  snr  flag  cov11 cov12 cov22  [...]
```

`parse_ferre_output()` / `parse_ferre_output_ifu()` handles all three layouts by
detecting the number of columns.

---

## 12. Output FITS Products

Results are written to `ferre_<rootname>.fits` with the following HDU structure.

### HDU 1 — `FERRE_RESULTS` (binary table)

One row per target. Key columns:

| Column | Unit | Description |
|---|---|---|
| `APS_ID` | — | WEAVE fibre spectrum identifier |
| `TARGID` | — | WEAVE target identifier string |
| `CNAME` | — | WEAVE coordinate name |
| `TEFF` | K | Effective temperature |
| `ERR_TEFF` | K | Formal uncertainty on T_eff |
| `LOGG` | dex | Surface gravity |
| `ERR_LOGG` | dex | Formal uncertainty on log g |
| `MH` | dex | Overall metallicity [M/H] (FERRE grid dimension METALS); called `FEH` before APS_FR_V 2.1 |
| `MH_ERR` | dex | Formal uncertainty on [M/H]; called `FEH_ERR` before APS_FR_V 2.1 |

IFU Galactic mode (`aps_ifu_ferre.py`, `<head>_P####_FERRE.fits`, extension `FERRE_IFU_TABLE`, and the IFU L2 `STAR_TABLE` that `aps_L2merge.ifuGalL2merge` builds from it) follows the same rule since 2026-11-16: `MH_FERRE` / `MH_ERR_FERRE` (dex) instead of `FEH_FERRE` / `FEH_ERR_FERRE`, same values, units, white-dwarf marker (-10) and column position; the header card `APS_FR_V` (2.1) tells the naming, a file without it has the old names. The RVSPECFIT columns `FEH_RVS` / `FEH_ERR_RVS` keep their names: RVSPECFIT measures [Fe/H].
| `ALPHAFE` | dex | Alpha-element abundance (5D grids only) |
| `ERR_ALPHAFE` | dex | Formal uncertainty on [α/Fe] (5D grids only) |
| `MICRO` | km/s | Microturbulence (5D grids only) |
| `CHI2` | — | χ² per degree of freedom of best fit |
| `SNR` | — | Signal-to-noise ratio of the fitted spectrum |
| `GRID_ID` | — | Index of the grid selected by opfmerge |
| `GRID_NAME` | — | Name of the grid selected by opfmerge |
| `FERRE_WARN` | — | Warning bitmask (see below) |
| `RV_INPUT` | km/s | Radial velocity used for de-redshifting (from RVS) |

### FLAG_FR bitmask (APS_FR_V ≥ 2.3)

`FLAG_FR` (FR_TABLE and, through `aps_L2merge`, the L2 STAR_TABLE; 64-bit integer) is a bitmask, **0 = no remark**.
Before APS_FR_V 2.3 it was 1 when CHISQ_TOT < 1 and SNR_FR > 5 and 0 otherwise; that value mostly selected
S/N 5–10 and should not be used.

| Bit | Value | Name | Set when |
|---|---|---|---|
| 0 | 1 | FIT_FAILED | every grid failed (log10 χ² not finite or ≤ −999) or no pixel was fitted (SNR_FR not finite). TEFF, LOGG, MH, ALPHA, MICRO, their `_ERR`, COVAR and CHISQ_TOT are NaN; only bit 2 can be set as well |
| 1 | 2 | NO_SIGNAL | SNR_FR ≤ 0 (median S/N over the fitted pixels) |
| 2 | 4 | ERR_BAD | an error of a fitted parameter is not finite, ≤ 0 (FERRE writes −1000 when it cannot compute it) or larger than that parameter's range in the chosen grid. The `_ERR` values are kept as FERRE wrote them; the calibrated `*_ERR_CAL` of that parameter is NaN |
| 3 | 8 | TEFF_EDGE | TEFF within 0.5 % of the chosen grid's Teff range of its lower or upper limit |
| 4 | 16 | LOGG_EDGE | the same for LOGG |
| 5 | 32 | MH_EDGE | the same for MH (3-D and 5-D grids) |
| 6 | 64 | ALPHA_EDGE | the same for ALPHA (5-D grids) |
| 7 | 128 | MICRO_EDGE | the same for MICRO (log10 vmicro, 5-D grids) |

The edge test uses the limits of the grid that `opfmerge` chose for the star (white-dwarf grids: Teff and logg
only), with the same tolerance as FESWI v2 (`FR_EDGE_TOL = 0.005` of the range). The bit meanings are also written
as COMMENT cards to the FR_TABLE header.

```python
flag = tab["FLAG_FR"]
no_value = (flag & 1) != 0                     # nothing to use
good = flag == 0                               # no remark at all
teff_logg_ok = (flag & (1 | 2 | 4 | 8 | 16)) == 0   # ignore [M/H], [alpha/M] and vmicro edges
```

### HDU 2 — `FERRE_SPEC` (binary table)

Best-fit spectra for diagnostic purposes.

| Column | Description |
|---|---|
| `APS_ID` | Fibre identifier |
| `WAVE` | Wavelength array (Å) |
| `FLUX_OBS` | Observed normalised spectrum |
| `FLUX_MODEL` | Best-fit synthetic spectrum |
| `FLUX_ERR` | Error spectrum |

---

## 13. Configuration Parameters

FERRE parameters are set in the module config JSON file (for IFU) or in
`script_params.yaml` (for MOS). The key parameters:

| Parameter | Default | Description |
|---|---|---|
| `CONT_ORDER_FR` | 6 | Order of the running mean normalisation applied to both observed and synthetic spectra |
| `NDIM_FR` | 3 | Number of fitted parameters (3=T_eff, log g, [M/H]; 5=adds α/Fe and micro) |
| `GRID_FR` | see configs | List of grid names to use |
| `MIN_SNR_FR` | 3.0 | Minimum SNR to attempt FERRE fit |
| `NTHREADS_FR` | 4 | FERRE internal thread count |
| `WAIT_FR` | 10 | Seconds between opfmerge file polls |
| `MAX_WAIT_FR` | 300 | Maximum seconds to wait for FERRE output |
| `OVERWRITE_FR` | True | Overwrite existing FERRE output |
| `FIG_FR` | True | Generate diagnostic spectral plots |

For single-exposure (stacking level 0) data, the pipeline automatically switches to
the lighter 3D grid set and halves `NTHREADS_FR` to avoid memory pressure.

### Line mask (`use_linemasks_FR`, `linemask_FR`)

`use_linemasks_FR: 'True'` leaves the wavelength windows of the CSV file `linemask_FR` (columns `band`, `start`, `end`, `width`; Angstrom, air, at rest) out
of the fit, in high resolution only, for MOS and for IFU (6.3). Shipped file: `configs/ferre_linemasks/fr_lm_v001.csv`.

### White dwarfs without Balmer mask and linemask (`wd_nomask_FR`, `--wd_nomask`)

`mask_balmer_FR` (`--maskbalmer`) and, for HR, `use_linemasks_FR` (`--uselinemasks`) mask
pixels for every target by giving them a very large error. White dwarfs carry their
T_eff/log g information almost only in the Balmer lines, so with `wd_nomask_FR: 'True'`
they are fitted without either mask. The decision is made per target:

- **WD catalogue:** `TARGSRVY` contains the survey code `WD` (exact token of a
  comma-separated list) or `TARGCLASS` is `STAR_WD`.
- **Redrock fallback**, only for targets without catalogue class information
  (`TARGCLASS` empty or `UNKNOWN`): the top-ranked Redrock classification is `STAR`
  with a white dwarf `SUBCLASS` (`WD`, `WD:DA_1`, `WDmagnetic`, `CalciumWD`, `CarbonWD`).
  For every other `TARGCLASS` (`STAR`, `STAR_FGK`, `SKY`, `GALAXY`, ...) Redrock is
  ignored: its white dwarf calls on stellar targets were not confirmed by Gaia.

All other targets are processed exactly as without the option (their FERRE input
files are identical). With the option on, the working directory gets
`<headname>_wd_nomask.csv` (one row per target: the values used, the result of each
test, the reason and whether the masks were applied), and `FR_TABLE` / `FR_SPEC` get
the header cards `WDNOMASK = T`, `NWDCAT` (targets unmasked through the WD catalogue)
and `NWDRR` (targets unmasked through the Redrock fallback). With the option off
(the command-line default, also when the key is missing from the YAML) nothing changes.

---

## 14. Running from the Command Line

`aps_ferre` is normally invoked by `aps_runner` rather than directly. The generated
script looks like:

```bash
python aps_ferre.py \
  --infiles $PYAPS_DATA/L1/stack_3095664.fit $PYAPS_DATA/L1/stack_3095663.fit \
  --outdir $PYAPS_DATA/L2/20250630/OB12345/ \
  --configdir <PYAPS_DIR>/configs/MOS_LR/ \
  --rootname stack_3095664__stack_3095663 \
  --wlranges 3800.0,5950.0 5900.0,9280.0 \
  --nthreads 8 \
  --debug False
```

For IFU mode:

```bash
python aps_ifu_ferre.py \
  --infiles $PYAPS_DATA/L1/stackcube_3123971.fit $PYAPS_DATA/L1/stackcube_3123970.fit \
  --outdir $PYAPS_DATA/L2/20250630/OB12345/ \
  --configdir <PYAPS_DIR>/configs/LIFU_LR/ \
  --rootname stackcube_3123971__stackcube_3123970 \
  --wlranges 3800.0,5950.0 5900.0,9280.0 \
  --nthreads 4
```

---

## 15. Running from Python

### 14.1 MOS mode

```python
from PyAPS.aps_ferre import proc_ferre

proc_ferre(
    nthreads   = 8,
    infiles    = ["<PYAPS_DATA>/L1/stack_3095664.fit",
                  "<PYAPS_DATA>/L1/stack_3095663.fit"],
    outdir     = "<PYAPS_DATA>/L2/20250630/OB12345/",
    configdir  = "<PYAPS_DIR>/configs/MOS_LR/",
    rootname   = "stack_3095664__stack_3095663",
    configs    = {...},          # loaded from script_params.yaml
    wlranges   = [[3800., 5950.], [5900., 9280.]],
    aps_ids    = None,           # None = process all stellar targets
    targsrvy   = None,
    targclass  = None,
    mask_aps_ids = None,
    area       = None,
    mask_areas = None,
    cat_list   = None,
    hpc        = 0,
    debug      = False,
)
```

### 14.2 IFU mode

```python
from PyAPS.aps_ifu_ferre import proc_ferre_ifu

proc_ferre_ifu(
    nthreads   = 4,
    infiles    = ["<PYAPS_DATA>/L1/stackcube_3123971.fit",
                  "<PYAPS_DATA>/L1/stackcube_3123970.fit"],
    outdir     = "<PYAPS_DATA>/L2/20250630/OB12345/",
    configdir  = "<PYAPS_DIR>/configs/LIFU_LR/",
    rootname   = "stackcube_3123971__stackcube_3123970",
    configs    = {...},
    wlranges   = [[3800., 5950.], [5900., 9280.]],
    debug      = False,
)
```

### 14.3 Calling opfmerge directly (diagnostic use)

```python
from PyAPS.aps_ferre import opfmerge

result = opfmerge(
    pixel            = "stack_3095664__stack_3095663",
    grid_ids         = ["1", "2", "3", "4", "5", "6", "7", "8", "9"],
    grid_prefix      = "n",          # 'n' for normal, 'm' for modified, 'p' for PCA
    path             = "<PYAPS_DATA>/L2/workdir/",
    min_grids_required = 5,
    wait_time        = 10,           # seconds between polls
    max_wait         = 300,          # maximum wait time in seconds
    cooldown         = 5,            # seconds after all files found before reading
)

# result is a dict:
# {
#   "success": True,
#   "n_grids_used": 9,
#   "grid_selection": {0: "3", 1: "1", 2: "5", ...},  # target_idx → grid_id
#   "failed_grids": [],
# }
```

### 14.4 Calling ferre_exe_worker directly (diagnostic use)

```python
from PyAPS.aps_ferre import ferre_exe_worker

success, return_code, error_msg = ferre_exe_worker(
    ["<PYAPS_DATA>/L2/workdir/input.nml_1",   # namelist file path
     "<FERRE_DIR>/src/ferre.x",    # FERRE executable path
     True]                              # capture_output flag
)

if success:
    print("FERRE completed successfully")
else:
    print(f"FERRE failed: {error_msg}")
```

---

## 16. Complete API Reference

### 15.1 aps_ferre.py

```python
proc_ferre(nthreads, infiles, outdir, configdir, rootname, configs,
           wlranges, aps_ids=None, targsrvy=None, targclass=None,
           mask_aps_ids=None, area=None, mask_areas=None, cat_list=None,
           hpc=0, debug=False)
# Main entry point for MOS FERRE analysis.
# Returns: None (writes ferre_<rootname>.fits to outdir)

opfmerge(pixel, grid_ids, grid_prefix, path,
         min_grids_required=5, wait_time=10, max_wait=300, cooldown=5, keep_failed=False)
# Merge FERRE outputs from multiple grids; select best grid per target (failed grids are never selected).
# Returns: dict with keys success, grids_used, grids_failed, num_grids_used, output_files, wait_time_elapsed,
#          chosen_grid ({target ID: grid ID, '0' = every grid failed}); also writes <pixel>.grd

ferre_exe_worker(cmdstr)
# Execute FERRE as a subprocess.
# cmdstr: [nml_path, ferre_exe, capture_output]
# Returns: (success: bool, return_code: int, error_msg: str | None)

mknml(synthfiles, path, pixel, grid_id, maxorder, nthreads=4)
# Build the Fortran namelist dictionary for a given grid.
# Returns: dict

writenml(nml, nmlfile='input.nml', path='.')
# Write namelist dict to disk as a Fortran namelist file.
# Returns: None

write_ferre_input(pixel, ids, par, wave, flux, error, path='.')
# Write FERRE input files (.frd, .err, .wav, .vrd) for MOS mode.
# Returns: None

parse_ferre_output(path, pixel, n_targets, grid_dim)
# Parse merged FERRE output into arrays.
# grid_dim: 3, 5, or 12 (for WD grids)
# Returns: dict with keys teff, logg, feh, chi2, snr, warn, covariance, ...
```

### 15.2 aps_ifu_ferre.py

```python
proc_ferre_ifu(nthreads, infiles, outdir, configdir, rootname, configs,
               wlranges, debug=False)
# Main entry point for IFU FERRE analysis.
# Returns: None (writes ferre_<rootname>.fits to outdir)

read_binned_spectra_for_ferre(outdir, rootname)
# Read BINSpectra.fits from aps_ifu_Gal output.
# Returns: list of (bin_id, wave, flux, error) tuples

split_spectrum_by_setup(wave, flux, error, wlranges)
# Split a joined multi-arm spectrum at the overlap centre.
# Returns: list of (setup_name, wave_arm, flux_arm, error_arm) tuples

write_ferre_input_files(pixel, bin_id, arm_spectra, par, path='.')
# Write FERRE input files for a single IFU spatial bin.
# Returns: None

run_ferre_on_bin(pixel, bin_id, arm_spectra, grids, grid_ids, grid_prefix,
                 targs_mode, work_dir, ferre, nthreads, maxorder,
                 min_grids_required=3)
# Execute FERRE on one IFU spatial bin across all grids.
# Returns: dict with merged parameter results

mknml_ifu(synthfiles, path, pixel, grid_id, maxorder, nthreads=4)
# Build Fortran namelist for IFU mode.
# Returns: dict

parse_ferre_output_ifu(work_dir, pixel, bin_id, grid_prefix)
# Parse merged FERRE output for one spatial bin.
# Returns: dict with teff, logg, feh, chi2, snr, warn, ...
```

---

## 17. Troubleshooting

### "End of file" Fortran error

```
At line 35 of file load_control.f90 (unit = 1, file = 'input.nml')
Fortran runtime error: End of file
```

The namelist file is incomplete or malformed. Causes:
- A required namelist key is missing — check that `mknml()` / `mknml_ifu()` is
  producing all required entries
- The grid file path in the namelist does not exist — verify `synthfiles` paths
- Encoding issue in the namelist file — ensure no Unicode characters appear

### "opf file missing" after FERRE reports success

FERRE completed but `opfmerge` cannot find the output files. This is usually a
working directory issue: FERRE writes output to the current working directory, not
the directory containing the namelist. The fix is to ensure FERRE is launched with
the working directory set to `path`:

```python
subprocess.Popen([ferre_exe], stdin=open(nml_path),
                 cwd=path, ...)   # ← cwd must be set
```

### FERRE fails on all grids

Check:
1. The FERRE executable path is correct and executable (`chmod +x ferre.x`)
2. The grid `.hdr` and `.unf` files exist and are readable
3. The `.frd` and `.err` files were written correctly (check file sizes)
4. Available memory — 5D grids can require several GB per thread

### Too few grids succeed (opfmerge error)

If fewer than `min_grids_required` grids produce output, reduce `MIN_GRIDS_FR` in
the config, or investigate why grids are failing (check per-grid error logs in the
working directory, named `<pixel>_grid<k>.err`).

### All targets assigned to same grid

This can happen if the χ² values from most grids are identical (e.g. all NaN or
all zero). Check that the input `.frd` flux values are not all zero — this indicates
a normalisation failure upstream.

### IFU: "missing 1 required positional argument: targs_mode"

`run_ferre_on_bin()` requires the `targs_mode` argument (e.g. `'LIFU LR'`). Ensure
it is passed explicitly from `proc_ferre_ifu()`:

```python
run_ferre_on_bin(..., targs_mode=configs['SETMODE'], ...)
```

### SNR too low — targets skipped

Targets below `MIN_SNR_FR` are skipped with `FERRE_WARN` bit 5 set. Lower the
threshold in the config if legitimate low-SNR targets are being excluded, but note
that FERRE fits below SNR~3 are typically unreliable.

---

*For further information, bug reports, or contributions please open an issue on the
PyAPS repository.*
