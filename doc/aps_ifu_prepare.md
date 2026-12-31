# PyAPS IFU Pipeline — Data Preparation and Analysis Guide

**PyAPS version:** 2.1
**WEAVE Data Model:** 8.0 / 9.0
**Applies to:** WEAVE LIFU and MIFU observations
**Modes:** ExGal (galaxies, QSOs) and Gal (stars)
**Maintained by:** CASU, Institute of Astronomy, University of Cambridge

---

## Table of Contents

1. [What This Pipeline Does](#1-what-this-pipeline-does)
2. [Prerequisites](#2-prerequisites)
3. [Input Files](#3-input-files)
4. [Directory Layout](#4-directory-layout)
5. [Configuration Files](#5-configuration-files)
6. [Step 1 — Target Preparation and Segmentation](#6-step-1--target-preparation-and-segmentation)
7. [Step 2 — Source Classification and Redshift Measurement](#7-step-2--source-classification-and-redshift-measurement)
8. [Step 3 — The Patch File](#8-step-3--the-patch-file)
9. [Step 4 — Running ExGal Analysis](#9-step-4--running-exgal-analysis)
10. [Step 5 — Running Gal Analysis](#10-step-5--running-gal-analysis)
11. [Running as Part of the Full Pipeline](#11-running-as-part-of-the-full-pipeline)
12. [Configuration Parameter Reference](#12-configuration-parameter-reference)
13. [Diagnostic Plots](#13-diagnostic-plots)
14. [Output Files](#14-output-files)
15. [Troubleshooting](#15-troubleshooting)

---

## 1. What This Pipeline Does

The PyAPS IFU pipeline processes WEAVE Integral Field Unit (LIFU and MIFU)
observations from raw L1 stacked cubes to science-ready L2 data products.

The workflow has three stages:

```
┌─────────────────────────────────────────────────────┐
│  STAGE 1 — aps_ifu_prepare.py                       │
│                                                     │
│  • 2D sources: white light and emission lines       │
│  • Emission-line sources on the rest of the field   │
│  • Elliptical aperture fitting per source           │
│  • Star / contaminant identification (optional)     │
│  • Redrock redshift fitting per source aperture     │
│  • Outputs a patch file — one row per source        │
└───────────────────┬─────────────────────────────────┘
                    │
          ┌─────────┴──────────┐
          ▼                    ▼
┌──────────────────┐  ┌──────────────────┐
│  STAGE 2a        │  │  STAGE 2b        │
│  aps_ExGal_      │  │  aps_Gal_        │
│  worker.py       │  │  worker.py       │
│                  │  │                  │
│  GALAXY / QSO    │  │  STAR targets    │
│                  │  │                  │
│  • Cube assembly │  │  • Cube assembly │
│  • Spatial bin   │  │  • Spatial bin   │
│  • Voronoi       │  │  • Voronoi       │
│  • Log-rebin     │  │  • Lin spectra   │
│  • pPXF          │  │  • FERRE         │
│  • EMIPPXF       │  │  • RVS           │
│  • Line strength │  │                  │
│  • L2 merge      │  │  • L2 merge      │
└──────────────────┘  └──────────────────┘
```

Stages 2a and 2b are independent and can run in parallel. Both depend on
Stage 1 completing successfully.

---

## 2. Prerequisites

### Software

- Python 3.9 or later
- PyAPS installed and importable (`import PyAPS`)
- Redrock installed (`import redrock`)
- ppxf installed (`import ppxf`)
- vorbin installed (`from vorbin.voronoi_2d_binning import voronoi_2d_binning`)
- astropy >= 5.0, numpy, scipy, matplotlib

For Gal mode additionally:
- FERRE compiled binary (`a.out`)
- RVS configuration file

### Python environment check

```python
import PyAPS
import redrock
import ppxf
from vorbin.voronoi_2d_binning import voronoi_2d_binning
print("PyAPS version:", PyAPS.__version__)
```

---

## 3. Input Files

### L1 stacked cubes

You need the two L1 stacked cube files produced by the WEAVE CPS pipeline,
one per spectrograph arm:

```
stackcube_<run_blue>.fit    ←  blue arm  (3800–5950 Å observed; CAMERA = BLUE, or GREEN in the green set-up)
stackcube_<run_red>.fit     ←  red arm   (5900–9280 Å observed; CAMERA = RED)
```

Both files must be present for standard processing. Single-arm processing is
not supported in IFU mode.

The number in `stackcube_<run>.fit` is a run number, not the observation block
(OB) ID. Take the arm from the header keyword `CAMERA` and the OB from the header
keyword `OBID` (both arms of a pair have the same `OBID`); do not work them out
from the file name. In the pairs checked (nights 2023 to 2025) the red arm had
the lower run number and the blue or green arm the higher one.
Give the blue (or green) file first in `--infiles`, as the examples below do.

### Calibration and catalogue files

```
CAL/    ←  photometric calibration, LSF files, sensitivity curves
CAT/    ←  WEAVE input catalogue (for coordinate and redshift priors)
```

Paths to these directories are set in the master pipeline config YAML file
(`pipeline_params.yaml`) and passed via `--caldir` and `--catdir`.

---

## 4. Directory Layout

The pipeline creates all outputs under the `L2/` tree. A typical run
for observation `YYYYMMDD`, output number `OBSNUM`, produces:

```
L2/YYYYMMDD/OBSNUM/
│
├── <headname>_targets.fits           ←  raw patch table (Stage 1 output)
├── <headname>_targets_mod.fits       ←  edited patch table (input to Stage 2)
│
├── <headname>_P0001_table.fits       ←  Voronoi table, patch 1
├── <headname>_P0001_BINSpectra.fits  ←  log-rebinned spectra, patch 1
├── <headname>_P0001_ppxf.fits        ←  pPXF results (if PPXF=True)
├── <headname>_P0001_emcee.fits       ←  EMIPPXF results (if EMIPPXF=True)
├── <headname>_P0001_ls.fits          ←  line strengths (if LS=True)
├── <headname>_P0001_APS.fits         ←  merged L2 product
│
├── <headname>_P0002_...              ←  same for patch 2 (second source)
│
├── figs_ExGal/                       ←  all ExGal diagnostic figures
│   ├── <headname>_P0001_snr_stages.png
│   ├── <headname>_P0001_prep_raw.png
│   ├── <headname>_P0001_prep_spatialbin.png
│   ├── <headname>_P0001_prep_voronoi.png
│   └── ...
│
├── figs_Gal/                         ←  all Gal diagnostic figures
│
├── scripts/                          ←  generated bash and slurm scripts
└── logs/                             ←  stdout / stderr from each stage
```

The `headname` is built from the two input file names:
`stackcube_<run_blue>__stackcube_<run_red>`.

---

## 5. Configuration Files

### IFU parameter JSON files

Each survey mode has a JSON config file that controls all pipeline parameters.
These live under `configs/ExGal_configs/` or `configs/Gal_configs/`:

```
configs/
├── ExGal_configs/
│   ├── LIFULR11.json       ←  LIFU low-resolution 1.1" fibre (main ExGal config)
│   ├── LIFUHR11.json       ←  LIFU high-resolution
│   ├── MIFULR12.json       ←  MIFU low-resolution 1.2" fibre
│   └── LSF-Config_*        ←  LSF template files (one per SSP library)
└── Gal_configs/
    ├── LIFULR11_GAL.json
    └── ...
```

The config file to use is determined automatically from the L1 file header
(instrument mode and fibre size) if `--IFU_params` is not provided.
It can always be overridden with `--IFU_params /path/to/config.json`.

### Master pipeline config

When running as part of the automated pipeline, a YAML file
(`pipeline_params.yaml`) holds paths and high-level switches. When running
standalone, all equivalent parameters are passed as command-line arguments.

---

## 6. Step 1 — Target Preparation and Segmentation

**How a LIFU field is segmented.** Three steps, all on with the shipped settings:

1. `seg2d` finds the objects by local contrast and by emission lines, from the fibres of the single exposures
   ([aps_ifu_contrast.md](aps_ifu_contrast.md)). An object is one patch; its knots are patches inside it.
2. Moving Gaia stars are masked before anything is sized ([aps_ifu_gaia.md](aps_ifu_gaia.md)).
3. `seg3d` looks on the sky that no patch covers for sources with two or more emission lines, and adds them as patches
   ([aps_ifu_seg3d_residual.md](aps_ifu_seg3d_residual.md)).

**Fields where this is not possible.** More than 10% of the field never observed (missing dither steps), an mIFU bundle, or
fibres that cannot be read: `seg2d` uses one SEP pass and ellipses, as in version 2.0, and `seg3d` is skipped. The log says so
(`INFO: seg2d: ...`, `INFO: seg3d: not searched ...`). With more than 10% missing, the SEP pass runs on the interpolated
white image and splits nothing (`aps_ifu_collapse.hole_fraction`, `interpolate_white`).

`aps_ifu_prepare.py` is the entry point for the full pipeline. It performs
source detection, aperture fitting, star masking, and Redrock classification
in a single run.

### What it does

1. Collapses the IFU cube to a white-light image (weighted sum over the wavelength ranges of the mode in `script_params.yaml`)
2. Runs 2D segmentation on the white-light image to detect all extended
   sources in the field
3. Fits an elliptical aperture to each detected source
4. Cross-matches with Gaia (optional) to identify foreground stars
5. Runs Redrock on the co-added spectrum of each aperture to measure
   redshift and classify the source
6. Writes the patch file — a FITS table with one row per source

### Running Stage 1

```bash
python aps_ifu_prepare.py \
    --infiles $PYAPS_DATA/L1/20240808/stackcube_3071431.fit \
              $PYAPS_DATA/L1/20240808/stackcube_3071430.fit \
    --headname stackcube_3071431__stackcube_3071430 \
    --outpath  $PYAPS_DATA/L2/20240808/11182/ \
    --IFU_config_dir <PYAPS_DIR>/configs/ExGal_configs/ \
    --IFU_params     <PYAPS_DIR>/configs/ExGal_configs/LIFULR11.json \
    --wlranges 3800.0,5950.0  5900.0,9280.0 \
    --arms_ratio 1.0,1.0 \
    --sens_corr True --mask_gaps True --safe_mask_gaps True \
    --tellurics True --join_arms True \
    --seg2d_white_src     APS \
    --seg2d_search_gaia   False \
    --seg2d_extract       True \
    --seg2d_exclude_ctarg True \
    --seg2d_mask_stars    False \
    --seg2d_star_mask     True \
    --seg2d_ext_thresh    None \
    --seg2d_minarea       None \
    --seg2d_deblend_nthresh 4 \
    --seg2d_radii_factor  8.0 \
    --seg3d               True \
    --class_patch         True \
    --class_templates     <PYAPS_DIR>/PyAPS_templates/templates_RR_PCA/ \
    --class_templates_ARC <PYAPS_DIR>/PyAPS_templates/templates_RR_ARC/ \
    --class_z_rad         2.5 \
    --caldir $PYAPS_DATA/CAL \
    --catdir $PYAPS_DATA/CAT
```

### Segmentation parameters explained

Every one is also a key of the settings files and of the script parameters file ([CONFIGURATION.md](CONFIGURATION.md), section
"IFU segmentation"). The options `--seg2d_ext_thresh`, `--seg2d_minarea`, `--seg2d_deblend_nthresh` and `--seg2d_radii_factor`
act only where the SEP pass with ellipses is used (see above); the local contrast sets its thresholds from the noise of the field.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `--seg2d_white_src` | str | `APS` | White-light image. `APS`: made by PyAPS from the calibrated spectra ([aps_ifu_seg2d_aps.md](aps_ifu_seg2d_aps.md)); the local contrast needs it. `weave`: the collapsed image of the L1 file, with ellipses. |
| `--seg2d_search_gaia` | bool | `False` | Cross-match with Gaia DR3 to identify stars. Requires internet access or a local Gaia catalogue. |
| `--seg2d_extract` | bool | `True` | Run source extraction. Set `False` for MIFU mode (single target, no surrounding field). |
| `--seg2d_exclude_ctarg` | bool | `True` | Exclude the central WEAVE catalogue target from extraction to avoid double-counting. |
| `--seg2d_mask_stars` | bool | `False` | Mask Gaia-identified stars. Only useful if `seg2d_search_gaia=True`. |
| `--seg2d_star_mask` | bool | `True` | Mask moving Gaia stars before the detection; a star on an extended object is left out of its spectra (`flag = 4` rows). Without a Gaia service no star is masked and the log warns. |
| `--seg2d_single_line_patches` | bool | `False` | A source that only one emission line shows is a patch. `False`: it is listed in `<head>_seg2d_candidates.fits`. |
| `--seg3d` | bool | `True` | Look for emission-line sources on the sky that no patch covers and add them as patches (`flag = 3`). |
| `--seg2d_ext_thresh` | float or `None` | `None` (all shipped `IFU_params` JSON configs) | Detection threshold in units of local RMS noise. Lower values detect fainter sources but increase false positives. **`None` auto-estimates it from the white-light image** -- see below. |
| `--seg2d_minarea` | int or `None` | `None` (all shipped `IFU_params` JSON configs) | Minimum source area in pixels. Sources smaller than this are rejected as noise peaks or cosmic rays. **`None` auto-estimates it from the white-light image** -- see below. |
| `--seg2d_deblend_nthresh` | int or `None` | `4` | Number of deblending sub-thresholds. Higher values separate close pairs more aggressively. `None` is accepted for consistency but simply resolves to the fixed default `4` -- **not** data-driven, deliberately (this parameter is left alone rather than auto-tuned). |
| `--seg2d_radii_factor` | float | `8.0` | Kron radius scale factor. Multiplied by the fitted Kron radius to define the aperture boundary. Larger values capture more outer flux at the cost of more contamination. |

> **MIFU mode:** an mIFU bundle is one patch. The MIFU settings files (`MIFU*.json`) set `seg2d_extract` and
> `seg2d_exclude_ctarg` to `False`; the patch is the ellipse through the corners of the cube and is classified and
> analysed like a LIFU patch. To segment mIFU cubes, change the two keys in those files.

#### `None` -> auto-estimated ext_thresh/minarea (data-driven, not guessed)

**This is the shipped default** in every `configs/ExGal_configs/*.json` file
(`"seg2d_ext_thresh": "None"`, `"seg2d_minarea": "None"`) as of this writing
-- replacing a previous fixed default of `minarea=300`, found on real WEAVE
data to be badly miscalibrated: it detected only 3 objects on a field where
the auto-estimated value detected 51, on the identical image. `minarea=300`
requires ~75 sq.arcsec of connected area at 0.5"/pix, far larger than any
compact source's real footprint -- it was simply too large a guess, not a
principled choice.

When either parameter resolves to `None` (from the CLI, or from
`IFU_params` JSON -- see [Per-survey configuration via
JSON](#per-survey-configuration-via-json)), `ifu_seg2d` calls
`aps_ifu_seg3d.estimate_seg2d_params()` on the white-light image before
running sep (on the APS image of a field without holes the threshold is 2.5):

0. **Sky and noise** (since 2026-11-06, [aps_ifu_seg2d_robust.md](aps_ifu_seg2d_robust.md)): every step below, and the final extraction, uses one robust sky: iterative 3-sigma clipping of the finite pixels (level and noise), a constant sky for a sparse fibre-footprint image, a `sep.Background` mesh built from the surviving pixels for a well populated one. Plain `sep.Background` was biased by very bright sources (OB 26133) and put the threshold 0.37 sigma above the true sky.
1. **minarea** is derived from the image's OWN PSF size: a permissive
   first sep pass finds the most compact, round, well-detected sources in
   the field, measures their FWHM (standard `2.3548*sqrt(a*b)` second-
   moment convention), and sets `minarea` to the pixel area of a disk that
   wide -- a source narrower than one full PSF-width is not a resolved
   real detection. On a white-light image made of single-fibre footprints
   (LIFU: ~544 footprints of ~22 px) that "PSF" is one footprint, so
   `minarea` is never below **half a footprint** (11 px) there.
2. **ext_thresh** is calibrated empirically at that minarea: sep is run on
   both the background-subtracted image and its sign-flipped negative at a
   grid of trial thresholds (1.0 ... 8.0), and the smallest (most
   complete/permissive) threshold whose purity (`1 - n_neg/n_pos`) clears
   0.9 **and** that leaves at least 3 more positive than negative detections
   is chosen. If no threshold is
   accepted the calibration is reported as FAILED (a WARNING, the largest
   threshold is used, `calibration_ok: false` in the summary).

On the field this section was first validated on, the calibration
recommended `ext_thresh=2.5` (purity=0.911). Both
measurements, the robust sky, the full purity table, a `SEG2D_SUMMARY {...}`
line and `<headname>_seg2d_summary.json` are produced whenever
auto-estimation runs, so every value used is traceable, not silent.

To go back to a fixed value for a specific survey, set that key to an
explicit number (e.g. `"seg2d_minarea": "50"`) in its `IFU_params` JSON
instead of `"None"`.

### Redshift classification parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `--class_patch` | bool | `True` | Run Redrock on each aperture. Set `False` only if you have reliable external redshifts and want to skip Redrock entirely. |
| `--class_templates` | str | — | Path to Redrock PCA template directory. |
| `--class_templates_ARC` | str | — | Path to Redrock archetype template directory. Used for the fine-fitting fallback after PCA classification. |
| `--class_z_rad` | float | `2.5` | Search radius in arcsec for a catalogue redshift prior. A prior within this radius seeds the Redrock fit. |
| `--class_ntop` | int | `3` | Number of top Redrock solutions to store per source. |

### Spectral processing flags

These flags apply identically to Stage 1 and both Stage 2 runs. They must
be consistent across all three stages.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `--wlranges` | list | `None` | Wavelength ranges per arm as `lmin,lmax` pairs. Example: `3800.0,5950.0 5900.0,9280.0`. `None` uses the full arm coverage. |
| `--arms_ratio` | str | `1.0,1.0` | Flux scale factors for blue and red arms. Adjust if the arms are not on the same flux scale after sky subtraction. |
| `--sens_corr` | bool | `True` | Apply sensitivity correction from calibration files. |
| `--mask_gaps` | bool | `True` | Mask the inter-arm gap (5900–5950 Å). Strongly recommended — always use `True`. |
| `--safe_mask_gaps` | bool | `True` | Apply a conservative buffer around the gap mask edges. |
| `--tellurics` | bool | `True` | Apply telluric absorption correction. |
| `--vacuum` | bool | `False` | Convert wavelengths from air to vacuum. Default is air wavelengths. |
| `--fill_gap` | bool | `False` | Interpolate across the inter-arm gap. Not recommended unless specifically required. |
| `--join_arms` | bool | `True` | Stitch blue and red arms into a single spectrum. Required for IFU mode — always `True`. |

### Per-survey configuration via JSON

All segmentation and classification parameters can alternatively be specified
in the IFU_params JSON config file so that each survey has its own tuned
values without needing to change the command line:

```json
{
    "seg2d_white_src"        : "APS",
    "seg2d_search_gaia"      : "False",
    "seg2d_extract"          : "True",
    "seg2d_exclude_ctarg"    : "True",
    "seg2d_mask_stars"       : "False",
    "seg2d_star_mask"        : "True",
    "seg2d_single_line_patches" : "False",
    "seg2d_ext_thresh"       : "None",
    "seg2d_minarea"          : "None",
    "seg2d_deblend_nthresh"  : "4",
    "seg2d_radii_factor"     : "8.0",
    "seg3d"                  : "True",
    "class_patch"            : "True",
    "class_z_rad"            : "2.5"
}
```

`seg2d` itself is a key of the script parameters file only. A settings file or script parameters file that still has keys of an
earlier version works: they are named in the log and ignored ([CONFIGURATION.md](CONFIGURATION.md), "Settings removed in 2.1").

Priority order: **CLI argument > IFU_params JSON > hardcoded default**.

### Output of Stage 1

```
<headname>_targets.fits
```

A FITS binary table with one row per detected source. Key columns:

| Column | Format | Description |
|---|---|---|
| `id` | int | Source ID within this field |
| `RA_icrs` | float | Right ascension (degrees, ICRS) |
| `DEC_icrs` | float | Declination (degrees, ICRS) |
| `A_world` | float | FULL major-axis length of the aperture ellipse (degrees), i.e. a diameter, not a semi-axis |
| `B_world` | float | FULL minor-axis length of the aperture ellipse (degrees) |
| `angle` | float | Position angle (degrees east of north) |
| `type` | str | `T` = target, `C` = central WEAVE object, `M` = mask region |
| `Z` | float array | Redshift (array of top N solutions) |
| `ZERR` | float array | Redshift uncertainty |
| `ZWARN` | int array | Redrock warning bitmask |

**Aperture convention.** `A_world` and `B_world` are the *full* axis lengths of the extraction ellipse (the `width` and `height` of `regions.EllipseSkyRegion`), not semi-axes. A row with `A_world*3600 = 10` and `B_world*3600 = 6` extracts spaxels up to 5 arcsec from the centre along the major axis and 3 arcsec along the minor axis. Every producer (SEP sources, Gaia mask rows, the full-field row) and consumer (ExGal, Gal, `area`/`mask_areas` selection, cube preview) uses this one meaning; `aps_utils.aperture_sky_region` builds the region. Two parameters keep a historical name but follow the same rule: `make_patch_array(a_arcsec, b_arcsec)` takes full axis lengths, and `seg3d_merge_aperture_arcsec` (default 2.0) is the merged-target aperture diameter, so the default extracts within 1.0 arcsec of the target.
| `CLASS` | str array | Classification: `GALAXY`, `QSO`, `STAR`, `WD` |
| `SUBCLASS` | str array | Redrock sub-classification |

### Sky-subtraction quality flag

A stacked cube has no sky fibres, so the preparation stage reads the single exposures named in its
`PROV####` header cards and looks at their sky fibres (`aps_ifu_skyqc`). Per exposure and arm, in units of
the typical single-pixel error: `level` (median sky-fibre flux) and `spread` (half the 16-84 % range), and
`objneg` (fraction of object fibres with negative median flux).

| State | Rule |
|---|---|
| `failed` | `level < -1`, or `spread > 2` with more than half of the object fibres negative (over-subtracted); or `level > 1` with `spread <= 2` (under-subtracted) |
| `suspect` | `spread > 2` only: the sky fibres disagree, for instance because some fall on stars or nebulosity |
| `ok` | neither |
| `unknown` | no provenance, files missing, or fewer than 5 live sky fibres |

The limits come from the sky fibres of 2026 observations: low-resolution exposures have a spread below
1 in most cases and above 3 when something is wrong; a blank field has many negative object fibres with a small
spread, so that fraction is not used alone. Over 2026: of 266 low-resolution observations 13 have a failed
exposure and 5 are suspect; of 59 high-resolution ones none fails and 19 are suspect. The result is a flag only: a `SKYQC` line, a warning, and
`<head>_skyqc.json`. Nothing is removed or changed, and the stage does not stop.

The flag travels with the products in the header card `APSSKYQC` (`ok`, `suspect`, `failed`, `unknown`): in the
table header of `<head>_targets.fits`, `<head>_targets_mod.fits`, and in the
primary header of the IFU L2 files (`aps_L2merge`, which reads `<head>_skyqc.json` in the output folder). No card
means the check did not run.

### Emission-line sources outside the patches (seg3d)

After `seg2d`, `seg3d` searches the fibre spectra of the single exposures on the sky that no patch covers. A source needs two or
more emission lines at one place, each seen in more than one exposure; no line list or redshift is used. It is made to be
believed, not to be complete, and most fields give nothing. Method, controls and measured reliability:
[aps_ifu_seg3d_residual.md](aps_ifu_seg3d_residual.md).

- Each source becomes a patch: a `type = 'T'` row with `flag = 3`, the smallest ellipse round its pixels; the pixels themselves are
  in the patch map with `RULE = seg3d` and, in `PARENT`, the object whose faint light it lies in. It is classified and analysed as
  every other patch. A source that belongs to a galaxy (the galaxy shows one of its lines) is no patch: the galaxy stays one patch.
- `<headname>_seg3d_residual.fits` lists the sources with their lines and the numbers of the controls of the field.
- LIFU fields with full dithering only (three exposures or more, at most 10% of the field never observed). Otherwise the log says
  `INFO: seg3d: not searched`. A failure of the search is a warning; the patches of `seg2d` stay.
- `seg3d: "False"` switches it off.

**The `flag` column** says where a row comes from: `3.0` a source of `seg3d`, `4.0` a star mask (`type = 'M'`,
[aps_ifu_gaia.md](aps_ifu_gaia.md)), else `0.0`. The extraction flags of `sep` are in the log only.

The search on the binned cube of version 2.0 (`aps_ifu_seg3d.py`) is replaced. It remains in the code, switched off
(`aps_ifu_prepare.CUBE_SEG3D`), and has no setting.

---

## 7. Step 2 — Source Classification and Redshift Measurement

Classification is performed inside Stage 1 by Redrock. Understanding the
output and knowing when to intervene is important before proceeding to Stage 2.

As of v1.9, Redrock fits the collapsed patch spectrum's real, flux-weighted
per-spaxel LSF by default (`ifu_class`'s own `spaxel_weighted_lsf=True`
default) rather than an arbitrary single spaxel's own curve — see
[Section 12](#12-configuration-parameter-reference)'s "Spaxel-weighted LSF"
entry for the mechanism this shares with the ExGal/Gal fitting stages.

### Redshift warning flags

Redrock returns a bitmask `ZWARN` for each solution:

| ZWARN | Meaning | Recommended action |
|---|---|---|
| `0` | Clean fit — no issues | Use as-is |
| `4` | Small ΔChi² — top two solutions are close | Inspect the RR plot |
| `8` | Low SNR — fit may be unreliable | Treat with caution |
| `64` | Negative template coefficients | May indicate contamination |
| `256` | Low ΔChi² between galaxy and star templates | Review classification |

Sources with `ZWARN > 0` are still processed by default. The archetype
fine-fitting fallback inside the pipeline will attempt to improve them, but
manual inspection is advisable for important targets.

### Classification priority

When a field contains multiple sources, processing priority follows:

```
GALAXY  >  QSO  >  STAR  >  WD
```

### Inspecting Redrock fits

For any target with a suspicious redshift or `ZWARN > 0`, inspect the
Redrock diagnostic plot saved by Stage 1 in `figs_ExGal/`:

```
figs_ExGal/RR_<TARGID>_<CNAME>_<APS_ID>.png
```

The plot shows the observed spectrum (black), the best-fit Redrock model
(coloured by rank — red for rank 0, orange for rank 1, purple for rank 2),
and the IVAR spectrum below each panel. A good fit will track the absorption
or emission features in the data. Check that IVAR is non-zero across the key
spectral features.

### Inspecting and editing the patch file

Always inspect the patch file before running Stage 2. A quick Python check:

```python
from astropy.table import Table

t = Table.read("<PYAPS_DATA>/L2/20240808/11182/"
               "stackcube_3071431__stackcube_3071430_targets.fits")

for row in t:
    z_val  = row["Z"][0]  if hasattr(row["Z"],  "__len__") else row["Z"]
    zw_val = row["ZWARN"][0] if hasattr(row["ZWARN"], "__len__") else row["ZWARN"]
    cl_val = row["CLASS"][0].strip() if hasattr(row["CLASS"], "__len__") else row["CLASS"]
    print("id=%d  type=%s  CLASS=%s  Z=%.5f  ZWARN=%d" % (
        row["id"], row["type"].strip(), cl_val, z_val, zw_val))
```

To correct misclassifications or wrong redshifts use `aps_ifu_tools`:

```python
from PyAPS.aps_ifu_tools import (
    explore_patch_table, inspect_row,
    set_redshift, set_class, set_type,
    add_mask_region, remove_row, save_patch_table,
)

headname = "stackcube_3071431__stackcube_3071430"
outpath  = "<PYAPS_DATA>/L2/20240808/11182/"

# Load and summarise all rows
data  = explore_patch_table(headname, outpath)
table = data["table"]

# Inspect one row in detail
inspect_row(table, row_id=1)

# Fix a wrong redshift
set_redshift(table, row_id=1, z=0.0923, zerr=0.0001)

# Fix a wrong classification
set_class(table, row_id=2, class_str="GALAXY")

# Mark a contaminating star as a mask region so it is excluded
# from the apertures of neighbouring sources
set_type(table, row_id=3, type_str="M")

# Add a new mask region not found by segmentation
add_mask_region(table, ra=185.201, dec=58.094,
                a_arcsec=5.0, b_arcsec=5.0, angle=0.0)

# Remove a spurious detection entirely
remove_row(table, row_id=4)

# Always save to the _mod file — keeps the original _targets.fits intact
save_patch_table(table,
    outpath + headname + "_targets_mod.fits")
```

Available editing functions summary:

| Function | Description |
|---|---|
| `explore_patch_table(headname, outpath)` | Load and print a summary of all rows |
| `inspect_row(table, row_id)` | Print detailed information for one row |
| `set_redshift(table, row_id, z, zerr)` | Override the redshift for one source |
| `set_class(table, row_id, class_str)` | Override the classification |
| `set_type(table, row_id, type_str)` | Change type: `T`, `C`, or `M` |
| `add_mask_region(table, ra, dec, a, b, angle)` | Add a new mask aperture |
| `remove_row(table, row_id)` | Remove a source entirely |
| `save_patch_table(table, path)` | Write the modified table to disk |

> **Important:** Stage 2 always reads `<headname>_targets_mod.fits`. Stage 1 always writes it (a copy of
> `_targets.fits` when no row had to be split by class).

### Failed patches and failed preparations

* A patch whose redshift could not be measured keeps its row. Its first `CLASS` is `NOSPECTRA` (no usable spectrum
  in the aperture) or `RRFAILED` (redrock or the reading of the spectra failed), `Z` is NaN, and
  `<headname>_patch_status.json` gives the reason. ExGal and Gal skip it. Such rows come last when the table is
  renumbered.
* The central target is excluded (`seg2d_exclude_ctarg`) only when at least one extracted target has a class and a
  redshift.
* Preparation exits with an error when no patch has a class and a redshift.
* A preparation run (no `--patch_file`) first removes `_targets.fits`, `_targets_mod.fits` and
  `_patch_status.json` of an earlier run, and the generated scripts do the same at submission. Keep a copy of a
  hand-edited `_targets_mod.fits` before running Stage 1 again.
* `IFU_ExGal` / `IFU_Gal` exit with an error when they attempted patches and wrote no product, or when no patch of
  the table has a class and a redshift. A stage whose classes are all in the other stage ends successfully.

---

## 8. Step 3 — The Patch File

The patch file is the central data structure connecting Stage 1 to Stages
2a and 2b. Each row defines one **patch** — a spatial aperture that the
analysis module will process as a self-contained target.

### Row types

| `type` | Processed by | Description |
|---|---|---|
| `T` | ExGal or Gal (depending on CLASS) | Main target |
| `C` | ExGal or Gal | Central WEAVE catalogue object, treated as a target |
| `M` | Neither — used to mask neighbours | Excluded from all surrounding patches |

### Single-source field example

A single isolated galaxy in a LIFU pointing:

```
id  type  CLASS    Z       ZERR    A_world   B_world
 1   T     GALAXY  0.0923  0.0001  0.02822   0.01312
```

This produces one ExGal patch: `<headname>_P0001`.

### Multi-source cluster field example

```
id  type  CLASS    Z       ZERR    A_world   B_world
 1   T     GALAXY  0.0923  0.0001  0.02822   0.01312   →  ExGal P0001
 2   T     GALAXY  0.0941  0.0001  0.01100   0.00880   →  ExGal P0002
 3   T     STAR    0.0000  0.0000  0.00250   0.00250   →  Gal   P0003
 4   M     —       —       —       0.00500   0.00500   →  mask only
```

The ExGal worker processes patches P0001 and P0002. The Gal worker processes
P0003. Row 4 is a mask and is not processed by either.

### Patch naming convention

```
<headname>_P<NNNN>
```

where `NNNN` is the zero-padded `id` from the patch table. All output files
for that source use this as their root name.

### Health check before running Stage 2

```python
from PyAPS.aps_ifu_utils import test_patch_table, load_and_split_patch_file

wp_table, ctarg_excluded = load_and_split_patch_file(
    "<PYAPS_DATA>/L2/20240808/11182/stackcube_..._targets_mod.fits")

# Validation — prints warnings for any detected issues
test_patch_table(wp_table, mode="ExGal")

print("Target rows:", len(wp_table[wp_table["type"] == "T"]))
print("Mask rows:",   len(wp_table[wp_table["type"] == "M"]))
```

---

## 9. Step 4 — Running ExGal Analysis

`aps_ExGal_worker.py` processes all `GALAXY` and `QSO` rows in the patch
file. For each patch it:

1. Extracts all fibres within the patch aperture from the L1 cube
2. Applies an adaptive MIN_SNR cut to remove bad spaxels (dead fibres, artifacts)
3. Optionally applies a surface brightness filter to remove low-flux outer spaxels
4. Runs optional spatial pre-binning (square bins before Voronoi)
5. Runs Voronoi tessellation to reach the target SNR per bin
6. Log-rebins spectra for pPXF
7. Optionally runs pPXF, EMIPPXF, and line strength modules
8. Merges all outputs into a single L2 FITS file

### Minimal run — preparation only

Run this first to check the spatial binning and Voronoi quality before
committing to the full fitting run (which can take hours per field):

```bash
python aps_ExGal_worker.py \
    --infiles $PYAPS_DATA/L1/20240808/stackcube_3071431.fit \
              $PYAPS_DATA/L1/20240808/stackcube_3071430.fit \
    --headname stackcube_3071431__stackcube_3071430 \
    --outpath  $PYAPS_DATA/L2/20240808/11182/ \
    --patch_file $PYAPS_DATA/L2/20240808/11182/stackcube_3071431__stackcube_3071430_targets_mod.fits \
    --IFU_config_dir  <PYAPS_DIR>/configs/ExGal_configs/ \
    --ExGal_templates <PYAPS_DIR>/PyAPS_templates/templates_ExGal/ \
    --IFU_params      <PYAPS_DIR>/configs/ExGal_configs/LIFULR11.json \
    --PPXF False --EMIPPXF False --LS False \
    --wlranges 3800.0,5950.0 5900.0,9280.0 \
    --arms_ratio 1.0,1.0 \
    --sens_corr True --mask_gaps True --safe_mask_gaps True \
    --tellurics True --join_arms True \
    --caldir $PYAPS_DATA/CAL --catdir $PYAPS_DATA/CAT
```

Inspect the diagnostic plots in `figs_ExGal/` before proceeding to the full run.

### Full ExGal run

```bash
python aps_ExGal_worker.py \
    --infiles $PYAPS_DATA/L1/20240808/stackcube_3071431.fit \
              $PYAPS_DATA/L1/20240808/stackcube_3071430.fit \
    --headname stackcube_3071431__stackcube_3071430 \
    --outpath  $PYAPS_DATA/L2/20240808/11182/ \
    --patch_file $PYAPS_DATA/L2/20240808/11182/stackcube_3071431__stackcube_3071430_targets_mod.fits \
    --IFU_config_dir  <PYAPS_DIR>/configs/ExGal_configs/ \
    --ExGal_templates <PYAPS_DIR>/PyAPS_templates/templates_ExGal/ \
    --IFU_params      <PYAPS_DIR>/configs/ExGal_configs/LIFULR11.json \
    --PPXF True --EMIPPXF True --LS True \
    --mp_ExGal 6 \
    --wlranges 3800.0,5950.0 5900.0,9280.0 \
    --arms_ratio 1.0,1.0 \
    --sens_corr True --mask_gaps True --safe_mask_gaps True \
    --tellurics True --join_arms True \
    --caldir $PYAPS_DATA/CAL --catdir $PYAPS_DATA/CAT
```

### Single-target debug mode

Process one specific source by injecting the aperture directly without a
patch file. This is the fastest way to test a particular galaxy:

```bash
python aps_ExGal_worker.py \
    --infiles $PYAPS_DATA/L1/20240808/stackcube_3071431.fit \
              $PYAPS_DATA/L1/20240808/stackcube_3071430.fit \
    --headname stackcube_3071431__stackcube_3071430 \
    --outpath  $PYAPS_DATA/L2/20240808/11182/ \
    --IFU_config_dir  <PYAPS_DIR>/configs/ExGal_configs/ \
    --ExGal_templates <PYAPS_DIR>/PyAPS_templates/templates_ExGal/ \
    --IFU_params      <PYAPS_DIR>/configs/ExGal_configs/LIFULR11.json \
    --patch_array "1,185.198164,58.092634,101.52,47.25,0.0923,0.0001,GALAXY" \
    --PPXF True --EMIPPXF True --LS False \
    --wlranges 3800.0,5950.0 5900.0,9280.0 \
    --arms_ratio 1.0,1.0 \
    --sens_corr True --mask_gaps True --safe_mask_gaps True \
    --tellurics True --join_arms True \
    --caldir $PYAPS_DATA/CAL --catdir $PYAPS_DATA/CAT
```

The `--patch_array` format is fixed-order, comma-separated:

```
"id,RA_deg,Dec_deg,A_arcsec,B_arcsec,Z,ZERR,CLASS"
```

> `--patch_array` and `--patch_file` are mutually exclusive.

### Equivalent Python API call

For scripting or notebook use you can call the module directly:

```python
from PyAPS.aps_ifu_exgal import ifu_ExGal, make_patch_array

patch = make_patch_array(
    row_id    = 1,
    ra        = 185.198164,
    dec       = 58.092634,
    a_arcsec  = 101.52,
    b_arcsec  = 47.25,
    z         = 0.0923,
    zerr      = 0.0001,
    class_str = "GALAXY",
)

ifu_ExGal(
    infiles         = ["<PYAPS_DATA>/L1/20240808/stackcube_3071431.fit",
                       "<PYAPS_DATA>/L1/20240808/stackcube_3071430.fit"],
    headname        = "stackcube_3071431__stackcube_3071430",
    outpath         = "<PYAPS_DATA>/L2/20240808/11182/",
    IFU_config_dir  = "<PYAPS_DIR>/configs/ExGal_configs/",
    ExGal_templates = "<PYAPS_DIR>/PyAPS_templates/templates_ExGal/",
    IFU_params      = "<PYAPS_DIR>/configs/ExGal_configs/LIFULR11.json",
    patch_array     = patch,
    PPXF=True, EMIPPXF=True, LS=False,
    nthreads        = 6,
    wlranges        = [[3800.0, 5950.0], [5900.0, 9280.0]],
    arms_ratio      = [1.0, 1.0],
    sens_corr=True, mask_gaps=True, safe_mask_gaps=True,
    tellurics=True, join_arms=True,
    caldir="<PYAPS_DATA>/CAL", catdir="<PYAPS_DATA>/CAT",
)
```

### pPXF wavelength window — how it adapts with redshift

The pipeline automatically determines the rest-frame fitting window. The
config values `LMIN_PPXF` and `LMAX_PPXF` define the preferred low-redshift
optical window. Above a threshold redshift (z ~ 0.55 for the default config)
the window adapts to whatever is available given the observed wavelength range
and template library coverage:

| Redshift | pPXF window behaviour |
|---|---|
| `z < 0.55` | Fixed: `LMIN_PPXF` – `LMAX_PPXF` from config (e.g. 3000–6000 Å rest) |
| `0.55 ≤ z < 1.0` | Adaptive, blue edge clamped near Ca H&K while it is observable |
| `1.0 ≤ z < 2.0` | Adaptive, full intersection of WEAVE coverage and template library |
| `z > 2.0` | Lyα forest floor applied (lmin ≥ 1266 Å rest) |
| `z > 4.5` | Window < 500 Å — pPXF and LS skipped, warning printed |

The window used for each target is always printed:
```
pPXF window:  3000 – 5750 Å rest  (z=0.6000  window=2750 Å)
EMI  window:  2375 – 5800 Å rest  (z=0.6000  window=3425 Å)
```

---

## 10. Step 5 — Running Gal Analysis

`aps_Gal_worker.py` processes all `STAR` rows in the patch file using
FERRE stellar atmosphere models and optionally the RVS radial velocity module.

### Key differences from ExGal

| Aspect | ExGal | Gal |
|---|---|---|
| Processes | `GALAXY`, `QSO` | `STAR` |
| Wavelength scale | Log-rebinned for pPXF | Linear for FERRE / RVS |
| Arms | Configurable join | Always joined |
| Flux / SB filter | Yes — removes low-SB outskirts | No |
| MIN_SNR ceiling | 1.5 (gentle — protects emission-line spaxels) | 3.0 (stellar continuum always present) |
| Spatial bin size | Typically 1.0–2.0 arcsec | Typically 3.0–5.0 arcsec |
| Target SNR | Typically 20–30 | Typically 50–80 |

### Running Stage 2b

```bash
python aps_Gal_worker.py \
    --infiles $PYAPS_DATA/L1/20240808/stackcube_3071431.fit \
              $PYAPS_DATA/L1/20240808/stackcube_3071430.fit \
    --headname stackcube_3071431__stackcube_3071430 \
    --outpath  $PYAPS_DATA/L2/20240808/11182/ \
    --patch_file $PYAPS_DATA/L2/20240808/11182/stackcube_3071431__stackcube_3071430_targets_mod.fits \
    --IFU_config_dir <PYAPS_DIR>/configs/Gal_configs/ \
    --IFU_params     <PYAPS_DIR>/configs/Gal_configs/LIFULR11_GAL.json \
    --ferre_exe       <FERRE_DIR>/src/ferre.x \
    --ferre_templates <PYAPS_DIR>/PyAPS_templates/templates_FERRE/ \
    --rvs_config      <PYAPS_DIR>/configs/Gal_configs/rvs_config.yaml \
    --wlranges 3800.0,5950.0 5900.0,9280.0 \
    --arms_ratio 1.0,1.0 \
    --sens_corr True --mask_gaps True --safe_mask_gaps True \
    --tellurics True --join_arms True \
    --caldir $PYAPS_DATA/CAL --catdir $PYAPS_DATA/CAT
```

### Choosing Gal binning parameters

For stellar kinematics where spatial resolution is less important than
S/N quality per bin, use larger spatial pre-bins and higher Voronoi target:

```json
"SPBIN_SIZE_GAL"   : 3.0,
"TARGET_SNR_GAL"   : 50.0,
"MIN_SNR_GAL"      : null
```

This typically gives 50–100 Voronoi bins from a standard LIFU field.
For very few, high-quality annular-like bins use `SPBIN_SIZE_GAL=5.0`
and `TARGET_SNR_GAL=80.0` to get 10–30 bins.

---

## 11. Running as Part of the Full Pipeline

When running through the automated WEAVE pipeline (KIKO / SLURM), the three
stages are generated as separate bash scripts and submitted as a SLURM job
chain. Stage 1 must complete before Stages 2a and 2b start; 2a and 2b run
in parallel with each other:

```bash
jid_PR    = sbatch IFU_Prepare.sh
jid_ExGal = sbatch --dependency=afterany:$jid_PR  IFU_ExGal.sh
jid_Gal   = sbatch --dependency=afterany:$jid_PR  IFU_Gal.sh
```

The script generator in `aps_runner.py::ifu_scriptGEN` produces all three
scripts automatically. You do not need to write them by hand. The generated
scripts are saved under `scripts/` and logs under `logs/` within the output
directory.

To generate and optionally submit scripts for a specific observation:

```python
from PyAPS.aps_runner import ifu_scriptGEN

ifu_scriptGEN(
    infiles  = ["<PYAPS_DATA>/L1/20240808/stackcube_3071431.fit",
                "<PYAPS_DATA>/L1/20240808/stackcube_3071430.fit"],
    headname = "stackcube_3071431__stackcube_3071430",
    outpath  = "<PYAPS_DATA>/L2/20240808/11182/",
    conf     = pipeline_conf,    # loaded from pipeline_params.yaml
    mp       = [1, 6, 4],        # [prepare_threads, ExGal_threads, Gal_threads]
    submit   = True,             # submit to SLURM immediately
)
```

---

## 12. Configuration Parameter Reference

### Spatial binning (ExGal)

| Key | Type | Default | Description |
|---|---|---|---|
| `SPBIN_SIZE_EXGAL` | float | `1.0` | Spatial bin side length in arcsec. Set to `-1` to skip spatial pre-binning. |
| `SB_FILTER` | int | `1` | Surface brightness filter: `1` = enabled, `0` = disabled. |
| `SB_FILTER_MODE` | str | `percentile` | Filter method: `percentile`, `transition`, `safe`, or `none`. |
| `SB_FILTER_PERCENT` | float | `10` | For `percentile` mode: remove the lowest N% of spaxels by flux. |
| `SB_FILTER_MIN_FRAC` | float | `0.01` | Safety floor: always keep at least this fraction of spaxels. |
| `SB_FILTER_SNR_MIN` | float | `3.0` | For `transition` / `safe` mode: target SNR for the transition zone. |
| `SB_FILTER_DELTA` | float | `2.0` | Width of the SNR transition zone. |
| `SB_FILTER_MIN_SPAXELS` | int | `10` | Minimum spaxels required in transition zone before falling back. |

### Spatial binning (Gal)

| Key | Type | Default | Description |
|---|---|---|---|
| `SPBIN_SIZE_GAL` | float | `3.0` | Spatial bin side length in arcsec for Gal mode. |
| `VORONOI_GAL` | int | `1` | Voronoi tessellation: `1` = enabled, `0` = treat each spatial bin as its own bin. |
| `TARGET_SNR_GAL` | float | `50.0` | Target SNR per Voronoi bin for Gal mode. |
| `MIN_SNR_GAL` | float/null | `null` | Minimum SNR per spaxel for Gal mode. `null` = adaptive. |

### Voronoi tessellation

| Key | Type | Default | Description |
|---|---|---|---|
| `VORONOI` | int | `1` | `1` = Voronoi tessellation, `0` = treat each spatial bin as its own Voronoi bin. |
| `TARGET_SNR` | float/str | `"None"` | Target SNR per bin. `"None"` = auto-derive from the 90th percentile of the spatial-bin SNR distribution, rounded to the nearest value in [7.5, 15, 20, 30]. The S/N allows for shared fibres. |
| `COVAR_VOR` | float | `0.0` | Spatial noise covariance correction (Garcia-Benito et al. 2015). `0.0` disables. |

### Adaptive MIN_SNR

| Key | Type | Default | Description |
|---|---|---|---|
| `MIN_SNR` | float/null | `null` | Minimum SNR threshold. `null` = adaptive from data. Float = fixed override. |
| `MIN_SNR_METHOD` | str | `percentile` | Method: `percentile`, `sigma_clip`, or `snr_gap`. |
| `MIN_SNR_PERCENTILE` | float | `2` | For `percentile` method: bottom N% to cut. Keep low (1–5) to protect faint targets. |
| `MIN_SNR_FLOOR` | float | `0.1` | Hard minimum: threshold never set below this. Protects emission-line-only targets. |
| `MIN_SNR_CEILING` | float | `1.5` | Hard maximum: threshold never set above this (ExGal). Prevents aggressive cutting of faint galaxies. |

### Spaxel-weighted LSF

| Key | Type | Default | Description |
|---|---|---|---|
| `SPAXEL_WEIGHTED_LSF` | int | `1` | Per-bin resolution instead of one flat global LSF/FWHM curve for the whole patch — **default on as of v1.9**. `0` falls back to pre-v1.9 behaviour. Read by both `ifu_ExGal_prepare` and `ifu_Gal_prepare`. See `aps_ifu_ExGal.md`'s [Section 11](aps_ifu_ExGal.md#11-spaxel-weighted-lsf-and-resolution-buckets) for the full mechanism ("buckets" and all). |
| `LSF_N_BUCKETS` | int | `6` | Cap on how many distinct resolution "buckets" template preparation computes per patch, regardless of bin count. |

Classification (`ifu_class`, Section 7 above) is separate: it isn't driven by this JSON config, but its own `spaxel_weighted_lsf` Python parameter also **defaults to `True` as of v1.9** — the collapsed redshift-fit spectrum gets a real flux-weighted patch-average LSF instead of silently inheriting whichever spaxel happened to be first in the collapsed list.

### pPXF wavelength window

| Key | Type | Default | Description |
|---|---|---|---|
| `LMIN_PPXF` | float | `3000.0` | Preferred rest-frame blue limit for pPXF at low-z (Å). |
| `LMAX_PPXF` | float | `6000.0` | Preferred rest-frame red limit for pPXF at low-z (Å). |
| `LMIN_EMI` | float | `2000.0` | Preferred rest-frame blue limit for EMIPPXF at low-z (Å). |
| `LMAX_EMI` | float | `8600.0` | Preferred rest-frame red limit for EMIPPXF at low-z (Å). |
| `PPXF_LIB_LMIN` | float | `1200.0` | Hard blue limit of your stellar template library (Å rest). |
| `PPXF_LIB_LMAX` | float | `10000.0` | Hard red limit of your stellar template library (Å rest). |

### pPXF penalisation of the stellar kinematics (`BIAS_PPXF`)

| Key | Type | Default | Description |
|---|---|---|---|
| `BIAS_PPXF` | float >= 0, or `"None"` | absent = `"None"` | The `bias` keyword of the pPXF fit of the stellar kinematics (IFU_ExGal and MOS_ExGal, `IFUExGalPPXF` / `MOSExGalPPXF`). pPXF penalises the Gauss-Hermite moments h3, h4 ... towards zero, and `bias` sets how strongly (Cappellari & Emsellem 2004, section 3.4). Absent, `null` or `"None"` = pPXF's own default, exactly what PyAPS always used, so existing configs give identical results. A smaller number lets h3 and h4 vary (and become noisier), a larger one flattens them to zero, `0` switches the penalisation off. |

A user calibrated this on WEAVE data (2026-11-25, J. Falcon): with pPXF's default, the h3 and h4 maps came out extremely flat (all zero), and `BIAS_PPXF` of about 0.2 - 0.3 worked better. That is a starting point to test on your own data, not a validated default, so the shipped configs do not set it. Example: `"BIAS_PPXF": 0.25`. A value that is not a number >= 0 stops the run at the start with a clear message. When set, the value is also written to the header of `<head>_ppxf.fits` (`PPXF_BIA`), and the run prints it. The Monte-Carlo error simulations of the same fit keep `bias=0`, as before; the emission-line fits (EMIPPXF) have their own regularisation and are not affected.

### Full example config (LIFULR11.json, key parameters)

```json
{
    "PIXELSIZE"              : 0.0,
    "VORONOI"                : 1,
    "TARGET_SNR"             : "None",
    "COVAR_VOR"              : 0.0,
    "SPAXEL_WEIGHTED_LSF"    : 1,
    "LSF_N_BUCKETS"          : 6,
    "MIN_SNR"                : null,
    "MIN_SNR_METHOD"         : "percentile",
    "MIN_SNR_PERCENTILE"     : 2,
    "MIN_SNR_FLOOR"          : 0.1,
    "MIN_SNR_CEILING"        : 1.5,
    "SPBIN_SIZE_EXGAL"       : 1.0,
    "SB_FILTER"              : 1,
    "SB_FILTER_MODE"         : "percentile",
    "SB_FILTER_PERCENT"      : 10,
    "SB_FILTER_MIN_FRAC"     : 0.01,
    "SB_FILTER_SNR_MIN"      : 3.0,
    "SB_FILTER_DELTA"        : 2.0,
    "SB_FILTER_MIN_SPAXELS"  : 10,
    "LMIN_PPXF"              : 3000.0,
    "LMAX_PPXF"              : 6000.0,
    "LMIN_EMI"               : 2000.0,
    "LMAX_EMI"               : 8600.0,
    "PPXF_LIB_LMIN"          : 1200.0,
    "PPXF_LIB_LMAX"          : 10000.0,
    "SSP_LIB"                : "MILES",
    "VELSCALE"               : "None",
    "LS_MODE"                : "default",
    "LS_RES"                 : "ADAPTED"
}
```

---

## 13. Diagnostic Plots

After each preparation run the pipeline writes a set of diagnostic figures
to `figs_ExGal/` (or `figs_Gal/`). Always inspect these before running the
fitting modules.

### Figure guide

| File | Panels | What to check |
|---|---|---|
| `*_prep_raw.png` | SNR map · Signal map · Noise map | Is there real signal? Any obvious artefacts or dead regions? |
| `*_prep_snrcut.png` | MIN_SNR keep/remove map · SNR histogram | Are removed spaxels genuinely bad (clustered at SNR ≈ 0)? Is the threshold sensible? |
| `*_prep_spatialbin.png` | Spatial-bin SNR (all bins) · Flux filter on raw spaxels · Signal map of surviving bins · Dual SNR histogram | Did the flux filter remove the right spaxels? Are the bins well-distributed? |
| `*_snr_stages.png` | 5 panels: Raw SNR → MIN_SNR cut → Spatial-bin SNR → SB filter on bins → Voronoi SNR | Follow the SNR evolution through every preparation step in one figure |
| `*_prep_voronoi.png` | Voronoi bin IDs · SNR per bin · N spaxels per bin | Are the bins reasonable in size and SNR? Is the target SNR being met? |
| `*_sbin_<size>.png` | Raw spaxels vs spatially binned side-by-side | Does the spatial binning look geometrically sensible for this source? |
| `*_voronoi_cube.png` | 3-panel Voronoi structure overview | Overall view: spatial bins coloured by data, Voronoi boundaries, and combined overlay |

### Colour conventions

- Binary keep/remove maps: **steel blue** = kept, **terracotta** = removed
- SNR maps: `RdYlBu_r` — red = low SNR, blue = high SNR
- Voronoi bin maps: random tab20 colour assignment so neighbouring bins contrast

### Parameter exploration without full fitting

To quickly compare different spatial bin sizes or Voronoi target SNR values:

```bash
python aps_ifu_exgal_diag.py \
    --infiles $PYAPS_DATA/L1/20240808/stackcube_3071431.fit \
              $PYAPS_DATA/L1/20240808/stackcube_3071430.fit \
    --headname stackcube_3071431__stackcube_3071430 \
    --outpath  $PYAPS_DATA/L2/20240808/11182/ \
    --IFU_config_dir <PYAPS_DIR>/configs/ExGal_configs/ \
    --IFU_params     <PYAPS_DIR>/configs/ExGal_configs/LIFULR11.json \
    --patch_file $PYAPS_DATA/L2/20240808/11182/stackcube_..._targets_mod.fits \
    --scan_spbin 0.5,1.0,1.5,2.0 \
    --scan_target_snr 20,30,40 \
    --figdir_suffix diag
```

Figures are saved to `figs_ExGal_diag/` with the scanned parameter value in
the filename for side-by-side comparison.

### Patch map

When the patches have areas of their own (local contrast, `seg3d`) the preparation step also writes
`<headname>_patchmap.fits`, on the grid of the cube, and names it in the `PATCHMAP` card of the patch tables. The
columns of the tables do not change.

| Extension | Content |
|---|---|
| `OWNER` | image: the id of the one target that owns a spaxel, 0 for none (where apertures overlap, the smallest elliptical radius) |
| `REGIONS` | one row per aperture: `ID`, `TYPE`, `RA`, `DEC`, `A`, `B` (arcsec), `ANGLE`, `NSPAX`, `SPAXELS` (0-based flat indices `y * nx + x`); apertures may overlap |

ExGal and Gal take the spaxels of a patch from the map when it holds the aperture they are about to use (the
ellipse of the row, the ellipse times the ExGal factor, or the Gal default of half size). Otherwise they use the
ellipse: a row edited by hand, another `gal_aperture_factor`, a table without the card. Mask rows are cut with their
ellipses as before. Classification is not changed: it extracts a small circle of its own at the patch position. The
header of a patch product records the ellipse of the patch.

### Areas instead of ellipses

A patch of the local contrast has an area of any shape. The row of the patch table holds the smallest ellipse round it; ExGal and
Gal extract that ellipse as it is, with no size factor. The patch map holds the area itself: `AREA`, `RULE` (what found it), `TRUNCATED` (cut by
the edge of the field), `PARENT` (id of the object it lies in, 0 for none), `BLEND`, `PARENTZ` and `DCHI2PZ` (its redshift against that
of the parent). An object and a part of it share spaxels, so their fluxes must not be added.
`LIGHTRA`, `LIGHTDEC` and `BESTCLS`: where the class spectrum was taken and its best class. Gal uses them when STAR is only a further class of
a galaxy: it then takes a smaller ellipse there (`doc/aps_ifu_Gal.md`).

Other ways to find and outline sources that were tried on the way (`segment`, `parents`, `coldhot`, `layered`, margins, a field-wide
row, touching detections) stay in the code for comparisons (`aps_ifu_prepare.ifu_worker_prepare`, Python only) and have no setting.

### Fibre positions on the cube

A single exposure has TARGRA/TARGDEC and FIBRERA/FIBREDEC. Where they agree, nothing is done. Where they differ
(aps_ifu_positions) FIBRERA/FIBREDEC is used; the setting `fibre_placement: auto` takes the pair the cube itself was
built with, `TARG` the other one; the local contrast always takes the pair of the cube. With `auto` or the local contrast
the observation is reported, and the patch tables carry `APSPOSOF`, `APSPOSCU`, `APSPOSPL`, `APSPOSGE` (the pair the plate geometry supports),
`APSPOSGA` (Gaia stars), `CASUVERS`, `CASUDATE` and `DATE-OBS`. The world coordinates of a cube are never changed: if
the cube follows the wrong pair, its positions on the sky are off by `APSPOSOF`.

---

## 14. Output Files

### Per-patch outputs (ExGal)

| File | Description |
|---|---|
| `<headname>_P####_table.fits` | Voronoi bin table: coordinates, bin IDs, per-bin SNR |
| `<headname>_P####_BINSpectra.fits` | Log-rebinned co-added spectra, one per Voronoi bin |
| `<headname>_P####_ppxf.fits` | pPXF stellar kinematics: V, sigma, h3, h4 per bin |
| `<headname>_P####_emcee.fits` | EMIPPXF emission line fluxes, widths, EWs per bin |
| `<headname>_P####_ls.fits` | Line strength index measurements per bin |
| `<headname>_P####_APS.fits` | Merged L2 product — all results in one FITS file |

### Per-patch outputs (Gal)

| File | Description |
|---|---|
| `<headname>_P####_table.fits` | Voronoi bin table |
| `<headname>_P####_BINSpectra_linear.fits` | Linear spectra per Voronoi bin |
| `<headname>_P####_FERRE.fits` | FERRE stellar parameters: Teff, log g, [Fe/H], [alpha/Fe] |
| `<headname>_P####_RVS.fits` | Radial velocities from RVS |
| `<headname>_P####_APS.fits` | Merged L2 product |

---

## 15. Troubleshooting

### "No valid APS IDs found for this ExGal patch"

No fibres fall within the patch aperture after filtering.

- Check that `A_world` and `B_world` in the patch file are sensible (near
  zero means a failed aperture fit during segmentation).
- Increase `seg2d_radii_factor` to enlarge apertures (try `10.0` or `12.0`).
- Check that `--targsrvy` and `--targclass` are not accidentally filtering
  out all fibres in the field.
- Confirm the RA/Dec in the patch file actually falls within the IFU footprint.

### "No valid spaxels remaining after filters"

All spaxels were removed by the flux filter or MIN_SNR cut.

1. Check `*_prep_raw.png` — is there any real signal in the raw SNR map?
2. Check `*_prep_snrcut.png` — is the MIN_SNR adaptive threshold too high?
   Try setting `"MIN_SNR": 0.0` to bypass the cut and rerun.
3. Try `"SB_FILTER": 0` to disable the flux filter and rerun.
4. If real signal exists but is filtered, try increasing `SB_FILTER_MIN_FRAC`
   to `0.05` to prevent over-aggressive filtering.

### Voronoi fails or produces only one bin

- `TARGET_SNR` is higher than the data can support. Set to `"None"` for
  automatic derivation, or reduce manually to `10.0` as a test.
- Too few spaxels survive the SB filter. Check how many bins appear in
  `*_prep_spatialbin.png` panel 1.
- Try reducing `SPBIN_SIZE_EXGAL` to produce more input points for Voronoi.

### pPXF window warning

```
WARNING: z=4.600 — rest-frame pPXF window < 500 Å. PPXF and LS will be skipped.
```

Expected at z > 4.5. EMIPPXF still runs if the EMI window (minimum 200 Å)
is sufficient. At intermediate redshift check the printed window size — below
~1000 Å rest-frame at z > 1 the kinematic measurements will have high
uncertainties.

### Patch file has wrong redshifts or classifications

Use `aps_ifu_tools` (see [Step 3](#8-step-3--the-patch-file)) to correct
`_targets_mod.fits` and rerun Stage 2 only. Stage 1 does not need to be rerun.

### Checking which MIN_SNR was applied

The adaptive MIN_SNR value is always printed during Stage 2:

```
MIN_SNR adaptive: 0.3142  (z=0.0923  N_spaxels=5494  SNR p2=0.314  p50=4.821  p98=31.4)
```

If this looks too high or too low for your target type, override it in the
config with an explicit float value (`"MIN_SNR": 0.5`) and rerun.

### RR plot inspection for individual targets

To regenerate a Redrock diagnostic plot for any target:

```python
from PyAPS.aps_ifu_prepare import make_rrplot
from astropy.table import Table

zbest = Table.read(".../stackcube_..._P0001_rr_zbest.fits")
zspec = Table.read(".../stackcube_..._P0001_rr_zspec.fits")

make_rrplot(
    zbest          = zbest,
    zspec          = zspec,
    setups         = [["BLU"], ["RED"]],
    figdir         = "<PYAPS_DATA>/L2/20240808/11182/figs_ExGal/",
    collapse_fname = "P0001_debug",
)
```

The plot shows data (black), best-fit model (coloured by rank), and IVAR
below each panel. Verify that the model tracks the spectral features, that
IVAR is non-zero at key absorption or emission lines, and that the inter-arm
gap is properly masked.

---

*For further information, bug reports, or feature requests open an
issue on the PyAPS repository.*
