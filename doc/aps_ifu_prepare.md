# PyAPS IFU Pipeline — Data Preparation and Analysis Guide

**PyAPS version:** 1.7+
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
│  • 2D source detection on the white-light image     │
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
stackcube_<OBSID_blue>.fit    ←  blue arm  (3800–5950 Å observed)
stackcube_<OBSID_red>.fit     ←  red arm   (5900–9280 Å observed)
```

Both files must be present for standard processing. Single-arm processing is
not supported in IFU mode.

The file names follow the convention `stackcube_<OBSID>.fit` where `OBSID`
is the WEAVE observation block ID. The blue arm always has the lower OBSID
of the pair (for LIFULR11 mode).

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
`stackcube_<ID_blue>__stackcube_<ID_red>`.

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

`aps_ifu_prepare.py` is the entry point for the full pipeline. It performs
source detection, aperture fitting, star masking, and Redrock classification
in a single run.

### What it does

1. Collapses the IFU cube to a white-light image (flux summed over all wavelengths)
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
    --seg2d_white_src     weave \
    --seg2d_search_gaia   False \
    --seg2d_extract       True \
    --seg2d_exclude_ctarg True \
    --seg2d_mask_stars    False \
    --seg2d_ext_thresh    2.5 \
    --seg2d_minarea       300 \
    --seg2d_deblend_nthresh 4 \
    --seg2d_radii_factor  8.0 \
    --class_patch         True \
    --class_templates     <PYAPS_DIR>/PyAPS_templates/templates_RR_PCA/ \
    --class_templates_ARC <PYAPS_DIR>/PyAPS_templates/templates_RR_ARC/ \
    --class_z_rad         2.5 \
    --caldir $PYAPS_DATA/CAL \
    --catdir $PYAPS_DATA/CAT
```

### Segmentation parameters explained

These control how sources are detected in the white-light image.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `--seg2d_white_src` | str | `weave` | Source of white-light image. `weave` collapses the IFU cube. `hst` uses an external HST image if available. |
| `--seg2d_search_gaia` | bool | `False` | Cross-match with Gaia DR3 to identify stars. Requires internet access or a local Gaia catalogue. |
| `--seg2d_extract` | bool | `True` | Run source extraction. Set `False` for MIFU mode (single target, no surrounding field). |
| `--seg2d_exclude_ctarg` | bool | `True` | Exclude the central WEAVE catalogue target from extraction to avoid double-counting. |
| `--seg2d_mask_stars` | bool | `False` | Mask Gaia-identified stars. Only useful if `seg2d_search_gaia=True`. |
| `--seg2d_ext_thresh` | float or `None` | `None` (all shipped `IFU_params` JSON configs) | Detection threshold in units of local RMS noise. Lower values detect fainter sources but increase false positives. **`None` auto-estimates it from the white-light image** -- see below. |
| `--seg2d_minarea` | int or `None` | `None` (all shipped `IFU_params` JSON configs) | Minimum source area in pixels. Sources smaller than this are rejected as noise peaks or cosmic rays. **`None` auto-estimates it from the white-light image** -- see below. |
| `--seg2d_deblend_nthresh` | int or `None` | `4` | Number of deblending sub-thresholds. Higher values separate close pairs more aggressively. `None` is accepted for consistency but simply resolves to the fixed default `4` -- **not** data-driven, deliberately (this parameter is left alone rather than auto-tuned). |
| `--seg2d_deblend_mode` | `fixed` / `auto` | `auto` | `fixed` = `sep` deblending with `seg2d_deblend_nthresh` only (the behaviour before 2026-11-13). `auto` = the same, then, in a crowded field only, blends of point sources are split into their stars; a sparse field, a galaxy or any parent that fails a safety rule is returned exactly as with `fixed`. Set `fixed` to turn it off. See [aps_ifu_seg2d_robust.md](aps_ifu_seg2d_robust.md) section 7. |
| `--seg2d_radii_factor` | float | `8.0` | Kron radius scale factor. Multiplied by the fitted Kron radius to define the aperture boundary. Larger values capture more outer flux at the cost of more contamination. |
| `--seg2d_max_targets` | int | `150` | Safety cap on the number of 2D detections kept (0 = off). Above it the brightest detections (by flux) are kept and a WARNING is printed; see [aps_ifu_seg2d_robust.md](aps_ifu_seg2d_robust.md). Command-line only (the runner does not pass it). |
| `--seg2d_aps_thresh` | number / `calibrate` | `2.5` | threshold on the APS white image of a full-coverage cube when `--seg2d_ext_thresh` is `None`; see aps_ifu_seg2d_aps.md |
| `--seg2d_mode` | `sep` | `sep`: one SEP pass. `layered`: large objects first, compact ones on the rest (APS image only; `doc/aps_ifu_seg2d_layered.md`) |
| `--seg2d_false_rate` | `0.5` | layered mode: the threshold is set for this many false detections per field on the field's noise images; `off` uses `--seg2d_aps_thresh` |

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
running sep:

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
   is chosen -- the same sign-flip philosophy `post_veto_purity_scan` uses
   for seg3d, applied here to plain 2D extraction. If no threshold is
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
    "seg2d_white_src"        : "weave",
    "seg2d_search_gaia"      : "False",
    "seg2d_extract"          : "True",
    "seg2d_exclude_ctarg"    : "True",
    "seg2d_mask_stars"       : "False",
    "seg2d_ext_thresh"       : "2.5",
    "seg2d_minarea"          : "300",
    "seg2d_deblend_nthresh"  : "4",
    "seg2d_deblend_mode"     : "auto",
    "seg2d_radii_factor"     : "8.0",
    "seg3d"                  : "False",
    "seg3d_merge"            : "False",
    "seg3d_lmin"             : "None",
    "seg3d_lmax"             : "None",
    "seg3d_threshold"        : "6.0",
    "seg3d_spatial_bin"      : "4",
    "seg3d_continuum_method" : "median",
    "seg3d_ivar_calibration" : "per-wave",
    "seg3d_min_npix"         : "3",
    "seg3d_merge_min_snr"    : "10.0",
    "seg3d_merge_min_purity" : "0.9",
    "seg3d_merge_aperture_arcsec" : "2.0",
    "seg3d_merge_group_min_lines" : "2",
    "seg3d_merge_group_min_snr"   : "10.0",
    "seg3d_merge_group_min_n_trust" : "3",
    "seg3d_group_radius_px"       : "0.0",
    "seg3d_merge_extreme_safety_margin" : "1.1",
    "class_patch"            : "True",
    "class_z_rad"            : "2.5"
}
```

Unlike `seg2d` (a YAML-only switch), **`seg3d` and `seg3d_merge` themselves
are also JSON-configurable**, per-survey, exactly like every other
`seg3d_*` parameter above — both still default to `'False'` in the YAML
`script_params` file, so nothing changes unless a survey's JSON explicitly
turns them on.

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
table header of `<head>_targets.fits`, `<head>_targets_mod.fits` and `<head>_seg3d_candidates.fits`, and in the
primary header of the IFU L2 files (`aps_L2merge`, which reads `<head>_skyqc.json` in the output folder). No card
means the check did not run.

### Optional: 3D Matched-Filter Emission-Line Detection (seg3d)

`seg2d` collapses the cube to a single white-light image before running
SExtractor, which is the right tool for continuum sources but structurally
cannot find a source whose signal is concentrated in only a few spectral
channels (e.g. an isolated emission line): summing over the full bandpass
dilutes such a feature by roughly `sqrt(n_channels)` while adding
`n_channels` worth of noise, so an 8-sigma detection in 5 channels can be
a ~1-sigma bump in a 4000-channel collapse.

`seg3d` is an **optional, additive** companion detection pass using a
3D matched filter (continuum removal → ivar noise recalibration → a bank
of Gaussian spatial-PSF × spectral-line-profile matched filters →
3D connected-component candidate extraction → an artifact-veto chain →
an empirical purity self-check via the sign-flipped cube). It is **off
by default** (`--seg3d False`) and never modifies `seg2d`'s output, the
patch file, or classification — it writes its own candidate table and a
comparison figure alongside whatever `seg2d` already produces, and a
seg3d failure cannot break a preparation run (caught and logged as a
warning).

Cube loading (`aps_ifu_seg3d.load_wavelength_range`) is built directly on
`aps_utils.APSOB` — the same established, tested L1-reading pipeline every
other `aps_ifu_*.py` script uses — rather than a parallel hand-rolled FITS
reader. This is why `--sens_corr`/`--mask_gaps`/`--safe_mask_gaps`/
`--tellurics`/`--vacuum` (already-existing flags shared with the rest of
the pipeline, see [Spectral processing
flags](#spectral-processing-flags)) now also govern seg3d's input data:
sensitivity-corrected flux, CCD-gap masking (both the basic and the
per-camera-lookup-table "safe" version), and telluric masking are all
applied before detection, exactly as they would be for a normal spectral
extraction. `join_arms` is enabled automatically whenever seg3d's
requested wavelength range spans more than one arm's file among
`--infiles`, and APSOB's own arm-overlap handling (comparing/normalizing
each arm's statistical weight where they physically overlap) applies —
not a seg3d-specific rule.

> **Status: experimental / diagnostic.** Always check the purity-vs-
> threshold panel in the comparison figure and treat the candidate list as
> a starting point for visual inspection, not a final catalogue. See
> `aps_ifu_seg3d.py`'s module docstring for the method and the real-data
> findings baked into its defaults (ivar noise recalibration, PCA/
> eigenspectrum continuum subtraction). The specific purity numbers quoted
> during this module's development were measured before it was switched
> to APSOB-based loading (i.e. before sensitivity correction and real gap
> masking were applied) and should not be treated as current — re-run the
> purity self-check on your own field rather than trusting a historical
> number from the docstring/commit history.

#### Running seg3d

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
    --seg2d      True  \
    ... (all the usual Stage 1 arguments) \
    --seg3d                  True \
    --seg3d_lmin              None \
    --seg3d_lmax              None \
    --seg3d_threshold         6.0 \
    --seg3d_spatial_bin       4 \
    --seg3d_continuum_method  median \
    --seg3d_ivar_calibration  per-wave
```

#### seg3d parameters explained

| Parameter | Type | Default | Description |
|---|---|---|---|
| `--seg3d` | bool | `False` | Enable the 3D matched-filter detection pass. |
| `--seg3d_lmin`, `--seg3d_lmax` | float or `None` | `None`, `None` | Clip of the searched range in Angstrom. `None`: the whole range of every arm. Each arm is loaded and searched on its own wavelength grid, so the gap between the arms of a high-resolution setting is never filled, and every arm is searched (for example 3985-4680 A with its red arm). A line seen by both low-resolution arms in their overlap is one candidate. High-resolution results are a candidate list only: the purity of the automatic merge is not established there. In the runner an explicit `"None"` in the `IFU_params` JSON (as in the shipped LIFU and mIFU files) means this too: a number in `script_params.yaml` then does not apply. The YAML value is used when the JSON has no such key. |
| `--seg3d_threshold` | float | `6.0` | Matched-filter SNR threshold for the primary candidate list. |
| `--seg3d_spatial_bin` | int | `4` | Spatial rebinning factor before detection (`4` with native 0.5" pixels ≈ 2" bins). A bin with at least a quarter of its spaxels valid is scaled to the full area. A position is searched when at least half of the search template has data (there is no separate veto at the field edge); a cube with no such position fails the step. The filtered values are divided by their scatter measured on spaxels without sources. Mainly a speed lever (~16x fewer spaxels at the default, ~10x faster end to end) but also reduces the effect of correlated noise on an oversampled/drizzled cube. |
| `--seg3d_sky_mask_min_A` | float | `None` | Mask everything redward of this wavelength (OH airglow forest) — relevant whenever `seg3d_lmax` reaches into the red arm, which the LOWRES **default now does** (unlike the previous BLUE-only default). **Not yet wired into any `IFU_params` JSON or `script_params_*.yaml`** (unlike every other `seg3d_*` parameter — see [Per-survey configuration via JSON](#per-survey-configuration-via-json)), and no empirical OH-forest cutoff has been measured for this pipeline the way `k_global`/`k_wave` are for the ivar calibration; `None` (no masking) is applied by default even though the default window now spans well into the red arm's airglow-affected region. Treat this as an open follow-up, not a validated default — pass an explicit value (e.g. `7500`) for any LOWRES field where red-arm OH residuals are a concern until it is measured and wired through like the other parameters. |
| (no option) | | | Every candidate is measured in the single exposures behind the cube: it is kept only if it stays at 3 sigma or more without the strongest exposure (column `exposure_snr`). The position (within 1 arcsec) and the line width are first chosen from all exposures together. A cosmic ray is in one exposure only. The sign-flipped detections take the same test (their strongest exposure is the most negative one), and the purity scans count, for both signs, only what passes it. |
| (no option) | | | Line templates per arm: the instrumental width (R 2500 low, 20000 high resolution) alone and combined with 50, 200 and 500 km/s (FWHM; a width within 25 % of the one below is left out, so low resolution has no 50 km/s). |
| `--seg3d_continuum_method` | str | `median` | `median`: running median of 300 A per spaxel over valid channels, repeated with the lines of the first pass left out; same input, same output. `pca`, `robust`, `mean` remain selectable. |
| `--seg3d_ivar_calibration` | str | `per-wave` | `global` / `per-wave`. Corrects the ivar cube's measured noise-underestimation — this is the single most important seg3d step; do not disable. |
| `--seg3d_min_npix` | int | `3` | Minimum voxel count of a candidate's thresholded 3D blob (paired with the existing `max_npix=5000` internal ceiling). A 1-2 voxel blob is narrower than the matched-filter kernel's own support and cannot be a genuine resolved detection of that template — almost always a single anomalously-weighted pixel. See [Avoiding single-spaxel detections](#avoiding-single-spaxel-detections-min_npix) below. |
| `--seg3d_fig` | bool | `True` | Write the 2D-vs-3D comparison figure. |

Every parameter above, **including the `seg3d`/`seg3d_merge` on/off
switches themselves**, follows the same JSON > YAML > hardcoded-default
priority as the `seg2d_*` family (see [Per-survey configuration via
JSON](#per-survey-configuration-via-json)) — set them per-survey in
`IFU_params` JSON rather than only in the shared `script_params` YAML.
`--sens_corr`/`--mask_gaps`/`--safe_mask_gaps`/`--tellurics`/`--vacuum`
are NOT seg3d-specific — they're the same shared flags used by the rest
of the pipeline (see [Spectral processing
flags](#spectral-processing-flags)), now also consumed by seg3d's cube
loading rather than silently ignored by it.

#### Avoiding single-spaxel detections (min_npix)

Real WEAVE data showed the opposite failure mode from the edge artifacts
above: some candidates surviving every other veto were literally 1 voxel
in size — smaller than the matched-filter template's own kernel support,
which cannot happen for a genuinely resolved detection of that template.
`spatial_extent_veto` now enforces both a floor (`min_npix`, default `3`)
and the existing ceiling (`max_npix`, default `5000`) — the floor is
conservative (well below the ~28-voxel median blob size on the validated
test cube) so it only removes the most degenerate 1-2 voxel cases, not
real compact sources.

#### Edge-of-field artifacts (min_edge_dist_px)

Also confirmed on real data: 42/128 candidates (33%) in one test field sat
within 2 binned pixels of the spatial coverage-mask boundary, and two of
the three highest-SNR "candidates" were exactly 1 pixel from the edge —
the spatial matched-filter kernel there has necessarily lost real support
on one side, which `min_coverage_frac` inside `matched_filter_snr` did not
always catch cleanly by itself. Two changes address this:

- `edge_distance_veto` rejects any candidate within `min_edge_dist_px`
  (default `3.0`, sized to the kernel's own ~2-pixel radius at this
  module's default spatial binning) of the nearest edge of the coverage
  mask. Not exposed as a separate CLI flag (its 3px default tracks the
  kernel's own footprint rather than being a free-standing survey-level
  choice) — pass `min_edge_dist_px` to `aps_ifu_seg3d.run_seg3d()`
  directly for a different bin factor/PSF.
- `bin_cube_spatial`'s partial-coverage acceptance threshold
  (`min_valid_frac`) was raised from 0.5 to 0.8, so a boundary bin that
  was only marginally covered gets excluded from the detection grid
  entirely, rather than kept in with reduced but nonzero weight.

#### Known limitations

- Does not attempt the multi-EXPOSURE reprojection/mosaicking
  `ifu_seg2d.create_white_image` does for its white-light image (multiple
  exposures of the SAME arm) — APSOB keeps only the first file it finds
  per arm. Multi-ARM combination (e.g. blue+red for the same pointing) is
  fully supported, generic over however many arms are present, not a
  separate limitation.
- Only the sub-flags listed above are exposed on the CLI; the remaining
  tunables (PCA rank, resolvedness/coincidence thresholds, bright-source
  mask radius, merge purity_target/min_n_trust, ...) use their validated
  defaults in `aps_ifu_seg3d.run_seg3d()` / `merge_into_patch_table()` —
  call those functions directly from Python for finer control.
- No dedicated **spectral-edge veto** exists yet (unlike the spatial
  `edge_distance_veto`) — a candidate whose line sits within ~20-30Å of
  `seg3d_lmin`/`seg3d_lmax` can be a matched-filter-kernel edge-support
  systematic rather than real flux, and nothing in the veto chain catches
  this specifically (checked empirically on a real field: the last 30Å of
  the window had an 11.0% candidate rate vs 5.9% in the sign-flipped cube
  at the same band — an asymmetry the purity self-check does not resolve,
  since it tests coincidence/grouping rates, not this spectral-selection
  effect). Treat any candidate that close to either edge with extra
  scrutiny; a proper fix (or re-running with `lmin`/`lmax` pulled back
  further) is still open follow-up work.
- `seg3d_sky_mask_min_A` (OH-airglow-forest masking) is not wired into any
  `IFU_params` JSON or `script_params_*.yaml` and has no empirically
  measured default — see its row in [seg3d parameters
  explained](#seg3d-parameters-explained). This matters more than it used
  to now that the default range reaches well into the red
  arm's airglow-affected region (see below).

#### Failure

If seg3d fails, the preparation writes its patch files as usual, writes the candidate file with no rows and the reason in its header (`SEG3DERR`), and then ends with an error, so the step is seen to fail.

#### Output

```
<headname>_seg3d_candidates.fits
figs/<headname>_seg3d_compare.pdf
```

`<headname>_seg3d_candidates.fits` — one row per surviving candidate,
sorted by SNR descending:

| Column | Format | Description |
|---|---|---|
| `id` | int | Candidate ID |
| `ix`, `iy` | int | Pixel position on the (spatially binned) detection grid |
| `RA_icrs`, `DEC_icrs` | float | Sky position (degrees, ICRS) |
| `wave_A` | float | Wavelength of the detection peak (Angstrom) |
| `snr` | float | Matched-filter signal-to-noise |
| `npix` | int | Voxel count of the thresholded 3D blob |
| `fwhm_template_pix` | float | Spectral-width template (from the bank) that produced this detection |
| `no_continuum_counterpart` | bool | `True` if no seg3d-internal sep continuum source lies within 4 pixels — i.e. a genuine "line-only" candidate |
| `group_id` | int | Spatial group index from `group_multiline_candidates` (0-indexed; shared by candidates at the same detection-grid pixel, regardless of wavelength — see [Multi-line grouping](#multi-line-grouping-seg3d_merge_group_) below) |
| `n_group_lines` | int | Total candidate count sharing this `group_id` (`1` for an isolated single-line detection) |

#### Merging RELIABLE candidates into the real patch table (seg3d_merge)

**Off in every shipped survey setting (28 December 2026):** seg3d lists candidates and makes no patches. A cautious choice:
how reliable the line-only patches at low resolution are is still being measured. What follows describes the merge for when it is turned on.

`seg3d` alone only ever writes its own side files (above) — it never
touches `_targets.fits`. Setting **`--seg3d_merge True`** (also opt-in,
also default `False`, requires `--seg2d True` as well since there must be
an existing patch table to merge into) additionally promotes seg3d
candidates that are both (a) genuinely reliable and (b) have weak/no
continuum — i.e. exactly the sources `seg2d` structurally cannot see —
into real auxiliary targets in the patch table, so they get processed by
Redrock classification and the same ExGal/Gal extraction as any
2D-detected source. The design goal is a **short, trustworthy** list, not
maximum recall — see below for why a fixed SNR cut alone was not enough.

**Why the threshold is data-driven, not a fixed number.** An earlier
version simply required `snr >= 10`. Digging into the purity self-check
(`post_veto_purity_scan`) on real data showed this was not safe to trust
blindly: at a dense threshold grid, purity swung noisily between ~0.25 and
~0.91 above SNR~10, purely because the candidate count (`n_pos`) had
dropped into the single-to-low-double digits there — a ratio computed from
4-5 candidates is not a measurement, however good it looks. `merge_into_patch_table`
now calls `resolve_merge_min_snr`, which:

1. Only considers scanned thresholds with **`n_pos >= min_n_trust`**
   (default `15`) candidates — too few to trust are excluded from
   consideration entirely, regardless of their purity ratio.
2. Among the remaining, sufficiently-sampled thresholds, picks the
   smallest one whose purity `1 - n_neg/n_pos` still clears
   **`purity_target`** (default `0.8`) — the same "most permissive
   threshold that still clears the bar" principle
   `aps_ifu_seg3d.calibrate_sep_purity` already uses for seg2d's
   ext_thresh, applied here to the merge decision.
3. The final effective threshold is `max(seg3d_merge_min_snr, that
   calibrated value)` — `seg3d_merge_min_snr` is a **floor**, not the
   value actually used; the calibration can only raise it.
4. If no threshold in the scan is both well-sampled and clears the purity
   bar, **merging is disabled for that field entirely** (0 targets added)
   rather than falling back to an uncalibrated guess. This is a legitimate,
   expected outcome for a field with few real line-only emitters — not a
   bug.

A candidate is merged only if it additionally has no continuum counterpart
(the entire point of `seg3d_merge`) and is not already within 3″ of an
existing target (avoids duplicating a source `seg2d` already found).

```bash
--seg3d        True \
--seg3d_merge  True \
--seg3d_merge_min_snr 10.0   # floor only -- the effective threshold used
                              # may be higher, per-field, see above
```

**Provenance and safety:**
- Merged rows use `type='T'` (indistinguishable from a normal target to
  every downstream consumer) but are marked with **`flag=3.0`** — the
  `flag` column holds provenance only: `3.0` a target added by seg3d,
  `4.0` a star mask (`type='M'`, [aps_ifu_gaia.md](aps_ifu_gaia.md)), else
  `0.0`. The extraction flags of `sep` (1 merged, 2 truncated, together 3)
  are not written to the table; the preparation log lists them. So a merged
  target can always be identified later with `patch_table['flag'] == 3.0`,
  e.g. to bulk-remove them if a field turns out to be too contaminated.
- Merged targets get a fixed 2″-radius circular aperture centred on the
  candidate position.
- Even a purity-calibrated threshold is a *field-level* statistic, not a
  per-candidate guarantee — always check the seg3d comparison figure's
  purity panel, and treat `flag == 3.0` targets as a flag for extra
  scrutiny in any downstream inspection, not as equivalent-confidence to a
  seg2d detection.
- `resolve_merge_min_snr`'s `min_n_trust` (single-line path, default `15`)
  is not yet exposed as its own CLI flag (only reachable by calling
  `aps_ifu_seg3d.merge_into_patch_table()` directly) — `purity_target`
  (`--seg3d_merge_min_purity`) is shared between the single-line path here
  and the multi-line path below, and the multi-line path's own
  `group_min_n_trust` *is* exposed (`--seg3d_merge_group_min_n_trust`, see
  below).
- A seg3d/merge failure is caught and logged as a warning — it can never
  break the seg2d/classification pipeline that already ran.

#### Multi-line grouping (`seg3d_merge_group_*`)

The SNR/purity path above treats every candidate as an independent
detection — but a real emitter with several detected lines (e.g.
[OIII]4959/5007 + Hβ, or a pair of lines either side of a masked gap) shows
up as *multiple* rows at the *same sky position*, each individually
possibly too weak to clear the single-line purity-calibrated threshold on
its own. `seg3d_merge_group_*` is an **additional, independent** path into
`seg3d_merge` that catches exactly this case, evaluated in parallel with
(not instead of) the SNR/purity path — a candidate qualifies for merging if
either path accepts it.

A **group** is a set of `no_continuum_counterpart` candidates at the exact
same detection-grid pixel (`group_multiline_candidates`, `ix`/`iy` match,
**not** a wavelength window — real multi-line sources are typically well
separated in wavelength and can never be joined by the connected-component
extraction itself, so no wavelength check is needed to avoid conflating
unrelated candidates). A group of `>= seg3d_merge_group_min_lines`
(default `2`) members qualifies if its **combined significance**
(`aps_ifu_seg3d.combined_group_snr` — the quadrature sum, `sqrt(sum(snr_i**2))`,
over *every* member's SNR, not just the strongest one, so several
weak-but-real lines can out-rank a single marginal line) clears the
effective group threshold.

**The effective group threshold is field-calibrated, exactly like the
single-line path's threshold**, just calibrated on *groups* rather than
individual candidates:

1. `run_seg3d` builds a sign-flipped-cube candidate list (`cands_neg`, same
   veto chain, same primary threshold as the real `cands`) and calls
   `post_veto_group_purity_scan(cands, cands_neg, ...)`, returning
   `group_purity_scan` — the same `(threshold, n_pos, n_neg, purity)` shape
   as `purity_scan`, but counting *groups* whose combined SNR clears each
   threshold, real vs sign-flipped.
2. `merge_into_patch_table` calls `resolve_group_min_snr(group_purity_scan,
   min_snr_floor=seg3d_merge_group_min_snr, purity_target=seg3d_merge_min_purity,
   min_n_trust=seg3d_merge_group_min_n_trust)` — same "smallest sufficiently-
   sampled threshold that still clears the purity bar" logic as
   `resolve_merge_min_snr`, with `seg3d_merge_group_min_snr` as the floor
   (default `10.0`, can only be raised by calibration, never lowered).
3. `seg3d_merge_group_min_n_trust` (default `3`, **not** `15`) is
   deliberately much lower than the single-line path's `min_n_trust` —
   multi-line groups are intrinsically rarer than individual candidates by
   construction, so demanding 15 trustworthy groups would make this path
   unusable on most fields. This is an explicit trade-off (a purity ratio
   from 3-4 groups carries more sampling noise than one from 15
   candidates), not a like-for-like match to the single-line default.
4. If no threshold in the group scan is both well-sampled and clears the
   purity bar, the multi-line path is disabled for that field — but the
   single-line path above is evaluated completely independently and may
   still merge candidates (and vice versa: a single-line calibration
   failure does not disable the group path).

Neither path checks that a group's lines sit at a physically consistent
redshift — that is deliberately left to the Redrock classification pass
every merged target (single- or multi-line) already goes through
immediately after this step, rather than duplicating that machinery here.

```bash
--seg3d                       True \
--seg3d_merge                 True \
--seg3d_merge_group_min_lines 2 \
--seg3d_merge_group_min_snr   10.0 \
--seg3d_merge_group_min_n_trust 3 \
--seg3d_group_radius_px       0.0    # exact-pixel grouping only -- validated
                                      # against the sign-flipped cube; a 1px
                                      # tolerance let noise-group
                                      # contamination rise sharply with no
                                      # compensating gain in real groups
                                      # recovered, see
                                      # group_multiline_candidates's
                                      # docstring
```

Both purity scans try S/N 6 (the detection threshold), 7, 8, 9, 10, 12, 15, 18, 21, 25, 30, 40 and 50, so that
they reach well above the merge floors. A threshold whose measured purity (with enough candidates to
trust) is below the target is not used: the next higher one that passes is taken, or nothing is merged.

Candidates within 3″ of each other are merged once (the one of highest S/N), so that the lines of an
extended object in neighbouring detection pixels do not become separate targets.

The group purity scan counts groups with the same minimum number of lines as the merge
(`seg3d_merge_group_min_lines`; 2 when the group path is off).

Set `--seg3d_merge_group_min_lines None` to disable the multi-line path
entirely and fall back to single-line-only merge behaviour.

#### Outline of a line source (`seg3d_merge_outline`, off by default)

Off: every seg3d patch is the circle of `seg3d_merge_aperture_arcsec`. On: the outline is measured on the
candidate's own narrow-band image (`aps_ifu_seg3d.add_outlines`); no redshift, velocity or class enters.

- Channels within one line-template FWHM of the line (at least +-3 A), continuum per spaxel from 10 to 30 A on
  either side removed; the lines of one group are summed with inverse-variance weights.
- Gaussian smoothing with sigma 1"; noise measured in the ring 6" to 40" from the candidate.
- The connected region that peaks within 2" of the candidate, above the higher of 2 sigma and half its peak (so a
  brighter source does not come out larger). The ellipse comes from its second
  moments with full axes 4 x rms, so a uniform region keeps its own size (no `radii_factor`).
- Axes between 2.6" (one fibre) and 30". Where nothing can be measured: a 2.6" circle at the candidate
  (`outline_measured` False).

The candidate table then has `outline_RA`, `outline_DEC`, `outline_A`, `outline_B` (arcsec), `outline_angle` and
`outline_measured`. The patch table keeps its columns.

Keep it off. On development data (low resolution) sizes of injected sources and the agreement between two visits meet
the values set in advance, but the line S/N of a point source in the outline is 3% below that in the circle, against a
requirement of no loss.

#### Extreme-S/N path (`seg3d_merge_extreme_safety_margin`)

A THIRD, independent path into `seg3d_merge`, for a candidate that clears
**neither** path above — typically a genuinely extreme-S/N **singleton**
(no corroborating line, so the multi-line path cannot help) whose S/N is
so high that the single-line purity self-check simply never gets measured
with enough samples (`n_pos >= min_n_trust`) that far out on the curve to
certify it via path (a) either. Rather than leave such a candidate
unmerged purely on a statistical-power technicality, this path compares
its S/N directly against the loudest detection the **entire** sign-flipped search produced that passes the
single-exposure test a candidate has to pass (every template width, no other veto; `run_seg3d`'s returned
`loudest_neg_event`; without single exposures, the loudest voxel), the
same "loudest event" fallback used to validate extreme-significance
detections once a ratio-based background estimate runs out of trials
(e.g. gravitational-wave searches):

```
effective_threshold = loudest_neg_event * seg3d_merge_extreme_safety_margin
```

`seg3d_merge_extreme_safety_margin` defaults to `1.1` (10% above the
loudest observed noise fluctuation) — a pragmatic, round margin, **not** a
calibrated false-alarm rate; tighten it for a stricter gate. Like the
multi-line path, this is independent of the other two paths in both
directions: a calibration failure in one never disables another.

```bash
--seg3d_merge_extreme_safety_margin 1.1
```

Set `--seg3d_merge_extreme_safety_margin None` to disable this path
entirely.

`figs/<headname>_seg3d_compare.pdf` — a comparison figure: the same
white-light image with (1) the 2D SExtractor catalog, (2) the 3D
matched-filter candidates coloured by SNR, (3) the post-veto purity vs
SNR-threshold self-check, and — when `run_seg3d`'s returned
`group_purity_scan` is passed through to the figure builder — (4) the
multi-line group purity vs combined-S/N self-check (see
`apsPlot.source_detection_3d.build_figure`'s `group_purity_scan`
argument). The extreme-S/N path has no dedicated panel of its own (a
single loudest-event number doesn't need a curve); a merged extreme-S/N
candidate is still visible in panel (2) via its aperture outline, same as
any other merged candidate.

#### Verification on the single exposures (`seg3d_verify`, off by default)

`--seg3d_verify True` (runner key `seg3d_verify`) asks of every line candidate, **of both signs**: is it a source on
the sky, or is one exposure enough to explain it? It writes its answer to the candidate table (and a list of the
uncertain ones). No candidate is removed, no patch is made (`seg3d_merge` is skipped with a warning), and no redshift or catalogue enters. It replaces,
for that run, the test "3 sigma without the strongest exposure". Module: `aps_ifu_seg3d_verify.py`.

**Exposure score.** The line flux and its error are measured in every fibre of every single exposure within 6" of the
candidate, with a line template of the width that found it; the error is the scatter over all fibres of that exposure
at that wavelength. Two explanations are compared:

- a source: a Gaussian on the sky (sigma 0.45" to 3"), integrated over the 2.6" fibre at the true fibre positions,
  one flux for all exposures, position free within 1.6";
- one exposure alone explains everything, whatever its fibres do.

`exp_score` = (chi-square gained by the source model) - (chi-square gained by the best single exposure). Its square
root is roughly the S/N left when the best exposure is given away. A fibre that should have seen the source and did
not counts against it; a gap counts as nothing. A point source that falls where only one exposure has a fibre cannot
be told from a cosmic ray: its score stays near zero however bright it is (`seen by one exposure only`).

The flux error allowed between exposures is measured on the continuum sources of the field (their broad-band flux per
exposure, at the S/N of 20 or more in every exposure); with fewer than six values it is 15%. Header: `S3FLXERR`,
`S3NFLXR`. The arcsec values are written for the LIFU and are halved for the mIFU (not tested).

The candidate table gains `exp_arm`, `exp_width_A`, `exp_score`, `exp_chi2_source`, `exp_chi2_single`,
`exp_sigma_arcsec`, `exp_RA`, `exp_DEC`, `exp_pos_error_arcsec`, `exp_dwave_A`, `exp_flux` (in the counts of the
single exposures), `exp_n`, `exp_cover2` (weight of the second and further exposures) and `verify_reason`. The
sign-flipped detections are written with the same columns in the extension `SEG3DFLIP`.

**Fixed instrument wavelengths.** Sign-flipped detections that pass the exposure score cannot be sources, and in
unrelated fields they fall at the same observed wavelengths. These windows are in
`py/PyAPS/data/ifu_seg3d_fixed_waves.ecsv` (air wavelengths, per resolution mode), made from many fields by
`tools/make_seg3d_fixed_waves.py`: a window needs at least three fields more than 10' apart, and fewer than 0.05 such
windows are expected by chance in one mode. A candidate inside a window has `verify_fixed_wave` True and is never
confirmed. With verification on, this table replaces the veto on 8 or more candidates at one wavelength, which also
removed real nebulae. The cause of the pile-ups is not established.

**Absorption is not noise.** A sign-flipped detection on detected continuum (`exp_cont_sigma` above 3, the fibre level
against the other fibres) and not deeper than that continuum (`exp_line_to_cont` up to 1) is a real absorption line
(`verify_absorption` True) and is not counted as false.

**Threshold of the field.** The exposures are read against each other shifted in wavelength, so that no real line can
match: seeds are the peaks of single fibres (above 4 sigma, away from continuum sources); each seed's own exposure
stays and the others are read 30 to 150 A away (20 random shifts, fixed seed), leaving out wavelengths where the
field has a true detection. What still passes a score, divided by the number of shifts, is the expected number of
false confirmations at that score; the upper limit of the Poisson count is used, not the count. The threshold `T` is
the lowest score (not below 9) with expected / confirmed at most `seg3d_verify_alpha` (default 0.05). If no score
does that, nothing is confirmed in the field. Where no shifted fit could be made at all there is no control, and
nothing is confirmed either (`S3NTRIAL` 0).

Two settings, off by default, change this control (added after the threshold failed in sparse and in crowded fields):

* `seg3d_verify_local_zones`: instead of leaving out lit wavelengths over the whole field, the exposures are never
  read within 1.5 fit reaches of a real detection at that wavelength. In a field with strong emission the other lines
  of an object, 30 to 150 A away, otherwise enter the control.
* `seg3d_verify_pool`: a file of shifted events of like fields of one resolution mode (`write_pool` on their
  candidate files). The expected false number then comes from all of them, scaled to this field's share of the shifted
  fits, and a field with fewer than one line above the score counts one, so a field with no bright line still gets a
  threshold.

**What is searched** (off by default; the spectra are not changed). `seg3d_static_mask` leaves out, in the search and
in every control, the first and last 100 A of each arm, a window of one LSF FWHM to each side of the 64 sky lines of
the emission-line configuration and, at low resolution, everything both arms cover. It writes `searched.fits` (1 =
searched, on the cube grid) and `excluded_waves.txt` ("LOWRES|HIGHRES from to"), and puts `SRCHAREA`, `DATAAREA`
and the ranges (`XWnnnn`) in the header of the candidate table. `seg3d_outside_seg2d` (off by default, needs `seg2d` in the same run) searches only away
from the sources seg2d found (`aps_ifu_exclusion`); the mask of bright sources of seg3d is then not used. A field
that those sources fill is not searched, and `SRCHAREA` is 0.

`seg3d_exclude_cap` (default 0, no limit): with `seg3d_outside_seg2d`, a compact patch excludes nothing further than
this many PSF widths from its centre.

**Source template** (`seg3d_psf_template`, off by default). The spatial template of the search is a point source at the
header seeing (`SEEINGE`) of each single exposure seen through a fibre, sampled at the cube's spaxels and averaged over
each search bin, in place of a Gaussian of 2 arcsec. The resampling weights of the cube itself are not modelled.

**Peaks narrower than a line can be** (`seg3d_lsf_test`, off by default, needs `caldir`). At each detection, sign-flipped
detection and member of the purity lists, the matched-filter S/N of the calibration line spread function of that spaxel
is compared with that of one channel alone, on the continuum-removed cube with the same spatial weights; the detection
is dropped when the one channel wins. There is no number to tune: a line of the sky or of a source cannot be narrower
than the line spread function.

**Strict accepted list** (`seg3d_strict`, off by default; turns `seg3d_verify` on and needs `seg2d`). A filter on the
verified run, written to `{headname}_seg3d_accepted.fits` (one row per line). Every number was fixed before the first
run. A line passes when

* two or more single exposures show it at S/N 3 on their own fibres, not the same fibre in all;
* the fluxes of the exposures agree (chi square, p >= 0.01) and every exposure that covers the place sees it (S/N 2);
* its narrow-band image has at least one beam (fibre and seeing) of connected spaxels at 2 sigma;
* the line spread function, or a broader line, fits as well as any width (delta chi square <= 4);
* it lies outside the seg2d sources, the arm ends, sky lines, the LR arm overlap and the fixed instrument wavelengths;
* its source fit over all exposures has S/N 5.

A source is accepted with two such lines at one place, more than max(5 A, template width) apart, whose images peak
within one fibre radius, and a combined S/N above that of any sign-flipped pair passing the same (never below 8.5). No
redshift, line list or catalogue enters. With the setting on, places with a single line are also left out of the
candidate and uncertain lists (`S3STRICT` in the header); the sign-flipped table stays whole. A field with one exposure
per arm accepts nothing.

With `seg3d_verify_single_line` (off by default) a place with one line, at either resolution, is `confirmed` only if
the second best exposure shows it by itself and it is not on a sky line.

| `verify_outcome` | rule |
|---|---|
| `confirmed` | score above `T`, not at a fixed wavelength; at low resolution at least two lines at the place |
| `uncertain` | score 9 to `T`; a fixed wavelength with score 9 or more; one line above `T` at low resolution; several lines at a place that cannot be tested |
| `rejected` | the rest, kept in the table with the reason (`verify_reason`) |

`rejected` is not proof of nothing: it includes real point sources that only one exposure saw. Confirmed (and
demoted single) lines whose fitted places agree within their errors (at least 1", at most the fibre combined with the
seeing) share a `verify_source` number. With one exposure per arm nothing can be tested: `one exposure, not
verifiable`.

**Positive and control sets.** The sign-flipped detections come from the same search, vetoes, masks, arm merge,
score and fixed-wavelength windows as the candidates; only the absorption rule removes flipped ones alone. The
shifted exposures are not the same selection: their seeds are single-fibre peaks away from continuum sources (the
same radius as the search mask), and the S/N cut of the search is replaced by a chi-square floor (`S3MINTS`). The
threshold is set on the shifted events only; the sign-flipped side is not used to set it, only to check it.

**Cross-check.** Sign-flipped detections that pass `T` (fixed wavelengths and absorption lines left out) are counted.
More than the expected number means an unmodelled residual: header `S3WARN`, and `verify_warning` on the confirmed
lines.

**Output** (`--seg3d_verify True`):

- `<head>_seg3d_candidates.fits`: the table with the columns above plus `verify_outcome`, `verify_source`,
  `verify_warning`; extensions `SEG3DFLIP` and `SEG3DSHIFT` (the shifted events). Header: `S3THRESH` (-1: none),
  `S3ALPHA`, `S3EXPF` (expected false), `S3NCONF`, `S3NUNC`, `S3NFLIP`, `S3WARN`, `S3NSHIFT`, `S3NTRIAL`, `S3SEED`,
  `S3MINTS`,
  `S3PSF`, `S3MODE`, `S3RANGE`.
- `<head>_seg3d_uncertain.fits`: the uncertain candidates with score and reason, and a 12" continuum-removed line
  image of each (extension `STAMPS`).

The same input gives the same output. Lines of one exposure, sources covered by one exposure only, single-exposure
fields and the mIFU are not solved by this test.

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
EMI  window:  2425 – 5750 Å rest  (z=0.6000  window=3325 Å)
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
| `TARGET_SNR` | float/str | `"None"` | Target SNR per bin. `"None"` = auto-derive from the 90th percentile of the spatial-bin SNR distribution, rounded to the nearest value in [20, 30, 40]. |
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

### Patch map (`patch_map`, off by default)

With `patch_map: "True"` in the IFU settings (`--patch_map True`) the preparation step also writes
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

### Margin round the patches (`seg2d_margin`, off by default)

`--seg2d_margin True` makes every seg2d ellipse hold its detected pixels and a margin round them: one fibre diameter
(2.6" for the LIFU), or the PSF width of the white image when that is wider. An ellipse that does already stays as it
is. Otherwise, with `seg2d_region = ellipse` both axes are scaled until it does, and with `segment` the smallest ellipse
round the area plus margin is taken. None gets smaller. The patch table header then has `APSMARG` (arcsec).

`aps_ifu_exclusion.exclude_map(patch_table, header, shape, image=white, error=white_error, psf_arcsec=...)` gives the
pixels the line search (seg3d) leaves alone, True = not searched: every detection ellipse with its margin, the star mask
rows, and of the whole-field row only the pixels whose light is above the noise (with the margin). `image` is the white
image with no sky level taken off; only a negative median of it (a sky subtracted too strongly) is taken off. `cap` (radius in PSF widths) limits what a compact patch excludes; no value is set.

With `noise_images=` (the exposure-difference images, `aps_ifu_segment.noise_images`) the noise of the lit pixels is
measured from the data. Without them it comes from the variance, which can be several times too small: on one development
field full of stars the variance calls 92 % of the field lit and the exposure differences 19 %.

### Fibre noise and point sources from the fibres (`seg2d_fibre_noise`, `seg2d_beam`, off by default)

Both work beside the patch table and change neither it nor a spectrum (aps_ifu_beam). They read the single exposures
behind the cube with APSOB. An mIFU bundle is left alone.

`--seg2d_fibre_noise True` records in `<head>_seg2d_summary.json`, key `fibre_noise`:

- the gain and offset of each exposure: offset from the faintest fibres, gain from the light of each exposure over the
  same patches of sky; no gain is taken where fewer than 30 fibres have light;
- the fibres left out: more light than the other exposures allow for a source anywhere on them
  and than any of their fibres within 2.5" has, or far below the sky (twice the
  value Gaussian noise gives once per field, about 7 sigma);
- the noise of a fibre, `sigma^2 = (f e)^2 + (c L)^2`: `e` its variance error, `L` the light around it, `f` measured from
  overlapping fibres and sky fibres, `c` = 0.05.

On made-up fields with three or more stars the gains come back within about 10 per cent.

`--seg2d_beam True` adds `<head>_beam_sources.fits`. At every pixel a point source plus a tilted plane (the local sky or
galaxy light) is fitted; the noise comes from images made of the residuals of fibres with no source near. The threshold
leaves 0.5 false peaks per noise image, and a second limit, on the S/N with the best exposure left out, is the value
that finds most made-up sources in this field's noise. The header records both and the S/N at which 50 and 90 per cent
of made-up sources are found.

### Detected areas (`seg2d_region = segment`, off by default)

With `seg2d_region: "segment"` the detection and the area of each seg2d patch come from aps_ifu_segment, in place of a
SEP pass and an ellipse `seg2d_radii_factor` times the moments. It needs the APS white image (`seg2d_white_src: APS`)
and `seg2d_mode: sep`.

1. **Sky along the slit (blue arm, white image only).** Per exposure, the continuum left on the sky fibres, as a share of
   the subtracted sky, is smoothed along the slit. It is applied only if, leaving one sky bundle out at a time, it
   predicts the bundles better than no correction by more than the jackknife uncertainty of that gain. The error left
   goes into the noise of large objects; a refused exposure gets the pooled value. Spectra are not changed.
2. **Noise.** Local rms of the filtered exposure-difference images; with one exposure, the variance of the white image
   with the shared-fibre factor. The filter is gap-aware (the kernel average of the data under it), and the only mask
   is what lies outside the field outline.
3. **Large objects first:** the median of the image in a circle of radius 2 PSF widths, no deblending.
4. **Everything else:** SEP on the image minus that median, once without and once with its default deblending. The
   detection at the centre of a large object is part of it.
5. **Blends.** No spectrum is altered to separate sources and no pixel is taken from a region. Every region found without
   deblending is a patch with all its pixels, or part of the large object it lies on. A component of it (or a detection on
   a large object) is a patch of its own, sharing those pixels, only when the split is secure: its peak is more than one
   PSF width from the others, stands above the highest saddle towards them by the detection threshold, and by 2 sigma in
   the image of each arm separately (so never with one arm). Otherwise the region alone, flagged "possible blend".
   Not yet used as evidence: a second secure redshift, a Gaia star with parallax or proper motion.
6. **Area:** the region joined with one PSF-wide circle at the centre (the circle takes no pixel of another patch). It is
   marked truncated where it touches the edge of the field. PSF: measured on the image, between 2.6 arcsec (the fibre)
   and 5.

Thresholds are the lowest, not below the Gaussian value, with at most 0.5 false detections per field on the
exposure-difference images, counted where the real image shows no source: the rate says nothing about places on bright
sources. `SEG2D_SUMMARY` records the thresholds, the detections on noise images that fall on real ones, and the gate of
every exposure.

**The table row** of a detected area carries the smallest ellipse around it (every pixel corner inside; `RA_icrs`,
`DEC_icrs` are the centre of the ellipse, `A_world`, `B_world` its full axes), set after the field rules have run. ExGal
and Gal extract that ellipse as it is, with no size factor, so a patch takes what else lies inside it: the log gives per
patch the share of the ellipse outside the area and the other patch centres it holds. Exclusions use the type `M` rows,
which cut every patch of the field, so they are only for what no patch should contain. What uses these columns sees the
larger ellipse: the classification circle sits at its centre; the cube preview draws it; seg3d's "inside an existing
patch" test should use the area instead (`aps_ifu_patchmap.PatchRegions.area_mask`; not yet changed there).

The patch map (switched on with it) carries the areas (`AREA`, `RULE` = large or compact, `TRUNCATED`, `PARENT` = id
of the patch it is inside, else 0, `BLEND`). Fluxes of a patch and of one inside it must not be added: they share
spaxels. Rows
without an area (the field row, seg3d rows, masks) are unchanged. Classification still extracts its own small circle.
Not done: light weights in the spectra.

### Fibre positions on the cube

A single exposure has TARGRA/TARGDEC and FIBRERA/FIBREDEC. Where they agree, nothing is done. Where they differ
(aps_ifu_positions) the fibres are placed by the pair the cube itself was built with, the observation is reported, and
the patch tables carry `APSPOSOF`, `APSPOSCU`, `APSPOSPL`, `APSPOSGE` (the pair the plate geometry supports),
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
