# Configuration: first-time setup

PyAPS keeps **no** installation-specific values in git. The repository carries *templates* (`*.example`);
every installation copies them to a local, git-ignored name and fills in its own values. The local files are
never committed (they are listed in `.gitignore`), see [PUBLIC_HYGIENE.md](PUBLIC_HYGIENE.md).

| Template (tracked) | Copy it to (local, ignored) | Needed for |
|---|---|---|
| `configs/script_params.yaml.example` | `configs/script_params.yaml` | `aps_runner` and every module started through it (`--config_file configs/script_params.yaml`) |
| `configs/explorer.env.example` | `configs/explorer.env` (`chmod 600`) | the explorer server / Docker deployment (shared secret, upstream URL, default data folders) |

Other host-local names that are ignored by git and must never be committed: `configs/PyAPS_dms_config*`
(database connection of the optional, separately maintained database tooling), `configs/script_params_*.yaml`, `configs/*.bak`,
`configs/*.orig`, `configs/ACTIVE_SITE`, `configs/pyaps_site.env`, `configs/*.local.*`, any `*.env`.

## Steps

```bash
cp configs/script_params.yaml.example configs/script_params.yaml
cp configs/explorer.env.example       configs/explorer.env && chmod 600 configs/explorer.env   # only if you run the explorer
$EDITOR configs/script_params.yaml configs/explorer.env       # fill in every value (see below)
python tools/check_config.py                                  # lists every <...> still unfilled, every ${VAR} not set
```

`tools/check_config.py` exits non-zero until the local files are complete. It also refuses a local file that
git tracks.

## What to enter

Placeholder conventions: `<...>` = a value you must supply, `${PYAPS_HOME}` = root of your PyAPS working
tree (exported, or defaulted by `aps_runner` to the checkout), `<env_suffix>` = see below.

**`configs/script_params.yaml`**

| Key(s) | Enter |
|---|---|
| `PyAPS_DIR` | leave as `${PYAPS_PKG_DIR}` (the folder with the `aps_*.py` modules, set by the runner) |
| `PyAPS_RES`, `CS_RES`, `PyAPS_CAT`, `PyAPS_CAL`, `PyAPS_XML` | the folders for L2 results, CS results, catalogues, calibration files and XML, normally `${PYAPS_HOME}/PyAPS_data/<name><env_suffix>` (`PyAPS_data` is a git-ignored directory or a symlink to the data volume). Replace `<env_suffix>` (below) |
| `PyAPS_CONFIG`, `PyAPS_EXGALCONFIG` | normally unchanged (`${PYAPS_HOME}/configs`, `.../ExGal_configs`) |
| `templates_*`, `IFU_templates_*`, `SQ_templates`, `FESWI_*` grids | where your template libraries live (default: under `${PYAPS_HOME}/PyAPS_templates`, a git-ignored directory or symlink). `templates_RVS` is also what the RVS jobs use: the job scripts export it as `PYAPS_RVS_TEMPLATES`, which `template_lib: '${PYAPS_RVS_TEMPLATES}'` of `configs/rvs_config.yaml` refers to. A missing directory stops the job with an error naming this key; there is no fallback location |
| `FERRE_EXE`, `FESWI_path`, `SQ_model`, `config_RVS` ... | location of the external programs / models (default: under `${PYAPS_HOME}/externals` and `${PYAPS_HOME}/CS`) |
| `use_venv`, `venv_path` | `'True'` plus the activate script if generated scripts must activate a virtual environment |
| `*_RR`, `*_RVS`, `*_FR`, `*_ExGal`, `IFU_*`, `SQ_*`, `FESWI_*`, `SPACE_*`, `AMY_*` ... | per-module processing defaults (booleans and numbers as quoted strings). The shipped values are the project defaults; change them only to change processing behaviour |

**`<env_suffix>` (development and production side by side).** Production uses the plain data-tree names
(`L1`, `L2`, `CS`, `CAT`, `CAL`, `XML`). A development environment on the same machine uses the same names
with a `_dev` suffix (`L1_dev`, `L2_dev`, `CS_dev`, `CAT_dev`, `CAL_dev`, `XML_dev`). In the local file replace
`<env_suffix>` by nothing (production) or `_dev` (development). A development environment must never point at a
production tree. The same applies to the result database of the optional DMS tooling: use `<db_name>` for
production and the same name with the `_dev` suffix for development, and never configure a development install
with the production database name.

**Settings files of the observing modes.** `configs/ExGal_configs/<MODE><RES><binning>.json` (`LIFULR11.json`, `MIFUHR21.json`,
`MOSLR11.json`, ...) hold the settings that depend on the mode. The runner picks the file from the headers of the input. The files of LIFU and mIFU have
the same keys, those of MOS among themselves too. For an IFU key that stands in both, the order is: **settings file of the mode, then `script_params.yaml`, then
the default of the code**. A key that is missing in both is no error.

### IFU segmentation

Values: LIFU / mIFU. All are in the settings files of the modes (except `seg2d` and the last three rows) and in `script_params.yaml`.

| Key | LIFU | mIFU | Meaning |
|---|---|---|---|
| `seg2d` | `True` | `True` | find the sources of the field (`script_params.yaml` only). `False`: one patch over the whole field, or the one of a given patch file |
| `seg2d_white_src` | `APS` | `weave` | white-light image: `APS` made from the calibrated spectra (needed by the local contrast), `weave` the collapsed image of the L1 file |
| `seg2d_extract` | `True` | `False` | `False`: the whole bundle is one patch |
| `seg2d_exclude_ctarg` | `True` | `False` | leave the whole-field target out when sources are found |
| `seg2d_star_mask` | `True` | `False` | mask moving Gaia stars before the detection and leave them out of the spectra of the object they lie on ([aps_ifu_gaia.md](aps_ifu_gaia.md)) |
| `TARGET_SNR` | `None` | `None` | S/N of a Voronoi bin in ExGal, with the noise of shared fibres. `None`: 7.5, 15, 20 or 30, the nearest to the 90th percentile of the S/N in the patch (limits 11.25, 17.5 and 25). A number is used as it is |
| `TARGET_SNR_GAL` | `None` | `None` | the same for Gal, used only with `VORONOI_GAL` = 1 (shipped: 0) |
| `seg2d_single_line_patches` | `False` | `False` | `True`: a source seen in one emission line only is a patch. `False`: it is listed in `<head>_seg2d_candidates.fits` |
| `seg3d` | `True` | `False` | look for sources with two or more emission lines on the sky that no patch covers, and add them as patches ([aps_ifu_seg3d_residual.md](aps_ifu_seg3d_residual.md)). LIFU with full dithering; skipped otherwise |
| `seg2d_search_gaia`, `seg2d_mask_stars` | `False` | `False` | the simple Gaia match of version 2.0; not used when `seg2d_star_mask` is on |
| `seg2d_ext_thresh`, `seg2d_minarea`, `seg2d_deblend_nthresh`, `seg2d_radii_factor` | `None`, `None`, `4`, `8.0` | same | the SEP pass with ellipses, used for fields with missing dither steps ([aps_ifu_prepare.md](aps_ifu_prepare.md)) |
| `cube_pm_fix` | `False` | `False` | move the position of a cube whose telescope pointing lacked the proper motion of the target ([aps_cube_corrections.md](aps_cube_corrections.md)) |
| `fibre_placement` | `FIBRE` | `FIBRE` | pair of position columns that places a fibre on the cube: `FIBRE`, `TARG`, or `auto` = the pair the cube was built with |
| `BIAS_PPXF` | `None` | `None` | penalisation of the stellar kinematics fit (`None`: chosen by pPXF); also in the MOS files. Settings file only |
| `EBmV_MAX` | `4.0` | `4.0` | largest E(B-V) of the SFD map (mag) that is used to correct a spectrum for Galactic dust in ExGal; above it the spectrum is not corrected and the header says so ([aps_rr.md](aps_rr.md)); also in the MOS files. Settings file only |
| `IFU_patch_workers` | `auto` | `auto` | patches that ExGal and Gal process side by side in the CPUs of the job |
| `use_linemasks_FR`, `linemask_FR` | `True`, `fr_lm_v001.csv` | same | line mask of FERRE, high resolution only; the keys of the MOS fits ([aps_ferre.md](aps_ferre.md), 6.3 and 13). `script_params.yaml` only. Off if a key is left out |
| `pca_grids_FR`, `regrid_FR` | `True` | `True` | FERRE with PCA grids (the full grid where there is no PCA version), and spectra on the pixels of the grid ([aps_ferre.md](aps_ferre.md), 4.4 and 4.5); MOS and IFU. Off if the key is left out |

`aon_threshold` (4.0) is in the emission line list, `configs/ExGal_configs/ppxf-emission-lines.yaml`, used by all modes: the amplitude/noise from which an emission line
is subtracted before the line strengths are measured. If H-beta reaches it, the other fitted Balmer lines of that spectrum are subtracted too
([aps_ifu_ExGal.md](aps_ifu_ExGal.md)).

To go back to one SEP pass with ellipses for a survey, set `seg2d_white_src: "weave"`, `seg2d_star_mask: "False"` and `seg3d: "False"` in its settings file.

### Settings removed in 2.1

What these keys chose is replaced and is switched in the code only. **They may stay in an existing file, a job script or a command: they are named in the log
(`INFO: settings that are no longer used, ignored in ...`) and ignored.** The list is `aps_common_args.REMOVED_SETTINGS`.

| Removed | Replaced by |
|---|---|
| `seg3d_lmin`, `seg3d_lmax`, `seg3d_threshold`, `seg3d_spatial_bin`, `seg3d_min_npix`, `seg3d_sky_mask_min_A`, `seg3d_continuum_method`, `seg3d_ivar_calibration`, `seg3d_fig`, `seg3d_group_radius_px`, `seg3d_merge` and every `seg3d_merge_*` | the new `seg3d`, which has the one switch |
| `seg2d_aps_thresh`, `seg2d_deblend_mode`, `seg2d_deblend_params`, `seg2d_max_targets` | fixed values of the SEP pass |
| `seg2d_region`, `seg2d_mode` and the other `seg2d_*` options that were in development only | the local contrast |
| `patch_map` | written whenever patches have areas |
| `rr_profile` and the environment variable `APS_RR_PROFILE` | the measured Redrock settings |

**`seg3d` has a new meaning:** in 2.0 it switched the search on the binned cube, now the search on the fibres.

**`configs/explorer.env`** (reference for every variable: [aps_explorer.md](aps_explorer.md))

| Key | Enter |
|---|---|
| `PYAPS_EXPLORER_MULTI_SESSION` | `1` for any shared server |
| `PYAPS_EXPLORER_REQUIRE_WEAVEOR_AUTH` | `1` to accept only signed tokens from your upstream app, else `0` |
| `PYAPS_EXPLORER_WEAVEOR_SECRET` | a long random secret shared with the token-issuing app (`python -c "import secrets; print(secrets.token_urlsafe(48))"`); different for every environment |
| `PYAPS_EXPLORER_WEAVEOR_URL` | https URL of the upstream app (or remove the line) |
| `PYAPS_EXPLORER_WEAVEOR_TOKEN_MAX_AGE` | seconds a token stays valid (default 300) |
| `PYAPS_EXPLORER_URL_PREFIX` | sub-path when sharing a reverse-proxied host (or remove the line) |
| `PYAPS_EXPLORER_DEFAULT_CALDIR`, `..._CATDIR` | calibration / catalogue folders as seen by the server process |
| `PYAPS_CONFIGDIR` | writable persistent config/cache folder (needed when `configs/ExGal_configs` is not shipped) |
| `PYAPS_EXPLORER_IDLE_TIMEOUT_MINUTES`, `..._SESSION_TTL_SECONDS` | session housekeeping (defaults 10 and 14400) |

The local files are ignored by git. **Never commit them, never paste their contents into issues or pull
requests.** If a secret ever leaves the machine, rotate it.

## Migrating an existing installation (script_params.yaml used to be tracked)

Before this change `configs/script_params.yaml` was a tracked file that each host edited in place; it is now
the ignored local copy of `configs/script_params.yaml.example`. A plain `git pull` on a host that modified the
file stops with *"Your local changes ... would be overwritten"*, and on a host that did not modify it git
deletes it. Use these steps, one host at a time, from the PyAPS working tree (`$PYAPS_HOME`):

```bash
cd "$PYAPS_HOME"
# 1. Back up the live file OUTSIDE the repository, with a timestamp
cp -p configs/script_params.yaml ~/script_params.yaml.bak.$(date +%Y%m%d-%H%M%S)
ls -l ~/script_params.yaml.bak.*                      # confirm the copy exists and is not empty

# 2. Put the tracked file back to the committed content so the pull cannot conflict
#    (your values are safe in the backup)
git checkout -- configs/script_params.yaml

# 3. Update (fast-forward only: stops instead of merging if the branch diverged)
git pull --ff-only                                     # removes the tracked file, adds ...yaml.example and the new .gitignore

# 4. Restore the local file from the backup (git removed it in step 3)
cp -p ~/script_params.yaml.bak.<timestamp-from-step-1> configs/script_params.yaml

# 5. Optional: bring new template keys/comments across, comparing your file with the template
diff configs/script_params.yaml.example configs/script_params.yaml | less

# 6. Confirm: the working tree is clean and the file is ignored
git status                                             # must report: nothing to commit, working tree clean
git check-ignore -v configs/script_params.yaml         # must name the .gitignore rule
python tools/check_config.py configs/script_params.yaml
```

The data-tree keys (`PyAPS_RES`, `CS_RES`, ...) in your restored file already carry the right
(`_dev` or plain) names for that host: keep them as they are. If step 3 reports other local modifications,
stop and sort them out first (`git status`, `git diff`); do not use `git stash` or `git reset --hard` for this.
After the last host is migrated no host edits tracked configuration files any more.
