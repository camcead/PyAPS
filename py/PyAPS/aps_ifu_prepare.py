"""
=====================

APS tools for WEAVE IFU analysis
"""


import os
import shutil
import sys
from pathlib import Path

import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import glob
import json
import logging
import traceback
import urllib.request
from copy import deepcopy
from multiprocessing import Process, Queue

import astropy.units as u
import pandas as pd
import sep
from astropy.coordinates import FK5, ICRS, SkyCoord
from astropy.io import ascii, fits
from astropy.table import Table, hstack, vstack
from astropy.utils.data import get_pkg_data_filename
from astropy.wcs import WCS, utils
from astropy_healpix import HEALPix

# for photutils > 1.5
from photutils.aperture import CircularAperture, aperture_photometry
from reproject import reproject_interp
from scipy.interpolate import interp1d

import PyAPS
from PyAPS import aps_constants, aps_ifu_beam, aps_ifu_collapse, aps_ifu_patch_status, aps_ifu_patchmap
from PyAPS import aps_ifu_parentz, aps_ifu_positions, aps_ifu_skyqc
from PyAPS.aps_L2merge import ifuExGalL2merge, ifuGalL2merge
from PyAPS.aps_rr import rrweave_worker
from PyAPS.aps_rvs import proc_rvs
from PyAPS.aps_utils import (
    NoSpectraError,
    APSOB,
    read_l1_collapse,
    apply_redshift_to_fwhm_corrected,
    aps_ids_class,
    fix_non_unicode_string,
    gen_targlist,
    index_in_class_patch,
    l1_fileinfo,
    makeR,
    none_or_str,
    print_args,
    str2bool,
)
from PyAPS.aps_common_args import build_common_parser, resolve_common_args
from PyAPS import IFUExGalPrepare as IFUExGalPrepare
from PyAPS import MOSExGalPrepare as MOSExGalPrepare
from PyAPS import ExGalPrepare as ExGalPrepare
from PyAPS import ExGalutil
from PyAPS.apsPlot.export import write_image
from PyAPS.apsPlot.region_plot import plot_region
from scipy import ndimage
from PyAPS import aps_cube_corrections
from PyAPS import aps_ifu_exclusion
from PyAPS.aps_ifu_size import STAR_MASK_FLAG, mask_rows_of
from PyAPS.apsPlot.source_detection import build_figure as _build_source_detection_figure
from PyAPS.apsPlot.source_detection_3d import build_figure as _build_source_detection_3d_figure
from PyAPS import aps_ifu_layered, aps_ifu_membership, aps_ifu_segment, aps_ifu_sources
from PyAPS import aps_ifu_gaia
from PyAPS import aps_ifu_deblend
from PyAPS import aps_ifu_starmask
from PyAPS import aps_ifu_coldhot
from PyAPS import aps_ifu_touch
from PyAPS import aps_ifu_starlight
from PyAPS import aps_ifu_lines
from PyAPS import aps_ifu_seg3d, aps_ifu_seg3d_residual

# for photutils <=1.5
# from photutils import CircularAperture, aperture_photometry



APSVERS = PyAPS.__version__

# PHYSICAL CONSTANTS and global parameters
Clight = 299792.458  # km/s
## set default value for error of badpixels/badspaxels
large_error = aps_constants.large_error

#################################################
"""
aps_ifu_prepare.py
Python code for preparing APS IFU data





versions:
 3.1 By A. Molaeinezhad (IAC, July 2020)
 3.2 By A. Molaeinezhad (IAC, October 2020)
 3.3 By A. Molaeinezhad (CASU, May 2021)
 3.5 by A. Molaeinezhad (CASU, June 2021) - New version (fully reshuffled and modified)
 4.0 By A. Molaeinezhad (CASU, Aug 2022)
 4.1 By A. Molaeinezhad (CASU, May 2023)
 4.2 By A. Molaeinezhad (CASU, Feb 2024)
 4.3 By A. Molaeinezhad (CASU, Feb 2024)
 4.4 By A. Molaeinezhad (CASU, Feb 2024)
 4.5 By A. Molaeinezhad (CASU, April 2024)
 4.6 By A. Molaeinezhad (CASU, June 2024)
 4.7 By A. Molaeinezhad (CASU, August 2025)
 5.0 By A. Molaeinezhad (CASU, June 2026)
NOTES:


TODO list:

Example:

History:

11 Feb 2020: Update velscale_ratio for both Gandalf and PPXF to 1 (in IFUExGalPPXF and IFUExGalGANALF)
As we noticed, sometimes, depends on the length of templates we are using, Gandalf fails to convolve
the templates (function convolve_templates_new in the gandalf_util.py)
with verlscale_ratio = 2, simply because the length of template array is odd and not compatible with
the even velscale_ratio that you have set by default. I just noticed since Jan 2019, Michele has updated
the PPXF code (which uses the same method/approach to deal with the templates as GANDALF) to avoid
this and has changed the default velscale_ratio  to 1.0.  That is why PPXF, can handle this with no problem.
If you check the convolve_gauss_hermite function in the gist_util.py of the latest version of
PPXF, you can see that he mentioned this issue.
To fix this, (inspiring from the latest version of PPXF), in gandalf_utils.py we changed:
npad = fftpack.next_fast_len(templates.shape[0])
to:
npad = 2**int(np.ceil(np.log2(templates.shape[0])))
However, I'm still not sure if it fix all problems mentioned above.

11 Feb 2020: Please note, as error array is affected by Voronoi Binning
 and the error after Voronoi binning is av_err_spec = np.sqrt(np.sum(error[:,k],axis=1))
 we use 0.95 * np.sqrt(error_limit) as our error limit to mask CCD gaps
 where 0.95 is 2 sigma around this value
 In MOS mode, in opposite to IFU, we usually do not run VORONOI
 So, we do not expect the error to be affected.
 Just to make sure we are on the safe side, for MOS mode we also use sqrt(error_limit) instead
 of error_limit.

 29 July 2020: Added redshift measurement to the code. A bunch of changes have been made in aps_utils and aps_rr to support this.

29 July 2020: converted from old aps_ifu.py (function mode) into this general APS-friendly structure (By A. Molaeinezhad)


31 August 2020: Since PPXF (VERSION > 7.0), ppxf does not include bvls_solve function. Therefore, to make sure the code is compatible with the latest version
            of PPXF, we added this function to the gandalf_util.py
31 August 2020: Added support to PPXF version> 7.0
31 August 2020: Now PyAPS is independent of the GITS pipeline.
16 October 2020: Now, velscale is a free parameter to be set by user (through the configuration file). If empty/None/Null, if will be
                estimated by the code itself (Suggested by Stefano).
20 Oct 2020: in-line documentation updated
18 May 2021: new parameters added (safe_mask_gaps) to mask gaps (read from lookup table)
** [NEW VERSION] **
20 July 2021: New version (including 2d segmentation and classification)
** [NEW VERSION] **
09 Dec 2021: prepareSpectralTemplateLibrary module has been fully upgraded:
            1- It accepts WEAVE FORMAT (.npy) templates
            2- SSP parameters can be extracted
            3- PCA compressed templates added. Now you can use PCA compressed grids for kinematics
            4- The way the code handle wlranges of templates have been significantly improved
09 Dec 2021: A keyword called PCA added to the config file, to trigger PCA mode
09 Dec 2021: Again we have separated ExGalPrepare module for IFU and MOS. From now on, we have two separate IFUExGalPrepare and MOSExGalPrepare
27 Jan 2022: Confits files for all possible binning modes added
27 Jan 2022: configs file directory updated to configs/ExGal_configs (which contains all necessary configs for EXGAL modules)
27 Jan 2022: [CAUTION: NOT TESTED PROPERLY] A new definition for velscale has been added. Now we have an array of velscale instead of a single value. The way we measure it, has been extracted from Capellari's codes.
30 Jan 2022: new velscale method [previous tweak on 27 Jan 2022] tested.
30 Jan 2022: Spotted an error due to exception handling of prepareSpectralTemplateLibrary in the IFUExGalGANDALF. Now the except only catches the very specific errors. Not all warnings and errors.
            The same has been added to MOSExGalGandalf (Not fully tested yet).
01 Feb 2022: And return has been added to the end of worker functions to avoid getting stuck while the job is running through SLURM and it sticks after it finished.
05 Feb 2022: in ifu_class, we replace missing values of the patch_table with nan (since ASTROPY 5.0.1 missing values are non NAN by default and are masked )
10 Feb 2022: To make sure plotting routine works properly, you should have the following packages (dvipng texlive-latex-extra texlive-fonts-recommended cm-super)
            On Ubuntu: sudo apt-get install dividing texlive-latex-extra texlive-fonts-recommended cm-super
16 Feb 2022: A new parameter (exgal_only) added. If set to True, if only proceed with Exgal sources. Otherwise, it (temporarily) treats Galactic sources like ExGal ones.
16 Feb 2022: the worker code updated. From now on, even if we have a galactic source, it always create a fits L2 file (but with empty results ext).
16 March 2022: A bug fixed in MOSExGalGANDALF and IFUExGalGANDAL. Now, EBMV and ERR_EBMV only measured once, and not for each index.
16 March 2022: For_error set to 1 in all config files.
30 Aug 2022: Galactic module (ifu_Gal) added. It runs RVSPECFIT and FERRE on each pixel set to be galactic (in param file or based on classifier)
30 Aug 2022: ifu_ExGal module updated. Several new keywords and params added to the function. Manual updated.
19 Dec 2022: We temporarily set crr (CosmicRay rejection) to True. (for the FL data)
2 May 2023: Following the discussion with Scott, LS mode for LS module updated to ADAPTED to broadening the spectra to LIS resolution
3 May 2023: LS module broadening the spectra to LIS resolution but WITHOUT considering the sigma coming out of PPXF
16 Oct 2023: Support for multiple z/class enteries added. index_in_class function added to the aps_utils to extract z/calss info based on the targeted_class
02 Feb 2024: UAPSID added to this to be reflected in the primary header of the final products(APS fits files)
09 Feb 2024: seg2d_exclude_ctarg keyword added to control if the central target after extraction of at least one target source must be excluded or not
11 Feb 2024: update_patch_table function added to update/break the patch_table in case mpre that one class is presented for a target
11 Feb 2024: seg2d_exclude_ctarg is not presented in both prepare and run mode in the script generator
15 Feb 2024: counting number of scuessfull and failed runs for each module (Gal/ExGal) to check if all jobs failed or not and report it back to slurm
23 Feb 2024: skip central target in case of being classified as 'Galactic source' and at least one other target is detected (it means we deal with seg2d results not just the central field)
23 Feb 2024: fix_non_unicode_string function added to the aps_util to handle  possible not unicode strings, especially in targ[class]
26 Feb 2024: using mean instead of median to calculate signal in each cube elements (in faint targets, most of pixels are zero so median is always zero).
26 Feb 2024: If the first try to do votonoi binning failed, we continue with another run without voronoi binning by setting min_snr to 0.0
26 Feb 2024: LSF files for IFU mode updated
19 Feb 2024: Following WEAVEQAG-34 ticket reported on 16 April 2024 by Scott about wrong SNR calculation for IFU. we made the following changes
            given that aps_util already masked bad ivars (zero and negatives) and changed them to 1.0/(large_error**2), we consider those pixels
             with values < 90% of this 1.0/(large_error**2 as our mask (mask_tgs) we only use the nomask targets for SNR calculation
19 Feb 2024: two new functions called read/write_ascii_patchfile added to properly read/write the ascii patch files
22 Dec 2022: set crr (CosmicRay rejection) to False. (check history on 19 Dec 2022)
22 Dec 2022: update the SNR below target secianrio. Fixing a bug in related to binNum in ifuExGal
08 June 2024: A dynamic target_snr introduced to deal with large number of spaxels, in cases that SNR is very high
              There is also a worse-case-senario handler that set the target_snr to 0.0 to avoid breaking the code
13 June 2024: update_patch_table function updated to start the new ID from 1, if the central target is already excluded
25 June 2024: fixed a major bug in the SNR calculation. Now use RMS for error calculation.
06 August 2024: in voronoi_2d_binning function, we set cvt to False, as it was introducing some errorr in the tesselation process:
        File "<VENV_DIR>/lib/python3.11/site-packages/vorbin/voronoi_2d_binning.py", line 283, in _cvt_equal_mass
            diff2 = np.sum((xnode - xnode_old)**2 + (ynode - ynode_old)**2)
                            ~~~~~~^~~~~~~~~~~
        ValueError: operands could not be broadcast together with shapes (4169,) (4170,)
06 Aug 2024: in case we are dealing with collapsed spectra for classification and redishift determination,
        it is recommended to deploy cosmic ray cleaning code, as stacking too many spectra together, increase the chance of dealing with cosmic rays
12 Sept 2024: reference_SNR updated. Also now we use the 3rd quantile instead of the mean to find the best SNR or the voronoi
12 Sept 2024: In case of highredshift targets, we modify the working wavelenght ranges for PPXF and GANDALF, introding new parameters called HZ_LMIN/LMAX_PPXF/GANDALF
5 Nov 2024: In case of no overlap between spectra and template, we geneate mock PPXF outputs, readable by Gandalf and LS
5 Nov 2024: In case of no overlap between spectra and template, we geneate mock Gandalf outputs, readable by LS
5 Nov 2024: Gandalf is now supporting no ppxf output scenario.
29 Nov 2024: added resort keyword to update_patch_table to make sure the final output is always sorted based on area of the path to make sure always the biggest patches are lower id
29 Nov 2024: also update the path_area for ifu_ExGal to make sure it double the radius if the path is the only target or if the area is more than half the area of the field
29 Nov 2024: reference_SNR updated to start from 20 instead of 10 (following the discussion with Jesus on Nov 2024)
02 Jul 2024: Spatial binning added to the code. It is now possible to spatially bin the spectra before the voronoi binning, if SPBIN_SIZE param in config is set.
1 Aug 2025: Major upgrade to the code. Now it is fully adopted PPXF for the emi emission line analysis, instead of GANDALF.
            This is a major change, as it is now using the same PPXF code for both
14 Aug 2025: caldir, catdir and IFU_config_dir added to inputs. So it can now generate LSF from the L1 calibrations insated of default resolution
14 Aug 2025: New LSF implementation based on L1 calibrations added
24 Oct 2024: New Surface brighness adoptive filter added to both ifu_Gal/ExGal to ged rid of junks in outer parts with very low SB
05 June 2026: class_templates_ARC added to the config file to allow using arc lamp spectra as templates for classification and redshift measurement. This is specially useful for high redshift targets, where we do not have enough overlap between the spectra and the templates.
12 June 2026: the IFU code split into Gal, ExGal, prepare and utils parts. It makes things easier to debug and also to imporve
12 June 2026: Several new parameters for adaptive set of params added to the iFU pipeline
"""

##################################################################################################################################################
"""

Usage for interactive debugging
--------------------------------
  # Step 1: run preparation only
  prep = ifu_worker_prepare(
      infiles=[...], headname='WA', outpath='/tmp/out/',
      patch_file=None,          # triggers seg2d + classification
      seg2d=True, class_patch=True,
      class_templates='/templates/RR/', ...
  )

  # Step 2: inspect / tweak
  print(prep['wp_table'])
  prep['wp_table']['Z'][0] = 0.05   # manual override example

"""



########################################

# Function to convert multidimensional column to CSV
def _float_or_none(value):
    return None if str(value).strip().upper() == "NONE" else float(value)


def _record_seg3d_failure(path, message):
    """the candidate file of a failed seg3d run: no rows, and the reason in its header (SEG3DERR)"""
    table = aps_ifu_seg3d.candidates_to_table([], None)
    table.meta["SEG3DERR"] = message.encode("ascii", "replace").decode()[:60]
    try:
        table.write(str(path), overwrite=True)
    except Exception:
        traceback.print_exc()


def convert_to_csv(column):
    if isinstance(column[0], (list, np.ndarray)):
        return [','.join(map(str, arr)).replace('"', '') for arr in column]
    else:
        return column
########################################
def write_ascii_patchfile(patch_table, patch_output):
    # Create a new table with multidimensional columns converted to CSV
    ready_to_csv_patch_table_temp = {col_name: convert_to_csv(patch_table[col_name]) for col_name in patch_table.columns}
    ready_to_csv_patch_table = Table(ready_to_csv_patch_table_temp)
    ascii.write(ready_to_csv_patch_table, Path(patch_output) , overwrite=True,quotechar=' ', delimiter=' ', format="commented_header")

########################################

def read_ascii_patchfile(patch_file):
    #read ascii patch files
    # Define the column names
    column_names = ['id', 'RA_icrs', 'DEC_icrs', 'A_world', 'B_world', 'angle', 'flag', 'type', 'Z', 'ZERR', 'ZWARN', 'CLASS']


    # Read the file into a pandas DataFrame
    df = pd.read_csv(patch_file, sep='\\s+', comment='#', header=None,names=column_names)

    # Convert the last column to a list
    df['CLASS'] = df['CLASS'].str.split(',')
    df['Z'] = df['Z'].apply(lambda x: np.array(list(map(float, x.split(',')))))
    df['ZERR'] = df['ZERR'].apply(lambda x: np.array(list(map(float, x.split(',')))))
    df['ZWARN'] = df['ZWARN'].apply(lambda x: np.array(list(map(float, x.split(',')))))

    # Convert the DataFrame to an Astropy Table
    patch_table_temp = Table.from_pandas(df)


    # Given that normal fits file cannot handle arrays as object, we first create empty arrays for Z,ZERR,ZWARN,CLASS
    # and fill them with values from the converted df and then, stack them into that to make a proper table which is
    # convertible to fits file

    # get number of rows
    lpt = len(patch_table_temp)
    # and get number of elements in those entries which are array (object)
    _class_ntop=len(patch_table_temp[0]['CLASS'])

    # create the placeholder for these new part of the table
    patch_table_class = Table([ [[np.nan] * _class_ntop for _ in range(lpt)], [[np.nan] * _class_ntop for _ in range(lpt)] , [[np.nan] * _class_ntop for _ in range(lpt)], [[''] * _class_ntop for _ in range(lpt)] ], names=('Z','ZERR', 'ZWARN', 'CLASS'), dtype=('float','float', 'float', 'U18'))

    # fill the patch_table_class with values from patch_table_temp
    for colnames in ['CLASS', 'Z', 'ZWARN', 'ZERR']:
        for row_i in range(0,lpt):
            for col_i in range(0,_class_ntop):
                patch_table_class[row_i][colnames][col_i] = patch_table_temp[row_i][colnames][col_i]

    # and stack part of patch_table_temp with patch_table_class
    patch_table = hstack([patch_table_temp[['id', 'RA_icrs', 'DEC_icrs', 'A_world', 'B_world', 'angle', 'flag', 'type']], patch_table_class])

    return patch_table

##########################################
def update_patch_table(patch_table, class_lists=[ ['GALAXY','QSO'], ['STAR','WD'] ] , debug=True, ctarg_excluded = False, resort=True):
    """
        update/break the patch_table in case more that one class is presented for a target.
        for each row in original patch table, we loop over each group of classes in class_lists
        and generate a new row for each claas-item for each row in original patch_table
        Note: You can use the  class_lists=[ ['GALAXY'],['QSO'], ['STAR','WD'] ] to seperate QSO and GALAXIES
    """

    # mask rows made from the star catalogue: kept once, outside the area sort, numbered after the targets
    is_mask = np.array([str(r['type']).strip() == 'M' and float(r['flag']) == aps_ifu_gaia.MASK_FLAG
                        for r in patch_table], dtype=bool)
    if is_mask.any():
        targets = update_patch_table(patch_table[~is_mask], class_lists=class_lists, debug=debug,
                                     ctarg_excluded=ctarg_excluded, resort=resort)
        first = (int(np.max(targets['id'])) + 1) if len(targets) else 1
        masks = Table()
        masks['id'] = np.arange(int(is_mask.sum())) + first
        for name in ['RA_icrs', 'DEC_icrs', 'A_world', 'B_world', 'angle', 'flag', 'type']:
            masks[name] = patch_table[name][is_mask]
        # split rows carry one class each: the mask rows get the same empty values
        for name in ['Z', 'ZERR', 'ZWARN']:
            masks[name] = np.full(len(masks), np.nan)
        masks['CLASS'] = np.full(len(masks), '', dtype='U18')
        return vstack([targets, masks], metadata_conflicts='silent') if len(targets) else masks

    from PyAPS.aps_ifu_utils import decode_class     # aps_ifu_utils imports this module

    index_in_class_patch_dict= dict()
    for i_cl, cl in enumerate(class_lists):
        index_in_class_patch_dict[i_cl] = index_in_class_patch(patch_table, cl, ids=None, ncchar=2)


    # given that id =0 is reserved for Central target with no segmentation, we check if excluding ctarg is already happend or not
    # if so, we start from 1 for the new id. Otherwise, if C target is present, we start from 0
    if ctarg_excluded:
        new_id =1
    else:
        new_id=0

    new_patch_list = []
    # first loop over each row in the original patch_table
    for i_pte, pte in enumerate(patch_table):

        if debug:
            print(f"DEBUG: Processing the row={i_pte} id={pte['id']} of the original patch table")
        # now for each row in original patch table, we loop over each group of classes in class_lists
        # and generate a new row for each claas-item for each row in original patch_table
        kept = False
        for index_in_classX_key, index_in_classX_value in index_in_class_patch_dict.items():
            if debug:
                print(f"DEBUG: Processing all classtypes={class_lists[int(index_in_classX_key)]}")

            targX  = index_in_classX_value[pte['id']]

            new_row = dict()
            # we only proceed with flag= 0 from index_in_class_patch: means found that specific classtype in the class array
            # also for Mask type, as we do not care about z info, we ignore this check
            if (targX['flag'] == 0) or (pte['type']=='M'):

                new_row['id'] = new_id
                for fix_colname in ['RA_icrs', 'DEC_icrs', 'A_world', 'B_world', 'angle', 'flag', 'type']:
                    new_row[fix_colname] = pte[fix_colname]
                for arr_colname in ['Z', 'ZERR', 'ZWARN', 'CLASS']:
                    new_row[arr_colname] = targX[arr_colname]
                # also update the new_id
                new_id +=1

                new_patch_list.append(new_row)
                kept = True
        # no class of any group (a failed patch, see aps_ifu_patch_status): one row, so that it stays visible
        if not kept:
            new_row = dict(id=new_id)
            for fix_colname in ['RA_icrs', 'DEC_icrs', 'A_world', 'B_world', 'angle', 'flag', 'type']:
                new_row[fix_colname] = pte[fix_colname]
            for arr_colname in ['Z', 'ZERR', 'ZWARN']:
                new_row[arr_colname] = np.atleast_1d(pte[arr_colname])[0]
            new_row['CLASS'] = decode_class(np.atleast_1d(pte['CLASS'])[0])
            new_id += 1
            new_patch_list.append(new_row)
    if not new_patch_list:
        return patch_table[:0]
    updated_patch_table = Table(new_patch_list)

    # also making sure the biggest item is always the highest id
    if resort:
        _CLASS_PRIORITY = {"GALAXY": 0, "QSO": 1, "STAR": 2, "WD": 3}

        # Compute area
        area = np.array(
            updated_patch_table["A_world"] * updated_patch_table["B_world"],
            dtype=float,
        )

        # Compute class priority per row (first valid class slot)
        class_priority = []
        for row in updated_patch_table:
            cl = np.atleast_1d(row["CLASS"])
            c  = ""
            for v in cl:
                s = str(v).strip()
                if s.startswith("b'") and s.endswith("'"):
                    s = s[2:-1]
                s = s.upper()
                if s and s not in ("NAN", "NONE"):
                    c = s
                    break
            class_priority.append(_CLASS_PRIORITY.get(c, 4))

        class_priority = np.array(class_priority, dtype=int)

        # Primary: area DESC (-area ASC), secondary: class priority ASC; failed patches last, so
        # that the ids of the others do not depend on them. np.lexsort sorts by last key first
        failed = [decode_class(np.atleast_1d(row["CLASS"])[0]) in aps_ifu_patch_status.FAILED
                  for row in updated_patch_table]
        sort_idx = np.lexsort((class_priority, -area, failed))
        updated_patch_table = updated_patch_table[sort_idx]

        # Reassign ids in the new sorted order
        sorted_ids = sorted(updated_patch_table["id"])
        updated_patch_table["id"] = sorted_ids


    return updated_patch_table
##########################################

def gen_parms(infiles, IFU_config_dir, wlranges):
    l1_info        = l1_fileinfo(infiles, wlranges=wlranges, arms_ratio = None)

    of_infiles        = l1_info['infiles']
    of_obsmode        = l1_info['obsmode']
    of_res_mode       = l1_info['res_mode']
    of_camera         = l1_info['camera']
    of_xbin           = l1_info['xbin']
    of_ybin           = l1_info['ybin']
    of_mode           = l1_info['mode']
    of_setups         = l1_info['setups']
    of_srvys          = l1_info['srvys']
    of_wlranges_def   = l1_info['wlranges_def']
    of_wlranges_out   = l1_info['wlranges']
    of_resolution     = l1_info['resolution']
    of_obid           = l1_info['obid']
    of_obsdate        = l1_info['obsdate']
    # of_arms_ratio     = l1_info['arms_ratio']
    # Generate exgal_param filename (example MOSLR11.json)

    exgal_param = (of_mode+of_res_mode[0]+str(of_xbin[0])+str(of_ybin[0])+'.json').replace(" ",'')
    exgal_param = str(Path(IFU_config_dir).joinpath(exgal_param))

    return exgal_param


#############################################################
def ICRS2FK5(ra, dec, log=True):

    coords_Gaia = SkyCoord(ra=ra,dec=dec, unit='deg', frame=ICRS())
    coords_PS1 = coords_Gaia.transform_to(FK5(equinox='J2000'))
    ra_fk5 = coords_PS1.ra.value
    dec_fk5 = coords_PS1.dec.value

    if log:
        print("RA, DEC [ICRS, J2015.5] = %14.8f , %14.8f" %(ra, dec))
        print("RA, DEC [FK5, J2000]    = %14.8f , %14.8f" %(ra_fk5, dec_fk5))

    return ra_fk5, dec_fk5

#############################################################

def update_coord(infile, extn_list, keyword, value):

    for ext_i in extn_list:
        fits.setval(infile, keyword, value=value, ext=ext_i)
    return



#############################################################
# Following the email exchange with Scott about wrong coordinates of WA and WC IFU in OPR3b


def update_OPR3_coord(infile, extn_list):

    hdu = fits.open(infile)[6]
    wcs = WCS(hdu.header)

    wcs.wcs.CRVAL1
    wcs.wcs.CRVAL2

    c = SkyCoord(ra=wcs.wcs.CRVAL1, dec=wcs.wcs.CRVAL2, frame='fk5', equinox='J2015.5')
    c_icrs=c.transform_to('icrs')


    for ext_i in extn_list:
        fits.setval(infile, 'CRVAL1', value=c_icrs.ra.value, ext=ext_i)
        fits.setval(infile, 'CRVAL2', value=c_icrs.dec.value, ext=ext_i)

    return


##################################################################################################################
# plot_region now lives in PyAPS.apsPlot.region_plot, built on the shared
# WCS-aware image primitives (PyAPS.apsPlot.wcs_image) used across the
# PyAPS.apsPlot platform. Imported at module top as
# `from PyAPS.apsPlot.region_plot import plot_region`.

#############################################################

def geturl(ra, dec, size=240, output_size=None, filters="giryz",
           format="jpg", color=False):
    """
    Get URL for images in the table.

    ra, dec = position in degrees
    size = extracted image size in pixels (0.25 arcsec/pixel)
    output_size = output (display) image size in pixels (default = size).
                  output_size has no effect for fits format images.
    filters = string with filters to include
    format = data format (options are "jpg", "png" or "fits")
    colour = if True, creates a colour image (only for jpg or png format).
            Default is return a list of URL for single-filter greyscale images.
    Returns a string with the URL
    """
    if color and format == "fits":
        raise ValueError(
            "color images are available only for jpg or png formats")
    if format not in ("jpg", "png", "fits"):
        raise ValueError("format must be one of jpg, png, fits")
    table = getimages(ra, dec, size=size, filters=filters)
    url = ("https://ps1images.stsci.edu/cgi-bin/fitscut.cgi?"
           "ra={ra}&dec={dec}&size={size}&format={format}").format(**locals())
    if output_size:
        url = url + "&output_size={}".format(output_size)
    # sort filters from red to blue
    flist = ["yzirg".find(x) for x in table['filter']]
    table = table[np.argsort(flist)]
    if color:
        if len(table) > 3:
            # pick 3 filters
            table = table[[0, len(table)//2, len(table)-1]]
        for i, param in enumerate(["red", "green", "blue"]):
            url = url + "&{}={}".format(param, table['filename'][i])
    else:
        urlbase = url + "&red="
        url = []
        for filename in table['filename']:
            url.append(urlbase+filename)
    return url

#############################################################


def getimages(ra, dec, size=240, filters="giryz"):
    """Query ps1filenames.py service to get a list of images.

    ra, dec = position in degrees
    size = image size in pixels (0.25 arcsec/pixel)
    filters = string with filters to include
    Returns a table with the results
    """
    service = "https://ps1images.stsci.edu/cgi-bin/ps1filenames.py"
    url = ("{service}?ra={ra}&dec={dec}&size={size}&format=fits"
           "&filters={filters}").format(**locals())
    table = Table.read(url, format='ascii')
    return table

#############################################################


#############################################################
def ra_extent(ra):
    """(centre, width) in degrees of a set of right ascensions; a field may cross RA = 0"""
    ra = np.asarray(ra, float)
    if ra.max() - ra.min() <= 180.0:
        return (ra.min() + ra.max()) / 2.0, ra.max() - ra.min()
    turned = (ra + 180.0) % 360.0
    return ((turned.min() + turned.max()) / 2.0 - 180.0) % 360.0, turned.max() - turned.min()


def _one_bundle(infiles):
    """whether the cubes are those of an mIFU bundle"""
    try:
        return aps_cube_corrections.ifu_mode(fits.getheader(aps_cube_corrections.reference_cube(infiles))) == "MIFU"
    except (OSError, TypeError, IndexError):
        return False


class ifu_seg2d ():

    gaia_mode = 'off'
    field_rules = None
    region = 'ellipse'
    area_regions = ()
    segment_areas = ()
    class_at = ()       # (aperture, ra, dec): where the spectrum for class and redshift of a row is taken
    parents = ()        # (aperture, aperture of the parent) of the rows whose redshift is held against their parent's
    candidates = None   # of seg2d_region = contrast: sources of one emission line, without a patch
    margin = False
    children = False

    holey = False   # also for an object built without __init__
    star_mask = False
    star_holes = ()     # (x, y, radius) in white-image pixels of the discs filled before sizing
    star_discs = ()     # (x, y, radius, bit of aps_ifu_starmask) of every star on the field
    star_places = ()    # (x, y) of the same stars by the catalogue, moved by one offset for the field
    keep_star_pixels = whole_field = False
    touching, touch_own, star_radius, lines = 'off', {}, 'catalog', False
    exposure_scale, line_children, line_regions = False, True, ()
    single_line = False
    whole_field_share, whole_field_sources, holes, map_extra = 0.5, True, 0.0, None

    def __init__(self, infiles, headname, outpath, white_images = None, white_src = 'PS1', search_gaia=True, extract = True, mask_stars = True, ext_thresh =2.5, minarea =400 , deblend_nthresh=4, radii_factor=7.0, class_ntop=3, max_targets=150, deblend_mode='auto', deblend_params=None, white_flags=None, aps_thresh=2.5, mode='sep', false_rate=0.5,
                 gaia_mode='off', field_target='current', galaxy_table=None, star_chi2_margin=9.0, region='ellipse', exposure_scale=False,
                 margin=False, star_patches=False, children=False, holes=0.0, star_mask='auto',
                 keep_star_pixels=False, whole_field=False, whole_field_share=0.5, whole_field_sources=True,
                 touching='off', star_radius='auto', lines=False,
                 line_children=True, single_line=False, own_line=True):


        self.gaia_parallax_over_error = 1.0
        # 'off' = the query and masking below as before; 'catalog' = aps_ifu_gaia (saved catalogue, no mask on
        # detection, stars cut only from other targets' apertures)
        self.gaia_mode = str(gaia_mode or 'off').strip().lower()
        assert self.gaia_mode in ('off', 'catalog'), "seg2d_gaia_mode must be 'off' or 'catalog', not %r" % gaia_mode
        self.field_target = str(field_target or 'current').strip().lower()
        assert self.field_target in ('current', 'galaxy'), \
            "seg2d_field_target must be 'current' or 'galaxy', not %r" % field_target
        galaxy_table = None if str(galaxy_table).strip().lower() in ('none', '') else galaxy_table
        self.field_rules = None
        if self.gaia_mode == 'catalog':
            search_gaia, mask_stars = False, False
        # 'sep' = one SEP pass as before; 'layered' = large objects first (aps_ifu_layered), APS image only
        self.mode = str(mode or 'sep').strip().lower()
        assert self.mode in ('sep', 'layered'), "seg2d_mode must be 'sep' or 'layered', not %r" % mode
        if self.mode == 'layered':
            assert str(white_src).upper().replace(" ", "") == 'APS' and white_images is None, \
                "seg2d_mode = layered needs seg2d_white_src = APS (calibrated image and single exposures)"
        self.false_rate = false_rate
        self.explicit_thresh = ext_thresh
        self.aps_thresh = aps_thresh
        self.white_flags = white_flags or {}
        self.mask_rad_arcsec = 3.0

        self.infiles = infiles
        # 'ellipse' = a patch is the ellipse radii_factor x the moments of the detection; 'segment' = the detection
        # and the area are those of aps_ifu_segment; 'parents' = those of aps_ifu_beam (fibres of the single
        # exposures, no deblending), and the row gets the smallest ellipse round the area and a margin
        self.margin = bool(margin)
        self.children = bool(children)     # with region = parents: a patch for each secure source inside a parent
        self.region = str(region or 'ellipse').strip().lower()
        # detect on the exposures brought to one level and smoothed (aps_ifu_expscale); spectra and fluxes unchanged
        self.exposure_scale = bool(exposure_scale)
        if self.region not in ('ellipse', 'segment', 'parents', 'coldhot', 'contrast'):
            raise ValueError("seg2d_region must be 'ellipse', 'segment', 'parents', 'coldhot' or 'contrast', not %r"
                             % region)
        if self.region != 'ellipse' and _one_bundle(infiles):
            print("INFO: seg2d_region = %s is not used on an mIFU bundle: it is one patch" % self.region)
            self.region = 'ellipse'
        if self.region != 'ellipse':
            assert str(white_src).upper().replace(" ", "") == 'APS' and white_images is None and self.mode == 'sep', \
                "seg2d_region = %s needs seg2d_white_src = APS and seg2d_mode = sep" % self.region
        # 'auto': on (and by the light of the star) with region = contrast, which is made for it; else off
        contrast = self.region == 'contrast'
        star_mask = contrast if str(star_mask).strip().lower() == 'auto' else str2bool(star_mask)
        if str(star_radius).strip().lower() == 'auto':
            star_radius = 'light' if contrast else 'catalog'
        self.area_regions = []
        self.segment_areas = []
        self.mask_stars = mask_stars
        self.ext_thresh = ext_thresh
        self.minarea = minarea
        self.deblend_nthresh = deblend_nthresh
        # 'fixed' = sep.extract with deblend_nthresh as before; 'auto' = the same, then crowd-adaptive splitting of
        # blends of point sources (aps_ifu_deblend, doc/aps_ifu_seg2d_robust.md section 7)
        self.deblend_mode = aps_ifu_deblend.parse_mode(deblend_mode)
        self.deblend_params = aps_ifu_deblend.parse_params(deblend_params)    # overrides of the `auto` thresholds (an error here stops the stage at once)
        self.radii_factor = radii_factor
        # safety cap on the number of 2D detections kept (0/None = off); see object_extract
        self.max_targets = max_targets
        self.seg2d_summary = {}
        self._seg2d_est = None

        # We take the first infile as reference
        assert isinstance(self.infiles, list) , 'infiles must be a list'

        self.__collapse_extnum = 6
        self.headname = headname
        self.collapse_fits = []
        self.whiteimage = None
        self.gaia_stars = None
        self.objects = None
        self.segmap = None
        self.extc_mask = None
        self.extc_wcs = None
        self.patch_table = None

        self.targets_fname  = None
        self.segments_fname = None
        self._class_ntop= class_ntop


        ## Check if outpath and figdir exist. Otherwise, it will create them.
        self.outpath = outpath

        if not Path(self.outpath).exists():
            Path(self.outpath).mkdir(parents=True, exist_ok=True)
            print("outpath: %s Created!" %(self.outpath))


        self.figdir = Path(self.outpath).joinpath('figs')
        if not Path(self.figdir).exists():
            Path(self.figdir).mkdir(parents=True, exist_ok=True)
            print("FIGDIR: %s Created!" %(self.figdir))



        self.wcs, self.fk5_param = self.wcs_info(frame='fk5')
        self.wcs, self.icrs_param = self.wcs_info(frame='icrs')


        if white_images is not None:
            assert isinstance(white_images, list), "white_images must be a list"

            print("Using the white_image list provided by user as reference. Note: white_src param will be ignored")

            try:
                self.collapse_fits = deepcopy(white_images)
                self.create_white_image(extnum=0)
                white_src = 'using_white_image_list' # in this way, the next if conditions (checking white_src) will be ignored
            except:
                print('Something goes wrong with the white_images param. Try2: Using white_src input, instead...')


        self.thresh_rule = 'explicit' if ext_thresh is not None else 'calibrated'
        self.white_fill = None
        self.holey = holes > aps_ifu_collapse.MAX_HOLE_FRACTION
        if self.holey and self.region != 'ellipse':   # both would split, and parents reads the fibres, not this image
            print("WARNING: seg2d_region = %s is not used on a field with holes: ellipses" % self.region)
            self.region = 'ellipse'

        ### Creating white-light image: 2 possible scenarios, or an image built by APS
        if (white_src).upper().replace(" ", "") == 'APS':
            # No fallback to the CPS collapse: the two images differ (units, weights, masks), so a
            # silent switch would make the result depend on a failure.
            print('Building the white-light image with APS (calibrated, masked, inverse-variance weighted)')
            self.whiteimage = aps_ifu_collapse.build_white(infiles, self.headname, self.outpath,
                                                           interpolate=self.holey, exposure_scale=self.exposure_scale,
                                                           **(white_flags or {}))
            # of an interpolated image, the share observed: the threshold stays calibrated on such fields
            self.white_fill = 1.0 - holes if self.holey else \
                aps_ifu_collapse.footprint_fill(fits.getdata(self.whiteimage))
            # On full-coverage cubes a fixed threshold replaces the per-image calibration (unless a
            # threshold was given, or aps_thresh is None). Gappy cubes keep the calibration.
            if self.ext_thresh is None and aps_thresh is not None and \
                    self.white_fill >= aps_ifu_collapse.FULL_COVERAGE_FILL:
                self.ext_thresh = float(aps_thresh)
                self.thresh_rule = 'aps_fixed'
            print('seg2d: footprint fill %.2f, threshold %s' % (self.white_fill, self.thresh_rule
                  if self.ext_thresh is None else '%s %.2f' % (self.thresh_rule, float(self.ext_thresh))))

        elif (white_src).upper().replace(" ", "") in ['PANSTARR1', 'PS1', 'PAN', 'PS']:
            print('Using PS1 to create white-light image')
            try:
                self.get_ps1()
                self.create_white_image(extnum=0)
            except:
                print('Something goes wrong with the PS1. Try2: Using WEAVE collapsed data, instead...')
                self.create_white_from_collapse(infiles)


        elif (white_src).upper().replace(" ", "") in ['WEAVE']:
            print('Using WEAVE (collapsed) to create white-light image')
            self.create_white_from_collapse(infiles)



        # a sidecar of an earlier run would describe a run other than this one
        Path(self.outpath).joinpath(self.headname + '_gaia_sources.fits').unlink(missing_ok=True)
        for name in ('_seg2d_candidates.fits', '_seg2d_images.fits'):
            Path(self.outpath).joinpath(self.headname + name).unlink(missing_ok=True)
        self.touching = str(touching or 'off').strip().lower()
        if self.touching not in ('off', 'dip'):
            raise ValueError("seg2d_touching must be 'off' or 'dip'")
        self.lines, self.line_children, self.line_regions = bool(lines), bool(line_children), []
        self.single_line, self.own_line = bool(single_line), bool(own_line)
        self.touch_own = {}
        self.star_radius = str(star_radius or 'catalog').strip().lower()
        if self.star_radius not in ('catalog', 'light'):
            raise ValueError("seg2d_star_radius must be 'catalog' or 'light'")
        self.keep_star_pixels, self.holes = bool(keep_star_pixels), float(holes)
        self.whole_field, self.whole_field_sources = bool(whole_field), bool(whole_field_sources)
        self.whole_field_share = float(whole_field_share)
        self.star_mask = bool(star_mask)
        if self.star_mask and self.mode != 'sep':
            print("WARNING: seg2d_star_mask is not used with seg2d_mode = %s: no star is masked before sizing" % self.mode)
            self.star_mask = False
        if self.star_mask and aps_cube_corrections.ifu_mode(
                fits.getheader(aps_cube_corrections.reference_cube(infiles))) == "MIFU":
            print("INFO: mIFU: a bundle is one patch, no star is masked")
            self.star_mask = False
        if self.gaia_mode == 'catalog' or self.field_target == 'galaxy' or self.star_mask:
            header = fits.getheader(self.whiteimage)
            self.field_rules = aps_ifu_gaia.FieldRules(
                aps_cube_corrections.reference_cube(infiles), WCS(header), (header['NAXIS2'], header['NAXIS1']),
                self.outpath, self.headname,
                use_gaia=self.gaia_mode == 'catalog' or self.star_mask, field_target=self.field_target,
                galaxy_table=galaxy_table, chi2_margin=star_chi2_margin,
                star_patches=star_patches and not self.star_mask)
            self.field_rules.final_apertures = self.region != 'ellipse'     # no size factor on these rows

        if self.star_mask:
            if 'error' in self.field_rules.stars['provenance']:
                print("WARNING: no Gaia catalogue: no star is masked in this field (the other settings apply)")
                self.star_mask = False
                self.field_rules.write()                # the sidecar records it
            else:
                search_gaia, mask_stars, self.mask_stars = False, False, False      # replaced

        ## check if search_gaia starts is requested
        if search_gaia:
            self.search_gaia(parallax_over_error= self.gaia_parallax_over_error)
        if self.gaia_stars is not None and len(self.gaia_stars):
            # where the two pairs of fibre positions differ: which one the stars support (aps_ifu_positions)
            aps_ifu_positions.add_gaia(self.outpath, self.headname, fits.getdata(self.whiteimage).astype(float),
                                       WCS(fits.getheader(self.whiteimage)), self.gaia_stars)

        ## ext_thresh/minarea = None -> estimate them from the white-light
        ## image itself instead of trusting a fixed guess. Motivated by a
        ## real-data finding: the previous fixed default minarea=300 found
        ## only 3 objects on a field where the data-driven value (measured
        ## PSF-disk area) found 51 on the identical image. See
        ## aps_ifu_seg3d.estimate_seg2d_params for the method (PSF FWHM
        ## measured from the image's own compact sources -> minarea; then
        ## ext_thresh calibrated via the same sign-flipped-image empirical
        ## purity check seg3d uses for its own detections).
        ## deblend_nthresh = None also falls back cleanly here, but to a
        ## FIXED default (not a data-driven estimate) -- deliberately not
        ## auto-tuned, per explicit request.
        if extract and self.mode == 'sep' and (self.ext_thresh is None or self.minarea is None):
            print('INFO: seg2d ext_thresh and/or minarea requested as auto (None) -- '
                  'estimating from the white-light image ...')
            white_data = fits.open(self.whiteimage)[0].data.astype(np.float64)
            est = aps_ifu_seg3d.estimate_seg2d_params(white_data, min_area_px=self.one_fibre_px())
            self._seg2d_est = est
            if self.ext_thresh is None:
                self.ext_thresh = est['ext_thresh']
                print(f"  auto ext_thresh = {self.ext_thresh} "
                      f"(purity-calibrated, see estimate_seg2d_params)")
            if self.minarea is None:
                self.minarea = est['minarea']
                print(f"  auto minarea = {self.minarea} (from measured PSF "
                      f"FWHM={est['fwhm_pix']:.2f}px, {est['fwhm_source']}, "
                      f"{est['n_psf_sources_used']} sources used)")
        if self.deblend_nthresh is None:
            self.deblend_nthresh = 4
            print('INFO: seg2d_deblend_nthresh requested as auto (None) -- '
                  'using fixed default = 4 (not data-driven by design)')

        ## in case use set extract = False, then, the code will only generate the table for the central target and apply masking (if set)
        # a sidecar of an earlier run would describe rows this run does not have
        Path(self.outpath).joinpath(self.headname + '_seg2d_layers.fits').unlink(missing_ok=True)

        if extract and self.mode == 'layered':
            self.object_extract_layered()
        elif extract:
            self.object_extract(ext_thresh =self.ext_thresh, minarea =self.minarea , deblend_nthresh=self.deblend_nthresh , mask_stars = self.mask_stars , patch_table = True, fig=True)
        else:
            self.create_aps_targets()



    def wcs_info(self, frame = 'fk5'):
        wcs_param={}
        icrs_wcs = WCS(aps_cube_corrections.file_header(aps_cube_corrections.reference_cube(self.infiles),
                                                        self.__collapse_extnum))

        # We only accept ICRS frame.
        assert icrs_wcs.wcs.radesys.lower().replace(" ", "") == 'icrs'

        # extract the footprint of this field (ra, dec of all 4 corners)
        footprint = icrs_wcs.calc_footprint()

        if frame.lower().replace(" ", "") == 'fk5':
            # Convert coordinates from ICRS (WEAVE) to FK5 (PS1)
            sky_range_WCS = SkyCoord(footprint, frame=ICRS(), unit="deg").transform_to(FK5(equinox='J2000'))
        elif frame.lower().replace(" ", "") == 'icrs' :
            sky_range_WCS = SkyCoord(footprint, frame=ICRS(), unit="deg")

        else:
            sys.exit('Unsupported Coordinarte franme')

        # Extract ranges to found boundaries of the field
        ra_centre, ra_width = ra_extent(sky_range_WCS.ra.value)
        dec_range = [sky_range_WCS.dec.value.min(), sky_range_WCS.dec.value.max()]

        wcs_param['RA_CENT']  = ra_centre
        wcs_param['DEC_CENT'] = (dec_range[0] + dec_range[1])/2
        wcs_param['RA_WIDTH']    = ra_width
        wcs_param['DEC_WIDTH']   = dec_range[1] - dec_range[0]
        wcs_param['MAX_WIDTH']   = np.max([wcs_param['RA_WIDTH']*np.cos(np.radians(wcs_param['DEC_CENT'])), wcs_param['DEC_WIDTH']])

        return icrs_wcs, wcs_param



    def get_ps1(self, filters = 'gir', out_ratio= 1.5, color=True, overwrite=False):

        # define basic params for PS1
        PS1_PIXEL = 0.25  # arcsec

        size_pix = int(self.fk5_param['MAX_WIDTH'] * out_ratio  * 3600. / PS1_PIXEL) # if out_ratio = 1.5 it adds 50% buffer

        #Get PS1 images in different filters for this field
        __ps1_fits = []
        for filter_i in filters:
            ps1_fname  = Path(self.outpath).joinpath(self.headname+'_PS1_'+filter_i+'.fits')

            if (ps1_fname.exists() and overwrite is True) or (ps1_fname.exists() is False):
                fitsurl = geturl(self.fk5_param['RA_CENT'], self.fk5_param['DEC_CENT'], size=size_pix, filters=filter_i, format="fits")
                hdu = fits.open(fitsurl[0])
                hdu.writeto(ps1_fname, overwrite=True)
                __ps1_fits.append(str(ps1_fname))

            else:
                print("A copy of the %s bands image found in the %s directory." %(filter_i, self.outpath))
                __ps1_fits.append(str(ps1_fname))

        if color:
            #Get color PS1 images for this field
            ps1_color  = Path(self.figdir).joinpath(self.headname+'_PS1_color.jpeg')

            if (ps1_color.exists() and overwrite is True) or (ps1_color.exists() is False):
                print("Download color image for this field...")
                jpgurl = geturl(self.fk5_param['RA_CENT'], self.fk5_param['DEC_CENT'], size=size_pix, color=True, format="jpg")
                urllib.request.urlretrieve(jpgurl, ps1_color)
            else:
                print('color image already exists!')

        self.collapse_fits = __ps1_fits
        return self.collapse_fits



    def create_white_from_collapse(self, infiles, overwrite=True):
        """White-light image from CPS's collapsed image of every arm cube: their mean on the grid of the
        observation (aps_utils.read_l1_collapse), NaN where an arm has no value."""
        images = []
        for infile in infiles:
            image, _, header = read_l1_collapse(infile, infiles, ext=self.__collapse_extnum)
            image[image == 0] = np.nan
            images.append(image)
        outfile = Path(self.outpath).joinpath(self.headname + '_white' + '.fits')
        fits.writeto(outfile, np.mean(images, axis=0), header=header, overwrite=overwrite)
        print("a white-light image created: %s" % (outfile))
        self.collapse_fits = list(infiles)
        self.whiteimage = str(outfile)
        return self.whiteimage

    def create_white_image(self, extnum = 0, overwrite=True):

        assert len(self.collapse_fits) > 0, 'No input fits file to create white-ligth image'
        # We take the first image in the ps1_fits list as reference
        hdu_ref = fits.open(self.collapse_fits[0])[extnum]
        hdu_ref.header = aps_cube_corrections.file_header(self.collapse_fits[0], extnum)
        data_ref = hdu_ref.data
        data_ref[data_ref == 0] = np.nan # or use np.nan
        final_image_list = [data_ref]

        for file_id, collapse_file in enumerate(self.collapse_fits[1:]):

            hdu_top = fits.open(collapse_file)[extnum]
            hdu_top.header = aps_cube_corrections.file_header(collapse_file, extnum)
            data_top = hdu_top.data
            data_top[data_top == 0] = np.nan

            new_hdu_top, footprint = reproject_interp(hdu_top, hdu_ref.header)

            final_image_list.append(new_hdu_top.data)

        final_image = np.mean(final_image_list, axis=0)

        outfile  = Path(self.outpath).joinpath(self.headname+'_white'+'.fits')
        fits.writeto(outfile, final_image, header = hdu_ref.header, overwrite=overwrite)
        print("a white-light image created: %s" %(outfile))
        del final_image_list
        del hdu_ref
        del final_image

        self.whiteimage = str(outfile)
        return self.whiteimage


    def search_gaia(self, out_ratio= 1.5, parallax_over_error=None):

        from astroquery.gaia import Gaia

        # We only accept ICRS frame.
        assert self.wcs.wcs.radesys.lower().replace(" ", "") == 'icrs'

        if parallax_over_error is None:
            parallax_over_error = 1.0
            print('parallax_over_error (automatically) set to %s' %(parallax_over_error))

        # serach Gaia eDR3
        central_coord = SkyCoord(ra=self.wcs.wcs.crval[0], dec=self.wcs.wcs.crval[1], unit=(u.degree,u.degree), frame='icrs')
        radius = u.Quantity(self.fk5_param['MAX_WIDTH'] * 0.5 * out_ratio, u.deg)


        try:
            cone_search = Gaia.cone_search_async(central_coord, radius=radius, table_name='gaiaedr3.gaia_source')
            gaia_sources = cone_search.get_results()
        except Exception as _e:
            print("WARNING: Gaia query failed, no stars are known in this field: %s: %s" % (type(_e).__name__, _e))
            self.gaia_stars = None
            return None
        gaia_stars = gaia_sources[gaia_sources['parallax_over_error'] > parallax_over_error]

        self.gaia_stars = gaia_stars

        return self.gaia_stars


    def object_extract(self, ext_thresh =2.5, minarea =400 , deblend_nthresh=4, mask_stars = True, patch_table = True , fig=True):

        assert self.whiteimage is not None, 'No white_light image found to feed extractor code'

        hdu = fits.open(self.whiteimage)[0]
        extc_data = hdu.data
        extc_header = hdu.header
        extc_wcs = WCS(hdu.header)

        self.extc_wcs = extc_wcs

        # where the exposures differ, detection runs on the copy with them brought to one level (and smoothed);
        # `unscaled` keeps the values fluxes are measured on
        unscaled = None
        det = Path(str(self.whiteimage).replace('_white.fits', '_white_det.fits'))
        if self.exposure_scale and str(self.whiteimage).endswith('_white.fits') and det.is_file():
            unscaled = np.array(extc_data, dtype=float)
            extc_data = fits.getdata(det).astype(extc_data.dtype)
            print('seg2d: detection on %s' % det.name)

        extc_data[extc_data == 0] = np.nan # or use np.nan

        # numpy 2+ compability
        extc_data = extc_data.byteswap().view(extc_data.dtype.newbyteorder())


        # Create a mask array
        extc_mask=np.zeros(extc_data.shape)
        extc_mask[np.isnan(extc_data)] = np.nan

        if self.star_mask:
            try:
                extc_data = self._mask_stars(extc_data, extc_wcs, ext_thresh, minarea)
            except Exception as _e:
                print("WARNING: seg2d star mask failed, no star is masked: %s: %s" % (type(_e).__name__, _e))
                traceback.print_exc()
                self.star_holes, self.star_discs, self.star_mask = [], [], False
                self.field_rules.exclude({}, np.zeros(len(self.field_rules.stars['ra']), bool))

        if mask_stars and self.gaia_stars is not None:

            # Here we first define the mask radius in arcsec
            # self.mask_rad_arcsec = 3.0

            # create an ogrid array
            X_mask, Y_mask  = np.ogrid[:np.shape(extc_mask)[0], :np.shape(extc_mask)[1]]

            # assuming pixel scales in both x and y direction are identical and therefore we only use the x one
            mask_rad_pix = np.ceil(self.mask_rad_arcsec / (extc_wcs.proj_plane_pixel_scales()[0].value*3600))


            if extc_wcs.wcs.radesys.lower().replace(" ", "") == 'fk5':
                coords_gaia_wcs = SkyCoord(ra=self.gaia_stars['ra'], dec= self.gaia_stars['dec'], unit='deg', frame=ICRS())
                coords_gaia_wcs= coords_gaia_wcs.transform_to(FK5(equinox='J2000'))

            elif extc_wcs.wcs.radesys.lower().replace(" ", "") == 'icrs':
                coords_gaia_wcs = SkyCoord(ra=self.gaia_stars['ra'], dec= self.gaia_stars['dec'], unit='deg', frame=ICRS())

            for cgw in coords_gaia_wcs:
                # Check if the coordinate coming from gaia is covered by the current field
                if extc_wcs.footprint_contains(cgw):
                    cgw_indx = extc_wcs.world_to_array_index(cgw)
                    dist_from_center = np.sqrt((X_mask - cgw_indx[0])**2 + (Y_mask-cgw_indx[1])**2)
                    mask = dist_from_center <= mask_rad_pix
                    extc_mask[mask] = 1

            self.extc_mask = extc_mask


        # Sky and noise of the white-light image: robust against a few very bright sources and against
        # the fibre-footprint mosaic that sep.Background cannot build a mesh from (aps_ifu_seg3d.
        # robust_background; OB 26133, 2026-11-06: plain sep.Background put the threshold 0.37 sigma above
        # the sky and 226 noise patches came out). Calibration (estimate_seg2d_params) and this extraction
        # use the same helper, so the calibrated threshold is applied to the image it was calibrated on.
        blank_mask = np.isnan(extc_data)
        self.observed = ~blank_mask       # pixels that hold data
        extc_mask_bool = np.isnan(extc_mask) | (np.nan_to_num(extc_mask) > 0)
        extc_clean, _blank = aps_ifu_seg3d.prepare_white(extc_data)
        extc_bkg, extc_rms, sky_info = aps_ifu_seg3d.robust_background(extc_clean, extc_mask_bool, bw=64, bh=64)
        print("seg2d sky: level=%.6g rms=%.6g (plain sep.Background would give back=%s rms=%s); %.1f%% of the pixels "
              "rejected as outliers; %s" % (sky_info.get('level', float('nan')), sky_info.get('rms', float('nan')),
                                            sky_info.get('sep_back'), sky_info.get('sep_rms'),
                                            100 * sky_info.get('rejected_fraction', 0.0),
                                            'constant sky' if sky_info.get('constant') else 'spatial mesh'))

        extc_bkg_image = extc_bkg.back()

        # evaluate the background noise as 2-d array, same size as original image
        extc_bkg_rms = np.full(extc_data.shape, extc_rms)

        # subtract the background (blanks stay blank for the figure)
        extc_data_sub = extc_clean - extc_bkg
        extc_data_sub = np.where(blank_mask, np.nan, extc_data_sub)
        extc_data_ext = np.where(blank_mask, 0.0, extc_data_sub)

        segmented = None
        if self.region == 'segment':
            segmented = self._segment_extract(extc_data, extc_mask_bool & ~blank_mask, extc_wcs)
        elif self.region == 'parents':
            segmented = self._parents_extract(extc_data)
        elif self.region == 'coldhot':
            segmented = self._segment_extract(extc_data, extc_mask_bool & ~blank_mask, extc_wcs, coldhot=True)
        elif self.region == 'contrast':
            segmented = self._contrast_extract(extc_data)
        beam_pix = None
        if self.touching == 'dip':      # the beam: fibre and seeing of the header
            beam_pix = aps_ifu_starmask.beam_arcsec(aps_cube_corrections.reference_cube(self.infiles)) \
                / aps_ifu_gaia.pixel_scale(extc_wcs)
        if segmented is None:
            objects, segmap = self._detect(extc_data_ext, extc_rms, extc_mask_bool, ext_thresh, minarea,
                                           deblend_nthresh)
        else:
            objects, segmap = segmented

        # seg2d_deblend_mode = auto: split blends of point sources in a crowded field (no change otherwise; any
        # failure keeps the result above -- this step is optional and must never fail the OB)
        n_parents = len(objects)
        deblend_info = dict(mode=self.deblend_mode)
        if self.deblend_mode == 'auto' and segmented is None:
            try:
                pxsc_arcsec = float(extc_wcs.proj_plane_pixel_scales()[0].value) * 3600.0
                objects, segmap, deblend_info = aps_ifu_deblend.auto_deblend(
                    extc_data_ext, objects, segmap, ext_thresh=ext_thresh, minarea=minarea, err=extc_rms,
                    mask=extc_mask_bool, pixscale_arcsec=pxsc_arcsec,
                    max_total=int(self.max_targets) if self.max_targets else None, radii_factor=self.radii_factor,
                    params=getattr(self, "deblend_params", None))
                print("seg2d deblend auto: %s; %d parents, %d split into %d children (%d compact detections, gate %d, "
                      "PSF %.1f arcsec)" % ("crowded field" if deblend_info['gate_passed'] else "not a crowded field, nothing split",
                                            n_parents, deblend_info['n_parents_split'], deblend_info['n_children'],
                                            deblend_info['n_compact'], deblend_info['gate_min_compact'],
                                            deblend_info['psf_size_arcsec'] or float('nan')))
            except Exception as _e:
                print("WARNING: seg2d_deblend_mode=auto failed (%s: %s); keeping the normal extraction" % (type(_e).__name__, _e))
                deblend_info = dict(mode='auto', error="%s: %s" % (type(_e).__name__, _e), n_parents_split=0, n_children=0)

        self.touch_own = {}
        if self.touching == 'dip' and segmented is None and len(objects) > 1:
            before = len(objects)
            light = aps_ifu_segment.filtered(np.where(blank_mask, np.nan, extc_data_sub),
                                             aps_ifu_segment.psf_kernel(beam_pix))
            objects, segmap, self.touch_own = aps_ifu_touch.resolve(extc_data_ext, segmap, objects, light, extc_rms)
            print("seg2d touching: %d detections, %d after joining pieces the light does not dip between; %d sized "
                  "by their own light above the dip" % (before, len(objects), len(self.touch_own)))

        if self.lines and segmented is None and str(self.whiteimage).endswith('_white.fits'):
            before = objects, segmap, dict(self.touch_own)
            try:
                objects, segmap = self._add_line_sources(objects, segmap, extc_wcs)
            except Exception as _e:         # the detections of the white image stay as they were
                print("WARNING: seg2d lines failed, no line source is added: %s: %s" % (type(_e).__name__, _e))
                traceback.print_exc()
                (objects, segmap, self.touch_own), self.line_regions = before, []
                self.line_summary = dict(error="%s: %s" % (type(_e).__name__, _e))

        if unscaled is not None and len(objects) and 'flux' in (objects.dtype.names or ()):
            # fluxes are measured on the image as observed, not on the detection copy
            seen = np.where(blank_mask | ~np.isfinite(unscaled), 0.0, unscaled - extc_bkg_image)
            index = np.arange(1, len(objects) + 1)
            objects['flux'] = ndimage.sum(seen, segmap, index)
            if 'peak' in objects.dtype.names:
                objects['peak'] = ndimage.maximum(seen, segmap, index)

        n_detected = len(objects)
        n_cap_dropped = 0
        if segmented is not None and self.region in ('parents', 'coldhot', 'contrast') and self.max_targets \
                and n_detected > self.max_targets:
            print("WARNING: seg2d found %d patches, more than seg2d_max_targets=%d; all are kept (seg2d_region = "
                  "%s: dropping the faintest would miss them)" % (n_detected, int(self.max_targets), self.region))
        elif self.max_targets and n_detected > int(self.max_targets):
            # safety cap: keep the brightest detections only. A genuine field has far fewer (the largest
            # real one seen, OB 24311, 121); more than the cap means the calibration did not hold.
            order = np.argsort(-objects['flux'])
            keep_idx = np.sort(order[:int(self.max_targets)])
            drop_labels = np.setdiff1d(np.arange(1, n_detected + 1), keep_idx + 1)
            segmap = np.where(np.isin(segmap, drop_labels), 0, segmap)
            objects = objects[keep_idx]
            self.touch_own = {new: self.touch_own[int(old)] for new, old in enumerate(keep_idx)
                              if int(old) in self.touch_own}
            n_cap_dropped = n_detected - len(objects)
            if segmented is not None:        # the areas and the labels of the map follow the objects kept
                new = {int(old): n for n, old in enumerate(keep_idx)}
                self.segment_areas = [dict(self.segment_areas[i], parent=new.get(self.segment_areas[i]['parent'], -1))
                                      for i in keep_idx]
                renumber = np.zeros(n_detected + 1, np.int32)
                renumber[keep_idx + 1] = np.arange(len(keep_idx)) + 1
                segmap = renumber[segmap]
            print("WARNING: seg2d found %d detections, more than seg2d_max_targets=%d: kept the %d brightest (by flux), "
                  "dropped %d. The threshold/minarea calibration probably did not hold for this field; check the "
                  "SEG2D_SUMMARY line and the figure." % (n_detected, int(self.max_targets), len(objects), n_cap_dropped))

        est = self._seg2d_est or {}
        summary = dict(
            ext_thresh=float(ext_thresh), minarea=float(minarea), deblend_nthresh=int(deblend_nthresh),
            mode=('auto' if self._seg2d_est else 'explicit'),
            thresh_rule=getattr(self, 'thresh_rule', None), white_fill=getattr(self, 'white_fill', None),
            calibration_ok=est.get('calibration_ok'), fibre_footprint_px=est.get('fibre_px'),
            minarea_from_psf=est.get('minarea_psf'),
            sky_level=sky_info.get('level'), sky_rms=sky_info.get('rms'),
            plain_sep_back=sky_info.get('sep_back'), plain_sep_rms=sky_info.get('sep_rms'),
            sky_constant=bool(sky_info.get('constant')),
            n_detected=int(n_detected), n_kept=int(len(objects)), n_dropped_by_cap=int(n_cap_dropped),
            max_targets=int(self.max_targets) if self.max_targets else 0,
            deblend_mode=self.deblend_mode, n_parents=int(n_parents),
            n_parents_split=int(deblend_info.get('n_parents_split', 0)), n_children=int(deblend_info.get('n_children', 0)),
            deblend_auto=({k: v for k, v in deblend_info.items() if k != 'mode'} if self.deblend_mode == 'auto' else None))
        if segmented is not None:
            summary.update({'region': self.region, 'psf_arcsec': self.segment_info['psf_arcsec'],
                            self.region: self.segment_info})
        self.seg2d_summary = summary
        try:
            import json as _json
            print("SEG2D_SUMMARY " + _json.dumps(summary, sort_keys=True))
            with open(Path(self.outpath).joinpath(self.headname + '_seg2d_summary.json'), 'w') as _fh:
                _json.dump(summary, _fh, indent=1, sort_keys=True)
        except Exception as _e:
            print("WARNING: SEG2D summary not written: %s" % _e)
        sys.stdout.flush()

        self.objects = objects
        self.segmap = segmap


        if patch_table:
            self.create_aps_targets()

        if fig:

            # make_figure/write_image now live in PyAPS.apsPlot.source_detection,
            # built on the shared WCS-aware image primitives
            # (PyAPS.apsPlot.wcs_image) used across the PyAPS.apsPlot platform.
            try:
                coords_gaia_pix = None
                mask_dim_pix = None

                if self.gaia_stars is not None:
                    if extc_wcs.wcs.radesys.lower().replace(" ", "") == 'fk5':
                        coords_gaia_wcs = SkyCoord(ra=self.gaia_stars['ra'], dec= self.gaia_stars['dec'], unit='deg', frame=ICRS())
                        coords_gaia_wcs = coords_gaia_wcs.transform_to(FK5(equinox='J2000'))
                    elif extc_wcs.wcs.radesys.lower().replace(" ", "") == 'icrs':
                        coords_gaia_wcs = SkyCoord(ra=self.gaia_stars['ra'], dec= self.gaia_stars['dec'], unit='deg', frame=ICRS())
                    else:
                         sys.exit('This coordinate system: %s is not supported by PyAPS' %(extc_wcs.wcs.radesys.lower().replace(" ", "")))

                    coords_gaia_pix = extc_wcs.world_to_pixel(coords_gaia_wcs)

                    # computing the mask width and height in pix (pxsc is pixle scale)
                    pxsc = extc_wcs.proj_plane_pixel_scales()[0].value
                    mask_dim_pix = (self.mask_rad_arcsec*2.0/3600.0)/pxsc

                source_fig = _build_source_detection_figure(
                    extc_wcs, extc_bkg_image, extc_bkg_rms, extc_data_sub, extc_mask,
                    objects, segmap, gaia_pix=coords_gaia_pix, mask_dim_pix=mask_dim_pix,
                    radii_factor=self.radii_factor, headname=self.headname,
                )
                objects_figname = Path(self.figdir).joinpath(self.headname+'_source_detection.pdf')
                write_image(source_fig, str(objects_figname))
            except:
                exc_type, exc_value, exc_traceback = sys.exc_info()
                print(exc_value)
                sys.stdout.flush()



    def one_fibre_px(self):
        """Area of one fibre of this instrument mode on the white image, in pixels."""
        pix = WCS(fits.getheader(self.whiteimage)).celestial.proj_plane_pixel_scales()[0].value * 3600.0
        mode = str(fits.getheader(self.infiles[0]).get('OBSMODE', 'LIFU')).strip().upper()
        sizes = aps_constants.WEAVE_FIBRE_DIAMETER_ARCSEC
        diameter = sizes.get(mode, sizes['LIFU'])
        return float(np.pi * (0.5 * diameter / pix) ** 2)

    def object_extract_layered(self):
        """seg2d_mode = layered (aps_ifu_layered): writes the usual patch table and segmentation map, and beside
        them <head>_seg2d_layers.fits (kind, radius, lower limit, parent) and <head>_seg2d_noise.fits."""
        header = fits.getheader(self.whiteimage)
        self.extc_wcs = WCS(header)
        stars = []
        if self.gaia_stars is not None:
            snr = np.ma.filled(np.ma.asarray(self.gaia_stars['parallax_over_error'], dtype=float), 0.0)
            coords = SkyCoord(ra=self.gaia_stars['ra'], dec=self.gaia_stars['dec'], unit='deg', frame=ICRS())[snr > 5]
            if len(coords):
                x, y = self.extc_wcs.world_to_pixel(coords)
                stars = list(zip(np.atleast_1d(x).tolist(), np.atleast_1d(y).tolist()))
        if self.gaia_mode == 'catalog':
            stars = self.field_rules.star_pixels()
        # a given threshold wins; else the false-detection rate; else the fixed APS value
        thresh = self.explicit_thresh
        if thresh is None and self.false_rate is None:
            thresh = self.aps_thresh if self.aps_thresh is not None else 2.5
        maps = str(self.whiteimage).replace('_white.fits', '_white_maps.fits')
        result = aps_ifu_layered.run_field(
            self.infiles, self.whiteimage, maps, thresh=None if thresh is None else float(thresh),
            false_rate=self.false_rate, stars_xy=stars, apsob_flags=self.white_flags,
            skip_radius=self.mask_rad_arcsec if self.mask_stars else 0.0)
        objects, segmap, layers = aps_ifu_layered.as_seg2d_objects(result, self.radii_factor)
        n_detected = len(objects)
        if self.max_targets and n_detected > int(self.max_targets):
            objects, layers = objects[:int(self.max_targets)], layers[:int(self.max_targets)]
            segmap = np.where(segmap > int(self.max_targets), 0, segmap)
            print("WARNING: seg2d found %d detections, more than seg2d_max_targets=%d: kept the brightest"
                  % (n_detected, int(self.max_targets)))
        self.objects, self.segmap = objects, np.ascontiguousarray(segmap, dtype=np.int32)
        self.thresh_rule = 'false_rate' if thresh is None else 'fixed'
        cal = result['calibration']
        # membership by velocity of what lies on or near a large object (labels only)
        centres = {row['id']: (float(objects['x'][row['id'] - 1]), float(objects['y'][row['id'] - 1]))
                   for row in layers if row['kind'] == 'large'}
        if centres and len(layers) > len(centres):
            try:
                arms, aps_ids = aps_ifu_collapse.load_arms(self.infiles, **self.white_flags)
                cube = aps_ifu_membership.Cube(arms, aps_ids, self.segmap.shape)
                aps_ifu_membership.classify(cube, self.segmap, layers, centres, np.isfinite(result['white']),
                                            result['pixscale'])
                del arms, cube
            except Exception as _e:
                print("WARNING: membership by velocity not done: %s: %s" % (type(_e).__name__, _e))
        summary = dict(
            mode='layered', ext_thresh=result['thresh'], thresh_rule=self.thresh_rule, false_rate=self.false_rate,
            noise_rms=result['rms'], noise_source=(cal or {}).get('noise_source'),
            counts=(cal or {}).get('counts'),
            calibration_ok=None if cal is None else cal['noise_source'] not in ('blank-field threshold', 'no usable image'),
            minarea=result['minarea'], psf_arcsec=result['psf'], white_fill=self.white_fill,
            n_detected=int(n_detected), n_kept=int(len(objects)),
            n_peaks=int(result['n_peaks']), crowded=bool(result['crowded']),
            n_large=sum(row['kind'] == 'large' for row in layers),
            n_on_large=sum(row['parent_id'] > 0 for row in layers),
            n_linked=sum(row.get('velocity_class') == 'same' for row in layers))
        self.seg2d_summary = summary
        try:
            import json as _json
            print("SEG2D_SUMMARY " + _json.dumps(summary, sort_keys=True))
            with open(Path(self.outpath).joinpath(self.headname + '_seg2d_summary.json'), 'w') as _fh:
                _json.dump(summary, _fh, indent=1, sort_keys=True)
        except Exception as _e:
            print("WARNING: SEG2D summary not written: %s" % _e)
        self.layers = layers
        aps_ifu_layered.write_layers(Path(self.outpath).joinpath(self.headname + '_seg2d_layers.fits'), layers, result)
        aps_ifu_layered.write_noise(Path(self.outpath).joinpath(self.headname + '_seg2d_noise.fits'), result)
        sys.stdout.flush()
        self.create_aps_targets()
        try:
            blank = ~np.isfinite(result['white'])
            source_fig = _build_source_detection_figure(
                self.extc_wcs, result['model'], np.full(blank.shape, result['rms']),
                np.where(blank, np.nan, result['residual']), np.where(blank, np.nan, 0.0), objects, self.segmap,
                gaia_pix=None, mask_dim_pix=None, radii_factor=self.radii_factor, headname=self.headname)
            write_image(source_fig, str(Path(self.figdir).joinpath(self.headname + '_source_detection.pdf')))
        except Exception as _e:
            print("WARNING: source detection figure not written: %s: %s" % (type(_e).__name__, _e))



    def _segment_extract(self, extc_data, masked, wcs, coldhot=False):
        """(objects, segmap) of aps_ifu_segment on the white image with the slit residual removed, and in
        ``self.segment_areas`` the area of each object; None when it cannot be done (the ellipses of the usual
        extraction are then used)."""
        self.segment_areas = []
        try:
            cube = fits.getheader(str(aps_cube_corrections.reference_cube(self.infiles)), 1)
            image = np.array(extc_data, dtype=float)
            if image.shape != (cube['NAXIS2'], cube['NAXIS1']):
                raise RuntimeError("the white image is not on the grid of the cube")
            header = fits.getheader(self.whiteimage)
            pixscale = float(wcs.proj_plane_pixel_scales()[0].value) * 3600.0
            fwhm_pix = (self._seg2d_est or {}).get('fwhm_pix')
            if not fwhm_pix:
                found = aps_ifu_seg3d.estimate_psf_fwhm_pix(np.nan_to_num(image))
                fwhm_pix = found[0] if isinstance(found, tuple) else found
            psf = float(fwhm_pix) * pixscale if fwhm_pix and np.isfinite(fwhm_pix) else aps_ifu_segment.PSF_MIN_ARCSEC
            psf = float(np.clip(psf, aps_ifu_segment.PSF_MIN_ARCSEC, aps_ifu_segment.PSF_MAX_ARCSEC))
            views = [(None, None), (None, 0), (None, 1)]       # the white image, the blue arm, the red arm
            corrections, sigmas, slit = aps_ifu_segment.slit_correction(self.infiles, header, image.shape,
                                                                        views=views, **self.white_flags)
            correction, sigma_sky = corrections[0], sigmas[0]
            have = np.isfinite(image)
            self.footprint = have
            image = np.where(have, image + correction, np.nan)
            clean, _blank = aps_ifu_seg3d.prepare_white(image)
            sky, _rms, _info = aps_ifu_seg3d.robust_background(clean, ~have | masked, bw=64, bh=64)
            image = np.where(have, clean - sky.back(), np.nan)
            outline = aps_ifu_segment.field_outline(have)
            noise = aps_ifu_segment.field_noise(self.infiles, image, header, outline, psf / pixscale, pixscale,
                                                str(self.whiteimage).replace('_white.fits', '_white_maps.fits'),
                                                **self.white_flags)
            if self.star_holes:      # the residual of an excluded star in an exposure difference is not noise
                noise.images = aps_ifu_starmask.blank(noise.images, self.star_holes, psf / pixscale)
            parts = aps_ifu_segment.arm_images(self.infiles, image.shape, corrections[1:], **self.white_flags)
            if coldhot:
                objects, segmap, areas, info = aps_ifu_coldhot.segment_field(image, noise, psf / pixscale, pixscale,
                                                                             parts, seeing=psf)
            else:
                objects, segmap, areas, info = aps_ifu_segment.segment_field(image, noise, psf / pixscale, pixscale,
                                                                             sigma_sky, masked, parts)
        except Exception as err:
            print("WARNING: seg2d_region = segment failed, the ellipses are used: %s: %s" % (type(err).__name__, err))
            traceback.print_exc()
            return None
        info['slit'] = slit
        self.segment_areas, self.segment_info = areas, info
        if coldhot:
            print("seg2d coldhot: %d large objects, %d other parents, %d children; thresholds %.2f (cold) %.2f (hot); "
                  "PSF %.1f arcsec, margin %.1f arcsec" % (info['n_large'], info['n_parents'] - info['n_large'],
                  info['n_children'], info['threshold_cold'], info['threshold_hot'], info['psf_arcsec'],
                  info['margin_arcsec']))
            return objects, segmap
        print("seg2d segment: %d large, %d compact (%d inside another patch), %d with a possible blend, %d reaching "
              "the edge; thresholds %.2f (large) %.2f (compact); sky error %.3g; PSF %.1f arcsec"
              % (info['n_large'], info['n_compact'], info['n_children'], info['n_blend'], info['n_truncated'],
                                                   info['threshold_large'], info['threshold_compact'],
                                                   info['sigma_sky'], info['psf_arcsec']))
        return objects, segmap

    def _parents_extract(self, extc_data):
        """(objects, segmap) of aps_ifu_beam.segment (the fibres of the single exposures), its areas in
        ``self.segment_areas``; None when it cannot be done (the ellipses of the usual extraction are then used)."""
        self.segment_areas = []
        try:
            rules = getattr(self, 'field_rules', None)      # the catalogued stars tell a star cluster from a galaxy
            objects, segmap, areas, info = aps_ifu_beam.segment(self.infiles, with_children=self.children,
                                                                holes=self.star_holes,
                stars=rules.star_pixels() if rules is not None and rules.use_gaia else (), **self.white_flags)
            if segmap.shape != np.shape(extc_data):
                raise RuntimeError("the white image is not on the grid of the cube")
        except Exception as err:
            print("WARNING: seg2d_region = parents failed, the ellipses are used: %s: %s" % (type(err).__name__, err))
            traceback.print_exc()
            return None
        self.footprint = np.isfinite(extc_data)
        self.segment_areas, self.segment_info = areas, info
        if not info.get('mifu'):
            print("seg2d parents: %d parents and %d children from %d point sources, %d with a possible blend; thresholds "
                  "%.2f (point) %.2f (light); PSF %.1f arcsec, margin %.1f arcsec" % (info['n_parents'],
                  info.get('n_children', 0), info['n_peaks'], info['n_blend'], info['threshold'],
                  info['threshold_light'], info['psf_arcsec'], info['margin_arcsec']))
        return objects, segmap

    def _put_back(self, holes):
        """the excluded stars among `holes` (indices of star_holes) are left in their object (CORE_STAR)"""
        cut = [i for i, d in enumerate(self.star_discs)
               if d[3] in (aps_ifu_starmask.EXCLUDED_STAR, aps_ifu_starmask.WING)]
        back = [cut[h] for h in holes if self.star_discs[cut[h]][3] == aps_ifu_starmask.EXCLUDED_STAR]
        for i in back:
            self.star_discs[i] = (*self.star_discs[i][:3], aps_ifu_starmask.CORE_STAR)
        self.star_holes = [d[:3] for i, d in enumerate(self.star_discs) if i in cut and i not in back]
        rules = self.field_rules
        rules.exclude({i: v for i, v in rules.excluded.items() if i not in back}, rules.seen)
        return len(back)

    def _contrast_extract(self, extc_data, again=True):
        """(objects, segmap) of aps_ifu_sources.segment (white light and emission lines, local contrast in units of the
        measured noise), its areas in ``self.segment_areas``; None when it cannot be done (the ellipses of the usual
        extraction are then used)."""
        self.segment_areas = []
        try:
            observed, wcs_header = np.isfinite(extc_data), self.extc_wcs.to_header()
            objects, segmap, areas, info = aps_ifu_sources.segment(
                self.infiles, holes=self.star_holes, children=self.line_children, observed=observed,
                stars=[at for at, disc in zip(self.star_places, self.star_discs) if disc[3] == aps_ifu_starmask.OTHER_STAR],
                cut=[at for at, disc in zip(self.star_places, self.star_discs) if disc[3] == aps_ifu_starmask.EXCLUDED_STAR],
                core=[at for at, disc in zip(self.star_places, self.star_discs) if disc[3] == aps_ifu_starmask.CORE_STAR],
                wings=[(x, y, r) for x, y, r, bit in self.star_discs if bit == aps_ifu_starmask.WING],
                single_line=self.single_line, own_line=self.own_line,
                **self.white_flags)
            if segmap.shape != observed.shape:
                raise RuntimeError("the white image is not on the grid of the cube")
        except Exception as err:
            print("WARNING: seg2d_region = contrast failed, the ellipses are used: %s: %s" % (type(err).__name__, err))
            traceback.print_exc()
            return None
        under = info.get('lines', {}).get('under_stars') if again else None
        if under and self._put_back(under):
            print("seg2d star mask: %d excluded star(s) sit on an emission-line knot, left in the object; once more"
                  % len(under))
            return self._contrast_extract(extc_data, again=False)
        images = info.pop('images', {})             # what was searched, to look at; no product is made from it
        fits.HDUList([fits.PrimaryHDU()] + [fits.ImageHDU(v.astype(np.float32), header=wcs_header, name=k)
                                            for k, v in images.items()]).writeto(
            Path(self.outpath) / (self.headname + '_seg2d_images.fits'), overwrite=True, checksum=True)
        self.footprint = observed
        self.segment_areas, self.segment_info = areas, info
        if not info.get('mifu'):
            n = info['n_sources']
            print("seg2d contrast: %d whole object(s); %d sources (%d in white light, %d in both, %d in emission lines "
                  "only), %d of them inside a whole object%s; %d line(s) found; thresholds %s; beam %.1f arcsec"
                  % (info['n_whole'], sum(n.values()), n['white'], n['both'], n['line'], info['n_children'],
                     "" if self.line_children else " (no rows: seg2d_line_children off)", len(info['lines']['waves']),
                     info['threshold'], info['psf_arcsec']))
            for c in info['candidates']:            # the region of the object stays the same through all later steps
                c['inside'] = areas[c['inside']]['region'] if c['inside'] >= 0 else None
            self.candidates = info.pop('candidates')
        return objects, segmap

    def _write_candidates(self, patch_table):
        """<head>_seg2d_candidates.fits: sources that only one emission line shows (seg2d_single_line_patches off). They
        have no patch, so no spectrum, class or map is made of them. PARENT_LINES: the lines that object shows round the
        source, as wavelength:directions of six; PARENT_LINE: the one of them this source is at (0: none)"""
        names = ('ID', 'RA_icrs', 'DEC_icrs', 'X', 'Y', 'A_arcsec', 'B_arcsec', 'ANGLE', 'NSPAX', 'WAVE', 'SNR',
                 'EXTENDED', 'PARENT', 'PARENT_LINE', 'PARENT_LINES')
        rows = []
        for k, c in enumerate(self.candidates):
            region = c.pop('inside')
            aperture = None if region is None else next(
                (a['aperture'] for a in self.area_regions if a.get('region') is region), None)
            c['parent_id'] = aps_ifu_patchmap.id_of(aperture, patch_table)
            c['parent_aperture'] = aperture
            ra, dec = [float(v) for v in self.extc_wcs.pixel_to_world_values(c['x'], c['y'])]
            rows.append((k + 1, ra, dec, c['x'], c['y'], c['a_arcsec'], c['b_arcsec'], c['angle'], c['n_spaxels'],
                         c['wave'], c['sn'], c['extended'], c['parent_id'], c['own_line'] or 0.0,
                         ' '.join('%.1f:%d' % tuple(l) for l in c['parent_lines'][:40])))
        types = ('i4', 'f8', 'f8', 'i4', 'i4', 'f4', 'f4', 'f4', 'i4', 'f8', 'f4', 'bool', 'i4', 'f8', 'U400')
        table = Table(rows=rows or None, names=names, dtype=types)
        table.meta['EXTNAME'] = 'CANDIDATES'
        fits.HDUList([fits.PrimaryHDU(), fits.table_to_hdu(table)]).writeto(
            Path(self.outpath) / (self.headname + '_seg2d_candidates.fits'), overwrite=True, checksum=True)
        self.segment_info['candidates'], self.segment_info['n_candidates'] = self.candidates, len(rows)
        print("seg2d contrast: %d source(s) of a single emission line, not seen in white light: candidates without a "
              "patch, %d of them inside an object" % (len(rows), sum(c['parent_id'] > 0 for c in self.candidates)))

    def _extended_sources(self, image, wcs, ext_thresh, minarea, psf_pix):
        """(segmap, labels of the extended sources) of an image with every star disc filled, without splitting"""
        clean, _blank = aps_ifu_seg3d.prepare_white(image)
        blank = np.isnan(image)
        bkg, rms, _info = aps_ifu_seg3d.robust_background(clean, blank, bw=64, bh=64)
        data = np.where(blank, 0.0, clean - bkg.back())
        objects, segmap = sep.extract(np.ascontiguousarray(data), ext_thresh, minarea=minarea, err=rms, mask=blank,
                                      deblend_cont=1.0, segmentation_map=True)
        extended = []
        for k, found in enumerate(objects):
            region = segmap == k + 1
            width = aps_ifu_exclusion.light_width(image, float(found['x']), float(found['y']), region, psf_pix)
            if width > aps_ifu_exclusion.COMPACT_WIDTH * psf_pix or region.sum() > 4 * np.pi * (0.5 * psf_pix) ** 2:
                extended.append(k + 1)
        return segmap, extended

    def _mask_stars(self, data, wcs, ext_thresh, minarea):
        """The image the detection, the sizes and the figure are made from: the discs of the stars that overlap an
        extended source filled from the light round them (aps_ifu_starmask). Never the data of a spectrum."""
        rules = self.field_rules
        image = np.where(np.isfinite(data) & (data != 0), data, np.nan).astype(float)
        footprint = aps_ifu_segment.field_outline(np.isfinite(image))
        fwhm = aps_ifu_starmask.beam_arcsec(aps_cube_corrections.reference_cube(self.infiles))
        scale = aps_ifu_gaia.pixel_scale(wcs)
        if len(rules.stars['ra']):
            rules.place_stars(image)
            rules.restrict(footprint, aps_ifu_starmask.radii_arcsec(rules.stars, fwhm) / scale)
        stars = rules.stars
        if not len(stars['ra']):
            rules.exclude({}, np.array([], bool))
            print("seg2d star mask: no star on the field")
            return data
        gx, gy = [np.atleast_1d(v).astype(float) for v in wcs.world_to_pixel_values(stars['ra'], stars['dec'])]
        x, y, seen = aps_ifu_starmask.place(stars, image, wcs)
        radii = aps_ifu_starmask.radii_arcsec(stars, fwhm)
        masked = np.ones(len(x), bool)
        if self.star_radius == 'light':
            x, y, seen, radii, masked = self._star_light(image, wcs, x, y, seen, radii, scale)
        discs = aps_ifu_starmask.discs(x, y, radii / scale, image.shape)
        all_filled = aps_ifu_starmask.fill(image, aps_ifu_starmask.union(discs, range(len(discs)), image.shape))
        segmap, extended = self._extended_sources(all_filled, wcs, ext_thresh, minarea, fwhm / scale)
        crowds = aps_ifu_starmask.made_of_stars(segmap, extended, discs, x, y, np.isfinite(image))
        if crowds:
            extended = [k for k in extended if k not in crowds]
            print("seg2d star mask: %d region(s) made of stars: none of their stars is masked" % len(crowds))
        wing = [i for i in range(len(x)) if rules.where[i] == "wing"]
        over = [i for i in aps_ifu_starmask.overlapping(segmap, extended, discs, x, y, radii / scale)
                if i not in wing and masked[i]]
        core = aps_ifu_starmask.cores(image, all_filled, segmap, extended, x, y, radii / scale, fwhm / scale, over)
        over = [i for i in over if i not in core]
        ra, dec = wcs.pixel_to_world_values(x, y)
        stars['ra'], stars['dec'] = np.atleast_1d(ra).astype(float), np.atleast_1d(dec).astype(float)
        holes = sorted(over + wing)
        rules.exclude({i: float(radii[i]) for i in holes}, seen)
        self.star_holes = [(float(x[i]), float(y[i]), float(radii[i] / scale)) for i in holes]
        self.star_discs = [(float(x[i]), float(y[i]), float(radii[i] / scale),
                            aps_ifu_starmask.WING if i in wing else aps_ifu_starmask.EXCLUDED_STAR if i in over
                            else aps_ifu_starmask.CORE_STAR if i in core
                            else aps_ifu_starmask.OTHER_STAR) for i in range(len(x))]
        # as the catalogue has them: a star of a blend that is put on the nearest peak lands on its neighbour
        self.star_places = list(zip(gx.tolist(), gy.tolist()))
        inside = len(x) - len(wing)
        print("seg2d star mask: %d moving Gaia stars on the field, %d overlap an extended source (excluded from "
              "everything), %d are targets like any source; %d wing(s) of a bright star outside%s"
              % (inside, len(over), inside - len(over) - len(core), len(wing),
                 "; %d on the core of an extended object, left in it" % len(core) if core else ""))
        sizing = aps_ifu_starmask.fill(image, aps_ifu_starmask.union(discs, holes, image.shape))
        return np.where(np.isnan(sizing), data, sizing)

    def _star_light(self, image, wcs, x, y, seen, radii, scale):
        """seg2d_star_radius = light: a star is masked only where its own point-like light shows on the white image,
        out to where that light falls below the scatter round it (aps_ifu_starlight). Where there is too little data
        to tell, and for a bright star outside the field, the catalogue radius stays."""
        rules = self.field_rules
        stars = rules.stars
        cube = aps_cube_corrections.reference_cube(self.infiles)
        fwhm = aps_ifu_starlight.image_fwhm(fits.getheader(cube, 0))
        every = [(a, b) for a, b in zip(x, y)]
        others = stars.get('others')
        if others is not None and len(others['ra']):
            ox, oy = wcs.world_to_pixel_values(others['ra'], others['dec'])
            every += list(zip(np.atleast_1d(ox), np.atleast_1d(oy)))
        x, y, seen, radii = x.copy(), y.copy(), seen.copy(), np.array(radii, float)
        masked = np.ones(len(x), bool)
        for i in range(len(x)):
            if rules.where[i] == 'wing':
                continue
            found = aps_ifu_starlight.measure(image, x[i], y[i], scale, fwhm,
                                              others=[at for k, at in enumerate(every) if k != i])
            if found is None:
                continue
            if found['visible'] and found['point_like']:
                x[i], y[i], radii[i], seen[i] = found['x'], found['y'], found['radius'], True
            else:
                masked[i], radii[i] = False, 0.0
        print("seg2d star light: %d of %d stars show as a point source" % (int(masked.sum()), len(x)))
        return x, y, seen, radii, masked

    def _add_line_sources(self, objects, segmap, wcs):
        """seg2d_lines: what the summed emission lines show (aps_ifu_lines). Each line region becomes an object,
        sized by its own pixels; _link_lines then says whether it is a knot of a galaxy or a patch of its own. A
        region that is a whole detection over again adds nothing."""
        observed = self.observed
        stars = np.zeros(observed.shape, bool)
        yy, xx = np.indices(observed.shape)
        for x, y, radius in getattr(self, 'star_holes', None) or []:
            stars |= np.hypot(xx - x, yy - y) <= radius
        found = aps_ifu_lines.line_image(self.infiles, mask=stars, **self.white_flags)
        self.line_summary = dict(lines=[float(l['wave']) for l in found['lines']], n_flipped=int(found['n_flipped']),
                                 n_added=0)
        if found['snr'] is None:
            print("seg2d lines: no line image (%d features, %d in the flipped control)"
                  % (len(found['lines']), found['n_flipped']))
            return objects, segmap
        scale = aps_ifu_gaia.pixel_scale(wcs)
        area = np.pi * (aps_ifu_starmask.beam_arcsec(aps_cube_corrections.reference_cube(self.infiles))
                        / scale / 2.0) ** 2
        outline = aps_ifu_segment.field_outline(observed)
        snr = np.where(np.isfinite(found['snr']), found['snr'], 0.0)
        _objects, regions = aps_ifu_segment.extract(snr, aps_ifu_segment.gauss_threshold(outline, area), outline,
                                                    int(round(area)))
        segmap = segmap.copy()
        added = []
        for label in range(1, int(regions.max()) + 1):
            region = regions == label
            if not region.any() or stars[region].any():
                continue
            under = np.bincount(segmap[region], minlength=len(objects) + 1)
            if any(under[k] and under[k] >= 0.5 * (segmap == k).sum() and under[k] >= 0.5 * region.sum()
                   for k in range(1, len(under))):
                continue                                   # the same source as a detection of the white image
            row = np.zeros(1, dtype=objects.dtype)
            for name, value in aps_ifu_touch.measure(np.where(region, snr, 0.0), region).items():
                if name in row.dtype.names:
                    row[name] = value
            objects = np.concatenate([objects, row])
            segmap[region & (segmap == 0)] = len(objects)
            self.touch_own[len(objects) - 1] = region          # its row is the ellipse round these pixels
            self.line_regions.append(region)
            added.append(label)
        self.line_summary['n_added'] = len(added)
        print("seg2d lines: %d features, %d line region(s) beside the detections of the white image"
              % (len(found['lines']), len(added)))
        return objects, segmap

    def _link_lines(self, patch_table):
        """One patch holds a whole galaxy with its knots: a line region that lies in or touches the ellipse of
        another patch is its child (PARENT of the patch map) and that ellipse grows to enclose it; one linked to
        nothing stays a patch of its own. Linking is by position only. ``line_children`` off: the knot gets no row."""
        wcs, outline = self.extc_wcs, aps_ifu_segment.field_outline(self.observed)
        pixscale = aps_ifu_gaia.pixel_scale(wcs)
        reach = 0.5 * aps_ifu_starmask.beam_arcsec(aps_cube_corrections.reference_cube(self.infiles)) / pixscale
        yy, xx = np.indices(outline.shape)
        step = int(np.ceil(reach))
        disc = np.hypot(*np.mgrid[-step:step + 1, -step:step + 1]) <= reach

        def area_of(k):
            aperture = aps_ifu_patchmap.aperture_of(patch_table[k])
            return next((a for a in self.area_regions if a['aperture'] == aperture and not a.get('analysis')), None)

        def pixels(k):
            row = patch_table[k]
            return aps_ifu_gaia.ellipse_pixels(wcs, outline.shape, float(row['RA_icrs']), float(row['DEC_icrs']),
                                               float(row['A_world']) * 3600.0, float(row['B_world']) * 3600.0,
                                               float(row['angle'])) & outline

        targets = [k for k in range(len(patch_table)) if str(patch_table['type'][k]).strip() == 'T']
        knots = {}
        for k in targets:
            area = area_of(k)
            if area is not None and any(np.array_equal(area.get('own', area.get('region')), r) for r in self.line_regions):
                knots[k] = area
        parents = {k: pixels(k) for k in targets if k not in knots}
        links, grown = {}, {}
        for k, area in knots.items():
            region = area['region']
            near = ndimage.binary_dilation(region, structure=disc)
            found = [(int((parents[j] & region).sum()), int((parents[j] & near).sum()), int(parents[j].sum()), j)
                     for j in parents if (parents[j] & near).any() and parents[j].sum() > region.sum()]
            if not found:
                continue
            j = max(found)[3]
            links[k] = j
            if (region & ~parents[j]).any():
                grown.setdefault(j, parents[j].copy())
                grown[j] |= region
        for j, region in grown.items():
            old = area_of(j)
            x, y, a, b, angle = aps_ifu_segment.enclosing_ellipse(region, pixscale)
            place = wcs.pixel_to_world(x, y).transform_to('icrs')
            for name, value in (('RA_icrs', place.ra), ('DEC_icrs', place.dec)):
                patch_table[name][j] = value if isinstance(patch_table[name], u.Quantity) else value.deg
            patch_table['A_world'][j], patch_table['B_world'][j] = a / 3600.0, b / 3600.0
            patch_table['angle'][j] = angle
            entry = dict(aperture=aps_ifu_patchmap.aperture_of(patch_table[j]), spaxels=np.flatnonzero(region),
                         rule='linked', truncated=False, parent_id=0, blend=False, region=region)
            if old is None:
                self.area_regions.append(entry)
            else:
                old.update(entry)
        for k, j in links.items():
            knots[k]['parent_id'] = int(patch_table['id'][j])
        if (links or knots) and self.map_extra is None:
            self.map_extra = dict(header={}, leftout=None)
        if not self.line_children:
            for k in sorted(links, reverse=True):
                self.area_regions.remove(knots[k])
                patch_table.remove_row(k)
        print("seg2d lines: %d knot(s) of a patch%s, %d patch(es) of their own" % (
            len(links), "" if self.line_children else " (no rows: seg2d_line_children off)", len(knots) - len(links)))

    def _detect(self, data, rms, mask, threshold, minarea, nthresh):
        """(objects, segmentation map) of the sources of the white image: the one place the detection is made. Stars,
        exposure levels, touching pieces, line sources and the patch list are handled round it."""
        return sep.extract(data, threshold, minarea=minarea, deblend_nthresh=nthresh, err=rms, mask=mask,
                           segmentation_map=True, deblend_cont=1.0 if self.holey else 0.005)

    def _new_steps(self):
        """whether any step beside the plain detection is on; without one the table is that of the detection as it is"""
        return bool(self.region != 'ellipse' or self.star_mask or self.whole_field or self.keep_star_pixels
                    or self.lines or self.margin or self.touching != 'off')

    def _drop_empty(self, patch_table):
        """no patch without data: a target whose pixels (its area, else its ellipse) hold no observed spaxel has no
        spectrum and is taken out of the table"""
        observed = getattr(self, 'observed', None)
        if observed is None or getattr(self, 'white_fill', None) is None:       # not the image on the cube grid
            return patch_table
        if not self._new_steps():
            return patch_table
        areas = {tuple(a['aperture']): a for a in self.area_regions}
        empty = []
        for k, row in enumerate(patch_table):
            if str(row['type']).strip() != 'T':
                continue
            area = areas.get(tuple(aps_ifu_patchmap.aperture_of(row)))
            region = area['region'] if area is not None and area.get('region') is not None else \
                aps_ifu_gaia.ellipse_pixels(self.extc_wcs, observed.shape, float(row['RA_icrs']), float(row['DEC_icrs']),
                                            float(row['A_world']) * 3600.0, float(row['B_world']) * 3600.0,
                                            float(row['angle']))
            if not (region & observed).any():
                empty.append(k)
                self.area_regions = [a for a in self.area_regions if a is not area]
        if empty:
            print("WARNING: seg2d: patch id %s dropped: no observed spaxel in it"
                  % ", ".join(str(int(patch_table['id'][k])) for k in empty))
            patch_table.remove_rows(empty)
        return patch_table

    def _whole_field(self, patch_table, wcs, footprint):
        """What the patch map records beside the rows: the pixels left out, by reason, and for a patch whose ellipse
        covers more than ``whole_field_share`` of the observed field its analysis area: the whole field, which ExGal
        and Gal then take instead of the ellipse (the row and its classification are unchanged)."""
        kept, self.map_extra = self.map_extra, None
        if kept is not None:
            self.map_extra = kept
        if footprint is None or getattr(self, "white_fill", None) is None:    # not the APS image on the cube grid
            return
        if not self._new_steps():
            return
        cube = aps_cube_corrections.reference_cube(self.infiles)
        if aps_cube_corrections.ifu_mode(fits.getheader(cube)) == "MIFU":
            return
        yy, xx = np.indices(footprint.shape)
        left = np.zeros(footprint.shape, np.int16)
        for x, y, radius, bit in self.star_discs:
            left[(np.hypot(xx - x, yy - y) <= radius) & footprint] |= bit
        left[aps_ifu_segment.field_outline(footprint) & ~footprint] |= aps_ifu_starmask.NO_DATA

        def ellipse(row):
            return aps_ifu_gaia.ellipse_pixels(wcs, footprint.shape, float(row['RA_icrs']), float(row['DEC_icrs']),
                                               float(row['A_world']) * 3600.0, float(row['B_world']) * 3600.0,
                                               float(row['angle'])) & footprint

        chosen, share = None, 0.0
        targets = [k for k in range(len(patch_table)) if str(patch_table['type'][k]).strip() == 'T']
        for k in targets:
            part = float(ellipse(patch_table[k]).sum()) / max(int(footprint.sum()), 1)
            if part > share:
                chosen, share = k, part
        summary = dict(on=self.whole_field, share_setting=self.whole_field_share,
                       keep_star_pixels=self.keep_star_pixels, sources_included=self.whole_field_sources,
                       patch_id=0, patch_share=round(share, 3), n_spaxels=0)
        if self.whole_field and chosen is not None and share > self.whole_field_share:
            row = patch_table[chosen]
            own = ellipse(row)
            if not self.whole_field_sources:
                for k in targets:
                    if k != chosen:
                        left[ellipse(patch_table[k]) & ~own] |= aps_ifu_starmask.OTHER_SOURCE
            out = aps_ifu_starmask.OTHER_SOURCE
            if not self.keep_star_pixels:
                out |= aps_ifu_starmask.EXCLUDED_STAR | aps_ifu_starmask.OTHER_STAR | aps_ifu_starmask.WING
            analysis = footprint & ((left & out) == 0)
            aperture = aps_ifu_patchmap.aperture_of(row)
            self.area_regions = [a for a in self.area_regions if a['aperture'] != aperture]
            self.area_regions.append(dict(aperture=aperture, spaxels=np.flatnonzero(analysis), rule='field',
                                          truncated=True, parent_id=0, parent_aperture=None, blend=False, analysis=True, region=analysis))
            summary.update(patch_id=int(row['id']), n_spaxels=int(analysis.sum()))
            print("seg2d whole field: patch id=%d covers %.0f%% of the observed field (more than %.0f%%): ExGal and "
                  "Gal take %d of its %d spaxels" % (row['id'], 100 * share, 100 * self.whole_field_share,
                                                    analysis.sum(), footprint.sum()))
        wing = sum(bit == aps_ifu_starmask.WING for *_d, bit in self.star_discs)
        excluded = sum(bit == aps_ifu_starmask.EXCLUDED_STAR for *_d, bit in self.star_discs)
        core = sum(bit == aps_ifu_starmask.CORE_STAR for *_d, bit in self.star_discs)
        rules = self.field_rules
        stars = dict(on=self.star_mask)
        if rules is not None and rules.use_gaia:
            others = rules.stars.get('others') or dict(ra=[])
            stars.update(catalogue_ok='error' not in rules.stars['provenance'], n_stars=len(self.star_discs) - wing,
                         n_excluded=excluded, n_free=len(self.star_discs) - wing - excluded - core,
                         n_wing=wing, n_core=core,
                         n_not_moving=len(others['ra']))
        self.seg2d_summary.update(star_mask=stars, whole_field=summary, holes_share=round(self.holes, 3),
                                  footprint_spaxels=int(footprint.sum()))
        try:
            import json as _json
            with open(Path(self.outpath).joinpath(self.headname + '_seg2d_summary.json'), 'w') as _fh:
                _json.dump(self.seg2d_summary, _fh, indent=1, sort_keys=True)
        except Exception as _e:
            print("WARNING: SEG2D summary not written: %s" % _e)
        if self.star_mask or self.keep_star_pixels or summary['patch_id']:
            self.map_extra = dict(leftout=left, header=dict(
                KEEPSTAR=self.keep_star_pixels, WHOLEFLD=self.whole_field, WFSHARE=self.whole_field_share,
                WFSRC=self.whole_field_sources, WFID=summary['patch_id']))

    def _touch_ellipses(self, patch_table, extc_table):
        """seg2d_touching = dip: the row of a fainter touching object is the smallest ellipse round its own light
        above the dip and a margin, taken as it is by the stages (an area of the patch map)"""
        pixscale = aps_ifu_gaia.pixel_scale(self.extc_wcs)
        margin = aps_ifu_exclusion.margin_arcsec(self.seg2d_summary.get('psf_arcsec') or aps_ifu_starmask.beam_arcsec(
            aps_cube_corrections.reference_cube(self.infiles)))
        outline = aps_ifu_segment.field_outline(self.observed)
        labels = {int(i): int(k) for i, k in zip(extc_table['id'], extc_table['label'])}
        for k, row in enumerate(patch_table):
            own = self.touch_own.get(labels.get(int(row['id']), 0) - 1) if str(row['type']) == 'T' else None
            if own is None:
                continue
            region = aps_ifu_exclusion.grow(own, margin / pixscale) & outline
            x, y, a, b, angle = aps_ifu_segment.enclosing_ellipse(region, pixscale)
            place = self.extc_wcs.pixel_to_world(x, y).transform_to('icrs')
            for name, value in (('RA_icrs', place.ra), ('DEC_icrs', place.dec)):
                patch_table[name][k] = value if isinstance(patch_table[name], u.Quantity) else value.deg
            patch_table['A_world'][k], patch_table['B_world'][k] = a / 3600.0, b / 3600.0
            patch_table['angle'][k] = angle
            self.area_regions.append(dict(aperture=aps_ifu_patchmap.aperture_of(patch_table[k]),
                                          spaxels=np.flatnonzero(region), rule='touch', truncated=False, parent_id=0,
                                          blend=True, region=region, own=own))
            if self.map_extra is None:
                self.map_extra = dict(header={}, leftout=None)

    def _area_rows(self, extc_table, pxsc):
        """Give each row the ellipse with the moments of its area, about its position; ``self.area_regions`` keeps
        the spaxels for the patch map."""
        pixscale = float(pxsc) * 3600.0
        self.area_regions = []
        ids = {int(row['label']) - 1: int(row['id']) for row in extc_table}
        for row in extc_table:
            area = self.segment_areas[int(row['label']) - 1]
            a, b, angle = aps_ifu_segment.moments_ellipse(area['region'], float(row['x']), float(row['y']), pixscale)
            row['A_world'], row['B_world'], row['angle'] = a / 3600.0, b / 3600.0, angle
            parent = ids.get(area.get('parent', -1), 0)
            height, width = area['region'].shape
            centre = dict(row=min(max(int(round(float(row['y']))), 0), height - 1),
                          column=min(max(int(round(float(row['x']))), 0), width - 1))
            self.area_regions.append(dict(area, **centre, parent_id=parent, aperture=aps_ifu_patchmap.aperture_of(row),
                                          spaxels=np.flatnonzero(area['region'])))
            print("INFO: patch area id=%d %s%s: %d spaxels, ellipse %.1f x %.1f arcsec%s%s" %
                  (row['id'], area['rule'], " (part of id=%d)" % parent if parent else "",
                   int(area['region'].sum()), a, b, ", possible blend" if area.get('blend') else "",
                   ", reaches the edge of the field (lower limit)" if area['truncated'] else ""))

    def _area_ellipses(self, patch_table):
        """Put on each row of a detected area the smallest ellipse around that area (the stages extract it, without a
        size factor); report how much of it lies outside the area and which other patches' centres it holds."""
        wcs = self.extc_wcs
        pixscale = float(wcs.proj_plane_pixel_scales()[0].value) * 3600.0
        kept = []
        for area in self.area_regions:
            found = [k for k, row in enumerate(patch_table) if str(row['type']) == 'T'
                     and aps_ifu_patchmap.aperture_of(row) == area['aperture']]
            if found:
                kept.append((found[0], area))
        outline = aps_ifu_segment.field_outline(self.footprint)
        for k, area in kept:
            held, tolerance = area['region'], 1e-5
            if area.get('margin'):      # parents: the ellipse holds a margin round the area as well
                held = aps_ifu_exclusion.grow(held, area['margin'] / pixscale) & (outline | held)
                tolerance = 1e-3        # large areas; the ellipse still holds every corner
            x, y, a, b, angle = aps_ifu_segment.enclosing_ellipse(held, pixscale, tolerance)
            place = wcs.pixel_to_world(x, y).transform_to('icrs')
            for name, value in (('RA_icrs', place.ra), ('DEC_icrs', place.dec)):
                patch_table[name][k] = value if isinstance(patch_table[name], u.Quantity) else value.deg
            patch_table['A_world'][k], patch_table['B_world'][k] = a / 3600.0, b / 3600.0
            patch_table['angle'][k] = angle
            area['aperture'] = aps_ifu_patchmap.aperture_of(patch_table[k])
            inside = aps_ifu_segment.inside_ellipse(area['region'].shape, x, y, a, b, angle, pixscale)
            inside &= self.footprint
            outside = 1.0 - (inside & area['region']).sum() / max(int(inside.sum()), 1)
            others = [int(patch_table['id'][j]) for j, other in kept
                      if j != k and inside[other['row'], other['column']]]
            print("INFO: patch id=%d ellipse %.1f x %.1f arcsec around its area: %.0f%% of it outside the area%s"
                  % (patch_table['id'][k], a, b, 100 * outside,
                     ", holds the centres of id %s" % ", ".join(map(str, others)) if others else ""))
        margins = [area['margin'] for _k, area in kept if area.get('margin')]
        if margins:
            patch_table.meta[aps_ifu_exclusion.MARGIN_CARD] = round(float(max(margins)), 3)

    def _star_areas(self, patch_table):
        """a patch made for a star that is cut out is taken with its own ellipse, as every row beside the areas"""
        shape = np.shape(self.segmap)
        for row in patch_table:
            if str(row['type']) != 'T' or float(row['flag']) != aps_ifu_gaia.STAR_PATCH_FLAG:
                continue
            region = aps_ifu_gaia.ellipse_pixels(self.extc_wcs, shape, float(row['RA_icrs']), float(row['DEC_icrs']),
                                                 float(row['A_world']) * 3600.0, float(row['B_world']) * 3600.0,
                                                 float(row['angle'])) & self.footprint
            x, y = self.extc_wcs.world_to_pixel(SkyCoord(float(row['RA_icrs']) * u.deg, float(row['DEC_icrs']) * u.deg))
            self.area_regions.append(dict(region=region, rule='star', truncated=False, parent=-1, parent_id=0,
                                          blend=False, row=int(round(float(y))), column=int(round(float(x))),
                                          aperture=aps_ifu_patchmap.aperture_of(row),
                                          spaxels=np.flatnonzero(region)))

    def _margin_ellipses(self, patch_table, extc_table):
        """seg2d_margin: every detection's ellipse holds its detected pixels and a margin round them (never less than
        one fibre; the PSF of the image when wider). An ellipse that does already stays; none gets smaller."""
        wcs = self.extc_wcs
        pixscale = float(wcs.proj_plane_pixel_scales()[0].value) * 3600.0
        psf = self.seg2d_summary.get('psf_arcsec')
        if not psf and self._seg2d_est:
            psf = self._seg2d_est['fwhm_pix'] * pixscale
        margin = aps_ifu_exclusion.margin_arcsec(psf)
        image = fits.getdata(self.whiteimage)
        outline = aps_ifu_segment.field_outline(np.isfinite(image) & (image != 0))
        areas = {tuple(a['aperture']): a for a in (self.area_regions if self.region != 'ellipse' else [])}
        labels = {int(i): int(k) for i, k in zip(extc_table['id'], extc_table['label'])}
        enlarged, added = 0, np.zeros(outline.shape, bool)
        for k, row in enumerate(patch_table):
            if str(row['type']) != 'T' or float(row['flag']) == aps_ifu_gaia.STAR_PATCH_FLAG:
                continue        # a patch made for a cut star is its mask disc, taken as it is
            area = areas.get(tuple(aps_ifu_patchmap.aperture_of(row)))
            if area is not None:
                region = area['region']
            elif int(row['id']) in labels and self.segmap is not None:
                region = self.segmap == labels[int(row['id'])]
            else:
                continue
            x, y = wcs.world_to_pixel(SkyCoord(float(row['RA_icrs']) * u.deg, float(row['DEC_icrs']) * u.deg))
            now = (float(x), float(y), float(row['A_world']) * 3600.0, float(row['B_world']) * 3600.0,
                   float(row['angle']))
            new, grown = aps_ifu_exclusion.ellipse_with_margin(region, now, outline, pixscale, margin,
                                                              refit=area is not None)
            added |= grown & ~region
            if new == now:
                continue
            enlarged += 1
            place = wcs.pixel_to_world(new[0], new[1]).transform_to('icrs')
            for name, value in (('RA_icrs', place.ra), ('DEC_icrs', place.dec)):
                patch_table[name][k] = value if isinstance(patch_table[name], u.Quantity) else value.deg
            patch_table['A_world'][k], patch_table['B_world'][k] = new[2] / 3600.0, new[3] / 3600.0
            patch_table['angle'][k] = new[4]
            if area is not None:
                area['aperture'] = aps_ifu_patchmap.aperture_of(patch_table[k])
        patch_table.meta[aps_ifu_exclusion.MARGIN_CARD] = round(margin, 3)
        print("INFO: seg2d margin %.1f arcsec: %d ellipses enlarged; %.0f arcsec2 of margin round the detections"
              % (margin, enlarged, float(added.sum()) * pixscale ** 2))

    def _apply_field_rules(self, patch_table, extc_table):
        """whole-field target and star mask rows (aps_ifu_gaia); the target rows are not changed"""
        image = fits.getdata(self.whiteimage).astype(np.float64)
        labels = None
        if extc_table is not None and self.segmap is not None:
            # label k of the segmentation map is object k-1; the T rows are the objects in order of flux
            flux = Table(self.objects)
            flux['label'] = np.arange(len(flux)) + 1
            flux.sort('flux', reverse=True)
            labels = [int(v) for v in flux['label']]
        fwhm = self.seg2d_summary.get('psf_arcsec')
        if not fwhm and self._seg2d_est:
            fwhm = self._seg2d_est['fwhm_pix'] * aps_ifu_gaia.pixel_scale(self.field_rules.wcs)
        return self.field_rules.apply(patch_table, image, segmap=self.segmap, labels=labels, fwhm=fwhm)


    def create_aps_targets(self):


        if (self.objects is None) or len(self.objects) == 0:

            print('WARNING: This module needs at least one target (Only the full-field info will be generated)')


        ### STEP1: Create a Table structure and fill it with info of the whole field (original field)
        ## The main reason behind defining this is that, if extractor code failed to extract any objects, we have this patch_table
        ## that contains the full-field and information of mask stars


        patch_table = Table()
        patch_table['id'] = [0]
        patch_table['RA_icrs'] = [self.icrs_param['RA_CENT']] * u.degree
        patch_table['DEC_icrs'] = [self.icrs_param['DEC_CENT']] * u.degree
        width, height = whole_field_axes(getattr(self, 'infiles', None),
                                         self.icrs_param['RA_WIDTH'], self.icrs_param['DEC_WIDTH'])
        patch_table['A_world'] = [width] * u.degree
        patch_table['B_world'] = [height] * u.degree
        patch_table['angle'] = [0.0] * u.degree
        patch_table['flag'] = [0.0]
        patch_table['type'] = ['C'] # type M:mask, T: Target, C: Centre



        ### STEP2: Create a Table structure out of objects with structure similar to patch_table
        if (self.objects is not None) and len(self.objects) > 0 :

            extc_table=Table(self.objects)
            extc_table.add_column(np.arange(len(extc_table), dtype=np.int32)+1, name='label')   # in the segmentation map

            extc_table.sort('flux', reverse=True)

            ## IMPORTANT: ID here starts from 1. Because we have dedicate id=0 to the whole image
            ## And please note, this IDs are not matched with the ids from the segment map

            extc_table.add_column(np.arange(len(extc_table), dtype=np.int32)+1, index=0, name='id')

            ## Evaluate pixel_scale in degree
            pxsc = self.extc_wcs.proj_plane_pixel_scales()[0].value
            xy_world_icrs = self.extc_wcs.pixel_to_world(extc_table['x'],extc_table['y'] ).transform_to('icrs')
            xy_world_fk5_2000 = self.extc_wcs.pixel_to_world(extc_table['x'],extc_table['y'] ).transform_to(FK5(equinox='J2000'))
            extc_table.add_column(xy_world_icrs.ra, name='RA_icrs')
            extc_table.add_column(xy_world_icrs.dec, name='DEC_icrs')


            ## Following the source extractor manual:
            # The ellipse’s major and minor axes are multiplied by radii_factor = 7 (which corresponds roughly to twice the size of the isophotal footprint on each axis).
            extc_table.add_column(extc_table['a']*self.radii_factor*pxsc, name='A_world')
            extc_table['A_world'].unit = u.degree
            extc_table.add_column(extc_table['b']*self.radii_factor*pxsc, name='B_world')
            extc_table['B_world'].unit = u.degree
            extc_table.add_column(extc_table['theta']*57.2958, name='angle')
            extc_table['angle'].unit = u.degree
            extc_table['angle'].info.format = '9.3f'
            extc_table['theta'].unit = u.radian
            extc_table.add_column('T', name='type')

            if self.region != 'ellipse' and self.segment_areas:
                self._area_rows(extc_table, pxsc)

            patch_table_objects = extc_table['id', 'RA_icrs', 'DEC_icrs', 'A_world', 'B_world', 'angle', 'flag', 'type']
            # "flag" of a patch table is provenance: 3 a target added by seg3d, 4 a star mask, else 0. sep has bits of
            # its own in the same name (1 merged, 2 truncated, together 3), which do not go into the table.
            bits = np.asarray(patch_table_objects['flag'])
            if np.any(bits):
                print("INFO: extraction flags of sep, not written to the patch table (id: flag): %s"
                      % ", ".join("%d: %d" % (i, f) for i, f in zip(patch_table_objects['id'], bits) if f))
            patch_table_objects.replace_column('flag', np.zeros(len(patch_table_objects)))


            ### STEP3: Vertically Join two tables (objects if available and original patch_table (full_field))
            patch_table = vstack([patch_table,patch_table_objects], join_type='exact')
        else:
            extc_table = None

        ### STEP4: Add MASK stars to the table
        if self.mask_stars and self.gaia_stars is not None:

            if self.extc_wcs.wcs.radesys.lower().replace(" ", "") == 'fk5':
                coords_gaia_wcs = SkyCoord(ra=self.gaia_stars['ra'], dec= self.gaia_stars['dec'], unit='deg', frame=ICRS())
                coords_gaia_wcs= coords_gaia_wcs.transform_to(FK5(equinox='J2000'))

            elif self.extc_wcs.wcs.radesys.lower().replace(" ", "") == 'icrs':
                coords_gaia_wcs = SkyCoord(ra=self.gaia_stars['ra'], dec= self.gaia_stars['dec'], unit='deg', frame=ICRS())


            for cgw in coords_gaia_wcs:
                # Check if the coordinate coming from gaia is covered by the current field
                if self.extc_wcs.footprint_contains(cgw):

                    patch_table.add_row([np.max(patch_table['id'])+1, # id (stars from the last id of the main targets)
                                    cgw.transform_to('icrs').ra, # RA_icrs
                                    cgw.transform_to('icrs').dec, # DEC_icrs
                                    self.mask_rad_arcsec*2.0/3600.0, # a_world (in degree)
                                    self.mask_rad_arcsec*2.0/3600.0, # b_world (in degree)
                                    0.0, # angle
                                    0, #flag
                                    'M' # type M:mask, T: Target, C: Centre
                        ])


        # parents: the field rules see the apertures that are extracted
        areas = self.region != 'ellipse' and self.segment_areas and extc_table is not None
        fibre_areas = areas and self.region in ('parents', 'coldhot', 'contrast')     # the row is the ellipse round its area
        if fibre_areas:
            self._area_ellipses(patch_table)

        if self.field_rules is not None:
            if fibre_areas:
                # what is extended is known from the detection: a galaxy is, a child is not; else its light tells
                self.field_rules.known_extended = [(a['aperture'], a['rule'] not in ('child', 'nucleus'))
                                                   for a in self.area_regions
                                                   if a['rule'] in ('child', 'nucleus') or a.get('smooth')]
            patch_table = self._apply_field_rules(patch_table, extc_table)

        if areas and self.region == 'segment':
            self._area_ellipses(patch_table)
        if areas:
            self._star_areas(patch_table)

        if self.margin and self.region not in ('parents', 'coldhot', 'contrast') and extc_table is not None:
            self._margin_ellipses(patch_table, extc_table)

        if self.touch_own and extc_table is not None:
            self._touch_ellipses(patch_table, extc_table)
        if self.line_regions:
            self._link_lines(patch_table)
        patch_table = self._drop_empty(patch_table)
        aps_ifu_patchmap.name_parents(self.area_regions, patch_table)
        if self.candidates is not None:
            self._write_candidates(patch_table)
        self._whole_field(patch_table, self.extc_wcs, getattr(self, 'observed', None))

        ### Step 5 (method 1): Create empty columns for redshift/classification info
        self.class_at = [(a['aperture'], *(float(v) for v in self.extc_wcs.pixel_to_world_values(*a['spectrum_at'])))
                         for a in self.area_regions if a.get('spectrum_at') is not None]
        if self.region == 'contrast':
            self.parents = [(a['aperture'], a['parent_aperture']) for a in self.area_regions
                            if a.get('parent_aperture') is not None]
        # patch_table.add_column(np.nan, name='Z')
        # patch_table.add_column(np.nan, name='ZERR')
        # patch_table.add_column(np.nan, name='ZWARN')
        # patch_table.add_column('%10s'%('nan'), name='CLASS')


        ### Step 5 (method 2): Create empty columns for redshift/classification info
        ## Note: We had to create a table with the same number of rows as the patch_table
        ## and then fill it with nan values and then stack it with the original patch_table
        ## We could not simply use add_column to the patch_table as that way, we could not define dtype for each column
        ## especially here that we should set dtype='object' for the CLASS columns to be able to deal with arbitrary size strings

        lpt = len(patch_table)
        patch_table_class = Table([ [[np.nan] * self._class_ntop for _ in range(lpt)], [[np.nan] * self._class_ntop for _ in range(lpt)] , [[np.nan] * self._class_ntop for _ in range(lpt)], [[''] * self._class_ntop for _ in range(lpt)] ], \
            names=('Z','ZERR', 'ZWARN', 'CLASS'), dtype=('float','float', 'float', 'U18'))
        patch_table = hstack([patch_table,patch_table_class])

        ### STEP6: write outputs
        targets_fits  = Path(self.outpath).joinpath(self.headname+'_targets'+'.fits')
        patch_table_hdu = fits.table_to_hdu(patch_table)
        patch_table_hdu.writeto(targets_fits, overwrite=True, checksum=True)
        self.targets_fname  = targets_fits

        try:

            segments_fits = Path(self.outpath).joinpath(self.headname+'_segments'+'.fits')
            segments_hdu = fits.PrimaryHDU(self.segmap, header = self.extc_wcs.to_header())
            if fits.getheader(self.whiteimage).get('APSWCSFX'):
                segments_hdu.header['APSWCSFX'] = (True, 'CRPIX moved by APS for the CPS light offset')
            segments_hdu.writeto(segments_fits, overwrite=True, checksum=True)
            self.segments_fname = segments_fits
        except:
            print('Warning: No segmentation map has been generated. If you need it, set seg2d_extract to True')


        self.patch_table = patch_table
        self.extc_table  = extc_table
        ## keep filenames for targets and segments (fits files)


        return patch_table



    # return the original WCS (infile)
    def get_wcs(self):
        return self.wcs


    # return the APS-RADY table of objects
    def get_patch_table(self):
        return self.patch_table

    # return the original extraction table with no modification
    def get_extc_table(self):
        return self.extc_table


    # return segments filename (full path)
    def get_seg_fname(self):
        return self.segments_fname

    # return targets filename (full path)
    def get_targets_fname(self):
        return self.targets_fname


# Define the custom converter for columns with arrays
def str_to_array(s):
    return np.array([float(value) for value in s.split(',')])


def whole_field_axes(infiles, width, height):
    """Axes of the whole-field patch. An mIFU bundle is one patch: its ellipse goes through the corners of the cube,
    so that no fibre is cut off. A LIFU keeps the ellipse inside the cube."""
    if not infiles:
        return width, height
    header = fits.getheader(aps_cube_corrections.reference_cube(infiles), 0)
    grow = np.sqrt(2.0) if aps_cube_corrections.ifu_mode(header) == "MIFU" else 1.0
    return width * grow, height * grow


def ifu_make_central_patch(infiles, headname, outpath, class_ntop=1):
    """
    Create a minimal single-target patch file from the IFU field centre.

    Used when seg2d=False but class_patch=True: no segmentation is run, so
    there is no initial target list.  This function reads the WCS of the
    collapsed white-light extension (ext 6) from the first input file,
    computes the field centre and angular extent, and writes a one-row patch
    table (type='C') to disk.

    Returns the Path of the written FITS file.
    """
    _COLLAPSE_EXT = 6

    wcs   = WCS(aps_cube_corrections.file_header(aps_cube_corrections.reference_cube(infiles), _COLLAPSE_EXT))

    assert wcs.wcs.radesys.lower().strip() == 'icrs', \
        "Expected ICRS coordinate system in collapsed extension WCS"

    footprint = wcs.calc_footprint()                          # (4, 2) corners
    sky       = SkyCoord(footprint, frame=ICRS(), unit="deg")
    ra_vals   = sky.ra.value
    dec_vals  = sky.dec.value

    ra_cent, ra_width = ra_extent(ra_vals)
    dec_cent = (dec_vals.min() + dec_vals.max()) / 2.0
    dec_width = dec_vals.max() - dec_vals.min()

    patch_table = Table()
    patch_table['id']       = [0]
    patch_table['RA_icrs']  = [ra_cent]  * u.degree
    patch_table['DEC_icrs'] = [dec_cent] * u.degree
    ra_width, dec_width = whole_field_axes(infiles, ra_width, dec_width)
    patch_table['A_world']  = [ra_width]  * u.degree
    patch_table['B_world']  = [dec_width] * u.degree
    patch_table['angle']    = [0.0]      * u.degree
    patch_table['flag']     = [0.0]
    patch_table['type']     = ['C']

    patch_table_class = Table(
        [
            [[np.nan] * class_ntop],
            [[np.nan] * class_ntop],
            [[np.nan] * class_ntop],
            [['']     * class_ntop],
        ],
        names=('Z', 'ZERR', 'ZWARN', 'CLASS'),
        dtype=('float', 'float', 'float', 'U18'),
    )
    patch_table = hstack([patch_table, patch_table_class])

    targets_fits = Path(outpath) / (headname + '_targets.fits')
    fits.table_to_hdu(patch_table).writeto(
        str(targets_fits), overwrite=True, checksum=True
    )

    print(f"INFO: Central-field patch created: {targets_fits}")
    print(f"      RA={ra_cent:.5f} deg  Dec={dec_cent:.5f} deg  "
          f"A={ra_width*3600:.1f}\"  B={dec_width*3600:.1f}\"")

    return targets_fits


def _patch_map(wanted, infiles, outpath, headname, patch_file, mod_patch_file, areas=(), extra=None):
    """Write the patch map of the tables just written (``--patch_map``), or remove that of an earlier run. A map that
    cannot be written is reported and removed: the stages then use the ellipses of the table."""
    if wanted:
        try:
            extra = dict(extra or {})
            if areas:       # the ids of the final table, which the classification made
                extra["header"] = aps_ifu_patchmap.renumber(outpath, headname, Table.read(str(mod_patch_file)), areas,
                                                            extra.get("header") or {})
            aps_ifu_patchmap.write_for_tables(aps_cube_corrections.reference_cube(infiles), outpath, headname, mod_patch_file, [patch_file], areas, **(extra or {}))
            return
        except Exception as err:
            print("WARNING: patch map not written: %s: %s" % (type(err).__name__, err))
            traceback.print_exc()
    aps_ifu_patchmap.clear(outpath, headname, [patch_file, mod_patch_file])


def _patch_redshift(*args, **kwargs):
    """(outputs of rrweave_worker, None, None), or ((None,) * 4, status, exception) for a patch that fails."""
    try:
        outputs = rrweave_worker(*args, raise_errors=True, **kwargs)
        if outputs[1] is not None:
            return outputs, None, None
        status, error = aps_ifu_patch_status.RR_FAILED, RuntimeError("redrock returned no result")
    except NoSpectraError as err:
        status, error = aps_ifu_patch_status.NO_SPECTRA, err
    except (Exception, SystemExit) as err:
        traceback.print_exc()
        status, error = aps_ifu_patch_status.RR_FAILED, err
    return (None,) * 4, status, error


def excluded_star_areas(field_rules, row, patch_table):
    """the ellipses of the excluded stars that apply to a row (mask_areas of a spectrum), None without one"""
    if getattr(field_rules, "excluded", None) is None:
        return None
    areas = [[float(m["RA_icrs"]), float(m["DEC_icrs"]), float(m["A_world"]) * 3600.0, float(m["B_world"]) * 3600.0,
              float(m["angle"])] for m in mask_rows_of(row, patch_table) if float(m["flag"]) == STAR_MASK_FLAG]
    return areas or None


def ifu_class(infiles, headname, patch_file, class_templates, class_templates_ARC=None,\
    aps_ids=None, mask_aps_ids=None ,z_rad=1.5, wlranges= None,figdir= None, ncpus=2, arms_ratio=None,join_arms=False, class_ntop=1, catdir=None, caldir=None, IFU_config_dir=None,targclass=None,targsrvy=None,
    spaxel_weighted_lsf=True, patch_errors=None, field_rules=None, class_at=(), rr_profile=None, parents=(), parent_check=None):
    """
    rr_profile : str, optional
        Redrock settings profile (aps_rr --rr_profile); None: $APS_RR_PROFILE or measured; legacy: as before.
    patch_errors : list, optional
        Gets one entry per patch without a redshift (see aps_ifu_patch_status).
    class_at : list of (aperture, ra, dec)
        Where the spectrum of a row with that aperture is taken: the ellipse round an area need not be centred on the
        light, and the spectrum of a galaxy belongs on its nucleus. Default: the centre of the row.
    parents : list of (aperture, aperture of the parent)
        Parts of an object: their redshift is held against that of the parent (aps_ifu_parentz).
    parent_check : list, optional
        Gets the outcome per part.
    spaxel_weighted_lsf : bool, optional
        Per-spaxel LSF for the collapsed classification/redshift spectrum
        this function builds -- **default `True`** as of v1.9 (all IFU
        pipeline code defaults to spaxel-weighted LSF now; pass `False`
        explicitly to fall back to the old flat-global-curve behaviour).
        Threaded down through `rrweave_worker`/`read_spectra` into the
        collapsing `APSOB`'s own `spaxel_weighted_lsf` -- see
        `aps_utils.py`'s collapse block for how the collapsed spectrum's
        own 'fwhm' becomes a real flux-weighted average of its
        contributing spaxels' per-spaxel LSF instead of the flat global
        curve.
    """




    ## check if PCA REDROCK templates exist
    assert Path(class_templates).is_dir(), 'No Redrock templates directory found'


    # ----------------------------------------------------------------
    # TEMPORARY: Auto-derive class_templates_ARC from class_templates
    # if not provided.
    # TODO: Replace this with explicit class_templates_ARC path in
    # all configs once updated.
    # ----------------------------------------------------------------
    if class_templates_ARC is None and class_templates is not None:
        templates_str = str(class_templates).strip()
        if 'templates_RR' in templates_str:
            class_templates_ARC = templates_str.replace(
                'templates_RR', 'templates_ARC_RR')
            print(f"\n{'='*70}")
            print(f"  *** TEMPORARY WARNING ***")
            print(f"  class_templates_ARC not set — auto-derived from "
                f"class_templates path:")
            print(f"  class_templates    : {templates_str}")
            print(f"  class_templates_ARC: {class_templates_ARC}")
            print(f"  Please update your config/script to set "
                f"class_templates_ARC explicitly.")
            print(f"  This auto-derivation will be removed in a future version.")
            print(f"{'='*70}\n")

            # Verify derived path exists
            if not Path(class_templates_ARC).exists():
                print(f"  *** WARNING: derived class_templates_ARC path "
                    f"does not exist:")
                print(f"  {class_templates_ARC}")
                print(f"  Continuing without archetypes — results may be wrong!")
                class_templates_ARC = None
        else:
            print(f"\n  WARNING: class_templates_ARC not set and cannot be "
                f"auto-derived")
            print(f"  (class_templates path does not contain 'templates_RR')")
            print(f"  class_templates: {templates_str}")
            print(f"  Continuing without archetypes — results may be wrong!\n")


    if class_templates_ARC is not None:
        assert Path(class_templates_ARC).is_dir(), 'No Redrock ARC templates directory found'

    ## Check if the patch file (fits table) is available
    if patch_file is None:
        raise ValueError(
            "ifu_class requires a patch file with target positions (patch_file=None). "
            "This should have been created automatically — check that class_patch=True "
            "and that ifu_make_central_patch() ran successfully."
        )
    assert Path(patch_file).exists(), 'No Patch file (%s) found' %(patch_file)

    ## This code can handle both fits and ASCII patch_file

    if Path(patch_file).suffix == '.fits':
        patch_table = Table.read(patch_file)

        ## replacing missing values with nan (since astropy 5.0.1 , we should manually check and handle missing values)
        for ptcl in patch_table.colnames:
            if hasattr(patch_table[ptcl], 'mask'):
                patch_table[ptcl] = patch_table[ptcl].filled(np.nan)

    else:
        patch_table = read_ascii_patchfile(patch_file)
        assert patch_table.colnames == ['id','RA_icrs','DEC_icrs','A_world','B_world','angle','flag','type','Z','ZERR','ZWARN', 'CLASS'], 'Error: inconsistent patch_file column names'
        assert patch_table[0]['type']=='C', 'type of the target in the first row of the patch_file must be C [Central target]'


    assert len(patch_table) > 0 , 'Patch table must have at least 1 row (%d rows found)' %(len(patch_table))

    aps_ifu_patch_status.widen_class_column(patch_table)

    ## Loop over all targets in the patch_table (including mask targets, if any)

    withdrawn = []          # star masks of detections that are not clearly stars
    scans = {}              # chi2 against redshift of the parts of an object
    # a second pass only when the field rule's whole-field redshift cannot be used
    while True:
        for trgs in patch_table:
            if str(trgs['type']).strip() == 'M' and float(trgs['flag']) == aps_ifu_gaia.MASK_FLAG:
                continue
        #     if trgs['type']=='C':
        #         continue



            ## We ignore those trgs that already have redshift
            if not np.all(np.isnan(trgs['Z'])):
                continue
            collapse_fname = headname+"_"+ ('P%04d' %(trgs['id']))

            ## Here we use the minimum of A, B (both in deg, converted to arcsec) and z_rad (in arcsec) to make the Z_diam (collapse and search diametre)
            Z_diam=np.min([trgs['A_world']*3600.0, trgs['B_world']*3600.0, z_rad *2.0 ])

            area = [trgs['RA_icrs'],trgs['DEC_icrs'],Z_diam,Z_diam,0]
            if field_rules is not None:
                area[0], area[1] = field_rules.class_area(trgs)
            for aperture, ra, dec in class_at:
                if str(trgs['type']).strip() == 'T' and aps_ifu_patchmap.same(aperture, aps_ifu_patchmap.aperture_of(trgs)):
                    area[0], area[1] = ra, dec
                    print('The spectrum is taken at the light of the patch: RA = %f DEC = %f' % (ra, dec))
                    break

            print('**************************************************************')
            print('Adding class and redshift info to the patch %d' %(trgs['id']))
            print('RA = %f DEC = %f A= %f (arcsec.) B= %f (arcsec.) theta = %f (deg.) collapse_diam = %d (arcsec) type = %s'\
             %(trgs['RA_icrs'],trgs['DEC_icrs'], trgs['A_world']*3600.0, trgs['B_world']*3600.0,trgs['angle'] , Z_diam, trgs['type'] ))


            (scandata, zbest, zspec, zfitall), status, error = _patch_redshift(infiles, class_templates, aps_ids=aps_ids, mask_aps_ids=mask_aps_ids, ntop=class_ntop,
                area=area, mask_areas=excluded_star_areas(field_rules, trgs, patch_table), wlranges=wlranges, sens_corr=True, mask_gaps=True, safe_mask_gaps=True , vacuum=True, tellurics=False, fill_gap=False,
                arms_ratio=arms_ratio, join_arms=join_arms, figdir=figdir, return_outputs=True, collapse=True, collapse_fname = collapse_fname, ncpus=ncpus ,nminima=3,
                gpu=False, max_gpuprocs = None, catdir=catdir, caldir=caldir, configdir=IFU_config_dir, archetypes=class_templates_ARC,targclass=targclass,targsrvy=targsrvy,
                spaxel_weighted_lsf=spaxel_weighted_lsf, rr_profile=rr_profile)

            if status is not None:
                aps_ifu_patch_status.mark_failed(trgs, status, error, patch_errors)
                continue

            trgs['Z'] = np.array([[targz_i] for targz_i in zbest['Z']]) if zbest['Z'].ndim > 1 else np.array(zbest['Z'])
            trgs['ZERR'] = np.array([[targz_i] for targz_i in zbest['ZERR']]) if zbest['ZERR'].ndim > 1 else np.array(zbest['ZERR'])
            trgs['ZWARN'] = np.array([[targz_i] for targz_i in zbest['ZWARN']]) if zbest['ZWARN'].ndim > 1 else np.array(zbest['ZWARN'])
            # for CLASS we do extra check to make sure it is not bytes type
            trgs_class_list_dummy = np.array([[targz_i] for targz_i in zbest['CLASS']]) if zbest['CLASS'].ndim > 1 else np.array(zbest['CLASS'])
            trgs_class_list = [clslist_i.decode() if isinstance(clslist_i, bytes) else clslist_i for clslist_i in trgs_class_list_dummy]
            trgs['CLASS'] = np.array(trgs_class_list)
            if parents and scandata:
                scans[trgs.index] = (next(iter(scandata.values())), int(np.ravel(zfitall['NPIXELS'])[0]))

            if field_rules is not None and field_rules.is_star(trgs):
                chi2 = zbest['CHI2'] if 'CHI2' in zbest.colnames else None
                keep = field_rules.keep_classes(trgs, zbest['CLASS'], chi2)
                best = aps_ifu_gaia.class_names(zbest['CLASS'])[0]
                if keep.all() and best not in aps_ifu_gaia.STAR_CLASSES:
                    withdrawn.append((float(trgs['RA_icrs']), float(trgs['DEC_icrs'])))
                    print('NOTE: patch %d is on a Gaia star but its best class is %s: all classes kept' % (trgs['id'], best))
                for k in np.flatnonzero(~keep):
                    trgs['CLASS'][k] = ''
                    trgs['Z'][k] = trgs['ZERR'][k] = trgs['ZWARN'][k] = np.nan

            print('Patch info updated')

        if field_rules is None or not field_rules.keep_field \
                or field_rules.field_usable(patch_table[patch_table['type'] == 'C'][0]):
            break
        patch_table = field_rules.fall_back(patch_table)

    if parents:
        try:
            found = aps_ifu_parentz.check(patch_table, parents, scans)
            if parent_check is not None:
                parent_check += found
        except Exception as err:        # a comparison: every patch has its own redshift without it
            print("WARNING: redshifts of parts not held against their parents: %s: %s" % (type(err).__name__, err))
            traceback.print_exc()

    for ra, dec in withdrawn:
        own = [i for i, r in enumerate(patch_table) if str(r['type']).strip() == 'M'
               and float(r['flag']) == aps_ifu_gaia.MASK_FLAG
               and abs(float(r['RA_icrs']) - ra) * np.cos(np.radians(dec)) * 3600 <= 1.5
               and abs(float(r['DEC_icrs']) - dec) * 3600 <= 1.5]
        patch_table.remove_rows(own)

    ## if the input patch_file is fits or ASCII, we update that as well (now with the updated class params).
    if Path(patch_file).suffix == '.fits':
        ## Update Patch file (fits format)
        patch_table_hdu = fits.table_to_hdu(patch_table)
        patch_table_hdu.writeto(patch_file, overwrite=True, checksum=True)
    else:
        # write the updated table in a format similar to the input one
        write_ascii_patchfile(patch_table, Path(patch_file))
    return patch_table



##################################################################################################################################################
def patch_table_needs_modification(patch_table):
    """
    Check if a patch table needs modification by looking for rows with multiple classes or Z values.

    The update_patch_table function splits rows that have multiple classes/redshifts into
    separate rows, each with a single class and corresponding Z value.

    Parameters:
    -----------
    patch_table : astropy.table.Table
        The patch table to check

    Returns:
    --------
    needs_modification : bool
        True if the table has rows that need to be split, False otherwise
    reason : str
        Description of why modification is needed (or not needed)
    """

    if patch_table is None or len(patch_table) == 0:
        return False, "Empty or None patch table"

    from PyAPS.aps_ifu_utils import decode_class     # aps_ifu_utils imports this module

    # Check each row for multiple classes or Z values
    for row in patch_table:
        # Skip mask entries as they don't get modified
        if row['type'] == 'M':
            continue

        # Check CLASS column
        row_classes = row['CLASS']
        if isinstance(row_classes, (list, np.ndarray)):
            # Count valid (non-empty, non-nan) classes
            valid_classes = []
            for c in row_classes:
                if decode_class(c):          # empty strings come back from FITS as b'nan'
                    valid_classes.append(c)

            if len(valid_classes) > 1:
                return True, f"Row ID={row['id']} has multiple valid classes: {valid_classes}"

        # Check Z column (redshift values)
        row_z = row['Z']
        if isinstance(row_z, (list, np.ndarray)):
            # Count valid (non-NaN) Z values
            valid_z = [z for z in row_z if not np.isnan(float(z))]

            if len(valid_z) > 1:
                return True, f"Row ID={row['id']} has multiple valid Z values: {valid_z}"

    return False, "All rows have single class and Z values - no modification needed"


# =========================================================================== #
#  STAGE 1 — preparation                                                      #
# =========================================================================== #

def ifu_worker_prepare(
    infiles,
    headname,
    outpath,
    # --- patch / seg2d / classification ---
    patch_file=None,
    user_patch=False,
    seg2d=False,
    seg2d_white_images=None,
    seg2d_white_src="weave",
    seg2d_aps_thresh=2.5,
    seg2d_mode="sep",
    seg2d_false_rate=0.5,
    seg2d_search_gaia=True,
    seg2d_extract=True,
    seg2d_exclude_ctarg=True,
    seg2d_mask_stars=True,
    seg2d_gaia_mode="off",
    seg2d_star_mask="auto",
    seg2d_exposure_scale=False,
    seg2d_keep_star_pixels=False,
    seg2d_whole_field=False,
    seg2d_whole_field_share=0.5,
    seg2d_whole_field_sources=True,
    seg2d_touching="off",
    seg2d_star_radius="auto",
    seg2d_lines=False,
    seg2d_line_children=True,
    seg2d_single_line_patches=False,
    seg2d_own_line_knots=True,
    seg2d_field_target="current",
    seg2d_galaxy_table=None,
    seg2d_star_chi2_margin=9.0,
    seg2d_ext_thresh=2.5,
    seg2d_minarea=400,
    seg2d_deblend_nthresh=4,
    seg2d_radii_factor=8.0,
    seg2d_max_targets=150,
    seg2d_deblend_mode="auto",
    seg2d_deblend_params=None,
    # --- seg3d: optional 3D matched-filter emission-line detection ---
    # (see aps_ifu_seg3d.py module docstring). Opt-in, additive: never
    # touches patch_file/patch_table/classification. Runs independently of
    # seg2d (default seg2d output is unchanged either way); when both run
    # in the same call, the diagnostic figure compares them.
    #
    # sens_corr/mask_gaps/safe_mask_gaps/tellurics/vacuum: these are the
    # SAME --sens_corr/--mask_gaps/--safe_mask_gaps/--tellurics/--vacuum
    # flags aps_ifu_prepare.py's CLI already accepts (shared l1_processing
    # arg group) -- previously parsed but never actually consumed by this
    # function. seg3d's cube loading (aps_ifu_seg3d.load_wavelength_range,
    # built on aps_utils.APSOB) is the first consumer; wired here as
    # regular parameters rather than seg3d_-prefixed duplicates, so a
    # single existing flag controls L1 processing consistently for
    # whichever stage ends up using it.
    sens_corr=True,
    mask_gaps=True,
    safe_mask_gaps=True,
    tellurics=False,
    vacuum=False,
    seg3d=False,
    # seg3d_lmin/lmax: clip of the searched range; None = the whole range of every arm, each on its own grid
    seg3d_lmin=None,
    seg3d_lmax=None,
    seg3d_threshold=6.0,
    seg3d_spatial_bin=4,
    seg3d_min_npix=3,
    seg3d_sky_mask_min_A=None,
    seg3d_continuum_method="median",
    seg3d_ivar_calibration="per-wave",
    seg3d_fig=True,
    # seg3d_merge: auto-merge 'obvious' (SNR >= seg3d_merge_min_snr) 3D-only
    # candidates into the real patch table as auxiliary targets. Requires
    # seg2d=True (there must be a patch table to merge into) -- a no-op
    # with a warning otherwise. Default False: 2D SExtractor alone remains
    # the pipeline default; seg3d and seg3d_merge are both opt-in.
    seg3d_merge=False,
    seg3d_merge_min_snr=10.0,
    seg3d_merge_min_purity=0.9,
    seg3d_merge_aperture_arcsec=2.0,
    # seg3d_merge_group_*: an ADDITIONAL, independent path into seg3d_merge
    # alongside the SNR/purity path above -- a candidate with >=
    # seg3d_merge_group_min_lines OTHER no_continuum_counterpart candidates
    # at the exact same detection-grid pixel (different wavelengths, i.e.
    # plausibly several lines of the same source) is merged if the group's
    # COMBINED significance (quadrature sum over ALL its members' S/N, see
    # aps_ifu_seg3d.combined_group_snr -- not just its strongest member) is
    # >= the effective group threshold. That threshold is field-calibrated
    # from the group-level sign-flip purity self-check (aps_ifu_seg3d.
    # post_veto_group_purity_scan / resolve_group_min_snr, run_seg3d's
    # returned group_purity_scan), the same self-calibration relationship
    # the single-line path above already has with seg3d_merge_min_snr/
    # seg3d_merge_min_purity -- seg3d_merge_group_min_snr is only the floor
    # that calibration cannot go below, and seg3d_merge_group_min_n_trust
    # is deliberately much lower than the single-line path's implicit
    # min_n_trust=15 (multi-line groups are intrinsically rarer). Does NOT
    # verify the lines are at a physically consistent redshift -- that is
    # left to the Redrock classification pass every merged target (single-
    # or multi-line) already goes through right after this step. The
    # exact-pixel grouping default was validated against the sign-flipped
    # (noise) cube before being set -- see aps_ifu_seg3d.merge_into_
    # patch_table's docstring and doc/aps_ifu_prepare.md before loosening
    # it. Set seg3d_merge_group_min_lines=None to disable this path.
    seg3d_merge_group_min_lines=2,
    seg3d_merge_group_min_snr=10.0,
    seg3d_merge_group_min_n_trust=3,
    seg3d_group_radius_px=0.0,
    # seg3d_merge_extreme_*: a THIRD, independent path into seg3d_merge for
    # a candidate that clears neither path above -- typically a genuinely
    # extreme-S/N SINGLETON (no corroborating line, so the group path can't
    # help) whose S/N is so high that the single-line purity self-check
    # never gets measured with enough samples that far out to certify it
    # either. Compares the candidate's S/N directly against the single
    # loudest fluctuation the FULL sign-flipped search ever produced
    # (aps_ifu_seg3d.loudest_event_snr / run_seg3d's returned
    # loudest_neg_event -- every voxel, no veto applied), requiring it to
    # clear that loudest event by seg3d_merge_extreme_safety_margin (10%
    # margin by default) -- see aps_ifu_seg3d.resolve_extreme_snr_min /
    # merge_into_patch_table's docstring path (c). Opt-in and independent
    # of the other two paths in both directions. Set
    # seg3d_merge_extreme_safety_margin=None to disable this path.
    seg3d_merge_extreme_safety_margin=1.1,
    # off: every seg3d patch is the circle of seg3d_merge_aperture_arcsec; on: its outline is measured on the
    # candidate's own narrow-band image (aps_ifu_seg3d.add_outlines)
    seg3d_merge_outline=False,
    # sources with two or more emission lines on the sky that no seg2d patch covers (aps_ifu_seg3d_residual)
    seg3d_residual=False,
    # off: the ExGal and Gal stages take the ellipses of the patch table; on: the spaxels of every patch are also
    # written to <headname>_patchmap.fits, which those stages read (aps_ifu_patchmap)
    patch_map=False,
    # 'ellipse' (today): a patch is an ellipse seg2d_radii_factor x the detection, enlarged again by ExGal for single
    # targets; 'segment': detection and areas of aps_ifu_segment, carried by the patch map
    seg2d_region='ellipse',
    seg2d_margin=False,
    seg2d_children=False,
    seg2d_star_patches=False,
    seg2d_fibre_noise=False,
    seg2d_beam=False,
    class_patch=False,
    class_templates=None,
    class_templates_ARC=None,
    class_ntop=3,
    class_z_rad=1.5,
    rr_profile=None,
    # --- spectral flags (needed for classification) ---
    wlranges=None,
    aps_ids=None,
    mask_aps_ids=None,
    arms_ratio=None,
    join_arms=False,
    IFU_config_dir=None,
    # --- multiprocessing ---
    mp_prep=1,
    # --- calibration dirs ---
    catdir=None,
    caldir=None,
    IFU_params=None,
    UAPSID=None,
    targclass=None,
    targsrvy=None,
) -> dict:
    """
    Preparation stage for the IFU worker pipeline.

    Handles:
      - Optional 2D segmentation (``seg2d=True``)
      - Optional classification / redshift determination (``class_patch=True``)
      - Loading an existing patch file (when ``patch_file`` is provided)
      - Central-target exclusion
      - Multi-class splitting (in-memory when in analysis mode,
        written to disk when in preparation mode)

    Parameters
    ----------
    infiles : list of str
        Input L1 FITS files.
    headname : str
        Output file prefix.
    outpath : str
        Output directory.
    patch_file : str or None
        Path to an existing patch file.  When ``None`` the function runs in
        *preparation mode* (seg2d + classification) and writes output files.
        When provided it runs in *analysis mode* and does **not** write to
        disk.
    user_patch : bool
        Not yet implemented — reserved for future use.
    seg2d : bool
        Run 2D source extraction.
    seg2d_white_images : list of str or None
        Pre-computed white-light images to use instead of downloading PS1.
    seg2d_white_src : str
        Source for white-light image (``'weave'``, ``'PS1'``, etc.).
    seg2d_search_gaia : bool
        Query Gaia for stellar sources to mask.
    seg2d_extract : bool
        Run source extractor.  If ``False`` only the central target is kept.
    seg2d_exclude_ctarg : bool
        Exclude the central (whole-field) target when at least one
        extracted source is available.
    seg2d_mask_stars : bool
        Add Gaia stars as mask entries in the patch table.
    seg2d_ext_thresh : float
        Source-extraction detection threshold (sigma).
    seg2d_minarea : float
        Minimum source area in pixels.
    seg2d_deblend_nthresh : float
        Deblending threshold for source extraction.
    seg2d_deblend_mode : str
        ``fixed`` = sep.extract with seg2d_deblend_nthresh only (the behaviour before 2026-11-13);
        ``auto`` (default) = the same, then blends of point sources are split in a crowded field and nothing
        else changes (see aps_ifu_deblend.py, doc/aps_ifu_seg2d_robust.md section 7).
    seg2d_radii_factor : float
        Ellipse radii scale factor (~3 sigma = 7).
    seg2d_fibre_noise : bool
        Record gains, bad fibres and fibre noise of the single exposures in the seg2d summary (aps_ifu_beam).
    seg2d_beam : bool
        Also write ``<headname>_beam_sources.fits``, point sources fitted over a local plane; the patch table
        is not changed.
    class_patch : bool
        Run the Redrock classifier to assign redshifts and classes.
    class_templates : str or None
        Directory containing Redrock PCA templates.
    class_templates_ARC : str or None
        Directory containing Redrock archetype templates.
    class_ntop : int
        Number of classification guesses to store per target.
    class_z_rad : float
        Aperture radius in arcsec for collapsing spectra before classification.
    wlranges : list of [float, float] or None
        Per-arm wavelength ranges (forwarded to the classifier).
    aps_ids : list of int or None
        APS IDs to include.
    mask_aps_ids : list of int or None
        APS IDs to exclude.
    arms_ratio : list of float or None
        Per-arm flux scale factors.
    join_arms : bool
        Whether to join arms before classification.
    IFU_config_dir : str or None
        Directory containing APSExGal configuration files.
    mp_prep : int
        Number of threads for the classification step.
    catdir, caldir : str or None
        Catalogue / calibration directories.

    Returns
    -------
    dict with keys:

    ``wp_table``
        Final processed patch table (Astropy Table, in memory).
    ``patch_file``
        Path to the base patch file on disk (str).
    ``ctarg_excluded``
        Whether the central target was removed (bool).

    Returns ``None`` on fatal errors (missing patch table, etc.).
    """

    # ------------------------------------------------------------------
    # 0. Basic guards
    # ------------------------------------------------------------------
    # First of all: whatever happens below, ExGal and Gal must not find the patch files of an earlier run.
    if patch_file is None:
        aps_ifu_patch_status.remove_old_patch_files(outpath, headname)
    patch_errors = []

    figdir = Path(outpath) / "figs"
    if not figdir.exists():
        figdir.mkdir(parents=True, exist_ok=True)
        print("FIGDIR: %s Created!" % figdir)

    if user_patch:
        sys.exit("The user_patch module has not been implemented yet")


    if IFU_params is not None and Path(str(IFU_params)).exists():
        configs = json.load(open(IFU_params))
        configs["CONFIG_FILE"] = os.path.basename(IFU_params)
    else:
        IFU_params = gen_parms(infiles, IFU_config_dir, wlranges)
        if IFU_params is None or not Path(str(IFU_params)).exists():
            sys.exit(f"ERROR: No IFU_params provided and auto-derivation from "
                    f"IFU_config_dir={IFU_config_dir} failed.")
        print(f"WARNING: IFU_params not found — auto-derived: {IFU_params}")
        configs = json.load(open(IFU_params))
        configs["CONFIG_FILE"] = os.path.basename(IFU_params)

    # ------------------------------------------------------------------
    # 1. Determine operational mode
    # ------------------------------------------------------------------
    preparation_mode = (patch_file is None)

    # Quality flag of the sky subtraction, from the sky fibres of the single exposures (a flag only).
    try:
        aps_ifu_skyqc.report(infiles, outpath, headname)
    except Exception as err:
        print("WARNING: sky quality check not run: %s: %s" % (type(err).__name__, err))
    # An observation whose two pairs of fibre position columns differ is reported (header cards, as the flag above).
    try:
        if aps_ifu_positions.follows_cube() or seg2d_region not in ("ellipse", None):   # else the products are as before
            aps_ifu_positions.report(infiles, outpath, headname)
    except Exception as err:
        print("WARNING: fibre position columns not compared: %s: %s" % (type(err).__name__, err))

    if preparation_mode:
        print("INFO: PREPARATION MODE — generating patch files")
    else:
        print("INFO: ANALYSIS MODE — using existing patch file")
        assert Path(patch_file).exists(), f"Patch file not found: {patch_file}"

    # Holes (missing dither steps): seg3d needs observed data, and interpolated data cannot support a split.
    holes = aps_ifu_collapse.hole_fraction(infiles) if (seg2d or seg3d) else 0.0
    holey = holes > aps_ifu_collapse.MAX_HOLE_FRACTION
    if holey:
        print(f"WARNING: {100 * holes:.0f}% of the field was not observed: seg2d on the interpolated white image, "
              "nothing split, no seg3d")
        seg3d = False
        seg2d_white_src, seg2d_white_images, seg2d_mode, seg2d_deblend_mode = "APS", None, "sep", "fixed"

    # ------------------------------------------------------------------
    # 2. Load existing patch file (analysis mode)
    # ------------------------------------------------------------------
    patch_table = None

    if patch_file is not None:
        if Path(patch_file).suffix == ".fits":
            patch_table = Table.read(patch_file)
        else:
            patch_table = read_ascii_patchfile(patch_file)

        assert patch_table.colnames == [
            "id", "RA_icrs", "DEC_icrs", "A_world", "B_world",
            "angle", "flag", "type", "Z", "ZERR", "ZWARN", "CLASS",
        ], "Error: inconsistent patch_file column names"

        seg2d = False
        print(f"INFO: Loaded patch table with {len(patch_table)} entries")

    # ------------------------------------------------------------------
    # 3. 2D segmentation (preparation mode only)
    # ------------------------------------------------------------------
    area_regions, map_extra = [], None
    if seg2d_region != 'ellipse' and not patch_map:
        print("INFO: seg2d_region = %s needs the patch map: patch_map is switched on" % seg2d_region)
        patch_map = True
    field_rules, class_at, parents, parent_check = None, (), (), []
    if seg2d:
        print("INFO: Running 2D segmentation...")
        ifu_seg2d_out = ifu_seg2d(
            infiles, headname, outpath,
            white_images=seg2d_white_images,
            white_src=seg2d_white_src,
            aps_thresh=seg2d_aps_thresh,
            mode=seg2d_mode,
            false_rate=seg2d_false_rate,
            white_flags=dict(sens_corr=sens_corr, mask_gaps=mask_gaps, safe_mask_gaps=safe_mask_gaps,
                             tellurics=tellurics, vacuum=vacuum, arms_ratio=arms_ratio),
            search_gaia=seg2d_search_gaia,
            extract=seg2d_extract,
            mask_stars=seg2d_mask_stars,
            ext_thresh=seg2d_ext_thresh,
            minarea=seg2d_minarea,
            deblend_nthresh=seg2d_deblend_nthresh,
            radii_factor=seg2d_radii_factor,
            class_ntop=class_ntop,
            max_targets=seg2d_max_targets,
            deblend_mode=seg2d_deblend_mode,
            deblend_params=seg2d_deblend_params,
            gaia_mode=seg2d_gaia_mode,
            star_mask=seg2d_star_mask,
            exposure_scale=seg2d_exposure_scale,
            keep_star_pixels=seg2d_keep_star_pixels,
            whole_field=seg2d_whole_field,
            whole_field_share=seg2d_whole_field_share,
            whole_field_sources=seg2d_whole_field_sources,
            touching=seg2d_touching,
            star_radius=seg2d_star_radius,
            lines=seg2d_lines,
            line_children=seg2d_line_children,
            single_line=seg2d_single_line_patches,
            own_line=seg2d_own_line_knots,
            field_target=seg2d_field_target,
            galaxy_table=seg2d_galaxy_table,
            star_chi2_margin=seg2d_star_chi2_margin,
            region=seg2d_region,
            margin=seg2d_margin,
            children=seg2d_children,
            star_patches=seg2d_star_patches,
            holes=holes,
        )
        patch_file  = ifu_seg2d_out.get_targets_fname()
        area_regions = getattr(ifu_seg2d_out, "area_regions", ())      # a stand-in object may not have it
        map_extra = getattr(ifu_seg2d_out, "map_extra", None)
        if map_extra is not None and not patch_map:
            print("INFO: the analysis areas and the pixels left out are recorded in the patch map: patch_map is "
                  "switched on")
            patch_map = True
        field_rules = getattr(ifu_seg2d_out, "field_rules", None)
        class_at = getattr(ifu_seg2d_out, "class_at", ())
        parents = getattr(ifu_seg2d_out, "parents", ())
        class_patch = True   # always classify after segmentation

        if seg2d_fibre_noise or seg2d_beam:       # beside the patch table, which it does not change
            try:
                aps_ifu_beam.run(infiles, outpath, headname, beam=seg2d_beam, sens_corr=sens_corr,
                                 mask_gaps=mask_gaps, safe_mask_gaps=safe_mask_gaps, tellurics=tellurics,
                                 vacuum=vacuum, arms_ratio=arms_ratio)
            except Exception as exc:     # a measurement beside the products: they are made without it
                print("WARNING: the fibre noise and point-source step failed: %s: %s" % (type(exc).__name__, exc))

    # ------------------------------------------------------------------
    # 3b. 3D matched-filter segmentation (optional, opt-in, additive --
    #     see aps_ifu_seg3d.py). Runs independently of seg2d and, by
    #     default, never touches patch_file/patch_table/classification --
    #     it only writes its own candidate table + (optional) comparison
    #     figure. If seg3d_merge=True as well (also opt-in, also requires
    #     seg2d=True), 'obvious' seg3d-only candidates are additionally
    #     merged into the real patch table as auxiliary targets -- see
    #     aps_ifu_seg3d.merge_into_patch_table's docstring for exactly
    #     what qualifies and how provenance is tracked.
    # ------------------------------------------------------------------
    seg3d_error = None     # a failure of seg3d fails the step, after the patch files are written
    if seg3d:
        print("INFO: Running 3D matched-filter segmentation (seg3d)...")
        try:
            star_labels = {} if field_rules is None else dict(star_field=field_rules)
            seg3d_out = aps_ifu_seg3d.run_seg3d(
                infiles, headname, outpath,
                lmin=seg3d_lmin,
                lmax=seg3d_lmax,
                sens_corr=sens_corr,
                mask_gaps=mask_gaps,
                safe_mask_gaps=safe_mask_gaps,
                tellurics=tellurics,
                vacuum=vacuum,
                catdir=catdir, caldir=caldir,
                arms_ratio=arms_ratio,
                threshold=seg3d_threshold,
                spatial_bin=seg3d_spatial_bin,
                sky_mask_min_A=seg3d_sky_mask_min_A,
                continuum_method=seg3d_continuum_method,
                ivar_calibration=seg3d_ivar_calibration,
                min_npix=seg3d_min_npix,
                group_radius_px=seg3d_group_radius_px,
                group_min_lines=seg3d_merge_group_min_lines,
                outline=seg3d_merge and seg3d_merge_outline,
                **star_labels,
            )
            if len(seg3d_out["table"]):
                drop = aps_ifu_collapse.near_hole(infiles, seg3d_out["table"]["RA_icrs"], seg3d_out["table"]["DEC_icrs"])
                if drop.any():
                    print(f"INFO: seg3d: {int(drop.sum())} candidate(s) next to a spot never observed are dropped")
                    seg3d_out["table"] = seg3d_out["table"][~drop]
            candidates_fname = Path(outpath) / f"{headname}_seg3d_candidates.fits"
            seg3d_out["table"].write(str(candidates_fname), overwrite=True)
            print(f"INFO: seg3d candidate table written to {candidates_fname} "
                  f"({len(seg3d_out['table'])} candidates)")

            # Merge runs BEFORE the figure so the figure can mark exactly
            # which candidates were actually added to the seg2d patch
            # table (merged_ids), rather than the figure guessing at a
            # duplicate of this same filtering logic.
            merged_ids = np.array([], dtype=int)
            if seg3d_merge:
                if not seg2d:
                    print("WARNING: seg3d_merge=True requires seg2d=True (need an existing "
                          "patch table to merge into) -- skipping merge.")
                else:
                    # purity_scan supplied -> the effective SNR threshold is
                    # derived from THIS field's own purity self-check
                    # (resolve_merge_min_snr), not trusted blindly at
                    # seg3d_merge_min_snr; that value is only the floor.
                    # If no threshold in the scan is both
                    # purity>=seg3d_merge_min_purity and backed by enough
                    # candidates to trust (n_pos>=15), merging is skipped
                    # for this field entirely -- by design: an empty merge
                    # is preferred over adding a candidate that isn't
                    # actually statistically distinguishable from noise.
                    merged_table, n_merged, n_rejected, merged_ids = aps_ifu_seg3d.merge_into_patch_table(
                        ifu_seg2d_out.patch_table, seg3d_out["table"],
                        min_snr=seg3d_merge_min_snr, purity_scan=seg3d_out["purity_scan"],
                        purity_target=seg3d_merge_min_purity,
                        aperture_radius_arcsec=seg3d_merge_aperture_arcsec, class_ntop=class_ntop,
                        group_min_lines=seg3d_merge_group_min_lines,
                        group_min_snr=seg3d_merge_group_min_snr,
                        group_purity_scan=seg3d_out.get("group_purity_scan"),
                        group_min_n_trust=seg3d_merge_group_min_n_trust,
                        extreme_snr_loudest_event=(
                            seg3d_out.get("loudest_neg_event")
                            if seg3d_merge_extreme_safety_margin is not None else None),
                        extreme_snr_safety_margin=(seg3d_merge_extreme_safety_margin or 1.1),
                        outline=seg3d_merge_outline,
                    )
                    if n_merged > 0:
                        fits.table_to_hdu(merged_table).writeto(str(patch_file), overwrite=True,
                                                                 checksum=True)
                        ifu_seg2d_out.patch_table = merged_table
                        print(f"INFO: seg3d_merge added {n_merged} auxiliary target(s) to "
                              f"{patch_file} ({n_rejected} candidate(s) rejected as duplicates "
                              f"of existing targets); marked with "
                              f"flag={aps_ifu_seg3d.SEG3D_PROVENANCE_FLAG} for later identification")
                    else:
                        print(f"INFO: seg3d_merge added 0 targets ({n_rejected} rejected as "
                              f"duplicates) -- either no candidate cleared the reliability bar, "
                              f"or none had no continuum counterpart")

            if seg3d_fig:
                fig3d = _build_source_detection_3d_figure(
                    seg3d_out["wcs"], seg3d_out["collapse"], seg3d_out["objects"],
                    seg3d_out["candidates"], seg3d_out["purity_scan"],
                    radii_factor=seg2d_radii_factor, headname=headname,
                    merged_ids=merged_ids, aperture_arcsec=seg3d_merge_aperture_arcsec,
                    pixscale_arcsec=seg3d_out["pixscale_arcsec"],
                    group_purity_scan=seg3d_out.get("group_purity_scan"),
                )
                fig3d_fname = figdir / f"{headname}_seg3d_compare.pdf"
                write_image(fig3d, str(fig3d_fname))
                print(f"INFO: seg3d comparison figure written to {fig3d_fname}")
        except Exception as exc:
            seg3d_error = f"{type(exc).__name__}: {exc}"
            print(f"ERROR: seg3d failed: {seg3d_error}")
            traceback.print_exc()
            _record_seg3d_failure(Path(outpath) / f"{headname}_seg3d_candidates.fits", seg3d_error)

    if seg3d_residual and seg2d:            # beside the patch table, which it does not change
        try:
            aps_ifu_seg3d_residual.run(
                infiles, headname, outpath, [a["region"] for a in area_regions if a.get("region") is not None],
                getattr(ifu_seg2d_out, "star_discs", ()), holes, sens_corr=sens_corr, mask_gaps=mask_gaps,
                safe_mask_gaps=safe_mask_gaps, tellurics=tellurics, vacuum=vacuum, arms_ratio=arms_ratio)
        except Exception as exc:
            print("WARNING: seg3d_residual failed: %s: %s" % (type(exc).__name__, exc))
            traceback.print_exc()
    elif seg3d_residual:
        print("WARNING: seg3d_residual needs seg2d in the same run: not searched")

    # ------------------------------------------------------------------
    # 4. Classification (preparation mode only)
    # ------------------------------------------------------------------
    if class_patch:
        print("INFO: Running classification and redshift determination...")
        assert class_templates is not None, \
            "class_templates directory is required for classification"
        assert Path(class_templates).is_dir(), \
            "class_templates directory not found: %s" % class_templates

        if patch_file is None:
            print(
                "INFO: seg2d=False and no patch_file provided — "
                "creating a single central-field patch automatically."
            )
            if seg2d_exclude_ctarg:
                print(
                    "WARNING: seg2d_exclude_ctarg=True is ignored when seg2d=False; "
                    "the central target is the only target and will be kept."
                )
            patch_file = ifu_make_central_patch(
                infiles, headname, outpath, class_ntop=class_ntop
            )

        patch_table = ifu_class(
            infiles, headname, patch_file, class_templates,
            class_templates_ARC=class_templates_ARC,
            aps_ids=aps_ids, mask_aps_ids=mask_aps_ids,
            z_rad=class_z_rad, wlranges=wlranges,
            figdir=str(figdir), ncpus=mp_prep,
            arms_ratio=arms_ratio, class_ntop=class_ntop,join_arms=False,
            catdir=catdir, caldir=caldir,
            IFU_config_dir=IFU_config_dir,targclass=targclass,targsrvy=targsrvy,
            patch_errors=patch_errors,
            field_rules=field_rules, class_at=class_at, rr_profile=rr_profile, parents=parents, parent_check=parent_check
        )

    # ------------------------------------------------------------------
    # 5. Verify we have a patch table
    # ------------------------------------------------------------------
    assert patch_table is not None, (
        "No patch table available. "
        "Provide patch_file, or set seg2d=True / class_patch=True."
    )
    assert (patch_table["type"]).dtype in ["U1", "S1"], \
        "TYPE column format must be S1"

    # ------------------------------------------------------------------
    # 6. Central target exclusion
    # ------------------------------------------------------------------
    ctarg_excluded = False

    if seg2d_exclude_ctarg and field_rules is not None and field_rules.keep_field:
        print("DEBUG: keeping the central target: the field is filled (%s rule)" % field_rules.rule)
        wp_table = deepcopy(patch_table)
    elif seg2d_exclude_ctarg:
        if aps_ifu_patch_status.count_usable(patch_table, types=("T",)) > 0:
            print(
                "DEBUG: seg2d_exclude_ctarg=True — removing central target "
                "(other targets available)"
            )
            wp_table       = patch_table[patch_table["type"] != "C"]
            ctarg_excluded = True
        else:
            print(
                "DEBUG: seg2d_exclude_ctarg=True — keeping central target "
                "(no other target has a class and a redshift)"
            )
            wp_table = deepcopy(patch_table)
    else:
        wp_table = deepcopy(patch_table)
        print("DEBUG: seg2d_exclude_ctarg=False — central target remains")

    # ------------------------------------------------------------------
    # 7. Multi-class splitting and disk writes
    # ------------------------------------------------------------------
    needs_mod, reason = patch_table_needs_modification(wp_table)
    print(f"DEBUG: Modification check: {reason}")

    if preparation_mode:
        # Write base patch table to disk
        if Path(patch_file).suffix in [".fit", ".fits"]:
            fits.table_to_hdu(wp_table).writeto(
                str(patch_file), overwrite=True, checksum=True
            )
        else:
            write_ascii_patchfile(wp_table, Path(patch_file))
        print(f"DEBUG: Base patch table saved: {patch_file}")

        if needs_mod:
            print("DEBUG: Splitting multi-class entries...")
            print(f"DEBUG: Original length: {len(wp_table)}")

            wp_table = update_patch_table(
                wp_table,
                class_lists=[["GALAXY", "QSO"], ["STAR", "WD"]],
                debug=False,
                ctarg_excluded=ctarg_excluded,
                resort=True,
            )
        else:
            print("DEBUG: No multi-class splitting needed")

        # Always written: ExGal and Gal read this file, and its absence means the preparation failed.
        mod_patch_file = Path(patch_file).with_name(
            Path(patch_file).stem + "_mod" + Path(patch_file).suffix
        )
        if mod_patch_file.suffix in [".fit", ".fits"]:
            fits.table_to_hdu(wp_table).writeto(
                str(mod_patch_file), overwrite=True, checksum=True
            )
        else:
            write_ascii_patchfile(wp_table, mod_patch_file)

        print(f"DEBUG: Modified patch table saved: {mod_patch_file}")
        print(f"DEBUG: Modified length: {len(wp_table)}")

        print("INFO: PREPARATION MODE complete — patch files written to disk")

    else:
        # Analysis mode: split in memory only, never write
        if needs_mod:
            print(f"DEBUG: Applying multi-class split in memory only: {reason}")
            wp_table = update_patch_table(
                wp_table,
                class_lists=[["GALAXY", "QSO"], ["STAR", "WD"]],
                debug=False,
                ctarg_excluded=ctarg_excluded,
                resort=True,
            )
            print(f"DEBUG: Split table has {len(wp_table)} entries (in memory only)")

        mod_patch_file = Path(patch_file).with_name(
            Path(patch_file).stem + "_mod" + Path(patch_file).suffix
        )
        if mod_patch_file.exists():
            print(f"INFO: Found existing modified patch file: {mod_patch_file}")

    # ------------------------------------------------------------------
    # 8. Return
    # ------------------------------------------------------------------
    # the sky subtraction flag goes with the tables written above (and before a seg3d failure ends the step)
    if patch_file is not None:
        mod = Path(patch_file).with_name(Path(patch_file).stem + "_mod" + Path(patch_file).suffix)
        aps_ifu_skyqc.mark_tables(outpath, headname, [patch_file, mod,
                                                      Path(outpath) / f"{headname}_seg3d_candidates.fits"])
        aps_ifu_positions.mark_tables(outpath, headname, [patch_file, mod,
                                                          Path(outpath) / f"{headname}_seg3d_candidates.fits"])
        for aperture, found in parent_check:
            for area in area_regions:
                if aps_ifu_patchmap.same(area['aperture'], aperture):
                    area['parent_z'] = found
        if preparation_mode:
            _patch_map(patch_map, infiles, outpath, headname, patch_file, mod, area_regions, map_extra)

    n_usable = aps_ifu_patch_status.count_usable(wp_table)
    if patch_errors:
        aps_ifu_patch_status.write_status(outpath, headname, patch_errors, n_usable)

    if seg3d_error is not None:
        raise RuntimeError(f"seg3d failed ({seg3d_error}); the patch files are written without it")

    return {
        "wp_table":       wp_table,
        "patch_file":     str(patch_file),
        "ctarg_excluded": ctarg_excluded,
        "n_usable":       n_usable,
        "n_failed":       len(patch_errors),
    }


##################################################################################################################################################

"""
aps_ifu_prepare.py  —  WEAVE IFU pipeline: PREPARATION stage
=====================================================
Runs seg2d, classification, patch table generation.
Writes {headname}_targets.fits and {headname}_targets_mod.fits (split by class where needed).

After this script completes, run in parallel:
    aps_ExGal_worker.py  --patch_file {headname}_targets_mod.fits ...
    aps_Gal_worker.py    --patch_file {headname}_targets_mod.fits ...
"""

import argparse


def _false_rate_arg(value):
    """argparse type of --seg2d_false_rate: a positive number, or 'off' (returned as None)."""
    if str(value).strip().lower() in ('off', 'none'):
        return None
    number = float(value)
    if not number > 0:
        raise ValueError("--seg2d_false_rate must be positive or 'off'")
    return number


def _aps_thresh_arg(value):
    """argparse type of --seg2d_aps_thresh: a positive number, or 'calibrate' (returned as None)."""
    text = str(value).strip().lower()
    if text == 'calibrate':
        return None
    number = float(text)
    if not number > 0:
        raise ValueError("--seg2d_aps_thresh must be positive or 'calibrate'")
    return number


def _auto_or_bool(value):
    """argparse type: 'auto', or a bool as str2bool reads it"""
    return "auto" if str(value).strip().lower() == "auto" else str2bool(value)


def _deblend_mode_arg(value):
    """argparse type of --seg2d_deblend_mode: 'fixed' or 'auto' (anything else is an error, not a silent default)"""
    try:
        return aps_ifu_deblend.parse_mode(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def ifu_runner(options=None):

    parser = build_common_parser(
        description="aps_ifu_prepare — IFU Preparation stage",
        groups=["target_selection", "wavelength", "l1_processing",
                "caldirs", "output"],
        overrides={
            "vacuum": {"default": False},
            "join_arms": {"default": True},
            "targsrvy": {"help": "Comma-separated survey filter passed to the classifier"},
            "targclass": {"help": "Comma-separated class filter passed to the classifier"},
        },
        # this script has no --configdir and no --overwrite flag at all
        exclude=["configdir", "overwrite"],
        extra_args=[
            (("--patch_file",), dict(type=none_or_str, default=None)),
            (("--seg2d",), dict(type=str2bool, default=False)),
            (("--seg2d_white_images",), dict(type=none_or_str, default=None)),
            (("--seg2d_white_src",), dict(type=none_or_str, default="weave")),
            (("--seg2d_aps_thresh",), dict(type=_aps_thresh_arg, default=2.5,
                help="threshold on the APS white image of a full-coverage cube when --seg2d_ext_thresh is "
                     "None: a number (default 2.5) or 'calibrate' (per-image calibration)")),
            (("--seg2d_mode",), dict(type=str, default="sep", choices=("sep", "layered"),
                help="'sep' (default): one SEP pass; 'layered': large objects first (needs seg2d_white_src APS)")),
            (("--seg2d_false_rate",), dict(type=_false_rate_arg, default=0.5,
                help="layered mode: false detections per field that set the threshold on the field's noise images, "
                     "or 'off' for the fixed value of --seg2d_aps_thresh")),
            (("--seg2d_search_gaia",), dict(type=str2bool, default=True)),
            (("--seg2d_extract",), dict(type=str2bool, default=True)),
            (("--seg2d_exclude_ctarg",), dict(type=str2bool, default=True)),
            (("--seg2d_mask_stars",), dict(type=str2bool, default=True)),
            (("--seg2d_gaia_mode",), dict(type=str, default="off", choices=("off", "catalog"),
                help="'off' (default): the earlier Gaia options; 'catalog': saved Gaia DR3 catalogue, stars kept "
                     "as targets and cut only from other apertures (doc/aps_ifu_gaia.md)")),
            (("--seg2d_exposure_scale",), dict(type=str2bool, default=False,
                help="APS white image: where the exposures of a cube differ, detect on an image with them brought "
                     "to one level and smoothed (aps_ifu_expscale); spectra and fluxes are not changed")),
            (("--seg2d_star_mask",), dict(type=_auto_or_bool, default="auto",
                help="auto: on with seg2d_region = contrast, else off. LIFU: mask moving Gaia stars before the detection and the sizes; a star that overlaps an "
                     "extended source is excluded from every spectrum (doc/aps_ifu_gaia.md)")),
            (("--seg2d_touching",), dict(type=str, default="off", choices=("off", "dip"),
                help="'dip': join touching detections the light hardly dips between, and size a fainter one that "
                     "stays apart by its own light above the dip")),
            (("--seg2d_star_radius",), dict(type=str, default="auto", choices=("auto", "light", "catalog"),
                help="auto: light with seg2d_region = contrast, else catalog. 'light': mask a star only where its point-like light shows, as far as it shows")),
            (("--seg2d_lines",), dict(type=str2bool, default=False,
                help="add a patch where the emission lines show a source the white image does not")),
            (("--seg2d_line_children",), dict(type=str2bool, default=True,
                help="a line knot of a galaxy also gets its own patch row, child of that patch")),
            (("--seg2d_single_line_patches",), dict(type=str2bool, default=False,
                help="seg2d_region = contrast: a source that only one emission line shows, and the white light does "
                     "not, is a patch (True) or an entry of <head>_seg2d_candidates.fits without a patch (False)")),
            (("--seg2d_own_line_knots",), dict(type=str2bool, default=True,
                help="seg2d_region = contrast: a source of a single line inside an object that shows the same line at "
                     "three other places or more is a patch, child of that object")),
            (("--seg2d_keep_star_pixels",), dict(type=str2bool, default=False,
                help="keep the pixels of the masked stars in ExGal and Gal (never in sizing or classification)")),
            (("--seg2d_whole_field",), dict(type=str2bool, default=False,
                help="LIFU: ExGal and Gal take the whole field for a patch whose ellipse covers more than "
                     "--seg2d_whole_field_share of it")),
            (("--seg2d_whole_field_share",), dict(type=float, default=0.5)),
            (("--seg2d_whole_field_sources",), dict(type=str2bool, default=True,
                help="whether the pixels of other sources outside that ellipse are part of the whole-field analysis")),
            (("--seg2d_field_target",), dict(type=str, default="current", choices=("current", "galaxy"),
                help="'galaxy': keep the whole-field target when a galaxy fills the field")),
            (("--seg2d_galaxy_table",), dict(type=none_or_str, default=None,
                help="table of galaxies (ra, dec, d26 in arcmin, ba, pa) for the galaxy rule")),
            (("--seg2d_star_chi2_margin",), dict(type=float, default=9.0,
                help="a star beats a galaxy class also when its chi2 is within this of the best (default 9; 0: only when best)")),
            (("--seg2d_ext_thresh",), dict(type=none_or_str, default=2.5)),
            (("--seg2d_minarea",), dict(type=none_or_str, default=400.0)),
            (("--seg2d_deblend_nthresh",), dict(type=none_or_str, default=4)),
            (("--seg2d_deblend_mode",), dict(type=_deblend_mode_arg, default="auto",
                help="fixed = sep deblending with --seg2d_deblend_nthresh only; auto = also split blends of "
                     "point sources in a crowded field (default)")),
            (("--seg2d_deblend_params",), dict(type=str, default="none",
                help="thresholds of the auto mode that differ from the defaults, name=value,name=value without "
                     "spaces (names: aps_ifu_deblend.AUTO_PARAMS, e.g. gate_min_compact=8,min_separation=1.2)")),
            (("--seg2d_radii_factor",), dict(type=float, default=7.0)),
            (("--seg2d_max_targets",), dict(type=int, default=150)),
            (("--seg3d",), dict(type=str2bool, default=False)),
            (("--seg3d_lmin",), dict(type=_float_or_none, default=None)),
            (("--seg3d_lmax",), dict(type=_float_or_none, default=None)),
            (("--seg3d_threshold",), dict(type=float, default=6.0)),
            (("--seg3d_spatial_bin",), dict(type=int, default=4)),
            (("--seg3d_min_npix",), dict(type=int, default=3)),
            (("--seg3d_sky_mask_min_A",), dict(type=none_or_str, default=None)),
            (("--seg3d_continuum_method",), dict(type=none_or_str, default="median")),
            (("--seg3d_ivar_calibration",), dict(type=none_or_str, default="per-wave")),
            (("--seg3d_fig",), dict(type=str2bool, default=True)),
            (("--seg3d_merge",), dict(type=str2bool, default=False)),
            (("--seg3d_merge_min_snr",), dict(type=float, default=10.0)),
            (("--seg3d_merge_min_purity",), dict(type=float, default=0.9)),
            (("--seg3d_merge_aperture_arcsec",), dict(type=float, default=2.0)),
            (("--seg3d_merge_group_min_lines",), dict(type=none_or_str, default=2)),
            (("--seg3d_merge_group_min_snr",), dict(type=float, default=10.0)),
            (("--seg3d_merge_group_min_n_trust",), dict(type=int, default=3)),
            (("--seg3d_group_radius_px",), dict(type=float, default=0.0)),
            (("--seg3d_merge_extreme_safety_margin",), dict(type=none_or_str, default=1.1)),
            (("--seg3d_merge_outline",), dict(type=str2bool, default=False)),
            (("--seg3d_residual",), dict(
                type=str2bool, default=False,
                help="search the sky that no seg2d patch covers for sources with two or more emission lines "
                     "(needs seg2d_region = contrast; writes a list of its own, changes no patch)")),
            (("--patch_map",), dict(type=str2bool, default=False)),
            (("--seg2d_region",), dict(type=str, default="ellipse", choices=("ellipse", "segment", "parents", "coldhot", "contrast"))),
            (("--seg2d_margin",), dict(type=str2bool, default=False)),
            (("--seg2d_children",), dict(type=str2bool, default=False,
                help="with seg2d_region=parents: a patch for every secure source inside a parent whose light is in "
                     "small sources or that is a star crowd; galaxies are not split")),
            (("--seg2d_star_patches",), dict(type=str2bool, default=False,
                help="with seg2d_gaia_mode=catalog: cut a point-like star only from an extended patch that holds it, "
                     "and give every star that is cut a patch of its own")),
            (("--seg2d_fibre_noise",), dict(type=str2bool, default=False,
                help="record the fibre noise, gains and bad fibres of the single exposures in the seg2d summary")),
            (("--seg2d_beam",), dict(type=str2bool, default=False,
                help="also write <head>_beam_sources.fits: point sources fitted over a local plane, with the noise "
                     "of seg2d_fibre_noise; the patch table is not changed")),
            (("--class_patch",), dict(type=str2bool, default=False)),
            (("--class_templates",), dict(type=none_or_str, default=None)),
            (("--class_templates_ARC",), dict(type=none_or_str, default=None)),
            (("--class_ntop",), dict(type=int, default=1)),
            (("--class_z_rad",), dict(type=float, default=1.5)),
            (("--rr_profile",), dict(type=none_or_str, default=None,
                                     help="Redrock settings profile (see aps_rr --rr_profile). Default: $APS_RR_PROFILE or measured; legacy: as before.")),
            (("--IFU_config_dir",), dict(type=none_or_str, default=None)),
            (("--mp_prep",), dict(type=int, default=1)),
            (("--user_patch",), dict(type=str2bool, default=False)),
            (("--fig",), dict(type=str2bool, default=False)),
            (("--uapsid",), dict(type=none_or_str, default=None)),
            (("--IFU_params",), dict(type=none_or_str, default=None)),
        ],
    )

    # ------------------------------------------------------------------
    args = None
    if len(sys.argv) > 1:
        args = parser.parse_args()
    else:
        print("No command-line arguments — running DEMO/DEBUG mode")
        args = parser.parse_args(options)

    # ---- normalise lists ----
    # resolve_common_args now also writes the normalized wlranges/arms_ratio
    # back onto args (for print_args()'s own reporting, previously
    # absent here) and gives the arms_ratio length-mismatch assert a real
    # message (previously bare) — both disclosed, non-functional
    # improvements over the pre-migration code.
    resolved = resolve_common_args(args)
    wlranges, arms_ratio = resolved.wlranges, resolved.arms_ratio
    aps_ids, targsrvy, targclass, mask_aps_ids = (
        resolved.aps_ids, resolved.targsrvy, resolved.targclass, resolved.mask_aps_ids)

    seg2d_white_images = None
    if args.seg2d_white_images is not None:
        seg2d_white_images = [str(x) for x in args.seg2d_white_images.split(",")]

    if not os.path.exists(args.outpath):
        os.makedirs(args.outpath)
        print("OUTPATH: %s Created!" % args.outpath)
    outpath = (args.outpath + os.sep).replace(" ", "")

    print_args(args, module="aps_ifu_prepare",
               version=aps_constants.__aps_ifu_version__,
               path=outpath, headname=args.headname)

    seg3d_sky_mask_min_A = (float(args.seg3d_sky_mask_min_A)
                             if args.seg3d_sky_mask_min_A is not None else None)

    # seg2d_ext_thresh/minarea/deblend_nthresh: None -> auto-estimate (see
    # ifu_seg2d.__init__ and aps_ifu_seg3d.estimate_seg2d_params); a given
    # value arrives here as a string (none_or_str doesn't itself parse
    # numbers) and needs converting.
    def _none_or_float(x):
        return None if x is None else float(x)

    seg2d_ext_thresh_val = _none_or_float(args.seg2d_ext_thresh)
    seg2d_minarea_val = _none_or_float(args.seg2d_minarea)
    seg2d_deblend_nthresh_val = _none_or_float(args.seg2d_deblend_nthresh)
    seg3d_merge_group_min_lines_val = (None if args.seg3d_merge_group_min_lines is None
                                        else int(args.seg3d_merge_group_min_lines))
    seg3d_merge_extreme_safety_margin_val = (None if args.seg3d_merge_extreme_safety_margin is None
                                              else float(args.seg3d_merge_extreme_safety_margin))

    # ------------------------------------------------------------------
    prep = ifu_worker_prepare(
        infiles=args.infiles,
        headname=args.headname,
        outpath=outpath,
        patch_file=args.patch_file,
        user_patch=args.user_patch,
        sens_corr=args.sens_corr,
        mask_gaps=args.mask_gaps,
        safe_mask_gaps=args.safe_mask_gaps,
        tellurics=args.tellurics,
        vacuum=args.vacuum,
        seg2d=args.seg2d,
        seg2d_white_images=seg2d_white_images,
        seg2d_white_src=args.seg2d_white_src,
        seg2d_aps_thresh=args.seg2d_aps_thresh,
        seg2d_mode=args.seg2d_mode,
        seg2d_false_rate=args.seg2d_false_rate,
        seg2d_search_gaia=args.seg2d_search_gaia,
        seg2d_extract=args.seg2d_extract,
        seg2d_exclude_ctarg=args.seg2d_exclude_ctarg,
        seg2d_mask_stars=args.seg2d_mask_stars,
        seg2d_gaia_mode=args.seg2d_gaia_mode,
        seg2d_star_mask=args.seg2d_star_mask,
        seg2d_exposure_scale=args.seg2d_exposure_scale,
        seg2d_keep_star_pixels=args.seg2d_keep_star_pixels,
        seg2d_whole_field=args.seg2d_whole_field,
        seg2d_whole_field_share=args.seg2d_whole_field_share,
        seg2d_whole_field_sources=args.seg2d_whole_field_sources,
        seg2d_touching=args.seg2d_touching,
        seg2d_star_radius=args.seg2d_star_radius,
        seg2d_lines=args.seg2d_lines,
        seg2d_line_children=args.seg2d_line_children,
        seg2d_single_line_patches=args.seg2d_single_line_patches,
        seg2d_own_line_knots=args.seg2d_own_line_knots,
        seg2d_field_target=args.seg2d_field_target,
        seg2d_galaxy_table=args.seg2d_galaxy_table,
        seg2d_star_chi2_margin=args.seg2d_star_chi2_margin,
        seg2d_ext_thresh=seg2d_ext_thresh_val,
        seg2d_minarea=seg2d_minarea_val,
        seg2d_deblend_nthresh=seg2d_deblend_nthresh_val,
        seg2d_deblend_mode=args.seg2d_deblend_mode,
        seg2d_deblend_params=args.seg2d_deblend_params,
        seg2d_radii_factor=args.seg2d_radii_factor,
        seg2d_max_targets=args.seg2d_max_targets,
        seg3d=args.seg3d,
        seg3d_lmin=args.seg3d_lmin,
        seg3d_lmax=args.seg3d_lmax,
        seg3d_threshold=args.seg3d_threshold,
        seg3d_spatial_bin=args.seg3d_spatial_bin,
        seg3d_min_npix=args.seg3d_min_npix,
        seg3d_sky_mask_min_A=seg3d_sky_mask_min_A,
        seg3d_continuum_method=args.seg3d_continuum_method,
        seg3d_ivar_calibration=args.seg3d_ivar_calibration,
        seg3d_fig=args.seg3d_fig,
        seg3d_merge=args.seg3d_merge,
        seg3d_merge_min_snr=args.seg3d_merge_min_snr,
        seg3d_merge_min_purity=args.seg3d_merge_min_purity,
        seg3d_merge_aperture_arcsec=args.seg3d_merge_aperture_arcsec,
        seg3d_merge_group_min_lines=seg3d_merge_group_min_lines_val,
        seg3d_merge_group_min_snr=args.seg3d_merge_group_min_snr,
        seg3d_merge_group_min_n_trust=args.seg3d_merge_group_min_n_trust,
        seg3d_group_radius_px=args.seg3d_group_radius_px,
        seg3d_merge_extreme_safety_margin=seg3d_merge_extreme_safety_margin_val,
        seg3d_merge_outline=args.seg3d_merge_outline,
        seg3d_residual=args.seg3d_residual,
        patch_map=args.patch_map,
        seg2d_region=args.seg2d_region,
        seg2d_margin=args.seg2d_margin,
        seg2d_children=args.seg2d_children,
        seg2d_star_patches=args.seg2d_star_patches,
        seg2d_fibre_noise=args.seg2d_fibre_noise,
        seg2d_beam=args.seg2d_beam,
        class_patch=args.class_patch,
        class_templates=args.class_templates,
        class_templates_ARC=args.class_templates_ARC,
        class_ntop=args.class_ntop,
        class_z_rad=args.class_z_rad,
        rr_profile=args.rr_profile,
        wlranges=wlranges,
        aps_ids=aps_ids,
        mask_aps_ids=mask_aps_ids,
        targsrvy=targsrvy,
        targclass=targclass,
        arms_ratio=arms_ratio,
        IFU_config_dir=args.IFU_config_dir,
        mp_prep=args.mp_prep,
        catdir=args.catdir,
        caldir=args.caldir,
        IFU_params=args.IFU_params,
        UAPSID=args.uapsid,
    )

    if prep is None:
        sys.exit("Preparation failed — no patch table generated")
    if prep["n_usable"] == 0:
        sys.exit("Preparation failed — no patch has a class and a redshift (%d failed, see the warnings above "
                 "and %s_patch_status.json)" % (prep["n_failed"], args.headname))

    print("\n" + "=" * 70)
    print("PREPARATION COMPLETE")
    print(f"  Rows       : {len(prep['wp_table'])}")
    print("  Ready for aps_ExGal_worker.py  and  aps_Gal_worker.py")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    # DEMO settings: edit for your setup. Replace the <PYAPS_DATA>, <PYAPS_DIR>, <night>, <runid>, <obid>
    # markers below with your own locations and identifiers (no machine paths belong in this repository).

    debug_LIFU = [
        "--infiles",
        "<PYAPS_DATA>/L1/<night>/stackcube_<runid>.fit",
        "<PYAPS_DATA>/L1/<night>/stackcube_<runid>.fit",
        "--headname",  "LWVE_<target>_01_GR_H1",
        "--outpath",   "<PYAPS_DATA>/L2/<night>/<obid>/",
        "--wlranges",  "None",
        "--arms_ratio","1.0,1.0",
        "--IFU_config_dir", "<PYAPS_DIR>/configs/ExGal_configs/",
        "--mp_prep",   "12",
        "--sens_corr", "True",
        "--mask_gaps", "True",
        "--safe_mask_gaps", "True",
        "--tellurics", "False",
        "--vacuum",    "False",
        "--fill_gap",  "False",
        "--seg2d",     "True",
        "--class_ntop","3",
        "--seg2d_white_images", "None",
        "--seg2d_white_src",    "weave",
        "--seg2d_search_gaia",  "False",
        "--seg2d_extract",      "True",
        "--seg2d_mask_stars",   "False",
        "--seg2d_ext_thresh",   "2.5",
        "--seg2d_minarea",      "400",
        "--seg2d_deblend_nthresh", "4",
        "--seg2d_radii_factor", "7.0",
        "--class_patch",        "True",
        "--class_templates",    "<PYAPS_DIR>/PyAPS_templates/templates_RR/",
        "--class_templates_ARC","<PYAPS_DIR>/PyAPS_templates/templates_ARC_RR/",
        "--class_z_rad",        "1.5",
        "--seg2d_exclude_ctarg","True",
        "--caldir", "<PYAPS_DATA>/CAL",
        "--catdir", "<PYAPS_DATA>/CAT",
    ]

    ifu_runner(options=debug_LIFU)
