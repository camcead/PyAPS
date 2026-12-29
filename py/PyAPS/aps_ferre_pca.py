#!/usr/bin/env python
"""PCA-compressed FERRE grids: choice of the grid files of a run (off by default).

The wrapper works with the full grids everywhere (wavelengths, parameter limits, FWHM, LSF files); only the SYNTHFILE
entries of the control file change. That is possible because a PCA grid expands to exactly the pixels of the full grid:
FERRE interpolates the coefficients, expands them, and only then convolves with the LSF.

Names: a PCA grid has the name of the full grid with another first letter, ``m_`` -> ``p_`` (5D) and ``n_`` -> ``q_`` (3D), and
lies in the same folder. The two arms of a run are in one file ``p_<grid>-<MODE>_<ARM1>+<ARM2>``, because FERRE cannot read two
PCA files at once. A grid without a PCA version is read from the full files.

The switch is ``--pca_grids`` of aps_ferre / aps_ifu_Gal, or the environment variable ``PYAPS_FERRE_PCA`` that it sets (the
IFU workers inherit it): ``True``, or a folder if the PCA grids are not beside the full ones. Not set: nothing changes. The
grid prefixes ``p`` and ``q`` are a short form: ``m`` / ``n`` with the switch on. The files are made with tools/ferre_pca.
"""
import os

import numpy as np

ENV = 'PYAPS_FERRE_PCA'
LETTER = {'m': 'p', 'n': 'q'}       # full grid -> its PCA version


def enable(value):
    """Switch the PCA grids on for this process and its children: True, or their folder. None, '', 'None', 'False': no change."""
    if value in (None, False) or str(value).strip().lower() in ('', 'none', 'false'):
        return None
    value = str(value).strip()
    if value.lower() == 'true':
        value = 'True'
    else:
        value = os.path.abspath(os.path.expandvars(os.path.expanduser(value)))
        if not os.path.isdir(value):
            raise FileNotFoundError(f'folder of the PCA FERRE grids not found: {value}')
    os.environ[ENV] = value
    return value


def full_prefix(prefix):
    """Prefix of the full grids: 'p' and 'q' switch the PCA grids on (if they are not yet) and become 'm' and 'n'."""
    for full, compressed in LETTER.items():
        if prefix == compressed:
            if not os.environ.get(ENV):
                enable(True)
            return full
    return prefix


def read_header(hdr):
    """First namelist block of a grid header as a dict; values that go on over several lines are joined."""
    header, key = {}, None
    with open(hdr) as f:
        next(f)
        for line in f:
            text = line.strip()
            if text == '/':
                break
            if '=' in line:
                key, value = (x.strip() for x in line.split('=', 1))
                header[key] = value
            elif key and text:
                header[key] += ' ' + text
    return header


def pca_file(synthfiles, folder):
    """Name of the PCA grid that stands for the full grids ``synthfiles`` (one per arm)."""
    first = os.path.basename(synthfiles[0])[:-len('.hdr')]
    first = LETTER.get(first[0], first[0]) + first[1:]
    arms = [os.path.basename(s)[:-len('.hdr')].rsplit('_', 1)[-1] for s in synthfiles[1:]]
    return os.path.join(folder, '+'.join([first] + arms) + '.hdr')


def _numbers(text):
    return np.array([float(x) for x in text.replace(',', ' ').split()])


def mismatch(synthfiles, pca):
    """Why the PCA grid cannot stand for the full grids; '' if it can."""
    full, comp = [read_header(s) for s in synthfiles], read_header(pca)
    if 'NPCA' not in comp:
        return 'no NPCA in the header'
    for key in ('N_P', 'LLIMITS', 'STEPS'):
        a, b = _numbers(full[0][key]), _numbers(comp[key])
        if a.shape != b.shape or not np.allclose(a, b):
            return f'{key} differs from the full grid'
    pixels, expanded = sum(int(h['NPIX']) for h in full), int(_numbers(comp['NPCA']).sum())
    if pixels != expanded:
        return f'{expanded} pixels after expansion, {pixels} in the full grid'
    size = 4 * int(comp['NPIX']) * int(np.prod(_numbers(comp['N_P'])))
    unf = pca[:-len('.hdr')] + '.unf'
    if not os.path.exists(unf) or os.path.getsize(unf) != size:
        return 'the .unf file is missing or incomplete'
    return ''


def synthfiles_for_run(synthfiles, folder=None):
    """Grid files for the control file: the PCA grid as a one-element list, or ``synthfiles`` unchanged."""
    folder = folder or os.environ.get(ENV)
    if not folder:
        return synthfiles
    if folder == 'True':
        folder = os.path.dirname(synthfiles[0])
    pca = pca_file(synthfiles, folder)
    if not os.path.exists(pca):
        return synthfiles
    why = mismatch(synthfiles, pca)
    if why:
        print(f'WARNING: PCA grid {os.path.basename(pca)} not used: {why}')
        return synthfiles
    return [pca]
