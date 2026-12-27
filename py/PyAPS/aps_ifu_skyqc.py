"""Quality flag for a failed sky subtraction of an IFU observation (Issue: such data were accepted without a word).

A stacked cube has no sky fibres of its own, so the check reads the single exposures that the cube's PROV####
header cards name (the files next to it). In a good exposure the sky fibres of each arm sit at zero within their
noise. Three numbers per exposure and arm, the first two in units of the typical single-pixel error:

  level    median over the sky fibres of each fibre's median flux
  spread   half the 16-84 % range of those fibre medians
  objneg   fraction of the object fibres whose median flux is negative

  failed   level < -LEVEL_MAX, or spread > SPREAD_MAX with more than NEG_MAX of the object fibres negative
           (over-subtracted), or level > LEVEL_MAX with a small spread (under-subtracted)
  suspect  spread > SPREAD_MAX only: the sky fibres disagree, for instance because some fall on stars or
           nebulosity (which also lifts their level)
  ok       neither

A blank field has many negative object fibres with a small spread, so objneg alone is not used. Nothing is changed
or removed: the result is a flag, a warning and a small JSON file next to the seg2d products.
"""
from __future__ import annotations

import json
import os

import numpy as np
from astropy.io import fits

from PyAPS import aps_ifu_spaxel_contrib

#: limits (see doc/aps_ifu_prepare.md for how they were set)
LEVEL_MAX = 1.0
SPREAD_MAX = 2.0
NEG_MAX = 0.5
#: fewer live sky fibres than this and the exposure cannot be judged
MIN_SKY_FIBRES = 5


def sky_fibre_stats(data, ivar, targuse):
    """level, spread, objneg and n_sky of one arm of one exposure; values that cannot be measured are None."""
    good = np.isfinite(data) & np.isfinite(ivar) & (ivar > 0)
    live = good.mean(axis=1) > 0.5
    is_sky = np.char.upper(np.char.strip(np.asarray(targuse, dtype=str))) == 'S'
    sky, obj = np.flatnonzero(is_sky & live), np.flatnonzero(~is_sky & live)
    out = dict(level=None, spread=None, objneg=None, n_sky=int(sky.size))
    if sky.size < MIN_SKY_FIBRES:
        return out
    sigma = float(np.sqrt(np.median(1.0 / ivar[good])))
    medians = np.array([np.median(data[i][good[i]]) for i in sky])
    lo, hi = np.percentile(medians, [16, 84])
    out.update(level=float(np.median(medians)) / sigma, spread=float(hi - lo) / 2.0 / sigma)
    if obj.size:
        out['objneg'] = float(np.mean([np.median(data[i][good[i]]) < 0 for i in obj]))
    return out


def classify(stats):
    """'ok', 'suspect', 'failed' or None (not measurable)."""
    if stats['level'] is None:
        return None
    wide = stats['spread'] > SPREAD_MAX
    over = stats['level'] < -LEVEL_MAX or (wide and (stats['objneg'] or 0.0) > NEG_MAX)
    under = stats['level'] > LEVEL_MAX and not wide   # a wide spread means light on some sky fibres, not the model
    if over or under:
        return 'failed'
    return 'suspect' if wide else 'ok'


def check_exposure(path):
    """The sky numbers of one single-exposure L1 file (one arm)."""
    with fits.open(path, memmap=True) as hdul:
        stats = sky_fibre_stats(np.asarray(hdul[1].data, dtype=np.float64),
                                np.asarray(hdul[2].data, dtype=np.float64), hdul['FIBTABLE'].data['TARGUSE'])
        arm = hdul[1].name.split('_')[0].lower()
    out = dict(file=os.path.basename(path), arm=arm, state=classify(stats))
    out.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in stats.items()})
    return out


def check_observation(infiles):
    """Check every single exposure behind the input cube(s).

    Returns dict(flag, exposures, limits). `flag` is the worst state of the exposures ('failed' > 'suspect' >
    'ok'), or 'unknown' when none could be judged (no provenance, files not there, too few sky fibres). Never
    raises: a file that cannot be read is listed with state None and the reason."""
    exposures = []
    for stack in infiles:
        for single in aps_ifu_spaxel_contrib.resolve_single_exposure_files(str(stack)):
            try:
                exposures.append(check_exposure(single))
            except Exception as err:
                exposures.append(dict(file=os.path.basename(single), state=None,
                                      reason='%s: %s' % (type(err).__name__, err)))
    states = [e['state'] for e in exposures if e['state'] is not None]
    flag = next((s for s in ('failed', 'suspect', 'ok') if s in states), 'unknown')
    return dict(flag=flag, exposures=exposures,
                limits=dict(level=LEVEL_MAX, spread=SPREAD_MAX, objneg=NEG_MAX))


def report(infiles, outpath, headname):
    """Run the check, print one line (and warnings) and write <headname>_skyqc.json."""
    result = check_observation(infiles)
    counts = {k: sum(e['state'] == k for e in result['exposures']) for k in ('failed', 'suspect', 'ok')}
    print('SKYQC flag=%s exposures=%d failed=%d suspect=%d' % (result['flag'], len(result['exposures']),
                                                                counts['failed'], counts['suspect']))
    for e in result['exposures']:
        if e['state'] in ('failed', 'suspect'):
            what = ('looks FAILED (sky over- or under-subtracted); do not trust the products of this observation'
                    if e['state'] == 'failed' else 'is SUSPECT: the sky fibres disagree, check the spectra')
            print('WARNING: sky subtraction of %s (%s arm) %s -- sky-fibre level %.2f, spread %.2f (single-pixel '
                  'errors), %.0f%% of object fibres negative' % (e['file'], e['arm'], what, e['level'], e['spread'],
                                                                100 * (e['objneg'] or 0.0)))
    try:
        with open(os.path.join(outpath, headname + '_skyqc.json'), 'w') as fh:
            json.dump(result, fh, indent=1)
    except OSError as err:
        print('WARNING: sky quality file not written: %s' % err)
    return result
