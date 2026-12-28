"""
Patch areas of an IFU field as the segments of a detection made on a gap-aware image (``seg2d_region = segment``);
off by default.

Slit residual. The L1 sky subtraction can leave a continuum that depends on the place of the fibre on the slit, in
the blue arm most. Per exposure, the sky fibres give its share of the subtracted sky as a smooth function of the
slit place (SlitFit). Each of the sky bundles is predicted from the others; the correction is used only if that
prediction beats no correction by more than its own uncertainty (jackknife over the bundles), and bundles that hold
light are left out. It corrects the white image the areas are made on, never a spectrum.

Fibre positions. CPS builds the cube from the FIBRERA/FIBREDEC columns of the single exposures (weave_cube.c), while
APS reads TARGRA/TARGDEC for the spaxels of a fibre file. The two agree on most observations and differ by several
arcsec on some with one exposure. Whatever is placed on the cube here uses FIBRERA/FIBREDEC, and an observation
where the columns differ by more than half a fibre is flagged.
"""
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits

HALF_FIBRE = 1.3        # arcsec: a larger median difference of the two position columns flags the observation
_DECIMALS = 8           # degrees: two TARG positions are one fibre to this many decimals


def _columns(path):
    with fits.open(path, memmap=True, lazy_load_hdus=True) as hdul:
        table = hdul["FIBTABLE"].data
        number = "Nspec" if "Nspec" in table.columns.names else "NSPEC"
        out = {name: np.asarray(table[name], float) for name in ("TARGRA", "TARGDEC", "FIBRERA", "FIBREDEC")}
        out["NSPEC"] = np.asarray(table[number], int)
        out["TARGUSE"] = np.char.strip(np.char.upper(np.asarray(table["TARGUSE"]).astype(str)))
    return out


def place_on_cube(files, ra, dec):
    """(ra, dec, nspec) on the cube of spaxels that APS returned with the positions TARGRA/TARGDEC = (ra, dec).

    files : the single files of the exposure. The fibre of a spaxel is found by its TARG position; a spaxel that no
    fibre, or two fibres at different places, answer to gets NaN and nspec -1.
    """
    known = {}
    for path in files:
        table = _columns(path)
        for i in range(table["NSPEC"].size):
            key = (round(float(table["TARGRA"][i]), _DECIMALS), round(float(table["TARGDEC"][i]), _DECIMALS))
            value = (float(table["FIBRERA"][i]), float(table["FIBREDEC"][i]), int(table["NSPEC"][i]))
            if known.setdefault(key, value) not in (value, None):
                known[key] = None       # two fibres at one TARG position
    out_ra, out_dec = np.full(len(ra), np.nan), np.full(len(ra), np.nan)
    nspec = np.full(len(ra), -1, dtype=int)
    for i, (r, d) in enumerate(zip(ra, dec)):
        if not (np.isfinite(r) and np.isfinite(d)):
            continue
        found = known.get((round(float(r), _DECIMALS), round(float(d), _DECIMALS)))
        if found is not None:
            out_ra[i], out_dec[i], nspec[i] = found
    return out_ra, out_dec, nspec


def position_offset(files):
    """(east, north) in arcsec: the median of TARG minus FIBRE over the object fibres of the single files"""
    east, north = [], []
    for path in files:
        table = _columns(path)
        use = table["TARGUSE"] == "T"
        cos = np.cos(np.radians(table["FIBREDEC"][use]))
        east.append((table["TARGRA"][use] - table["FIBRERA"][use]) * cos * 3600.0)
        north.append((table["TARGDEC"][use] - table["FIBREDEC"][use]) * 3600.0)
    east, north = np.concatenate(east), np.concatenate(north)
    if not np.isfinite(east).any():
        return 0.0, 0.0
    return float(np.nanmedian(east)), float(np.nanmedian(north))


def offset_flag(exposures):
    """(largest offset in arcsec over the exposures, flagged) of [files of one exposure, ...]"""
    offsets = [float(np.hypot(*position_offset(files))) for files in exposures]
    worst = max(offsets, default=0.0)
    if worst > HALF_FIBRE:
        print("WARNING: TARGRA/TARGDEC and FIBRERA/FIBREDEC differ by %.1f arcsec: the positions of this cube, which "
              "CPS builds from FIBRERA/FIBREDEC, may be wrong by that much; report it to CPS" % worst)
    return worst, worst > HALF_FIBRE


# ---------------------------------------------------------------- the sky residual along the slit
SLIT_WIDTHS = (15.0, 30.0, 60.0, 120.0)     # slit places; the width is chosen per exposure by leave-one-bundle-out
BUNDLE_ARCSEC = 20.0    # sky fibres this close belong to one sky bundle
LIT_SIGMA = 5.0         # a bundle this far above the prediction of the others holds light
MIN_BUNDLES = 5         # fewer usable sky bundles: no correction


def sky_residual(data, noss, ivar):
    """per fibre: the sky-subtracted continuum as a share of the subtracted sky (rows: fibres)"""
    good = (ivar > 0) & np.isfinite(data) & np.isfinite(noss)
    step = slice(None, None, 5)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sky = np.nanmedian(np.where(good[:, step], noss[:, step] - data[:, step], np.nan), axis=0)
        use = sky > 0
        if not use.any():
            return np.full(data.shape[0], np.nan)
        return np.nanmedian(np.where(good[:, step][:, use], data[:, step][:, use], np.nan) / sky[use], axis=1)


def sky_bundles(ra, dec):
    """bundle number of each sky fibre, from the positions"""
    out = np.full(len(ra), -1)
    first = []
    for i in range(len(ra)):
        for k, j in enumerate(first):
            sep = np.hypot((ra[i] - ra[j]) * np.cos(np.radians(dec[j])), dec[i] - dec[j]) * 3600.0
            if sep <= BUNDLE_ARCSEC:
                out[i] = k
                break
        else:
            out[i] = len(first)
            first.append(i)
    return out


def _smooth(place, value, at, width):
    distance = (at[:, None] - place[None]) / width
    weight = np.exp(-0.5 * (distance ** 2 - np.min(distance ** 2, axis=1, keepdims=True)))  # never all zero
    return (weight * value).sum(1) / weight.sum(1)


def _spread(value):
    """robust rms about zero (a residual should be zero, so an offset counts)"""
    return float(1.4826 * np.median(np.abs(value)))


def _left_out(place, value, bundle, width):
    out = np.full(value.size, np.nan)
    for b in np.unique(bundle):
        here = bundle == b
        out[here] = _smooth(place[~here], value[~here], place[here], width)
    return out


def _bundle_means(value, bundle):
    return np.array([value[bundle == b].mean() for b in np.unique(bundle)])


def _best_width(place, value, bundle):
    """(width, gain) of the width whose left-out prediction lowers the squared residual most; the gain is the mean
    over bundles of value^2 - (value - prediction)^2, in which the noise of the single fibres cancels"""
    limit = 5.0 * max(_spread(value), 1e-12)        # a single broken fibre does not decide
    clipped = np.clip(value, -limit, limit)
    gains = [float(_bundle_means(clipped ** 2 - (clipped - _left_out(place, clipped, bundle, w)) ** 2,
                                 bundle).mean()) for w in SLIT_WIDTHS]
    best = int(np.argmax(gains))
    return SLIT_WIDTHS[best], gains[best]


class SlitFit:
    """The slit residual of one exposure and arm, from its sky fibres.

    place, value, bundle : slit place (Nspec), residual (share of the sky) and bundle of the sky fibres
    apply  : the gate: gain > gain_error, the gain of the left-out prediction over no correction (share^2) and its
             jackknife error over the bundles
    sigma  : rms of the mean residual of a bundle left out (share of the sky)
    lit    : bundles left out because they hold light
    """

    def __init__(self, place, value, bundle):
        place, value, bundle = (np.asarray(v, float) for v in (place, value, bundle))
        ok = np.isfinite(place) & np.isfinite(value)
        place, value, bundle = place[ok], value[ok], bundle[ok].astype(int)
        self.lit = []
        while len(np.unique(bundle)) > MIN_BUNDLES:
            width, _ = _best_width(place, value, bundle)
            rest = value - _left_out(place, value, bundle, width)
            names = np.unique(bundle)
            excess = np.array([np.median(rest[bundle == b]) for b in names])
            error = np.median([_spread(rest[bundle == b] - e) / np.sqrt(max((bundle == b).sum(), 1))
                               for b, e in zip(names, excess)])
            scale = max(1.4826 * np.median(np.abs(excess - np.median(excess))), error, 1e-12)
            worst = int(np.argmax(excess))
            if excess[worst] <= LIT_SIGMA * scale:
                break
            self.lit.append(int(names[worst]))
            keep = bundle != names[worst]
            place, value, bundle = place[keep], value[keep], bundle[keep]
        self.place, self.value, self.bundle = place, value, bundle
        names = np.unique(bundle)
        self.apply, self.width, self.sigma, self.gain, self.gain_error = False, None, None, None, None
        if len(names) < MIN_BUNDLES:
            return
        self.width, self.gain = _best_width(place, value, bundle)
        gains = []
        for b in names:
            keep = bundle != b
            gains.append(_best_width(place[keep], value[keep], bundle[keep])[1])
        gains = np.array(gains)
        n = gains.size
        self.gain_error = float(np.sqrt((n - 1.0) / n * np.sum((gains - gains.mean()) ** 2)))
        self.apply = bool(self.gain > self.gain_error)
        left = value - (_left_out(place, value, bundle, self.width) if self.apply else 0.0)
        self.sigma = float(np.sqrt(np.mean(_bundle_means(left, bundle) ** 2)))

    def predict(self, place):
        """the residual (share of the sky) at the slit places; zero when the gate refuses"""
        place = np.asarray(place, float)
        if not self.apply:
            return np.zeros(place.shape)
        return _smooth(self.place, self.value, place, self.width)


def slit_fit(path):
    """SlitFit of one single file (one arm of one exposure)"""
    with fits.open(path, memmap=True) as hdul:
        arm = hdul[1].name.split("_")[0]
        data = np.asarray(hdul[arm + "_DATA"].data, np.float32)
        noss = np.asarray(hdul[arm + "_DATA_NOSS"].data, np.float32)
        ivar = np.asarray(hdul[arm + "_IVAR"].data, np.float32)
    table = _columns(path)
    sky = table["TARGUSE"] == "S"
    value = sky_residual(data, noss, ivar)[sky]
    return SlitFit(table["NSPEC"][sky], value, sky_bundles(table["FIBRERA"][sky], table["FIBREDEC"][sky]))


# error of the sky level (share of the sky) for an exposure whose correction the gate refuses: the median of the
# exposures that passed on development fields
POOLED_SIGMA = 0.011          # median of 13 applied blue exposures of 5 fields, 0.8 to 3.6 per cent


def exposure_correction(files, **apsob_flags):
    """One exposure: (ra, dec, delta, info). delta is what the slit correction adds to the white value of each
    object fibre (FIBRERA/FIBREDEC); info has the gate's numbers and sigma, the error of the sky level left in the
    units of the white image."""
    from PyAPS import aps_ifu_collapse

    arms, _ids, (ra, dec, targuse) = aps_ifu_collapse.load_arms(files, fibres=True, **apsob_flags)
    total = aps_ifu_collapse.load_arms(files, fibres=True, skysub=False, **apsob_flags)[0]
    pra, pdec, nspec = place_on_cube(files, ra, dec)
    blue = int(np.argmin([arm[0][0] for arm in arms]))
    path = next(f for f in files if "BLUE" in str(fits.getheader(f).get("CAMERA", "")).upper())
    fit = slit_fit(path)
    wave, flux, ivar = arms[blue]
    sky = np.nan_to_num(total[blue][1] - flux)

    def white(blue_flux):
        changed = list(arms)
        changed[blue] = (wave, blue_flux, ivar)
        return aps_ifu_collapse.collapse_spectra(changed).image

    plain = white(flux)
    use = (targuse == "T") & (nspec > 0) & np.isfinite(plain)
    predicted = fit.predict(np.where(nspec > 0, nspec, 0))
    delta = white((flux - predicted[:, None] * sky).astype(np.float32)) - plain
    per_unit = np.abs(white((flux - sky).astype(np.float32)) - plain)        # white units of the whole sky
    size = float(np.nanmedian(per_unit[use]))
    info = dict(file=Path(path).name, apply=fit.apply, width=fit.width, gain=fit.gain, gain_error=fit.gain_error,
                lit=len(fit.lit), pooled=not fit.apply,
                sigma=float((fit.sigma if fit.apply else POOLED_SIGMA) * size))
    keep = use & np.isfinite(delta)
    return pra[keep], pdec[keep], delta[keep], info


def slit_correction(infiles, header, shape, **apsob_flags):
    """(correction, sigma_sky, infos) for the white image of a cube.

    correction : to add to the white image (zero where no fibre reaches), on the grid of `header`
    sigma_sky  : error of the sky level after it, in the units of the image; the pattern repeats between
                 exposures, so it is their mean and does not fall with their number
    infos      : per exposure, the gate's numbers; an exposure without a usable blue arm is not corrected
    """
    from PyAPS import aps_ifu_noise

    ra, dec, delta, infos = [], [], [], []
    for files in aps_ifu_noise.exposure_groups(infiles):
        try:
            r, d, value, info = exposure_correction(files, **apsob_flags)
        except Exception as err:
            print("WARNING: slit correction: exposure %s not used: %s: %s" % (files, type(err).__name__, err))
            continue
        ra.append(r)
        dec.append(d)
        delta.append(value)
        infos.append(info)
    if not infos:
        return np.zeros(shape), 0.0, []
    grid = aps_ifu_noise.grid_fibres(*(np.concatenate(v) for v in (ra, dec, delta)), header, shape)
    return np.nan_to_num(grid), float(np.mean([i["sigma"] for i in infos])), infos
