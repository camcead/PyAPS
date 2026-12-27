"""Detection is independent of redshift: in seg2d_mode = layered a velocity only labels what was detected.

The whole step is run on one synthetic field with every outcome of the velocity test; the targets and the
segmentation map must be the same each time, and only the label in the sidecar may differ."""
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from PyAPS import aps_ifu_collapse, aps_ifu_membership
from PyAPS import aps_ifu_prepare as P
from PyAPS import aps_ifu_size as SZ

PIX, SHAPE = 0.5, (200, 200)


def _field(tmp_path):
    """A galaxy, a source on it and one beside it; white image and maps as build_white writes them."""
    yy, xx = np.indices(SHAPE)
    image = 100.0 * np.exp(-SZ._elliptical_radius(SHAPE, 100, 100, 1.0, 0.0, PIX) / 6.0)
    for x0, y0, peak in ((130, 100, 30.0), (30, 40, 8.0)):
        image += peak * np.exp(-4 * np.log(2) * ((xx - x0) ** 2 + (yy - y0) ** 2) * PIX ** 2 / 2.6 ** 2)
    image += 0.5 * np.random.default_rng(1).standard_normal(SHAPE)
    hdr = fits.Header()
    for key, value in (("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", 150.0), ("CRVAL2", 30.0),
                       ("CRPIX1", 100.5), ("CRPIX2", 100.5), ("CDELT1", -PIX / 3600), ("CDELT2", PIX / 3600),
                       ("CUNIT1", "deg"), ("CUNIT2", "deg"), ("RADESYS", "ICRS")):
        hdr[key] = value
    fits.writeto(tmp_path / "x_white.fits", image.astype(np.float32), hdr)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(image.astype(np.float32), hdr, name="SIZEBAND")]).writeto(
        tmp_path / "x_white_maps.fits")
    return str(tmp_path / "x_white.fits")


def _run(tmp_path, white, monkeypatch, outcome):
    def classify(cube, segmap, layers, centres, footprint, pixscale):
        if outcome is None:
            raise RuntimeError("no spectra")
        for row in layers:
            row.update(velocity_class="" if row["kind"] == "large" else outcome[0], dv_kms=outcome[1], ccf_peak=0.9)

    monkeypatch.setattr(aps_ifu_collapse, "load_arms", lambda *a, **k: ([], np.array([], int)))
    monkeypatch.setattr(aps_ifu_membership, "Cube", lambda *a, **k: None)
    monkeypatch.setattr(aps_ifu_membership, "classify", classify)
    out = tmp_path / ("run_%s" % (outcome[0] if outcome else "failed"))
    out.mkdir()
    step = object.__new__(P.ifu_seg2d)
    step.whiteimage, step.infiles, step.white_flags = white, [], {}
    step.gaia_stars, step.mask_stars, step.mask_rad_arcsec = None, False, 3.0
    step.explicit_thresh, step.false_rate, step.aps_thresh = 4.0, None, None
    step.radii_factor, step.max_targets, step.white_fill, step._class_ntop = 8.0, 150, 1.0, 1
    step.headname, step.outpath, step.figdir = "x", str(out), out
    step.icrs_param = dict(RA_CENT=150.0, DEC_CENT=30.0, RA_WIDTH=100 / 3600, DEC_WIDTH=100 / 3600)
    step.object_extract_layered()
    return (Table.read(out / "x_targets.fits"), fits.getdata(out / "x_segments.fits"),
            Table.read(out / "x_seg2d_layers.fits"))


def test_velocity_never_changes_what_is_detected(tmp_path, monkeypatch):
    white = _field(tmp_path)
    outcomes = [("same", 20.0), ("different", 5000.0), ("unknown", np.nan), None]
    runs = [_run(tmp_path, white, monkeypatch, outcome) for outcome in outcomes]
    targets, segmap, layers = runs[0]
    assert len(targets) == 4 and sum(str(k).strip() == "compact" for k in layers["kind"]) == 2
    for (other, other_map, other_layers), outcome in zip(runs[1:], outcomes[1:]):
        for name in ("id", "RA_icrs", "DEC_icrs", "A_world", "B_world", "angle", "type"):
            assert np.array_equal(targets[name], other[name]), name
        assert np.array_equal(segmap, other_map)
        assert np.array_equal(layers["id"], other_layers["id"]) and np.array_equal(layers["kind"], other_layers["kind"])
    labels = [sorted("" if np.ma.is_masked(v) else str(v).strip() for v, k in zip(run[2]["velocity_class"], run[2]["kind"])
                     if str(k).strip() == "compact") for run in runs]
    assert labels == [["same"] * 2, ["different"] * 2, ["unknown"] * 2, ["", ""]]
