"""Corrections for CPS IFU cubes: flux per spaxel, WCS position, errors of bins that share fibres."""
import numpy as np
import pytest
from astropy.io import fits

from PyAPS import ExGalPrepare, aps_cube_corrections as cc


def cube_header(nx=40, ny=36, pixel=0.5):
    header = fits.Header()
    for key, value in (("NAXIS", 3), ("NAXIS1", nx), ("NAXIS2", ny), ("NAXIS3", 4),
                       ("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CTYPE3", "AWAV"),
                       ("CRPIX1", nx // 2 + 1), ("CRPIX2", ny // 2 + 1), ("CRPIX3", 1),
                       ("CRVAL1", 150.0), ("CRVAL2", 30.0), ("CRVAL3", 5000.0),
                       ("CD1_1", -pixel / 3600), ("CD2_2", pixel / 3600), ("CD3_3", 1.0)):
        header[key] = value
    return header


def primary(mode="LIFU", casuvers="0.95"):
    header = fits.Header()
    header["OBSMODE"] = mode
    header["CASUVERS"] = casuvers
    return header


@pytest.mark.parametrize("mode, area_ratio", [("LIFU", 21.24), ("mIFU", 5.31)])
def test_flux_scale_is_spaxel_area_over_fibre_area(mode, area_ratio):
    assert cc.cube_flux_scale(cube_header(), primary(mode)) == pytest.approx(1 / area_ratio, rel=1e-3)


def test_fibre_modes_and_unknown_modes_are_not_scaled():
    assert cc.cube_flux_scale(cube_header(), primary("MOS"), mode="MOS") == 1.0


def test_switches(monkeypatch):
    monkeypatch.setenv("APS_CUBE_FLUX_SCALE", "0")
    assert cc.cube_flux_scale(cube_header(), primary()) == 1.0
    monkeypatch.setenv("APS_CUBE_WCS_FIX", "off")
    assert cc.wcs_offset(cube_header(), primary()) == (0.0, 0.0)


def test_listed_cps_version_needs_no_correction(monkeypatch):
    assert cc.CPS_FIXED_VERSIONS == {"flux": [], "wcs": [], "variance": []}
    monkeypatch.setitem(cc.CPS_FIXED_VERSIONS, "wcs", ["1.0"])
    monkeypatch.setitem(cc.CPS_FIXED_VERSIONS, "flux", ["1.0"])
    fixed = primary(casuvers="1.0")
    assert cc.wcs_offset(cube_header(), fixed) == (0.0, 0.0)
    assert cc.cube_flux_scale(cube_header(), fixed) == 1.0
    assert cc.wcs_offset(cube_header(), primary()) == (0.87, 0.71)


def test_corrected_wcs_puts_a_spaxel_where_its_light_came_from():
    header = cube_header()
    raw = cc.cube_wcs(header, primary("MOS"), mode="MOS").celestial      # no correction
    fixed = cc.cube_wcs(header, primary()).celestial
    # light of a source at raw pixel (10, 10) lands at (10.87, 10.71): that pixel must now get its position
    np.testing.assert_allclose(fixed.pixel_to_world_values(10.87, 10.71), raw.pixel_to_world_values(10, 10))
    again = cc.corrected_header(cc.corrected_header(header, primary()), primary())
    assert again["CRPIX1"] == pytest.approx(header["CRPIX1"] + 0.87)     # never applied twice


def dithered_weights(nx=40, ny=36):
    gx, gy = np.meshgrid(np.arange(4.0, nx - 4, 6.0), np.arange(4.0, ny - 4, 5.2))
    x = np.concatenate([gx.ravel() + dx for dx in (0.0, 3.0, 1.5)])
    y = np.concatenate([gy.ravel() + dy for dy in (0.0, 1.7, 3.4)])
    return cc.cps_weight_matrix(x, y, nx, ny, 2.6)


@pytest.mark.parametrize("squared", [False, True])
def test_eta_matches_a_monte_carlo(squared):
    nx, ny = 40, 36
    weights = dithered_weights(nx, ny)
    total = np.asarray(weights.sum(axis=1)).ravel()
    yy, xx = np.divmod(np.arange(nx * ny), nx)
    bins = [np.flatnonzero((np.hypot(xx - 20, yy - 18) <= r) & (total > 0)) for r in (0.1, 3.0, 8.0)]
    eta = cc.eta_from_weights(weights, bins, squared_variance=squared)

    rng = np.random.default_rng(3)
    fibres = rng.standard_normal((weights.shape[1], 4000))             # unit variance per fibre
    spaxels = (weights @ fibres) / np.where(total > 0, total, 1.0)[:, None]
    squared_sum = np.asarray(weights.multiply(weights).sum(axis=1)).ravel()
    for factor, members in zip(eta, bins):
        reported = (squared_sum[members] / total[members] ** 2) if squared else 1.0 / total[members]
        measured = spaxels[members].sum(axis=0).std() / np.sqrt(reported.sum())
        assert factor == pytest.approx(measured, rel=0.05)
    assert eta[2] > eta[1] > eta[0]


def test_eta_table_is_the_fallback_without_provenance(tmp_path):
    hdul = fits.HDUList([fits.PrimaryHDU(header=primary()),
                         fits.ImageHDU(np.zeros((4, 36, 40), "f4"), header=cube_header())])
    path = tmp_path / "stackcube_1.fit"
    hdul.writeto(path)
    eta, method = cc.bin_error_factors(str(path), [np.arange(8), np.arange(196)])
    assert method == "table"
    np.testing.assert_allclose(eta, [2.33, 3.88])


def test_voronoi_bins_add_errors_in_quadrature():
    spec = np.ones((5, 3))
    error = np.full((5, 3), 0.1)
    data, err, _ = ExGalPrepare.voronoi_binning(np.array([0, 0, 1]), spec, error)
    np.testing.assert_allclose(data[:, 0], 2.0)
    np.testing.assert_allclose(err[:, 0], 0.1 * np.sqrt(2))
    np.testing.assert_allclose(err[:, 1], 0.1)


def test_bin_error_correction_scales_the_table_snr(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "bin_error_factors", lambda path, bins: (np.array([2.0, 4.0]), "geometry"))
    table = fits.BinTableHDU.from_columns([fits.Column("BIN_ID", "J", array=[0, 0, 1, -1]),
                                           fits.Column("SNRBIN", "D", array=[8.0, 8.0, 8.0, 8.0])])
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(tmp_path / "x_table.fits")
    configs = {}
    eta = ExGalPrepare.bin_error_correction(["cube.fit"], {1: 0, 2: 0, 3: 1, 4: -1}, configs,
                                            "x", str(tmp_path) + "/")
    assert eta == {0: 2.0, 1: 4.0}
    with fits.open(tmp_path / "x_table.fits") as hdul:
        np.testing.assert_allclose(hdul[1].data["SNRBIN"], [4.0, 4.0, 2.0, 8.0])
        assert hdul[1].header["APSBERR"] == "geometry"
    monkeypatch.setenv("APS_BIN_COVARIANCE", "0")
    assert ExGalPrepare.bin_error_correction(["cube.fit"], {1: 0}, {}, "x", str(tmp_path) + "/") == {}


def test_line_strength_reads_espec_as_a_standard_deviation(tmp_path, monkeypatch):
    """The errors given to the index code must scale like the flux (no square root of ESPEC)."""
    from PyAPS import IFUExGalLS

    npix, sigma = 64, 7.0
    loglam = np.log(np.linspace(4800.0, 4900.0, npix))
    rows = np.tile(loglam, (2, 1))
    fits.BinTableHDU.from_columns([
        fits.Column(name="ESPEC", format="%dD" % npix, array=np.full((2, npix), sigma)),
        fits.Column(name="LOGLAM", format="%dD" % npix, array=rows),
    ]).writeto(tmp_path / "x_BINSpectra.fits")
    fits.BinTableHDU.from_columns([
        fits.Column(name="FLUX_CLEAN_EMI", format="%dD" % npix, array=np.full((2, npix), 100.0)),
        fits.Column(name="LOGLAM_EMI", format="%dD" % npix, array=rows),
    ]).writeto(tmp_path / "x_emippxf_spec_BIN.fits")

    class Stop(Exception):
        pass

    seen = {}

    def capture(spec, espec, wave, npix, outdir, rootname):
        seen["espec"] = espec
        raise Stop

    monkeypatch.setattr(IFUExGalLS, "saveCleanedLinearSpectra", capture)
    with pytest.raises(Stop):
        IFUExGalLS.runModule_LINESTRENGTH(1, "ORIGINAL", 1, {}, 50.0, None, str(tmp_path) + "/", "", "", "", "x")
    # the log-to-linear rebinning keeps the level of a flat array (the last pixel is left empty)
    assert np.median(seen["espec"][:, 1:-1]) == pytest.approx(sigma, rel=0.02)
