"""Corrections for CPS IFU cubes: flux per spaxel, WCS position, errors of bins that share fibres."""
import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from PyAPS import ExGalPrepare, aps_cube_corrections as cc, aps_ifu_collapse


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


def write_cube(path, blob_xy=(27.0, 14.0), nx=40, ny=36, nwave=4, mode="LIFU"):
    """A small file with the layout of a CPS stackcube (extensions 0, 1 and 6 carry what is read here)."""
    header = cube_header(nx, ny)
    header["RADESYS"] = "ICRS"
    header["CUNIT1"] = header["CUNIT2"] = "deg"
    flat = header.copy()
    for key in ("NAXIS3", "CTYPE3", "CRPIX3", "CRVAL3", "CD3_3"):
        del flat[key]
    flat["NAXIS"] = 2
    head = primary(mode)
    head["CCNAME1"], head["BUNDLEID"] = "TEST", 0
    head["SRVY1"] = "TEST"
    yy, xx = np.mgrid[:ny, :nx]
    image = 1000.0 * np.exp(-0.5 * ((xx - blob_xy[0]) ** 2 + (yy - blob_xy[1]) ** 2) / 2.0 ** 2)
    image += np.random.default_rng(3).normal(10.0, 1.0, image.shape)
    hdus = [fits.PrimaryHDU(header=head), fits.ImageHDU(np.zeros((nwave, ny, nx), "f4"), header)]
    hdus += [fits.ImageHDU() for _ in range(4)]
    hdus += [fits.ImageHDU(image.astype("f4"), flat), fits.ImageHDU(np.ones_like(image, "f4"), flat)]
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return str(path)


def spaxel_centroid(cube, row, nx=40):
    """mean pixel position of the spaxels APSOB selects for one patch row"""
    from PyAPS.aps_utils import gen_targlist

    area = [float(row["RA_icrs"]), float(row["DEC_icrs"]), float(row["A_world"]) * 3600.0,
            float(row["B_world"]) * 3600.0, float(row["angle"])]
    ids = np.asarray(gen_targlist(cube, "LIFU", area=area)[0]).astype(int) - 1
    assert len(ids) > 4
    return np.mean(ids % nx), np.mean(ids // nx)


@pytest.mark.parametrize("switch", ["", "0"])
def test_patch_from_a_detection_selects_the_spaxels_around_it(tmp_path, monkeypatch, switch):
    """Detection (white image), patch table and spaxel selection use one position grid, with or without the fix."""
    from PyAPS import aps_ifu_prepare

    monkeypatch.setenv("APS_CUBE_WCS_FIX", switch)
    pixel = (27.0, 14.0)
    cube = write_cube(tmp_path / "stackcube_1.fit", pixel)
    seg = aps_ifu_prepare.ifu_seg2d([cube], "x", str(tmp_path / "out"), white_src="WEAVE", search_gaia=False,
                                    mask_stars=False, ext_thresh=5.0, minarea=10, radii_factor=4.0)
    table = seg.get_patch_table()
    found = table[[str(t).strip() == "T" for t in table["type"]]]
    assert len(found) == 1
    cx, cy = spaxel_centroid(cube, found[0])
    assert cx == pytest.approx(pixel[0], abs=0.3)
    assert cy == pytest.approx(pixel[1], abs=0.3)
    marker = fits.getheader(tmp_path / "out" / "x_white.fits").get("APSWCSFX", False)
    assert bool(marker) == (switch == "")


def test_files_already_corrected_by_aps_are_not_corrected_again(tmp_path):
    header = cc.corrected_header(cube_header(), primary())
    header["APSFSCAL"] = 0.047
    assert cc.wcs_offset(header, primary()) == (0.0, 0.0)
    assert cc.cube_flux_scale(header, primary()) == 1.0
    cube = write_cube(tmp_path / "c.fit")
    once = cc.file_header(cube, 1)
    assert cc.corrected_header(once, primary())["CRPIX1"] == once["CRPIX1"]
    assert once["CRPIX1"] == pytest.approx(cube_header()["CRPIX1"] + 0.87)


def test_3d_detection_uses_the_corrected_header(tmp_path, monkeypatch):
    from PyAPS import aps_ifu_seg3d

    cube = write_cube(tmp_path / "c.fit")

    class Loaded:
        def infiles(self):
            return [cube]

        def wavelist(self):
            return [np.arange(4) + 5000.0]

        def idfx(self):
            return {}

        def data(self):
            return []

    monkeypatch.setattr(aps_ifu_seg3d, "APSOB", lambda *a, **k: Loaded())
    monkeypatch.setattr(aps_ifu_seg3d, "_native_wave_range", lambda name: (4000.0, 6000.0))
    loaded = aps_ifu_seg3d.load_wavelength_range([cube], 5000.0, 5003.0)
    assert loaded.header["CRPIX1"] == pytest.approx(cube_header()["CRPIX1"] + 0.87)


def test_3d_detection_keeps_the_measured_ivar_of_each_arm(tmp_path, monkeypatch):
    """APSOB rescales the ivars of joined arms to equal chi-square unless it is told not to."""
    from PyAPS import aps_ifu_seg3d

    arms = [write_cube(tmp_path / "blue.fit"), write_cube(tmp_path / "red.fit")]
    asked = {}

    class Loaded:
        def infiles(self):
            return arms

        def wavelist(self):
            return [np.arange(4) + 5000.0]

        def idfx(self):
            return {}

        def data(self):
            return []

    def load(files, **kwargs):
        asked.update(kwargs)
        return Loaded()

    ranges = {arms[0]: (4000.0, 6000.0), arms[1]: (5800.0, 9000.0)}
    monkeypatch.setattr(aps_ifu_seg3d, "APSOB", load)
    monkeypatch.setattr(aps_ifu_seg3d, "_native_wave_range", ranges.get)
    aps_ifu_seg3d.load_wavelength_range(arms, 4500.0, 8000.0)
    assert asked["join_arms"] is True
    assert asked["normalize_ivar"] is False


def test_mos_line_strength_reads_the_error_as_a_standard_deviation(tmp_path, monkeypatch):
    from PyAPS import MOSExGalLS

    npix, sigma = 64, 7.0
    loglam = np.tile(np.log(np.linspace(4800.0, 4900.0, npix)), (2, 1))
    fits.BinTableHDU.from_columns([fits.Column(name="ID", format="J", array=[1, 2])]).writeto(tmp_path / "x_table.fits")
    fits.BinTableHDU.from_columns([
        fits.Column(name="FLUX_CLEAN_EMI", format="%dD" % npix, array=np.full((2, npix), 100.0)),
        fits.Column(name="ERROR_EMI", format="%dD" % npix, array=np.full((2, npix), sigma)),
        fits.Column(name="LOGLAM_EMI", format="%dD" % npix, array=loglam),
    ]).writeto(tmp_path / "x_emippxf_spec_BIN.fits")

    class Stop(Exception):
        pass

    seen = {}

    def capture(spec, espec, wave, npix, outdir, rootname):
        seen["espec"] = espec
        raise Stop

    monkeypatch.setattr(MOSExGalLS, "saveCleanedLinearSpectra", capture)
    with pytest.raises(Stop):
        MOSExGalLS.runModule_LINESTRENGTH(1, "ORIGINAL", 1, {}, 50.0, str(tmp_path) + "/", "", "", "x")
    assert np.median(seen["espec"][:, 1:-1]) == pytest.approx(sigma, rel=0.02)


def test_mos_target_noise_has_the_units_of_the_error_spectrum():
    from PyAPS.aps_mosExGal import target_noise

    espec = np.array([3.0, 3.0, np.nan, 3.0])
    assert target_noise(espec) == pytest.approx(3.0)
    assert target_noise(100.0 * espec) == pytest.approx(300.0)


def test_monte_carlo_errors_repeat_for_the_same_data():
    from PyAPS import aps_seed, lsindex_spec

    spectrum = np.linspace(1.0, 2.0, 100)
    errors = np.full(100, 0.1)
    first = aps_seed.seed_monte_carlo(spectrum, errors), np.random.normal(size=5)
    np.random.normal(size=17)     # other use of the generator in between
    again = aps_seed.seed_monte_carlo(spectrum, errors), np.random.normal(size=5)
    assert first[0] == again[0] and np.array_equal(first[1], again[1])
    assert aps_seed.seed_monte_carlo(2 * spectrum, errors) != first[0]
    assert callable(lsindex_spec.lsindex)


def _arm(path, camera, shape, crpix, mode="LIFU"):
    """a cube file with the headers the grid functions read"""
    header = fits.Header()
    header.update(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=150.0, CRVAL2=60.0, CRPIX1=crpix[0], CRPIX2=crpix[1],
                  CD1_1=-0.5 / 3600, CD1_2=0.0, CD2_1=0.0, CD2_2=0.5 / 3600, CUNIT1="deg", CUNIT2="deg",
                  APSWCSFX=True)
    primary = fits.PrimaryHDU()
    primary.header.update(CAMERA=camera, OBSMODE=mode)
    hdus = [primary] + [fits.ImageHDU(np.zeros(shape, np.float32), header) for _ in range(6)]
    fits.HDUList(hdus).writeto(path)
    return str(path)


def test_the_arm_cubes_of_one_observation_may_differ_in_size(tmp_path):
    red = _arm(tmp_path / "red.fit", "WEAVERED", (20, 16), (8.0, 10.0))
    blue = _arm(tmp_path / "blue.fit", "WEAVEBLUE", (20, 18), (10.0, 10.0))       # two columns more on the left
    assert cc.reference_cube([red, blue]) == blue
    assert cc.reference_cube(red) == red
    assert cc.grid_shift(blue, red) == (-2, 0)
    ids = np.array([1 + 3 * 18 + 5, 1 + 3 * 18 + 1, 1 + 19 * 18 + 17])            # (x, y) = (5, 3), (1, 3), (17, 19)
    assert cc.grid_ids(blue, red, ids).tolist() == [1 + 3 * 16 + 3, 0, 1 + 19 * 16 + 15]
    shape, header = aps_ifu_collapse.cube_grid([red, blue])
    assert shape == (20, 18) and header["CRPIX1"] == 10.0


def test_a_part_of_a_pixel_between_the_arms_is_kept_and_another_scale_refused(tmp_path, capsys):
    blue = _arm(tmp_path / "blue.fit", "WEAVEBLUE", (20, 16), (8.0, 10.0))
    near = _arm(tmp_path / "near.fit", "WEAVERED", (20, 16), (8.4, 10.0))
    assert cc.grid_shift(blue, near) == (0, 0) and "0.40 pixel" in capsys.readouterr().out
    other = _arm(tmp_path / "other.fit", "WEAVERED", (20, 16), (8.0, 10.0))
    with fits.open(other, mode="update") as hdus:
        for hdu in hdus[1:]:
            hdu.header["CD1_1"], hdu.header["CD2_2"] = -1.0 / 3600, 1.0 / 3600
    with pytest.raises(ValueError, match="not on the same spatial grid"):
        cc.grid_shift(blue, other)
    with pytest.raises(ValueError, match="not on the same spatial grid"):
        aps_ifu_collapse.cube_grid([blue, other])


def test_a_plane_of_one_arm_is_moved_to_the_reference_grid_without_interpolation(tmp_path):
    red = _arm(tmp_path / "red.fit", "WEAVERED", (20, 16), (8.0, 10.0))
    blue = _arm(tmp_path / "blue.fit", "WEAVEBLUE", (20, 18), (10.0, 10.0))
    plane = np.arange(20 * 16, dtype=float).reshape(20, 16) + 1
    moved = cc.on_reference_grid(blue, red, plane)
    assert moved.shape == (20, 18) and np.array_equal(moved[:, 2:], plane) and not moved[:, :2].any()
    back = cc.on_reference_grid(red, blue, np.stack([moved, moved]))           # a stack of planes, the other way
    assert back.shape == (2, 20, 16) and np.array_equal(back[1], plane)
    assert cc.on_reference_grid(blue, blue, moved) is moved
    common = cc.common_footprint(blue, [blue, red])
    assert common.shape == (20, 18) and common[:, 2:].all() and not common[:, :2].any()


def test_an_mifu_is_one_patch_that_holds_the_whole_cube(tmp_path):
    from PyAPS.aps_ifu_prepare import whole_field_axes

    mifu = _arm(tmp_path / "m.fit", "WEAVEBLUE", (20, 16), (8.0, 10.0), mode="MIFU")
    lifu = _arm(tmp_path / "l.fit", "WEAVEBLUE", (20, 16), (8.0, 10.0))
    assert whole_field_axes([lifu], 2.0, 4.0) == (2.0, 4.0)
    a, b = whole_field_axes([mifu], 2.0, 4.0)
    assert (1.0 / (a / 2)) ** 2 + (2.0 / (b / 2)) ** 2 == pytest.approx(1.0)        # through the corners


def test_shipped_mifu_configs_do_not_segment():
    root = Path(__file__).resolve().parents[1] / "configs" / "ExGal_configs"
    for name in ("LR11", "LR21", "LR41", "HR11", "HR21", "HR41"):
        flat = json.dumps(json.loads((root / f"MIFU{name}.json").read_text()))
        for key in ("seg2d_extract", "seg2d_exclude_ctarg", "seg3d", "seg3d_merge"):
            assert f'"{key}": "False"' in flat


def test_ifu_cube_keeps_the_positions_and_the_line_spread_function(tmp_path):
    from PyAPS.aps_utils import ifu_cube

    cube = write_cube(tmp_path / "c.fit")
    header = cc.file_header(cube, 1)
    nx = header["NAXIS1"]
    wave = np.arange(4) + 5000.0

    class Spectrum:
        flux, ivar = np.ones(4), np.ones(4)

    class Target:
        targra, targdec, spectra = 150.1, 30.2, [Spectrum()]
        meta = [{"fwhm": {"interpolate_function": lambda w: np.full(np.shape(w), 1.7)}}]

    class Loaded:
        def __init__(self, lsf):
            self.lsf = lsf

        def infiles(self):
            return [cube]

        def wavelist(self):
            return [wave]

        def idfx(self):
            return {nx + 3: 0}                  # column 2 of the second row

        def data(self):
            return [Target()]

        def get_fwhm(self, fwhm_key):
            return [self.lsf]

    got = ifu_cube(Loaded(lambda w: 2.0 + (w - 5000.0) / 10))
    assert got.ra[1, 2] == 150.1 and got.dec[1, 2] == 30.2 and np.isfinite(got.ra).sum() == 1
    assert np.allclose(got.fwhm, [2.0, 2.1, 2.2, 2.3]) and got.flux[:, 1, 2].sum() == 4
    assert got.fwhm_at(1, 2, 5001.0) == 1.7                         # the spaxel's own curve
    assert got.fwhm_at(0, 0, 5001.0) == pytest.approx(2.1)          # none: the general one
    assert ifu_cube(Loaded(None)).fwhm is None          # said, not guessed


def test_the_line_templates_use_the_calibration_width_when_there_is_one():
    from PyAPS import aps_ifu_seg3d

    wave = np.arange(5800.0, 6800.0, 0.5)
    nominal = aps_ifu_seg3d.line_template_widths("no_such_file.fit", wave)
    real = aps_ifu_seg3d.line_template_widths("no_such_file.fit", wave, np.full(wave.size, 1.5))
    assert nominal[0] == pytest.approx(6299.75 / 2500 / 0.5, rel=0.01)
    assert real[0] == pytest.approx(3.0, rel=0.01)


def test_ifu_cube_gives_no_weight_to_what_apsob_marks_with_a_huge_error(tmp_path):
    from PyAPS import aps_constants
    from PyAPS.aps_utils import ifu_cube

    cube = write_cube(tmp_path / "c.fit")
    huge = 2.0 / aps_constants.large_error ** 2                # both arms masked in the joined overlap

    class Spectrum:
        flux, ivar = np.array([5.0, 7.0, np.nan, 9.0]), np.array([1.0, huge, 1.0, 0.0])

    class Target:
        targra, targdec, spectra = 150.1, 30.2, [Spectrum()]

    class Loaded:
        infiles = staticmethod(lambda: [cube])
        wavelist = staticmethod(lambda: [np.arange(4) + 5000.0])
        idfx = staticmethod(lambda: {1: 0})
        data = staticmethod(lambda: [Target()])

    got = ifu_cube(Loaded())
    assert got.ivar[:, 0, 0].tolist() == [1.0, 0.0, 0.0, 0.0] and got.flux[:, 0, 0].tolist() == [5.0, 0.0, 0.0, 0.0]


def test_the_per_spaxel_curves_of_an_arm_follow_the_reference_ids():
    from PyAPS.aps_utils import rename_spaxel_curves

    # the arm numbers reference spaxels 7 and 8 as 5 and 7: id 7 means another spaxel in each numbering
    curves = {"global": "g", 7: "fibre 7", "spaxel_weighted": {5: "curve of 7", 7: "curve of 8", 99: "not asked"}}
    got = rename_spaxel_curves(curves, [5, 7], [7, 8])
    assert got["spaxel_weighted"] == {7: "curve of 7", 8: "curve of 8"}
    assert got["global"] == "g" and got[7] == "fibre 7" and curves["spaxel_weighted"][5] == "curve of 7"
    assert rename_spaxel_curves(None, [5], [7]) is None
    assert rename_spaxel_curves({"global": "g"}, [5], [7]) == {"global": "g"}


# --------------------------------------------------------------------------- #
# Positions on observations where the target's proper motion was not applied
# --------------------------------------------------------------------------- #

def _observation(tmp_path, shifts, missing=0, camera="WEAVEBLUE"):
    """A cube and its single exposures; `shifts`: (east, north) arcsec of TARG - FIBRE, one per exposure."""
    cc._measured_shift.cache_clear()
    header, first = cube_header(), primary()
    first["CAMERA"] = camera
    ra, dec = np.linspace(149.999, 150.001, 40), np.linspace(29.999, 30.001, 40)
    for i, (east, north) in enumerate(shifts):
        name = f"single_{camera}_{i}.fit"
        first[f"PROV{i + 1:04d}"] = name
        if i >= len(shifts) - missing:
            continue
        target_ra = ra + east / 3600.0 / np.cos(np.radians(30.0))
        target_dec = dec + north / 3600.0
        moving = np.zeros(40)
        target_ra[0] += 0.01            # the target: its TARGRA is the catalogue position, with a proper motion
        moving[0] = 25.0
        columns = [fits.Column(name=n, format="D", array=a) for n, a in
                   (("TARGRA", target_ra), ("TARGDEC", target_dec), ("FIBRERA", ra), ("FIBREDEC", dec),
                    ("TARGPMRA", moving), ("TARGPMDEC", moving))]
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(columns, name="FIBTABLE")]).writeto(
            tmp_path / name)
    path = tmp_path / f"stackcube_{camera}.fit"
    data = np.zeros((4, header["NAXIS2"], header["NAXIS1"]), np.float32)
    images = [fits.ImageHDU(data, header, name="RED_DATA")]
    images += [fits.ImageHDU(data[0], header, name=f"EXT{i}") for i in range(2, 7)]     # 6: the collapsed image
    fits.HDUList([fits.PrimaryHDU(header=first)] + images).writeto(path)
    return str(path)


def _moved_arcsec(path):
    """(east, north) by which the position of one pixel moved, on top of the CPS offset"""
    header, first = fits.getheader(path, 1), fits.getheader(path, 0)
    ra0, dec0 = cc.cube_wcs(header, first).celestial.pixel_to_world_values(20, 18)
    ra1, dec1 = cc.cube_wcs(header, first, cube_path=path).celestial.pixel_to_world_values(20, 18)
    return (ra1 - ra0) * 3600 * np.cos(np.radians(30.0)), (dec1 - dec0) * 3600


def test_a_common_offset_of_the_exposures_moves_the_cube(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("APS_CUBE_PM_FIX", "1")
    path = _observation(tmp_path, [(2.4, 5.6), (2.5, 5.6), (2.4, 5.5)])
    assert _moved_arcsec(path) == pytest.approx((2.433, 5.567), abs=0.01)
    header = cc.file_header(path, 1)
    assert header["APSPMFIX"] and header["APSPMDN"] == pytest.approx(5.567, abs=0.01)
    again = cc.corrected_header(header, fits.getheader(path, 0), cube_path=path)
    assert again["CRVAL2"] == header["CRVAL2"]
    assert capsys.readouterr().out.count("cube position moved") == 1


def test_a_normal_observation_is_not_moved(tmp_path, monkeypatch):
    monkeypatch.setenv("APS_CUBE_PM_FIX", "1")
    path = _observation(tmp_path, [(0.1, -0.2)] * 3)
    assert _moved_arcsec(path) == (0.0, 0.0)
    assert "APSPMFIX" not in cc.file_header(path, 1)


@pytest.mark.parametrize("shifts, missing, said", [([(0.0, 0.0), (3.0, 3.0), (6.0, 6.0)], 0, "differ by"),
                                                   ([(2.0, 5.0)] * 3, 1, "single exposures missing")])
def test_exposures_that_disagree_or_are_missing_change_nothing(tmp_path, capsys, shifts, missing, said, monkeypatch):
    monkeypatch.setenv("APS_CUBE_PM_FIX", "1")
    path = _observation(tmp_path, shifts, missing)
    assert _moved_arcsec(path) == (0.0, 0.0)
    assert said in capsys.readouterr().out


def test_the_shift_is_off_unless_asked_for_and_can_be_taken_back(tmp_path, monkeypatch):
    path = _observation(tmp_path, [(2.0, 5.0)] * 3)
    monkeypatch.delenv("APS_CUBE_PM_FIX", raising=False)
    plain = cc.file_header(path, 1)
    assert _moved_arcsec(path) == (0.0, 0.0) and cc.as_built(plain) is plain
    monkeypatch.setenv("APS_CUBE_PM_FIX", "1")
    moved = cc.file_header(path, 1)
    built = cc.as_built(moved)
    assert moved["CRVAL2"] != plain["CRVAL2"] and "APSPMFIX" not in built and moved["APSPMFIX"]
    assert abs(built["CRVAL1"] - plain["CRVAL1"]) * 3600 < 2e-3 and abs(built["CRVAL2"] - plain["CRVAL2"]) * 3600 < 1e-3


def test_the_shift_does_not_move_spectra_between_the_arms_and_the_grid_keeps_it(tmp_path, monkeypatch):
    monkeypatch.setenv("APS_CUBE_PM_FIX", "1")
    blue = _observation(tmp_path, [(2.4, 5.6)] * 3)
    red = _observation(tmp_path, [(2.4, 5.6)] * 3, missing=3, camera="WEAVERED")     # no singles for this arm
    assert cc.grid_shift(blue, red) == (0, 0)
    _, header = aps_ifu_collapse.cube_grid([blue])
    assert header["APSPMFIX"]
    again = cc.corrected_header(header, fits.getheader(blue, 0), cube_path=blue)
    assert again["CRVAL2"] == header["CRVAL2"]
